"""LoRA fine-tuning of a Llama 3.2 model on the synthetic BeingDB pairs (Experiment 2, LoRA stretch).

  python train.py --model models/Llama-3.2-1B-Instruct --data data --out runs/1b
  python train.py --model models/Llama-3.2-3B-Instruct --data data --out runs/3b --four-bit

Writes the adapter, the merged fp16 model and train-log.json. The text of each example is
exactly what WebLLM builds in the browser (MLC's llama-3_1 template), not the Hugging Face
chat template, which adds a date preamble WebLLM does not.
"""
import argparse, json, math, os, random, time
from pathlib import Path

os.environ["USE_HUB_KERNELS"] = "NO"  # transformers 5 otherwise downloads kernels that need Linux

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup


def prompt_text(system, user):
    h = lambda role: f"<|start_header_id|>{role}<|end_header_id|>\n\n"
    return f"<|begin_of_text|>{h('system')}{system}<|eot_id|>{h('user')}{user}<|eot_id|>{h('assistant')}"


def load_rows(path, tok):
    rows = []
    for line in Path(path).read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        p = tok(prompt_text(r["system"], r["user"]), add_special_tokens=False).input_ids
        a = tok(r["assistant"] + "<|eot_id|>", add_special_tokens=False).input_ids
        rows.append((p, a))
    return rows


def batches(rows, size, rng=None):
    """Similar lengths together, batch order shuffled."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]) + len(rows[i][1]) + (rng.random() * 40 if rng else 0))
    groups = [order[i : i + size] for i in range(0, len(order), size)]
    if rng:
        rng.shuffle(groups)
    return groups


def collate(rows, ids, pad):
    n = max(len(p) + len(a) for p, a in (rows[i] for i in ids))
    x, y, m = [], [], []
    for p, a in (rows[i] for i in ids):
        k = n - len(p) - len(a)
        x.append([pad] * k + p + a)
        y.append([-100] * (k + len(p)) + a)
        m.append([0] * k + [1] * (n - k))
    return [torch.tensor(t).cuda() for t in (x, y, m)]


def loss_of(model, x, y, m):
    # Replies sit at the end (left padding), so only compute logits for the last positions.
    keep = int((y != -100).sum(1).max()) + 1
    logits = model(input_ids=x, attention_mask=m, logits_to_keep=keep).logits[:, :-1].float()
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y[:, -keep + 1 :].reshape(-1), ignore_index=-100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--four-bit", action="store_true", help="QLoRA: 4-bit base weights")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (speed and memory check)")
    a = ap.parse_args()
    torch.manual_seed(1)
    rng = random.Random(1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    pad = tok.convert_tokens_to_ids("<|finetune_right_pad_id|>")
    train, valid = load_rows(Path(a.data) / "train.jsonl", tok), load_rows(Path(a.data) / "valid.jsonl", tok)

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True) if a.four_bit else None
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, quantization_config=quant, device_map={"": 0}, attn_implementation="sdpa")
    model.config.use_cache = False
    if a.four_bit:
        model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()

    per_epoch = math.ceil(len(train) / a.batch)
    total = int(per_epoch * a.epochs) // a.accum
    if a.max_steps:
        total = min(total, a.max_steps)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, max(1, total // 20), total)
    log = {"args": vars(a), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "trainRows": len(train), "validRows": len(valid),
           "trainableParams": sum(p.numel() for p in params), "meanTokens": sum(len(p) + len(r) for p, r in train) / len(train), "steps": total, "history": []}
    print({k: v for k, v in log.items() if k != "history"}, flush=True)

    def validate():
        model.eval()
        tot = n = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for g in batches(valid, a.batch):
                tot += loss_of(model, *collate(valid, g, pad)).item() * len(g)
                n += len(g)
        model.train()
        return tot / n

    t0 = time.time()
    model.train()
    step = micro = 0
    running = []
    while step < total:
        for g in batches(train, a.batch, rng):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_of(model, *collate(train, g, pad))
            (loss / a.accum).backward()
            running.append(loss.item())
            micro += 1
            if micro % a.accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0 or step == total:
                e = {"step": step, "loss": sum(running) / len(running), "minutes": (time.time() - t0) / 60, "peakGB": torch.cuda.max_memory_allocated() / 1e9}
                if step % 200 == 0 or step == total:
                    e["validLoss"] = validate()
                    model.save_pretrained(out / "checkpoint")  # weights only, in case a long run is cut short
                running = []
                log["history"].append(e)
                print(e, flush=True)
            if step >= total:
                break
    log["trainMinutes"] = (time.time() - t0) / 60
    if a.max_steps:
        return
    model.save_pretrained(out / "adapter")
    (out / "train-log.json").write_text(json.dumps(log, indent=1))
    # Merge into the full-precision base on the CPU (a 4-bit base would add rounding errors).
    del model, opt
    torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, device_map="cpu")
    merged = PeftModel.from_pretrained(base, out / "adapter").merge_and_unload()
    merged.to(torch.float16).save_pretrained(out / "merged")
    tok.save_pretrained(out / "merged")
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
