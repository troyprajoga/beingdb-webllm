"""Write a merged Llama 3.2 model in the browser format of an existing WebLLM model (q4f16_1).

  python to_mlc.py --prebuilt mlc/base-1b --hf runs/1b/merged --out mlc/tuned-1b
  python to_mlc.py --prebuilt mlc/base-1b --hf models/Llama-3.2-1B-Instruct --check

MLC publishes no Windows build of its converter. A fine-tuned model has the same shapes as its
base, so this fills the base model's own shard layout with new weights and reuses its compiled
WebGPU library. --check converts the untouched base model and compares it with MLC's files.

q4f16_1: symmetric 4-bit groups of 32 along the last axis, scale = max|w| / 7, stored as w/scale + 7.
"""
import argparse, hashlib, json, shutil
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


class Weights:
    def __init__(self, folder):
        self.where = {}
        for f in sorted(Path(folder).glob("*.safetensors")):
            h = safe_open(f, "pt")
            for k in h.keys():
                self.where[k] = h

    def get(self, name):
        return self.where[name].get_tensor(name).to(torch.float32).numpy()

    def mlc(self, name):
        """MLC joins gate+up and q+k+v into one matrix each."""
        pre = name.rsplit(".", 2)[0]
        if name.endswith("gate_up_proj.weight"):
            return np.concatenate([self.get(f"{pre}.{p}_proj.weight") for p in ("gate", "up")])
        if name.endswith("qkv_proj.weight"):
            return np.concatenate([self.get(f"{pre}.{p}_proj.weight") for p in ("q", "k", "v")])
        return self.get(name)


def quantize(w):
    g = w.reshape(w.shape[0], -1, 32)
    scale = np.maximum(np.abs(g).max(-1), 1e-4) / 7
    q = np.clip(np.floor(g / scale[..., None] + 7 + 0.5), 0, 14).astype(np.uint32)
    q = q.reshape(w.shape[0], -1, 8)
    packed = np.zeros(q.shape[:2], np.uint32)
    for i in range(8):
        packed |= q[..., i] << np.uint32(4 * i)
    return packed, scale.astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prebuilt", required=True, help="folder with the base model's WebLLM files")
    ap.add_argument("--hf", required=True, help="Hugging Face folder of the model to convert")
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    pre, weights, cache = Path(a.prebuilt), Weights(a.hf), {}
    manifest = json.loads((pre / "tensor-cache.json").read_text())

    def tensor(rec):
        name = rec["name"]
        if name.endswith((".q_weight", ".q_scale")):
            base = name.rsplit(".", 1)[0] + ".weight"
            if base not in cache:
                cache[base] = dict(zip(("q_weight", "q_scale"), quantize(weights.mlc(base))))
            t = cache[base].pop(name.rsplit(".", 1)[1])
        else:
            t = weights.mlc(name).astype(np.float16)
        assert list(t.shape) == rec["shape"] and t.nbytes == rec["nbytes"], (name, t.shape, rec)
        return t

    if not a.check:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
    total = differ = 0
    worst = 0.0
    for shard in manifest["records"]:
        buf = bytearray(shard["nbytes"])
        theirs = np.memmap(pre / shard["dataPath"], np.uint8, "r") if a.check else None
        for rec in shard["records"]:
            data = tensor(rec)
            o, n = rec["byteOffset"], rec["nbytes"]
            buf[o : o + n] = data.tobytes()
            if a.check:
                got = np.frombuffer(theirs[o : o + n].tobytes(), data.dtype).reshape(data.shape)
                if data.dtype == np.uint32:
                    d = np.stack([np.abs(((data >> np.uint32(4 * i)) & 15).astype(np.int8) - ((got >> np.uint32(4 * i)) & 15).astype(np.int8)) for i in range(8)])
                    total += d.size; differ += int((d > 0).sum()); worst = max(worst, int(d.max()))
                else:
                    total += data.size; differ += int((data != got).sum())
        if not a.check:
            (out / shard["dataPath"]).write_bytes(buf)
            shard["md5sum"] = hashlib.md5(buf).hexdigest()
    if a.check:
        print(f"{total} values, {differ} differ ({differ / total:.2e}); largest 4-bit difference {worst}")
        return
    for f in ("tensor-cache.json", "ndarray-cache.json"):
        (out / f).write_text(json.dumps(manifest, indent=4))
    for f in ("mlc-chat-config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy(pre / f, out / f)
    print("wrote", out)


if __name__ == "__main__":
    main()
