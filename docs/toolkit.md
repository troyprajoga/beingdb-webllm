# Benchmarking toolkit (dissertation artefact 1)

This fork extends John Moore's benchmark harness (`npm run benchmark`) into a
toolkit for comparing small local models on cost as well as accuracy. Every
measurement is taken on the user's own machine, in a real browser, through the
same pipeline as the chatbot.

## What the upstream harness already records

Checked against BeingDB/beingdb-webllm `39efac3` (1 Dec 2026):

| Need | Where it is recorded |
|---|---|
| Accuracy (overall, answerable, unsupported, fabricated) | `summary.json` → `counts` |
| Model load time (download vs cache, phases) | `run.json` → `model.load.loadMs`, `phases` |
| Prefill and decode tokens/s, TTFT, prompt tokens | `questions.jsonl` → `attempts[].timing`; medians in `summary.json` → `timing.model` |
| LLM time and BeingDB time, separately | `timing.llmMs` / `timing.dbMs` per question; `timing.model` / `timing.beingdb` in the summary |
| Repeat runs | `--runs N` (trials pooled in `summary.json`, per-question determinism) |
| Commit hashes (webllm, beingdb-wasm, BeingDB), dirty tree, WebLLM version | `run.json` → `provenance` |
| Browser, WebGPU adapter, chrome://gpu | `run.json` → `environment.observed.browser`, `chromeGpu` |

## Gaps this toolkit closes

| Gap | Status |
|---|---|
| **Real peak memory.** Only WebLLM's VRAM *estimate* and the JS heap were recorded. | **Done.** `resources.jsonl` samples system RAM and (NVIDIA) GPU memory, utilisation, power and temperature once a second, tagged by phase (idle / load / smoke / warmup / questions). `run.json` → `resources` gives peak and peak-above-idle. |
| **Windows host facts.** Provenance covered macOS/Linux only: no hardware model, power source, swap. | **Done.** Hardware model, OS build, AC/battery, power plan, GPU names and drivers, page-file (swap) use, and the GPU timeout `TdrDelay`. A warning is printed when `TdrDelay` is the 2 s default. |
| **One dot per model chart.** | **Done.** `npm run report` writes `report.html` (accuracy vs s/question, vs peak GPU memory, vs WebLLM estimate, vs load time) and `report.csv` (one row per model × machine × condition). |
| **Non-Chinese model sets.** The shipped matrix file was mostly Qwen. | **Done.** `eval/models/toolkit-pilot.json` (Llama 3.2 1B/3B, Gemma 2 2B, Phi-3.5-mini, SmolLM2 1.7B) and `eval/models/toolkit-quant.json` (Llama 3.2 1B/3B at q4f16, q4f32, q0f16) for Experiment 1. |
| Per-process memory (Chrome GPU process only) | Open. Samples are whole-machine; close other apps. |
| GPU memory on Apple Silicon / AMD / Intel | Open. Unified memory on Apple shows up as RAM; other GPUs get RAM only. |
| Energy per question | Partly: NVIDIA board power is sampled; no CPU/package power. |

## Running it (Windows, PowerShell)

Once per machine: see the Windows setup notes (execution policy, `core.autocrlf=false`
for beingdb-wasm, Chrome forced to the NVIDIA GPU, `TdrDelay` = 60).

```powershell
cd C:\Users\troyp\dev\beingdb-webllm
npm install
npm run link
npm test

$m = "Lenovo-83DF-i7-14650HX-RTX4060-32GB-Win11"
$q = "eval/questions-v4.json"

# 1. Probe (loads the model, one generation, no scoring): ~1 minute
npm run benchmark -- --model Llama-3.2-1B-Instruct-q4f16_1-MLC --questions $q --probe --machine $m

# 2. Full run, run-14 condition, 3 trials
npm run benchmark -- --model Llama-3.2-1B-Instruct-q4f16_1-MLC --questions $q --repair-policy proven-only --runs 3 --machine $m --condition toolkit-v1 --notes "TdrDelay-60"

# 3. Report over every complete run
npm run report
start eval\results\report\report.html
```

`--questions eval/questions-v4.json` is required: the default question file
targets an older dataset and the run stops as incompatible.

The pilot set in one go (each model is downloaded once, then cached):

```powershell
npm run benchmark:matrix -- --models eval/models/toolkit-pilot.json --questions $q --repair-policy proven-only --machine $m --condition toolkit-v1
```

Keep the browser window visible and the laptop on mains power during a run.

## Experiment 2, step 1: shorter prompt with schema pruning

Prompt variants live in `src/prompt-variants.js`; choose one with `--prompt`.

| Variant | What changes | Prompt size (dev mean) |
|---|---|---|
| `run14` (default) | nothing: the baseline prompt, byte for byte | 11,520 chars (~3,300 tokens) |
| `pruned` | the 5 type predicates on one line; the 8 predicates that best match the question in full (roles, description, example fact); every other predicate by name only | ~6,800 chars (59%) |
| `pruned-lean` | as `pruned`, without example facts, and the name list drops 1-fact predicates | ~5,600 chars (49%) |

Rules, few-shot examples, grammars and repair messages are unchanged, so a
difference comes from the schema part alone. The grammar still allows every
predicate, so a predicate listed by name only can still be used.

How predicates are chosen (`src/prune.js`, nothing learned): question word
stems against each predicate's name (weight 3), roles and description
(weight 1), weighted by rarity across predicates; names in the question that are
real atoms in the data (peter_donebauer) boost the predicates they occur in;
a small prior for predicates with many facts; and picks are greedy, a question
word already covered counting half as much each time, so "year" does not fill
the list with year_* predicates.

Offline check, no model (dev questions only): `npm run prune:check -- --verbose`.
At k=8 every predicate the 17 answerable dev references use is shown in full (22/22).

Dev/test split: `eval/splits/exp2.json`. `--split dev` runs the 20 tuning
questions; `--split test` (the 46 held-out ones) is refused unless `--final`
is added, which is only for the final scores. Dev runs are partial, so the
report needs `--include-partial`.

```powershell
npm run prompt:show -- --prompt pruned --question "Who funded Peter Donebauer?"
npm run benchmark -- --model Llama-3.2-3B-Instruct-q4f16_1-MLC --questions $q --split dev --prompt pruned --repair-policy proven-only --context-window 6144 --machine $m --condition exp2-s1-pruned
npm run report -- --include-partial
```

## Experiment 2, step 2: retrieved few-shot examples

`pruned-dyn` and `pruned-dyn-plus` use the `pruned` system message unchanged and
change only the examples:

| Variant | Fixed examples | Retrieved per question |
|---|---|---|
| `pruned` | all 15 | 0 |
| `pruned-dyn` | the 3 UNSUPPORTED ones | 6 |
| `pruned-dyn-plus` | all 15 | 4 |

Retrieval (`src/retrieve.js`) is TF-IDF cosine over word stems with names, years,
numbers and quoted text masked; the most similar example goes last. The pool is
the 20 dev questions only (`eval/splits/exp2-dev-examples.json`, written by
`node eval/scripts/make-dev-examples.mjs`), and a question never retrieves itself
(leave-one-out), so on dev each question has a pool of 19. Each question record
lists the retrieved ids and scores under `prompt.retrievedExamples`.

## Experiment 2, step 3: refusing unsupported questions

Three variants, each on top of `pruned-dyn-plus`:

| Variant | More refusal examples | Schema-gap note |
|---|---|---|
| `pruned-ref-ex` | yes | no |
| `pruned-ref-note` | no | yes |
| `pruned-ref` | yes | yes |

- Refusal examples: 3 more fixed ones (a condition on a count, twice; a property no
  predicate records), and the retrieved examples always include the most similar
  unsupported dev question (leave-one-out).
- Schema-gap note (`src/gaps.js`): question words that no predicate's name, roles or
  description mentions are listed after the question, e.g. `(No predicate mentions: price.)`.
  Examples get the same note, and one rule explains it. It is computed from the live
  pack; the only word list is general English. The words found are recorded in
  `prompt.gaps`.

## Experiment 2, step 4: how decoding is constrained

`--grammar` sets the decoding constraint; the prompt does not change.

| Mode | What the model can write |
|---|---|
| `none` | free text, parsed afterwards |
| `base` (default) | a query in the DSL's shape with real predicate names, or UNSUPPORTED; every run before step 4 used this |
| `strict` | as `base`, but names must exist in the data and the first clause must be a predicate |

`strict` allows a name at any atom position, not only where it occurs, so BeingDB can
still prove and repair swapped arguments. It cannot express a name the data does not
have, so a question about an unknown name must be refused or will use another name.

## Experiment 2, step 5: repair and voting

`--votes <n>` asks each question n times and keeps the most common BeingDB result
(`src/vote.js`). Candidate 1 is the usual greedy one; the others are sampled at
`--vote-temperature` (0.7) with seeds seed+1, seed+2, ... Use it with
`--repair-policy db-guided`, which also asks the model again when BeingDB proves an
empty result wrong.

- Votes compare returned rows, not query text; names and order do not matter, columns do.
- Candidates that fail or return nothing (or a count of 0) have no vote.
- Refusing needs more votes than all answers together. Ties go to the earlier candidate.
- Every candidate is recorded and scored under `voting.candidates`, so the result for
  fewer votes can be read off the same run (candidates 1..k are the k-vote run).

Votes reuse the prompt: WebLLM's cache is cut back to just before the question
(`rewindTo` in `src/generator.js`), so an extra vote takes ~0.6 s instead of ~5.5 s here.
Each run first checks that a reused prompt gives the same greedy reply as a full read
and turns reuse off if not (`model.promptReuse` in run.json).

## Experiment 2, step 6: fast model first

`--escalate-to <model>` makes `--model` answer first and passes the question to the
second model only when a warning sign fires (`src/cascade.js`). Both models stay loaded.

| `--escalate-on` | Fires when |
|---|---|
| `failed` | the fast model has no valid query after its repairs |
| `empty` | BeingDB returned nothing, or a count of 0 |
| `confidence` | a token of the final reply had a log probability below `--min-logprob` (write `--min-logprob=-1`) |
| `disagree` | a second, sampled reply gives another result; only asked when nothing else fired |

- The second model's answer stands, unless it has no valid query and the fast model does.
- `--fast-repairs 0` passes the question on at the first BeingDB error.
- Each question records `cascade.escalated`, `cascade.fired`, `cascade.answeredBy`, and each
  model's own answer, score and time under `cascade.models`.
- Token probabilities: WebLLM divides by the temperature first, so at temperature 0 they are
  all 1. With `confidence` on, the greedy reply is taken at temperature 1 with a tiny top-p.

```
npm run benchmark -- --model gemma-2-2b-it-q4f16_1-MLC \
  --escalate-to Llama-3.2-3B-Instruct-q4f16_1-MLC --escalate-on failed,empty,confidence \
  --prompt pruned-ref --repair-policy proven-only --context-window 6144 \
  --questions eval/questions-v4.json --split dev
```

## Experiment 2: fresh check for wrong refusals

`eval/probe-refusals.json` has 26 questions outside the Experiment 2 split: 19 answerable
ones, mostly worded with terms no predicate mentions, and 7 unsupported ones. It is
generated by `node eval/scripts/make-probe-refusals.mjs` (`--review` prints every answer),
which stops if a question repeats a dev or held-out one. A person checked every label:
3 of the 29 questions first written were rejected (pa11, pa13, pa16; kept in the script
with the reason), and pa22 is scored on works only. Run it with
`--questions eval/probe-refusals.json`.

It is a stress test of the schema-gap note, not a sample of typical questions: the note
fires on 18 of the 19 answerable ones. Llama 3.2 3B, proven-only repairs:

| Variant | Answerable correct | Wrongly refused | Unsupported refused |
|---|---|---|---|
| `pruned-dyn-plus` | 7/19 | 2/19 | 4/7 |
| `pruned-ref-ex` (more refusal examples) | 7/19 | 4/19 | 4/7 |
| `pruned-ref` (examples and note) | 0/19 | 15/19 | 7/7 |

The note makes the model refuse ordinary synonyms ("bankrolled", "lengthy").

## Experiment 2: fine-tuned models (LoRA)

A reference point for prompt tuning: Llama 3.2 1B and 3B fine-tuned on synthetic pairs built
from this database, then run in the browser with a short prompt (`--prompt tuned`, about 700
tokens, no retrieved examples). Scripts are in `eval/finetune/`. Models, training data and
runs stay outside git.

1. `make-data.mjs` writes 5,109 question and query pairs (4,909 for training, 200 for
   validation). Every query is run in BeingDB. Rows that match a dev, held-out or probe
   question, by conditions or by wording, are dropped.
2. `train.py` trains LoRA adapters (rank 16, learning rate 2e-4, 2 epochs) and merges them.
   On an RTX 4060 laptop GPU (8 GB) the 1B took 54 minutes and the 3B 168 minutes. The 3B
   used 4-bit base weights, batch 2 and 4 accumulation steps.
3. `to_mlc.py` writes the merged model in WebLLM's format, using the base model's shard
   layout. `src/local-models.js` registers the results, served from `vendor/models/`.

```powershell
# in the folder that holds models/, data/, runs/ and mlc/
python train.py --model models/Llama-3.2-3B-Instruct --data data --out runs/3b --four-bit --batch 2 --accum 4
python to_mlc.py --prebuilt mlc/base-3b --hf runs/3b/merged --out mlc/tuned-3b
```

All rows: proven-only repairs, 6,144-token context, q4f16_1, one run each.

| Model and prompt | Dev | Probe | Wrongly refused (probe) | Median s per question (dev) |
|---|---|---|---|---|
| 1B fine-tuned, `tuned` | 13/20 | 18/26 | 0/19 | 0.7 |
| 3B fine-tuned, `tuned` | 15/20 | 22/26 | 0/19 | 1.8 |
| 3B untuned, `tuned` | 3/20 | 7/26 | 19/19 | 1.7 |
| 3B untuned, `pruned-dyn-plus` | 13/20 | 11/26 | 2/19 | 5.1 |

The models were trained on this one database, so they are not expected to work on another
without retraining.

## Experiment 2: final test

The 46 held-out questions, run once per setup on 20 December 2026 after tuning had finished
(`--split test --final`). Llama 3.2 3B q4f16_1, proven-only repairs, 6,144-token context,
BeingDB 0.5.8, RTX 4060 laptop GPU. No setup in this table should be tuned further against
these questions.

| Setup | Correct | Easy | Medium | Hard | Unsupported | Median s per question |
|---|---|---|---|---|---|---|
| Baseline, `run14` | 27/46 | 10/12 | 9/17 | 2/9 | 6/8 | 8.5 |
| Chosen prompt, `pruned-dyn-plus` | 27/46 | 8/12 | 13/17 | 1/9 | 5/8 | 5.1 |
| Fine-tuned 3B, `tuned` | 29/46 | 11/12 | 11/17 | 3/9 | 4/8 | 1.8 |

Accuracy is the same within chance (exact McNemar test: fine-tuned against chosen prompt,
8 gained, 6 lost, p = 0.79; chosen prompt against baseline, 5 gained, 5 lost, p = 1). The
gain is time: about 1.7 times faster with the chosen prompt and 4.7 times with the
fine-tuned model. The higher dev and probe scores of the fine-tuned model did not carry
over in full.

The baseline row is the held-out part of the same day's 66-question run below. Earlier
baseline runs (7 November to 2 December, older Chrome and BeingDB) scored 28/46 on the same
questions at 9.5 to 10.7 s.

## Quantisation

All 66 questions, 20 December 2026, proven-only repairs, 6,144-token context, one run each.
This is a measurement, not tuning. `q4` means 4-bit weights and `q0` unquantised 16-bit
weights; `f16` and `f32` are the precision of the calculation. Memory is the peak GPU memory
above idle.

| Model and prompt | Precision | Correct | Answerable | Unsupported | Median s per question | GPU memory |
|---|---|---|---|---|---|---|
| Llama 3B, `run14` | q4f16 | 39/66 | 31/55 | 8/11 | 8.5 | 2.9 GB |
| Llama 3B, `run14` | q4f32 | 42/66 | 34/55 | 8/11 | 13.4 | 3.8 GB |
| Llama 1B, `run14` | q4f16 | 5/66 | 2/55 | 3/11 | 3.5 | 1.2 GB |
| Llama 1B, `run14` | q0f16 | 19/66 | 17/55 | 2/11 | 3.8 | 2.9 GB |
| Fine-tuned 1B, `tuned` | q4f16 | 41/66 | 36/55 | 5/11 | 0.8 | 1.2 GB |
| Fine-tuned 1B, `tuned` | q0f16 | 43/66 | 38/55 | 5/11 | 0.9 | 2.9 GB |

- 4-bit weights cost the untuned 1B accuracy (exact McNemar p = 0.001). For the fine-tuned
  1B the difference is within chance (p = 0.63).
- The two 3B rows both have 4-bit weights and differ only in calculation precision; that
  difference is within chance (p = 0.45). WebLLM 0.2.89 has no 16-bit Llama 3.2 3B, so the
  effect of 4-bit weights on the 3B is not measured.
- The 1B and the fine-tuned 1B used different prompts, so compare rows within a model.

To convert a q0f16 model, pass `to_mlc.py` a `--prebuilt` folder holding MLC's
`mlc-chat-config.json`, tokenizer files and `ndarray-cache.json`, with a copy of the last one
named `tensor-cache.json`. Converting the untouched 1B this way gives files identical to
MLC's (all 49 checksums match).
