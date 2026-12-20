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
