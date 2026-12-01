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
