// npm run benchmark -- --model <WebLLM model id> [options]   (see --help)
import { parseArgs } from "node:util";
import { pathToFileURL } from "node:url";
import { runBenchmark, DEFAULTS } from "./lib/runner.mjs";
import { resolveRepairPolicy } from "../../src/pipeline.js";

export const OPTIONS = {
  model: { type: "string" },
  runs: { type: "string" },
  browser: { type: "string" },
  "executable-path": { type: "string" },
  "browser-arg": { type: "string", multiple: true },
  profile: { type: "string" },
  port: { type: "string" },
  questions: { type: "string" },
  ids: { type: "string" },
  split: { type: "string" },
  final: { type: "boolean" },
  prompt: { type: "string" },
  grammar: { type: "string" },
  votes: { type: "string" },
  "vote-temperature": { type: "string" },
  confidence: { type: "boolean" },
  "escalate-to": { type: "string" },
  "escalate-on": { type: "string" },
  "min-logprob": { type: "string" },
  "fast-repairs": { type: "string" },
  output: { type: "string" },
  seed: { type: "string" },
  temperature: { type: "string" },
  "repair-temperature": { type: "string" },
  "top-p": { type: "string" },
  "max-tokens": { type: "string" },
  "repetition-penalty": { type: "string" },
  "repair-attempts": { type: "string" },
  "repair-policy": { type: "string" },
  "db-guided-repair": { type: "boolean" },
  "question-timeout": { type: "string" },
  "context-window": { type: "string" },
  machine: { type: "string" },
  notes: { type: "string" },
  condition: { type: "string" },
  warmup: { type: "boolean" },
  headed: { type: "boolean" },
  headless: { type: "boolean" },
  cold: { type: "boolean" },
  probe: { type: "boolean" },
  "allow-software-gpu": { type: "boolean" },
  help: { type: "boolean", short: "h" },
};

export const HELP = `Options (defaults reproduce the run-8 baseline configuration):
  --model <id>              WebLLM prebuilt model id (required; list: npm run models)
  --runs <n>                repeat the whole evaluation n times with the loaded model [${DEFAULTS.runs}]
  --machine "<label>"       your description of the machine, e.g. "MacBook Pro M4 Max 64GB"
  --notes "<text>"          free-text note stored with the run
  --condition <name>        experimental-condition label [${DEFAULTS.condition}]
  --browser <name>          chrome | chrome-beta | chrome-canary | edge | edge-beta | chromium [${DEFAULTS.browser}]
  --executable-path <path>  any other Chromium-based browser binary
  --browser-arg <arg>       extra browser flag (repeatable), e.g. --browser-arg=--enable-unsafe-webgpu
  --profile <dir>           browser profile (model cache) [~/.cache/beingdb-webllm/browser-profiles/<browser>]
  --port <n>                local server port; keep it fixed so the model cache is reused [${DEFAULTS.port}]
  --questions <path>        question file [eval/questions.json = suite rewind-nl2dsl-v1]
  --ids <e01,m02,...>       run only these questions (marks the run partial)
  --split dev|test          Experiment 2 split (eval/splits/exp2.json): dev = the 20 tuning questions;
                            test = the 46 held-out ones, refused unless --final is also given
  --final                   confirm a --split test run (final scores only, after tuning)
  --prompt <variant>        prompt variant: run14 (baseline), pruned, pruned-lean,
                            pruned-dyn, pruned-dyn-plus (retrieved dev examples),
                            pruned-ref-ex, pruned-ref-note, pruned-ref (refusals) [run14]
                            (src/prompt-variants.js; see: node eval/show-prompt.mjs --prompt <variant>)
  --grammar <mode>          decoding constraint: none, base (DSL shape, real predicates), strict
                            (base, and only names that exist in the data) [base]
  --votes <n>               ask n times and keep the most common BeingDB result (src/vote.js) [1]
  --vote-temperature <x>    temperature of candidates 2..n (candidate 1 is the usual greedy one) [0.7]
  --confidence              record token probabilities for each candidate (with --votes)
  --escalate-to <id>        cascade: --model answers first, this model answers when a warning sign
                            fires (src/cascade.js); both stay loaded
  --escalate-on <list>      warning signs: failed,empty,confidence,disagree [all]
  --min-logprob=<x>         threshold of the confidence sign (negative, so keep the "=") [-1]
  --fast-repairs <n>        repairs the fast model may use before it counts as failed [--repair-attempts]
  --output <dir>            where run directories are written [eval/results/benchmarks]
  --seed <n>                [${DEFAULTS.seed}]
  --temperature <x>         first-attempt temperature [${DEFAULTS.temperature}]
  --repair-temperature <x>  [${DEFAULTS.repairTemperature}]
  --top-p <x>               [model default]
  --max-tokens <n>          [${DEFAULTS.maxTokens}]
  --repetition-penalty <x>  [${DEFAULTS.repetitionPenalty}]
  --repair-attempts <n>     [${DEFAULTS.repairAttempts}]
  --repair-policy <p>       how replies are repaired (same prompt, model and decoding) [${DEFAULTS.repairPolicy}]
                              model        BeingDB.query; errors go back to the model (run 9)
                              db-guided    BeingDB.diagnose + proven repairs; the model repairs invalid
                                           queries and empty results BeingDB proves wrong (run 10)
                              proven-only  BeingDB.diagnose + proven repairs, then run 9's path; an
                                           empty result never triggers a model call (run 11)
  --db-guided-repair        same as --repair-policy db-guided
  --question-timeout <s>    abort the run if one question takes longer [${DEFAULTS.questionTimeout}]
  --context-window <n>      KV-cache size in tokens passed to WebLLM [model default, 4096]; the prompt plus
                            repairs needs ~4,000-4,500 tokens depending on the tokenizer
  --warmup                  compile both grammars and run 2 example questions before timing
  --cold                    delete this model from the browser cache first (measures a cold download)
  --probe                   only check compatibility, load the model and run one smoke generation
  --headless                run the browser headless (not recommended: WebGPU may be missing or software)
  --headed                  run with a visible window (the default)
  --allow-software-gpu      do not fail on a software/fallback WebGPU adapter`;

const num = (v) => (v === undefined ? undefined : Number(v));

export function toOptions(values) {
  const o = {
    model: values.model,
    runs: num(values.runs),
    browser: values.browser,
    executablePath: values["executable-path"],
    browserArgs: values["browser-arg"],
    profile: values.profile,
    port: num(values.port),
    questions: values.questions,
    ids: values.ids,
    split: values.split,
    final: values.final,
    promptVariant: values.prompt,
    grammar: values.grammar,
    votes: num(values.votes),
    voteTemperature: num(values["vote-temperature"]),
    confidence: values.confidence,
    escalateTo: values["escalate-to"],
    escalateOn: values["escalate-on"],
    minLogprob: num(values["min-logprob"]),
    fastRepairs: num(values["fast-repairs"]),
    output: values.output,
    seed: num(values.seed),
    temperature: num(values.temperature),
    repairTemperature: num(values["repair-temperature"]),
    topP: num(values["top-p"]),
    maxTokens: num(values["max-tokens"]),
    repetitionPenalty: num(values["repetition-penalty"]),
    repairAttempts: num(values["repair-attempts"]),
    repairPolicy:
      values["repair-policy"] === undefined && !values["db-guided-repair"]
        ? undefined
        : resolveRepairPolicy({ repairPolicy: values["repair-policy"], dbGuided: values["db-guided-repair"] }),
    questionTimeout: num(values["question-timeout"]),
    contextWindow: num(values["context-window"]),
    machine: values.machine,
    notes: values.notes,
    condition: values.condition,
    warmup: values.warmup,
    headless: values.headless && !values.headed,
    cold: values.cold,
    probe: values.probe,
    allowSoftwareGpu: values["allow-software-gpu"],
  };
  for (const [k, v] of Object.entries(o)) if (typeof v === "number" && !Number.isFinite(v)) throw new Error(`--${k}: not a number`);
  if (o.seed !== undefined && !Number.isInteger(o.seed)) throw new Error("--seed must be an integer");
  if (o.contextWindow !== undefined && !(Number.isInteger(o.contextWindow) && o.contextWindow >= 1024)) throw new Error("--context-window must be an integer >= 1024");
  if (o.votes !== undefined && !(Number.isInteger(o.votes) && o.votes >= 1)) throw new Error("--votes must be a positive integer");
  if (o.runs !== undefined && !(Number.isInteger(o.runs) && o.runs >= 1)) throw new Error("--runs must be a positive integer");
  return Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined));
}

// Ctrl-C finishes the current question, writes the partial run and closes the browser.
export function interruptSignal() {
  const controller = new AbortController();
  process.on("SIGINT", () => {
    if (controller.signal.aborted) process.exit(130);
    console.log("\nInterrupt: finishing the current question, then saving (Ctrl-C again to quit immediately)…");
    controller.abort();
  });
  return controller.signal;
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  let values;
  try {
    ({ values } = parseArgs({ options: OPTIONS, strict: true }));
  } catch (e) {
    console.error(`${e.message}\n\n${HELP}`);
    process.exit(64);
  }
  if (values.help) {
    console.log(`npm run benchmark -- --model <id> [options]\n\n${HELP}`);
    process.exit(0);
  }
  let opts;
  try {
    opts = toOptions(values);
  } catch (e) {
    console.error(`error: ${e.message}`);
    process.exit(64);
  }
  try {
    const { status } = await runBenchmark(opts, { signal: interruptSignal() });
    process.exit(status === "complete" || status === "probe_ok" ? 0 : status === "incompatible" || status === "model_load_failed" ? 2 : 1);
  } catch (e) {
    console.error(`error: ${e.message}`);
    process.exit(e.status === "setup_failed" ? 64 : 1);
  }
}
