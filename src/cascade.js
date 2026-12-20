// Fast model first, strong model as backup (Experiment 2, step 6).
//
// The fast model answers through the normal pipeline, its own repairs included.
// The question goes to the strong model only when a warning sign fires:
//   failed      no valid query (after the fast model's repairs)
//   empty       BeingDB returned nothing, or a count of 0
//   confidence  a token of the accepted reply had a log probability below minLogprob
//   disagree    a second, sampled reply gives another result (one extra cheap call)
// None of them looks at the question or at a reference answer.
import { ask } from "./pipeline.js";
import { ballot } from "./vote.js";

export const CASCADE_VERSION = "cascade/1";
export const SIGNALS = ["failed", "empty", "confidence", "disagree"];

export function parseSignals(value) {
  const list = (Array.isArray(value) ? value : String(value).split(",")).map((s) => s.trim()).filter(Boolean);
  const unknown = list.filter((s) => !SIGNALS.includes(s));
  if (!list.length || unknown.length) throw new Error(`escalation signals must be some of ${SIGNALS.join(", ")}${unknown.length ? `, not '${unknown.join(", ")}'` : ""}`);
  return SIGNALS.filter((s) => list.includes(s));
}

// Same options as ask(), plus:
//   generator        the fast model
//   strong           the strong model's generator
//   signals          which warning signs escalate
//   minLogprob       threshold of the confidence signal
//   fastRepairs      repairs the fast model may use (default: maxRepairs)
// Returns the accepted run with the time of every call, and `cascade`.
export async function askCascade({ generator, strong, signals = SIGNALS, minLogprob = -1, sampleTemperature = 0.7, maxRepairs, fastRepairs = maxRepairs, ...options }) {
  const t0 = performance.now();
  const seed = generator.options?.seed ?? 1;
  const from = (i) => ({ complete: (m, f, o) => generator.complete(m, f, { ...o, seed: seed + i, rewind: true }) });
  const fast = await ask({ ...options, generator: from(0), maxRepairs: fastRepairs });
  const first = ballot(fast);
  const confidence = fast.attempts.at(-1).confidence ?? null;
  const fired = [];
  if (signals.includes("failed") && first.kind === "failed") fired.push("failed");
  if (signals.includes("empty") && first.kind === "empty") fired.push("empty");
  if (signals.includes("confidence")) {
    if (!confidence) throw new Error("the confidence signal needs token probabilities from the fast model");
    if (confidence.min < minLogprob) fired.push("confidence");
  }
  // The second sample costs time, so ask for it only if nothing has fired yet.
  let sample = null;
  if (signals.includes("disagree") && !fired.length) {
    sample = await ask({ ...options, generator: from(1), temperature: sampleTemperature, maxRepairs: 0 });
    const second = ballot(sample);
    if (second.kind !== first.kind || second.key !== first.key) fired.push("disagree");
  }
  const strongRun = fired.length ? await ask({ ...options, generator: strong, maxRepairs }) : null;
  // The strong model's answer stands, unless it has none and the fast model does.
  const answeredBy = strongRun && !(strongRun.outcome === "failed" && fast.outcome !== "failed") ? "strong" : "fast";
  const runs = [fast, sample, strongRun].filter(Boolean);
  const sum = (f) => runs.reduce((n, r) => n + f(r), 0);
  return {
    ...(answeredBy === "strong" ? strongRun : fast),
    llmMs: sum((r) => r.llmMs),
    dbMs: sum((r) => r.dbMs),
    totalMs: performance.now() - t0,
    cascade: { version: CASCADE_VERSION, signals, minLogprob, fastRepairs, escalated: !!strongRun, fired, answeredBy, confidence, modelCalls: sum((r) => r.calls.model), runs: { fast, sample, strong: strongRun } },
  };
}
