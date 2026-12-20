// node --test: fast model first, strong model as backup (Experiment 2, step 6).
import { test } from "node:test";
import assert from "node:assert/strict";
import { askCascade, parseSignals, SIGNALS } from "../src/cascade.js";
import { buildSchema } from "../src/schema.js";
import { buildPrompt } from "../src/prompt.js";
import { loadBeingDB } from "../eval/node-beingdb.mjs";

const linked = loadBeingDB();
const RIGHT = "find P\nwhere\n  created_by(mandala, P)";
const OTHER = "find W\nwhere\n  created_by(W, P)";
const EMPTY = "find W\nwhere\n  created_by(W, tate)";
const BAD = "find W\nwhere\n  no_such_predicate(W, P)";

// Replies in order; [text, min logprob].
function model(...replies) {
  const calls = [];
  return {
    calls,
    options: { seed: 1 },
    async complete(messages, format, o) {
      const [text, min = -0.1] = [replies[calls.length]].flat();
      calls.push(o);
      return { text, ms: 10, usage: {}, finish: "stop", confidence: { min, mean: min, tokens: 5 } };
    },
  };
}

async function run(fast, strong, options = {}) {
  const { db } = await linked;
  const schema = buildSchema(db);
  return askCascade({ question: "q", generator: fast, strong, db, schema, prompt: buildPrompt(schema), maxRepairs: 2, repairPolicy: "proven-only", ...options });
}

test("signals are checked by name", () => {
  assert.deepEqual(parseSignals("disagree, failed"), ["failed", "disagree"]);
  assert.throws(() => parseSignals("failed,vibes"), /vibes/);
  assert.throws(() => parseSignals(""));
});

test("linked: a sound fast answer never reaches the strong model", async () => {
  const fast = model(RIGHT, RIGHT), strong = model();
  const r = await run(fast, strong);
  assert.equal(r.cascade.escalated, false);
  assert.equal(r.cascade.answeredBy, "fast");
  assert.equal(strong.calls.length, 0);
  assert.deepEqual(fast.calls.map((c) => c.seed), [1, 2]);
  assert.deepEqual(fast.calls.map((c) => c.temperature), [0, 0.7]);
  assert.equal(r.llmMs, 20);
});

test("linked: each warning sign escalates, and its time is counted", async () => {
  for (const [name, fast, calls] of [
    ["failed", model(BAD, BAD, BAD), 3],
    ["empty", model(EMPTY), 1],
    ["confidence", model([RIGHT, -1.5]), 1],
    ["disagree", model(RIGHT, OTHER), 2],
  ]) {
    const strong = model(RIGHT);
    const r = await run(fast, strong);
    assert.deepEqual(r.cascade.fired, [name]);
    assert.equal(r.cascade.answeredBy, "strong");
    assert.equal(fast.calls.length, calls, name);
    assert.equal(strong.calls.length, 1);
    assert.equal(r.cascade.modelCalls, calls + 1);
    assert.equal(r.llmMs, 10 * (calls + 1));
  }
});

test("linked: signals that are not asked for do not fire, and take no extra sample", async () => {
  const fast = model([EMPTY, -5]);
  const r = await run(fast, model(), { signals: ["failed"] });
  assert.equal(r.cascade.escalated, false);
  assert.equal(fast.calls.length, 1);
});

test("linked: the fast model may repair first, and the repaired reply's confidence counts", async () => {
  const r = await run(model([BAD, -3], RIGHT), model(), { signals: ["failed", "empty", "confidence"] });
  assert.equal(r.cascade.escalated, false);
  const now = await run(model(BAD), model(RIGHT), { fastRepairs: 0 });
  assert.deepEqual(now.cascade.fired, ["failed"]);
});

test("linked: a fast answer is kept when the strong model has none", async () => {
  const r = await run(model([RIGHT, -2]), model(BAD, BAD, BAD), { signals: ["confidence"] });
  assert.equal(r.cascade.escalated, true);
  assert.equal(r.cascade.answeredBy, "fast");
  assert.equal(r.outcome, "ok");
});

test("linked: the confidence signal refuses to run blind", async () => {
  const blind = { options: {}, complete: async () => ({ text: RIGHT, ms: 1, usage: {} }) };
  await assert.rejects(run(blind, model()), /token probabilities/);
  assert.equal(SIGNALS.length, 4);
});
