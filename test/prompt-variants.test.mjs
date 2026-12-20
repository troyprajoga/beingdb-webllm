// node --test: Experiment 2 prompt variants, schema pruning and the dev/test split.
import { test } from "node:test";
import assert from "node:assert/strict";
import { buildSchema } from "../src/schema.js";
import { buildPrompt } from "../src/prompt.js";
import { buildPromptVariant, needsPool, variantNames } from "../src/prompt-variants.js";
import { stem } from "../src/prune.js";
import { splitIds } from "../eval/scripts/lib/split.mjs";
import { loadSuite } from "../eval/scripts/lib/suite.mjs";
import { loadBeingDB } from "../eval/node-beingdb.mjs";

const linked = loadBeingDB();

test("stemming joins inflected forms", () => {
  assert.equal(stem("funded"), stem("funds"));
  assert.equal(stem("created"), stem("creates"));
  assert.equal(stem("taught"), stem("teaching"));
  assert.equal(stem("made"), stem("making"));
  assert.equal(stem("exhibited"), stem("exhibits"));
});

test("linked: run14 variant is byte-identical to the baseline prompt", async () => {
  const { db } = await linked;
  const schema = buildSchema(db);
  const base = buildPrompt(schema);
  const v = buildPromptVariant(schema, "run14", { db });
  assert.equal(v.system, base.system);
  assert.deepEqual(v.messages("Who created Mandala?"), base.messages("Who created Mandala?"));
  assert.equal(v.format.grammar, base.format.grammar);
  assert.equal(v.version, "nl2dsl-prompt/run14");
});

test("linked: pruned variants are shorter, deterministic and keep examples, grammar and the question", async () => {
  const { db } = await linked;
  const schema = buildSchema(db);
  const base = buildPrompt(schema);
  const q = "Who funded Peter Donebauer?";
  let previous = Infinity;
  for (const name of variantNames().filter((n) => !["run14", "tuned"].includes(n) && !needsPool(n))) {
    const v = buildPromptVariant(schema, name, { db });
    const m = v.messages(q);
    assert.ok(v.charsFor(q) < 0.65 * base.chars, `${name}: ${v.charsFor(q)} chars`);
    assert.ok(v.charsFor(q) < previous, `${name} should be shorter than the previous variant`);
    previous = v.charsFor(q);
    assert.deepEqual(m.slice(1), base.messages(q).slice(1), "few-shot examples and question unchanged");
    assert.equal(v.format.grammar, base.format.grammar, "the grammar still allows every predicate");
    assert.deepEqual(v.messages(q), m, "same question, same prompt");
    const picked = v.selection(q).map((s) => s.name);
    assert.equal(picked.length, 8);
    assert.equal(picked[0], "funded_by");
    assert.match(m[0].content, /^funded_by\(Recipient, Funder\): /m);
    // Every predicate is still named somewhere in the system message.
    for (const p of schema.meta.predicates.filter((p) => p.count >= 2)) assert.ok(m[0].content.includes(p.name), `${name}: ${p.name} missing`);
  }
});

test("dev/test split: 20 dev, 46 test, test needs --final", () => {
  const suite = loadSuite("eval/questions-v4.json");
  const dev = splitIds("dev", suite.items);
  assert.equal(dev.length, 20);
  assert.throws(() => splitIds("test", suite.items), /--final/);
  const testIds = splitIds("test", suite.items, { final: true });
  assert.equal(testIds.length, 46);
  assert.equal(new Set([...dev, ...testIds]).size, 66);
});
