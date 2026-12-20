// node --test: refusal prompts and schema gaps (Experiment 2, step 3).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { buildSchema } from "../src/schema.js";
import { EXAMPLES } from "../src/prompt.js";
import { buildPromptVariant, REFUSAL_EXAMPLES } from "../src/prompt-variants.js";
import { buildGapFinder } from "../src/gaps.js";
import { buildRetriever, normaliseQuestion } from "../src/retrieve.js";
import { loadSuite } from "../eval/scripts/lib/suite.mjs";
import { POOL_FILE } from "../eval/scripts/make-dev-examples.mjs";
import { loadBeingDB } from "../eval/node-beingdb.mjs";

const linked = loadBeingDB();
const pool = JSON.parse(readFileSync(POOL_FILE, "utf8")).examples;
const refuses = (e) => e.a.startsWith("UNSUPPORTED");

test("refusal examples are not benchmark questions, nor near-copies of one", () => {
  const { items } = loadSuite("eval/questions-v4.json");
  const r = buildRetriever(items.map((i) => ({ id: i.id, q: i.question, a: "" })));
  for (const e of REFUSAL_EXAMPLES) {
    assert.ok(!items.some((i) => normaliseQuestion(i.question) === normaliseQuestion(e.q)), e.q);
    assert.ok(r.select(e.q, 1)[0].score < 0.8, `${e.q} is too close to a benchmark question`);
  }
});

test("linked: gaps are the words no predicate mentions", async () => {
  const { db } = await linked;
  const gaps = buildGapFinder(buildSchema(db).meta);
  assert.deepEqual(gaps("What price did Tape Tape sell for?"), ["price"]);
  assert.deepEqual(gaps("What colour is Mandala?"), ["colour"]);
  assert.deepEqual(gaps("Who created Mandala?"), []);
  assert.deepEqual(gaps('Which venues with "zebra" in their name have shown work?'), []);
});

test("linked: refusal variants differ from pruned-dyn-plus only as described", async () => {
  const { db } = await linked;
  const schema = buildSchema(db);
  const make = (n) => buildPromptVariant(schema, n, { db, pool });
  const base = make("pruned-dyn-plus"), ex = make("pruned-ref-ex"), note = make("pruned-ref-note"), both = make("pruned-ref");
  const strip = (m) => m.map((x) => ({ ...x, content: x.content.replace(/\n\(No predicate mentions: .*\)$/, "") }));
  for (const p of pool) {
    assert.equal(ex.messages(p.q)[0].content, base.messages(p.q)[0].content);
    assert.deepEqual(strip(note.messages(p.q)).slice(1), base.messages(p.q).slice(1));
    assert.deepEqual(strip(both.messages(p.q)).slice(1), ex.messages(p.q).slice(1));
    for (const v of [ex, note, both]) {
      assert.ok(!v.examplesFor(p.q).some((e) => e.id === p.id), `${p.id} shown its own answer`);
      assert.equal(v.format.grammar, base.format.grammar);
    }
    for (const v of [ex, both]) assert.ok(v.examplesFor(p.q).some(refuses), `${p.id}: no refusal retrieved`);
  }
  assert.equal(ex.fixedExamples, EXAMPLES.length + REFUSAL_EXAMPLES.length);
});
