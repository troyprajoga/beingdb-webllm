// node --test: retrieved few-shot examples (Experiment 2, step 2).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { buildSchema } from "../src/schema.js";
import { EXAMPLES } from "../src/prompt.js";
import { buildPromptVariant, variantNames } from "../src/prompt-variants.js";
import { buildRetriever, features } from "../src/retrieve.js";
import { splitIds } from "../eval/scripts/lib/split.mjs";
import { loadSuite } from "../eval/scripts/lib/suite.mjs";
import { devExamples, POOL_FILE } from "../eval/scripts/make-dev-examples.mjs";
import { loadBeingDB } from "../eval/node-beingdb.mjs";

const linked = loadBeingDB();
const pool = JSON.parse(readFileSync(POOL_FILE, "utf8")).examples;
const suite = loadSuite("eval/questions-v4.json");
const dynamic = variantNames().filter((n) => n.startsWith("pruned-dyn"));

test("the example pool is exactly the dev questions, no held-out one", () => {
  assert.deepEqual(pool, devExamples());
  const held = suite.items.filter((i) => splitIds("test", suite.items, { final: true }).includes(i.id));
  for (const h of held) assert.ok(!pool.some((p) => p.id === h.id || p.q === h.question), h.id);
});

test("names, years, numbers and quoted text are masked", () => {
  assert.deepEqual(features("Who funded Peter Donebauer?"), ["who", "fund", "<name>"]);
  assert.deepEqual(features("Who curated Scratch Video Volume 1?"), ["who", "curat", "<name>"]);
  assert.ok(features("Which works created before 1980 exist?").includes("<year>"));
  assert.ok(features('Venues with "video" in their name').includes("<text>"));
});

test("leave-one-out: a question never retrieves itself, whatever its case or punctuation", () => {
  const r = buildRetriever(pool);
  for (const p of pool)
    for (const q of [p.q, p.q.toUpperCase(), ` ${p.q.replace(/[?.]/g, "")} `]) {
      const got = r.select(q, pool.length);
      assert.equal(got.length, pool.length - 1);
      assert.ok(!got.some((e) => e.id === p.id), p.id);
    }
});

test("linked: dynamic variants never show the question's own query; schema part and grammar are pruned's", async () => {
  const { db } = await linked;
  const schema = buildSchema(db);
  const pruned = buildPromptVariant(schema, "pruned", { db });
  assert.throws(() => buildPromptVariant(schema, "pruned-dyn", { db }), /example pool/);
  for (const name of dynamic) {
    const v = buildPromptVariant(schema, name, { db, pool });
    for (const p of pool) {
      const m = v.messages(p.q);
      assert.equal(m[0].content, pruned.messages(p.q)[0].content);
      assert.equal(m.at(-1).content, p.q);
      assert.equal(m.filter((x) => x.role === "user" && x.content === p.q).length, 1, `${name} ${p.id}: question shown as an example`);
      assert.ok(!m.some((x) => x.role === "assistant" && x.content === p.a), `${name} ${p.id}: own answer shown`);
      assert.deepEqual(v.messages(p.q), m);
      for (const e of EXAMPLES.filter((e) => e.a.startsWith("UNSUPPORTED"))) assert.ok(m.some((x) => x.content === e.q), "fixed refusals kept");
      assert.equal(m.at(-3).content, v.examplesFor(p.q)[0].q, "most similar example is last");
    }
    assert.equal(v.format.grammar, pruned.format.grammar);
  }
});
