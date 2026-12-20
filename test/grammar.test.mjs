// node --test: decoding grammars, checked with WebLLM's own grammar engine (Experiment 2, step 4).
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { buildSchema } from "../src/schema.js";
import { EXAMPLES } from "../src/prompt.js";
import { buildGrammar, packAtoms } from "../src/grammar.js";
import { buildPromptVariant, withGrammar, REFUSAL_EXAMPLES } from "../src/prompt-variants.js";
import { POOL_FILE } from "../eval/scripts/make-dev-examples.mjs";
import { loadBeingDB } from "../eval/node-beingdb.mjs";

const linked = loadBeingDB();
const pool = JSON.parse(readFileSync(POOL_FILE, "utf8")).examples;
// The grammar engine looks for a global require , __dirname and __filename in Node.
globalThis.require ??= createRequire(import.meta.url);
globalThis.__dirname ??= import.meta.dirname;
globalThis.__filename ??= import.meta.filename;

// accepts(text): is the whole text a complete reply under this grammar?
async function acceptor(ebnf) {
  await import("@mlc-ai/web-xgrammar"); // a UMD bundle: in Node it only sets globalThis.xgrammar
  const { Grammar, Testings } = globalThis.xgrammar;
  const grammar = await Grammar.fromEBNF(ebnf);
  return (text) => Testings.isGrammarAcceptString(grammar, text);
}

test("linked: the strict grammar accepts every example and dev reference, and only real names", async () => {
  const { db } = await linked;
  const { meta } = buildSchema(db);
  const atoms = packAtoms(db, meta);
  const strict = await acceptor(buildGrammar(meta, { atoms }));
  const base = await acceptor(buildGrammar(meta));
  for (const e of [...EXAMPLES, ...REFUSAL_EXAMPLES, ...pool]) {
    assert.ok(await base(e.a), `base: ${e.q}`);
    assert.ok(await strict(e.a), `strict: ${e.q}`);
  }
  // Every name, 8 per query (one acceptance check costs ~70 ms).
  for (let i = 0; i < atoms.length; i += 8) {
    const some = atoms.slice(i, i + 8);
    assert.ok(await strict(`find X\nwhere${some.map((a) => `\n  created_by(X, ${a})`).join("")}`), some.join(", "));
  }
  const swapped = "find P\nwhere\n  funded_by(P, peter_donebauer)";
  assert.ok(await strict(swapped), "swapped arguments stay possible: BeingDB repairs them");
  for (const bad of [
    "find X\nwhere\n  created_by(X, no_such_person)",
    "find X, Y\nwhere\n  year_created(X, Y)\n  Y = min_year",
    "find X\nwhere\n  X = peter_donebauer",
  ]) {
    assert.ok(await base(bad), `base allows: ${bad}`);
    assert.ok(!(await strict(bad)), `strict refuses: ${bad}`);
  }
});

test("linked: grammar modes change the decoding constraint only", async () => {
  const { db } = await linked;
  const schema = buildSchema(db);
  const prompt = buildPromptVariant(schema, "pruned-ref", { db, pool });
  const q = pool[0].q;
  for (const mode of ["none", "base", "strict"]) assert.deepEqual(withGrammar(prompt, mode, { db, schema }).messages(q), prompt.messages(q));
  assert.equal(withGrammar(prompt, "base", { db, schema }).format.grammar, buildGrammar(schema.meta));
  assert.equal(withGrammar(prompt, "none", { db, schema }).format, undefined);
  assert.throws(() => withGrammar(prompt, "other", { db, schema }), /unknown grammar/);
});
