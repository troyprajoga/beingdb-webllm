// Offline check of schema pruning (no model): for each question, are the
// predicates its reference query uses among the k shown in full?
//   npm run prune:check -- [--split dev] [--k 8] [--prompt pruned] [--verbose]
// Dev questions only by default; --split test needs --final (held-out questions).
import { parseArgs } from "node:util";
import { loadBeingDB } from "../node-beingdb.mjs";
import { buildSchema } from "../../src/schema.js";
import { buildPromptVariant } from "../../src/prompt-variants.js";
import { loadSuite } from "./lib/suite.mjs";
import { splitIds } from "./lib/split.mjs";

const { values } = parseArgs({
  options: {
    questions: { type: "string", default: "eval/questions-v4.json" },
    split: { type: "string", default: "dev" },
    final: { type: "boolean" },
    k: { type: "string" },
    prompt: { type: "string", default: "pruned" },
    verbose: { type: "boolean" },
  },
});
const suite = loadSuite(values.questions);
const ids = new Set(splitIds(values.split, suite.items, { final: values.final }));
const items = suite.items.filter((i) => ids.has(i.id));
const { db } = await loadBeingDB();
const schema = buildSchema(db);
const ks = values.k ? [Number(values.k)] : [4, 6, 8, 10];
const base = buildPromptVariant(schema, "run14");
for (const k of ks) {
  const prompt = buildPromptVariant(schema, values.prompt, { db, k });
  let need = 0, got = 0, full = 0, answerable = 0, chars = 0;
  const lines = [];
  for (const it of items) {
    const shown = new Set(prompt.selection(it.question).map((s) => s.name));
    chars += prompt.charsFor(it.question);
    if (!it.predicates?.length) continue;
    answerable++;
    const missing = it.predicates.filter((p) => !shown.has(p) && !p.match(/^(person|work|organisation|venue|exhibition)$/));
    need += it.predicates.length;
    got += it.predicates.length - missing.length;
    if (!missing.length) full++;
    lines.push(`  ${it.id} ${missing.length ? `MISSING ${missing.join(", ")}` : "ok"}`);
  }
  const avg = chars / items.length;
  console.log(
    `${values.prompt} k=${k} on ${values.split} (${items.length} questions): reference predicates shown in full ${got}/${need}; ` +
      `answerable questions fully covered ${full}/${answerable}; mean prompt ${Math.round(avg)} chars (${Math.round((100 * avg) / base.chars)}% of run14's ${base.chars})`,
  );
  if (values.verbose) console.log(lines.join("\n"));
}
