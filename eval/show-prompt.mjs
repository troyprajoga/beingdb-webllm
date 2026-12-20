// Print the model context built from the live BeingDB schema:
//   node eval/show-prompt.mjs [--prompt <variant>] [--question "<text>"] [--grammar]
// Variants: src/prompt-variants.js (run14 = the baseline prompt).
import { parseArgs } from "node:util";
import { loadBeingDB } from "./node-beingdb.mjs";
import { buildSchema } from "../src/schema.js";
import { readFileSync } from "node:fs";
import { buildPromptVariant, needsPool, DEFAULT_VARIANT } from "../src/prompt-variants.js";

const { values } = parseArgs({ options: { prompt: { type: "string" }, question: { type: "string" }, grammar: { type: "boolean" } } });
const variant = values.prompt ?? DEFAULT_VARIANT;
const question = values.question ?? "<question>";
const { db } = await loadBeingDB();
const t = performance.now();
const schema = buildSchema(db);
const prompt = buildPromptVariant(schema, variant, { db, pool: needsPool(variant) ? JSON.parse(readFileSync(new URL("./splits/exp2-dev-examples.json", import.meta.url), "utf8")).examples : undefined });
for (const m of prompt.messages(question)) console.log(`[${m.role}]\n${m.content}\n`);
if (values.grammar) console.log(`[grammar]\n${prompt.format.grammar}`);
const chars = prompt.charsFor ? prompt.charsFor(question) : prompt.chars;
const picked = prompt.selection(question);
console.error(
  `\n[${variant} (${prompt.version}); schema built in ${(performance.now() - t).toFixed(0)} ms; ${JSON.stringify(schema.stats)}; ` +
    `${chars} chars, ~${Math.round(chars / 3.5)} tokens]` +
    (picked ? `\n[shown in full: ${picked.map((p) => `${p.name} (${p.score.toFixed(1)}: ${p.why.join(" ")})`).join("; ")}]` : ""),
);
