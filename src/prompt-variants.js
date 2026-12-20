// Experiment 2 prompt variants. "run14" is the unchanged baseline prompt
// (src/prompt.js); the others shorten it. Every variant keeps run 14's rules
// wording, few-shot examples, grammars and repair messages unless stated, so a
// difference in accuracy or time comes from the part that changed.
//
//   run14        baseline: every predicate with roles, description and an example fact (~3,300 tokens)
//   pruned       schema pruning: the 5 type predicates on one line, the k predicates that best
//                match the question in full (roles, description, example fact), every other
//                predicate by name only. Rules and examples unchanged.
//   pruned-lean  pruned, and the full lines drop their example fact; the name-only list
//                keeps only predicates with at least 2 facts.
//
// The pruned prompts change with the question, so prompt.messages(question)
// builds the system message per question; prompt.selection(question) says
// which predicates were shown in full and why (recorded with each result).
import { buildPrompt, RULES, PROMPT_VERSION } from "./prompt.js";
import { literal } from "./schema.js";
import { buildLinker } from "./prune.js";

export const PROMPT_VARIANTS = {
  run14: { version: PROMPT_VERSION },
  pruned: { version: "nl2dsl-prompt/exp2-pruned-1", k: 8, exampleFacts: true, restMinFacts: 1 },
  "pruned-lean": { version: "nl2dsl-prompt/exp2-pruned-lean-1", k: 8, exampleFacts: false, restMinFacts: 2 },
};
export const DEFAULT_VARIANT = "run14";

// Unary predicates with at least this many facts are the pack's types (person, work, ...);
// the same threshold as schema.js's classes.
const TYPE_MIN_FACTS = 20;

const PRUNED_RULES = RULES.replace(
  "If no predicate below records what the question asks about",
  "Only the predicates that best match the question are described in full; the others are listed by name. If no predicate below records what the question asks about",
);

export function variantNames() {
  return Object.keys(PROMPT_VARIANTS);
}

// schema: buildSchema(db); db is needed for the pruned variants (value index).
export function buildPromptVariant(schema, variant = DEFAULT_VARIANT, { db, k } = {}) {
  const spec = PROMPT_VARIANTS[variant];
  if (!spec) throw new Error(`unknown prompt variant '${variant}' (expected ${variantNames().join(", ")})`);
  const base = buildPrompt(schema);
  if (variant === "run14") return { ...base, variant, version: spec.version, selection: () => null };
  if (!db) throw new Error(`prompt variant '${variant}' needs the BeingDB handle`);

  const K = k ?? spec.k;
  const preds = schema.meta.predicates;
  const byName = new Map(preds.map((p) => [p.name, p]));
  const types = preds.filter((p) => p.arity === 1 && p.count >= TYPE_MIN_FACTS).sort((a, b) => b.count - a.count);
  const typeNames = new Set(types.map((p) => p.name));
  const linker = buildLinker(db, schema.meta);

  const fullLine = (name) => {
    const p = byName.get(name);
    const ex = spec.exampleFacts && p.examples[0] ? `  e.g. ${p.name}(${p.examples[0].map(literal).join(", ")})` : "";
    return `${schema.signatures.get(name)}${ex}`;
  };
  const typeLine = types.map((p) => `${p.name}(${p.arguments[0].role || p.name})`).join(", ");

  const selection = (question) => linker.select(question, K, { exclude: typeNames });

  const schemaText = (question) => {
    const picked = selection(question).map((s) => s.name);
    const shown = new Set([...picked, ...typeNames]);
    const rest = preds
      .filter((p) => !shown.has(p.name) && p.count >= spec.restMinFacts)
      .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name))
      .map((p) => p.name);
    return (
      `Types: ${typeLine}\n\n` +
      `Predicates that best match this question, with argument roles, a description${spec.exampleFacts ? " and a real example fact" : ""}:\n` +
      `${picked.map(fullLine).join("\n")}\n\n` +
      `Other predicates (by name; most have two arguments in the order the name reads):\n${rest.join(", ")}`
    );
  };
  const system = (question) => `${PRUNED_RULES}\n\n${schemaText(question)}`;
  const shots = base.messages("").slice(1, -1);
  const shotChars = shots.reduce((n, m) => n + m.content.length, 0);

  return {
    ...base,
    variant,
    version: spec.version,
    k: K,
    // For records and hashes: the system message for a placeholder question.
    system: system("<question>"),
    systemFor: system,
    messages: (question) => [{ role: "system", content: system(question) }, ...shots, { role: "user", content: question }],
    selection,
    chars: system("<question>").length + shotChars,
    charsFor: (question) => system(question).length + shotChars,
  };
}
