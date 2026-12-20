// Retrieved few-shot examples (Experiment 2, step 2): pick the pool questions
// most like the one being asked and show them, with their queries, in the prompt.
//
// Lexical and deterministic: TF-IDF cosine over word stems, with names, years,
// numbers and quoted text masked first, so "Who funded Peter Donebauer?" is
// close to other "who <verb>ed <name>" questions rather than to other questions
// about Peter Donebauer. No embedding model, so nothing extra to download.
//
// Leave-one-out: a pool question with the same text as the question asked is
// never returned, so a benchmark question cannot be shown its own answer.
import { stem } from "./prune.js";

const LIGHT = new Set("a an the of in on at to for by with and or is are was were be been has have had do does did that this these those there it its their they".split(" "));
const NUMBERS = new Set("one two three four five six seven eight nine ten eleven twelve twenty fifty hundred".split(" "));

export const normaliseQuestion = (q) => q.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();

// Names (capitalised runs after the first word), years, numbers and quoted text -> placeholders.
export function maskQuestion(question) {
  return question
    .replace(/["“][^"”]*["”]/g, " qtext ")
    .replace(/(?<=\S\s+)[A-Z][\w'’.-]*(?:\s+(?:of\s+|the\s+)*(?:[A-Z][\w'’.-]*|\d+))*/g, " qname ")
    .replace(/\b\d{4}s?\b/g, " qyear ")
    .replace(/\b\d+\b/g, " qnum ");
}

// Question -> feature tokens.
export function features(question) {
  const masked = maskQuestion(question);
  return (masked.toLowerCase().match(/[a-z0-9]+(?:'s)?/g) || [])
    .filter((w) => !LIGHT.has(w))
    .map((w) => (/^q(text|name|year|num)$/.test(w) ? `<${w.slice(1)}>` : NUMBERS.has(w) ? "<num>" : stem(w)));
}

// pool: [{ id, q, a }]
export function buildRetriever(pool) {
  const docs = pool.map((e) => ({ e, key: normaliseQuestion(e.q), tokens: features(e.q) }));
  return {
    size: pool.length,
    // The k most similar pool entries, best first: [{ id, q, a, score }].
    select(question, k) {
      const key = normaliseQuestion(question);
      const rest = docs.filter((d) => d.key !== key);
      const df = new Map();
      for (const d of rest) for (const t of new Set(d.tokens)) df.set(t, (df.get(t) || 0) + 1);
      const vector = (tokens) => {
        const v = new Map();
        for (const t of tokens) v.set(t, (v.get(t) || 0) + Math.log(1 + rest.length / (df.get(t) || 1)));
        return v;
      };
      const norm = (v) => Math.sqrt([...v.values()].reduce((n, x) => n + x * x, 0)) || 1;
      const qv = vector(features(question));
      return rest
        .map((d, i) => {
          const dv = vector(d.tokens);
          let dot = 0;
          for (const [t, x] of qv) dot += x * (dv.get(t) || 0);
          return { ...d.e, score: dot / (norm(qv) * norm(dv)), i };
        })
        .sort((a, b) => b.score - a.score || a.i - b.i)
        .slice(0, k)
        .map(({ i, ...e }) => e);
    },
  };
}
