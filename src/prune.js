// Schema pruning (Experiment 2, step 1): rank BeingDB predicates by how likely
// a question needs them, so the prompt can show only the top few in full.
//
// Nothing here is learned or tuned on benchmark questions. Two signals, both
// built from the live pack, so a different pack changes them:
// - words: the question's word stems against each predicate's name, argument
//   roles and declared description, weighted by rarity across predicates (IDF);
// - values: names in the question (Peter Donebauer -> peter_donebauer) that are
//   real atoms in the data boost the predicates those atoms occur in.
// The small word lists below are general English (stop words, irregular verbs,
// question words), not words taken from the benchmark.

const STOP = new Set(
  ("a an the and or of in on at to for by with from into about as is are was were be been being do does did " +
    "has have had what which who whom whose how many much there their them they it its this that these those " +
    "any all each every some me show list give tell find name names please one ones") .split(/\s+/),
);

// Irregular forms -> the stem the regular rules give the base form.
const IRREGULAR = {
  made: "make", taught: "teach", shown: "show", ran: "run", led: "lead", wrote: "write", written: "write",
  bought: "buy", sold: "sell", studied: "study", began: "begin", begun: "begin", met: "meet", held: "hold",
  went: "go", gave: "give", given: "give", took: "take", taken: "take", found: "found", founded: "found",
  built: "build", paid: "pay", won: "win", came: "come", became: "become", children: "child", people: "person",
};

// Question words and time words -> the words a predicate uses for that role.
const EXPAND = {
  when: ["year", "date"], earliest: ["year"], latest: ["year"], first: ["year"], last: ["year"],
  oldest: ["year"], newest: ["year"], recent: ["year"], before: ["year"], after: ["year"], decade: ["year"],
  where: ["venue", "place", "location"], who: ["person"], long: ["duration", "minute"], longer: ["duration", "minute"],
  shorter: ["duration", "minute"],
};

export function stem(word) {
  let w = word.toLowerCase().replace(/'s$/, "");
  if (IRREGULAR[w]) w = IRREGULAR[w];
  if (w.length <= 3) return w;
  if (/\d/.test(w)) return w;
  if (w.endsWith("ies") && w.length > 4) w = w.slice(0, -3) + "y";
  else if (/(ches|shes|sses|xes)$/.test(w)) w = w.slice(0, -2);
  else if (w.endsWith("s") && !w.endsWith("ss") && !w.endsWith("us")) w = w.slice(0, -1);
  if (w.endsWith("ing") && w.length > 5) w = w.slice(0, -3);
  else if (w.endsWith("ied") && w.length > 4) w = w.slice(0, -3) + "y";
  else if (w.endsWith("ed") && w.length > 4) w = w.slice(0, -2);
  if (w.endsWith("e") && w.length >= 4) w = w.slice(0, -1);
  if (/([b-df-hj-np-tv-z])\1$/.test(w)) w = w.slice(0, -1); // runn -> run, stopp -> stop
  return w;
}

// Weight of the fact-count prior (log10 of the number of facts).
const PRIOR = 1;
// Two stems are one word family when they share a prefix of at least 5 letters
// that covers all of the shorter one but at most its last 2 letters.
export function sameFamily(a, b) {
  if (a === b) return true;
  const [s, l] = a.length <= b.length ? [a, b] : [b, a];
  if (s.length < 5) return false;
  let i = 0;
  while (i < s.length && s[i] === l[i]) i++;
  return i >= 5 && i >= s.length - 2;
}
const related = (s, set) => [...set].some((t) => sameFamily(s, t));

const words = (text) => (text.toLowerCase().match(/[a-z0-9]+(?:'s)?/g) || []);
const stems = (text) => words(text).filter((w) => !STOP.has(w)).map(stem);

// Atom candidates from a question: every 1-6 word run, lowercased and joined by _.
function atomCandidates(question) {
  const ws = question.toLowerCase().replace(/[“”"'’]/g, "").match(/[a-z0-9]+/g) || [];
  const out = new Set();
  for (let i = 0; i < ws.length; i++)
    for (let n = 1; n <= 6 && i + n <= ws.length; n++) {
      const run = ws.slice(i, i + n);
      if (n === 1 && STOP.has(run[0])) continue;
      out.add(run.join("_"));
    }
  return out;
}

// db: wrapBeingDB(...); meta: db.predicates()
export function buildLinker(db, meta = db.predicates()) {
  const preds = meta.predicates;
  const docs = preds.map((p) => {
    const nameStems = new Set(p.name.split("_").filter((w) => !STOP.has(w)).map(stem));
    const roleStems = new Set(p.arguments.flatMap((a) => (a.role ? stems(a.role.replace(/([a-z])([A-Z])/g, "$1 $2")) : [])));
    const descStems = new Set(stems(p.description || ""));
    return { p, nameStems, otherStems: new Set([...roleStems, ...descStems]) };
  });
  // Rarity of a stem across predicates.
  const df = new Map();
  for (const d of docs) for (const s of new Set([...d.nameStems, ...d.otherStems])) df.set(s, (df.get(s) || 0) + 1);
  const idf = (s) => Math.log(1 + preds.length / (df.get(s) || preds.length));

  // Atom -> predicates it occurs in (one BeingDB query per predicate, ~20 ms for REWIND).
  const atomPreds = new Map();
  for (const p of preds) {
    const vars = p.arguments.map((_, i) => `A${i}`);
    const r = db.query(`find ${vars.join(", ")}\nwhere\n  ${p.name}(${vars.join(", ")})`);
    if (r.status !== "ok") continue;
    for (const row of r.response.results)
      for (const v of vars) {
        const val = row[v];
        if (val?.type !== "atom") continue;
        if (!atomPreds.has(val.value)) atomPreds.set(val.value, new Set());
        atomPreds.get(val.value).add(p.name);
      }
  }
  const classNames = new Set(preds.filter((p) => p.arity === 1).map((p) => p.name));

  return {
    // The k predicates to show in full, chosen greedily: each pick takes the best
    // score, where a question word that earlier picks already cover counts half as
    // much each time (so "year" does not fill the list with ten year_* predicates).
    // Returns [{ name, score, why }] in pick order.
    select(question, k, { exclude = new Set() } = {}) {
      const cands = matches(question).filter((c) => !exclude.has(c.name));
      const covered = new Map();
      const picked = [];
      while (picked.length < k && cands.length) {
        let best = -1;
        let bestScore = -Infinity;
        cands.forEach((c, i) => {
          const s = c.base + c.hits.reduce((n, h) => n + h.w * 0.5 ** (covered.get(h.key) || 0), 0);
          if (s > bestScore || (s === bestScore && c.count > cands[best].count)) (best = i), (bestScore = s);
        });
        const [c] = cands.splice(best, 1);
        for (const h of c.hits) covered.set(h.key, (covered.get(h.key) || 0) + 1);
        picked.push({ name: c.name, score: bestScore, why: c.hits.map((h) => h.why) });
      }
      return picked;
    },
    // Every predicate with its undiscounted score, best first (for inspection).
    rank(question) {
      return matches(question)
        .map((c) => ({ name: c.name, score: c.base + c.hits.reduce((n, h) => n + h.w, 0), count: c.count, why: c.hits.map((h) => h.why) }))
        .sort((a, b) => b.score - a.score || b.count - a.count || a.name.localeCompare(b.name));
    },
    linkedAtoms: (question) => [...atomCandidates(question)].filter((a) => atomPreds.has(a)),
    stats: { predicates: preds.length, atoms: atomPreds.size },
  };

  // Per predicate: the fact-count prior (base) and each matched question word or value (hits).
  function matches(question) {
    const qs = new Set(stems(question));
    for (const w of words(question)) for (const e of EXPAND[w] || []) qs.add(stem(e));
    const atoms = [...atomCandidates(question)].filter((a) => atomPreds.has(a) && !classNames.has(a));
    // Prefer the longest atoms: "peter_donebauer" over "peter".
    const linked = atoms.filter((a) => !atoms.some((b) => b !== a && b.includes(a)));
    return docs.map(({ p, nameStems, otherStems }) => {
      const hits = [];
      for (const s of qs) {
        if (nameStems.has(s)) hits.push({ key: s, w: 3 * idf(s), why: `name:${s}` });
        else if (otherStems.has(s)) hits.push({ key: s, w: idf(s), why: `text:${s}` });
        // Same word family (creator ~ create, exhibition ~ exhibit): half weight.
        else if (related(s, nameStems)) hits.push({ key: s, w: 1.5 * idf(s), why: `name~${s}` });
        else if (related(s, otherStems)) hits.push({ key: s, w: 0.5 * idf(s), why: `text~${s}` });
      }
      for (const a of linked)
        if (atomPreds.get(a).has(p.name)) hits.push({ key: `@${a}`, w: 1 / Math.sqrt(atomPreds.get(a).size), why: `value:${a}` });
      // A mild prior for predicates with many facts: most questions are about the main ones.
      return { name: p.name, count: p.count, base: PRIOR * Math.log10(1 + p.count), hits };
    });
  }
}
