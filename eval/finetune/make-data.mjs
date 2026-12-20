// Synthetic training data for the LoRA stretch (Experiment 2): questions and BeingDB
// queries built from the live pack and hand-written wordings (phrases.mjs).
//   node eval/finetune/make-data.mjs --out <dir>     writes train.jsonl, valid.jsonl, stats.json
//                                                    and eval-prompts.jsonl (dev + probe prompts)
// - Every query is run in BeingDB and kept only if it is valid and returns rows.
// - A row is dropped if it has the same conditions as a dev, held-out or probe question
//   (same predicates and constants), or nearly the same words. Held-out questions are only
//   compared by this program: it prints how many rows were dropped, never the questions.
// - Words that make a probe question unusual (its gapWords) may not appear in any row.
// The prompt is the "tuned" variant, built by the same code the browser uses.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import { loadBeingDB } from "../node-beingdb.mjs";
import { buildSchema, literal } from "../../src/schema.js";
import { buildPromptVariant } from "../../src/prompt-variants.js";
import { isEmptyResult } from "../../src/vote.js";
import { stem } from "../../src/prune.js";
import { BINARY, UNARY, UNARY_COUNT, MISSING } from "./phrases.mjs";

const { values: opts } = parseArgs({ options: { out: { type: "string" }, seed: { type: "string", default: "1" } } });
if (!opts.out) throw new Error("--out <dir> is required");

// ---- helpers ----
let state = Number(opts.seed) >>> 0;
const rnd = () => {
  state = (state + 0x6d2b79f5) >>> 0;
  let t = state;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const pick = (a) => a[Math.floor(rnd() * a.length)];
const shuffle = (a) => {
  const b = [...a];
  for (let i = b.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [b[i], b[j]] = [b[j], b[i]];
  }
  return b;
};
const sample = (a, n) => shuffle(a).slice(0, n);

const { db } = await loadBeingDB();
const schema = buildSchema(db);
const meta = schema.meta;
const facts = new Map();
for (const p of meta.predicates) {
  const vars = p.arguments.map((_, i) => `A${i}`);
  facts.set(p.name, db.query(`find ${vars.join(", ")}\nwhere\n  ${p.name}(${vars.join(", ")})`).response.results.map((r) => vars.map((v) => r[v])));
}
const unary = (n) => facts.get(n).map(([v]) => v);
const orgs = new Set([...unary("organisation"), ...unary("venue")].map((v) => v.value));

const SMALL = new Set("a an and at by for from in of on or the to with de van der".split(" "));
// arts_council -> Arts Council; sometimes "the Arts Council", sometimes lower case.
function say(v) {
  if (v.type === "year") return v.value;
  if (v.type !== "atom") return `"${v.value}"`;
  let s = v.value.replace(/_(s|t)(?=_|$)/g, "'$1").split("_").map((w, i) => (i && SMALL.has(w) ? w : w[0].toUpperCase() + w.slice(1))).join(" ");
  if (orgs.has(v.value) && !/^the /i.test(s) && rnd() < 0.35) s = `the ${s}`;
  return rnd() < 0.08 ? s.toLowerCase() : s;
}
const fill = (t, o) => t.replace(/\{(\w)\}/g, (_, k) => o[k]);
const q = (find, clauses, tail = "") => `find ${find}\nwhere\n  ${clauses.join("\n  ")}${tail}`;
const rows = [];
const add = (kind, question, a) => rows.push({ kind, q: question[0].toUpperCase() + question.slice(1), a });

// ---- one predicate ----
for (const [name, s] of Object.entries(BINARY)) {
  const fs = facts.get(name);
  if (!fs) throw new Error(`phrases.mjs names an unknown predicate: ${name}`);
  const [V0, V1] = s.v;
  const lhs = [...new Map(fs.map((f) => [f[0].value, f[0]])).values()];
  const rhs = [...new Map(fs.map((f) => [f[1].value, f[1]])).values()];
  const single = (consts, templates, key, dsl, cap) => {
    if (!templates.length) return;
    // Every wording at least once, then more names, up to the cap.
    const combos = [...templates.map((t) => [t, pick(consts)]), ...shuffle(consts.flatMap((c) => templates.map((t) => [t, c])))];
    const seen = new Set();
    for (const [t, c] of combos) {
      if (seen.size >= cap) break;
      const id = t + c.value;
      if (seen.has(id)) continue;
      seen.add(id);
      add("single", fill(t, { [key]: say(c) }), dsl(c));
    }
  };
  single(lhs, s.f, "a", (c) => q(V1, [`${name}(${literal(c)}, ${V1})`]), 34);
  single(rhs, s.b, "b", (c) => q(V0, [`${name}(${V0}, ${literal(c)})`]), 26);
  const all = `${name}(${V0}, ${V1})`;
  const listing = [`Show all ${s.n[0]} with their ${s.n[1]}.`, `List the ${s.n[0]} and their ${s.n[1]}.`, `Which ${s.n[0]} have which ${s.n[1]}?`];
  if (fs.length >= 3) for (const t of sample(listing, 2)) add("list", t, q(`${V0}, ${V1}`, [all]));
  if (fs.length >= 5 && fs[0][1].type === "atom") {
    for (const c of sample(rhs, 4)) if (s.r.length) add("count", `How many ${s.n[0]} ${fill(pick(s.r), { b: say(c) })} are there?`, q(`count(${V0})`, [`${name}(${V0}, ${literal(c)})`]));
    for (const c of sample(lhs, 4)) add("count", pick([`How many ${s.n[1]} does ${say(c)} have?`, `Count the ${s.n[1]} of ${say(c)}.`, `What is the number of ${s.n[1]} for ${say(c)}?`]), q(`count(${V1})`, [`${name}(${literal(c)}, ${V1})`]));
    add("count", `How many ${s.n[0]} are there for each of the ${s.n[1]}?`, q(`${V1}, count(${V0})`, [all]));
    add("count", `For each of the ${s.n[0]}, count the ${s.n[1]}.`, q(`${V0}, count(${V1})`, [all]));
    add("count", `Rank the ${s.n[1]} by number of ${s.n[0]}.`, q(`${V1}, count(${V0})`, [all], `\norder by count(${V0}) descending`));
    for (const [w, n] of [["one", 1], ["three", 3], ["five", 5]]) add("count", n === 1 ? `Which of the ${s.n[1]} has the most ${s.n[0]}?` : `What are the top ${w} ${s.n[1]} by number of ${s.n[0]}?`, q(`${V1}, count(${V0})`, [all], `\norder by count(${V0}) descending\nlimit ${n}`));
    add("count", `Which of the ${s.n[0]} has the most ${s.n[1]}?`, q(`${V0}, count(${V1})`, [all], `\norder by count(${V1}) descending\nlimit 1`));
    add("count", `How many different ${s.n[1]} are there in total?`, q(`count(${V1})`, [`${name}(_, ${V1})`]));
  }
}
for (const [name, ts] of Object.entries(UNARY)) for (const t of ts) add("unary", t, q("Thing", [`${name}(Thing)`]));
for (const [name, n] of Object.entries(UNARY_COUNT)) for (const t of [`How many ${n} are there?`, `Count all the ${n}.`, `What is the total number of ${n}?`]) add("count", t, q("count(Thing)", [`${name}(Thing)`]));
add("single", "Who co-edited a publication with whom?", q("Publication, Editor, CoEditor", ["co_edited_by(Publication, Editor, CoEditor)"]));
for (const [p, o, y] of facts.get("year_started_work")) for (const t of [`When did ${say(p)} start working at ${say(o)}?`, `What year did ${say(p)} begin a job at ${say(o)}?`]) add("single", t, q("Year", [`year_started_work(${p.value}, ${o.value}, Year)`]));
for (const [p, o] of facts.get("year_involved")) for (const t of [`When was ${say(p)} involved with ${say(o)}?`, `In what period was ${say(p)} part of ${say(o)}?`]) add("single", t, q("Period", [`year_involved(${p.value}, ${o.value}, Period)`]));

// ---- several predicates ----
const restrict = (kind) => Object.entries(BINARY).filter(([n, s]) => s.r.length && (kind === "Work" ? s.v[0] === "Work" : ["Person", "Artist"].includes(s.v[0])) && facts.get(n).length >= 2);
const byFirst = (preds) => {
  const m = new Map();
  for (const [n, s] of preds) for (const f of facts.get(n)) m.set(f[0].value, [...(m.get(f[0].value) || []), { n, s, b: f[1] }]);
  return m;
};
const phrase = (x) => fill(pick(x.s.r), { b: say(x.b) });
const cond = (x, v) => `${x.n}(${v}, ${literal(x.b)})`;

for (const [V, noun] of [["Work", "works"], ["Person", "people"]]) {
  const m = [...byFirst(restrict(V)).values()].filter((l) => l.length >= 2);
  const anyOf = [...byFirst(restrict(V)).values()].flat();
  for (let i = 0; i < 230; i++) {
    const [x, y] = sample(pick(m), 2);
    if (x.n === y.n && x.b.value === y.b.value) continue;
    add("and", pick([`Which ${noun} ${phrase(x)} are also ${noun} ${phrase(y)}?`, `Find ${noun} ${phrase(x)} and ${phrase(y)}.`, `List the ${noun} ${phrase(x)} and ${phrase(y)}.`]), q(V, [cond(x, V), cond(y, V)]));
  }
  for (let i = 0; i < 90; i++) {
    const [x, y] = sample(anyOf, 2);
    if (x.n === y.n && x.b.value === y.b.value) continue;
    if (i % 3) add("not", pick([`Which ${noun} ${phrase(x)} are not ${noun} ${phrase(y)}?`, `List ${noun} ${phrase(x)} but leave out those ${phrase(y)}.`]), q(V, [cond(x, V), `not\n    ${cond(y, V)}`]));
    else add("either", `Which ${noun} are either ${phrase(x)} or ${phrase(y)}?`, q(V, [`either\n    ${cond(x, V)}\n  or\n    ${cond(y, V)}`]));
  }
  // Ask for something else about the ones described.
  const targets = V === "Work"
    ? { created_by: ["Who made the works {r}?", "Which artists are behind the works {r}?"], year_created: ["When were the works {r} made?", "Give the years of the works {r}."], exhibited_at: ["Where were the works {r} shown?", "Which venues showed works {r}?"], uses_medium: ["What media do the works {r} use?"], funded_by: ["Who funded the works {r}?"], made_at: ["Where were the works {r} made?"], soundtrack_by: ["Who did the music for the works {r}?"] }
    : { educated_at: ["Where did the people {r} study?", "Which colleges did people {r} go to?"], employed_by: ["Where did the people {r} work?", "Who employed the people {r}?"], collaborated_with: ["Who collaborated with the people {r}?"], funded_by: ["Who funded the people {r}?"], influenced_by: ["Who inspired the people {r}?"], exhibited_at: ["Where did the people {r} exhibit?"] };
  for (const [t, ts] of Object.entries(targets)) {
    const having = new Set(facts.get(t).map((f) => f[0].value));
    const usable = [...byFirst(restrict(V)).entries()].filter(([k]) => having.has(k)).flatMap(([, l]) => l).filter((x) => x.n !== t);
    for (const x of sample(usable, 42)) {
      const A = BINARY[t].v[1];
      add("hop", fill(pick(ts), { r: phrase(x) }), q(`${V}, ${A}`, [cond(x, V), `${t}(${V}, ${A})`]));
    }
  }
}
// Works by people described by something else.
const makers = new Set(facts.get("created_by").map((f) => f[1].value));
const makerFacts = [...byFirst(restrict("Person")).entries()].filter(([k]) => makers.has(k)).flatMap(([, l]) => l);
for (const x of sample(makerFacts, 110)) add("hop", pick([`Which works are by people ${phrase(x)}?`, `What did the artists ${phrase(x)} make?`, `List works whose artist is one of the people ${phrase(x)}.`]), q("Work, Artist", [`created_by(Work, Artist)`, cond(x, "Artist")]));

// The same value for two names, and other people with the same value.
const SAME = { educated_at: ["studied at the same place as", "study"], employed_by: ["worked for the same employer as", "work"], funded_by: ["got money from the same funder as", "get money from"], collaborated_with: ["worked with the same collaborator as", "work with"], exhibited_at: ["was shown at the same venue as", "show at"] };
for (const [n, [same]] of Object.entries(SAME)) {
  const [, B] = BINARY[n].v;
  const groups = new Map();
  for (const f of facts.get(n)) groups.set(f[1].value, [...(groups.get(f[1].value) || []), f[0]]);
  const shared = [...groups.values()].filter((g) => g.length > 1);
  for (let i = 0; i < 26; i++) {
    const [a, b] = sample(pick(shared), 2);
    if (i % 2) add("shared", pick([`Which ${BINARY[n].n[1]} do ${say(a)} and ${say(b)} have in common?`, `Which ${BINARY[n].n[1]} are shared by ${say(a)} and ${say(b)}?`]), q(B, [`${n}(${a.value}, ${B})`, `${n}(${b.value}, ${B})`]));
    else add("shared", `Who or what else ${same} ${say(a)}?`, q(`Other, ${B}`, [`${n}(${a.value}, ${B})`, `${n}(Other, ${B})`, `Other != ${a.value}`]));
  }
  add("shared", `Find pairs that have one of the ${BINARY[n].n[1]} in common, and say which.`, q(`A, B, ${B}`, [`${n}(A, ${B})`, `${n}(B, ${B})`, "A != B"]));
}

// ---- years ----
const dated = new Set(facts.get("year_created").map((f) => f[0].value));
const datedBy = [...new Map(facts.get("created_by").filter((f) => dated.has(f[0].value)).map((f) => [f[1].value, f[1]])).values()];
const datedFacts = [...byFirst(restrict("Work")).entries()].filter(([k]) => dated.has(k)).flatMap(([, l]) => l).filter((x) => x.n !== "year_created");
const years = facts.get("year_created").map((f) => Number(f[1].value));
const when = () => {
  const y = pick(years);
  const z = y + 1 + Math.floor(rnd() * 8);
  const d = Math.floor(y / 10) * 10;
  return pick([
    [`before ${y + 1}`, `Year < @${y + 1}`], [`earlier than ${y + 1}`, `Year < @${y + 1}`], [`after ${y - 1}`, `Year > @${y - 1}`], [`later than ${y - 1}`, `Year > @${y - 1}`],
    [`in or after ${y}`, `Year >= @${y}`], [`no later than ${y}`, `Year <= @${y}`], [`between ${y} and ${z}`, `Year between @${y} and @${z}`], [`from ${y} to ${z}`, `Year between @${y} and @${z}`],
    [`in the ${d}s`, `Year between @${d} and @${d + 9}`], [`during the ${d}s`, `Year between @${d} and @${d + 9}`], [`in the ${String(d).slice(2)}s`, `Year between @${d} and @${d + 9}`],
  ]);
};
for (let i = 0; i < 260; i++) {
  const [w, c] = when();
  const x = i % 3 ? pick(datedFacts) : null;
  const base = [...(x ? [cond(x, "Work")] : []), "year_created(Work, Year)", c];
  const r = x ? ` ${phrase(x)}` : "";
  if (i % 5 === 0) add("year", `How many works${r} were made ${w}?`, q("count(Work)", base));
  else if (i % 5 === 1) add("year", `Who made works ${w}?`, q("Work, Artist", ["created_by(Work, Artist)", "year_created(Work, Year)", c]));
  else add("year", pick([`Which works${r} were made ${w}?`, `What works${r} came out ${w}?`, `List works${r} created ${w}.`, `Works${r} ${w}?`]), q("Work, Year", base));
}
for (let i = 0; i < 70; i++) {
  const [w, c] = when();
  add("year", pick([`Which organisations or events started ${w}?`, `What was launched ${w}?`]), q("Thing, Year", ["year_began(Thing, Year)", c]));
}
for (const x of sample(datedFacts, 90)) {
  const down = rnd() < 0.5;
  const base = [cond(x, "Work"), "year_created(Work, Year)"];
  add("order", pick([`List the works ${phrase(x)} by date, ${down ? "newest" : "oldest"} first.`, `Show works ${phrase(x)} in ${down ? "reverse date" : "date"} order.`]), q("Work, Year", base, `\norder by Year ${down ? "descending" : "ascending"}`));
}
for (const [w, n] of [["two", 2], ["three", 3], ["four", 4], ["five", 5], ["ten", 10]]) {
  add("order", `What are the ${w} most recent works?`, q("Work, Year", ["year_created(Work, Year)"], `\norder by Year descending\nlimit ${n}`));
  add("order", `Name the ${w} oldest works.`, q("Work, Year", ["year_created(Work, Year)"], `\norder by Year ascending\nlimit ${n}`));
}
for (const x of [...datedBy.map((b) => ({ n: "created_by", s: BINARY.created_by, b })), ...sample(datedFacts, 50)]) {
  const last = rnd() < 0.5;
  const base = [cond(x, "Work"), "year_created(Work, Year)"];
  add("minmax", pick(last ? [`When was the latest of the works ${phrase(x)} made?`, `What is the most recent year among works ${phrase(x)}?`] : [`When was the earliest of the works ${phrase(x)} made?`, `What is the first year among works ${phrase(x)}?`]), q(`${last ? "max" : "min"}(Year)`, base));
}
for (const b of datedBy) for (const [t, f] of [[`What year was ${say(b)}'s first work?`, "min"], [`When did ${say(b)} last make a work?`, "max"], [`How early did ${say(b)} start making work?`, "min"]]) add("minmax", t, q(`${f}(Year)`, [`created_by(Work, ${b.value})`, "year_created(Work, Year)"]));
for (const [p, n] of [["exhibited_at", "venue"], ["uses_medium", "medium"], ["funded_by", "funder"], ["made_at", "place"]]) {
  const B = BINARY[p].v[1];
  add("minmax", `What is the earliest year for each ${n}'s works?`, q(`${B}, min(Year)`, [`${p}(Work, ${B})`, "year_created(Work, Year)"]));
  add("minmax", `What is the latest year for each ${n}'s works?`, q(`${B}, max(Year)`, [`${p}(Work, ${B})`, "year_created(Work, Year)"]));
}
for (const [t, f] of [["What is the total running time of all works?", "sum"], ["Add up the length of every work in minutes.", "sum"], ["What is the average length of a work in minutes?", "avg"], ["What is the mean running time?", "avg"], ["How long is the longest work?", "max"], ["How many minutes is the shortest work?", "min"]]) add("minmax", t, q(`${f}(Minutes)`, ["duration_minutes(Work, Minutes)"]));
for (const n of [3, 5, 8, 15, 20, 25]) {
  add("minmax", `Which works run for more than ${n} minutes?`, q("Work, Minutes", ["duration_minutes(Work, Minutes)", `Minutes > ${n}`]));
  add("minmax", `Which works are no more than ${n + 10} minutes?`, q("Work, Minutes", ["duration_minutes(Work, Minutes)", `Minutes <= ${n + 10}`]));
}

// ---- nothing recorded, and optional values ----
const LACK = { exhibited_at: ["exhibition", "venue"], funded_by: ["funder", "funding"], year_created: ["date", "year"], soundtrack_by: ["soundtrack", "composer"], commissioned_by: ["commissioner"], uses_medium: ["medium"], made_at: ["place of making"], distributed_by: ["distributor"] };
const workFacts = [...byFirst(restrict("Work")).values()].flat();
for (const [n, nouns] of Object.entries(LACK)) {
  for (const x of sample(workFacts.filter((y) => y.n !== n), 16)) add("lack", pick([`Which works ${phrase(x)} have no ${pick(nouns)} recorded?`, `Works ${phrase(x)} without a known ${pick(nouns)}?`]), q("Work", [cond(x, "Work"), `not\n    ${n}(Work, _)`]));
  const B = BINARY[n].v[1];
  for (const x of sample(workFacts.filter((y) => y.n === "created_by"), 9)) add("optional", pick([`List the works ${phrase(x)} and, if known, the ${nouns[0]}.`, `Show works ${phrase(x)} with the ${nouns[0]} where there is one.`]), q(`Work, ${B}`, [cond(x, "Work"), `optional\n    ${n}(Work, ${B})`]));
}
const PLACK = { educated_at: "place of study", employed_by: "employer", funded_by: "funder", collaborated_with: "collaborator" };
for (const [n, noun] of Object.entries(PLACK)) for (const x of sample(makerFacts.filter((y) => y.n !== n), 14)) add("lack", `Which people ${phrase(x)} have no ${noun} recorded?`, q("Person", [cond(x, "Person"), `not\n    ${n}(Person, _)`]));
for (const [x, y, t] of [["exhibited_at", "uses_medium", "venue and medium"], ["created_by", "exhibited_at", "artist and venue"], ["created_by", "uses_medium", "artist and medium"], ["created_by", "funded_by", "artist and funder"], ["created_by", "made_at", "artist and place of making"], ["created_by", "soundtrack_by", "artist and composer"], ["created_by", "commissioned_by", "artist and commissioner"], ["year_created", "exhibited_at", "year and venue"], ["year_created", "uses_medium", "year and medium"]]) {
  const [X, Y] = [BINARY[x].v[1], BINARY[y].v[1]];
  for (const s of [`Show each work with its ${t}.`, `List works together with ${t}.`]) add("list", s, q(`Work, ${X}, ${Y}`, [`${x}(Work, ${X})`, `${y}(Work, ${Y})`]));
}

// ---- part of a name ----
const tokens = (vals) => [...new Set(vals.filter((v) => v.type === "atom" || v.type === "string").flatMap((v) => v.value.toLowerCase().split(/[^a-z]+/)).filter((w) => w.length >= 4 && !SMALL.has(w)))];
for (const [name, s] of Object.entries(BINARY)) {
  const fs = facts.get(name);
  if (fs.length < 3 || name === "source_url") continue;
  const [V0, V1] = s.v;
  const text = fs[0][1].type === "atom" || fs[0][1].type === "string";
  const ask = (w, v, n, o) => [`Which ${o} go with ${n} that have "${w}" in the name?`, `Show ${o} for ${n} whose name includes "${w}".`, `Which ${n} with "${w}" in their name are recorded, and for which ${o}?`];
  if (text) for (const w of sample(tokens(fs.map((f) => f[1])), Math.min(7, fs.length))) add("contains", pick(ask(w, V1, s.n[1], s.n[0])), q(`${V0}, ${V1}`, [`${name}(${V0}, ${V1})`, `${V1} contains "${w}"`]));
  for (const w of sample(tokens(fs.map((f) => f[0])), Math.min(4, fs.length))) add("contains", pick(ask(w, V0, s.n[0], s.n[1])), q(`${V0}, ${V1}`, [`${name}(${V0}, ${V1})`, `${V0} contains "${w}"`]));
}
for (const [u, n] of Object.entries(UNARY_COUNT)) {
  if (u === "document") continue;
  for (const w of sample(tokens(unary(u)), 16)) {
    const how = rnd();
    if (how < 0.3) add("contains", `How many ${n} have "${w}" in their name?`, q("count(Thing)", [`${u}(Thing)`, `Thing contains "${w}"`]));
    else add("contains", pick([`Which ${n} have "${w}" in the name?`, `Find ${n} with the word ${w} in them.`, `Are there any ${n} called something with "${w}"?`]), q("Thing", [`${u}(Thing)`, `Thing contains "${w}"`]));
  }
}
// A kind of place rather than a name.
const KIND = ["college", "university", "gallery", "museum", "festival", "school", "television", "arts", "centre", "polytechnic"];
const KQ = { educated_at: ["Who studied at a {k}?", "Who went to a {k}?"], employed_by: ["Who worked for a {k}?", "Who had a job at a {k}?"], exhibited_at: ["What was shown at a {k}?", "Which works were exhibited at any {k}?"], funded_by: ["Who was funded by a {k}?"], performed_at: ["Who performed at a {k}?"], made_at: ["What was made at a {k}?"], affiliated_with: ["Who is affiliated with a {k}?"], commissioned_by: ["What was commissioned by a {k}?"] };
for (const [n, ts] of Object.entries(KQ)) for (const k of KIND) {
  const [V0, V1] = BINARY[n].v;
  add("contains", fill(pick(ts), { k }), q(`${V0}, ${V1}`, [`${n}(${V0}, ${V1})`, `${V1} contains "${k}"`]));
}

// ---- unsupported ----
const no = (kind, question, reason) => rows.push({ kind, q: question, a: `UNSUPPORTED: ${reason}` });
for (const [cls, list] of Object.entries(MISSING)) {
  const ents = cls === "person" ? [...new Set([...facts.get("created_by").map((f) => f[1]), ...facts.get("educated_at").map((f) => f[0]), ...facts.get("employed_by").map((f) => f[0])])] : unary(cls);
  for (const [what, ts] of list) for (const t of ts) for (const e of sample(ents, 5)) no("missing", fill(t, { x: say(e) }), `No predicate records ${what}.`);
}
const NUM = ["two", "three", "four", "six", "eight", "twelve", "twenty"];
for (const [name, s] of Object.entries(BINARY)) {
  if (facts.get(name).length < 5 || facts.get(name)[0][1].type !== "atom") continue;
  const n = pick(NUM);
  no("count-filter", pick([`Which ${s.n[1]} have at least ${n} ${s.n[0]}?`, `List ${s.n[1]} with fewer than ${n} ${s.n[0]}.`, `Which ${s.n[1]} have exactly ${n} ${s.n[0]}?`]), "Queries cannot filter on a count.");
  no("count-filter", pick([`Which ${s.n[0]} have more than ${n} ${s.n[1]}?`, `Find ${s.n[0]} that have only ${n} ${s.n[1]}.`, `Which ${s.n[0]} have over ${n} ${s.n[1]}?`]), "Queries cannot filter on a count.");
}
const people = [...new Set(facts.get("created_by").map((f) => f[1]))];
const works = unary("work");
for (let i = 0; i < 22; i++) {
  const [a, b] = sample(people, 2);
  const [w, x] = sample(works, 2);
  no("arithmetic", pick([`How many more works did ${say(a)} make than ${say(b)}?`, `What is the difference between the number of works by ${say(a)} and ${say(b)}?`, `Did ${say(a)} make twice as many works as ${say(b)}?`]), "Queries cannot do arithmetic.");
  no("arithmetic", pick([`How many years apart are ${say(w)} and ${say(x)}?`, `How much longer is ${say(w)} than ${say(x)}?`, `How long after ${say(w)} was ${say(x)} made?`]), "Queries cannot do arithmetic.");
}
for (const e of sample(works, 14)) no("opinion", pick([`Why did the artist make ${say(e)}?`, `What does ${say(e)} mean?`, `Explain ${say(e)} to me.`]), "No predicate records meanings or reasons.");
for (const t of ["What is the weather like in London?", "Write me a poem about video art.", "Who is the prime minister?", "What is two plus two?", "Translate this page into French.", "Who won the World Cup?", "Hello, how are you?", "Can you book me a ticket?"]) no("off-topic", t, "The database does not record this.");

// ---- keep only checked, separate rows ----
const read = (f) => JSON.parse(readFileSync(new URL(`../${f}`, import.meta.url), "utf8"));
const probe = read("probe-refusals.json").items;
const suite = read("questions-v4.json").items;
const devIds = new Set(read("splits/exp2.json").dev);
const held = [...suite.map((i) => ({ set: devIds.has(i.id) ? "dev" : "held-out", ...i })), ...probe.map((i) => ({ set: "probe", ...i }))];
// The conditions of a query: predicates with their constants, and comparisons, without variable names.
const conditions = (dsl) =>
  dsl.slice(dsl.indexOf("\nwhere")).split("\n").slice(2)
    .filter((l) => !/^(order by|limit)/.test(l))
    .map((l) => l.trim().replace(/"[^"]*"|\b[A-Z]\w*\b/g, (m) => (m[0] === '"' ? m : "V"))).sort().join(" & ");
const words = (s) => new Set((s.toLowerCase().match(/[a-z0-9]+/g) || []).filter((w) => !/^(the|a|an|of|in|on|at|to|is|was|were|did|does|do|and|or|by|for|with|that|has|have|are|s|which|what|who|me|show|list|find)$/.test(w)).map(stem));
const like = (a, b) => [...a].filter((x) => b.has(x)).length / (new Set([...a, ...b]).size || 1);
const heldConditions = new Map(held.flatMap((h) => [h.reference, ...(h.alternatives ?? [])].filter(Boolean).map((r) => [conditions(r), h.set])));
const heldWords = held.map((h) => ({ set: h.set, w: words(h.question) }));
// Ordinary words the probe also happens to use ("age", "printed", "came") are fine in other questions.
const unusual = new Set([...probe.filter((p) => p.reference).flatMap((p) => p.gapWords), "alma", "mater"]);

const dropped = { invalid: 0, empty: 0, duplicate: 0, sameConditions: {}, similarWords: {}, probeWord: 0 };
const bump = (o, k) => (o[k] = (o[k] || 0) + 1);
const invalid = [];
const seen = new Set();
const kept = [];
for (const r of rows) {
  const key = r.q.toLowerCase();
  if (seen.has(key)) { dropped.duplicate++; continue; }
  seen.add(key);
  if ((r.q.toLowerCase().match(/[a-z]+/g) || []).some((w) => unusual.has(w))) { dropped.probeWord++; continue; }
  if (r.a.startsWith("find")) {
    const set = heldConditions.get(conditions(r.a));
    if (set) { bump(dropped.sameConditions, set); continue; }
    const res = db.query(r.a);
    if (res.status !== "ok") { dropped.invalid++; invalid.push(r); continue; }
    if (isEmptyResult(res.response)) { dropped.empty++; continue; }
  }
  const w = words(r.q);
  const near = heldWords.find((h) => like(w, h.w) >= 0.75);
  if (near) { bump(dropped.similarWords, near.set); continue; }
  kept.push(r);
}

const prompt = buildPromptVariant(schema, "tuned", { db });
const record = (r) => ({ kind: r.kind, system: prompt.systemFor(r.q), user: r.q, assistant: r.a });
const mixed = shuffle(kept);
const valid = mixed.slice(0, 200);
const train = mixed.slice(200);
mkdirSync(opts.out, { recursive: true });
const write = (f, l) => writeFileSync(path.join(opts.out, f), l.map((x) => JSON.stringify(x)).join("\n") + "\n");
write("train.jsonl", train.map(record));
write("valid.jsonl", valid.map(record));
// Prompts for checking a trained model outside the browser: dev and probe questions only.
const evalItems = [...suite.filter((i) => devIds.has(i.id)), ...probe];
write("eval-prompts.jsonl", evalItems.map((i) => ({ id: i.id, system: prompt.systemFor(i.question), user: i.question })));

// Does the prompt show the predicates each training query needs?
const needed = train.filter((r) => r.a.startsWith("find")).map((r) => {
  const shown = new Set(prompt.selection(r.q).map((s) => s.name));
  return [...new Set([...r.a.matchAll(/\b([a-z_]+)\(/g)].map((m) => m[1]).filter((p) => schema.names.has(p)))].every((p) => shown.has(p) || ["work", "person", "venue", "organisation", "exhibition"].includes(p));
});
const stats = {
  seed: Number(opts.seed), generated: rows.length, kept: kept.length, train: train.length, valid: valid.length, dropped,
  kinds: kept.reduce((o, r) => (bump(o, r.kind), o), {}), unsupported: kept.filter((r) => !r.a.startsWith("find")).length,
  predicatesCovered: meta.predicates.filter((p) => kept.some((r) => r.a.includes(`${p.name}(`))).length, predicates: meta.predicates.length,
  predicatesShownInFull: needed.filter(Boolean).length / needed.length,
  promptCharsMean: Math.round(train.reduce((n, r) => n + prompt.systemFor(r.q).length, 0) / train.length),
  environmentFingerprint: meta.environmentFingerprint,
};
writeFileSync(path.join(opts.out, "stats.json"), JSON.stringify(stats, null, 1) + "\n");
console.log(JSON.stringify(stats, null, 1));
for (const r of invalid.slice(0, 5)) console.log("INVALID", r.q, "\n", r.a, JSON.stringify(db.query(r.a).response).slice(0, 300));
for (const r of sample(train, 24)) console.log(`[${r.kind}] ${r.q}\n    ${r.a.replace(/\n\s*/g, " / ")}`);
