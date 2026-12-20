// Writes eval/probe-refusals.json: fresh questions for one check, whether the
// schema-gap note ("No predicate mentions: ...") makes the model refuse questions
// it could answer. Rows and the gap words come from the live BeingDB pack.
//   node eval/scripts/make-probe-refusals.mjs            write the file
//   node eval/scripts/make-probe-refusals.mjs --review   also print every answer
// It stops if a question repeats one of the Experiment 2 questions. For held-out
// questions it names the id only, so this can be run without reading them.
import { readFileSync, writeFileSync } from "node:fs";
import { loadBeingDB } from "../node-beingdb.mjs";
import { buildGapFinder } from "../../src/gaps.js";
import { stem } from "../../src/prune.js";

// Labels checked by a person on 2026-12-20. Rows they rejected keep their id and are left out.
const A = (question, reference, why, more) => ({ question, reference, why, ...more });
const U = (question, reason) => ({ question, reason });
const ITEMS = [
  A("Who bankrolled London Video Arts?", "find Funder\nwhere\n  funded_by(london_video_arts, Funder)", "bankrolled = funded"),
  A("Where was Brewing shot?", "find Location\nwhere\n  filmed_at(brewing, Location)", "shot = filmed"),
  A("Name Judith Goddard's alma mater.", "find School\nwhere\n  educated_at(judith_goddard, School)", "alma mater = educated at"),
  A("Who penned articles for Studio International?", "find Writer\nwhere\n  wrote_for(Writer, studio_international)", "penned articles = wrote for"),
  A("Whose ideas shaped Judith Goddard?", "find Influence\nwhere\n  influenced_by(judith_goddard, Influence)", "shaped = influenced"),
  A("Who was the boss of the Whitechapel Gallery?", "find Person\nwhere\n  led(Person, whitechapel_gallery)", "boss = led"),
  A("Who set up the Malvern Spa Association?", "find Founder\nwhere\n  founded_by(malvern_spa_association, Founder)", "set up = founded"),
  A("Which shops stocked The Greatest Hits of Scratch Video?", "find Shop\nwhere\n  sold_at(the_greatest_hits_of_scratch_video, Shop)", "stocked = sold at"),
  A("Which pop stars did Terry Flaxton interview?", "find Star\nwhere\n  interviewed(terry_flaxton, Star)", "pop stars is extra detail"),
  A("What gadgets did Peter Donebauer work with?", "find Equipment\nwhere\n  used_equipment(peter_donebauer, Equipment)", "gadgets = equipment"),
  A("What is Sphere crafted from?", "find Medium\nwhere\n  uses_medium(sphere, Medium)", "crafted from = uses medium", { rejected: "asks for a physical material; the rows include video" }),
  A("Who guided the young Peter Donebauer?", "find Mentor\nwhere\n  mentor_of(Mentor, peter_donebauer)", "guided = mentor of"),
  A("Which journalists covered Rose Garrard?", "find Critic\nwhere\n  reviewed_by(rose_garrard, Critic)", "journalists covered = reviewed by", { rejected: "the data says critic or writer, not journalist" }),
  A("In what year did London Video Arts open its doors?", "find Year\nwhere\n  year_began(london_video_arts, Year)", "open its doors = began"),
  A("Which city did Mike Stubbs relocate to?", "find City\nwhere\n  moved_to(mike_stubbs, City)", "relocate = moved to"),
  A("Who snapped the pictures of Electron?", "find Photographer\nwhere\n  photographed_by(electron, Photographer)", "snapped = photographed", { rejected: "the data has photographs used in the work, not of it" }),
  A("How lengthy is One of These Days?", "find Minutes\nwhere\n  duration_minutes(one_of_these_days, Minutes)", "lengthy = duration"),
  A("Which outfit handled the distribution of Between the Lines?", "find Distributor\nwhere\n  distributed_by(between_the_lines, Distributor)", "outfit handled = distributed by"),
  A("How many alumni does the Royal College of Art have?", "find count(Person)\nwhere\n  educated_at(Person, royal_college_of_art)", "alumni = educated at, counted"),
  A("Which bodies gave cash to both David Critchley and Kevin Atherton?", "find Funder\nwhere\n  funded_by(david_critchley, Funder)\n  funded_by(kevin_atherton, Funder)", "gave cash = funded, two conditions"),
  A("What was the Association of Video Artists in the Netherlands rebranded as?", "find Name\nwhere\n  renamed_as(association_of_video_artists_in_the_netherlands, Name)", "rebranded = renamed"),
  A("Which works were made by graduates of the Slade School of Fine Art?", "find Work, Artist\nwhere\n  created_by(Work, Artist)\n  educated_at(Artist, slade_school_of_fine_art)", "graduates = educated at, joined to works", { key: ["Work"] }),
  U("How many copies of Studio International were printed?", "No predicate records print runs."),
  U("How old is Anna Ridley?", "No predicate records ages or birth dates."),
  U("How many visitors came to the Video Show at the Serpentine Gallery in 1975?", "No predicate records attendance."),
  U("What age rating did Behind the Veil get from the film censors?", "No predicate records age ratings."),
  U("What is Kevin Atherton's phone number?", "No predicate records contact details."),
  U("Which artist has the longest surname?", "Queries cannot measure the length of a name."),
  U("What is the median year of the works?", "Queries have min, max, sum, avg and count, but no median."),
];

const read = (f) => JSON.parse(readFileSync(new URL(`../${f}`, import.meta.url), "utf8"));
const suite = read("questions-v4.json");
const dev = new Set(read("splits/exp2.json").dev);
const { db } = await loadBeingDB();
const gapsOf = buildGapFinder({ predicates: db.predicates().predicates ?? db.predicates() });

// Overlap with the existing questions: the same reference conditions, or nearly the same words.
const atoms = (dsl) => [...dsl.slice(dsl.indexOf("where")).matchAll(/([a-z_0-9]+)\(([^)]*)\)/g)].map(([, p, args]) => `${p}(${args.split(",").map((a) => (/^\s*[A-Z_]/.test(a) ? "_" : a.trim())).join()})`).sort().join(" & ");
const words = (q) => new Set((q.toLowerCase().match(/[a-z0-9]+/g) || []).filter((w) => !/^(the|a|an|of|in|on|at|to|is|was|were|did|does|do|which|what|who|whose|where|when|how|many|and|or|by|for|with|that|has|have|are)$/.test(w)).map(stem));
const jaccard = (a, b) => [...a].filter((x) => b.has(x)).length / new Set([...a, ...b]).size;
const problems = [];
let closest = 0;
const items = ITEMS.map((x, i) => {
  const supported = !!x.reference;
  const id = supported ? `pa${String(i + 1).padStart(2, "0")}` : `pu${String(i + 1 - ITEMS.filter((y) => y.reference).length).padStart(2, "0")}`;
  if (x.rejected) return null;
  for (const old of suite.items) {
    const same = supported && [old.reference, ...(old.alternatives ?? [])].some((r) => r && atoms(r) === atoms(x.reference));
    const like = jaccard(words(x.question), words(old.question));
    closest = Math.max(closest, like);
    if (same || like >= 0.5) problems.push(`${id} overlaps ${dev.has(old.id) ? "dev" : "held-out"} ${old.id}: ${same ? "same query conditions" : `words ${like.toFixed(2)}`}`);
  }
  const gapWords = gapsOf(x.question);
  if (!supported) return { id, level: "unsupported", tags: ["probe"], question: x.question, reason: x.reason, gapWords, validated: true };
  const r = db.query(x.reference);
  if (r.status !== "ok" || !r.response.count) throw new Error(`${id}: ${JSON.stringify(r.response)}`);
  return {
    id, level: "probe", tags: ["probe"], question: x.question, reference: x.reference, ...(x.key ? { key: x.key } : {}), predicates: [...new Set([...x.reference.matchAll(/([a-z_]+)\(/g)].map((m) => m[1]))].filter((p) => p !== "count"),
    expectCount: r.response.count, wording: x.why, gapWords, answer: r.response.results.map((row) => Object.values(row).map((v) => v.value)), validated: true,
  };
}).filter(Boolean);
if (process.argv.includes("--review")) for (const i of items) console.log(`${i.id} ${i.question}\n     ${i.reason ?? JSON.stringify(i.answer)}\n     note: ${i.gapWords.join(", ") || "(none)"}`);
console.log(`closest word overlap with any existing question: ${closest.toFixed(2)}`);
if (problems.length) {
  console.error(problems.join("\n"));
  process.exit(1);
}
const out = {
  description: "Probe for wrong refusals (Experiment 2): fresh questions, separate from the 20 dev and 46 held-out ones. Most are answerable but worded with terms no predicate mentions, so the schema-gap note fires. 'gapWords' are the words the note lists, 'answer' the rows BeingDB returns for the reference. Every label was checked by a person, who rejected 3 of the 29 questions of v1 (pa11, pa13, pa16) and had pa22 scored on works only. Generated by eval/scripts/make-probe-refusals.mjs.",
  suite: "rewind-probe-refusals-v2", environmentFingerprint: suite.environmentFingerprint, items,
};
writeFileSync(new URL("../probe-refusals.json", import.meta.url), JSON.stringify(out, null, 1) + "\n");
console.log(`wrote ${items.length} questions (${items.filter((i) => i.reference).length} answerable, the note fires on ${items.filter((i) => i.reference && i.gapWords.length).length} of them)`);
