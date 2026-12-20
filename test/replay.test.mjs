// node --test: replays of recorded benchmark runs over the data they ran on.
// The linked dataset moves on as the pack is cleaned up, so these load the
// REWIND export the runs used (beingdb-rewind-interviews 9faf73f, 168
// predicates, fingerprint sha256:72f26c19...), kept gzipped as a fixture.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import { ask } from "../src/pipeline.js";
import { buildSchema } from "../src/schema.js";
import { buildPrompt } from "../src/prompt.js";
import { loadBeingDB } from "../eval/node-beingdb.mjs";

const dataFile = fileURLToPath(new URL("../eval/test/fixtures/rewind-72f26c.browser.json.gz", import.meta.url));
const { db, summary } = await loadBeingDB({ dataFile });
const schema = buildSchema(db);
const prompt = buildPrompt(schema);

test("the replay fixture is the dataset the recorded runs used", () => {
  assert.equal(summary.environmentFingerprint, "sha256:72f26c197b218529990de9cdf11da453d667020f693dbc4ba5398aa4ac1ed01d");
  assert.deepEqual([summary.predicates, summary.facts], [168, 1842]);
});

// A generator that replays fixed replies and records every request.
function scripted(replies) {
  const calls = [];
  return {
    calls,
    async complete(messages, format, { temperature }) {
      calls.push({ messages: messages.map((m) => ({ ...m })), grammar: format === prompt.format ? "query_or_unsupported" : "query_only", temperature });
      const text = replies[Math.min(calls.length - 1, replies.length - 1)];
      return { text, ms: 1000, usage: null, finish: "stop", request: { temperature } };
    },
  };
}

const run = (replies, opts = {}) => {
  const generator = scripted(replies);
  return ask({ question: "q", generator, db, schema, prompt, ...opts }).then((r) => ({ r, generator }));
};

// Benchmark records (questions.jsonl) of a saved run kept as a test fixture.
const FIXTURES = { "20261006T135634Z": "run9-model", "20261006T164839Z": "run10-db-guided" };
const recordsOf = (prefix) =>
  readFileSync(new URL(`../eval/test/fixtures/${FIXTURES[prefix]}/questions.jsonl`, import.meta.url), "utf8").trim().split("\n").map(JSON.parse);

// Validation errors newer BeingDB reports on queries the recorded runs saw:
// 0.5.6 also rejects a find or order by variable that no pattern binds (e.g.
// one used only inside not or in a comparison), with their hints, and 0.5.7 a
// comparison variable bound only in an optional or another either branch.
// Such lines are dropped unless the recording has them.
const NEWER_VALIDATION_LINES = [
  /^- 'find' projects unbound variable \w+$/,
  /^- 'order by' references unbound variable \w+$/,
  /^- Comparison uses variable \w+, which has no value where the comparison runs; /,
  /^Every find variable must appear in a clause; remove it or add the clause that binds it\.$/,
  /^An order by variable must appear in a clause; remove the order by or bind it\.$/,
];
function withoutNewerValidation(now, was) {
  if (now === null || was === null) return now;
  const recorded = new Set(was.split("\n"));
  return now
    .split("\n")
    .filter((l) => recorded.has(l) || !NEWER_VALIDATION_LINES.some((re) => re.test(l)))
    .join("\n");
}
const recordedMessages = (r, rec) =>
  r.attempts.map((a, i) => withoutNewerValidation(a.feedback ?? null, rec.attempts[i]?.feedback ?? null));

// Where BeingDB proves no repair, proven-only must be run 9: replaying Run 9's
// recorded replies, every such question reproduces Run 9 exactly.
test("proven-only without a proven repair is exactly run 9 (Run 9 replay)", async () => {
  let same = 0;
  for (const rec of recordsOf("20261006T135634Z")) {
    const { r, generator } = await run(rec.attempts.map((a) => a.raw), { repairPolicy: "proven-only", maxRepairs: 2 });
    if (r.calls.deterministicRepairs > 0) continue;
    const id = rec.question.id;
    same++;
    assert.equal(r.outcome, rec.outcome, `${id} outcome`);
    assert.deepEqual(generator.calls.map((c) => c.grammar), rec.attempts.map((a) => a.grammar), `${id} grammars`);
    assert.deepEqual(recordedMessages(r, rec), rec.attempts.map((a) => a.feedback), `${id} repair messages`);
    assert.deepEqual(r.attempts.map((a) => a.db?.status ?? null), rec.attempts.map((a) => a.beingdb?.status ?? null), `${id} BeingDB status`);
  }
  assert.ok(same >= 40, `${same} questions without a proven repair`);
});

// Replaying every model reply recorded by the Run 9 benchmark through the
// default pipeline must reproduce Run 9's grammars, repair messages and outcomes.

// Run 10 (db-guided) replayed from its recorded replies: same path, BeingDB
// diagnoses, proven repairs, repair messages and outcomes. Run 10 predates
// BeingDB 0.1.7's unsatisfiable_comparison diagnostic, which now adds lines to
// two recorded messages (e16, u05), and 0.4.1's contains hint, which extends a
// line (h02); only those additions are tolerated.
const NEWER_DIAGNOSTIC_LINE = /^- No \w+ fact has a value at argument \d+ satisfying .+, so the query returns no rows\./;
// BeingDB 0.4.1 may append a contains hint to a recorded diagnostic line.
const CONTAINS_HINT = / Values there contain ".*?" \(.*?\): put a variable there and add \w+ contains ".*?"\./;
function assertRecordedMessage(now, was, label) {
  if (now !== null) now = now.split("\n").map((l) => l.replace(CONTAINS_HINT, "")).join("\n");
  now = withoutNewerValidation(now, was);
  if (now === was || now === null || was === null) return assert.equal(now, was, label);
  const nowLines = now.split("\n");
  const wasLines = was.split("\n");
  let k = 0;
  for (const line of nowLines) {
    if (k < wasLines.length && line === wasLines[k]) k++;
    else
      assert.ok(
        NEWER_DIAGNOSTIC_LINE.test(line) || ["BeingDB also found:", "Relevant predicates:"].includes(line) || line.startsWith("  "),
        `${label}: unexpected line ${JSON.stringify(line)}`,
      );
  }
  assert.equal(k, wasLines.length, `${label}: recorded lines missing`);
  assert.ok(nowLines.some((l) => NEWER_DIAGNOSTIC_LINE.test(l)), `${label}: differs without a newer diagnostic`);
}
// Recorded queries that failed at run time and BeingDB 0.5.6+ now rejects at
// validation: m03's second query compares Year, which no pattern binds.
const NOW_INVALID = new Set(["m03/1"]);
// Such an attempt stops after its diagnose instead of also executing.
function expectedEfficiency(rec, id) {
  let attempt = -1;
  const path = rec.efficiency.path.filter((step) => {
    if (step === "diagnose") attempt++;
    return !(step === "execute" && NOW_INVALID.has(`${id}/${attempt}`));
  });
  const dropped = rec.efficiency.path.length - path.length;
  const { beingdb, execute } = rec.efficiency.calls;
  return { path, calls: { ...rec.efficiency.calls, beingdb: beingdb - dropped, execute: execute - dropped } };
}
test("db-guided repair reproduces Run 10 exactly from its recorded replies", async () => {
  const records = recordsOf("20261006T164839Z");
  assert.equal(records.length, 50);
  for (const rec of records) {
    const { r, generator } = await run(rec.attempts.map((a) => a.raw), { dbGuided: true, maxRepairs: 2 });
    const id = rec.question.id;
    assert.equal(r.outcome, rec.outcome, `${id} outcome`);
    assert.deepEqual(generator.calls.map((c) => c.grammar), rec.attempts.map((a) => a.grammar), `${id} grammars`);
    assert.equal(r.attempts.length, rec.attempts.length, `${id} attempts`);
    r.attempts.forEach((a, i) => {
      if (!NOW_INVALID.has(`${id}/${i}`))
        return assertRecordedMessage(a.feedback ?? null, rec.attempts[i].feedback ?? null, `${id} repair message ${i}`);
      assert.equal(rec.attempts[i].beingdb?.status, "error", `${id}/${i} recorded as a run-time error`);
      assert.equal(a.db?.status, "invalid", `${id}/${i} now rejected at validation`);
      assert.match(a.feedback, /^- Comparison uses variable Year, which has no value where the comparison runs; /m);
    });
    assert.deepEqual(r.attempts.map((a) => a.reply.dsl ?? null), rec.attempts.map((a) => a.reply.dsl ?? null), `${id} judged queries`);
    assert.deepEqual(
      r.attempts.map((a) => a.db?.status ?? null),
      rec.attempts.map((a, i) => (NOW_INVALID.has(`${id}/${i}`) ? "invalid" : a.beingdb?.status ?? null)),
      `${id} BeingDB status`,
    );
    const expected = expectedEfficiency(rec, id);
    assert.deepEqual(r.path, expected.path, `${id} path`);
    assert.deepEqual(r.calls, expected.calls, `${id} calls`);
    assert.deepEqual(r.deterministicRepairs, rec.efficiency.deterministicRepairs, `${id} proven repairs`);
  }
});
test("with db-guided repair off, Run 9 is reproduced exactly from its recorded replies", async () => {
  const records = recordsOf("20261006T135634Z");
  assert.equal(records.length, 50);
  for (const rec of records) {
    const { r, generator } = await run(rec.attempts.map((a) => a.raw), { maxRepairs: 2 });
    const id = rec.question.id;
    assert.equal(r.outcome, rec.outcome, `${id} outcome`);
    assert.equal(r.attempts.length, rec.attempts.length, `${id} attempts`);
    assert.deepEqual(generator.calls.map((c) => c.grammar), rec.attempts.map((a) => a.grammar), `${id} grammars`);
    assert.deepEqual(recordedMessages(r, rec), rec.attempts.map((a) => a.feedback), `${id} repair messages`);
    assert.deepEqual(r.attempts.map((a) => a.db?.status ?? null), rec.attempts.map((a) => a.beingdb?.status ?? null), `${id} BeingDB status`);
  }
});

test("with annotations stripped, the replay data reproduces the run-8 baseline schema", async () => {
  // Uses the fixture: annotations were added to the pack after Run 8, and later data changes move the hash.
  const meta = db.predicates();
  const stripped = {
    ...meta,
    predicates: meta.predicates.map(({ description, ...p }) => ({
      ...p,
      arguments: p.arguments.map(({ role, semanticType, ...a }) => a),
    })),
  };
  const schema = buildSchema({ ...db, predicates: () => stripped });
  // schemaText hash recorded by the 20261005T160921Z Llama baseline benchmark.
  assert.equal(
    createHash("sha256").update(schema.text).digest("hex"),
    "7fe2fa162c001c09e1d58f5e98cb3679ac244b7076989368312edc1eb901ab37",
  );
});

