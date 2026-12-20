// node --test: voting over BeingDB results (Experiment 2, step 5).
import { test } from "node:test";
import assert from "node:assert/strict";
import { askVoting, ballot, chooseVote, isEmptyResult, resultKey } from "../src/vote.js";
import { buildSchema } from "../src/schema.js";
import { buildPrompt } from "../src/prompt.js";
import { loadBeingDB } from "../eval/node-beingdb.mjs";

const linked = loadBeingDB();
const A = { kind: "answer", key: "a" }, B = { kind: "answer", key: "b" }, C = { kind: "answer", key: "c" };
const no = { kind: "refuse", key: "UNSUPPORTED" }, empty = { kind: "empty", key: "[]" }, failed = { kind: "failed", key: null };

test("the most common result wins; ties go to the one found first", () => {
  assert.equal(chooseVote([A]), 0);
  assert.equal(chooseVote([A, B, B]), 1);
  assert.equal(chooseVote([A, B, C]), 0);
  assert.equal(chooseVote([A, B, B, A, C]), 0);
});

test("failed and empty candidates have no vote", () => {
  assert.equal(chooseVote([failed, empty, A]), 2);
  assert.equal(chooseVote([empty, empty, A]), 2);
  assert.equal(chooseVote([failed, empty, failed]), 1);
  assert.equal(chooseVote([failed, failed]), 0);
});

test("a refusal needs more votes than all answers together, or a tie it was first in", () => {
  assert.equal(chooseVote([no, A, A]), 1);
  assert.equal(chooseVote([A, no, no]), 1);
  assert.equal(chooseVote([A, B, no, no, C]), 0);
  assert.equal(chooseVote([no, A]), 0);
  assert.equal(chooseVote([A, no]), 0);
  assert.equal(chooseVote([empty, no]), 1);
});

test("linked: result keys ignore names and order of variables and rows, not columns", async () => {
  const { db } = await linked;
  const key = (dsl) => resultKey(db.query(dsl).response);
  const base = key("find W, P\nwhere\n  created_by(W, P)");
  assert.equal(base, key("find Person, Work\nwhere\n  created_by(Work, Person)\norder by Person descending"));
  assert.notEqual(base, key("find W\nwhere\n  created_by(W, P)"));
  assert.ok(isEmptyResult(db.query("find W\nwhere\n  created_by(W, tate)").response));
  assert.ok(isEmptyResult(db.query("find count(W)\nwhere\n  created_by(W, tate)").response));
  assert.ok(!isEmptyResult(db.query("find count(W)\nwhere\n  created_by(W, P)").response));
});

test("linked: askVoting keeps candidate 1 greedy, samples the rest with other seeds, and adds up the time", async () => {
  const { db } = await linked;
  const schema = buildSchema(db);
  const right = "find P\nwhere\n  created_by(mandala, P)";
  const replies = ["find W\nwhere\n  created_by(W, _)", right, right.replaceAll("P", "Person")];
  const calls = [];
  const generator = { options: { seed: 7 }, complete: async (m, f, o) => (calls.push(o), { text: replies[calls.length - 1], ms: 10, finish: "stop" }) };
  const run = await askVoting({ question: "Who created Mandala?", generator, db, schema, prompt: buildPrompt(schema), repairPolicy: "db-guided", votes: 3, voteTemperature: 0.5 });
  assert.deepEqual(calls.map((c) => [c.temperature, c.seed]), [[0, 7], [0.5, 8], [0.5, 9]]);
  assert.equal(run.voting.chosen, 1);
  assert.equal(run.attempts.at(-1).reply.dsl, right);
  assert.equal(run.llmMs, 30);
  assert.deepEqual(run.voting.ballots.map((b) => b.kind), run.voting.runs.map((r) => ballot(r).kind));
});
