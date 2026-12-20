// Self-consistency voting over BeingDB results (Experiment 2, step 5).
//
// The question is asked several times: candidate 1 exactly as without voting
// (greedy), the others sampled. Each candidate goes through the normal pipeline
// (proven repairs, execution, repair calls), and the candidates vote with what
// BeingDB returned, not with the text of the query.
import { ask } from "./pipeline.js";

export const VOTE_VERSION = "result-vote/1";
const REFUSE = "UNSUPPORTED";

// A key that is equal when two results hold the same rows, whatever the variable
// names, column order, row order and duplicates.
export function resultKey(response) {
  const rows = response.results ?? [];
  const vars = response.variables ?? Object.keys(rows[0] ?? {});
  const cell = (row, v) => (row[v] ? `${row[v].type}:${JSON.stringify(row[v].value)}` : "null");
  const columns = vars.map((v, i) => ({ v, i, id: JSON.stringify(rows.map((r) => cell(r, v)).sort()) }));
  columns.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : a.i - b.i));
  return JSON.stringify([...new Set(rows.map((r) => JSON.stringify(columns.map((c) => cell(r, c.v)))))].sort());
}

// No rows, or a single count/sum of zero.
export function isEmptyResult(response) {
  const rows = response.results ?? [];
  if (!rows.length) return true;
  const values = Object.values(rows[0]);
  return rows.length === 1 && values.length === 1 && values[0]?.type === "integer" && Number(values[0].value) === 0;
}

export function ballot(run) {
  if (run.outcome === "unsupported") return { kind: "refuse", key: REFUSE };
  if (run.outcome !== "ok") return { kind: "failed", key: null };
  const response = run.attempts.at(-1).db.response;
  return { kind: isEmptyResult(response) ? "empty" : "answer", key: resultKey(response) };
}

// ballots: [{ kind, key }] in the order asked. Returns the index of the winner.
// 1. Failed and empty candidates are dropped.
// 2. Refuse or answer: the side with more of the remaining votes (tie: the side voted first).
// 3. If answering, the result with most votes (tie: the one found first).
// With nothing left, the first empty result, else candidate 1.
export function chooseVote(ballots) {
  const usable = ballots.map((b, i) => ({ ...b, i })).filter((b) => b.kind === "answer" || b.kind === "refuse");
  if (!usable.length) return Math.max(0, ballots.findIndex((b) => b.kind === "empty"));
  const refusals = usable.filter((b) => b.kind === "refuse");
  const answers = usable.filter((b) => b.kind === "answer");
  const refuse = refusals.length === answers.length ? usable[0].kind === "refuse" : refusals.length > answers.length;
  if (refuse) return refusals[0].i;
  const groups = new Map();
  for (const b of answers) groups.set(b.key, [...(groups.get(b.key) || []), b.i]);
  return [...groups.values()].reduce((best, g) => (g.length > best.length ? g : best))[0];
}

// Same options as ask(), plus votes and voteTemperature. Returns the winning
// candidate's run with the time and calls of all candidates, and `voting`.
export async function askVoting({ votes = 1, voteTemperature = 0.7, generator, temperature = 0, ...options }) {
  const t0 = performance.now();
  const seed = generator.options?.seed ?? 1;
  const runs = [];
  for (let i = 0; i < votes; i++) {
    const voter = { complete: (m, f, o) => generator.complete(m, f, { ...o, seed: seed + i, rewind: true }) };
    runs.push(await ask({ ...options, generator: voter, temperature: i === 0 ? temperature : voteTemperature }));
  }
  const ballots = runs.map(ballot);
  const chosen = chooseVote(ballots);
  const sum = (f) => runs.reduce((n, r) => n + f(r), 0);
  return {
    ...runs[chosen],
    llmMs: sum((r) => r.llmMs),
    dbMs: sum((r) => r.dbMs),
    totalMs: performance.now() - t0,
    voting: { version: VOTE_VERSION, votes, voteTemperature, chosen, ballots, runs },
  };
}
