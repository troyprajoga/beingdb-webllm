import { readFileSync } from "node:fs";
import path from "node:path";
import { root } from "../../../scripts/lib/server.mjs";

// Experiment 2 dev/test split (eval/splits/exp2.json): "dev" = the 20 tuning
// questions, "test" = the other 46 (held out; needs final: true).
export const SPLIT_FILE = path.join(root, "eval/splits/exp2.json");
export function splitIds(split, suiteItems, { final = false } = {}) {
  if (!["dev", "test"].includes(split)) throw new Error(`--split must be dev or test, not '${split}'`);
  if (split === "test" && !final)
    throw new Error("--split test runs the held-out questions: only for final Experiment 2 scores, after tuning is finished. Add --final to confirm.");
  const spec = JSON.parse(readFileSync(SPLIT_FILE, "utf8"));
  const unknown = spec.dev.filter((id) => !suiteItems.some((i) => i.id === id));
  if (unknown.length) throw new Error(`${path.relative(root, SPLIT_FILE)} names questions not in this question file (${unknown.join(", ")}); use --questions ${spec.suite}`);
  const dev = new Set(spec.dev);
  return suiteItems.filter((i) => dev.has(i.id) === (split === "dev")).map((i) => i.id);
}
