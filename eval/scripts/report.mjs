// Toolkit report: one row per model x machine x condition, and the
// accuracy-vs-cost charts (one dot per model).
//
//   npm run report                                  every complete run under eval/results/benchmarks/
//   npm run report -- <run dir> <run dir> ...        only these runs
//   npm run report -- --out eval/results/report     output folder [eval/results/report]
//   npm run report -- --condition toolkit-v2         only runs with this --condition label
//   npm run report -- --include-partial              also use --ids runs (marked partial)
//
// Writes report.csv (one row per group) and report.html (charts + table; open it
// in a browser, no server needed). Only runs with status "complete" are used.
// Trials of the same model on the same machine and condition are pooled: their
// accuracy is averaged and their timings are the median over all questions.
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import { listRuns, loadRun } from "./lib/runs.mjs";
import { aggregate } from "./lib/summary.mjs";
import { root } from "../../scripts/lib/server.mjs";

const { values, positionals } = parseArgs({
  options: { out: { type: "string" }, condition: { type: "string" }, "include-partial": { type: "boolean" }, help: { type: "boolean", short: "h" } },
  allowPositionals: true,
});
if (values.help) {
  console.log(
    "npm run report -- [--out <dir>] [--include-partial] [run dirs ...]\n\nWrites report.csv and report.html (accuracy vs time per question, load time and memory; one dot per model).",
  );
  process.exit(0);
}
const outDir = path.resolve(values.out || path.join(root, "eval", "results", "report"));

// Parameter counts (billions) for models whose id does not say it.
const KNOWN_PARAMS = { "Phi-3.5-mini": 3.8, "Phi-3-mini": 3.8, "Phi-4-mini": 3.8, "gemma-4-E2B": 2, "SmolLM2-360M": 0.36, "SmolLM2-135M": 0.135 };
function describeModel(id) {
  const quant = id.match(/-(q\d+f\d+(?:_\d)?)/)?.[1] ?? null;
  let params = null;
  for (const [k, v] of Object.entries(KNOWN_PARAMS)) if (id.startsWith(k)) params = v;
  if (params === null) {
    const m = id.match(/(\d+(?:\.\d+)?)([BM])\b/i) ?? id.match(/-(\d+(?:\.\d+)?)([bm])-/);
    if (m) params = Number(m[1]) / (m[2].toUpperCase() === "M" ? 1000 : 1);
  }
  const family = id.replace(/-q\d+f\d+.*$/, "").replace(/-MLC.*$/, "");
  // Bits per weight: q4 = 4-bit weights, q0 = unquantised (16 or 32-bit, per the fN part).
  const bits = quant ? (quant.startsWith("q0") ? Number(quant.match(/f(\d+)/)[1]) : Number(quant.match(/^q(\d+)/)[1])) : null;
  return { family, quant, params, weightBits: bits };
}

const paths = positionals.length ? positionals : listRuns();
if (!paths.length) {
  console.error("no runs found (run a benchmark first, or pass run directories)");
  process.exit(1);
}

const groups = new Map();
const skipped = [];
for (const p of paths) {
  let run;
  try {
    run = await loadRun(p);
  } catch (e) {
    skipped.push(`${p}: ${e.message}`);
    continue;
  }
  const m = run.meta;
  if (m.legacy || m.status !== "complete") {
    skipped.push(`${path.basename(run.path)}: status ${m.status}`);
    continue;
  }
  if (values.condition && m.labels?.condition !== values.condition) {
    skipped.push(`${path.basename(run.path)}: condition ${m.labels?.condition}`);
    continue;
  }
  if (m.suite?.partial && !values["include-partial"]) {
    skipped.push(`${path.basename(run.path)}: partial (--ids) run`);
    continue;
  }
  const host = m.environment?.observed?.host;
  const machine = m.labels?.machine || host?.hardwareModel || "unknown machine";
  const key = [m.model.id, machine, m.labels?.condition ?? "", m.suite?.id ?? "", m.model.load?.chatConfig?.context_window_size ?? ""].join("\u0000");
  const g = groups.get(key) ?? { model: m.model.id, label: m.model.label, machine, condition: m.labels?.condition ?? null, suite: m.suite?.id, runs: [], trials: [] };
  g.runs.push(run);
  g.trials.push(...run.byTrial);
  groups.set(key, g);
}

const median = (xs) => {
  const v = xs.filter((x) => typeof x === "number" && Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return null;
  return v.length % 2 ? v[(v.length - 1) / 2] : (v[v.length / 2 - 1] + v[v.length / 2]) / 2;
};
const maxOf = (xs) => {
  const v = xs.filter((x) => typeof x === "number" && Number.isFinite(x));
  return v.length ? Math.max(...v) : null;
};
const round = (x, d = 1) => (x === null || x === undefined ? null : Math.round(x * 10 ** d) / 10 ** d);
const sec = (ms, d = 1) => (typeof ms === "number" && Number.isFinite(ms) ? round(ms / 1000, d) : null);
const uniq = (xs) => [...new Set(xs.filter((x) => x !== null && x !== undefined))];

const rows = [...groups.values()].map((g) => {
  const agg = aggregate(g.trials);
  const t = agg.timing;
  const metas = g.runs.map((r) => r.meta);
  const c = agg.counts;
  const total = c.questions.mean;
  const repo = (m) => m.provenance?.repositories?.["beingdb-webllm"];
  const loads = metas.map((m) => m.model.load).filter((l) => l?.ok);
  const res = metas.map((m) => m.resources).filter(Boolean);
  const d = describeModel(g.model);
  const host = metas[0].environment?.observed?.host;
  const gpu = metas[0].environment?.observed?.browser?.webgpu?.adapter?.info;
  return {
    model: g.model,
    family: d.family,
    params_b: d.params,
    quant: d.quant,
    weight_bits: d.weightBits,
    machine: g.machine,
    condition: g.condition,
    suite: g.suite,
    runs: g.runs.length,
    trials: agg.trials,
    questions: total,
    overall_correct: c.overallCorrect.mean,
    overall_correct_min: c.overallCorrect.min,
    overall_correct_max: c.overallCorrect.max,
    accuracy_pct: round((100 * c.overallCorrect.mean) / total),
    supported_correct: c.finalCorrect.mean,
    supported: c.supported.mean,
    unsupported_detected: c.unsupportedDetected.mean,
    unsupported: c.unsupported.mean,
    fabricated: c.fabricated.mean,
    median_s_per_question: sec(t.totalMsPerQuestion?.median, 2),
    p90_s_per_question: sec(t.totalMsPerQuestion?.p90, 2),
    median_llm_s_per_question: sec(t.model.msPerQuestion?.median, 2),
    median_beingdb_ms_per_question: round(t.beingdb.msPerQuestion?.median, 2),
    median_prompt_tokens: t.model.firstAttemptPromptTokens?.median ?? null,
    median_prefill_tok_s: round(t.model.firstAttemptPrefillTokPerS?.median),
    median_decode_tok_s: round(t.model.decodeTokPerS?.median),
    context_window: uniq(metas.map((m) => m.model.load?.chatConfig?.context_window_size)).join(";") || null,
    model_calls_per_question: round(t.model.calls / (total * agg.trials), 2),
    load_s_cached: sec(median(loads.filter((l) => l.cachedAtLoad).map((l) => l.loadMs))),
    load_s_download: sec(median(loads.filter((l) => !l.cachedAtLoad).map((l) => l.loadMs))),
    webllm_vram_estimate_mb: round(metas[0].model.record?.vram_required_MB, 0),
    peak_gpu_mem_above_idle_mb: maxOf(res.map((r) => r.peak?.gpuMemoryAboveIdleMB)),
    peak_gpu_mem_used_mb: maxOf(res.map((r) => r.peak?.gpuMemoryUsedMB)),
    peak_ram_above_idle_mb: maxOf(res.map((r) => r.peak?.ramAboveIdleMB)),
    mean_gpu_power_w: round(median(res.map((r) => r.phases?.questions?.meanGpuPowerW))),
    host_os: host?.osProductVersion ?? host?.platform ?? null,
    cpu: host?.cpuModel ?? null,
    ram_gb: host?.totalMemoryBytes ? Math.round(host.totalMemoryBytes / 2 ** 30) : null,
    gpu: res[0]?.gpus?.[0]?.name ?? [gpu?.vendor, gpu?.architecture].filter(Boolean).join(" ") ?? null,
    power: uniq(metas.map((m) => m.environment?.observed?.host?.power?.source)).join(";") || null,
    tdr_delay_s: uniq(metas.map((m) => m.environment?.observed?.host?.tdrDelayS)).join(";") || null,
    browser: uniq(metas.map((m) => m.browser?.product)).join(";") || null,
    webllm: uniq(metas.map((m) => m.provenance?.packages?.["@mlc-ai/web-llm"])).join(";") || null,
    webllm_commit: uniq(metas.map((m) => repo(m)?.commit?.slice(0, 10))).join(";") || null,
    dirty_tree: metas.some((m) => repo(m)?.dirty),
    prompt: uniq(metas.map((m) => m.config?.prompt?.version)).join(";") || null,
    repair_policy: uniq(metas.map((m) => m.config?.pipeline?.repairPolicy)).join(";") || null,
    run_ids: g.runs.map((r) => r.meta.runId).join(";"),
  };
});
rows.sort((a, b) => a.machine.localeCompare(b.machine) || (a.params_b ?? 99) - (b.params_b ?? 99) || a.model.localeCompare(b.model));

mkdirSync(outDir, { recursive: true });
const cols = Object.keys(rows[0] ?? { model: null });
const csvCell = (v) => (v === null || v === undefined ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
writeFileSync(path.join(outDir, "report.csv"), [cols.join(","), ...rows.map((r) => cols.map((c) => csvCell(r[c])).join(","))].join("\n") + "\n");
writeFileSync(path.join(outDir, "report.html"), html(rows));

console.log(`${rows.length} model/machine group(s) from ${paths.length - skipped.length} run(s)`);
for (const r of rows)
  console.log(
    `  ${r.model.padEnd(40)} ${String(r.overall_correct).padStart(5)}/${r.questions} (${r.accuracy_pct}%)  ` +
      `${r.median_s_per_question ?? "-"} s/question  prefill ${r.median_prefill_tok_s ?? "-"} tok/s  decode ${r.median_decode_tok_s ?? "-"} tok/s  ` +
      `GPU mem ${r.peak_gpu_mem_above_idle_mb ?? "-"} MB  [${r.machine}]`,
  );
if (skipped.length) console.log(`skipped ${skipped.length}:\n  ${skipped.join("\n  ")}`);
console.log(`\n${path.join(outDir, "report.html")}\n${path.join(outDir, "report.csv")}`);

// ---------- HTML ----------

function html(rows) {
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const machines = uniq(rows.map((r) => r.machine));
  // Machines are the colour (at most 3 validate for a scatter); models are direct labels.
  const slot = (m) => Math.min(machines.indexOf(m), 2) + 1;
  const short = (r) => `${r.family.replace(/-Instruct$|-instruct$|-it$/, "")} ${r.quant ?? ""}`.trim();

  function scatter({ id, title, xKey, xLabel, note }) {
    const pts = rows.filter((r) => typeof r[xKey] === "number" && typeof r.accuracy_pct === "number");
    if (!pts.length) return `<section><h2>${esc(title)}</h2><p class="muted">No data yet for this axis. ${esc(note ?? "")}</p></section>`;
    const W = 720, H = 420, L = 56, R = 24, T = 16, B = 48;
    const xmax = Math.max(...pts.map((p) => p[xKey])) * 1.15 || 1;
    const nice = (v) => {
      const p = 10 ** Math.floor(Math.log10(v / 5));
      return [1, 2, 2.5, 5, 10].map((k) => k * p).find((k) => k >= v / 5);
    };
    const step = nice(xmax);
    const X = (v) => L + (v / xmax) * (W - L - R);
    const Y = (v) => T + (1 - v / 100) * (H - T - B);
    let g = "";
    for (let v = 0; v <= 100; v += 20) g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text class="tick" x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${v}%</text>`;
    for (let v = 0; v <= xmax; v += step) g += `<text class="tick" x="${X(v)}" y="${H - B + 18}" text-anchor="middle">${+v.toFixed(2)}</text>`;
    g += `<line class="axis" x1="${L}" x2="${W - R}" y1="${Y(0)}" y2="${Y(0)}"/>`;
    g += `<text class="axis-label" x="${(L + W - R) / 2}" y="${H - 8}" text-anchor="middle">${esc(xLabel)}</text>`;
    g += `<text class="axis-label" transform="translate(14 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">Overall correct (% of questions)</text>`;
    const dots = pts
      .map((p) => {
        const cx = X(p[xKey]);
        const cy = Y(p.accuracy_pct);
        const anchor = cx > W - 160 ? "end" : "start";
        const dx = anchor === "end" ? -10 : 10;
        const tip = `${p.model}\n${p.machine}\n${p.overall_correct}/${p.questions} correct (${p.accuracy_pct}%)\n${xLabel}: ${p[xKey]}\ntrials: ${p.trials}`;
        return `<g class="pt" data-tip="${esc(tip)}"><circle cx="${cx}" cy="${cy}" r="14" fill="transparent"/><circle class="dot s${slot(p.machine)}" cx="${cx}" cy="${cy}" r="5.5"/><text class="lbl" x="${cx + dx}" y="${cy - 8}" text-anchor="${anchor}">${esc(short(p))}</text></g>`;
      })
      .join("");
    return `<section><h2>${esc(title)}</h2>${note ? `<p class="muted">${esc(note)}</p>` : ""}<svg id="${id}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)}">${g}${dots}</svg></section>`;
  }

  const legend =
    machines.length > 1
      ? `<div class="legend">${machines.map((m) => `<span><i class="sw s${slot(m)}"></i>${esc(m)}</span>`).join("")}</div>`
      : `<p class="muted">Machine: ${esc(machines[0] ?? "")}</p>`;
  const tcols = [
    ["model", "Model"], ["params_b", "Params (B)"], ["quant", "Quant"], ["machine", "Machine"], ["trials", "Trials"],
    ["overall_correct", "Correct"], ["accuracy_pct", "%"], ["supported_correct", "Answerable ✓"], ["unsupported_detected", "Unsupported ✓"],
    ["median_s_per_question", "s / question"], ["median_llm_s_per_question", "LLM s"], ["median_beingdb_ms_per_question", "BeingDB ms"],
    ["median_prefill_tok_s", "Prefill tok/s"], ["median_decode_tok_s", "Decode tok/s"], ["load_s_cached", "Load s (cache)"],
    ["peak_gpu_mem_above_idle_mb", "Peak GPU MB"], ["webllm_vram_estimate_mb", "WebLLM est. MB"], ["webllm_commit", "Commit"],
  ];
  const table = `<table><thead><tr>${tcols.map(([, h]) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows
    .map((r) => `<tr>${tcols.map(([k]) => `<td>${esc(r[k] ?? "–")}</td>`).join("")}</tr>`)
    .join("")}</tbody></table>`;

  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model trade-off report</title>
<style>
:root { color-scheme: light; --bg:#fff; --text:#191919; --muted:#666; --grid:#e6e6e6; --axis:#999; --s1:#257de0; --s2:#f47230; --s3:#00b894; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { color-scheme: dark; --bg:#191919; --text:#efefef; --muted:#9c9c9c; --grid:#333; --axis:#666; --s1:#338ced; --s2:#e76624; --s3:#00a888; } }
:root[data-theme="dark"] { color-scheme: dark; --bg:#191919; --text:#efefef; --muted:#9c9c9c; --grid:#333; --axis:#666; --s1:#338ced; --s2:#e76624; --s3:#00a888; }
body { background: var(--bg); color: var(--text); font: 14px/1.45 system-ui, sans-serif; margin: 0 auto; padding: 24px 16px; max-width: 1100px; }
h1 { font-size: 20px; margin: 0 0 4px; } h2 { font-size: 16px; margin: 28px 0 6px; }
.muted { color: var(--muted); margin: 4px 0; }
svg { width: 100%; max-width: 720px; height: auto; display: block; overflow: visible; }
.grid { stroke: var(--grid); } .axis { stroke: var(--axis); }
.tick, .axis-label { fill: var(--muted); font-size: 12px; } .lbl { fill: var(--text); font-size: 12px; }
.dot { stroke: var(--bg); stroke-width: 2; } .s1 { fill: var(--s1); background: var(--s1); } .s2 { fill: var(--s2); background: var(--s2); } .s3 { fill: var(--s3); background: var(--s3); }
.pt { cursor: default; } .pt:hover .dot { r: 7; }
.legend { display: flex; gap: 16px; flex-wrap: wrap; margin: 8px 0; } .sw { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }
.tablewrap { overflow-x: auto; } table { border-collapse: collapse; font-size: 12px; white-space: nowrap; }
th, td { padding: 4px 8px; border-bottom: 1px solid var(--grid); text-align: right; } th:first-child, td:first-child, th:nth-child(4), td:nth-child(4) { text-align: left; }
#tip { position: fixed; pointer-events: none; background: var(--bg); color: var(--text); border: 1px solid var(--axis); border-radius: 6px; padding: 6px 8px; font-size: 12px; white-space: pre; display: none; box-shadow: 0 2px 8px rgba(0,0,0,.15); }
</style></head><body>
<h1>Accuracy vs cost, one dot per model</h1>
<p class="muted">BeingDB natural-language query benchmark. Generated ${esc(new Date().toISOString().slice(0, 16).replace("T", " "))} UTC from ${rows.reduce((s, r) => s + r.runs, 0)} complete run(s). Up and to the left is better.</p>
${legend}
${scatter({ id: "c-time", title: "Accuracy vs time per question", xKey: "median_s_per_question", xLabel: "Median seconds per question (model + BeingDB)" })}
${scatter({ id: "c-mem", title: "Accuracy vs peak GPU memory", xKey: "peak_gpu_mem_above_idle_mb", xLabel: "Peak GPU memory above idle (MB, nvidia-smi)", note: "Measured with nvidia-smi during the run; runs recorded before the toolkit (or without an NVIDIA GPU) have no value." })}
${scatter({ id: "c-est", title: "Accuracy vs WebLLM's memory estimate", xKey: "webllm_vram_estimate_mb", xLabel: "WebLLM vram_required_MB (estimate, same for every machine)" })}
${scatter({ id: "c-load", title: "Accuracy vs model load time (from browser cache)", xKey: "load_s_cached", xLabel: "Load time from cache (s)" })}
<h2>All results</h2>
<div class="tablewrap">${table}</div>
<div id="tip"></div>
<script>
const tip = document.getElementById("tip");
document.querySelectorAll(".pt").forEach((p) => {
  p.addEventListener("mousemove", (e) => { tip.textContent = p.dataset.tip; tip.style.display = "block"; tip.style.left = e.clientX + 14 + "px"; tip.style.top = e.clientY + 14 + "px"; });
  p.addEventListener("mouseleave", () => (tip.style.display = "none"));
});
</script>
</body></html>
`;
}
