// Resource sampling during a benchmark run (toolkit, WP4).
//
// The browser cannot see real memory use: WebLLM only reports its own VRAM
// estimate and performance.memory covers the JS heap. So the Node driver samples
// the machine from outside while the browser works:
//   - system RAM in use (os.totalmem() - os.freemem()), on every platform;
//   - dedicated GPU memory in use, GPU utilisation, power and temperature, via
//     nvidia-smi when an NVIDIA GPU is present (Windows and Linux).
// On Apple Silicon the GPU shares system RAM, so the RAM series is the model's
// footprint there. Other GPUs (AMD, Intel) get RAM only, recorded as such.
//
// Each sample is tagged with the current phase (idle, load, smoke, warmup,
// questions) so the summary can give peak and peak-above-idle per phase:
// "peak above idle during load" is the best available estimate of what the
// model costs in memory on this machine.
import { execFile } from "node:child_process";
import os from "node:os";

const NVSMI_FIELDS = ["memory.used", "memory.total", "utilization.gpu", "power.draw", "temperature.gpu", "name", "driver_version"];

function nvidiaSmi(timeoutMs = 2000) {
  return new Promise((resolve) => {
    execFile(
      "nvidia-smi",
      [`--query-gpu=${NVSMI_FIELDS.join(",")}`, "--format=csv,noheader,nounits"],
      { timeout: timeoutMs, windowsHide: true },
      (err, stdout) => {
        if (err || !stdout) return resolve(null);
        // One line per NVIDIA GPU; laptops normally have one.
        const gpus = stdout
          .trim()
          .split(/\r?\n/)
          .map((line) => {
            const v = line.split(",").map((s) => s.trim());
            const n = (s) => (s === undefined || s === "" || /N\/A|not supported/i.test(s) ? null : Number(s));
            return { memoryUsedMB: n(v[0]), memoryTotalMB: n(v[1]), utilizationPercent: n(v[2]), powerW: n(v[3]), temperatureC: n(v[4]), name: v[5] ?? null, driver: v[6] ?? null };
          });
        resolve(gpus);
      },
    );
  });
}

const r1 = (x) => (x === null || x === undefined ? null : Math.round(x * 10) / 10);

export class ResourceSampler {
  constructor({ intervalMs = 1000 } = {}) {
    this.intervalMs = intervalMs;
    this.samples = [];
    this.phase = "idle";
    this.timer = null;
    this.nvidia = null; // null = unknown yet, false = not available
    this.gpuInfo = null;
    this.t0 = null;
    this.busy = false;
  }

  async start() {
    this.t0 = Date.now();
    const first = await nvidiaSmi(5000);
    this.nvidia = !!first;
    if (first) this.gpuInfo = first.map((g) => ({ name: g.name, driver: g.driver, memoryTotalMB: g.memoryTotalMB }));
    await this.sample();
    this.timer = setInterval(() => this.sample(), this.intervalMs);
    this.timer.unref?.();
  }

  setPhase(phase) {
    this.phase = phase;
    // A sample at every phase boundary, so short phases are never empty.
    this.sample();
  }

  async sample() {
    if (this.busy) return;
    this.busy = true;
    try {
      const phase = this.phase;
      const s = { ms: Date.now() - this.t0, phase, ramUsedMB: Math.round((os.totalmem() - os.freemem()) / 2 ** 20) };
      if (this.nvidia) {
        const g = await nvidiaSmi();
        if (g) {
          s.gpuMemoryUsedMB = g.reduce((a, x) => a + (x.memoryUsedMB ?? 0), 0);
          s.gpuUtilPercent = Math.max(...g.map((x) => x.utilizationPercent ?? 0));
          s.gpuPowerW = r1(g.reduce((a, x) => a + (x.powerW ?? 0), 0));
          s.gpuTempC = Math.max(...g.map((x) => x.temperatureC ?? 0));
        }
      }
      this.samples.push(s);
    } finally {
      this.busy = false;
    }
  }

  stop() {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
  }

  summary() {
    return summariseSamples(this.samples, { intervalMs: this.intervalMs, nvidia: this.nvidia, gpuInfo: this.gpuInfo, totalRamMB: Math.round(os.totalmem() / 2 ** 20) });
  }
}

const PHASES = ["idle", "load", "smoke", "warmup", "questions"];

export function summariseSamples(samples, { intervalMs = null, nvidia = null, gpuInfo = null, totalRamMB = null } = {}) {
  const max = (xs) => (xs.length ? Math.max(...xs) : null);
  const mean = (xs) => (xs.length ? r1(xs.reduce((a, x) => a + x, 0) / xs.length) : null);
  const vals = (ss, k) => ss.map((s) => s[k]).filter((x) => typeof x === "number" && Number.isFinite(x));
  const idle = samples.filter((s) => s.phase === "idle");
  // Idle baseline: the median of the idle samples (before the model is loaded).
  const median = (xs) => {
    if (!xs.length) return null;
    const v = [...xs].sort((a, b) => a - b);
    return v[Math.floor(v.length / 2)];
  };
  const baseRam = median(vals(idle, "ramUsedMB"));
  const baseGpu = median(vals(idle, "gpuMemoryUsedMB"));
  const phases = {};
  for (const p of PHASES) {
    const ss = samples.filter((s) => s.phase === p);
    if (!ss.length) continue;
    const peakRam = max(vals(ss, "ramUsedMB"));
    const peakGpu = max(vals(ss, "gpuMemoryUsedMB"));
    phases[p] = {
      samples: ss.length,
      peakRamUsedMB: peakRam,
      peakRamAboveIdleMB: peakRam !== null && baseRam !== null ? peakRam - baseRam : null,
      peakGpuMemoryUsedMB: peakGpu,
      peakGpuMemoryAboveIdleMB: peakGpu !== null && baseGpu !== null ? peakGpu - baseGpu : null,
      meanGpuUtilPercent: mean(vals(ss, "gpuUtilPercent")),
      meanGpuPowerW: mean(vals(ss, "gpuPowerW")),
      maxGpuTempC: max(vals(ss, "gpuTempC")),
    };
  }
  const active = samples.filter((s) => s.phase !== "idle");
  const peakRam = max(vals(active, "ramUsedMB"));
  const peakGpu = max(vals(active, "gpuMemoryUsedMB"));
  return {
    method:
      "Node samples the host every intervalMs: system RAM in use (os.totalmem - os.freemem) and, with an NVIDIA GPU, nvidia-smi memory.used / utilization / power. " +
      "Values are whole-machine, not per-process: close other applications. 'Above idle' subtracts the median before the model loaded.",
    intervalMs,
    nvidiaSmi: nvidia,
    gpus: gpuInfo,
    totalRamMB,
    idle: { ramUsedMB: baseRam, gpuMemoryUsedMB: baseGpu },
    peak: {
      ramUsedMB: peakRam,
      ramAboveIdleMB: peakRam !== null && baseRam !== null ? peakRam - baseRam : null,
      gpuMemoryUsedMB: peakGpu,
      gpuMemoryAboveIdleMB: peakGpu !== null && baseGpu !== null ? peakGpu - baseGpu : null,
    },
    phases,
    samples: samples.length,
  };
}
