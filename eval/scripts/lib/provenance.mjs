// Software provenance and host facts recorded with every benchmark run.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, realpathSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { root } from "../../../scripts/lib/server.mjs";

const exec = (cmd, args, cwd) => {
  try {
    return execFileSync(cmd, args, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
  } catch {
    return null;
  }
};

export const sha256File = (file) => createHash("sha256").update(readFileSync(file)).digest("hex");
export const sha256Text = (text) => createHash("sha256").update(text).digest("hex");

// Paths (relative to the repo) that never make a tree "dirty": benchmark output.
const OUTPUT_PATHS = [/^eval\/results\//];

export function gitInfo(dir, name) {
  if (!dir || !existsSync(dir)) return { name, present: false };
  const top = exec("git", ["rev-parse", "--show-toplevel"], dir);
  if (!top) return { name, present: true, git: false };
  const lines = (exec("git", ["status", "--porcelain"], top) || "").split("\n").filter(Boolean);
  const changed = lines.filter((l) => !OUTPUT_PATHS.some((re) => re.test(l.slice(3))));
  const diff = exec("git", ["diff", "HEAD"], top) || "";
  return {
    name,
    present: true,
    git: true,
    commit: exec("git", ["rev-parse", "HEAD"], top),
    branch: exec("git", ["rev-parse", "--abbrev-ref", "HEAD"], top),
    describe: exec("git", ["describe", "--always", "--dirty", "--tags"], top),
    commitDate: exec("git", ["log", "-1", "--format=%cI"], top),
    remote: exec("git", ["config", "--get", "remote.origin.url"], top),
    // Uncommitted changes: results from a dirty tree do not correspond exactly to `commit`.
    dirty: changed.length > 0,
    changedFiles: changed.slice(0, 200),
    diffSha256: diff ? sha256Text(diff) : null,
  };
}

const packageVersion = (name) => {
  try {
    return JSON.parse(readFileSync(path.join(root, "node_modules", name, "package.json"), "utf8")).version;
  } catch {
    return null;
  }
};

export function vendorPaths() {
  const wasmDir = path.join(root, "vendor", "beingdb-wasm");
  const webllmDir = path.join(root, "vendor", "web-llm");
  const real = (p) => (existsSync(p) ? realpathSync(p) : null);
  // Resolved through the loader: vendor/beingdb-wasm is a directory of links into
  // ../beingdb-wasm/{prebuilt,data} (npm run link) or a link to its _build/default/web (--build).
  const loaderReal = real(path.join(wasmDir, "main.bc.wasm.js"));
  const wasmReal = loaderReal ? path.dirname(loaderReal) : null;
  const wasmRepo = wasmReal ? exec("git", ["rev-parse", "--show-toplevel"], wasmReal) : null;
  const runtimeKind = !wasmReal ? null : path.basename(wasmReal) === "prebuilt" ? "prebuilt" : "build";
  // beingdb-wasm vendors the BeingDB runtime through a symlink to ../beingdb.
  const beingdbRuntime = wasmRepo ? real(path.join(wasmRepo, "vendor", "beingdb_runtime")) : null;
  return { wasmDir, webllmDir, wasmReal, wasmRepo, runtimeKind, beingdbRuntime };
}

const readJson = (p) => {
  try {
    return JSON.parse(readFileSync(p, "utf8"));
  } catch {
    return null;
  }
};

export function provenance() {
  const v = vendorPaths();
  const assets = path.join(v.wasmDir, "main.bc.wasm.assets");
  const wasmModules = existsSync(assets) ? readdirSync(assets).filter((f) => f.endsWith(".wasm")) : [];
  const file = (p) => (p && existsSync(p) ? sha256File(p) : null);
  const runtime = v.runtimeKind === "prebuilt" ? readJson(path.join(v.wasmDir, "runtime.json")) : null;
  const dataMeta = readJson(path.join(v.wasmDir, "rewind.browser.meta.json"));
  return {
    repositories: {
      "beingdb-webllm": gitInfo(root, "beingdb-webllm"),
      "beingdb-wasm": gitInfo(v.wasmRepo, "beingdb-wasm"),
      beingdb: gitInfo(v.beingdbRuntime, "beingdb"),
    },
    // The build actually served to the browser (may predate the repositories' current commits).
    artefacts: {
      // "prebuilt": beingdb-wasm's committed runtime (npm run link); "build": a local build (--build).
      beingdbWasmRuntime: v.runtimeKind,
      // prebuilt/runtime.json: the BeingDB commit, toolchain and runtime-sources hash it was built from.
      beingdbWasmPrebuilt: runtime && { beingdb: runtime.beingdb, sources: runtime.sources, toolchain: runtime.toolchain },
      beingdbWasmLoaderSha256: file(path.join(v.wasmDir, "main.bc.wasm.js")),
      beingdbWasmModules: Object.fromEntries(wasmModules.map((f) => [f, sha256File(path.join(assets, f))])),
      rewindDataSha256: file(path.join(v.wasmDir, "rewind.browser.json")),
      // data/rewind.browser.meta.json: the dataset's fingerprint and the facts/BeingDB commits it was built from.
      rewindDataMeta: dataMeta && {
        environmentFingerprint: dataMeta.environmentFingerprint,
        predicates: dataMeta.predicates,
        facts: dataMeta.facts,
        source: dataMeta.source,
        beingdb: dataMeta.beingdb,
      },
    },
    packages: {
      "@mlc-ai/web-llm": packageVersion("@mlc-ai/web-llm"),
      "playwright-core": packageVersion("playwright-core"),
    },
    node: process.version,
  };
}

// Memory state at one moment: swapping during a run inflates model and BeingDB timings.
export function memorySnapshot() {
  const snap = { at: new Date().toISOString(), freeBytes: os.freemem(), swapUsedBytes: null, swapTotalBytes: null, freePercent: null };
  const mb = (s) => Math.round(parseFloat(s) * 2 ** 20);
  if (os.platform() === "darwin") {
    const swap = exec("sysctl", ["-n", "vm.swapusage"]);
    snap.swapTotalBytes = swap?.match(/total = ([\d.]+)M/) ? mb(swap.match(/total = ([\d.]+)M/)[1]) : null;
    snap.swapUsedBytes = swap?.match(/used = ([\d.]+)M/) ? mb(swap.match(/used = ([\d.]+)M/)[1]) : null;
    const free = exec("memory_pressure")?.match(/free percentage: (\d+)%/)?.[1];
    snap.freePercent = free === undefined ? null : Number(free);
  } else if (os.platform() === "linux" && existsSync("/proc/meminfo")) {
    const info = readFileSync("/proc/meminfo", "utf8");
    const kb = (k) => {
      const m = info.match(new RegExp(`^${k}:\\s+(\\d+) kB`, "m"));
      return m ? Number(m[1]) * 1024 : null;
    };
    const total = kb("SwapTotal");
    const free = kb("SwapFree");
    snap.swapTotalBytes = total;
    snap.swapUsedBytes = total !== null && free !== null ? total - free : null;
    const avail = kb("MemAvailable");
    snap.freePercent = avail !== null ? Math.round((100 * avail) / os.totalmem()) : null;
  } else if (os.platform() === "win32") {
    // The page file is Windows' swap.
    const pf = windowsInfo({ fresh: true })?.pageFile;
    snap.swapTotalBytes = pf?.allocatedMB != null ? pf.allocatedMB * 2 ** 20 : null;
    snap.swapUsedBytes = pf?.usedMB != null ? pf.usedMB * 2 ** 20 : null;
    snap.freePercent = Math.round((100 * os.freemem()) / os.totalmem());
  }
  return snap;
}

// Best-effort machine facts from the OS (the browser cannot see these reliably).
export function hostInfo() {
  const cpus = os.cpus();
  const info = {
    platform: os.platform(),
    release: os.release(),
    version: os.version?.() ?? null,
    arch: os.arch(),
    cpuModel: cpus[0]?.model ?? null,
    logicalCpus: cpus.length,
    totalMemoryBytes: os.totalmem(),
    hardwareModel: null,
    osProductVersion: null,
    power: null,
  };
  if (info.platform === "darwin") {
    info.hardwareModel = exec("sysctl", ["-n", "hw.model"]);
    info.osProductVersion = exec("sw_vers", ["-productVersion"]);
    const batt = exec("pmset", ["-g", "batt"]);
    const lowPower = exec("pmset", ["-g"])?.match(/lowpowermode\s+(\d)/)?.[1];
    info.power = {
      source: batt?.match(/'([^']+)'/)?.[1] ?? null,
      lowPowerMode: lowPower === undefined ? null : lowPower === "1",
    };
  } else if (info.platform === "linux") {
    const read = (p) => (existsSync(p) ? readFileSync(p, "utf8").trim() : null);
    info.hardwareModel = read("/sys/devices/virtual/dmi/id/product_name");
    info.osProductVersion = read("/etc/os-release")?.match(/^PRETTY_NAME="?([^"\n]+)/m)?.[1] ?? null;
  } else if (info.platform === "win32") {
    info.osProductVersion = os.version?.() ?? null;
    const w = windowsInfo();
    if (w) {
      info.hardwareModel = [w.manufacturer, w.model].filter(Boolean).join(" ") || null;
      info.osProductVersion = [w.osCaption, w.osBuild && `build ${w.osBuild}`].filter(Boolean).join(" ") || info.osProductVersion;
      info.power = { source: w.batteryStatus == null ? "AC Power (no battery)" : [1, 4, 5].includes(w.batteryStatus) ? "Battery Power" : "AC Power", batteryStatus: w.batteryStatus, powerPlan: w.powerPlan };
      info.gpus = w.gpus;
      // GPU timeout (TDR) in seconds; null = Windows default (2 s). Long prefills on a
      // laptop GPU can exceed 2 s and reset the device (DXGI_ERROR_DEVICE_HUNG).
      info.tdrDelayS = w.tdrDelay;
      info.pageFile = w.pageFile;
    }
  }
  return info;
}

// Windows has no sysctl or /sys: ask CIM/WMI and the registry once, through PowerShell.
const WINDOWS_PS = `
$ErrorActionPreference = 'SilentlyContinue'
$cs = Get-CimInstance Win32_ComputerSystem
$os = Get-CimInstance Win32_OperatingSystem
$bat = Get-CimInstance Win32_Battery | Select-Object -First 1
$pf = Get-CimInstance Win32_PageFileUsage
$gpus = @(Get-CimInstance Win32_VideoController | ForEach-Object { [pscustomobject]@{ name = $_.Name; driverVersion = $_.DriverVersion; adapterRamBytes = $_.AdapterRAM } })
$tdr = (Get-ItemProperty 'HKLM:\\System\\CurrentControlSet\\Control\\GraphicsDrivers' -Name TdrDelay).TdrDelay
$plan = (powercfg /getactivescheme) -replace '^.*\\((.*)\\)\\s*$', '$1'
[pscustomobject]@{
  manufacturer = $cs.Manufacturer; model = $cs.Model; osCaption = $os.Caption; osBuild = $os.BuildNumber
  batteryStatus = $(if ($bat) { [int]$bat.BatteryStatus } else { $null })
  powerPlan = "$plan"; tdrDelay = $tdr; gpus = $gpus
  pageFile = $(if ($pf) { [pscustomobject]@{ allocatedMB = ($pf | Measure-Object AllocatedBaseSize -Sum).Sum; usedMB = ($pf | Measure-Object CurrentUsage -Sum).Sum } } else { $null })
} | ConvertTo-Json -Compress -Depth 4`;

let windowsCache;
export function windowsInfo({ fresh = false } = {}) {
  if (os.platform() !== "win32") return null;
  if (windowsCache !== undefined && !fresh) return windowsCache;
  try {
    const out = execFileSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command", WINDOWS_PS], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
      timeout: 20000,
      windowsHide: true,
    });
    windowsCache = JSON.parse(out.trim());
  } catch {
    windowsCache = null;
  }
  return windowsCache;
}
