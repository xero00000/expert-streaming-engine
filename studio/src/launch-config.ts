import type {
  ExpertVramCacheMode,
  FlashKvSettings,
  FlashKvStreamMode,
  JinjaTemplateMode,
  KvCacheType,
} from "./flash-kv.ts";
import type { ModelProfile } from "./types.ts";

export type MemoryPolicy = "auto" | "resident" | "hybrid" | "cache" | "stream";
export type ExpertStorageBackend = "auto" | "mmap" | "pread" | "io_uring";
export type SplitMode = "auto" | "none" | "layer" | "graph" | "attn";
export type FlashAttnMode = "auto" | "on" | "off";
export type PleMode = "auto" | "mmap" | "cache" | "gpu";
export type PleCartridgeRouter = "off" | "auto";
export type SpeculativeMode = "off" | "sam" | "ngram-mod" | "vram-draft";
export type ReasoningFormat = "auto" | "deepseek" | "none";

export interface ModelLaunchConfig {
  // Core & Compute (ESE launcher flags)
  policy: MemoryPolicy;
  context: number | null;
  slots: number;
  host: string;
  port: number;
  threads: number | null;
  batchThreads: number | null;
  batchSize: number | null;
  ubatchSize: number | null;
  gpuLayers: number | null;
  gpuResidentMoe: number | null;
  tensorSplit: string;
  reserveVram: string;
  device: string;
  splitMode: SplitMode;
  mainGpu: number | null;

  // KV Cache & FlashKV
  kvType: KvCacheType;
  flashKvStreamMode: FlashKvStreamMode;
  flashKvVramMib: number;
  flashKvHostMib: number | null;
  flashKvTopKPages: number | null;
  flashKvMgf: boolean;
  flashKvDir: string;
  flashKvRamMib: number | null;
  flashKvDiskMib: number | null;
  flashAttn: FlashAttnMode;
  swaCompress: boolean;
  radixPrefixSharing: boolean;
  chunkedPrefillTokens: number | null;

  // MoE & Expert Streaming
  expertVramCacheMode: ExpertVramCacheMode;
  expertVramCacheMib: number;
  expertRamCache: string;
  expertRamStaging: string;
  expertPrefillStaging: string;
  expertStorageBackend: ExpertStorageBackend;
  expertLoadWorkers: number | null;
  expertCacheMinObservations: number | null;
  prefetchTail: number | null;
  noAutoHybrid: boolean;
  autoVram: boolean;
  expertL2RamMib: number | null;
  nCpuMoe: number | null;
  tensorOverrides: string;

  // Qwen4 / PLE / DoSA++ / Speculative / LoRA / Templates / Extra
  dosaPpFast: boolean;
  esePleMode: PleMode;
  esePleCacheMib: number | null;
  pleCartridges: string;
  pleCartridgeRouter: PleCartridgeRouter;
  loraPath: string;
  specMode: SpeculativeMode;
  samWorkspaceDir: string;
  jinjaMode: JinjaTemplateMode;
  reasoningFormat: ReasoningFormat;
  extraNativeArgs: string;
}

export const DEFAULT_MODEL_LAUNCH_CONFIG: ModelLaunchConfig = {
  policy: "auto",
  context: null,
  slots: 1,
  host: "127.0.0.1",
  port: 8080,
  threads: null,
  batchThreads: null,
  batchSize: null,
  ubatchSize: null,
  gpuLayers: null,
  gpuResidentMoe: null,
  tensorSplit: "",
  reserveVram: "",
  device: "",
  splitMode: "auto",
  mainGpu: null,

  kvType: "auto",
  flashKvStreamMode: "auto",
  flashKvVramMib: 1024,
  flashKvHostMib: null,
  flashKvTopKPages: null,
  flashKvMgf: false,
  flashKvDir: "",
  flashKvRamMib: 2048,
  flashKvDiskMib: 16384,
  flashAttn: "auto",
  swaCompress: false,
  radixPrefixSharing: true,
  chunkedPrefillTokens: null,

  expertVramCacheMode: "auto",
  expertVramCacheMib: 4096,
  expertRamCache: "",
  expertRamStaging: "",
  expertPrefillStaging: "",
  expertStorageBackend: "auto",
  expertLoadWorkers: null,
  expertCacheMinObservations: null,
  prefetchTail: null,
  noAutoHybrid: false,
  autoVram: false,
  expertL2RamMib: null,
  nCpuMoe: null,
  tensorOverrides: "",

  dosaPpFast: false,
  esePleMode: "auto",
  esePleCacheMib: null,
  pleCartridges: "",
  pleCartridgeRouter: "off",
  loraPath: "",
  specMode: "off",
  samWorkspaceDir: "",
  jinjaMode: "auto",
  reasoningFormat: "auto",
  extraNativeArgs: "",
};

function cleanInt(value: unknown, min: number, max?: number): number | null {
  if (value === null || value === undefined || value === "") return null;
  const numeric = typeof value === "number" ? value : Number(value);
  if (!Number.isFinite(numeric)) return null;
  const rounded = Math.round(numeric);
  if (rounded < min) return null;
  if (max !== undefined && rounded > max) return max;
  return rounded;
}

function cleanStr(value: unknown): string {
  return typeof value === "string" ? value.trim() : "";
}

function pick<T extends string>(value: unknown, allowed: readonly T[], fallback: T): T {
  return typeof value === "string" && (allowed as readonly string[]).includes(value)
    ? (value as T)
    : fallback;
}

export function sanitizeModelLaunchConfig(
  raw: Partial<ModelLaunchConfig> | Record<string, unknown> | null | undefined,
): ModelLaunchConfig {
  if (!raw || typeof raw !== "object") return { ...DEFAULT_MODEL_LAUNCH_CONFIG };
  const r = raw as Partial<ModelLaunchConfig>;
  return {
    policy: pick(r.policy, ["auto", "resident", "hybrid", "cache", "stream"], "auto"),
    context: cleanInt(r.context, 256),
    slots: cleanInt(r.slots, 1, 64) ?? 1,
    host: cleanStr(r.host) || "127.0.0.1",
    port: cleanInt(r.port, 1, 65535) ?? 8080,
    threads: cleanInt(r.threads, 1, 512),
    batchThreads: cleanInt(r.batchThreads, 1, 512),
    batchSize: cleanInt(r.batchSize, 32, 65536),
    ubatchSize: cleanInt(r.ubatchSize, 32, 65536),
    gpuLayers: cleanInt(r.gpuLayers, 0, 999),
    gpuResidentMoe: cleanInt(r.gpuResidentMoe, 0, 999),
    tensorSplit: cleanStr(r.tensorSplit),
    reserveVram: cleanStr(r.reserveVram),
    device: cleanStr(r.device),
    splitMode: pick(r.splitMode, ["auto", "none", "layer", "graph", "attn"], "auto"),
    mainGpu: cleanInt(r.mainGpu, 0, 64),

    kvType: pick(r.kvType, ["auto", "f16", "q8_0", "q4_0", "turbo4_0", "turbo3_tcq", "bc5_tmu", "bc6h"], "auto"),
    flashKvStreamMode: pick(r.flashKvStreamMode, ["auto", "all", "budget", "off"], "auto"),
    flashKvVramMib: cleanInt(r.flashKvVramMib, 64) ?? 1024,
    flashKvHostMib: cleanInt(r.flashKvHostMib, 1),
    flashKvTopKPages: cleanInt(r.flashKvTopKPages, 4),
    flashKvMgf: Boolean(r.flashKvMgf),
    flashKvDir: cleanStr(r.flashKvDir),
    flashKvRamMib: r.flashKvRamMib === undefined ? 2048 : cleanInt(r.flashKvRamMib, 0),
    flashKvDiskMib: r.flashKvDiskMib === undefined ? 16384 : cleanInt(r.flashKvDiskMib, 1),
    flashAttn: pick(r.flashAttn, ["auto", "on", "off"], "auto"),
    swaCompress: Boolean(r.swaCompress),
    radixPrefixSharing: typeof r.radixPrefixSharing === "boolean" ? r.radixPrefixSharing : true,
    chunkedPrefillTokens: cleanInt(r.chunkedPrefillTokens, 32),

    expertVramCacheMode: pick(r.expertVramCacheMode, ["auto", "custom", "off"], "auto"),
    expertVramCacheMib: cleanInt(r.expertVramCacheMib, 64) ?? 4096,
    expertRamCache: cleanStr(r.expertRamCache),
    expertRamStaging: cleanStr(r.expertRamStaging),
    expertPrefillStaging: cleanStr(r.expertPrefillStaging),
    expertStorageBackend: pick(r.expertStorageBackend, ["auto", "mmap", "pread", "io_uring"], "auto"),
    expertLoadWorkers: cleanInt(r.expertLoadWorkers, 0, 8),
    expertCacheMinObservations: cleanInt(r.expertCacheMinObservations, 1, 1000),
    prefetchTail: cleanInt(r.prefetchTail, 0, 32),
    noAutoHybrid: Boolean(r.noAutoHybrid),
    autoVram: Boolean(r.autoVram),
    expertL2RamMib: cleanInt(r.expertL2RamMib, 0),
    nCpuMoe: cleanInt(r.nCpuMoe, 0, 999),
    tensorOverrides: cleanStr(r.tensorOverrides),

    dosaPpFast: Boolean(r.dosaPpFast),
    esePleMode: pick(r.esePleMode, ["auto", "mmap", "cache", "gpu"], "auto"),
    esePleCacheMib: cleanInt(r.esePleCacheMib, 16),
    pleCartridges: typeof r.pleCartridges === "string" ? r.pleCartridges.trim() : "",
    pleCartridgeRouter: pick(r.pleCartridgeRouter, ["off", "auto"], "off"),
    loraPath: cleanStr(r.loraPath),
    specMode: pick(r.specMode, ["off", "sam", "ngram-mod", "vram-draft"], "off"),
    samWorkspaceDir: cleanStr(r.samWorkspaceDir),
    jinjaMode: pick(r.jinjaMode, ["auto", "on", "off"], "auto"),
    reasoningFormat: pick(r.reasoningFormat, ["auto", "deepseek", "none"], "auto"),
    extraNativeArgs: cleanStr(r.extraNativeArgs),
  };
}

export function deriveModelLaunchConfig(
  model: ModelProfile,
  globalFlashKv: FlashKvSettings,
  fallbackSlots = 1,
): ModelLaunchConfig {
  const fromGlobal: Partial<ModelLaunchConfig> = {
    policy: model.memoryPolicy ?? "auto",
    context: model.contextConfigured ? (model.context ?? null) : null,
    slots: model.slots ?? fallbackSlots,
    batchSize: model.batchSize ?? null,
    ubatchSize: model.ubatchSize ?? null,
    tensorSplit: model.tensorSplit ?? "",
    gpuLayers: model.gpuLayers ?? null,
    kvType: (model.kvType as KvCacheType | undefined) ?? globalFlashKv.kvType,
    flashKvStreamMode: globalFlashKv.streamMode,
    flashKvVramMib: globalFlashKv.vramBudgetMib,
    flashKvHostMib: globalFlashKv.hostBudgetMib,
    flashKvTopKPages: globalFlashKv.sparseTopKPages,
    flashKvDir: globalFlashKv.prefixDir,
    flashKvRamMib: globalFlashKv.ramMib,
    flashKvDiskMib: globalFlashKv.diskMib,
    radixPrefixSharing: globalFlashKv.radixPrefixSharing,
    chunkedPrefillTokens: globalFlashKv.chunkedPrefillTokens,
    expertVramCacheMode: globalFlashKv.expertVramCacheMode,
    expertVramCacheMib: globalFlashKv.expertVramCacheMib,
    autoVram: globalFlashKv.autoVram,
    expertL2RamMib: globalFlashKv.expertL2RamMib,
    specMode: globalFlashKv.specMode,
    samWorkspaceDir: globalFlashKv.samWorkspaceDir,
    jinjaMode: globalFlashKv.jinjaMode,
  };
  if (model.launchConfig && typeof model.launchConfig === "object") {
    return sanitizeModelLaunchConfig({ ...fromGlobal, ...model.launchConfig });
  }
  return sanitizeModelLaunchConfig(fromGlobal);
}

/**
 * Shell-like tokenizer that strips `#` comment lines and preserves single/double-quoted tokens.
 */
export function tokenizeLaunchFlags(text: string): string[] {
  const tokens: string[] = [];
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    let current = "";
    let quote: "'" | '"' | null = null;
    let escape = false;
    for (let i = 0; i < line.length; i += 1) {
      const ch = line[i];
      if (escape) {
        current += ch;
        escape = false;
        continue;
      }
      if (quote) {
        if (ch === "\\" && quote === '"') {
          escape = true;
        } else if (ch === quote) {
          quote = null;
        } else {
          current += ch;
        }
      } else if (ch === "\\") {
        escape = true;
      } else if (ch === '"' || ch === "'") {
        quote = ch;
      } else if (ch === "#" && current.length === 0) {
        break;
      } else if (/\s/.test(ch)) {
        if (current.length > 0) {
          tokens.push(current);
          current = "";
        }
      } else {
        current += ch;
      }
    }
    if (current.length > 0) tokens.push(current);
  }
  return tokens;
}

export function quoteFlagToken(token: string): string {
  if (/^[A-Za-z0-9_./:=,@+-]+$/.test(token)) return token;
  return `"${token.replace(/(["\\])/g, "\\$1")}"`;
}

export function formatFlagsArgv(argv: string[]): string {
  return argv.map(quoteFlagToken).join(" ");
}

/**
 * Splits launch config cleanly into ESE launcher flags (before `--`) and native
 * llama-server passthrough flags (after `--`).
 */
export function buildModelFlagParts(config: ModelLaunchConfig): {
  eseArgs: string[];
  nativeArgs: string[];
} {
  const clean = sanitizeModelLaunchConfig(config);
  const eseArgs: string[] = [];
  const nativeArgs: string[] = [];

  // Core ESE launcher flags
  if (clean.policy !== "auto") {
    eseArgs.push("--policy", clean.policy);
  }
  if (clean.context !== null) {
    eseArgs.push("-c", String(clean.context));
  }
  eseArgs.push("--slots", String(clean.slots));
  if (clean.host && clean.host !== "127.0.0.1") {
    eseArgs.push("--host", clean.host);
  }
  if (clean.port !== 8080) {
    eseArgs.push("--port", String(clean.port));
  }
  if (clean.threads !== null) {
    eseArgs.push("--threads", String(clean.threads));
  }
  if (clean.batchThreads !== null) {
    eseArgs.push("--batch-threads", String(clean.batchThreads));
  }
  if (clean.batchSize !== null) {
    eseArgs.push("--batch-size", String(clean.batchSize));
  }
  if (clean.ubatchSize !== null) {
    eseArgs.push("--ubatch-size", String(clean.ubatchSize));
  }
  if (clean.gpuLayers !== null) {
    eseArgs.push("--gpu-layers", String(clean.gpuLayers));
  }
  if (clean.gpuResidentMoe !== null) {
    eseArgs.push("--gpu-resident-moe", String(clean.gpuResidentMoe));
  }
  if (clean.tensorSplit) {
    eseArgs.push("--tensor-split", clean.tensorSplit);
  }
  if (clean.reserveVram) {
    eseArgs.push("--reserve-vram", clean.reserveVram);
  }

  // KV & FlashKV ESE flags
  if (clean.kvType !== "auto") {
    eseArgs.push("--kv", clean.kvType);
  }
  if (clean.flashKvStreamMode === "all") {
    eseArgs.push("--flash-kv-stream");
  } else if (clean.flashKvStreamMode === "budget") {
    eseArgs.push("--flash-kv-vram", `${clean.flashKvVramMib}MiB`);
  } else if (clean.flashKvStreamMode === "off") {
    eseArgs.push("--no-auto-flash-kv");
  }
  if (clean.flashKvTopKPages !== null && clean.flashKvStreamMode !== "off") {
    eseArgs.push("--flash-kv-top-k-pages", String(clean.flashKvTopKPages));
  }
  if (clean.flashKvDir) {
    eseArgs.push("--flash-kv-dir", clean.flashKvDir);
    if (clean.flashKvHostMib !== null && clean.flashKvStreamMode !== "off") {
      eseArgs.push("--flash-kv-host", `${clean.flashKvHostMib}MiB`);
    }
    if (clean.flashKvRamMib !== null) {
      eseArgs.push("--flash-kv-ram", `${clean.flashKvRamMib}MiB`);
    }
    if (clean.flashKvDiskMib !== null) {
      eseArgs.push("--flash-kv-disk", `${clean.flashKvDiskMib}MiB`);
    }
  }

  // MoE & Expert streaming ESE flags
  // Note: when resident + -ot exps=CPU is used, --expert-vram-cache-mib is passed natively so llama-server applies it.
  const hasNativeExpertOverride = Boolean(clean.tensorOverrides);
  if (clean.expertVramCacheMode === "custom") {
    if (hasNativeExpertOverride && clean.policy === "resident") {
      nativeArgs.push("--expert-vram-cache-mib", String(clean.expertVramCacheMib));
    } else {
      eseArgs.push("--expert-vram-cache", `${clean.expertVramCacheMib}MiB`);
    }
  } else if (clean.expertVramCacheMode === "off") {
    eseArgs.push("--expert-vram-cache", "0");
  }
  if (clean.expertRamCache) {
    eseArgs.push("--expert-ram-cache", clean.expertRamCache);
  }
  if (clean.expertRamStaging) {
    eseArgs.push("--expert-ram-staging", clean.expertRamStaging);
  }
  if (clean.expertPrefillStaging) {
    eseArgs.push("--expert-prefill-staging", clean.expertPrefillStaging);
  }
  if (clean.expertStorageBackend !== "auto") {
    eseArgs.push("--expert-storage-backend", clean.expertStorageBackend);
  }
  if (clean.expertLoadWorkers !== null) {
    eseArgs.push("--expert-load-workers", String(clean.expertLoadWorkers));
  }
  if (clean.expertCacheMinObservations !== null) {
    eseArgs.push("--expert-cache-min-observations", String(clean.expertCacheMinObservations));
  }
  if (clean.prefetchTail !== null) {
    eseArgs.push("--prefetch-tail", String(clean.prefetchTail));
  }
  if (clean.noAutoHybrid) {
    eseArgs.push("--no-auto-hybrid");
  }
  if (clean.jinjaMode === "on") {
    eseArgs.push("--jinja");
  } else if (clean.jinjaMode === "off") {
    eseArgs.push("--no-jinja");
  }

  // Native llama-server passthrough flags (emitted after `--`)
  if (clean.device) {
    nativeArgs.push("--device", clean.device);
  }
  if (clean.splitMode !== "auto") {
    nativeArgs.push("--split-mode", clean.splitMode);
  }
  if (clean.mainGpu !== null) {
    nativeArgs.push("--main-gpu", String(clean.mainGpu));
  }
  if (clean.flashAttn !== "auto") {
    nativeArgs.push("--flash-attn", clean.flashAttn);
  }
  if (clean.flashKvMgf) {
    nativeArgs.push("--flash-kv-mgf");
  }
  if (clean.swaCompress && clean.slots === 1) {
    nativeArgs.push("--swa-compress");
  }
  if (!clean.radixPrefixSharing) {
    nativeArgs.push("--no-radix-prefix-sharing");
  }
  if (clean.chunkedPrefillTokens !== null) {
    nativeArgs.push("--chunked-prefill-tokens", String(clean.chunkedPrefillTokens));
  }
  if (clean.autoVram) {
    nativeArgs.push("--auto-vram");
  }
  if (clean.expertL2RamMib !== null) {
    nativeArgs.push("--expert-l2-ram-mib", String(clean.expertL2RamMib));
  }
  if (clean.nCpuMoe !== null) {
    nativeArgs.push("-ncmoe", String(clean.nCpuMoe));
  }
  if (clean.tensorOverrides) {
    for (const rule of clean.tensorOverrides.split(/[,\n]+/).map((s) => s.trim()).filter(Boolean)) {
      nativeArgs.push("-ot", rule);
    }
  }
  if (clean.dosaPpFast) {
    nativeArgs.push("--dosa-pp-fast");
  }
  if (clean.esePleMode !== "auto") {
    nativeArgs.push("--ese-ple-mode", clean.esePleMode);
  }
  if (clean.esePleCacheMib !== null) {
    nativeArgs.push("--ese-ple-cache-mib", String(clean.esePleCacheMib));
  }
  if (clean.pleCartridges) {
    for (const entry of clean.pleCartridges.split(/\r?\n/).map((s) => s.trim()).filter(Boolean)) {
      nativeArgs.push("--ple-cartridge", entry);
    }
  }
  if (clean.pleCartridgeRouter === "auto") {
    nativeArgs.push("--ple-cartridge-router", "auto");
  }
  if (clean.loraPath) {
    for (const entry of clean.loraPath.split(/\r?\n/).map((s) => s.trim()).filter(Boolean)) {
      nativeArgs.push("--lora", entry);
    }
  }
  if (clean.specMode === "sam") {
    const samSpec = clean.samWorkspaceDir
      ? `sam:n_max=6,n_min=2,workspace=${clean.samWorkspaceDir}`
      : "sam:n_max=6,n_min=2";
    nativeArgs.push("--spec-type", samSpec);
  } else if (clean.specMode === "ngram-mod") {
    nativeArgs.push("--spec-type", "ngram-mod:n_max=6,n_min=2,ngram_size_n=4");
  } else if (clean.specMode === "vram-draft") {
    nativeArgs.push("--spec-type", "vram-draft:n_max=3,p_min=0.0");
  }
  if (clean.reasoningFormat !== "auto") {
    nativeArgs.push("--reasoning-format", clean.reasoningFormat);
  }
  if (clean.extraNativeArgs) {
    nativeArgs.push(...tokenizeLaunchFlags(clean.extraNativeArgs));
  }

  return { eseArgs, nativeArgs };
}

export function buildModelFlagsArgv(config: ModelLaunchConfig): string[] {
  const { eseArgs, nativeArgs } = buildModelFlagParts(config);
  return nativeArgs.length > 0 ? [...eseArgs, "--", ...nativeArgs] : eseArgs;
}

export function buildLaunchProfileTxt(modelName: string, config: ModelLaunchConfig): string {
  const flagsLine = formatFlagsArgv(buildModelFlagsArgv(config));
  return [
    `# ESE Launch Profile — ${modelName}`,
    "# Edit any flag freely (lines starting with # are comments; native llama-server flags follow --).",
    flagsLine,
    "",
  ].join("\n");
}

/**
 * Builds the exact `args` array passed to `ese` (`[mode, modelPath, ...flags]`).
 * When custom raw flags override is enabled, honors the user's edited flags text verbatim.
 */
export function buildEseLaunchArgs(
  mode: "plan" | "serve",
  modelPath: string,
  config: ModelLaunchConfig,
  customFlagsEnabled = false,
  customFlagsText = "",
): string[] {
  if (customFlagsEnabled) {
    const customTokens = tokenizeLaunchFlags(customFlagsText);
    // Strip accidental leading `ese` / `serve` / `plan` if user pasted a full command
    const cleaned = [...customTokens];
    if (cleaned[0] === "ese" || cleaned[0] === "./ese") cleaned.shift();
    if (cleaned[0] === "serve" || cleaned[0] === "plan") cleaned.shift();
    // Avoid duplicating modelPath if user included it at the front or before `--`
    const sepIndex = cleaned.indexOf("--");
    const preSep = sepIndex >= 0 ? cleaned.slice(0, sepIndex) : cleaned;
    const postSep = sepIndex >= 0 ? cleaned.slice(sepIndex) : [];
    const filteredPre = preSep.filter((tok) => tok !== modelPath);
    return [mode, modelPath, ...filteredPre, ...postSep];
  }
  return [mode, modelPath, ...buildModelFlagsArgv(config)];
}

export function extractConfiguredContext(
  config: ModelLaunchConfig,
  customFlagsEnabled: boolean,
  customFlagsText: string,
): number | null {
  if (customFlagsEnabled) {
    const tokens = tokenizeLaunchFlags(customFlagsText);
    for (let i = 0; i < tokens.length - 1; i += 1) {
      if (tokens[i] === "-c" || tokens[i] === "--context" || tokens[i] === "--ctx-size") {
        const parsed = Number(tokens[i + 1]);
        if (Number.isFinite(parsed) && parsed > 0) return Math.round(parsed);
      }
    }
  }
  return config.context;
}

export interface LaunchPreset {
  id: string;
  label: string;
  description: string;
  patch: Partial<ModelLaunchConfig>;
}

export const LAUNCH_PRESETS: LaunchPreset[] = [
  {
    id: "auto",
    label: "ESE Auto",
    description: "Let ESE's planner choose policy, KV, and offload automatically",
    patch: { ...DEFAULT_MODEL_LAUNCH_CONFIG },
  },
  {
    id: "resident-exps-fast",
    label: "Resident + CPU Exps + SWA",
    description: "Dense layers on GPU, -ot exps=CPU, adaptive expert VRAM cache & SWA compression (1-slot high speed)",
    patch: {
      policy: "resident",
      gpuLayers: 99,
      kvType: "f16",
      flashKvStreamMode: "off",
      threads: 8,
      context: 131072,
      slots: 1,
      batchSize: 512,
      ubatchSize: 512,
      expertVramCacheMode: "custom",
      expertVramCacheMib: 9000,
      tensorOverrides: "exps=CPU",
      swaCompress: true,
      jinjaMode: "on",
    },
  },
  {
    id: "qwen4-ple-fast",
    label: "Qwen4 All-GPU Fast (MTP4 + PLE mmap)",
    description: "All layers on GPU (token_embd CPU + PLE mmap) + q4_0 KV + ub=1024 + GPU MTP4 speculative drafting",
    patch: {
      policy: "resident",
      gpuLayers: 99,
      kvType: "q4_0",
      flashKvStreamMode: "off",
      context: 65536,
      slots: 1,
      batchSize: 4096,
      ubatchSize: 1024,
      tensorOverrides: "token_embd.weight=CPU",
      esePleMode: "mmap",
      esePleCacheMib: 256,
      jinjaMode: "on",
      extraNativeArgs: "--spec-type mtp:n_max=4,p_min=0.45 --spec-ckpt-mode per-step --no-warmup",
    },
  },
  {
    id: "low-vram-stream",
    label: "Low-VRAM 3-Tier Stream",
    description: "TurboKV 4-bit + Auto-VRAM VMM + sparse Top-K FlashKV for huge context on tight GPUs",
    patch: {
      policy: "cache",
      kvType: "turbo4_0",
      flashKvStreamMode: "all",
      flashKvTopKPages: 128,
      autoVram: true,
      expertL2RamMib: 6144,
      slots: 1,
      jinjaMode: "auto",
    },
  },
];
