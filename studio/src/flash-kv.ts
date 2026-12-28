export type FlashKvStreamMode = "auto" | "all" | "budget" | "off";
export type ExpertVramCacheMode = "auto" | "custom" | "off";
export type KvCacheType = "auto" | "f16" | "q8_0" | "q4_0" | "turbo4_0" | "turbo3_tcq" | "bc5_tmu" | "bc6h";
export type SelfSpecMode = "off" | "sam";
export type JinjaTemplateMode = "auto" | "on" | "off";

export interface FlashKvSettings {
  streamMode: FlashKvStreamMode;
  vramBudgetMib: number;
  hostBudgetMib: number | null;
  sparseTopKPages: number | null;
  kvType: KvCacheType;
  specMode: SelfSpecMode;
  samWorkspaceDir: string;
  autoVram: boolean;
  expertVramCacheMode: ExpertVramCacheMode;
  expertVramCacheMib: number;
  expertL2RamMib: number | null;
  radixPrefixSharing: boolean;
  chunkedPrefillTokens: number | null;
  jinjaMode: JinjaTemplateMode;
  prefixDir: string;
  ramMib: number | null;
  diskMib: number | null;
}

export const FLASH_KV_STORAGE_KEY = "ese-flash-kv";

export const DEFAULT_FLASH_KV_SETTINGS: FlashKvSettings = {
  streamMode: "auto",
  vramBudgetMib: 1024,
  hostBudgetMib: null,
  sparseTopKPages: null,
  kvType: "auto",
  specMode: "off",
  samWorkspaceDir: "",
  autoVram: false,
  expertVramCacheMode: "auto",
  expertVramCacheMib: 4096,
  expertL2RamMib: null,
  radixPrefixSharing: true,
  chunkedPrefillTokens: null,
  jinjaMode: "auto",
  prefixDir: "",
  ramMib: 2048,
  diskMib: 16384,
};

function normalizeStreamMode(value: unknown): FlashKvStreamMode {
  return value === "auto" || value === "all" || value === "budget" || value === "off"
    ? value
    : DEFAULT_FLASH_KV_SETTINGS.streamMode;
}

function normalizeExpertCacheMode(value: unknown): ExpertVramCacheMode {
  return value === "auto" || value === "custom" || value === "off"
    ? value
    : DEFAULT_FLASH_KV_SETTINGS.expertVramCacheMode;
}

function normalizeKvCacheType(value: unknown): KvCacheType {
  return value === "auto" ||
      value === "f16" ||
      value === "q8_0" ||
      value === "q4_0" ||
      value === "turbo4_0" ||
      value === "turbo3_tcq" ||
      value === "bc5_tmu" ||
      value === "bc6h"
    ? value
    : DEFAULT_FLASH_KV_SETTINGS.kvType;
}

function normalizeSelfSpecMode(value: unknown): SelfSpecMode {
  return value === "off" || value === "sam"
    ? value
    : DEFAULT_FLASH_KV_SETTINGS.specMode;
}

function normalizeJinjaTemplateMode(value: unknown): JinjaTemplateMode {
  return value === "auto" || value === "on" || value === "off"
    ? value
    : DEFAULT_FLASH_KV_SETTINGS.jinjaMode;
}

function normalizePositiveInt(value: unknown, fallback: number, min = 1): number {
  const numeric = typeof value === "number" ? value : Number(value);
  if (!Number.isFinite(numeric)) return fallback;
  const rounded = Math.round(numeric);
  return rounded >= min ? rounded : fallback;
}

function normalizeOptionalInt(value: unknown, min: number): number | null {
  if (value === null || value === undefined || value === "") return null;
  const numeric = typeof value === "number" ? value : Number(value);
  if (!Number.isFinite(numeric)) return null;
  const rounded = Math.round(numeric);
  return rounded >= min ? rounded : null;
}

export function sanitizeFlashKvSettings(raw: Partial<FlashKvSettings> | null | undefined): FlashKvSettings {
  if (!raw || typeof raw !== "object") return { ...DEFAULT_FLASH_KV_SETTINGS };
  return {
    streamMode: normalizeStreamMode(raw.streamMode),
    vramBudgetMib: normalizePositiveInt(raw.vramBudgetMib, DEFAULT_FLASH_KV_SETTINGS.vramBudgetMib, 1),
    hostBudgetMib: raw.hostBudgetMib === undefined ? DEFAULT_FLASH_KV_SETTINGS.hostBudgetMib : normalizeOptionalInt(raw.hostBudgetMib, 1),
    sparseTopKPages: raw.sparseTopKPages === undefined ? DEFAULT_FLASH_KV_SETTINGS.sparseTopKPages : normalizeOptionalInt(raw.sparseTopKPages, 4),
    kvType: normalizeKvCacheType(raw.kvType),
    specMode: normalizeSelfSpecMode(raw.specMode),
    samWorkspaceDir: typeof raw.samWorkspaceDir === "string" ? raw.samWorkspaceDir.trim() : "",
    autoVram: typeof raw.autoVram === "boolean" ? raw.autoVram : DEFAULT_FLASH_KV_SETTINGS.autoVram,
    expertVramCacheMode: normalizeExpertCacheMode(raw.expertVramCacheMode),
    expertVramCacheMib: normalizePositiveInt(raw.expertVramCacheMib, DEFAULT_FLASH_KV_SETTINGS.expertVramCacheMib, 64),
    expertL2RamMib: raw.expertL2RamMib === undefined ? DEFAULT_FLASH_KV_SETTINGS.expertL2RamMib : normalizeOptionalInt(raw.expertL2RamMib, 0),
    radixPrefixSharing: typeof raw.radixPrefixSharing === "boolean" ? raw.radixPrefixSharing : DEFAULT_FLASH_KV_SETTINGS.radixPrefixSharing,
    chunkedPrefillTokens: raw.chunkedPrefillTokens === undefined ? DEFAULT_FLASH_KV_SETTINGS.chunkedPrefillTokens : normalizeOptionalInt(raw.chunkedPrefillTokens, 32),
    jinjaMode: normalizeJinjaTemplateMode(raw.jinjaMode),
    prefixDir: typeof raw.prefixDir === "string" ? raw.prefixDir.trim() : "",
    ramMib: raw.ramMib === undefined ? DEFAULT_FLASH_KV_SETTINGS.ramMib : normalizeOptionalInt(raw.ramMib, 0),
    diskMib: raw.diskMib === undefined ? DEFAULT_FLASH_KV_SETTINGS.diskMib : normalizeOptionalInt(raw.diskMib, 1),
  };
}

export function parseFlashKvSettings(serialized: string | null | undefined): FlashKvSettings {
  if (!serialized) return { ...DEFAULT_FLASH_KV_SETTINGS };
  try {
    const parsed = JSON.parse(serialized) as Partial<FlashKvSettings>;
    return sanitizeFlashKvSettings(parsed);
  } catch {
    return { ...DEFAULT_FLASH_KV_SETTINGS };
  }
}

export function buildFlashKvArgs(settings: FlashKvSettings): string[] {
  const clean = sanitizeFlashKvSettings(settings);
  const args: string[] = [];

  if (clean.kvType !== "auto") {
    args.push("--kv", clean.kvType);
  }

  if (clean.streamMode === "all") {
    args.push("--flash-kv-stream");
  } else if (clean.streamMode === "budget") {
    args.push("--flash-kv-vram", `${clean.vramBudgetMib}MiB`);
  } else if (clean.streamMode === "off") {
    args.push("--no-auto-flash-kv");
  }

  if (clean.sparseTopKPages !== null && clean.streamMode !== "off") {
    args.push("--flash-kv-top-k-pages", String(clean.sparseTopKPages));
  }

  if (clean.specMode === "sam") {
    const samSpec = clean.samWorkspaceDir
      ? `sam:n_max=6,n_min=2,workspace=${clean.samWorkspaceDir}`
      : "sam:n_max=6,n_min=2";
    args.push("--spec-type", samSpec);
  }

  if (clean.autoVram) {
    args.push("--auto-vram");
  }

  if (clean.expertVramCacheMode === "custom") {
    args.push("--expert-vram-cache", `${clean.expertVramCacheMib}MiB`);
  } else if (clean.expertVramCacheMode === "off") {
    args.push("--expert-vram-cache", "0");
  }

  if (clean.expertL2RamMib !== null) {
    args.push("--expert-l2-ram-mib", String(clean.expertL2RamMib));
  }

  if (!clean.radixPrefixSharing) {
    args.push("--no-radix-prefix-sharing");
  }

  if (clean.chunkedPrefillTokens !== null) {
    args.push("--chunked-prefill-tokens", String(clean.chunkedPrefillTokens));
  }

  if (clean.jinjaMode === "on") {
    args.push("--jinja");
  } else if (clean.jinjaMode === "off") {
    args.push("--no-jinja");
  }

  if (clean.prefixDir) {
    args.push("--flash-kv-dir", clean.prefixDir);
    if (clean.hostBudgetMib !== null && clean.streamMode !== "off") {
      args.push("--flash-kv-host", `${clean.hostBudgetMib}MiB`);
    }
    if (clean.ramMib !== null) {
      args.push("--flash-kv-ram", `${clean.ramMib}MiB`);
    }
    if (clean.diskMib !== null) {
      args.push("--flash-kv-disk", `${clean.diskMib}MiB`);
    }
  }

  return args;
}

export function summarizeFlashKv(settings: FlashKvSettings): string {
  const clean = sanitizeFlashKvSettings(settings);
  const streamLabel = clean.streamMode === "auto"
    ? "Auto overflow"
    : clean.streamMode === "all"
      ? "Stream all layers"
      : clean.streamMode === "budget"
        ? `${clean.vramBudgetMib} MiB KV budget`
        : "Streaming off";
  const parts: string[] = [`FlashKV: ${streamLabel}`];
  if (clean.kvType !== "auto") {
    parts.push(`KV ${clean.kvType}`);
  }
  if (clean.sparseTopKPages !== null && clean.streamMode !== "off") {
    parts.push(`Sparse Top-${clean.sparseTopKPages}`);
  }
  if (clean.specMode === "sam") {
    parts.push(clean.samWorkspaceDir ? "Workspace SAM" : "SAM Spec");
  }
  if (clean.autoVram) {
    parts.push("Auto-VRAM VMM");
  }
  if (clean.expertVramCacheMode === "custom") {
    parts.push(`Expert VRAM ${clean.expertVramCacheMib} MiB`);
  } else if (clean.expertVramCacheMode === "off") {
    parts.push("Expert VRAM off");
  }
  if (clean.expertL2RamMib !== null) {
    parts.push(`L2 RAM ${clean.expertL2RamMib} MiB`);
  }
  if (!clean.radixPrefixSharing) {
    parts.push("Radix CoW off");
  }
  if (clean.chunkedPrefillTokens !== null) {
    parts.push(`Chunked PP ${clean.chunkedPrefillTokens}`);
  }
  if (clean.jinjaMode === "on") {
    parts.push("Jinja on");
  } else if (clean.jinjaMode === "off") {
    parts.push("Jinja off");
  }
  if (clean.prefixDir) {
    if (clean.hostBudgetMib !== null && clean.streamMode !== "off") {
      parts.push(`NVMe spill (${clean.hostBudgetMib} MiB RAM)`);
    }
    const tiers: string[] = [];
    if (clean.ramMib !== null) tiers.push(`${clean.ramMib} MiB RAM`);
    if (clean.diskMib !== null) tiers.push(`${clean.diskMib} MiB NVMe`);
    parts.push(`Prefix cache${tiers.length ? ` (${tiers.join(" / ")})` : ""}`);
  }
  return parts.join(" · ");
}
