export type FlashKvStreamMode = "auto" | "all" | "budget" | "off";
export type ExpertVramCacheMode = "auto" | "custom" | "off";

export interface FlashKvSettings {
  streamMode: FlashKvStreamMode;
  vramBudgetMib: number;
  hostBudgetMib: number | null;
  sparseTopKPages: number | null;
  expertVramCacheMode: ExpertVramCacheMode;
  expertVramCacheMib: number;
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
  expertVramCacheMode: "auto",
  expertVramCacheMib: 4096,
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
    expertVramCacheMode: normalizeExpertCacheMode(raw.expertVramCacheMode),
    expertVramCacheMib: normalizePositiveInt(raw.expertVramCacheMib, DEFAULT_FLASH_KV_SETTINGS.expertVramCacheMib, 64),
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

  if (clean.expertVramCacheMode === "custom") {
    args.push("--expert-vram-cache", `${clean.expertVramCacheMib}MiB`);
  } else if (clean.expertVramCacheMode === "off") {
    args.push("--expert-vram-cache", "0");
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
  if (clean.sparseTopKPages !== null && clean.streamMode !== "off") {
    parts.push(`Sparse Top-${clean.sparseTopKPages}`);
  }
  if (clean.expertVramCacheMode === "custom") {
    parts.push(`Expert VRAM ${clean.expertVramCacheMib} MiB`);
  } else if (clean.expertVramCacheMode === "off") {
    parts.push("Expert VRAM off");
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
