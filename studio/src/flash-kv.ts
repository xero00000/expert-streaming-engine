export type FlashKvStreamMode = "auto" | "all" | "budget" | "off";

export interface FlashKvSettings {
  streamMode: FlashKvStreamMode;
  vramBudgetMib: number;
  prefixDir: string;
  ramMib: number | null;
  diskMib: number | null;
}

export const FLASH_KV_STORAGE_KEY = "ese-flash-kv";

export const DEFAULT_FLASH_KV_SETTINGS: FlashKvSettings = {
  streamMode: "auto",
  vramBudgetMib: 1024,
  prefixDir: "",
  ramMib: 2048,
  diskMib: 16384,
};

function normalizeStreamMode(value: unknown): FlashKvStreamMode {
  return value === "auto" || value === "all" || value === "budget" || value === "off"
    ? value
    : DEFAULT_FLASH_KV_SETTINGS.streamMode;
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

  if (clean.prefixDir) {
    args.push("--flash-kv-dir", clean.prefixDir);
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
  if (!clean.prefixDir) return `FlashKV: ${streamLabel}`;
  const tiers: string[] = [];
  if (clean.ramMib !== null) tiers.push(`${clean.ramMib} MiB RAM`);
  if (clean.diskMib !== null) tiers.push(`${clean.diskMib} MiB NVMe`);
  return `FlashKV: ${streamLabel} · Prefix cache${tiers.length ? ` (${tiers.join(" / ")})` : ""}`;
}
