import type { HotspotBackend, HotspotKvCacheType } from "./types";

export interface ServerViewMeta {
  navLabel: string;
  shortLabel: string;
  title: string;
  subtitle: string;
}

export interface HotspotBackendOption {
  id: HotspotBackend;
  title: string;
  subtitle: string;
}

export interface HotspotKvOption {
  value: HotspotKvCacheType;
  label: string;
}

export interface MissionControlL3Copy {
  hierarchySubtitle: string;
  tier3Title: string;
}

/**
 * Strips Windows extended-length verbatim path prefixes (`\\?\` and `\\?\UNC\`)
 * for clean human-readable display in the UI.
 */
export function formatDisplayPath(path: string): string {
  if (/^\\\\\?\\UNC\\/i.test(path)) {
    return `\\\\${path.slice(8)}`;
  }
  if (path.startsWith("\\\\?\\")) {
    return path.slice(4);
  }
  return path;
}

export function isAndroidPlatform(platform: string): boolean {
  return platform === "android";
}

export function getServerViewMeta(platform: string): ServerViewMeta {
  if (isAndroidPlatform(platform)) {
    return {
      navLabel: "AI Hotspot",
      shortLabel: "Hotspot",
      title: "AI Hotspot",
      subtitle: "Share your local model over Wi-Fi LAN or Mobile Hotspot with OpenAI API & WebUI.",
    };
  }
  return {
    navLabel: "LAN Server",
    shortLabel: "LAN Server",
    title: "LAN Server",
    subtitle: "Share your local model over Wi-Fi or Ethernet LAN with an OpenAI-compatible API & WebUI.",
  };
}

export function getChatViewMeta(platform: string): ServerViewMeta {
  if (isAndroidPlatform(platform)) {
    return {
      navLabel: "Chat",
      shortLabel: "Chat",
      title: "Chat",
      subtitle: "Talk directly to the active local model.",
    };
  }
  return {
    navLabel: "ESE Agent",
    shortLabel: "Agent",
    title: "ESE Agent",
    subtitle: "Local-first coding & swarm agent powered by your active ESE model or a remote LAN workstation.",
  };
}

export function getRemoteAgentViewMeta(platform: string): ServerViewMeta {
  if (isAndroidPlatform(platform)) {
    return {
      navLabel: "PC Agent",
      shortLabel: "PC Agent",
      title: "Remote PC Agent",
      subtitle: "Pair with your Desktop PC over LAN to drive ESE Agent & Swarm with live GPU telemetry.",
    };
  }
  return {
    navLabel: "Remote PC",
    shortLabel: "Remote PC",
    title: "Remote PC Agent",
    subtitle: "Connect to another Desktop ESE Studio instance over LAN for remote agent and swarm control.",
  };
}

export function defaultHotspotBackend(platform: string): HotspotBackend {
  return isAndroidPlatform(platform) ? "tri" : "auto";
}

export function defaultHotspotThreads(platform: string, hardwareConcurrency?: number): number {
  if (isAndroidPlatform(platform)) {
    return 8;
  }
  const logical =
    typeof hardwareConcurrency === "number" && Number.isFinite(hardwareConcurrency) && hardwareConcurrency > 0
      ? Math.floor(hardwareConcurrency)
      : 8;
  return Math.max(1, Math.min(16, Math.floor(logical / 2) || 1));
}

export function normalizeHotspotBackend(platform: string, backend: string | undefined): HotspotBackend {
  if (isAndroidPlatform(platform)) {
    if (backend === "tri" || backend === "cpu" || backend === "gpu" || backend === "npu") {
      return backend;
    }
    return "tri";
  }
  if (
    backend === "auto"
    || backend === "gpu"
    || backend === "vulkan"
    || backend === "dual_gpu"
    || backend === "cpu"
  ) {
    return backend;
  }
  // Legacy Android/saved desktop profiles ("tri", "npu", or unknown) normalize cleanly to "auto".
  return "auto";
}

export function getHotspotBackendOptions(platform: string): readonly HotspotBackendOption[] {
  if (isAndroidPlatform(platform)) {
    return [
      { id: "tri", title: "Tri-Silicon (All)", subtitle: "CPU MoE + Adreno LM + NPU PP" },
      { id: "cpu", title: "Oryon / CPU", subtitle: "i8mm SMMLA + 8-core work-steal" },
      { id: "gpu", title: "Adreno / GPU", subtitle: "Zero-split Vulkan LM + CPU" },
      { id: "npu", title: "Hexagon NPU", subtitle: "QNN HTP v79 + CPU" },
    ];
  }
  return [
    { id: "auto", title: "Auto (GPU + CPU)", subtitle: "Auto-offload layers to CUDA / Vulkan GPU, fallback to CPU" },
    { id: "gpu", title: "GPU Offload", subtitle: "Offload layers to CUDA / Vulkan GPU (-ngl 99)" },
    { id: "vulkan", title: "Vulkan GPU", subtitle: "Cross-vendor Vulkan GPU compute (Intel / AMD / NVIDIA)" },
    { id: "dual_gpu", title: "Hybrid (dGPU + iGPU)", subtitle: "Pin hot dense layers & KV to dGPU, overflow across iGPU" },
    { id: "cpu", title: "CPU Only", subtitle: "Pure CPU inference (-ngl 0, great for low-spec laptops)" },
  ];
}

export function defaultHotspotKvCacheType(platform: string): HotspotKvCacheType {
  return isAndroidPlatform(platform) ? "turbo3_tcq" : "turbo4_0";
}

export function normalizeHotspotKvCacheType(platform: string, kv: string | undefined): HotspotKvCacheType {
  if (isAndroidPlatform(platform)) {
    if (kv === "turbo3_tcq" || kv === "q4_0" || kv === "q8_0") {
      return kv;
    }
    return "turbo3_tcq";
  }
  if (
    kv === "turbo4_0"
    || kv === "bc5_tmu"
    || kv === "q4_0"
    || kv === "q8_0"
    || kv === "f16"
    || kv === "turbo3_tcq"
  ) {
    return kv;
  }
  return "turbo4_0";
}

export function getHotspotKvOptions(platform: string): readonly HotspotKvOption[] {
  if (isAndroidPlatform(platform)) {
    return [
      { value: "turbo3_tcq", label: "TurboKV 3-bit TCQ (36 MiB @ 8K, Recommended)" },
      { value: "q4_0", label: "Q4_0 (Fast IQK NEON)" },
      { value: "q8_0", label: "Q8_0 (Near-Lossless)" },
    ];
  }
  return [
    { value: "turbo4_0", label: "TurboKV 4-bit (3.88× smaller, Recommended)" },
    { value: "bc5_tmu", label: "BC5 TMU Hardware Texture (CUDA / Vulkan GPU, ~4.1-bit)" },
    { value: "q4_0", label: "Q4_0 (4-bit Quantized)" },
    { value: "q8_0", label: "Q8_0 (Near-Lossless 8-bit)" },
    { value: "f16", label: "FP16 (Uncompressed)" },
    { value: "turbo3_tcq", label: "TurboKV 3.25-bit TCQ (4.92× smaller)" },
  ];
}

export function getMissionControlL3Copy(platform: string): MissionControlL3Copy {
  if (platform === "windows") {
    return {
      hierarchySubtitle: "VRAM L1 → Bounded Pinned RAM L2 → Direct NVMe / SSD L3",
      tier3Title: "Tier 3 · Direct NVMe / SSD L3 & Cross-GPU P2P",
    };
  }
  if (platform === "macos") {
    return {
      hierarchySubtitle: "VRAM L1 → Bounded Pinned RAM L2 → NVMe / SSD L3",
      tier3Title: "Tier 3 · NVMe / SSD L3 & Cross-GPU P2P",
    };
  }
  return {
    hierarchySubtitle: "VRAM L1 → Bounded Pinned RAM L2 → io_uring O_DIRECT NVMe L3",
    tier3Title: "Tier 3 · NVMe L3 (io_uring O_DIRECT) & Cross-GPU P2P",
  };
}
