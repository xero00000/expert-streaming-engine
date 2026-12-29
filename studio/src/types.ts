export type View = "models" | "chat" | "hotspot" | "telemetry" | "hub" | "apps" | "sweeper" | "settings";

export type HotspotBackend = "auto" | "cpu" | "gpu" | "npu" | "tri";
export type HotspotKvCacheType = "turbo4_0" | "bc5_tmu" | "q4_0" | "q8_0" | "f16" | "turbo3_tcq";

export interface HotspotStartRequest {
  modelPath: string;
  engramPath?: string;
  port: number;
  host: string;
  apiKey?: string;
  backend: HotspotBackend;
  memoryMode: "ram_cache" | "mmap";
  ramCacheMib: number;
  contextSize: number;
  threads: number;
  topK?: number;
  kvCacheType?: HotspotKvCacheType;
  flashKvPrefix?: boolean;
  smartExpertReduction?: boolean;
  specMode?: "off" | "mtp" | "sam";
  rootBoost?: boolean;
  trimBackgroundApps?: boolean;
}

export interface HotspotModelProfile {
  modelPath: string;
  label: string;
  backend: HotspotBackend;
  memoryMode: "ram_cache" | "mmap";
  ramCacheMib: number;
  contextSize: number;
  threads: number;
  kvCacheType: HotspotKvCacheType;
  flashKvPrefix: boolean;
  topK?: number;
  smartExpertReduction: boolean;
  specMode: "off" | "mtp" | "sam";
  rootBoost: boolean;
  trimBackgroundApps: boolean;
  port: number;
  updatedAt?: number;
}

export interface HotspotStatus {
  active: boolean;
  ready: boolean;
  host: string;
  port: number;
  lanIps: string[];
  baseUrl: string;
  webuiUrl: string;
  apiKeySet: boolean;
  modelPath?: string;
  modelName?: string;
  engramPath?: string;
  backend: string;
  memoryMode: string;
  ramCacheMib: number;
  contextSize: number;
  threads: number;
  topK?: number;
  pid?: number;
  uptimeSeconds: number;
  rootAvailable?: boolean;
  rootBoostActive?: boolean;
  hermesMobileInstalled?: boolean;
  logs: string[];
  error?: string;
}

export interface EseTelemetrySlot {
  id: number;
  state: number;
  n_past: number;
  n_prompt_tokens: number;
  n_prompt_cached: number;
  radix_shared_tokens: number;
  n_decoded: number;
  tps: number;
  spec_accept_ratio: number;
}

export interface EsePleCartridgeEntry {
  name: string;
  domain: string;
  num_rows: number;
  memory_bytes: number;
  total_hits: number;
  active_tokens: number;
  scale: number;
  last_gate: number;
  last_ema: number;
  is_primary: boolean;
}

export interface EsePleCartridgeTelemetry {
  active: boolean;
  router_mode: string;
  top_k: number;
  temperature: number;
  primary_index: number;
  num_cartridges: number;
  total_tokens: number;
  total_hits: number;
  route_switches: number;
  memory_bytes: number;
  cartridges: EsePleCartridgeEntry[];
}

export interface EseTelemetrySnapshot {
  process: {
    rss_bytes: number;
    peak_rss_bytes: number;
    vram_used_bytes: number;
    vram_total_bytes: number;
    pinned_host_bytes: number;
  };
  experts: {
    active: boolean;
    layers: number;
    l1_slots: number;
    l1_vram_bytes: number;
    l1_hits: number;
    l1_misses: number;
    l1_hit_ratio: number;
    l2_capacity_bytes: number;
    l2_slots: number;
    l2_hits: number;
    l2_misses: number;
    l2_hit_ratio: number;
    l3_dio_bytes: number;
    l3_dio_reads: number;
    p2p_hits: number;
    p2p_bytes: number;
    auto_vram_active?: boolean;
    vmm_grow_count?: number;
    vmm_shrink_count?: number;
    vmm_reclaimed_bytes?: number;
  };
  flash_kv: {
    stream_active: boolean;
    sparse_active: boolean;
    host_bytes: number;
    vram_bytes: number;
    sparse_hits: number;
    sparse_misses: number;
    sparse_hit_ratio: number;
    pcie_reduction: number;
    nvme_read_bytes: number;
    nvme_write_bytes: number;
    p2p_hits?: number;
    p2p_bytes?: number;
    p2p_vram_bytes?: number;
  };
  radix: {
    enabled: boolean;
    occupied_cells: number;
    logical_refs: number;
    shared_cells: number;
    saved_cells: number;
    saved_bytes: number;
    cow_hits: number;
    cow_tokens_saved: number;
    chunked_prefill_tokens: number;
    chunked_prefill_interleaves: number;
  };
  throughput: {
    prompt_tps: number;
    decode_tps: number;
    prompt_tokens: number;
    predicted_tokens: number;
  };
  counts: {
    idle: number;
    processing: number;
    deferred: number;
  };
  slots: EseTelemetrySlot[];
  ple_cartridges?: EsePleCartridgeTelemetry;
}

export interface ChatStatus {
  active: boolean;
  ready: boolean;
  modelId?: string;
  modelPath?: string;
}

export type ModelCapabilityState = "supported" | "experimental" | "validation-pending" | "unsupported";

export interface RuntimeSupport {
  tier: "stable" | "supported" | "experimental" | "unsupported";
  launchable: boolean;
  text: ModelCapabilityState;
  vision: ModelCapabilityState;
  mtp: ModelCapabilityState;
  note: string;
}

export interface LaunchFlagsFile {
  path: string;
  content: string;
  exists: boolean;
}

export interface ModelProfile {
  id: string;
  name: string;
  path: string;
  sizeBytes?: number;
  available: boolean;
  architecture?: string;
  quantization?: string;
  context?: number;
  trainedContext?: number;
  contextConfigured?: boolean;
  kvType?: string;
  batchSize?: number;
  ubatchSize?: number;
  tensorSplit?: string;
  memoryPolicy?: "auto" | "resident" | "hybrid" | "cache" | "stream";
  gpuLayers?: number;
  slots?: number;
  launchConfig?: Record<string, unknown>;
  customFlagsEnabled?: boolean;
  customFlagsText?: string;
  launchProfilePath?: string;
  runtimeSupport?: RuntimeSupport;
  source: string;
}

export interface AppProfile {
  id: string;
  name: string;
  command: string;
  args: string[];
  workingDirectory?: string;
  endpointAware: boolean;
}

export interface StudioSnapshot {
  platform: string;
  configPath: string;
  onboardingComplete: boolean;
  helpImproveEse: boolean;
  modelRoots: string[];
  models: ModelProfile[];
  apps: AppProfile[];
  eseBinary?: string;
}

export interface TerminalTab {
  id: string;
  sessionId?: string;
  name: string;
  command: string;
  status: "starting" | "running" | "exited" | "error";
  endpointChanged?: boolean;
}

export interface SweepPlan {
  modelPath: string;
  preset: string;
  objective: string;
  candidateContexts: number[];
  kvTypes: string[];
  batchSizes: number[];
  slotCounts: number[];
  promotedContext: number;
  trialCount: number;
  requiresExclusiveGpu: boolean;
  safeMargin: number;
}

export interface SweepTrialResult {
  phase: string;
  context: number;
  kvType: string;
  batchSize: number;
  slots: number;
  stable: boolean;
  tokensPerSecond?: number;
  elapsedSeconds: number;
  error?: string;
  logPath: string;
}

export interface SweepStatus {
  id: string;
  state: "preparing" | "running" | "cancelling" | "cancelled" | "complete" | "failed";
  phase: string;
  request: {
    modelPath: string;
    preset: string;
    objective: string;
    maxContext: number;
    safeMargin: number;
  };
  completedTrials: number;
  totalTrials: number;
  currentLabel: string;
  verifiedMaxContext?: number;
  promotedContext?: number;
  bestKvType?: string;
  bestBatchSize?: number;
  bestSlots?: number;
  bestTokensPerSecond?: number;
  results: SweepTrialResult[];
  error?: string;
  checkpointPath: string;
}

export interface HubModel {
  id: string;
  downloads: number;
  likes: number;
  lastModified?: string;
  tags: string[];
}

export interface HardwareSummary {
  ramAvailableBytes: number;
  ramTotalBytes: number;
  vramFreeBytes: number;
  vramTotalBytes: number;
  gpuNames: string[];
  residentBudgetBytes: number;
  hybridBudgetBytes: number;
}

export interface QuantVariant {
  id: string;
  quantization: string;
  files: string[];
  fileSizes: Record<string, number>;
  totalSizeBytes: number;
  fit: "Resident" | "Hybrid/cache" | "Streamed";
  fitReason: string;
  recommended: boolean;
}

export interface HubModelDetails {
  model: HubModel;
  revision: string;
  variants: QuantVariant[];
  hardware: HardwareSummary;
}

export interface DownloadStatus {
  id: string;
  state: "downloading" | "complete" | "cancelled" | "failed";
  repoId: string;
  variantId: string;
  currentFile?: string;
  completedBytes: number;
  totalBytes: number;
  bytesPerSecond?: number;
  etaSeconds?: number;
  destination: string;
  error?: string;
}
