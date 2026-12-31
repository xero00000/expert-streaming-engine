export type View = "models" | "chat" | "remote" | "hotspot" | "telemetry" | "hub" | "apps" | "sweeper" | "settings";

export type HotspotBackend = "auto" | "cpu" | "gpu" | "vulkan" | "dual_gpu" | "npu" | "tri";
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
  remoteAgentEnabled?: boolean;
  remoteControlPort?: number;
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
  baseUrl?: string;
}

export type AgentMode = "agent" | "swarm" | "chat";
export type AgentApprovalMode = "auto_read" | "ask_all" | "autonomous";
export type AgentConnectionSource = "local" | "remote";

export interface AgentConfigureRequest {
  endpoint: string;
  model?: string;
  apiKey?: string;
  workspace?: string;
  mode: AgentMode;
  approval: AgentApprovalMode;
  swarmWorkers?: number;
}

export interface RemoteProbeResult {
  reachable: boolean;
  baseUrl: string;
  models: string[];
  activeModel?: string;
  latencyMs: number;
  error?: string;
}

export interface AgentToolCallEntry {
  id: string;
  turnId: string;
  tool: string;
  args: Record<string, unknown>;
  summary: string;
  risk: "read" | "write" | "exec";
  status: "pending" | "running" | "done" | "error" | "denied";
  output?: string;
  diff?: string;
  exitCode?: number | null;
}

export interface AgentSwarmWorker {
  name: string;
  role: string;
  slot_id?: number;
  status: string;
  current_task: string;
  current_tool: string;
  tok_s: number;
  tokens: number;
  last_output: string;
}

export interface AgentSwarmBoardMessage {
  id: number;
  sender: string;
  recipient: string;
  body: string;
  task_id: string;
  created_at: number;
}

export interface AgentSwarmTask {
  id: string;
  title: string;
  role: string;
  owner: string;
  status: string;
}

export interface AgentSwarmState {
  turnId: string;
  workers: AgentSwarmWorker[];
  board: AgentSwarmBoardMessage[];
  tasks: AgentSwarmTask[];
  progress: number;
  phase: string;
}

export interface AgentMemoryItem {
  id: string;
  kind: "skill" | "reflex" | "episode";
  scope: "repo" | "global";
  title: string;
  detail: string;
  confidence: number;
  hits: number;
  updated_at: number;
}

export type AgentBridgeEvent =
  | { type: "ready"; version: string; workspace: string; endpoint: string; mode: AgentMode; memory_count: number }
  | { type: "user_message"; id: string; turn_id: string; session_id?: string; prompt: string; mode: AgentMode }
  | { type: "turn_start"; id: string; mode: AgentMode }
  | { type: "thinking_delta"; id: string; delta: string }
  | { type: "content_delta"; id: string; delta: string }
  | { type: "tool_approval_request"; id: string; turn_id: string; tool: string; args: Record<string, unknown>; summary: string; risk: "read" | "write" | "exec" }
  | { type: "tool_approval_resolved"; id: string; turn_id: string; allow: boolean }
  | { type: "tool_start"; id: string; turn_id: string; tool: string; args: Record<string, unknown> }
  | { type: "tool_result"; id: string; turn_id: string; tool: string; ok: boolean; output: string; diff: string; exit_code: number | null }
  | { type: "swarm_status"; turn_id: string; workers: AgentSwarmWorker[]; board: AgentSwarmBoardMessage[]; tasks?: AgentSwarmTask[]; progress: number; phase: string }
  | { type: "memory_list"; items: AgentMemoryItem[] }
  | { type: "session_changed"; session_id: string; title: string }
  | { type: "turn_done"; id: string; tokens: number; tok_per_sec: number; elapsed_s: number; cancelled: boolean }
  | { type: "error"; id: string; message: string };

export interface PairedLanClient {
  id: string;
  deviceName: string;
  remoteIp: string;
  pairedAtMs: number;
  lastSeenMs: number;
}

export interface LanRemoteStatus {
  active: boolean;
  host: string;
  port: number;
  lanIps: string[];
  controlUrl: string;
  pairingPin: string;
  pairingCode: string;
  pairedClients: PairedLanClient[];
  pairedCount: number;
  apiKeyLinked: boolean;
  pcName: string;
  error?: string;
}

export interface LanRemotePingResult {
  ok: boolean;
  service: string;
  version: string;
  pcName: string;
  platform: string;
  remoteAgentEnabled: boolean;
  requiresPairing: boolean;
  port: number;
}

export interface LanRemotePairResult {
  ok: boolean;
  token: string;
  clientId: string;
  deviceName: string;
  pcName: string;
  platform: string;
  version: string;
  port: number;
  capabilities: string[];
}

export interface LanGpuTelemetry {
  name: string;
  vramUsedMib: number;
  vramTotalMib: number;
  utilizationPct?: number | null;
  temperatureC?: number | null;
}

export interface LanHardwareTelemetry {
  hostname: string;
  platform: string;
  logicalCpus: number;
  ramTotalBytes: number;
  ramAvailableBytes: number;
  gpus: LanGpuTelemetry[];
}

export interface LanServerSummary {
  active: boolean;
  ready: boolean;
  modelId?: string | null;
  modelName?: string | null;
  baseUrl?: string | null;
  lanBaseUrl?: string | null;
  port?: number | null;
  context?: number | null;
  kvType?: string | null;
  slots?: number | null;
  backend?: string | null;
  uptimeSeconds: number;
}

export interface LanPendingApproval {
  id: string;
  turnId: string;
  sessionId: string;
  tool: string;
  args: Record<string, unknown>;
  summary: string;
  risk: "read" | "write" | "exec";
  requestedAtMs: number;
}

export interface LanAgentTurnTelemetry {
  tokens: number;
  tokPerSec: number;
  elapsedS: number;
}

export interface LanAgentSnapshotStatus {
  bridgeReady: boolean;
  bridgeVersion: string;
  running: boolean;
  activeTurnId?: string | null;
  activeSessionId: string;
  workspace: string;
  recentWorkspaces: string[];
  endpoint: string;
  model: string;
  mode: AgentMode;
  approval: AgentApprovalMode;
  swarmWorkers: number;
  memoryCount: number;
  pendingApprovals: LanPendingApproval[];
  lastTelemetry: LanAgentTurnTelemetry;
  swarm?: AgentSwarmState | null;
  latestSeq: number;
}

export interface LanAgentStatusResponse {
  ok: boolean;
  pcName: string;
  platform: string;
  version: string;
  agent: LanAgentSnapshotStatus;
  server: LanServerSummary;
  hardware: LanHardwareTelemetry;
  eseTelemetry?: EseTelemetrySnapshot | null;
  availableModes: AgentMode[];
  availableApprovals: AgentApprovalMode[];
  availableModels: string[];
}

export interface LanTelemetryResponse {
  ok: boolean;
  timestampMs: number;
  pcName: string;
  platform: string;
  server: LanServerSummary;
  hardware: LanHardwareTelemetry;
  eseTelemetry?: EseTelemetrySnapshot | null;
}

export interface LanAgentSessionSummary {
  id: string;
  title: string;
  createdAtMs: number;
  updatedAtMs: number;
  workspace: string;
  mode: AgentMode;
  model: string;
  messageCount: number;
  running: boolean;
  active: boolean;
}

export interface LanAgentSessionMessage {
  id: string;
  role: "user" | "assistant";
  mode?: AgentMode;
  content: string;
  reasoning: string;
  tools: AgentToolCallEntry[];
  tokens?: number;
  tokPerSec?: number;
  elapsedS?: number;
  cancelled?: boolean;
  error?: string;
  createdAtMs?: number;
}

export interface LanAgentSessionDetail {
  id: string;
  title: string;
  createdAtMs: number;
  updatedAtMs: number;
  workspace: string;
  mode: AgentMode;
  approval: AgentApprovalMode;
  swarmWorkers: number;
  model: string;
  endpoint: string;
  messages: LanAgentSessionMessage[];
  swarm?: AgentSwarmState | null;
  lastTelemetry?: LanAgentTurnTelemetry;
}

export interface LanSequencedEvent {
  seq: number;
  timestampMs: number;
  sessionId: string;
  event: AgentBridgeEvent;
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
