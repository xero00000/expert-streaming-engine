export type PlatformOS = 'windows' | 'linux' | 'android';

export interface ReleaseAsset {
  name: string;
  size: number;
  url: string;
}

export interface ReleaseSnapshot {
  tag: string;
  publishedAt: string;
  releaseUrl: string;
  checksumUrl: string;
  windowsExe: ReleaseAsset | null;
  windowsMsi: ReleaseAsset | null;
  linuxCudaAppImage: ReleaseAsset | null;
  linuxCudaDeb: ReleaseAsset | null;
  linuxCudaRpm: ReleaseAsset | null;
  linuxCpuAppImage: ReleaseAsset | null;
  linuxCpuDeb: ReleaseAsset | null;
  linuxCpuRpm: ReleaseAsset | null;
  androidApk: (ReleaseAsset & { tag: string }) | null;
  isLive: boolean;
}

export type BenchmarkCategory =
  | 'All'
  | 'Single GPU'
  | 'Multi-GPU Budget'
  | 'Workstation'
  | 'Android Mobile'
  | 'Long Context';

export interface BenchmarkEntry {
  id: string;
  category: Exclude<BenchmarkCategory, 'All'>;
  categories: Exclude<BenchmarkCategory, 'All'>[];
  featured: boolean;
  source: 'Official Verified' | 'Community Verified';
  model: string;
  quant: string;
  gpu: string;
  vram_gib: number;
  vram_total_gib: number;
  ram_gib: number;
  os: string;
  context_label: string;
  context_tokens: number;
  slots: number;
  kv_mode: string;
  prefill_tps: number | null;
  decode_tps: number | null;
  peak_tps: number | null;
  power_w: number | null;
  verification: string;
  release: string;
  kv_size_label?: string;
  issue_url?: string;
  author?: string;
}

export type ModelFilterCategory =
  | 'All'
  | 'Alembic Series'
  | 'Mobile / Compressed GGUF'
  | 'Palimpsest'
  | 'Tools & Trainer';

export interface CuratedModelItem {
  id: string;
  name: string;
  kind: 'hf-model' | 'github-repo';
  url: string;
  category: Exclude<ModelFilterCategory, 'All'>;
  downloads: number;
  likes: number;
  sizeLabel: string;
  highlightMetric: string;
  summary: string;
  tags: string[];
  featured?: boolean;
  stars?: number;
}

export interface RigPreset {
  id: string;
  label: string;
  shortLabel: string;
  vramGiB: number;
  ramGiB: number;
  gpuCount: number;
  isAndroid?: boolean;
  wattsLoad: number;
  notes: string;
  perGpuCacheList?: string;
}

export type KvModeId = 'bc5_tmu' | 'turbo3_tcq' | 'kvbits' | 'q4_0' | 'f16';

export interface PlannerModel {
  id: string;
  name: string;
  shortName: string;
  ggufFile: string;
  totalSizeGiB: number;
  denseGiB: number;
  expertsGiB: number;
  engramGiB: number;
  fp16KvMiBPer1K: number;
  kvBitsMiBPer1K: number;
  maxContext: number;
  isMobileFriendly?: boolean;
  estimatedSingleGpuTps: number;
  estimatedMultiGpuTps: number;
  estimatedAndroidTps?: number;
  notes: string;
}

export interface PlanResult {
  tierMode: string;
  statusTone: 'emerald' | 'mint' | 'amber';
  l1VramWeightsGiB: number;
  l1VramExpertsGiB: number;
  l1VramKvGiB: number;
  l1TotalUsedGiB: number;
  l2RamExpertsGiB: number;
  l2RamKvGiB: number;
  l2TotalUsedGiB: number;
  l3NvmeColdGiB: number;
  kvTotalGiB: number;
  kvReductionLabel: string;
  estimatedL1HitPct: number;
  estimatedDecodeTps: string;
  localCostPer1MTok: number;
  cloudCostPer1MTok: number;
  savingsRatio: number;
  command: string;
  warnings: string[];
}
