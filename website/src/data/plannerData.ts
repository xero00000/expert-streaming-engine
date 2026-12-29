import { KvModeId, PlannerModel, PlanResult, RigPreset } from '../types';

export const RIG_PRESETS: RigPreset[] = [
  {
    id: 'rtx-3060-ti',
    label: 'RTX 3060 Ti 8G',
    shortLabel: 'RTX 3060 Ti (8G)',
    vramGiB: 8,
    ramGiB: 16,
    gpuCount: 1,
    wattsLoad: 185,
    notes: 'Single 8 GB consumer Ampere GPU · 16 GB PC fit with 3-tier L2 cap',
  },
  {
    id: 'rtx-3080',
    label: 'RTX 3080 10G',
    shortLabel: 'RTX 3080 (10G)',
    vramGiB: 10,
    ramGiB: 32,
    gpuCount: 1,
    wattsLoad: 270,
    notes: 'Reference single-GPU rig (128.49 tok/s Gemma-4, 1M ctx TurboKV 3.0)',
  },
  {
    id: 'rtx-4070',
    label: 'RTX 4070 12G',
    shortLabel: 'RTX 4070 (12G)',
    vramGiB: 12,
    ramGiB: 32,
    gpuCount: 1,
    wattsLoad: 195,
    notes: '12 GB Ada desktop card with high L1 hot-expert hit rate',
  },
  {
    id: 'rtx-3090-4090',
    label: 'RTX 3090 / 4090 24G',
    shortLabel: 'RTX 3090/4090 (24G)',
    vramGiB: 24,
    ramGiB: 64,
    gpuCount: 1,
    wattsLoad: 340,
    notes: '24 GB enthusiast card — keeps 26B-35B MoE fully resident with deep KV',
  },
  {
    id: 'budget-3gpu-26g',
    label: '3x Sub-$400 Budget Rig (26G)',
    shortLabel: '3x Budget GPUs (26G)',
    vramGiB: 26,
    ramGiB: 46,
    gpuCount: 3,
    wattsLoad: 326,
    perGpuCacheList: '5120,4096,4096',
    notes: '3060 Ti 8G + 2080S 8G + 3080 10G (~$950 used · 788.4 tok/s 64-stream Qwen4-35B · 674.2 Gemma-4 @ 326W)',
  },
  {
    id: 'workstation-3995wx',
    label: '2x A4000 / 3995WX Workstation',
    shortLabel: '3995WX + 2x A4000 (32G)',
    vramGiB: 32,
    ramGiB: 512,
    gpuCount: 2,
    wattsLoad: 480,
    notes: '64-core hybrid worker pool + 64 GiB bounded L2 cap for 145B-468 GiB models',
  },
  {
    id: 'galaxy-s25-ultra',
    label: 'Galaxy S25 Ultra (Android 12G)',
    shortLabel: 'Galaxy S25 Ultra (12G)',
    vramGiB: 0,
    ramGiB: 12,
    gpuCount: 0,
    isAndroid: true,
    wattsLoad: 8.5,
    notes: 'Snapdragon 8 Elite + UFS 4.0 FlashKV + Dynamic SER + ARM64 TurboKV',
  },
];

export const PLANNER_MODELS: PlannerModel[] = [
  {
    id: 'gemma-4-26b-iq4xs',
    name: 'Gemma-4-26B IQ4_XS',
    shortName: 'Gemma-4-26B',
    ggufFile: 'gemma-4-26B-A4B-IQ4_XS.gguf',
    totalSizeGiB: 13.3,
    denseGiB: 2.1,
    expertsGiB: 11.2,
    engramGiB: 0,
    fp16KvMiBPer1K: 22.0,
    kvBitsMiBPer1K: 2.0,
    maxContext: 262144,
    isMobileFriendly: true,
    estimatedSingleGpuTps: 128.49,
    estimatedMultiGpuTps: 157.5,
    estimatedAndroidTps: 14.46,
    notes: 'Verified 128.49 tok/s single RTX 3080 · 674.2 sust. / 960 peak (64 streams)',
  },
  {
    id: 'qwen4-35b-alembic-v5',
    name: 'Qwen4-35B-Alembic-v5 UD-IQ4_XS',
    shortName: 'Alembic-v5 35B',
    ggufFile: 'Qwen4-35B-Alembic-v5-UD-IQ4_XS.gguf',
    totalSizeGiB: 25.5,
    denseGiB: 2.4,
    expertsGiB: 11.6,
    engramGiB: 11.5,
    fp16KvMiBPer1K: 20.0,
    kvBitsMiBPer1K: 2.0,
    maxContext: 1048576,
    estimatedSingleGpuTps: 115.39,
    estimatedMultiGpuTps: 174.3,
    notes: '788.4 tok/s @ 64 streams (128K ctx, bc5_tmu + BF16 SSM) · 1M ctx in 4.06 GiB TurboKV 3.0',
  },
  {
    id: 'qwen4-35b-mobile',
    name: 'Qwen4-35B Mobile IQ1_KT',
    shortName: 'Qwen4 Mobile 9.46G',
    ggufFile: 'Qwen4-35B-A3B-ESE-SOTA-IQ1_KT-JCD5.gguf',
    totalSizeGiB: 9.46,
    denseGiB: 1.65,
    expertsGiB: 4.91,
    engramGiB: 2.9,
    fp16KvMiBPer1K: 20.0,
    kvBitsMiBPer1K: 2.0,
    maxContext: 131072,
    isMobileFriendly: true,
    estimatedSingleGpuTps: 104.16,
    estimatedMultiGpuTps: 125.33,
    estimatedAndroidTps: 17.48,
    notes: '9.46 GiB ESE-JCD5 Trellis quant · 17.48 tok/s S25 Ultra · 120K in 5.95 GiB RAM',
  },
  {
    id: 'nemochonk-95b',
    name: 'NemoChonk-95B',
    shortName: 'NemoChonk-95B',
    ggufFile: 'NemoChonk-Nano-95B-A7B-Preview-ESE.gguf',
    totalSizeGiB: 52.0,
    denseGiB: 5.4,
    expertsGiB: 46.6,
    engramGiB: 0,
    fp16KvMiBPer1K: 28.0,
    kvBitsMiBPer1K: 2.0,
    maxContext: 131072,
    estimatedSingleGpuTps: 16.5,
    estimatedMultiGpuTps: 31.91,
    notes: '95B-A7B sparse MoE · verified 527.9 PP / 31.91 TG (80.6% MTP acc) on 26 GB VRAM',
  },
  {
    id: 'hy41-flash-145b',
    name: 'Hy4.1-flash 145B',
    shortName: 'Hy4.1-flash 145G',
    ggufFile: 'Hy4.1-flash-Q3_K.gguf',
    totalSizeGiB: 145.0,
    denseGiB: 6.8,
    expertsGiB: 79.2,
    engramGiB: 59.0,
    fp16KvMiBPer1K: 32.0,
    kvBitsMiBPer1K: 2.0,
    maxContext: 131072,
    estimatedSingleGpuTps: 1.1,
    estimatedMultiGpuTps: 1.88,
    notes: '145 GiB (512E/16A + 59 GiB FP8 Engram) · verified in 27.33 GiB Peak RAM',
  },
  {
    id: 'deepseek-v41-mxfp8',
    name: 'DeepSeek-V4.1-Flash 468 GiB MXFP8',
    shortName: 'DeepSeek-V4.1 468G',
    ggufFile: 'DeepSeek-V4.1-Flash-MXFP8.gguf',
    totalSizeGiB: 468.0,
    denseGiB: 14.0,
    expertsGiB: 382.0,
    engramGiB: 72.0,
    fp16KvMiBPer1K: 36.0,
    kvBitsMiBPer1K: 2.0,
    maxContext: 131072,
    estimatedSingleGpuTps: 0.7,
    estimatedMultiGpuTps: 3.4,
    notes: 'Native OCP block-scaled MXFP8 (type 63 / legacy 43) · auto --defer-ple + 64C pool',
  },
];

export const CONTEXT_OPTIONS = [
  { tokens: 8192, label: '8K' },
  { tokens: 32768, label: '32K' },
  { tokens: 65536, label: '64K' },
  { tokens: 131072, label: '128K' },
  { tokens: 262144, label: '256K' },
  { tokens: 524288, label: '512K' },
  { tokens: 1048576, label: '1M' },
];

export const KV_MODES: {
  id: KvModeId;
  label: string;
  tag: string;
  ratioVsFp16: number;
  desc: string;
}[] = [
  {
    id: 'bc5_tmu',
    label: 'BC5 Texture (TMU)',
    tag: '3.88x vs FP16 · 0 MiB dup',
    ratioVsFp16: 1 / 3.88,
    desc: 'CUDA + Vulkan hardware GPU texture KV (33/33 Vulkan parity) · WikiText-2 KLD 0.0126 · 71.83 tok/s @ 26K',
  },
  {
    id: 'turbo3_tcq',
    label: 'TurboKV 3.0',
    tag: '4.92x vs FP16',
    ratioVsFp16: 1 / 4.92,
    desc: 'turbo3_tcq · 4.06 GiB @ 1M ctx · 100% NIAH verified',
  },
  {
    id: 'kvbits',
    label: 'KVBits (2 KB/tok)',
    tag: '2,052 B/tok · 14.8x',
    ratioVsFp16: 0.1,
    desc: 'Apache-2.0 Split-K CUDA kernel · 32 MiB @ 16K · 0 B spills',
  },
  {
    id: 'q4_0',
    label: 'Q4_0 FlashKV',
    tag: '3.56x vs FP16',
    ratioVsFp16: 1 / 3.56,
    desc: 'Balanced 4-bit KV with FlashKV MGF sparse paging',
  },
  {
    id: 'f16',
    label: 'FP16 Dense',
    tag: '1.00x Baseline',
    ratioVsFp16: 1.0,
    desc: 'Uncompressed half-precision KV cache',
  },
];

export function computeRigPlan(params: {
  vramGiB: number;
  ramGiB: number;
  isAndroid: boolean;
  gpuCount: number;
  wattsLoad: number;
  perGpuCacheList?: string;
  model: PlannerModel;
  contextTokens: number;
  kvMode: KvModeId;
  kwhPrice: number;
  cloudApiPer1M: number;
}): PlanResult {
  const {
    vramGiB,
    ramGiB,
    isAndroid,
    gpuCount,
    wattsLoad,
    perGpuCacheList,
    model,
    contextTokens,
    kvMode,
    kwhPrice,
    cloudApiPer1M,
  } = params;

  const ctxK = contextTokens / 1024;
  let kvTotalGiB = 0;
  let kvReductionLabel = '1.00x';

  if (kvMode === 'bc5_tmu') {
    // Verified 4.125 bits/elem (3.88x vs FP16, 0 MiB linear DRAM dup)
    kvTotalGiB = (ctxK * model.fp16KvMiBPer1K) / 1024 / 3.88;
    kvReductionLabel = '3.88x vs FP16 (TMU)';
  } else if (kvMode === 'kvbits') {
    // Verified 2,052 B/tok (32 MiB @ 16K)
    kvTotalGiB = (contextTokens * 2052) / (1024 ** 3);
    const fp16GiB = (ctxK * model.fp16KvMiBPer1K) / 1024;
    kvReductionLabel = `${Math.max(1, fp16GiB / Math.max(0.001, kvTotalGiB)).toFixed(1)}x vs FP16`;
  } else if (kvMode === 'turbo3_tcq') {
    // Verified 4.06 GiB @ 1M for Qwen4-35B (4.92x reduction vs FP16)
    kvTotalGiB = (ctxK * model.fp16KvMiBPer1K) / 1024 / 4.92;
    kvReductionLabel = '4.92x vs FP16';
  } else if (kvMode === 'q4_0') {
    kvTotalGiB = (ctxK * model.fp16KvMiBPer1K) / 1024 / 3.56;
    kvReductionLabel = '3.56x vs FP16';
  } else {
    kvTotalGiB = (ctxK * model.fp16KvMiBPer1K) / 1024;
    kvReductionLabel = '1.00x FP16';
  }

  const warnings: string[] = [];
  if (contextTokens > model.maxContext) {
    warnings.push(
      `Requested ${(contextTokens / 1024).toFixed(0)}K exceeds ${model.shortName} native ${(model.maxContext / 1024).toFixed(0)}K calibration.`
    );
  }

  // Android / CPU-RAM-UFS path
  if (isAndroid || vramGiB <= 0) {
    const usableRam = Math.max(2.0, ramGiB * 0.68);
    const l2Kv = Math.min(kvTotalGiB, Math.max(0.4, usableRam * 0.25));
    const denseInRam = Math.min(model.denseGiB, Math.max(1.2, usableRam - l2Kv));
    const remRamForExperts = Math.max(0.5, usableRam - l2Kv - denseInRam);
    const l2Experts = Math.min(model.expertsGiB, remRamForExperts);
    const l3Cold = Math.max(
      0,
      model.denseGiB - denseInRam + (model.expertsGiB - l2Experts) + model.engramGiB + (kvTotalGiB - l2Kv)
    );

    if (!model.isMobileFriendly && model.totalSizeGiB > 20) {
      warnings.push(
        `${model.name} (${model.totalSizeGiB} GiB) is desktop/workstation-class; select a Mobile ESE-JCD5 GGUF for Android 12 GB.`
      );
    }

    const estTpsVal = model.estimatedAndroidTps ?? Math.max(0.8, 12.0 * (9.5 / model.totalSizeGiB));
    const tokPerHr = estTpsVal * 3600;
    const localCostPer1MTok = ((wattsLoad / 1000) * kwhPrice * 1_000_000) / Math.max(1, tokPerHr);

    const ctxFlag = Math.min(contextTokens, model.maxContext);
    const kvFlags =
      kvMode === 'turbo3_tcq'
        ? '-ctk turbo3_tcq -ctv turbo3_tcq'
        : kvMode === 'q4_0' || kvMode === 'bc5_tmu'
          ? '-ctk q4_0 -ctv q4_0'
          : '';
    const cmd = [
      `llama-cli -m ${model.ggufFile} -c ${ctxFlag} --defer-experts`,
      model.engramGiB > 0 ? '--defer-ple' : '',
      '--flash-kv-dir ./flashkv_ufs',
      kvFlags,
    ]
      .filter(Boolean)
      .join(' ');

    return {
      tierMode: l3Cold > 0.1 ? 'Android RAM + UFS 4.0 FlashKV' : 'Android In-RAM Resident',
      statusTone: model.isMobileFriendly ? 'emerald' : 'amber',
      l1VramWeightsGiB: 0,
      l1VramExpertsGiB: 0,
      l1VramKvGiB: 0,
      l1TotalUsedGiB: 0,
      l2RamExpertsGiB: denseInRam + l2Experts,
      l2RamKvGiB: l2Kv,
      l2TotalUsedGiB: denseInRam + l2Experts + l2Kv,
      l3NvmeColdGiB: l3Cold,
      kvTotalGiB,
      kvReductionLabel,
      estimatedL1HitPct: 0,
      estimatedDecodeTps: `${estTpsVal.toFixed(1)} tok/s`,
      localCostPer1MTok,
      cloudCostPer1MTok: cloudApiPer1M,
      savingsRatio: cloudApiPer1M / Math.max(0.0001, localCostPer1MTok),
      command: cmd,
      warnings,
    };
  }

  // GPU 3-Tier calculation
  const vramOverhead = Math.min(1.1, Math.max(0.65, vramGiB * 0.08));
  const usableVram = Math.max(1.5, vramGiB - vramOverhead);

  // Dense weights reside in L1 GPU VRAM (capped if tiny VRAM)
  const l1Dense = Math.min(model.denseGiB, usableVram * 0.65);
  const remAfterDense = Math.max(0.4, usableVram - l1Dense);

  // FlashKV keeps a compact GPU sparse resident window when KV is large
  const useFlashKv = kvTotalGiB > remAfterDense * 0.35 || contextTokens >= 32768;
  const l1Kv = useFlashKv
    ? Math.min(kvTotalGiB, Math.max(0.25, Math.min(1.4, remAfterDense * 0.22)))
    : Math.min(kvTotalGiB, remAfterDense * 0.45);
  const l2Kv = Math.max(0, kvTotalGiB - l1Kv);

  const remForL1Experts = Math.max(0.25, remAfterDense - l1Kv);
  const l1Experts = Math.min(model.expertsGiB, remForL1Experts);
  const remainingExperts = Math.max(0, model.expertsGiB - l1Experts);
  const remainingDense = Math.max(0, model.denseGiB - l1Dense);

  // L2 Pinned RAM budget (keep OS headroom, cap auto-pinning at 64 GiB on huge workstations)
  const osReserve = Math.min(16, Math.max(3.0, ramGiB * 0.16));
  const usableRam = Math.max(2.0, ramGiB - osReserve);
  const autoL2Cap = Math.min(64, Math.max(2.0, usableRam - l2Kv - 1.2));
  const l2Experts = Math.min(remainingExperts + remainingDense, autoL2Cap);

  // L3 NVMe cold experts + lazy deferred Engram/PLE
  const l3ColdExperts = Math.max(0, remainingExperts + remainingDense - l2Experts);
  const l3Total = l3ColdExperts + model.engramGiB;

  const l1Coverage = model.expertsGiB > 0 ? l1Experts / model.expertsGiB : 1;
  // Zipfian expert locality curve: even 50% capacity gives ~88% L1 hit rate, 80% gives ~96%
  const estimatedL1HitPct =
    l1Coverage >= 0.995
      ? 100
      : Math.min(99.2, Math.round((Math.pow(l1Coverage, 0.28) * 98.5) * 10) / 10);

  let tierMode = 'L1 Resident All-GPU';
  let statusTone: 'emerald' | 'mint' | 'amber' = 'emerald';
  if (l3ColdExperts > 0.25) {
    tierMode = '3-Tier (VRAM L1 + Pinned RAM L2 + NVMe L3)';
    statusTone = l1Coverage > 0.25 ? 'mint' : 'amber';
  } else if (l2Experts > 0.1 || l2Kv > 0.2 || model.engramGiB > 0) {
    tierMode =
      model.engramGiB > 0 && l3ColdExperts <= 0.25
        ? '2-Tier VRAM/RAM + Lazy NVMe Engram'
        : '2-Tier (VRAM L1 + Pinned RAM L2)';
    statusTone = 'emerald';
  }

  if (usableRam < l2Kv + 1.5) {
    warnings.push(
      `System RAM (${ramGiB} GiB) is tight for ${(contextTokens / 1024).toFixed(0)}K ${kvMode}; switch to TurboKV 3.0 or KVBits.`
    );
  }
  if (vramGiB < 10 && model.totalSizeGiB >= 95) {
    warnings.push(
      `Streaming ${model.totalSizeGiB} GiB on ${vramGiB} GiB VRAM relies heavily on NVMe io_uring bandwidth.`
    );
  }

  // Calibrated decode speed estimate based on measured ESE anchors
  const baseTps =
    vramGiB >= 24 || gpuCount >= 2 ? model.estimatedMultiGpuTps : model.estimatedSingleGpuTps;
  const hitScale = 0.28 + 0.72 * (estimatedL1HitPct / 100);
  const ctxPenalty =
    contextTokens <= 8192
      ? 1.0
      : contextTokens <= 65536
        ? 0.9
        : contextTokens <= 131072
          ? 0.82
          : contextTokens <= 262144
            ? 0.72
            : contextTokens <= 524288
              ? 0.62
              : 0.48;
  const l3Penalty = l3ColdExperts > 10 ? 0.42 : l3ColdExperts > 0.5 ? 0.72 : 1.0;
  const estTpsNum = Math.max(0.4, baseTps * hitScale * ctxPenalty * l3Penalty);

  // Local electricity cost per 1M generated tokens vs cloud API
  const tokPerHour = estTpsNum * 3600;
  const localCostPer1MTok = ((wattsLoad / 1000) * kwhPrice * 1_000_000) / Math.max(1, tokPerHour);
  const savingsRatio = cloudApiPer1M / Math.max(0.0001, localCostPer1MTok);

  // Build exact copyable ese serve / llama-server command
  const flags: string[] = [
    `ese serve ${model.ggufFile}`,
    `--context ${contextTokens}`,
    '--',
    '-ngl 999 -cmoe -fa on',
  ];

  if (perGpuCacheList && gpuCount > 1) {
    flags.push(`--expert-vram-cache-mib ${perGpuCacheList}`);
  } else {
    flags.push('--auto-vram');
  }

  if (l3ColdExperts > 0.25) {
    const l2MiB = Math.max(2048, Math.round(l2Experts * 1024));
    flags.push(`--expert-l2-ram-mib ${l2MiB}`);
  }

  if (model.engramGiB > 0) {
    flags.push('--defer-ple');
  }

  if (useFlashKv) {
    flags.push('--flash-kv-stream --flash-kv-sparse --flash-kv-mgf');
  }

  if (kvMode === 'bc5_tmu') {
    flags.push('--kv bc5_tmu');
  } else if (kvMode === 'turbo3_tcq') {
    flags.push('-ctk turbo3_tcq -ctv turbo3_tcq');
  } else if (kvMode === 'kvbits') {
    flags.push('--kvbits');
  } else if (kvMode === 'q4_0') {
    flags.push('-ctk q4_0 -ctv q4_0');
  }

  if (l3ColdExperts > 4) {
    flags.push('--spec-type vram-draft:n_max=3');
  }

  return {
    tierMode,
    statusTone,
    l1VramWeightsGiB: l1Dense,
    l1VramExpertsGiB: l1Experts,
    l1VramKvGiB: l1Kv,
    l1TotalUsedGiB: l1Dense + l1Experts + l1Kv,
    l2RamExpertsGiB: l2Experts,
    l2RamKvGiB: l2Kv,
    l2TotalUsedGiB: l2Experts + l2Kv,
    l3NvmeColdGiB: l3Total,
    kvTotalGiB,
    kvReductionLabel,
    estimatedL1HitPct,
    estimatedDecodeTps:
      estTpsNum >= 10 ? `~${estTpsNum.toFixed(1)} tok/s` : `~${estTpsNum.toFixed(2)} tok/s`,
    localCostPer1MTok,
    cloudCostPer1MTok: cloudApiPer1M,
    savingsRatio,
    command: flags.join(' '),
    warnings,
  };
}
