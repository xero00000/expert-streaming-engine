import { CuratedModelItem } from '../types';

const PUBLIC_REPO_ALLOW_TOKENS = [
  'alembic-v',
  'palimpsest',
  'ese-mobile',
  'nemochonk',
  'pruned-gguf',
  'vram13',
  'vram14',
  'mixed-q2k',
  'qwen4-brisk',
  'gemma-4-26b',
];

export function isAllowedPublicRepo(id: string): boolean {
  const lower = id.toLowerCase();
  if (lower.includes('-lab') || lower.includes('checkpoints') || lower.includes('framepack')) {
    return false;
  }
  return PUBLIC_REPO_ALLOW_TOKENS.some((token) => lower.includes(token));
}

export const ALEMBIC_V5_SPOTLIGHT = {
  id: 'xero0000/Qwen4-35B-Alembic-v5',
  url: 'https://huggingface.co/xero0000/Qwen4-35B-Alembic-v5',
  title: 'Qwen4-35B-Alembic-v5',
  subtitle: 'Final Qwen4-35B-A3B Alembic Release — Built 100% Locally on 26 GB Consumer VRAM',
  metrics: [
    { label: '1x128K MTP4', value: '174.3 tok/s' },
    { label: '3x64K Collab', value: '150.6 tok/s' },
    { label: 'Frontier L2 fast_1', value: '75% (Tied)' },
    { label: 'mHC-LoopMoE', value: '3.2 MB Adapter' },
  ],
  details:
    'Trained locally on 3 mismatched consumer GPUs with verifier-gated PivotRL, Dual PLE Cartridges with O(1) auto-routing, and a 3.2 MB decision-fork mHC-LoopMoE recurrent test-time compute adapter.',
};

export const ALEMBIC_V6_PREVIEW = {
  title: 'Coming Next: Alembic v6 — Dynamic-Looping MoE',
  equation: 'z = W·x + D·dx',
  summary:
    'Next-generation delta-routed dynamic-looping MoE with adaptive per-token halting and 3-graph split decode inside ESE. Designed for zero-overhead recurrent test-time refinement on consumer GPUs.',
  tags: ['Delta Routing', 'Adaptive Halting', '3-Graph Split Decode', 'In Training'],
};

export const CURATED_MODELS: CuratedModelItem[] = [
  {
    id: 'xero0000/Qwen4-35B-Alembic-v5',
    name: 'Qwen4-35B-Alembic-v5',
    kind: 'hf-model',
    url: 'https://huggingface.co/xero0000/Qwen4-35B-Alembic-v5',
    category: 'Alembic Series',
    downloads: 3285,
    likes: 1,
    sizeLabel: 'UD-IQ4_XS + 3.2 MB Loop',
    highlightMetric: '174.3 tok/s · 75% L2 fast_1',
    summary:
      'Flagship local PivotRL + 3.2 MB mHC-LoopMoE release with Dual PLE Cartridges. Runs 3x64K multi-agent synthesis at 150.6 tok/s on 26 GB VRAM.',
    tags: ['qwen4', 'moe', 'mhc-loop-moe', 'ple-cartridges'],
    featured: true,
  },
  {
    id: 'xero0000/Qwen4-35B-A3B-ESE-Mobile-GGUF',
    name: 'Qwen4-35B-A3B-ESE-Mobile-GGUF',
    kind: 'hf-model',
    url: 'https://huggingface.co/xero0000/Qwen4-35B-A3B-ESE-Mobile-GGUF',
    category: 'Mobile / Compressed GGUF',
    downloads: 806,
    likes: 0,
    sizeLabel: '9.46 GiB (ESE-JCD5)',
    highlightMetric: '17.48 tok/s S25 Ultra · 125.3 tok/s 3080',
    summary:
      '9.46 GiB ESE-JCD5 Trellis IQ1_KT quantization for Android flagships and 6-8 GB GPUs. Runs 120K context inside 5.95 GiB Peak RAM.',
    tags: ['trellis', 'ese-jcd5', 'android', '8gb-gpu'],
    featured: true,
  },
  {
    id: 'xero0000/Gemma-4-26B-A4B-It-ESE-Mobile-GGUF',
    name: 'Gemma-4-26B-A4B-It-ESE-Mobile-GGUF',
    kind: 'hf-model',
    url: 'https://huggingface.co/xero0000/Gemma-4-26B-A4B-It-ESE-Mobile-GGUF',
    category: 'Mobile / Compressed GGUF',
    downloads: 425,
    likes: 0,
    sizeLabel: '7.49 GiB (KT1-KS3-JCD5)',
    highlightMetric: '14.46 tok/s S25 Ultra · 12/12 pass',
    summary:
      'Pocket 7.49 GiB Trellis quant calibrated for Galaxy S25 Ultra UFS 4.0 FlashKV + SER (+71.6%) and 8 GB desktop cards.',
    tags: ['gemma4', 'trellis', 'android', 'flashkv'],
    featured: true,
  },
  {
    id: 'xero0000/NemoChonk-Nano-95B-A7B-Preview-ESE-GGUF',
    name: 'NemoChonk-Nano-95B-A7B-Preview-ESE-GGUF',
    kind: 'hf-model',
    url: 'https://huggingface.co/xero0000/NemoChonk-Nano-95B-A7B-Preview-ESE-GGUF',
    category: 'Mobile / Compressed GGUF',
    downloads: 6315,
    likes: 0,
    sizeLabel: '95B-A7B MoE GGUF',
    highlightMetric: '527.9 PP / 31.91 TG · 80.6% MTP',
    summary:
      '95B sparse MoE packaged for ESE Zipf prefill, Native GDP, NoPE DSA, and MTP speculation on 26 GB multi-GPU rigs.',
    tags: ['nemochonk', '95b-moe', 'mtp', 'gguf'],
  },
  {
    id: 'xero0000/Qwen3.8-27B-Palimpsest-GGUF',
    name: 'Qwen3.8-27B-Palimpsest-GGUF',
    kind: 'hf-model',
    url: 'https://huggingface.co/xero0000/Qwen3.8-27B-Palimpsest-GGUF',
    category: 'Palimpsest',
    downloads: 6661,
    likes: 5,
    sizeLabel: '27B Dense GGUF',
    highlightMetric: '98.09 tok/s SAM->MTP · 56.83 DFlash-2',
    summary:
      'Quantized GGUF suite of Qwen3.8-27B-Palimpsest tuned for long-form prose, tool use, and hybrid SAM->MTP / DFlash-2 speculation.',
    tags: ['qwen3.8', 'palimpsest', 'gguf', 'tool-use'],
  },
  {
    id: 'xero0000/Qwen3.8-27B-Palimpsest',
    name: 'Qwen3.8-27B-Palimpsest',
    kind: 'hf-model',
    url: 'https://huggingface.co/xero0000/Qwen3.8-27B-Palimpsest',
    category: 'Palimpsest',
    downloads: 74,
    likes: 3,
    sizeLabel: '27B BF16 Safetensors',
    highlightMetric: 'Full Safetensors Checkpoint',
    summary:
      'Full-precision base weights for Qwen3.8-27B-Palimpsest (image-text-to-text, creative writing, and structured tool calling).',
    tags: ['safetensors', 'qwen3.8', 'palimpsest', 'vlm'],
  },
  {
    id: 'xero0000/Qwen4-35B-Alembic-v4',
    name: 'Qwen4-35B-Alembic-v4',
    kind: 'hf-model',
    url: 'https://huggingface.co/xero0000/Qwen4-35B-Alembic-v4',
    category: 'Alembic Series',
    downloads: 6395,
    likes: 2,
    sizeLabel: '35B-A3B Safetensors & GGUF',
    highlightMetric: '60.0% KB 1e-4 · 80.8% Dyn Shapes',
    summary:
      'Fourth-generation local Alembic checkpoint preceding v5, pairing verifier-gated RPO-DPO with GPU kernel synthesis.',
    tags: ['alembic', 'qwen4', 'gguf', 'safetensors'],
  },
  {
    id: 'xero0000/Qwen4-35B-Alembic-v3',
    name: 'Qwen4-35B-Alembic-v3',
    kind: 'hf-model',
    url: 'https://huggingface.co/xero0000/Qwen4-35B-Alembic-v3',
    category: 'Alembic Series',
    downloads: 4992,
    likes: 0,
    sizeLabel: '35B-A3B Safetensors & GGUF',
    highlightMetric: '+8.0 pp 1-shot KernelBench L1+L2',
    summary:
      'Trained end-to-end on 26 GB consumer VRAM via ese-moe-trainer using Async REINFORCE-K and native F16 GGUF LoRA hot-export.',
    tags: ['alembic', 'qwen4', 'rlvr', 'gguf'],
  },
  {
    id: 'xero0000/Qwen4-35B-Alembic-v2',
    name: 'Qwen4-35B-Alembic-v2',
    kind: 'hf-model',
    url: 'https://huggingface.co/xero0000/Qwen4-35B-Alembic-v2',
    category: 'Alembic Series',
    downloads: 8281,
    likes: 3,
    sizeLabel: '35B-A3B Safetensors & GGUF',
    highlightMetric: '8.3K downloads',
    summary:
      'Second iteration of the local Alembic MoE lineage refining systems coding and kernel engineering.',
    tags: ['alembic', 'qwen4', 'moe'],
  },
  {
    id: 'xero0000/Qwen4-35B-Alembic-v1',
    name: 'Qwen4-35B-Alembic-v1',
    kind: 'hf-model',
    url: 'https://huggingface.co/xero0000/Qwen4-35B-Alembic-v1',
    category: 'Alembic Series',
    downloads: 8335,
    likes: 1,
    sizeLabel: '35B-A3B Safetensors & GGUF',
    highlightMetric: '8.3K downloads',
    summary:
      'Foundational local consumer-GPU MoE post-training release proving asymmetric frozen-expert streaming on 26 GB VRAM.',
    tags: ['alembic', 'qwen4', 'moe'],
  },
  {
    id: 'xero0000/qwen4-brisk',
    name: 'qwen4-brisk',
    kind: 'hf-model',
    url: 'https://huggingface.co/xero0000/qwen4-brisk',
    category: 'Alembic Series',
    downloads: 152,
    likes: 1,
    sizeLabel: 'LoRA + GGUF',
    highlightMetric: 'Low-Latency Coding Adapter',
    summary:
      'Compact Qwen4 coding LoRA adapter optimized for direct hot-loading inside ESE Studio and llama-server.',
    tags: ['qwen4', 'lora', 'code', 'gguf'],
  },
  {
    id: 'xero0000/Qwen3.6-35B-A3B-128E-Pruned-GGUF',
    name: 'Qwen3.6-35B-A3B-128E-Pruned-GGUF',
    kind: 'hf-model',
    url: 'https://huggingface.co/xero0000/Qwen3.6-35B-A3B-128E-Pruned-GGUF',
    category: 'Mobile / Compressed GGUF',
    downloads: 1520,
    likes: 3,
    sizeLabel: '128E Pruned MoE',
    highlightMetric: '50% Experts Pruned',
    summary:
      'Structurally pruned 128-expert Qwen3.6 MoE build slashing total storage and L2/L3 footprint for consumer GPUs.',
    tags: ['expert-pruning', 'qwen3.6', 'gguf'],
  },
  {
    id: 'xero0000/Qwen3.6-35B-A3B-vram13-GGUF',
    name: 'Qwen3.6-35B-A3B-vram13-GGUF',
    kind: 'hf-model',
    url: 'https://huggingface.co/xero0000/Qwen3.6-35B-A3B-vram13-GGUF',
    category: 'Mobile / Compressed GGUF',
    downloads: 463,
    likes: 2,
    sizeLabel: '~13 GiB VRAM Target',
    highlightMetric: 'Imatrix Mixed-Quant',
    summary:
      'Importance-matrix calibrated Qwen3.6-35B-A3B build tuned to keep hot working sets inside 12-16 GB VRAM budgets.',
    tags: ['imatrix', 'vram13', 'qwen3.6', 'gguf'],
  },
  {
    id: 'xero0000/Qwen3.6-27B-vram14-GGUF',
    name: 'Qwen3.6-27B-vram14-GGUF',
    kind: 'hf-model',
    url: 'https://huggingface.co/xero0000/Qwen3.6-27B-vram14-GGUF',
    category: 'Mobile / Compressed GGUF',
    downloads: 240,
    likes: 1,
    sizeLabel: '~14 GiB VRAM Target',
    highlightMetric: 'Imatrix + MTP',
    summary:
      'Imatrix mixed-precision GGUF of Qwen3.6-27B with preserved MTP head for fast speculative decode.',
    tags: ['imatrix', 'vram14', 'mtp', 'gguf'],
  },
  {
    id: 'xero00000/ese-moe-trainer',
    name: 'ese-moe-trainer',
    kind: 'github-repo',
    url: 'https://github.com/xero00000/ese-moe-trainer',
    category: 'Tools & Trainer',
    downloads: 0,
    likes: 0,
    stars: 0,
    sizeLabel: 'Apache-2.0 · Python / CUDA',
    highlightMetric: '3-GPU Consumer MoE RLVR & LoRA',
    summary:
      'Hardware-calibrated asymmetric multi-GPU double-buffered frozen-expert streaming trainer (SFT, RPO-DPO, Async REINFORCE-K) with native F16 GGUF LoRA hot-export into ESE.',
    tags: ['rlvr', 'lora', 'moe-trainer', 'open-source'],
    featured: true,
  },
  {
    id: 'xero00000/vane',
    name: 'Vane (.vane / vanec)',
    kind: 'github-repo',
    url: 'https://github.com/xero00000/vane',
    category: 'Tools & Trainer',
    downloads: 0,
    likes: 0,
    stars: 0,
    sizeLabel: 'Kernel & Graph DSL',
    highlightMetric: 'ESE C++ · CUDA · Triton · Lean 4',
    summary:
      'Halide-style schedule-separated GPU kernel DSL & compiler emitting ESE C++, Zero-TIM CUDA + Triton, MUSA, Metal, and AVX2 kernels with formal Lean 4 proofs.',
    tags: ['compiler', 'dsl', 'cuda', 'triton', 'lean4'],
    featured: true,
  },
  {
    id: 'xero00000/zerodrift-intrl',
    name: 'ZeroDrift-IntRL',
    kind: 'github-repo',
    url: 'https://github.com/xero00000/zerodrift-intrl',
    category: 'Tools & Trainer',
    downloads: 0,
    likes: 0,
    stars: 0,
    sizeLabel: 'Bit-Exact INT4 RL',
    highlightMetric: 'Step-0 KL == 0.000000',
    summary:
      'Bit-exact heterogeneous RLVR and zero-backprop sub-LSB evolutionary optimization via native s4.s4 Tensor Cores across Turing & Ampere consumer GPUs.',
    tags: ['int4-rl', 'tensor-cores', 'bit-exact'],
  },
];
