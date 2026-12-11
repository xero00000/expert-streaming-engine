# ESE Reference Benchmarks

All measurements below are actual runs on recorded hardware and quantizations. They are engineering evidence for the exact configurations listed, not universal promises for other GPUs or quants.

---

## 1. Current Flagship Benchmarks (v1.8.0)

> **New in `v1.8.0`:** **Heterogeneous Multi-GPU PCIe Bandwidth-Aware Layer Split & Cross-GPU P2P Overflow Pool** (`Gemma-4-26B Q8_0` `27 GiB`: **`6.98×` PP / `3.51×` TG** on `1,2` `40.78 -> 284.73 PP` / `19.82 -> 69.53 TG`, **`3.45×` PP / `1.54×` TG** on `0,2` `142.55 -> 491.25 PP` / `45.56 -> 70.05 TG`, **`3.94×` PP / `+12.2%` TG** on `0,1,2` `69.14 -> 272.09 PP` / `63.76 -> 71.55 TG`, with `100%` slow-GPU residency; `1.77×–3.61×` PP on constrained-cap `Qwen4-35B`), **Batched `io_uring` DeepSeek-V4.1 Engram Sidecar** (`128`-entry `COOP_TASKRUN` + `FIXED_FILE`, **`1.78×–3.12×`** faster cold-NVMe reads up to `165.7K rows/s`), and **Non-Blocking Background Server Prefix-Cache Saves** (**`1.51×–3.19×`** lower main-thread stall on real NVMe `O_DIRECT` + `io_uring`, `0.038–0.174 ms` in-flight dedup) — bundled together with the Windows MSVC `sqpoll_active` fix and all `v1.7.0` subsystems (`SAM` speculative decoding **`282.62 tok/s`** at 4K / **`175.19 tok/s`** at 60K, **`8.02×`** NVMe Sparse Top-K `SQPOLL`, auto-adaptive confidence-gated lookahead, and **`63.61 TFLOP/s`** hybrid Tensor-Core `TurboKV` prefill). See **[`v1.8.0` release notes](releases/v1.8.0.md)**, **[`v1.7.0` release notes](releases/v1.7.0.md)**, **[`v1.6.0` release notes](releases/v1.6.0.md)**, **[`v1.5.0` release notes](releases/v1.5.0.md)**, **[`v1.4.0` release notes](releases/v1.4.0.md)**, **[`v1.3.0` release notes](releases/v1.3.0.md)**, **[`v1.2.0` release notes](releases/v1.2.0.md)**, **[`v1.1.0` release notes](releases/v1.1.0.md)**, and **[`docs/paper/ese_paper.md`](paper/ese_paper.md)**.

### Reference Test Rig
- **CPU / RAM:** AMD Ryzen 9 5950X (16C/32T), 46 GiB DDR4
- **GPUs:** GPU 0: RTX 3060 Ti 8 GB (`sm_86`, PCIe x4, 2.8 GB/s) · GPU 1: RTX 2080 SUPER 8 GB (`sm_75`, PCIe x1, 0.75 GB/s) · GPU 2: RTX 3080 10 GB (`sm_86`, PCIe 4.0 x16, 23.4 GB/s)
- **Software:** Linux x86_64, CUDA 13.2, greedy decode (`-fa on --temp 0 --seed 42 --ignore-eos`)
- **Stock baseline:** Upstream `ik_llama.cpp` (`acb18b1da8`) compiled with identical CUDA flags on the same machine

### Single 10 GB RTX 3080 (`CUDA_VISIBLE_DEVICES=2`) — `Qwen4-35B-A3B` 4K → 1M Context

Model: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (`14 GiB` weights + `11.5 GiB` `io_uring`-streamed Engram table; 40 layers, 256 experts, top-8 active). Needle `EMERALD-9472-FALCON` placed at 50% prompt depth (up to **503,544 tokens deep** at 1M). For comparison, 3-GPU 26 GB All-VRAM runs 4K at **119.58 tok/s**. Rows 60K, 120K, 250K, and 1M match `-n 64` decode (`-n 128` at 4K; `v1.6.0` 509K uses `-n 256` as noted; `--expert-vram-cache-mib 8192`, `-ub 512`).

| Prompt Context (Allocated) | KV Type | Stock `ik_llama` `-cmoe` | ESE v1.0.0 (TG · PP / TTFT) | **ESE v1.6.0 (TG · PP / TTFT)** | Expanded Slots / Hit | FlashKV Red. | NIAH |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **4K** (`-c 4096`, `-n 128`) | `f16` | OOM (`-ngl 999`) | 109.92 / 113.9 steady | **113.71 TG · 988.47 PP** *(`1,946.72 PP` `-ub 2048`; `v1.5.0` peak `116.72 TG`)* | **5,703 / 97.7%** | Resident | — |
| **60K** (`59,368` / `-c 65536`) | `q4_0` | 40.39 tok/s (`f16`) | 91.21 TG · 999.14 PP (`f16`) | **103.05 TG · 1,180.66 tok/s PP** (`50.3 s`) | **5,690 / 93.1%** (`99.8%` KV) | 11,935× | **PASS** |
| **60K** (`59,368` / `-c 65536`, `-ub 1024`) | `q4_0` | — | 87.94 TG · 1,476.27 PP (`40.2 s`) | *(v1.0 `-ub 1024` reference)* | 5,159 / 90.9% | 15,491× | **PASS** |
| **120K** (`118,648` / `-c 131072`) | `q4_0` | 37.09 tok/s (`f16`) | 82.09 TG · 807.09 PP (`f16`) | **101.79 TG · 1,170.99 tok/s PP** (`101.3 s`) | **5,600 / 92.5%** (`99.7%` KV) | 18,044× | **PASS** |
| **250K** (`254,488` / `-c 262144`) | `q4_0` | OOM (`f16`) | 66.72 TG · 682.22 PP (`6.2 min`) | **88.58 TG · 1,126.50 tok/s PP** (`3.77 min`) | **5,450 / 91.7%** (`99.6%` KV) | 31,028× | **PASS** |
| **509K** (`508,888` / `-c 524288`, `-ub 512`) | `q4_0` | 27.75 tok/s | 44.53 TG · 407.96 PP (`20.8 min`) | **85.22 TG (`-n 256`)\* · 1,011.00–1,018.30 tok/s PP** (`8.33–8.39 min`) | **5,165 / 92.9%** (`99.8%` KV) | **110,979×** | **PASS** |
| **1M** (`1,007,088` / `-c 1048576`, `-ub 512`) | `q4_0` | OOM (`q4_0`) | 26.16 TG · 182.88 PP (`91.8 min`) | **61.49 TG · 831.81 tok/s PP** (`20.18 min`) | **4,579 / 88.6%** (`99.4%` KV) | 86,021× | **PASS** |

*\*509K `v1.6.0` TG (`85.22 tok/s`, `~103.5 tok/s` steady-state on tokens 65–256) was measured at `-n 256`; a short `-n 64` run recorded `1,018.30 PP` / `55.67 TG` due to a one-time cold-miss + graph-capture ramp in the 64-token window (`v1.4.0` `-n 64` reference: `76.38 TG` / `1,016.47 PP`).*

### High-Precision `Q8_0` (`56 GiB`) & Unquantized `BF16` (`106 GiB`) on Single 10 GB RTX 3080 (`v1.5.0`)

| Quant & Mode (`Qwen4-35B-A3B`, `q4_0` KV) | Pinned RAM | Context | PP (`tok/s`) | TG (`tok/s`) | Slots / Hit | Notes |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| `Q8_0` CPU MoE (`-ot exps=CPU`, `-ub 512`, `-n 64`) | `32.4 GiB` | 4K (`3,370` tok) | `448.93` | `20.97` | — | 16C/32T CPU baseline |
| `Q8_0` ESE UVA-pinned (`-ub 1024`, `-n 128`) | `32.4 GiB` | 4K (`3,370` tok) | **`542.34`** | **`47.35`** | `1,728` (`76.7%`) | `1.21×` PP · `2.26×` TG vs CPU MoE |
| `Q8_0` ESE Auto-Safe Bounce (Warm RAM, `-ub 1024`, **0 flags**) | **`51.0 MiB`** | 4K (`3,370` tok) | **`352.25`** | **`22.94`** | **`1,864`** (`76.4%`) | `650×` less pinned RAM, `1.09×` CPU MoE |
| `Q8_0` ESE UVA-pinned + FlashKV Sparse (`-ub 512`, `-n 64`) | `32.4 GiB` | **60K** (`59,368` tok) | **`388.80`** | **`40.51`** | `1,715` (`68.9%`) | **100% NIAH PASS**, `14,899×` KV red. |
| `BF16` (`106 GiB`) Auto-Safe Bounce (Cold 4 TB HDD, **0 flags**) | **`96.0 MiB`** | Short (`33` tok) | `0.07` | `0.25` | `592` (`53.3%`) | HDD-bound over-RAM proof; `3.12×` less prefill I/O |

### 32K RULER Long-Context Quality Validation (`Qwen4-35B-A3B`, Single RTX 3080)

| Configuration (`-c 32768`, `~27.3K` tokens) | `MK-NIAH` | `MQ-NIAH` | `VT-4hop` | `AGG-Freq` | Overall Score | Avg PP | `MQ-NIAH` TG |
| --- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| **Dense VRAM `f16` KV** | PASS (`1/1`) | PASS (`4/4`) | PASS (`1/1`) | PASS (`1/1`) | **100.0% (`7/7`)** | 1,027.0 tok/s | 63.6 tok/s |
| **Dense VRAM `q4_0` KV** | PASS (`1/1`) | PASS (`4/4`) | PASS (`1/1`) | PASS (`1/1`) | **100.0% (`7/7`)** | 1,067.3 tok/s | 70.8 tok/s |
| **ESE FlashKV Phase 6B Sparse `f16`** | PASS (`1/1`) | PASS (`4/4`) | PASS (`1/1`) | PASS (`1/1`) | **100.0% (`7/7`)** | 1,065.1 tok/s | **90.1 tok/s** |
| **ESE FlashKV Phase 6B Sparse `q4_0`** | PASS (`1/1`) | PASS (`4/4`) | PASS (`1/1`) | PASS (`1/1`) | **100.0% (`7/7`)** | 1,078.9 tok/s | **84.3 tok/s** |

### Single 10 GB RTX 3080 — `Gemma-4-26B`, `SAM` Speculative, NVMe Sparse & Lookahead (v0.9.0–v1.7.0)

| Workload | Config | Result | Notes |
| --- | --- | ---: | --- |
| `Qwen4-35B-A3B IQ3_XXS` `SAM` Spec (`4K`, `v1.7.0`) | `--spec-type sam:n_max=6,n_min=2 --spec-ckpt-mode per-step` | **282.62 tok/s** | `2.49×` non-spec (`+25.5%` vs `ngram-mod`), `85%` accept, `0.63 ms` SAM, bit-exact |
| `Qwen4-35B-A3B IQ3_XXS` `SAM` + FlashKV (`60K`, `v1.7.0`) | `--flash-kv-sparse` + `--spec-type sam` + `per-step` | **175.19 tok/s** | `1.70×` vs `v1.6.0` · **`4.34×`** vs stock `ik_llama`, `87%` accept, `99.5%` KV, `0` restores, **NIAH PASS** |
| `Qwen4-35B-A3B IQ3_XXS` `SAM` + FlashKV (`120K`, `v1.7.0`) | Same (low-repetition prose) | **108.08 tok/s TG / 1,177.92 PP** | `+16.5%` vs matched non-spec · **`3.04×`** vs stock, `99.7%` KV (`21,617×` red.), **NIAH PASS** |
| `Qwen4-35B-A3B IQ3_XXS` **100% NVMe Sparse** (`60K`, `v1.7.0`) | `--flash-kv-dir ... --flash-kv-host-mib 1 --flash-kv-sparse` (`SQPOLL=1`) | **43.65 tok/s TG / 1,173.93 PP** | **`8.02×`** vs dense NVMe (`5.44`); beats stock RAM/VRAM (`40.39`) from SSD, `26.7 MiB` page cache (`95.3%` hit), **NIAH PASS** |
| `Gemma-4-26B-A4B IQ4_XS` **100% NVMe Sparse** (`60K`, `v1.7.0`) | 25 SWA + 5 sparse full-attn all on SSD (`SQPOLL=1`) | **21.80 tok/s TG / 1,051.24 PP** | **`5.11×`** vs dense NVMe (`4.27`), `92.7%` page hit, `13.75×` KV VRAM red., **NIAH PASS** |
| `Gemma-4-26B-A4B IQ4_XS` Auto Lookahead (`1500 MiB`, `v1.7.0`) | Constrained `~11%` coverage, zero-env `auto` (`conf=0.25`) | **63.91 tok/s** (`+7.6%` vs `59.41`) | `86.1%` prec, `-29%` spec DMA, `zero_stall 68.1% -> 76.5%`; auto-OFF at `8000 MiB` (`117.18 tok/s`) |
| `Gemma-4-26B-A4B IQ4_XS` (`4K`) | `f16` KV, `--expert-vram-cache-mib 9000` | **96.60 tok/s** (`100.2` steady) | `+1,090.7 MiB` reclaimed (`1,323 → 1,678` slots, `90.9%` hit) |
| `Gemma-4-26B-A4B IQ4_XS` (`120K`, `-n 64`) | `120,931` tok, `f16` KV, `--swa-compress --flash-kv-sparse` | **76.80 tok/s** (`82.9` steady) | `+1,416.3 MiB` reclaimed (`1,322 → 1,783` slots, `89.9%` hit, **NIAH PASS**) |
| `Gemma-4-26B-A4B IQ4_XS` (`120K`, `-n 64`, Lookahead) | Same + `ESE_EXPERT_GPU_LOOKAHEAD=1` (`K=8, MAX=1`) | **82.05 tok/s** (`779.51` PP) | **`94.7%` zero-stall hit** (`90.5%` raw, `1,854` slots, **NIAH PASS**) |
| `Gemma-4-26B-A4B IQ4_XS` (`120K`, `-n 64`, `v1.6.0`) | `120,931` tok, `f16` KV, `--swa-compress --flash-kv-sparse` | **83.86 tok/s TG / 853.83 tok/s PP** | `+1,626.0 MiB` VMM reclaim (`1,469 → 2,006` slots, `90.8%` hit, `99.9%` KV, natural EOS at 57 tok, **NIAH PASS**) |
| `Gemma-4-26B-A4B IQ4_XS` (`120K`, `-n 256`) | `120,931` tok, `f16` KV, `--swa-compress --flash-kv-sparse` | **88.24 tok/s TG / 787.77 PP** | `1,329 → 1,864` slots (`92.1%` hit), `99.9%` FlashKV hit, **NIAH PASS** |
| `Qwen4-35B-A3B` Speculative (`4K`, v0.8.0) | `--spec-type ngram-mod:n_max=6,n_min=2,ngram_size_n=4` | **225.15 tok/s** (`4.44 ms/tok`) | Multi-token GPU expert cache inside CUDA Graphs (`90.9%` hit) |
| `Gemma-4-26B-A4B Q8_0` (`26.4 GiB`, v0.8.0) | Double-buffered GPU-streamed prefill | **646.94 tok/s PP** (`21.24 GB/s`) | `1.63×` CPU MoE prefill |

### Heterogeneous Multi-GPU PCIe Bandwidth-Aware Expert Streaming (`v1.8.0`, `Gemma-4-26B Q8_0` `~27 GiB`)

Uncapped full-VRAM `--expert-vram-cache-mib 9000` (`-c 8192 -n 64 -ngl 99 -cmoe -fa 1 -ctk q4_0 -ctv q4_0`):

| Multi-GPU Configuration | Blind VRAM Split (`OFF`) | **ESE `v1.8.0` Heterogeneous Split (`ON`)** | PP Speedup | TG Speedup | Slow-GPU Residency |
| --- | --- | --- | ---: | ---: | --- |
| **3-GPU `0,1,2`** (`2.84 + 0.75 + 21.36 GB/s`) | `69.14 PP` · `63.76 TG` | **`272.09 PP` · `71.55 TG`** | **`3.94×`** | **`+12.2%`** | `6/6` + `6/6` (`0` slow misses) |
| **2-GPU `0,2`** (`2.83 + 21.59 GB/s`) | `142.55 PP` · `45.56 TG` | **`491.25 PP` · `70.05 TG`** | **`3.45×`** | **`1.54×` (`+53.8%`)** | `6/6` + auto lookahead (`75.3%` prec) |
| **2-GPU `1,2`** (`0.75 + 21.36 GB/s`) | `40.78 PP` · `19.82 TG` | **`284.73 PP` · `69.53 TG`** | **`6.98×`** | **`3.51×` (`+250.8%`)** | `6/6` + auto lookahead (`69.2%` prec) |

### Multi-GPU Head-to-Head — FlashKV Phase 6 Sparse vs All-VRAM vs Host-KV (`-nkvo`) vs Stock `ik_llama.cpp`

| Model & Prompt Context | Stock `ik_llama` All-VRAM | Stock / ESE `-nkvo` | ESE All-VRAM | **ESE Phase 6 Sparse** | Speedup | NIAH |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Gemma-4-26B IQ4_XS** · **20K** (`f16`) | 91.66 tok/s (`7,040 MiB`) | — | 101.68 tok/s (`940 MiB`\*) | **105.39 tok/s** (`804 MiB`\*) | **+15.0% vs stock** | **PASS** |
| **Gemma-4-26B IQ4_XS** · **60K** (`f16`) | OOM (`14,080 MiB`) | 0.14 / 1.13 tok/s | 81.56 tok/s (`1,580 MiB`\*) | **108.25 tok/s** (`1,228 MiB`\*) | **+32.7% vs VRAM · 773× vs `-nkvo`** | **PASS** |
| **Gemma-4-26B IQ4_XS** · **120K** (`f16`) | OOM (`28,160 MiB`) | TIMEOUT (>900s) | 58.30 tok/s (`2,860 MiB`\*) | **96.27 tok/s** (`2,076 MiB`\*) | **+65.1% vs VRAM** | **PASS** |
| **Gemma-4-26B IQ4_XS** · **200K** (`f16`) | OOM (`56,320 MiB`) | — | OOM (`5,420 MiB`\*) | **87.94 tok/s** (`3,772 MiB`\*, `99.8%` hit) | **Runs where VRAM OOMs** | **PASS** |
| **Qwen3.8-27B Q4_K_M** · **60K** (`f16`) | 22.11 tok/s (`4,246 MiB`) | — | 22.41 tok/s (`4,246 MiB`) | **25.89 tok/s** (`1,430 MiB`, `99.8%` hit) | **+17.1% vs stock** | **PASS** |
| **Qwen3.8-27B Q4_K_M** · **120K** (`f16`) | OOM (`8,342 MiB`; `q4_0`: 16.37) | TIMEOUT (>900s) | OOM (`q4_0`: 16.61) | **24.51 tok/s** (`2,454 MiB` full `f16`) | **+49.7% vs stock `q4_0`** | **PASS** |
| **Qwen4-35B IQ3_XXS** · **60K** (`f16`) | — | — | 48.14 tok/s (`1,503 MiB`) | **103.84 tok/s** (`607 MiB`, `99.8%` hit) | **2.16× vs VRAM** | **PASS** |
| **Qwen4-35B IQ3_XXS** · **250K** (`f16`) | — | — | 16.27 tok/s (`5,823 MiB`) | **65.53 tok/s** (`1,999 MiB`, `99.6%` hit) | **4.03× vs VRAM** | **PASS** |

*\*Gemma-4 ESE rows include `--swa-compress`. FlashKV 3-tier `io_uring O_DIRECT` NVMe prefix cache (`--flash-kv-dir`) restores warm prompts at up to **1,680 MiB/s** (**8.7×–49.4× faster TTFT**, 100% bit-exact).*

Full per-release logs and isolated microbenchmarks are in [the Technical Paper](paper/ese_paper.md), [v1.8.0](releases/v1.8.0.md), [v1.7.0](releases/v1.7.0.md), [v1.6.0](releases/v1.6.0.md), [v1.5.0](releases/v1.5.0.md), [v1.4.0](releases/v1.4.0.md), [v1.3.0](releases/v1.3.0.md), [v1.2.0](releases/v1.2.0.md), [v1.1.0](releases/v1.1.0.md), [v1.0.0](releases/v1.0.0.md), [v0.9.0](releases/v0.9.0.md), [v0.8.0](releases/v0.8.0.md), [v0.7.0](releases/v0.7.0.md), [v0.6.0](releases/v0.6.0.md), and [v0.5.0](releases/v0.5.0.md).

---

## 2. Historical Engineering Records (v0.1.0 – v0.2.x)

Retained as reproducible historical baselines for the initial consolidation and disk-streaming milestones.

### Qwen3.6 35B-A3B MoE (v0.1.0, 3-GPU Resident)
- Model: `Qwen3.6-35B-A3B` mixed-Q2K imatrix GGUF (16.93 GiB, SHA-256 `9b9bdc97b9a4c84dfbd92a9dca78a2905f9181bbb49e0e2d4d1f26b30ff9438c`), 3-GPU split `31/31/38`, `q8_0` KV, 5 repetitions.
- Median results: **1,612.46 tok/s** (512 PP), **1,583.32 tok/s** (2,048 PP), **116.59 tok/s** (128 TG).

### Qwen3.5 27B Dense Q4_K_M (v0.1.0, 3-GPU Resident)
- Model: `Qwen3.5-27B Q4_K_M` (15.40 GiB, SHA-256 `3445102e9cde5d562508642c100a2f5ac3368a5a3f748442811d7a95daee3bec`), 3-GPU split `31/31/38`, `q8_0` KV, 5 repetitions.
- Median results: **672.64 tok/s** (512 PP), **666.75 tok/s** (2,048 PP), **26.74 tok/s** (128 TG).

### GPT-OSS 120B F16 (61 GiB Disk-Backed MoE Streaming)
- Hardware: Dual Ampere (8 GB + 10 GB), Ryzen 9 5950X, 46 GiB DDR4, NVMe; 30 deferred CPU MoE + 6 GPU-resident MoE layers, `GGML_CUDA_NO_PINNED=1`, 64K `q8_0` KV.
- Results: **139–141 tok/s** warm prefill (4.7K–22K), **11.5 tok/s** short-context decode, **8.9 tok/s** at 22K filled context, **13–16 s** deferred-mmap startup, 27K needle retrieval PASS.

### Kimi Linear 48B-A3B MXFP4_MOE (25.3 GiB Hybrid KDA/MLA Sidecar Streaming)
- Model: `Kimi-Linear-48B-A3B-Instruct.MXFP4_MOE.gguf` (SHA-256 `3c3a000f566e68dfccd7925e49cf16602be830b72aecf844c15b6ae840e72a04`), dual Ampere `4,22` split, 2 GiB expert VRAM cache/device, `-c 65536`.
- Results: **9.29 tok/s** deterministic 32-token decode (`0` forced fallbacks, CPU/CUDA KDA parity within `4.47e-08`).

---

## 3. Benchmark Acceptance Checklist

New performance claims should record:
- exact commit and clean/dirty state;
- exact model quant and shard layout;
- CPU, RAM, GPU(s), VRAM, driver, and PCIe link width;
- full command and environment variables;
- matched KV precision and decode length (`-n`) against every baseline;
- separate prompt processing (`PP tok/s` + exact wall-clock TTFT) and decode (`TG tok/s`);
- quality / retrieval validation (NIAH, RULER, perplexity, or bit-exact parity);
- separate raw cache hit rate vs speculative prefetch hit rate when lookahead is active;
- explicit OOM / timeout failures where baselines cannot run.
