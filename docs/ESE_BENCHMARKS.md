# ESE Reference Benchmarks

All measurements below are actual runs on recorded hardware and quantizations. They are engineering evidence for the exact configurations listed, not universal promises for other GPUs or quants.

---

## 1. Current Flagship Benchmarks (v2.3.0)

> **New in `v2.3.0`:**
> - **`.ese-expert-store` Contiguous 4 KiB Slot-Packed NVMe Cache & Matrix-Granularity Pipelining (`--expert-store-dir`):** Packs every expert's `up+gate+down` matrices contiguously at 4 KiB alignment across all 5 `O_DIRECT` read sites (`test_expert_store_slot_packed`: `dio_reads=12`, **`3.0×` fewer NVMe IOPS** vs 36 scattered, **`max_abs_diff = 0.0`**), overlaps `GATE+UP` compute with `DOWN` DMA (`ESE_EXPERT_MATRIX_PIPELINE`), and adds opt-in Policy-D tail-miss capping (`ESE_EXPERT_POLICY_D_MAX_MISSES`) + `1.15×` boundary-layer criticality.
> - **Micro-Pass Overflow Speculative Verify, DSpark Fixed-Window Graph, `rs_replay` & Expert-Aware Tree Pruner:** Eliminates the `n_tokens * k_used <= n_slots` cliff inside 1 unbroken CUDA Graph (`test_micro_pass_overflow_decode`: `Q4_0, n_tok=6, n_slots=8`, 3 micro-passes, **`max_abs_diff = 0.0`**), pre-allocates DSpark's `propose_cache` once at `sliding_window` capacity, and adds `ESE_SPEC_RS_REPLAY=1` compact recurrent checkpointing.
> - **Keyed Breakable CUDA Graphs, `FutureRelay`, Narrow `mmq-few-id`, `float4` MoE Finalize & Mapped Host PCIe AllReduce:** Partitions `SPLIT_MODE_GRAPH` around `GGML_OP_REDUCE` (`ESE_CUDA_BREAKABLE_GRAPHS=1`), pins async argmax D2H (`FutureRelay`), engages `8/16/24/32` narrow MMA tiles (`avg <= 16.0`), vectorizes `mul_multi_add_f32` to 128-bit `float4` 2D grids, caps split-KV at `0.85×` wave balance, and adds 1-roundtrip mapped pinned-host AllReduce for non-P2P consumer multi-GPU rigs (`341.03 tok/s`, `2/2` executable CUDA graphs/GPU, 256/256 byte-exact on 2-GPU `-sm graph -ts 1,1`).
> - **Asymmetric `DK ≠ DV` `TurboKV 3.0`, Split-Tier K-in-RAM/V-on-NVMe, ARC FlashKV, 3-Stream Full-Duplex KV, CacheBlend & Offline DWQ:** Adds native asymmetric `DK ≠ DV` rotated-space FlashAttention + SM-aware splits, `--flash-kv-split-tier` (100% RAM K hit / NVMe V-only, bit-exact in `test-flash-kv-stream`), ARC (`T1/T2/B1/B2`) + `ESE_FLASH_KV_LAZY_OFFLOAD=1`, 3-stream full-duplex `H2D(L+1) || Compute(L) || D2H(L-1)`, base-2 LSE Cascade Merge, single-kernel Delta Re-RoPE, role-tiered Radix + `--cache-blend` + `ESE_RAGGED_PREFILL_DECODE=1`, and offline `tools/ese_dwq_calibrate.py` (`33.2%` weighted-MSE reduction).
>
> **Carried from `v2.2.0`:**
> - **2-Pass Hit/Miss Overlapped MoE Execution inside 1 Unbroken CUDA Graph (`ESE_EXPERT_GPU_TWO_PASS=1`):** Splits active routes into Pass-1 L1 hits (`compute_stream`) and Pass-2 L1 misses (`-2` hit-preserve sentinel after `aux_stream` completes DMA) across quantized batched MMVQ and vectorized `BF16`/`F16` (`n_tokens = 1..8`). Lifts RTX 3080 `Gemma-4-26B IQ4_XS` (`3,000 MiB` fixed cache) speculative verify (`--spec-type suffix:n_max=6`) **`+6.6%` (`78.24 -> 83.39 tok/s`)** and plain decode **`+0.8%` (`89.47 -> 90.17 tok/s`)** with **256/256 byte-exact parity** (`max_abs_diff = 0.0` in CUDA tests).
> - **Multi-Token Batched Zero-Repack Hybrid GPU+CPU (`n_tokens = 1..8`) & Batched 3-Tier Verify:** Deduplicates unique cold experts across speculative/batch tokens onto 8 AVX2+FMA+F16C threads (`iqk_mul_mat`) inside 1 CUDA Graph and unlocks `w_down_s` models (`Gemma-4`). On RTX 3060 Ti (`2.85 GB/s` PCIe x4), lifts `Gemma-4-26B IQ4_XS` + `suffix:6` **`+19.5%` (`15.02 -> 17.95 tok/s`, `5,059` unique exps / `5,290` routes CPU, `15.54 GiB` PCIe saved, 256/256 byte-exact, 1 CUDA graph)**.
> - **Cross-Layer Online Predictive NVMe-to-L2 Prefetch (`L -> L+1`):** Zero-VRAM `< 256 KiB` 4-way Space-Saving predictor issuing non-blocking `io_uring O_DIRECT` reads for layer `L+1` right after releasing GPU layer `L`. Lifts `56 GiB Qwen4-35B Q8_0` 3-tier `4 GiB` L2 decode **`+8.8%` (`2.62 -> 2.85 tok/s`)** in `7.16–7.17 GiB` Peak RSS with **`37.0%–58.0%`** real `L->L+1` NVMe->L2 hit accuracy (`75.0%` in unit test, `max_abs_diff = 0.0`).
> - **Heterogeneous Multi-GPU PCIe-Topology-Aware `--auto-vram` & Telemetry:** Fast-GPU 100%-Residency Rebalance Pass + PCIe-H2D-sorted P2P donor ordering + x1/x4→x16 anti-regression guardrail lifts 3-GPU (`3060 Ti x4 + 2080S x1 + 3080 x16`) `Gemma-4-26B IQ4_XS` prefill **`+86.8%` (`34.68 -> 64.77 tok/s`)** and decode **`+6.9%` (`106.57 -> 113.92 tok/s`)** while dropping pinned RAM from **`7.30 GiB -> 0.00 GiB`** (30/30 layers 100%-resident).
>
> **Carried from `v2.1.0`:**
> - **Zero-SM-Occupancy Graphed 3-Tier Expert Engine (`cuStreamWaitValue32_v2` + `io_uring SINGLE_ISSUER|DEFER_TASKRUN|READ_FIXED`):** Brings whole-model CUDA Graphs (`0 -> 1` executable graph) to 3-tier Over-RAM NVMe streaming. Lifts `Qwen4-35B` 120K `6 GiB` L2 `turbo3_tcq` 16 GB PC decode **`+42.8%` (`39.50 -> 56.40 tok/s`)** and prefill **`+10.8%` (`824.65 -> 913.46 tok/s`)** in **`9.84 GiB` Peak RSS** (**100% NIAH PASS**), and lifts 4K `4 GiB` L2 3-tier decode **`+11.5%` (`48.37 -> 53.93 tok/s`, `7.11 GiB` RSS, bit-exact)**. Huge `> 2 MiB` experts (`56 GiB Q8_0`) auto-select full-duplex DMA (`7.19 GiB` RSS, bit-exact).
> - **Zero-Repack Hybrid GPU+CPU Miss-Compute (`ESE_EXPERT_HYBRID_CPU=auto`):** Auto-activates on slow `< 8 GB/s` PCIe GPUs (RTX 3060 Ti x4 `2.87 GB/s`), lifting `Qwen4-35B` 2-tier UVA **`+19.6%` (`50.30 -> 60.15 tok/s`, hit `92.9% -> 97.3%`, `5.66 GiB` PCIe saved)** and 3-tier `O_DIRECT` **`+17.8%` (`26.86 -> 31.64 tok/s`, L2 hits `12.5% -> 46.4%`, `5.61 GiB` PCIe saved, `7.10 GiB` RSS)** inside 1 CUDA Graph with zero weight repacking.
> - **N-GPU Dynamic Peer VRAM Directory, TurboKV 3.0 & Consumer CUDA Kernels:** Lifts 3-GPU `Gemma-4-26B` 60K `--auto-vram` prefill **`+10.0%` (`984.34 -> 1,082.24 tok/s`, `99.0%` L1 hit, `14.16 GiB` RSS, NIAH PASS)**; adds zero-sync persistent WMMA BF16/F16 grouped MoE prefill (`max_abs_diff = 0.0`), warp-shuffle FWHT + boundary-layer `Q8_0` protection in TurboKV 3.0, SWAR 4-bit CMS L2 admission, chunk-hashed Radix CoW (`44.6 ms` med ITL under 8K prefill bomb), and fixes `--swa-compress` graph reuse.
>
> **Carried from `v2.0.0`:**
> - **True 3-Tier Expert Hierarchy (`--expert-l2-ram-mib`) & 16 GB RAM PC Low-Memory Diet:** Runs `56 GiB Qwen4-35B Q8_0` in **`3.15 GiB` Peak Host RSS** (`17.8×` < file, L2 off) or **`10.21 GiB`** (`6 GiB` L2, `-30.1%` disk I/O), and cuts cold SATA I/O **`2.88×`** (`+26.4%` TG) in Auto 3-Tier (`65.2%` L2 hit). Runs `25.5 GiB Qwen4-35B` @ 120K `turbo3_tcq` in **`7.87 GiB` (`4 GiB` L2)**, **`9.84 GiB` (`6 GiB` L2, `913.46 PP / 56.40 TG` in `v2.1.0`)**, or **`14.55–15.07 GiB` (`968.49 PP / 93.92 TG`, `68.05 tok/s` over 1.1K stream)** — all **100% NIAH PASS** on a single 10 GB RTX 3080.
> - **Live Zero-Copy Radix CoW Prefix Sharing & Interleaved Chunked Prefill (`-np 4`):** On `Gemma-4-26B`, `--radix-prefix-sharing` cuts an 8K simultaneous cold burst **`3.74×`** (`35.94 s -> 9.62 s`), lowers avg TTFT **`2.47×`** (`18,517 -> 7,498 ms`), and shrinks KV **`3.86×`** (`32,457 -> 8,403` cells, `1.42 GiB` saved zero-copy, `23,880` tok skipped); `--chunked-prefill-tokens 256` cuts worst-case decode freeze under an 8K prefill bomb **`4.34×`** (`2,594.0 -> 598.3 ms` max ITL; `44.6 ms` median ITL in `v2.1.0`).
> - **Elastic Unified CUDA VMM (`--auto-vram`) & TurboKV at 1M Context:** Single-flag `--auto-vram` reaches **`128.49 tok/s` (`4.84×` vs Stock `-cmoe` `26.53`, `13.25 GiB` RSS)** on single-GPU `Gemma-4-26B` 4K, **`651.68 PP / 65.36 TG` (`13.88 GiB` RSS)** on `Qwen4-35B` 60K, and **`1,082.24 PP / 101.88–108.75 TG` (`14.16 GiB` RSS, `99.0%` L1)** on multi-GPU `Gemma-4` 60K. `TurboKV` (`turbo3_tcq`) reaches **1M (`1,044,368` tokens) at `719.74 PP / 53.65 TG` in `4.06 GiB` KV (`4.92×` < `f16`, 100% NIAH PASS)**.
> - **Universal Speculative 2.0 (`DFlash2`, `SAM -> MTP`, Workspace `SAM`) & Day-1 `Qwen4-Air`:** `DFlash2` hits **`2.00×`** (`Qwen3.8-27B` `28.42 -> 56.83`) and **`1.90×`** (`OrcaCyber-Nano` `30.72 -> 58.27`, `100%` parity); `Qwen4-35B` `per-step SAM -> MTP` hits **`149.85 tok/s` (`+19.8%`)** on prose; `-np 4` Workspace-Prewarmed Shared `SAM` (`--spec-sam-corpus`, `1.04M` tok indexed in `798 ms`) boosts `Qwen4-35B` **`+68%` per-slot (`36.2 -> 61.4 tok/s`, `98.6%` accept)** and `Gemma-4-26B` up to **`85.1 tok/s`/slot**.
>
> See **[`v2.3.0` release notes](releases/v2.3.0.md)**, **[`v2.2.0` release notes](releases/v2.2.0.md)**, **[`v2.1.0` release notes](releases/v2.1.0.md)**, **[`v2.0.0` release notes](releases/v2.0.0.md)**, and **[`docs/paper/ese_paper.md`](paper/ese_paper.md)** for full details.

### Reference Test Rig
- **CPU / RAM:** AMD Ryzen 9 5950X (16C/32T), 46 GiB DDR4
- **GPUs:** GPU 0: RTX 3060 Ti 8 GB (`sm_86`, PCIe x4, 2.8 GB/s) · GPU 1: RTX 2080 SUPER 8 GB (`sm_75`, PCIe x1, 0.75 GB/s) · GPU 2: RTX 3080 10 GB (`sm_86`, PCIe 4.0 x16, 23.4 GB/s)
- **Software:** Linux x86_64, CUDA 13.2, greedy decode (`-fa on --temp 0 --seed 42 --ignore-eos`)
- **Stock baseline:** Upstream `ik_llama.cpp` (`acb18b1da8`) compiled with identical CUDA flags on the same machine

### Single 10 GB RTX 3080 (`CUDA_VISIBLE_DEVICES=2`) — `Qwen4-35B-A3B` 4K → 1M Context

Model: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (`14 GiB` weights + `11.5 GiB` `io_uring`-streamed Engram table; 40 layers, 256 experts, top-8 active). Needle `EMERALD-9472-FALCON` placed at 50% prompt depth (up to **503,544 tokens deep** at 1M). For comparison, 3-GPU 26 GB All-VRAM runs 4K at **119.58 tok/s**. Rows 60K, 120K, 250K, and 1M match `-n 64` decode (`-n 64/128` at 4K; 509K uses `-n 256` as noted; `--expert-vram-cache-mib 8192`, `-ub 512`).

| Prompt Context (Allocated) | KV Type | Stock `ik_llama` `-cmoe` | ESE v1.0.0 (TG · PP / TTFT) | **ESE v1.9.0 (TG · PP / TTFT)** | Expanded Slots / Hit | FlashKV Red. | NIAH |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **4K** (`-c 4096–8192`, Resident Pool) | `q4_0` / `f16` | OOM (`-ngl 999`) | 109.92 / 113.9 steady | **115.39 TG · 793.69–988.47 PP** *(`116.72 TG` VRAM peak; `282.62 TG` w/ `SAM`)* | **5,732 / 97.7%** (`100%` KV) | Resident Pool | — |
| **60K** (`59,368` / `-c 65536`) | `q4_0` | 40.39 tok/s (`f16`) | 91.21 TG · 999.14 PP (`f16`) | **103.05 TG · 1,180.66 tok/s PP** (`50.3 s`) | **5,690 / 93.1%** (`99.8%` KV) | 11,935× | **PASS** |
| **120K** (`118,648` / `-c 131072`) | `q4_0` | 37.09 tok/s (`f16`) | 82.09 TG · 807.09 PP (`f16`) | **101.79 TG · 1,170.99 tok/s PP** (`101.3 s`) | **5,600 / 92.5%** (`99.7%` KV) | 18,044× | **PASS** |
| **250K** (`254,488` / `-c 262144`) | `q4_0` | OOM (`f16`) | 66.72 TG · 682.22 PP (`6.2 min`) | **88.58 TG · 1,126.50 tok/s PP** (`3.77 min`) | **5,450 / 91.7%** (`99.6%` KV) | 31,028× | **PASS** |
| **509K** (`508,888` / `-c 524288`, `-ub 512`) | `q4_0` | 27.75 tok/s | 44.53 TG · 407.96 PP (`20.8 min`) | **85.22 TG (`-n 256`)\* · 1,011.00–1,018.30 tok/s PP** (`8.33–8.39 min`) | **5,165 / 92.9%** (`99.8%` KV) | **110,979×** | **PASS** |
| **1M (`q4_0`)** (`1,007,088` / `-c 1048576`, `-ub 512`) | `q4_0` | OOM (`q4_0`) | 26.16 TG · 182.88 PP (`91.8 min`) | **61.49 TG · 831.81 tok/s PP** (`20.18 min`) | **4,579 / 88.6%** (`99.4%` KV) | 86,021× | **PASS** |
| **1M (`TurboKV 2.0`)** (`1,044,368` / `-c 1048576`, `-ub 512`) | **`turbo3_tcq`** | OOM | *(N/A)* | **53.65 TG** (`+11.4%` vs `v1.9` `q4_0`) · **719.74 PP** | **`4.06 GiB` KV** (`8.31 GiB` VRAM, `19.39 GiB` RSS) | `4.92×` KV | **PASS** |

*\*509K TG (`85.22 tok/s`, `~103.5 tok/s` steady-state on tokens 65–256) was measured at `-n 256`; a short `-n 64` run recorded `1,018.30 PP` / `55.67 TG` due to a one-time cold-miss + graph-capture ramp in the 64-token window (`v1.4.0` `-n 64` reference: `76.38 TG` / `1,016.47 PP`).*

### Parallel Multi-Sequence MoE + FlashKV Serving (`v1.9.0`, `llama-server`, Single 10 GB RTX 3080)

4 parallel 64-token requests (`--temp 0`):

| Model & Mode | `-np 1` (e2e · TG) | `-np 2` (e2e · agg TG) | **`-np 4` (e2e · agg TG)** | Aggregate Gain | Telemetry |
| --- | ---: | ---: | ---: | :---: | --- |
| `Qwen4-35B IQ3_XXS` (VRAM KV + GPU Experts) | `76.31 · 122.19` | `91.68 · 155.71` | **`103.79 · 186.11 tok/s`** | **`1.52×` TG** (`1.36×` e2e) | `4/4` CUDA Graphs, `90.8%` hit, `-22.6%` miss DMA |
| `Qwen4-35B IQ3_XXS` (FlashKV + GPU Experts) | `76.54 · 118.27` | `78.45 · 118.50` | **`90.40 · 146.05 tok/s`** | **`1.23×` TG** (`1.18×` e2e) | `100%` `-np 2 == -np 4` exact, `90.5%` hit, `-21.4%` miss DMA |
| `Gemma-4-26B IQ4_XS` (`f16` FlashKV + GPU Experts) | `63.75 · 93.20` | `83.13 · 129.27` | **`120.62 · 166.90 tok/s`** | **`1.79×` TG** (`1.89×` e2e) | `92.5%` expert hit, `95.8%` FlashKV hit |

### Graduated `TurboKV` (`turbo4_0` & `turbo3_tcq`) — 32K RULER, Holdout PPL & 60K/120K NIAH (Single RTX 3080, `v1.9.0`)

| Model & Suite | KV Type | Host KV Size | Compression vs `f16` | PPL / RULER / NIAH | PP (`tok/s`) | TG (`tok/s`) | CUDA Graphs |
| --- | :---: | ---: | :---: | :---: | ---: | ---: | :---: |
| `Qwen4-35B` · **8K Holdout PPL** (Sparse) | `f16` / `q4_0` | `160.0` / `45.0 MiB` | `1.00×` / `3.56×` | `1.6753` / `1.6784` (dense `f16`: `1.6763`) | — | — | `41/41` |
| `Qwen4-35B` · **8K Holdout PPL** (Sparse) | **`turbo4_0` / `turbo3_tcq`** | **`41.25` / `32.50 MiB`** | **`3.88×` / `4.92×`** | **`1.6815` (`+0.31%`) / `1.6774` (`+0.07%`)** | — | — | `41/41` |
| `Qwen4-35B` · **32K RULER** (Sparse) | **`turbo4_0` / `turbo3_tcq`** | — | **`3.88×` / `4.92×`** | **`100.0%` (`7/7`) / `100.0%` (`7/7`)** | `1,132.7` / `1,084.8` | `83.1` / `79.1` (`MQ`) | `1/1` |
| `Qwen4-35B` · **60K NIAH** (`59,368` tok) | **`turbo4_0` / `turbo3_tcq`** | **`330.0` / `260.0 MiB`** | **`3.88×` / `4.92×`** | **PASS / PASS** (`99.8%` KV hit) | `1,139.41` / `1,082.97` | **`91.52` / `87.08`** | `1/1` |
| `Qwen4-35B` · **120K NIAH** (`118,648` tok) | **`turbo4_0` / `turbo3_tcq`** | **`660.0` / `520.0 MiB`** | **`3.88×` / `4.92×`** | **PASS / PASS** (`99.7%` / `99.9%` KV) | `865.85` / `881.11` | **`90.59` / `82.64`** | `1/1` |
| `Gemma-4-26B` · **60K NIAH** (`60,503` tok) | **`turbo4_0` / `turbo3_tcq`** | **`330.0` / `260.0 MiB`** | **`3.88×` / `4.92×`** | **PASS / PASS** (`99.9%` KV hit) | **`1,060.79`** / `724.41` | **`70.30` / `59.91`** | `1/1` |
| `Gemma-4-26B` · **120K NIAH** (`120,923` tok) | **`turbo4_0` / `turbo3_tcq`** | **`660.0` / `520.0 MiB`** | **`3.88×` / `4.92×`** | **PASS / PASS** (`99.9%` / `100.0%` KV) | **`883.02`** / `635.93` | **`66.91` / `57.10`** | `1/1` |

### High-Precision `Q8_0` (`56 GiB`), Over-RAM `io_uring O_DIRECT` & Unquantized `BF16` (`106 GiB`) on Single RTX 3080

| Quant & Mode (`Qwen4-35B-A3B`, `q4_0` KV) | Pinned RAM | Context | PP (`tok/s`) | TG (`tok/s`) | Slots / Hit | Notes |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| `Q8_0` CPU MoE (`-ot exps=CPU`, `-ub 512`, `-n 64`) | `32.4 GiB` | 4K (`3,370` tok) | `448.93` | `20.97` | — | 16C/32T CPU baseline |
| `Q8_0` ESE UVA-pinned (`-ub 1024`, `-n 128`) | `32.4 GiB` | 4K (`3,370` tok) | **`542.34`** | **`47.35`** | `1,728` (`76.7%`) | `1.21×` PP · `2.26×` TG vs CPU MoE |
| **`Q8_0` ESE `v1.9.0` Auto-Safe Bounce (Warm RAM, 0 flags)** | **`63.8 MiB`** | 4K (`3,370` tok) | **`485.28`** | **`23.86`** | **`1,860`** | **`+20.9%` PP / `+28.2%` TG** vs `v1.8` no-LA (`401.30`/`18.61`), `100%` parity |
| **`Q8_0` ESE `v1.9.0` Direct `io_uring O_DIRECT` (Cold SATA SSD)** | **`63.8 MiB`** | 4K (`3,370` tok) | **`34.88`** (`96.6 s`) | `4.72` | **`1,860`** (`79.4%` zero-stall) | **`+10.5%` cold PP** vs `mmap`, `66.65 GiB` (`47,262` reads), `0` page cache |
| **`IQ3_XXS` ESE `v1.9.0` Direct `io_uring O_DIRECT` (NVMe SSD, `cap=2500`)** | **`28.6 MiB`** | 4K (`3,370` tok) | **`168.64–182.88`** | **`16.66–16.78`** | `2,159` (`86.9%` w/ LA) | `32.1 GiB` (`65,970` reads), `0` page cache, `100%` parity (`COOP`/`SQPOLL`) |
| `Q8_0` ESE UVA-pinned + FlashKV Sparse (`-ub 512`, `-n 64`) | `32.4 GiB` | **60K** (`59,368` tok) | **`388.80`** | **`40.51`** | `1,715` (`68.9%`) | **100% NIAH PASS**, `14,899×` KV red. |
| `BF16` (`106 GiB`) Auto-Safe Bounce (Cold 4 TB HDD, **0 flags**) | **`96.0 MiB`** | Short (`33` tok) | `0.07` | `0.25` | `592` (`53.3%`) | HDD-bound over-RAM proof; `3.12×` less prefill I/O |

### Hybrid `SAM` Speculative Cascades, `SAM` Alone, NVMe Sparse `SQPOLL` & Lookahead

| Workload | Config | Result | Notes |
| --- | --- | ---: | --- |
| `Qwen3.8-27B IQ3_S-mtp` **Hybrid `SAM -> MTP`** (Code Refactor, `v1.9.0`) | `--spec-type sam:n_max=6,n_min=2 --spec-type mtp:n_max=2,p_min=0.0` | **98.09 tok/s** (`98.00` CLI) | **`3.13×`** vs base (`31.30`), **`+50.4%`** vs `MTP` (`65.23`), `100%` exact parity, `SAM 213/216` (`0.22 ms`) |
| `Qwen3.8-27B IQ3_S-mtp` **Hybrid `SAM -> MTP`** (Novel Prose, `v1.9.0`) | Same cascade (live `llama-server`) | **54.12 tok/s** (`48.49` CLI) | **`1.71×`** vs base (`31.67`), **`+74.2%`** vs `SAM` (`31.06`), `0.31 ms` SAM + `72.6%` MTP accept |
| `Qwen4-35B-A3B IQ3_XXS` `SAM` Spec (`4K`, Single RTX 3080) | `--spec-type sam:n_max=6,n_min=2 --spec-ckpt-mode per-step` | **282.62 tok/s** | `2.49×` non-spec (`+25.5%` vs `ngram-mod`), `85%` accept, `0.63 ms` SAM, bit-exact |
| `Qwen4-35B-A3B IQ3_XXS` `SAM` + FlashKV (`60K`, Single RTX 3080) | `--flash-kv-sparse` + `--spec-type sam` + `per-step` | **175.19 tok/s** | `1.70×` non-spec · **`4.34×`** vs stock `ik_llama`, `87%` accept, `99.5%` KV, `0` restores, **NIAH PASS** |
| `Qwen4-35B-A3B IQ3_XXS` `SAM` + FlashKV (`120K`, Single RTX 3080) | Same (low-repetition prose) | **108.08 tok/s TG / 1,177.92 PP** | `+16.5%` vs matched non-spec · **`3.04×`** vs stock, `99.7%` KV (`21,617×` red.), **NIAH PASS** |
| `Qwen4-35B-A3B IQ3_XXS` **100% NVMe Sparse** (`60K`) | `--flash-kv-dir ... --flash-kv-host-mib 1 --flash-kv-sparse` (`SQPOLL=1`) | **43.65 tok/s TG / 1,173.93 PP** | **`8.02×`** vs dense NVMe (`5.44`); beats stock RAM/VRAM (`40.39`) from SSD, `26.7 MiB` page cache (`95.3%` hit), **NIAH PASS** |
| `Gemma-4-26B-A4B IQ4_XS` **100% NVMe Sparse** (`60K`) | 25 SWA + 5 sparse full-attn all on SSD (`SQPOLL=1`) | **21.80 tok/s TG / 1,051.24 PP** | **`5.11×`** vs dense NVMe (`4.27`), `92.7%` page hit, `13.75×` KV VRAM red., **NIAH PASS** |
| `Gemma-4-26B-A4B IQ4_XS` Auto Lookahead (`1500 MiB`) | Constrained `~11%` coverage, zero-env `auto` (`conf=0.25`) | **63.91 tok/s** (`+7.6%` vs `59.41`) | `86.1%` prec, `-29%` spec DMA, `zero_stall 68.1% -> 76.5%`; auto-OFF at `8000 MiB` (`117.18 tok/s`) |
| `Gemma-4-26B-A4B IQ4_XS` (`120K`, `-n 64` / `-n 256`) | `120,931` tok, `f16` KV, `--swa-compress --flash-kv-sparse` | **83.86 / 88.24 tok/s TG · 853.83 PP** | `+1,626.0 MiB` VMM reclaim (`1,469 → 2,006` slots, `90.8%–92.1%` hit), `99.9%` KV, **NIAH PASS** |

### Heterogeneous Multi-GPU PCIe- + Budget-Aware Expert Streaming

| Multi-GPU Configuration | Blind Split / Prior Baseline | **ESE `v1.9.0` Heterogeneous Split** | PP Speedup | TG Speedup | Slow-GPU Residency & Graphs |
| --- | --- | --- | ---: | ---: | --- |
| `Gemma-4-26B Q8_0` (`27 GiB`) · 3-GPU `0,1,2` | `69.14 PP` · `63.76 TG` | **`272.09 PP` · `71.55 TG`** | **`3.94×`** | **`+12.2%`** | `6/6` + `6/6` (`0` slow misses) |
| `Gemma-4-26B Q8_0` (`27 GiB`) · 2-GPU `0,2` | `142.55 PP` · `45.56 TG` | **`491.25 PP` · `70.05 TG`** | **`3.45×`** | **`1.54×` (`+53.8%`)** | `6/6` + auto lookahead (`75.3%` prec) |
| `Gemma-4-26B Q8_0` (`27 GiB`) · 2-GPU `1,2` | `40.78 PP` · `19.82 TG` | **`284.73 PP` · `69.53 TG`** | **`6.98×`** | **`3.51×` (`+250.8%`)** | `6/6` + auto lookahead (`69.2%` prec) |
| `Qwen4-35B IQ3_XXS` (`4K`, cap `4096 MiB`) · 2-GPU `0,2` | `55.56 TG` (`v1.8.0`) | **`723.78 PP` · `109.12 TG`** | — | **`1.96×`** | `14 + 28` split, `1/1` Graph on both GPUs, `100%` KV |
| `Qwen4-35B IQ3_XXS` (`4K`, cap `3072 MiB`) · 3-GPU `0,1,2` | `30.92 TG` (`v1.8.0`) | **`339.65 PP` · `85.28 TG`** | — | **`2.76×`** | `10 + 10 + 22` split, `1/1` Graph on all 3 GPUs, `100%` KV |

### Multi-GPU Head-to-Head — FlashKV Phase 6C Sparse vs All-VRAM vs Host-KV (`-nkvo`) vs Stock `ik_llama.cpp`

| Model & Prompt Context | Stock `ik_llama` All-VRAM | Stock / ESE `-nkvo` | ESE All-VRAM | **ESE Phase 6C Sparse** | Speedup | NIAH |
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

Full per-release logs and isolated microbenchmarks are in [the Technical Paper](paper/ese_paper.md), [v2.0.0](releases/v2.0.0.md), [v1.9.0](releases/v1.9.0.md), [v1.8.0](releases/v1.8.0.md), [v1.7.0](releases/v1.7.0.md), [v1.6.0](releases/v1.6.0.md), [v1.5.0](releases/v1.5.0.md), [v1.4.0](releases/v1.4.0.md), [v1.3.0](releases/v1.3.0.md), [v1.2.0](releases/v1.2.0.md), [v1.1.0](releases/v1.1.0.md), [v1.0.0](releases/v1.0.0.md), [v0.9.0](releases/v0.9.0.md), [v0.8.0](releases/v0.8.0.md), [v0.7.0](releases/v0.7.0.md), [v0.6.0](releases/v0.6.0.md), and [v0.5.0](releases/v0.5.0.md).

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
