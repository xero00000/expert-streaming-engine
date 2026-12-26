<picture>
  <source media="(max-width: 600px)" srcset="docs/brand/ese-hero-mobile.svg">
  <img src="docs/brand/ese-hero.svg" alt="ESE — Bigger AI. The PC you already own. Put your SSD, RAM and GPU to work together." width="1280">
</picture>

# ESE v2.11.1 · Bigger AI. Million-Token Context. Desktop & Android.

**Run 26B–56 GiB MoE models up to 1M-token contexts on consumer PCs — and run `Gemma-4-26B-A4B-It` (`49.46 tok/s` prefill, `14.46 tok/s` burst / `11.83 tok/s` sustained, `4.94×` faster TTFT via `FlashKV` UFS 4.0 prefix cache) & `Qwen4-35B-A3B` (`17.48 tok/s` warm in-RAM, `12.91 tok/s` UFS-streamed with SER) directly on Android flagships with ESE Studio Mobile, Saved Per-Model Profiles, and 1-Tap Hermes Mobile Quick-Connect.**

Expert Streaming Engine (ESE) is a local inference engine and desktop app built on `ik_llama.cpp` and `llama.cpp`. It turns your NVIDIA GPU, system RAM, and NVMe SSD into a unified CUDA-Graph-native memory hierarchy: **2-Pass Hit/Miss Overlapped + Micro-Pass Overflow MoE Execution inside 1 CUDA Graph**, **Zero-SM-Occupancy Graphed 3-Tier Expert Streaming** (`VRAM L1 -> Bounded Pinned RAM L2 -> io_uring O_DIRECT NVMe L3` with **`.ese-expert-store` 4 KiB Slot-Packed NVMe Cache**, **Matrix-Granularity Pipelining**, and **Cross-Layer `L→L+1` Predictive NVMe→L2 Prefetch**), **Multi-Token Batched Zero-Repack Hybrid GPU+CPU Miss-Compute (`n_tokens = 1..8`)**, **Keyed Breakable CUDA Graphs + Mapped Pinned-Host Consumer PCIe AllReduce**, **PCIe-Topology-Aware Elastic Unified CUDA VMM (`--auto-vram`) & N-GPU Dynamic Peer VRAM Directory**, **3-Stream Full-Duplex ARC FlashKV Phase 6C + Split-Tier K/V + `TurboKV 3.0`** (`turbo3_tcq` `4.92×` KV compression up to **1M context in `4.06 GiB` KV**), **Role-Tiered Chunk-Hashed Radix CoW + CacheBlend + Interleaved/Ragged Chunked Prefill**, **Universal Speculative Decoding 2.0**, **Offline DWQ Calibration**, **Day-1 `Qwen4-Air` & `Qwen4` support**, and the **ESE Studio Mission Control HUD**. CPU-only packages are available too.

**[Start here →](docs/START_HERE.md)** ·
[Live 1× Demos](#live-1-real-time-launch-demos-v200) ·
[16 GB PC Showcase](#1-16-gb-ram-pc-low-memory-showcase--3-tier-expert-streaming) ·
[v2.7.0 Benchmarks](#measured-benchmarks-v270) ·
[NemoChonk 95B GGUF (HF)](https://huggingface.co/xero0000/NemoChonk-Nano-95B-A7B-Preview-ESE-GGUF) ·
[Mobile GGUFs (HF)](https://huggingface.co/xero0000/Gemma-4-26B-A4B-It-ESE-Mobile-GGUF) ·
[Technical Paper](docs/paper/ese_paper.md) ·
[Local MoE Trainer (`ese-moe-trainer`)](https://github.com/xero00000/ese-moe-trainer) ·
[Bit-Exact INT4 RL (`zerodrift-intrl`)](https://github.com/xero00000/zerodrift-intrl) ·
[Meet ESE Studio](#meet-ese-studio-20) ·
[Discord Community](https://discord.gg/A7cHGupjKx) ·
[Downloads](https://github.com/xero00000/expert-streaming-engine/releases)

[![Latest published release](https://img.shields.io/github/v/release/xero00000/expert-streaming-engine)](https://github.com/xero00000/expert-streaming-engine/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/xero00000/expert-streaming-engine/ese-ci.yml?branch=main&label=CI)](https://github.com/xero00000/expert-streaming-engine/actions/workflows/ese-ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Companion Trainer: ese-moe-trainer](https://img.shields.io/badge/companion%20trainer-ese--moe--trainer-059669.svg)](https://github.com/xero00000/ese-moe-trainer)
[![Companion Lab: ZeroDrift-IntRL](https://img.shields.io/badge/companion%20lab-ZeroDrift--IntRL-7c3aed.svg)](https://github.com/xero00000/zerodrift-intrl)
[![Discord Community](https://img.shields.io/badge/Discord-Join%20ESE%20Community-5865F2.svg?logo=discord&logoColor=white)](https://discord.gg/A7cHGupjKx)

---

## Live 1× Real-Time Launch Demos (`v2.0.0`)

Unedited, **1× real-time** captures on a **single 10 GB NVIDIA RTX 3080** with live wall-clock stopwatches (`00:00.00`), GPU VRAM, and Peak Host RSS (`VmHWM`) telemetry:

### 1. Stock vs. ESE v2.0.0 — `Gemma-4-26B` on 10 GB VRAM (**`4.84×` Faster**, `13.25 GiB` Peak RSS)

Matched 750-token greedy race comparing Stock `ik_llama.cpp` (`-cmoe`, `26.53 tok/s`, `28.7 s`) vs. ESE `v2.0.0` adding **one flag** (`--auto-vram`, **`128.49 tok/s`**, **`6.4 s`**, `96.0%` L1 hit, **`16 GB PC FIT`**) ([direct MP4](docs/media/ese_v2_stock_vs_ese_gemma4_4x_readme.mp4)):

https://github.com/user-attachments/assets/583c019e-d31a-4eb2-8774-b027449a2877

### 2. 35B MoE @ 120K Context on 10 GB VRAM & `< 16 GB` RAM (`68.05 tok/s`, `520 MiB` KV, 100% NIAH)

`Qwen4-35B-A3B` (`25.5 GiB` + Engram) at 120K `turbo3_tcq` (`520 MiB` KV), streaming **1,100 tokens in `16.8 s` (`68.05 tok/s`)** at `8.75 GiB` VRAM and **`15.07 GiB` Peak Host RSS** with exact needle recall (`COBALT-8419-ORION`) ([direct MP4](docs/media/ese_v2_120k_16gbpc_turbokv_readme.mp4)):

https://github.com/user-attachments/assets/59adcf62-8aba-48e0-b163-fec8bb50d0d7

### 3. ESE Studio 2.0 Mission Control HUD (`-np 4` Radix CoW `114.7 tok/s`, `1.35 GiB` Saved Zero-Copy)

Live 4-client simultaneous 8K shared-prefix burst on `Gemma-4-26B` monitored in ESE Studio 2.0 Mission Control (**`114.7 tok/s`** aggregate, **`1.35 GiB` KV saved**, `22,280` prefill tokens skipped, **`15.58 GiB` Peak RSS `16 GB PC FIT`**) ([direct MP4](docs/media/ese_v2_studio_mission_control_readme.mp4)):

https://github.com/user-attachments/assets/ff072ec7-7868-45e9-b492-a9a4e093261f

---

## ESE Studio for Android (`v2.4.1` — Galaxy S25 Ultra Live Captures)

ESE Studio runs natively on Android (Tauri v2) with responsive mobile layouts, **Saved Per-Model Profiles** (1-tap `★` profile chips with automatic restore on model swap), **AI Hotspot** (LAN-connectable OpenAI `--jinja` `/v1/chat/completions` server on `0.0.0.0:8080`), **1-Tap Hermes Mobile Quick-Connect**, **ARM64 `TurboKV` + `FlashKV` UFS 4.0 Prefix Cache + Dynamic SER**, **Tri-Silicon (Oryon v2 CPU + Adreno 830 Vulkan + Hexagon v79 HTP NPU)**, **Thermal-Smart Root Boost 2.1** (`walt` + unlocked `4.47 GHz` + direct F2FS `/dev/fuse` bypass), and **OLED Dim** pocket mode:

| Models & Auto-Discovery | AI Hotspot & Saved Profiles | TurboKV, FlashKV & Root Boost | 1-Tap Hermes Mobile Connect |
| :---: | :---: | :---: | :---: |
| <img src="docs/media/android/ese_studio_android_models.png" alt="ESE Studio Android Models Tab" width="205"> | <img src="docs/media/android/ese_studio_android_hotspot.png" alt="ESE Studio Android AI Hotspot" width="205"> | <img src="docs/media/android/ese_studio_android_boost.png" alt="ESE Studio Android Settings and Root Boost" width="205"> | <img src="docs/media/android/ese_studio_android_hermes.png" alt="ESE Studio Android Hermes Mobile Quick-Connect" width="205"> |

---

## Why ESE `v2.7.0`?

Holding every MoE expert weight and every token of a 128K–1M KV cache in VRAM hits a wall fast on consumer cards — while on 12 GB smartphones naive mmap crashes or thrashes UFS 4.0 to `< 1 tok/s`. ESE `v2.7.0` ships a **3-Wave Compute Multiplier sweep** (**Hybrid CPU+GPU Zipf Prefill Split** cutting 93.5–107 GiB of PCIe traffic and lifting `NemoChonk-95B` matched `-r 2` `pp2048` **`+60.9%`** / `297.8 t/s` warm & `pp512` **`+26.5%`** / `106.7 t/s` warm, **Native Rectangular `[128, 64]` `r=3` Fused GDP Kernel** eliminating 429 kernel launches/token & 6× MTP checkpoint VRAM, **Native NemoChonk NoPE DSA Sparse Indexer (`top_k=2048`, 100% 16K NIAH)**, **All-30-IQK Batched MoE MMVQ**, **Zero-Sync CUDA Graphs + Desktop 8-Thread PLE `pread`** lifting `Qwen4-35B` MTP **`+11.1%–+12.4%` TG** to **`133.99 t/s`** at 16K), alongside Day-One **Meta `Muse Glimmer 1.5` 30B**, **Android ARM64 ESE Studio Mobile**, and **`ESE-JCD5` Trellis quantization**:

| Capability | What it does | Headline result (`v2.7.0`) |
| --- | --- | --- |
| **3-Wave Compute Multipliers: Hybrid Zipf Prefill, Native GDP, NoPE DSA & All-30-IQK Batched MMVQ (`v2.7.0`)** | Lock-free multi-core Hybrid CPU+GPU Zipf prefill split, native rectangular `[128, 64]` `r=3` fused GDP kernel (eliminating 429 launches/tok & 6× `per_step_ssm` VRAM), native NemoChonk NoPE DSA sparse indexer (`top_k=2048`), all-30-IQK batched MoE MMVQ, zero-sync CUDA split/graph path, generalized FlashKV identity/super-page (`>32K`), & desktop 8-thread PLE `pread`. | **`NemoChonk-95B`**: **`+60.9%` `pp2048`** (`115.1 → 185.3 t/s`, **`297.8` warm**), **`+26.5%` `pp512`** (`52.3 → 66.2 t/s`, `106.7` warm), **`+12.3%` `tg256`** (**`37.67` warm**), **`527.9 PP / 31.91 TG`** @ 16K (`93.5 GiB` PCIe saved, 100% NIAH, **80.6% MTP acc**); **`Qwen4-35B` MTP**: **`+12.4%` 16K TG** (`119.2 → 133.99 t/s`) & **`1,654.5 PP`**. |
| **Day-One Meta `Muse Glimmer 1.5` 30B Full Stack (`v2.6.0`)** | Hybrid `Q4_1` global / `F16` SWA KV (`-ctks`/`-ctvs`) + default `Q4_1` CUDA FA, target & DFlash-2 `--swa-compress` (`45 MiB` cross-KV), batched 3D DFlash-2 selector lattice, dense-model spec-depth fix, 50L ViT-G/14 `muse-glimmer-1.5` vision projector, ATEM chat/tool parser & Jinja `sameas`. | **`71.36 tok/s`** code (**`2.27×`** vs `31.50` AR, `5.18 tok/step`, bit-exact greedy) + **`60.44 tok/s`** live GPU vision at **`128K`**, **`85.73 tok/s`** at **`256K`**, & **`69.85 tok/s`** at **`512K`** on-GPU across 25 GiB VRAM (`204.8×` SWA row compress). |
| **Day-One `NemoChonk` 95B-A7B, Native 3-Token MTP & Physical-Core Hybrid CPU (`v2.5.0`)** | Full Mistral 5 hybrid GDP (`r=2`) + NoPE MQA + 512-expert `ReLU²`-softcap MoE, native C++ `tekken-num3`, recycled 3-token MTP with Householder-aware `per-step` GDP checkpoints, 2-tensor `RELU_SQR` GPU prefill streaming, Pre-Attention MoE overlap, and 15-core 1:1 physical-pinned R2 Hybrid CPU. | **`2.0×` PP** (`42.36 -> 85.32 tok/s`), **`26.26 tok/s`** (`~32–34` warm) at **`6.230` PPL** (`+0.055`, `95.65%` top-1, **`128K` FlashKV PASS**) on **[`NemoChonk-Nano-95B-A7B-Preview-ESE-GGUF`](https://huggingface.co/xero0000/NemoChonk-Nano-95B-A7B-Preview-ESE-GGUF)**, **`31.04 tok/s`** (`IQ3_K`), & **`75–80%`** MTP draft acceptance. |
| **Android Flagship Engine, ESE Studio Mobile, Saved Profiles & Hermes Connect (`v2.4.1`)** | Native ARM64 `TurboKV` (`35.75 MiB` KV @ `8K`), ARM64 CRC32C `FlashKV` UFS 4.0 `io_uring` prefix cache, NEON `Trellis3` + router-triggered `MADV_WILLNEED`, Dynamic SER (`-ser 4,0.15`), Gemma-4 `900 MiB` compute diet (`ggml_softcap_inplace` + `-ub 128`), Thermal-Smart Root Boost 2.1 (`walt` + direct F2FS), Saved Per-Model Profiles, & 1-Tap Hermes Mobile Connect. | **`49.46 PP / 14.46 TG`** burst (`11.83` sustained, **`4.94×` faster TTFT** via `FlashKV`) on **`Gemma-4-26B-A4B-It`** (`7.49 GiB`, 12/12 pass); **`17.48 TG`** warm / **`12.91 TG`** UFS-streamed (`+56%` w/ SER) on `Qwen4-35B-A3B` on Galaxy S25 Ultra. |
| **`ESE-JCD5` Multi-Pass Trellis + `IQ3_KS_R16` Mobile GGUFs (`v2.4.1`)** | 5-pass GPU/CPU Joint Scale + Codeword Coordinate Descent (`ESE_KT_JCD=5`) paired with width-704-native `IQ3_KS_R16` (`Gemma-4`) and F16 Engram/Q8_0 DeltaNet (`Qwen4`). | **`12/12 (100%)`** executable code/math/JSON at **`7.49 GiB`** (**[`Gemma-4-26B-A4B-It-ESE-Mobile-GGUF`](https://huggingface.co/xero0000/Gemma-4-26B-A4B-It-ESE-Mobile-GGUF)**, `157.5 tok/s` CUDA) & **`-0.1556` PPL** at **`9.46 GiB`** (**[`Qwen4-35B-A3B-ESE-Mobile-GGUF`](https://huggingface.co/xero0000/Qwen4-35B-A3B-ESE-Mobile-GGUF)**). |
| **`.ese-expert-store` Slot-Packed NVMe & Matrix-Granularity Pipelining (`--expert-store-dir`)** | Packs every expert's `up+gate+down` contiguously at 4 KiB alignment (`1 READ_FIXED SQE/expert`) across all 5 `O_DIRECT` sites, overlaps `GATE+UP` compute with `DOWN` DMA (`ESE_EXPERT_MATRIX_PIPELINE`), and protects boundary layers (`1.15×`). | **`3.0×` fewer `O_DIRECT` NVMe IOPS** (`12` vs `36` scattered reads, **`max_abs_diff = 0.0`** in `test_expert_store_slot_packed`), atomic crash-safe creation & instant warm reuse. |
| **2-Pass Overlap + Micro-Pass Overflow Verify inside 1 CUDA Graph** | Splits active routes into Pass-1 L1 hits and Pass-2 L1 misses (`-2` sentinel) AND slices tight-cache `n_tokens * k_used > n_slots` batches into multi-micro-passes inside **1 unbroken CUDA Graph** + `mmq-few-id` (`8/16/24/32`) & `float4` MoE finalize. | **`+6.6%` TG (`83.39 tok/s`)** on RTX 3080 `Gemma-4-26B` `suffix:6`; **`max_abs_diff = 0.0`** on 3-micro-pass overflow (`n_tok=6, n_slots=8`); **`+19.5%` TG** batched Hybrid CPU on RTX 3060 Ti x4. |
| **Keyed Breakable CUDA Graphs, `FutureRelay` & Mapped Host PCIe AllReduce** | Partitions `SPLIT_MODE_GRAPH` around `GGML_OP_REDUCE` (`ESE_CUDA_BREAKABLE_GRAPHS=1`), pins async argmax D2H (`FutureRelay`), and runs 1-roundtrip mapped pinned-host AllReduce on non-P2P consumer multi-GPU rigs. | **`341.03 tok/s`** (`2/2` executable CUDA Graphs/GPU, 256/256 byte-exact) on 2-GPU `-sm graph -ts 1,1`; 3-GPU `--auto-vram` hits **`+86.8%` PP / `113.92 TG` at `0.00 GiB` pinned RAM**. |
| **3-Stream Full-Duplex ARC FlashKV, Split-Tier K/V & `TurboKV 3.0`** | Full-duplex `H2D(L+1) || Compute(L) || D2H(L-1)` (`GGML_CUDA_FLASH_KV_D2H_STREAM`), **Split-Tier K-in-RAM / V-on-NVMe** (`--flash-kv-split-tier`), **ARC (`T1/T2/B1/B2`) + Lazy NVMe Offload**, and asymmetric `DK ≠ DV` + SM-aware `TurboKV 3.0`. | **1,044,368 tokens (1M) in `4.06 GiB` KV (`turbo3_tcq`) at `719.74 PP / 53.65 TG`** on single 10 GB RTX 3080 (**100% NIAH**); `~2×` fewer NVMe KV reads in Split-Tier (bit-exact `test-flash-kv-stream`). |
| **Role-Tiered Radix CoW, Leader Coalescing & Interleaved Chunked Prefill** | Role-tiered donor priority (`system > user > assistant`), simultaneous burst leader coalescing, FlashStates recurrent checkpoint CoW, and interleaved chunked prefill (`--chunked-prefill-tokens`). | **`3.74×` faster 8K cold burst**, **`3.86×` less KV** (`1,453.5 MiB` saved zero-copy), **`4.34×` lower worst-case freeze**, and **`44.6 ms` median decode ITL** (`Gemma-4-26B -np 4`). |
| **Universal Speculative 2.0 (`DSpark`, `DFlash2`, `SAM`, `rs_replay`) & Offline DWQ** | Fixed-window `DSpark` propose graph, `ESE_SPEC_RS_REPLAY=1` compact recurrent checkpoints, Workspace `SAM`, and zero-runtime-cost `tools/ese_dwq_calibrate.py`. | **`2.00×`** (`DFlash2`), **`149.85 tok/s`** (`Qwen4-35B` `SAM -> MTP`), **`+69.6%`/slot** (`36.2 → 61.4 tok/s`) Workspace `SAM`, and **`33.2%` weighted-MSE reduction** via offline DWQ calibration. |

---

## Measured Benchmarks (`v2.7.0`)

All desktop runs below used greedy decoding (`-fa on --temp 0 --seed 42 --ignore-eos`) on a Ryzen 9 5950X with 46 GiB DDR4 and three heterogeneous NVIDIA GPUs: RTX 3060 Ti 8 GB (PCIe x4, 2.85 GB/s), RTX 2080 SUPER 8 GB (PCIe x1, 0.75 GB/s), and RTX 3080 10 GB (PCIe 4.0 x16, 23.4 GB/s). Android runs were measured live on a 12 GB Samsung Galaxy S25 Ultra (`SM-S938U1`, Snapdragon 8 Elite, UFS 4.0). Matched multi-system `f16` KV baselines (`ESE` vs. Stock `ik_llama.cpp` `acb18b1da8` vs. Mainline `llama.cpp` `b12973`), 3-run spreads, Perplexity, 32K RULER, and 32K LongBench are in the [Technical Paper](docs/paper/ese_paper.md); full `v2.7.0` tables are in the [v2.7.0 release notes](docs/releases/v2.7.0.md) and [Reference Benchmarks](docs/ESE_BENCHMARKS.md).

### 1. Mobile & 16 GB RAM PC Low-Memory Showcase (`v2.4.1` Engine Upgrades)

| Model & Footprint | Context & Hardware | Expert Mode | **Peak Host RSS (`VmHWM`)** | L1 / L2 / PCIe Telemetry | **`v2.4.1` PP / TG (`tok/s`)** | Gain / Verification |
| --- | --- | --- | ---: | --- | ---: | :---: |
| **`Gemma-4-26B-A4B-It ESE-Pocket-KT1-KS3-JCD5`** (`7.49 GiB`) | **8K `q4_0` KV** · **Galaxy S25 Ultra** (`12 GB`) | **`--defer-experts` + `FlashKV` + `SER 4,0.15`** | **`~5.1 GiB`** | `130.75 MiB` compute (`-900 MiB`) · **`4.94×` TTFT** | **`49.46 / 14.46`** (`11.83` sust.) | **`12/12 (100%)`** · **`6.7×` vs raw mmap** |
| **`Gemma-4-26B-A4B-It ESE-Pocket-KT1-KS3-JCD5`** (`7.49 GiB`) | **4K** · **3-GPU All-VRAM** (`3060Ti+2080S+3080`) | **`-ngl 99 -ts 2,2,3`** (`IQ1_KT` + `IQ3_KS_R16`) | **`~1.4 GiB`** | 100% resident across 3 consumer GPUs | **`157.5 TG` avg** (`238.6` peak) | **`12/12 (100%)`** executable code/math |
| **`Qwen4-35B ESE-SOTA-IQ1_KT-JCD5`** (`9.46 GiB` + Engram) | **4K + MTP** · **Single RTX 3080** (`10 GB`) | **`-ngl 99 -cmoe --auto-vram` + MTP `n_max=2`** | **`9.67 GiB`** | `6,869` L1 slots · **`61.4%` MTP acc** (`45/57`) | **`561.60 / 125.33`** (`104.16` plain) | **`125.33 TG`** on 10 GB · **`-0.1556` PPL** |
| **`Qwen4-35B ESE-SOTA-IQ1_KT-JCD5`** (`9.46 GiB` + Engram) | **120K `turbo3_tcq`** · **Single RTX 3080** (`10 GB`) | **`--auto-vram` + 3-Tier `4 GiB` L2** | **`5.95 GiB`** (**`8 GB PC FIT`**) | `6,927` L1 + `5,584` L2 · `io_uring O_DIRECT` | **`106.95 / 43.21`** | **35B @ 120K in `< 6 GiB` RAM!** |
| **`Qwen4-35B ESE-SOTA-IQ1_KT-JCD5`** (`9.46 GiB` + Engram) | **4K** · **Single RTX 3060 Ti** (`8 GB`, PCIe x4) | **`--auto-vram`** (`2-tier` / `4 GiB L2 3-tier`) | **`9.20 / 5.92 GiB`** | `7,172` L1 slots on **8 GB** budget GPU | **`64.75 / 36.97 TG`** | **8 GB VRAM + `< 6 GiB` RAM** |
| **`Qwen4-35B ESE-SOTA-IQ1_KT-JCD5`** (`9.46 GiB` + Engram) | **4K** · **3-GPU All-VRAM** (`3060Ti+2080S+3080`) | **`-ngl 99`** (plain / MTP `n_max=2`) | **`9.58 GiB`** | 100% resident across 3 consumer GPUs | **`859.61 / 100.52`** (`102.20` MTP) | **Full-VRAM 3-GPU baseline** |
| **`Qwen4-35B ESE-SOTA-IQ1_KT-JCD5`** (`9.46 GiB` + Engram) | **2K** · **Galaxy S25 Ultra** (`12 GB`) vs **Ryzen 5950X** | **`--defer-experts` + `--defer-ple`** (ARM64 / x64) | **`4.00 / 6.91 GiB`** | Phone warm in-RAM (`17.48`) vs 16c CPU (`12.32`) | **`17.48 TG`** phone · **`12.32 TG`** CPU | **`16.3×` vs mmap** · **2s LAN Hotspot** |
| **`Gemma-4-26B IQ4_XS`** (`13.3 GiB`) | **4K** · **3-GPU** (`3060Ti+2080S+3080`) | **PCIe-Aware `--auto-vram` Rebalance** | **`0.00 GiB` pinned** | **30/30 layers 100%-resident** (vs `7.30 GiB` pinned) | **`64.77 / 113.92`** | **`+86.8%` PP · `+6.9%` TG** vs `v2.1.1` |
| **`Gemma-4-26B IQ4_XS`** (`13.3 GiB`) | **4K `suffix:6`** · **RTX 3060 Ti** (`2.85 GB/s`) | **Batched R2 Hybrid GPU+CPU (`n=1..8`)** | **`13.0 GiB`** | `5,059` exps / `5,290` routes CPU · **`15.54 GiB` saved** | **`17.95 TG`** | **`+19.5%` TG** (`15.02 -> 17.95`) · **Exact** |
| **`Gemma-4-26B IQ4_XS`** (`13.3 GiB`) | **4K `suffix:6`** · **RTX 3080** (`3,000 MiB`) | **2-Pass Hit/Miss Overlapped CUDA Graph** | **`13.01 GiB`** | `85.2%` L1 hit · **`2/2` CUDA Graphs** | **`83.39 TG`** (`90.17` plain) | **`+6.6%` TG** (`78.24 -> 83.39`) · **Exact** |
| **`Qwen4-35B Q8_0`** (`56 GiB`) | **4K** · **RTX 3080** (SATA SSD) | **`4 GiB` L2 + `L→L+1` Cross-Prefetch** | **`7.17 GiB`** (**`7.8×` < file**) | **`37%–58%` `L→L+1` NVMe→L2 hit rate** | **`2.85 TG`** | **`+8.8%` TG** (`2.62 -> 2.85`) vs `v2.1.1` |
| **`Qwen4-35B IQ3_XXS`** (`25.5 GiB` + Engram) | **120K `turbo3_tcq`** · RTX 3080 | **`6 GiB` L2 Graphed 3-Tier** | **`9.84 GiB`** (**`16 GB PC FIT`**) | **`93.4%` L1 · `84.7%` L2** · **`1/1` CUDA Graph** | **`913.46 / 56.40`** | **`+42.8%` TG** vs `v2.0` · **PASS** |
| **`Qwen4-35B IQ3_XXS`** (`25.5 GiB` + Engram) | **4K `q4_0`** · **RTX 3060 Ti** (`2.87 GB/s`) | **R2 Hybrid 2-Tier / 3-Tier (`4 GiB` L2)** | **`13.9 / 7.10 GiB`** | Hit `92.9% -> 97.3%` · **`5.66 GiB` PCIe saved** | **`60.15 / 31.64 TG`** | **`+19.6% / +17.8%` TG** |
| **`Gemma-4-26B IQ4_XS`** (`13.3 GiB`) | **60K `q4_0`** · **3-GPU** (`0,1,2`) | Single-flag **`--auto-vram`** + R9 Peer | **`14.16 GiB`** (**`16 GB PC FIT`**) | **`99.0%` L1 hit** · `1/1` graphs/GPU | **`1,082.24 / 101.88`** | **`+10.0%` PP** · **PASS** |
| **`Gemma-4-26B IQ4_XS`** (`13.3 GiB`) | **4K `f16`** · RTX 3080 | Single-flag **`--auto-vram`** | **`13.25 GiB`** (**`16 GB PC FIT`**) | **`96.0%` L1** · `+402 MiB` VMM grow | **`128.49 TG`** (**`4.84×`** vs Stock) | SWA reuse fixed |

*On `56 GiB Q8_0` with `--expert-l2-ram-mib -1` (Auto 3-Tier, `27.04 GiB` Peak RSS), L2 RAM hit rate reaches **`65.2%`** (`36.22 GiB` served from L2), cutting cold SATA `O_DIRECT` I/O **`2.88×`** (`55.5 -> 19.3 GiB`) and lifting cold TG **`+26.4%` (`2.73 -> 3.45 tok/s`)**.*

### 2. Single 10 GB RTX 3080 — `Qwen4-35B-A3B` Complete 4K → 1M (1,044,368 Tokens)

`CUDA_VISIBLE_DEVICES=2` only (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `14 GiB` weights + `11.5 GiB` streamed Engram table). Needle buried at 50% prompt depth (over **500,000 tokens deep** at 1M).

| Prompt Context (Allocated) | KV Type | Stock `ik_llama` `-cmoe` | ESE `v1.0.0` (TG · PP / TTFT) | **ESE `v2.0.0` (TG · PP / TTFT)** | Expanded Slots / KV Size | NIAH |
| --- | :---: | ---: | ---: | ---: | ---: | :---: |
| **4K** (`-c 4096–8192`, Resident Pool) | `q4_0` / `f16` | *(OOM `-ngl 999`)* | `109.92` / `113.9` steady | **`115.39 TG` (`100%` KV hit) · `793.69–988.47 PP`** *(`149.85 TG` w/ `SAM -> MTP` prose; `282.62 TG` w/ `SAM`; `186.11 TG` at `-np 4`)* | **`5,732`** (`97.7%` hit, `0` KV misses) | — |
| **60K** (`59,368` / `-c 65536`) | `q4_0` / `turbo3_tcq` | `40.39 tok/s` (`f16`) | `91.21 TG` · `999.14 PP` (`f16`) | **`103.05 TG · 1,180.66 PP` (`q4_0`)** · **`65.36 TG · 651.68 PP`** (zero-flag `--auto-vram`, `13.88 GiB` RSS) | **`5,690`** (`260 MiB` `turbo3_tcq`) | **PASS** |
| **120K** (`118,648` / `-c 131072`) | `q4_0` / `turbo3_tcq` | `37.09 tok/s` (`f16`) | `82.09 TG` · `807.09 PP` (`f16`) | **`101.79 TG · 1,170.99 PP` (`q4_0`)** · **`93.92 TG · 968.49 PP`** (`turbo3_tcq`, `14.55 GiB` RSS; `39.50 TG` in `9.86 GiB` RSS) | **`5,600`** (`520 MiB` `turbo3_tcq`) | **PASS** |
| **250K** (`254,488` / `-c 262144`) | `q4_0` | **OOM** (`f16`) | `66.72 TG` · `682.22 PP` (`6.2 min`) | **`88.58 tok/s TG · 1,126.50 tok/s PP` (`3.77 min`)** | **`5,450`** (`91.7%` hit, `99.6%` KV) | **PASS** |
| **509K** (`508,888` / `-c 524288`) | `q4_0` | `27.75 tok/s` | `44.53 TG` · `407.96 PP` (`20.8 min`) | **`85.22 tok/s TG` (`-n 256`)\* · `1,011.00–1,018.30 tok/s PP` (`8.33–8.39 min`)** | **`5,165`** (`92.9%` hit, `99.8%` KV) | **PASS** |
| **1M (`q4_0`)** (`1,007,088` / `-c 1048576`) | `q4_0` | **OOM** (`q4_0`) | `26.16 TG` · `182.88 PP` (`91.8 min`) | **`61.49 tok/s TG · 831.81 tok/s PP` (`20.18 min`)** | **`4,579`** (`88.6%` hit, `99.4%` KV) | **PASS** |
| **1M (`TurboKV 2.0`)** (`1,044,368` / `-c 1048576`) | **`turbo3_tcq`** | **OOM** | *(not available)* | **`53.65 tok/s TG` (`+11.4%` vs `v1.9.0` `q4_0` `48.18`) · `719.74 tok/s PP`** | **`4.06 GiB` KV (`4.92×` < `f16`)** · `8.31 GiB` VRAM · `19.39 GiB` RSS | **PASS** |

*\*509K TG (`85.22 tok/s`, `~103.5 tok/s` steady-state on tokens 65–256) was measured at `-n 256` (short `-n 64` recorded `1,018.30 PP` / `55.67 TG` due to one-time cold-miss + graph-capture ramp in the 64-token window).*

### 3. New in `v2.0.0` — Radix CoW Prefix Sharing, Chunked Prefill, Elastic VMM & Speculative 2.0

| Feature & Test Configuration | Baseline | **ESE `v2.0.0`** | Key Metric & Quality Gate |
| --- | ---: | ---: | --- |
| **8K Simultaneous Cold Burst (`-np 4`)** · `Gemma-4-26B` Radix CoW (`--radix-prefix-sharing`) | `35.94 s` wall · `18,517 ms` TTFT · `32,457` cells | **`9.62 s` wall · `7,498 ms` TTFT · `8,403` cells** | **`3.74×` faster**, **`2.47×` lower TTFT**, **`3.86×` less KV** (`1.42 GiB` saved, `23,880` tok skipped) |
| **Live Decode Under 8K Prefill Bomb (`-np 4`)** · `Gemma-4-26B` (`--chunked-prefill-tokens 256`) | `2,594.0 ms` max ITL · `89.7 ms` median ITL | **`598.3 ms` max ITL · `46.2 ms` median ITL** | **`4.34×` lower worst-case freeze**, **`1.94×` faster median decode ITL** |
| **Multi-GPU Zero-Flag `--auto-vram`** · `Gemma-4-26B` 60K `q4_0` (auto `--swa-compress`) | Manual `--expert-vram-cache-mib` + `--swa-compress` | **`984.34 PP · 108.75 tok/s TG`** (`14.17 GiB` RSS) | **`98.9%` L1 hit**, **`100.0%` KV** (`131,226×` PCIe red.), **`+734 MiB` VMM grow (`47.8 ms`)**, **NIAH PASS** |
| **`DFlash2` Neural Speculation** · `Qwen3.8-27B` / `OrcaCyber-Nano (Q8_0)` | `28.42` / `30.72 tok/s` | **`56.83` (`2.00×`) / `58.27 tok/s` (`1.90×`)** | **`100%` exact parity** (`1.57×` on novel prose `31.00 -> 48.76 tok/s`) |
| **`Qwen4-35B` Single-GPU `per-step SAM -> MTP`** · Prose / Code | `125.04` / `112.82 tok/s` | **`149.85` (`+19.8%`) / `131.57 tok/s`** | Single 10 GB RTX 3080, zero extra VRAM for `SAM` |
| **Workspace-Prewarmed Shared `SAM` (`-np 4`, `--spec-sam-corpus`)** · `Qwen4-35B` / `Gemma-4-26B` | `36.2 tok/s` per-slot (`Qwen4-35B`) | **`61.4 tok/s` (`+68%`) / up to `85.1 tok/s` per-slot** | `corpus_loads=1` (`167` files, `1.04M` tok in `798 ms`), **`98.6%` accept** across `-np 4` |

---

## Meet ESE Studio 2.0

Your model library, local chat, **Mission Control Telemetry HUD**, FlashKV / TurboKV / Radix CoW / 3-Tier L2 / SAM controls, concurrent multi-session serving, and measured tuning tools in one desktop app — now with full **Qwen 4 & Day-1 Qwen4-Air** support.

![ESE Studio 2.0 Mission Control HUD showing live 4-session Radix CoW savings, 16 GB PC Fit Peak RSS badge, and 3-tier L1/L2/L3 gauges](docs/images/ese-studio-mission-control.jpg)

- **Mission Control Telemetry HUD.** Watch live `tok/s`, GPU VRAM, Peak Host RSS (`16 GB PC FIT` indicator), 3-tier L1/L2/L3 expert cache hit rates, and Radix CoW zero-copy KV savings across `-np 1..4` slots directly from `/v1/ese/telemetry`.
- **Find your next model.** Search the Hugging Face GGUF Model Hub or add your existing model folder. Launch supported dense and MoE models — including **Qwen 4 / Qwen4-Air**, **Gemma 4**, **Qwen 3**, and **DeepSeek** — with one click.
- **Find settings worth keeping.** The Config Sweeper runs real launches (including `turbo4_0` / `turbo3_tcq` KV, `--auto-vram`, and `SAM` speculation), verifies throughput, and saves working profiles.

<details>
<summary>See the model library, chat, and configuration sweeper screens</summary>

### Model library

![ESE Studio model library, showing model information and launch controls](docs/images/ese-studio-models.jpg)

### Local chat

![ESE Studio chat screen before a model is started](docs/images/ese-studio-chat.jpg)

### Configuration sweeper

![ESE Studio configuration sweeper](docs/images/ese-studio-config-sweeper.jpg)

These are actual interface captures.

</details>

---

## Start Here

### Desktop Installers (ESE Studio + Launcher + Native Runtime)

1. **Choose your package** from the [v2.11.1 release page](https://github.com/xero00000/expert-streaming-engine/releases/tag/v2.11.1) using the [installation guide](docs/install.md).
2. **Add a model** via Studio's Model Hub or point Studio at an existing GGUF folder.
3. **Start chatting** — or follow the [beginner guide](docs/START_HERE.md) for your first launch.

**Release:** the v2.11.1 desktop installers include ESE Studio, the launcher and matching native runtimes. Get the packages and checksums from the [versioned release page](https://github.com/xero00000/expert-streaming-engine/releases/tag/v2.11.1). Always verify checksums for the exact version you download.

| Your system | v2.11.1 package |
| --- | --- |
| Windows x64 | `ESE-Studio_2.11.1_windows-x64-setup.exe` or MSI; both include CPU and CUDA runtimes |
| Linux x86_64, CPU | `ESE-Studio_2.11.1_linux-x86_64_cpu.AppImage`, DEB or RPM |
| Linux x86_64, NVIDIA | The matching `_cuda` AppImage, DEB or RPM; compatible NVIDIA driver required |

Windows installation, CPU fallback and signed NSIS update checks pass locally. Physical Windows NVIDIA inference is deferred and remains unqualified. Windows installers lack Authenticode signatures; updater signatures are separate. [Installation and update details →](docs/install.md)

### Command Line & Streaming Quick Start

From a source checkout:

```bash
./ese doctor
./ese build                    # builds with CUDA when available; CPU otherwise
./ese plan /models/model.gguf  # inspect hardware fit and memory plan
./ese serve /models/model.gguf # start the local OpenAI-compatible server
```

Use ESE `v2.11.1`'s flagship capabilities directly with `llama-cli` / `llama-server`:

```bash
# 0) Muse Glimmer 1.5 30B: 128K Hybrid Q4_1/F16 SWA KV + DFlash-2 + GPU Vision (71.4 tok/s)
llama-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --jinja -ngl 99 -fa on -c 131072 \
  -ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16 --swa-compress \
  --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-type dflash:n_max=15 \
  -ngld 99 --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf

# 1) Zero-tuning Elastic VMM (--auto-vram): auto-sizes GPU expert cache, SWA compress & FlashKV
llama-server -m gemma-4-26B-A4B.gguf -ngl 999 -cmoe -fa on --auto-vram -c 65536

# 2) 16 GB RAM PC Low-Memory Mode (3-Tier L1 VRAM + 6 GiB L2 Pinned RAM + O_DIRECT NVMe L3)
llama-cli -m Qwen4-35B-A3B.gguf -c 131072 -ngl 999 -cmoe -fa on \
  --expert-vram-cache-mib 6144 --expert-l2-ram-mib 6144 \
  --flash-kv-stream --flash-kv-sparse -ctk turbo3_tcq -ctv turbo3_tcq

# 3) Live Zero-Copy Radix CoW Prefix Sharing + Interleaved Chunked Prefill (-np 4) + Telemetry
llama-server -m gemma-4-26B-A4B.gguf -c 40960 -np 4 -ngl 999 -cmoe -fa on \
  --expert-vram-cache-mib 4096 --flash-kv-stream -ctk q4_0 -ctv q4_0 \
  --radix-prefix-sharing --chunked-prefill-tokens 256 --metrics

# 4) 1M Context (1,048,576 tok) in 4.06 GiB KV on a Single 10 GB GPU (TurboKV 2.0)
llama-cli -m Qwen4-35B-A3B.gguf -c 1048576 -ngl 999 -cmoe -fa on \
  --expert-vram-cache-mib 8192 --flash-kv-stream --flash-kv-sparse \
  -ctk turbo3_tcq -ctv turbo3_tcq -b 512 -ub 512

# 5) Workspace-Prewarmed Shared SAM + Hybrid SAM -> MTP / DFlash2 Speculative Cascade
llama-server -m model.gguf -c 32768 -np 4 -ngl 999 -fa on \
  --spec-type sam:n_max=6,n_min=2 --spec-sam-corpus /path/to/repo \
  --spec-type mtp:n_max=2,p_min=0.0 --spec-ckpt-mode per-step
```

Windows source users can use `ese.cmd`; installed Windows packages include `ese.exe`. See the [engineering guide](docs/ENGINEERING_GUIDE.md) for build requirements, native controls, `/v1/ese/telemetry`, and tuning.

---

## Companion Local MoE Trainer: [`ese-moe-trainer`](https://github.com/xero00000/ese-moe-trainer)

Want to **post-train** sparse MoE models locally on the exact same consumer rig and GGUFs? Pair ESE with **[`ese-moe-trainer`](https://github.com/xero00000/ese-moe-trainer)** — our Apache-2.0 asymmetric multi-GPU double-buffered frozen-expert streaming trainer (SFT, RPO-DPO, and Async `REINFORCE-K` with native F16 GGUF LoRA hot-export back into ESE). Used to train **[`xero0000/Qwen4-35B-Alembic-v3`](https://huggingface.co/xero0000/Qwen4-35B-Alembic-v3)** (56.4B total / 3B active) 100% locally on 26 GB consumer VRAM (`+8.0 pp` 1-shot / `+7.5 pp` 2-turn on official KernelBench L1+L2 `n=200`).

---

## A Few Things to Know

- **Real hardware matters.** Every benchmark above was measured on specific hardware and quants — use `ese plan`, live `/v1/ese/telemetry`, and Studio's Config Sweeper to measure your own PC. See the [Technical Paper](docs/paper/ese_paper.md), [reference benchmarks](docs/ESE_BENCHMARKS.md), and [v2.7.0 release notes](docs/releases/v2.7.0.md).
- **Local chat stays local.** Model searches and downloads contact Hugging Face; update checks contact GitHub. Optional benchmark sharing is off by default and sends sanitized summaries only, never prompts or responses.
- **Platform qualification.** Linux CPU and Linux NVIDIA CUDA are tested end-to-end; Windows CPU installation and fallback pass locally, while physical Windows NVIDIA inference, AMD/Intel GPUs, and macOS remain unqualified. [Check your PC](docs/WHAT_CAN_MY_PC_RUN.md).

## Go Deeper

[Local MoE Trainer (`ese-moe-trainer`)](https://github.com/xero00000/ese-moe-trainer) ·
[Technical Paper](docs/paper/ese_paper.md) ·
[v2.11.1 Release Notes](docs/releases/v2.11.1.md) ·
[v2.11.0 Release Notes](docs/releases/v2.11.0.md) ·
[v2.10.0 Release Notes](docs/releases/v2.10.0.md) ·
[v2.9.0 Release Notes](docs/releases/v2.9.0.md) ·
[v2.8.1 Release Notes](docs/releases/v2.8.1.md) ·
[v2.8.0 Release Notes](docs/releases/v2.8.0.md) ·
[v2.7.1 Release Notes](docs/releases/v2.7.1.md) ·
[v2.7.0 Release Notes](docs/releases/v2.7.0.md) ·
[v2.6.0 Release Notes](docs/releases/v2.6.0.md) ·
[v2.5.0 Release Notes](docs/releases/v2.5.0.md) ·
[NemoChonk 95B GGUF](https://huggingface.co/xero0000/NemoChonk-Nano-95B-A7B-Preview-ESE-GGUF) ·
[v2.4.1 Release Notes](docs/releases/v2.4.1.md) ·
[Gemma-4-26B Mobile GGUF](https://huggingface.co/xero0000/Gemma-4-26B-A4B-It-ESE-Mobile-GGUF) ·
[Qwen4-35B Mobile GGUF](https://huggingface.co/xero0000/Qwen4-35B-A3B-ESE-Mobile-GGUF) ·
[v2.4.0 Release Notes](docs/releases/v2.4.0.md) ·
[v2.2.0 Release Notes](docs/releases/v2.2.0.md) ·
[v2.1.1 Release Notes](docs/releases/v2.1.1.md) ·
[v2.1.0 Release Notes](docs/releases/v2.1.0.md) ·
[v2.0.0 Release Notes](docs/releases/v2.0.0.md) ·
[v1.9.0 Release Notes](docs/releases/v1.9.0.md) ·
[v1.8.0 Release Notes](docs/releases/v1.8.0.md) ·
[v1.7.0 Release Notes](docs/releases/v1.7.0.md) ·
[v1.6.0 Release Notes](docs/releases/v1.6.0.md) ·
[v1.5.0 Release Notes](docs/releases/v1.5.0.md) ·
[v1.4.0 Release Notes](docs/releases/v1.4.0.md) ·
[v1.3.0 Release Notes](docs/releases/v1.3.0.md) ·
[v1.2.0 Release Notes](docs/releases/v1.2.0.md) ·
[v1.1.0 Release Notes](docs/releases/v1.1.0.md) ·
[v1.0.0 Release Notes](docs/releases/v1.0.0.md) ·
[v0.9.0 Release Notes](docs/releases/v0.9.0.md) ·
[v0.8.0 Release Notes](docs/releases/v0.8.0.md) ·
[v0.7.0 Release Notes](docs/releases/v0.7.0.md) ·
[v0.6.0 Release Notes](docs/releases/v0.6.0.md) ·
[Studio guide](studio/README.md) ·
[Profiles and tuning](docs/ESE_PROFILES.md) ·
[Architecture](docs/ESE_ARCHITECTURE.md) ·
[Build from source](docs/build.md) ·
[Reference benchmarks](docs/ESE_BENCHMARKS.md) ·
[Community benchmarks](COMMUNITY_BENCHMARKS.md) ·
[Changelog](CHANGELOG.md) ·
[Contributing](CONTRIBUTING.md)

If ESE helps you run bigger models or longer contexts on your own PC, star the repository or share a reproducible benchmark. Found an issue? [Open an issue](https://github.com/xero00000/expert-streaming-engine/issues/new/choose) with your model, hardware, and flags.

ESE is MIT licensed and builds on `ik_llama.cpp` and `llama.cpp`, with their original attribution retained. Bundled NVIDIA components have separate terms; see [third-party notices](THIRD_PARTY_NOTICES.txt). [Branch policy](docs/BRANCH_POLICY.md).
