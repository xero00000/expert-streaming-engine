<picture>
  <source media="(max-width: 600px)" srcset="docs/brand/ese-hero-mobile.svg">
  <img src="docs/brand/ese-hero.svg" alt="ESE — Bigger AI. Your Hardware. Stream 145 GiB MoE models and 1M-token contexts across GPU, RAM, and NVMe." width="1280">
</picture>

# Expert Streaming Engine (ESE)

**Run datacenter-sized AI models and 256 simultaneous streams on normal gaming GPUs — faster, longer context, zero cloud rent.**

Built on `ik_llama.cpp` and `llama.cpp`, ESE turns mismatched consumer GPUs, regular PC RAM, NVMe storage, and Android flagships into one fast local AI engine — complete with hardware-compressed texture KV cache, million-token context, a built-in coding agent (`ese`), and the one-click **ESE Studio** desktop & mobile app.

**[Website & Rig Planner →](https://xero00000.github.io/expert-streaming-engine/)** ·
**[Start here →](docs/START_HERE.md)** ·
[Why ESE?](#why-ese-what-it-does-for-your-pc) ·
[Core Capabilities](#core-capabilities) ·
[Live 1× Demos](#live-1-real-time-demos) ·
[Headline Benchmarks](#headline-benchmarks) ·
[ESE Studio](#ese-studio-desktop--android) ·
[Quick Start](#quick-start--desktop-installers) ·
[Technical Paper](docs/paper/ese_paper.md) ·
[Vane DSL (`vane`)](https://github.com/xero00000/vane) ·
[`ese-moe-trainer`](https://github.com/xero00000/ese-moe-trainer) ·
[`ZeroDrift-IntRL`](https://github.com/xero00000/zerodrift-intrl) ·
[Discord](https://discord.gg/A7cHGupjKx) ·
[Downloads](https://github.com/xero00000/expert-streaming-engine/releases)

[![Latest published release](https://img.shields.io/github/v/release/xero00000/expert-streaming-engine)](https://github.com/xero00000/expert-streaming-engine/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/xero00000/expert-streaming-engine/ese-ci.yml?branch=main&label=CI)](https://github.com/xero00000/expert-streaming-engine/actions/workflows/ese-ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Companion Compiler: Vane DSL](https://img.shields.io/badge/companion%20dsl-Vane%20(.vane)-0284c7.svg)](https://github.com/xero00000/vane)
[![Companion Trainer: ese-moe-trainer](https://img.shields.io/badge/companion%20trainer-ese--moe--trainer-059669.svg)](https://github.com/xero00000/ese-moe-trainer)
[![Companion Lab: ZeroDrift-IntRL](https://img.shields.io/badge/companion%20lab-ZeroDrift--IntRL-7c3aed.svg)](https://github.com/xero00000/zerodrift-intrl)
[![Discord Community](https://img.shields.io/badge/Discord-Join%20ESE%20Community-5865F2.svg?logo=discord&logoColor=white)](https://discord.gg/A7cHGupjKx)

---

## Why ESE? What It Does for Your PC

Most local inference engines hit a hard wall as soon as a model or conversation outgrows a single card's VRAM. ESE removes that wall on normal consumer hardware:

- **Hardware-Roofline Speedups (Waves 1–4): 256-Stream Swarms @ `897.7` Live / `1,347.2 tok/s` Pure Decode, `+51.6%` Auto-Pin & `+37.9%` Non-Greedy Decode (New in `v2.20.0`):** Full 4-wave CUDA, runtime/sampler, server queue, and ARMv9/x86 CPU optimization pass: **`256` simultaneous `Qwen4-Alembic-Flash-10B` streams (`1.05M` ctx) jump `484.1 → 556.5 tok/s` full 81K-tok chat E2E (`897.7` all-live / `998.0` peak / `1,347.2 tok/s` pure decode burst; `1,044.7 tok/s` @ `temp=0.7`) in `21.82 GiB` VRAM** via sharded per-waiter server queues, uncapped `target_argmax <= 2048`, default-on `BF16` cross-GPU wire, register-sign `IQ3_XXS`, 30-layer fused `SILU` `ssm_norm`, and Tensor-Core `LastKV + bc5_tmu` MMA LSE prefill; topology-aware single-GPU auto-pinning lifts zero-flag `UD-IQ4_XS` **`96.4 → 146.1 tok/s` (`+51.6%`)**; pinned `CUDA_Host` logits + zero-alloc raw-float Top-K lifts `--temp 0.7` decode **`101.25 → 139.67 tok/s` (`+37.9%`)**; plus zero-alloc NEON/AVX2 `delta_net_indexed`, ARM `YIELD` barriers, `-736` lines of `#if 0` dead code removed, and Windows Rust clippy green.
- **256-Stream Consumer-GPU Swarms (`1.05M` Context), Embedded `LastKV` (`38.8×` w/ `bc5_tmu`), Zero-VRAM `11 GiB` PLE Engram & Android → PC LAN Remote Agent (`v2.19.0`):** Run **`256` simultaneous live coding streams (`80+80+96` slots × `4K` = `1.05M` aggregate context)** across three consumer GPUs using **[`Qwen4-Alembic-Flash-10B`](https://huggingface.co/xero0000/Qwen4-Alembic-Flash-10B)** (`64E`, `10.2B` / `3.1B` active + `0 MiB`-VRAM `mmap` `11 GiB` PLE Engram bundled in repo, **`127.4–135.6 tok/s`** single-stream MTP on `8 GiB` `RTX 3060 Ti`, **`34.4%` `pass@1` / `50.0%` `pass@8`**, **`4/6 → 5/6` live-compiled Systems Gauntlet** vs. `0/6` on `8B–12B` peers, and **`65.40 PP / 14.36 TG`** in `85.59 MiB` state on `12 GB` Galaxy S25 Ultra), plus **Android → PC LAN Remote Agent Control** in ESE Studio.
- **Native Elastic Growing KV (`--kv-auto`), 126K `bc5_tmu` NIAH (6/6 PASS) & Dynamic DAG-Priority Swarms (`v2.18.0`):** Stop guessing `-c` or restarting `llama-server` when context fills up — `--kv-auto` prescans post-weight VRAM to compute a safe ceiling (`177K–184K` tok on `Qwen4-35B`), boots at **`40.6 MiB`** mapped KV (`4K` tok), and grows live in **`4.85–20.30 ms`** (including mid-generation boundary crossings) via zero-copy CUDA VMM slabs or GPU-direct `bc5_tmu` array copy. Verified **6/6 PASS at `126K` single-stream `bc5_tmu` NIAH** (dense & `--tmu-sparse-kv`, `1.37–1.47K` pp / `45.2–48.9` tg in `22.1 GiB` VRAM), plus **`--dynamic-swarm` / `--hot-slots`** dependency-aware peer swarms (`63 ms` `30 MiB` `.gdn` spill / `98 ms` restore) and **`+6.3%`** 16-stream MoE decode (`314.3 → 334.1 tok/s`, bit-exact).
- **Continual Learning Cartridges, RoPE-Safe Sparse `bc5_tmu` (`2.60×` @ 64K) & Multi-GPU `io_uring` GGUF Loader (`v2.17.0`):** Mount **`30.00 MiB` O(1) native GDN state cartridges** (`--gdn-cartridge`, `49 ms` save / `101.5 ms` mount, `0` KV tokens) or **`482.6 KiB` KL-anchored native `.lora.gguf` TTT cartridges** (`7.27×` / `6.36×` unseen API PPL cut at `n_past = 0`), accelerate long-context texture KV decode up to **`2.60×` at 64K** (`--tmu-sparse-kv`, `3/3` NIAH & `0.000 ΔPPL` @ 32K vs unfiltered Quest fail), load multi-GPU GGUFs **`1.41–1.44×` faster** via `cachestat` + `io_uring` `O_DIRECT` (`load_all_data_multi`, 100% bit-exact), and let local teacher models self-hibernate VRAM for GPU training (`ese hibernate` / `gpu_handoff_run`).
- **Single-user swarms, multi-slot GPU MTP & 64× Thought Collapse (`v2.16.0`):** Run **shared single-context multi-slot native GPU `MTP` (`-np 2..32`)** with **zero-replay BF16 SSM rollback (`0.2 ms`)** and **parallel multi-core speculative sampling** (`59.9 tok/s/stream` at `-np 4`, `326.5–336.2 tok/s` at `-np 16` with `72–73%` accept), plus **fused 1-launch multi-run DeltaNet/Conv CUDA kernels** (`11.6×` faster 63-slot Radix fan-out, up to **`587.8 tok/s`** gen at `-np 64` in `23.8 GiB` VRAM) and **2.95× faster 64× Parallel Thought Collapse** (`24.2 min → 8.2 min`).
- **Put idle gaming & laptop silicon to work (`--kv bc5_tmu` on CUDA & Vulkan, `v2.15.0`):** Every modern GPU has dedicated hardware texture units (TMUs) that sit 100% idle during AI inference. ESE wires them on **both NVIDIA CUDA and Desktop Vulkan** (zero-copy mutable views + staging fallback for older GPUs, `33/33` Vulkan parity) to compress and decode your KV cache on the fly (`3.88×` smaller than FP16, `8.3%` smaller than `q4_0`, `0 MiB` duplicate VRAM on CUDA) — tracking FP16 tightly on full WikiText-2 (`297K` tokens: `6.0238` vs `6.0083` FP16, Mean KLD `0.01257`, `95.05%` same top-1), passing 26.3K & 34.5K needle recall, and decoding **faster than `q4_0`** at 26K (`71.83` vs `70.10 tok/s`). Plus custom non-DP4A coalesced `uvec4` laptop matvec shaders (`330.9 tok/s` `pp512` on a `1 GiB` Maxwell Surface Book) and **`--dual-gpu` (`dGPU + iGPU`)** planning.
- **Serve 64 simultaneous streams on consumer GPUs:** Run **64 concurrent streams of `Qwen4-35B-Alembic-v5` (`128K` total context) at `788.4 tok/s`** (`12.3 tok/s/stream`, `24.2 GiB` VRAM) or **64 streams of `Gemma-4-26B` at `674.2` sustained / `960` peak tok/s** (`19.4 GiB` VRAM, `13.8 GiB` RAM) on three mismatched sub-$400 cards.
- **Fit giant MoEs & 1M-token contexts on 8–10 GB cards:** Run `Gemma-4-26B` at **`128.49 tok/s`** (`4.84×` faster than stock) or `Qwen4-35B` at **1,044,368 tokens** (`4.06 GiB` KV) on a single 10 GB RTX 3080 — and stream `145 GiB` `Hy4.1-flash` cleanly in `27.33 GiB` Peak RAM.
- **Ship with batteries included (`v2.16.0`):** One-click **ESE Studio** desktop & Android app with a dedicated **Desktop LAN Server** (CPU, CUDA, Vulkan, Dual-GPU), native **Desktop ESE Agent & Swarm UI** (drive local models or a remote multi-GPU LAN workstation from your laptop), **shared multi-slot GPU MTP + zero-replay SSM rollback**, native **Nemotron 3 / 3.5 MTP** self-speculation, **`mHC-Loop-v2`** dynamic looping, and the bundled **`ese` coding agent, Turbo 64× Thought Collapse & Harness² evolver** (`agent/`).

### Honest Economics: ~$950 Used Consumer Rig vs. Cloud A100 80 GB

| What You Actually Care About | ~$950 Used 3-GPU Rig + ESE | 1× NVIDIA A100 80 GB (Cloud / Stock) |
| --- | --- | --- |
| **Cost** | **~$950** one-time (`RTX 3060 Ti 8G + RTX 2080S 8G + RTX 3080 10G`) | **~$12K–$15K** hardware · **~$2/hr** (~$1,450/mo 24/7 cloud) |
| **Memory & Bandwidth** | **26 GiB** VRAM (**1,704 GB/s** combined) + 3-tier RAM/NVMe streaming | 80 GiB HBM2e (1,935 GB/s) |
| **Verified Serving Throughput** | **897.7 live / 1,347.2 decode** (`Flash-10B`, 256 streams, 1.05M ctx) · **788.4 tok/s** (`Qwen4-35B`, 64 streams, 128K) · **674.2 / 960 peak** (`Gemma-4-26B`, 64 streams) | Comparable local inference capacity & decode bandwidth |
| **Honest Caveat** | Best for local inference, long context & multi-agent serving | **Real A100/H100s still win ~2.5×+ on raw compute-bound training FLOPS** |

---

## Core Capabilities

| Pillar | Architecture & Runtime Stack | Measured Highlights |
| --- | --- | --- |
| **1. 3-Tier MoE Streaming, `Hy4.1-flash` (`145 GiB`) & 64-Stream Serving** | L1 GPU VRAM SLRU (`--auto-vram`, per-GPU `--expert-vram-cache-mib N[,N...]`, Split Hot-L1 + Transient Miss-Stream `n_tokens = 2..64`, 64-slot LRU CUDA Graphs, batched GatedDeltaNet + direct physical-`kv_idx` QSA, `--ssm-state-bf16`, grouped MoE MMVQ to `N <= 64`, on-GPU `target_argmax <= 128`, Expert-Cohort scheduling) + L2 Bounded Pinned RAM + L3 `io_uring O_DIRECT` NVMe + Lazy FP8/MXFP8 Engram (`--defer-ple`). | **64 concurrent `Qwen4-35B-Alembic-v5` streams (`128K` ctx)**: **`788.4 tok/s`** (`12.3 tok/s/stream`, `24.2 GiB` VRAM, up from OOM @ 32). **64 concurrent `Gemma-4-26B` (`IQ4_XS`) streams**: **`674.2 tok/s` sustained / `960 tok/s` peak**, **`326 W`**, **`19.4 GiB` VRAM**, **`13.8 GiB` RAM** (`16 GB PC FIT`). **`145 GiB Hy4.1-flash-Q3_K`**: **`1.88 tok/s`** TG, **`83.7%`** L1 hit, **`27.33 GiB`** Peak RSS. **`Gemma-4-26B` 1-GPU**: **`128.49 tok/s`** (`4.84×` vs stock). |
| **2. Hardware TMU & Million-Token KV Compression** | **Hardware TMU Texture KV (`--kv bc5_tmu`, `4.125 b/e` BC5_SNORM single-copy VMM; `--kv bc6h` experimental)**, `TurboKV 3.0` (`turbo3_tcq`), **FlashKV Phase 6D MGF-Variance Scorer (`--flash-kv-mgf`)**, clean-room Apache-2.0 **`KVBits` (`2 KB/tok` Split-K CUDA kernel)**, `DoSA++` folded-query sparse indexer (`--dosa-pp`), and Role-Tiered Radix CoW prefix sharing + interleaved chunked prefill. | **BC5 TMU (`--kv bc5_tmu`)**: **`3.88×`** smaller than FP16 (`8.3%` smaller than `q4_0`), **`0 MiB`** duplicate VRAM, full WikiText-2 (`297K` tok) PPL **`6.0238`** vs FP16 `6.0083` (`+0.26%`, KLD `0.01257`, `95.05%` top-1), **100% NIAH @ 26.3K & 34.5K**, **`71.83 tok/s`** @ 26K (faster than `q4_0` `70.10` & `+3–5.4%` vs `turbo4_0`). **`1,044,368` tokens (1M)** in **`4.06 GiB` KV** at **`719.74 PP / 53.65 TG`** on RTX 3080 (**100% NIAH**). **FlashKV MGF**: **`100%`** hit, **`7,040×`** PCIe cut. **`KVBits`**: **`32 MiB`** @ 16K, **`14.8×`** decode. |
| **3. Self-Speculation, Nemotron MTP & `mHC-Loop-v2`** | **Native Nemotron 3 / 3.5 NextN/MTP** with lossless Mamba-2 rollback, **`mHC-Loop-v2`** dynamic looping + 3-graph split decode (`103.5 tok/s` consecutive requests), **`CacheSpec-MoE` (`--spec-type vram-draft`)** zero-DMA self-drafting, `DFlash-2` neural drafting, single-pass `FuseSpec`, and `SAM -> MTP` cascades. | **`CacheSpec-MoE`**: **`67.7%–73.4%`** acceptance with lossless greedy parity (`60.6%` across 41 MoE layers on `Hy4.1-flash`). **`DFlash-2`**: **`2.00×`** speedup (`71.36 tok/s` on `Muse Glimmer 1.5`). **`SAM -> MTP`**: **`149.85 tok/s`** on 10 GB RTX 3080 (`190.46 tok/s` 3-GPU 64K MTP4). |
| **4. Studio, Desktop LAN & Agent UI, Vulkan & Ecosystem** | **ESE Studio** (Linux, Windows, Android Tauri v2 with Mission Control HUD, **Desktop LAN Server** with Vulkan & Hybrid `dGPU + iGPU` modes, native **Desktop ESE Agent & Swarm UI** for local & remote LAN rigs, editable `.launch.txt` profiles, Auto-Tuner & 1-Tap Hermes Mobile Connect), bundled **`ese` CLI + Swarm + Harness² (`agent/`)**, **[Vane (`.vane` / `vanec`)](https://github.com/xero00000/vane)**, **[`ese-moe-trainer`](https://github.com/xero00000/ese-moe-trainer)**, and **[`ZeroDrift-IntRL`](https://github.com/xero00000/zerodrift-intrl)**. | **Surface Book Maxwell `1 GiB` (Vulkan)**: **`330.9 tok/s` `pp512`**, **`33/33` Vulkan `bc5_tmu` parity**, **`17.8×`** Windows NTFS FlashKV reload speedup. **Android Galaxy S25 Ultra**: **`49.46 PP / 14.46 TG`** burst (`4.94×` faster TTFT via `FlashKV` UFS 4.0) on `Gemma-4-26B`; **`17.48 TG`** warm / **`12.91 TG`** UFS-streamed on `Qwen4-35B`. |

---

## Live 1× Real-Time Demos

Unedited, **1× real-time** captures on a **single 10 GB NVIDIA RTX 3080** with live wall-clock stopwatches (`00:00.00`), GPU VRAM, and Peak Host RSS (`VmHWM`) telemetry:

### 1. Stock vs. ESE — `Gemma-4-26B` on 10 GB VRAM (**`4.84×` Faster**, `13.25 GiB` Peak RSS)

Matched 750-token greedy race comparing Stock `ik_llama.cpp` (`-cmoe`, `26.53 tok/s`, `28.7 s`) vs. ESE adding **one flag** (`--auto-vram`, **`128.49 tok/s`**, **`6.4 s`**, `96.0%` L1 hit, **`16 GB PC FIT`**) ([direct MP4](docs/media/ese_v2_stock_vs_ese_gemma4_4x_readme.mp4)):

https://github.com/user-attachments/assets/583c019e-d31a-4eb2-8774-b027449a2877

### 2. 35B MoE @ 120K Context on 10 GB VRAM & `< 16 GB` RAM (`68.05 tok/s`, `520 MiB` KV, 100% NIAH)

`Qwen4-35B-A3B` (`25.5 GiB` + Engram) at 120K `turbo3_tcq` (`520 MiB` KV), streaming **1,100 tokens in `16.8 s` (`68.05 tok/s`)** at `8.75 GiB` VRAM and **`15.07 GiB` Peak Host RSS** with exact needle recall (`COBALT-8419-ORION`) ([direct MP4](docs/media/ese_v2_120k_16gbpc_turbokv_readme.mp4)):

https://github.com/user-attachments/assets/59adcf62-8aba-48e0-b163-fec8bb50d0d7

### 3. ESE Studio Mission Control HUD (`-np 4` Radix CoW `114.7 tok/s`, `1.35 GiB` Saved Zero-Copy)

Live 4-client simultaneous 8K shared-prefix burst on `Gemma-4-26B` monitored in ESE Studio Mission Control (**`114.7 tok/s`** aggregate, **`1.35 GiB` KV saved**, `22,280` prefill tokens skipped, **`15.58 GiB` Peak RSS `16 GB PC FIT`**) ([direct MP4](docs/media/ese_v2_studio_mission_control_readme.mp4)):

https://github.com/user-attachments/assets/ff072ec7-7868-45e9-b492-a9a4e093261f

---

## Headline Benchmarks

Desktop runs used greedy decoding (`-fa on --temp 0 --seed 42 --ignore-eos`) on a Ryzen 9 5950X (46 GiB DDR4) with three heterogeneous NVIDIA GPUs: RTX 3060 Ti 8 GB (PCIe x4, 2.85 GB/s), RTX 2080 SUPER 8 GB (PCIe x1, 0.75 GB/s), and RTX 3080 10 GB (PCIe 4.0 x16, 23.4 GB/s) — **26 GB VRAM total**. Mobile runs were measured live on a 12 GB Samsung Galaxy S25 Ultra (Snapdragon 8 Elite, UFS 4.0). Matched multi-system baselines, PPL, 32K RULER, and LongBench are in the [Technical Paper](docs/paper/ese_paper.md) and [Reference Benchmarks](docs/ESE_BENCHMARKS.md).

| Model & Footprint | Hardware & Context | Mode / Key Feature | Throughput (`PP / TG`) | Memory & Verification |
| --- | --- | --- | ---: | --- |
| **`Qwen4-Alembic-Flash-10B`** ([HF GGUF + PLE Engram](https://huggingface.co/xero0000/Qwen4-Alembic-Flash-10B), **256 streams**) | 3-GPU (26 GB VRAM: `3060 Ti + 2080S + 3080`) · `-np 256` (`80+80+96`), `1.05M` total ctx | `IQ3_XXS` + `0 MiB`-VRAM `mmap` PLE Engram + `--lastkv on` (`38.8×`) + `--kv bc5_tmu --ssm-state-q8` (`UD-IQ4_XS`: **`127.4 TG`** MTP) | **`484.1 TG`** (`256/256` live) · **`135.6 TG`** 1-stream MTP | **`22.25 GiB`** VRAM · **`34.4%` `pass@1` / `50.0%` `pass@8`** · **`4/6 → 5/6` Systems Gauntlet** · **`65.40 / 14.36 tok/s`** on S25 Ultra |
| **`Qwen4-35B-Alembic-v5`** (`UD-IQ4_XS`, **64 streams**) | 3-GPU (26 GB VRAM: `3060 Ti + 2080S + 3080`) · `-np 64`, `128K` total ctx | `--kv bc5_tmu -ictk q8_0 --ssm-state-bf16` + Batched DeltaNet / physical-`kv_idx` QSA | **`788.4 TG`** (`12.3 tok/s/stream`) | **`24.2 GiB`** VRAM · up from OOM @ 32 · `+1.70×` @ `-np 8/16` (`456.6` @ `32×4K`, `617.6` @ `-np 48`) |
| **`Gemma-4-26B-A4B`** (`13.3 GiB IQ4_XS`, **64 streams**) | 3-GPU (26 GB VRAM: `3080 + 3060 Ti + 2080S`) · `-np 64` | Split Hot-L1 + 64-slot LRU CUDA Graphs + on-GPU `target_argmax <= 128` + Cohort scheduling | **`674.2 TG` sust. / `960 TG` peak** | **`326 W`** avg · **`19.4 GiB`** VRAM · **`13.8 GiB`** Peak RAM (**`16 GB PC FIT`**) · `max_abs_diff = 0.0` |
| **`Qwen4-35B-Alembic-v5`** (`bc5_tmu` Hardware TMU KV) | 3-GPU (26 GB VRAM) · `32K` (`6.6K / 26K` decode) | `--kv bc5_tmu` (`4.125 b/e`, `3.88×` vs FP16, `0 MiB` dup VMM) | **`91.94 TG` @ 6.6K · `71.83 TG` @ 26K** | **`165 MiB`** KV @ 32K · WikiText-2 (`297K` tok) **`6.0238`** vs FP16 `6.0083` (`KLD 0.01257`, `95.05%` top-1) · **100% NIAH @ 26.3K & 34.5K** · faster than `q4_0` (`70.10`) & `turbo4_0` (`69.73`) |
| **`Hy4.1-flash-Q3_K`** (`145 GiB`, 512E/16A, 59 GiB FP8 Engram) | 3-GPU (26 GB VRAM, USB4 SSD) · `2,725` tok | 3-Tier L1/L2/L3 + `--defer-ple` + `CacheSpec-MoE` | **`14.19 / 1.88 tok/s`** | **`83.7%`** L1 hit · **`27.33 GiB`** Peak RSS · **`100%`** Pooled DSA NIAH (`60.6%` vram-draft acc) |
| **`Gemma-4-26B-A4B`** (`13.3 GiB IQ4_XS`) | Single RTX 3080 (10 GB) · `4K f16` | Single-flag `--auto-vram` | **`128.49 TG`** | **`4.84×`** vs stock (`26.53`) · **`96.0%`** L1 hit · **`13.25 GiB`** Peak RSS (`16 GB PC FIT`) |
| **`Qwen4-35B-A3B`** (`25.5 GiB IQ3_XXS` + Engram) | Single RTX 3080 (10 GB) · `4K → 1M` (`1,044,368` tok) | `TurboKV 3.0` (`turbo3_tcq`) + `FlashKV` | **`719.74 / 53.65 tok/s`** @ 1M · **`115.39 TG`** @ 4K | **`4.06 GiB`** KV @ 1M (`4.92×` < `f16`) · `8.31 GiB` VRAM · **`100%` NIAH** (`149.85 TG` `SAM->MTP`) |
| **`NemoChonk-Nano-95B-A7B`** ([HF GGUF](https://huggingface.co/xero0000/NemoChonk-Nano-95B-A7B-Preview-ESE-GGUF)) | 3-GPU (26 GB VRAM) · `16K` | Hybrid Zipf Prefill + Native GDP + NoPE DSA + MTP | **`527.9 / 31.91 tok/s`** (`297.8` warm `pp2048`) | **`93.5 GiB`** PCIe saved · **`80.6%`** MTP acc · **`100%`** 16K NIAH · `37.67` warm `tg256` |
| **`Muse Glimmer 1.5 30B`** (`INT4 Q4_K` + ViT-G/14 Vision) | 3-GPU (25 GiB VRAM) · `128K → 512K` | Hybrid `Q4_1`/`F16` SWA KV + `DFlash-2` (`--swa-compress`) | **`71.36 TG`** code · **`69.85 TG`** @ 512K | **`2.27×`** vs AR (`5.18 tok/step`, bit-exact) · **`60.44 TG`** live GPU vision @ 128K |
| **`Gemma-4-26B` & `Qwen4-35B` Mobile** ([Gemma HF](https://huggingface.co/xero0000/Gemma-4-26B-A4B-It-ESE-Mobile-GGUF) · [Qwen HF](https://huggingface.co/xero0000/Qwen4-35B-A3B-ESE-Mobile-GGUF)) | Galaxy S25 Ultra (12 GB, Android) · `8K / 2K` | ARM64 `TurboKV` + `FlashKV` UFS 4.0 + Dynamic SER | **`49.46 / 14.46 tok/s`** (`Gemma-4`) · **`17.48 TG`** (`Qwen4`) | **`4.94×`** faster TTFT · `11.83` sustained (`12/12` pass) · `12.91 TG` UFS-streamed (`+56%` w/ SER) |

<details>
<summary>Full multi-context (4K → 1M), 16 GB PC low-memory, Radix CoW, KV &amp; speculation tables</summary>

### 1. Single 10 GB RTX 3080 — `Qwen4-35B-A3B` Complete 4K → 1M (1,044,368 Tokens)

`CUDA_VISIBLE_DEVICES=2` only (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `14 GiB` weights + `11.5 GiB` streamed Engram table). Needle buried at 50% prompt depth (over **500,000 tokens deep** at 1M).

| Prompt Context (Allocated) | KV Type | Stock `ik_llama` `-cmoe` | ESE `v1.0.0` (TG · PP / TTFT) | **ESE Current (TG · PP / TTFT)** | Expanded Slots / KV Size | NIAH |
| --- | :---: | ---: | ---: | ---: | ---: | :---: |
| **4K** (`-c 4096–8192`, Resident Pool) | `q4_0` / `f16` | *(OOM `-ngl 999`)* | `109.92` / `113.9` steady | **`115.39 TG` (`100%` KV hit) · `793.69–988.47 PP`** *(`149.85 TG` w/ `SAM -> MTP` prose; `282.62 TG` w/ `SAM`; `186.11 TG` at `-np 4`)* | **`5,732`** (`97.7%` hit, `0` KV misses) | — |
| **60K** (`59,368` / `-c 65536`) | `q4_0` / `turbo3_tcq` | `40.39 tok/s` (`f16`) | `91.21 TG` · `999.14 PP` (`f16`) | **`103.05 TG · 1,180.66 PP` (`q4_0`)** · **`65.36 TG · 651.68 PP`** (zero-flag `--auto-vram`, `13.88 GiB` RSS) | **`5,690`** (`260 MiB` `turbo3_tcq`) | **PASS** |
| **120K** (`118,648` / `-c 131072`) | `q4_0` / `turbo3_tcq` | `37.09 tok/s` (`f16`) | `82.09 TG` · `807.09 PP` (`f16`) | **`101.79 TG · 1,170.99 PP` (`q4_0`)** · **`93.92 TG · 968.49 PP`** (`turbo3_tcq`, `14.55 GiB` RSS; `39.50 TG` in `9.86 GiB` RSS) | **`5,600`** (`520 MiB` `turbo3_tcq`) | **PASS** |
| **250K** (`254,488` / `-c 262144`) | `q4_0` | **OOM** (`f16`) | `66.72 TG` · `682.22 PP` (`6.2 min`) | **`88.58 tok/s TG · 1,126.50 tok/s PP` (`3.77 min`)** | **`5,450`** (`91.7%` hit, `99.6%` KV) | **PASS** |
| **509K** (`508,888` / `-c 524288`) | `q4_0` | `27.75 tok/s` | `44.53 TG` · `407.96 PP` (`20.8 min`) | **`85.22 tok/s TG` (`-n 256`)\* · `1,011.00–1,018.30 tok/s PP` (`8.33–8.39 min`)** | **`5,165`** (`92.9%` hit, `99.8%` KV) | **PASS** |
| **1M (`q4_0`)** (`1,007,088` / `-c 1048576`) | `q4_0` | **OOM** (`q4_0`) | `26.16 TG` · `182.88 PP` (`91.8 min`) | **`61.49 tok/s TG · 831.81 tok/s PP` (`20.18 min`)** | **`4,579`** (`88.6%` hit, `99.4%` KV) | **PASS** |
| **1M (`TurboKV 3.0`)** (`1,044,368` / `-c 1048576`) | **`turbo3_tcq`** | **OOM** | *(not available)* | **`53.65 tok/s TG` (`+11.4%` vs `v1.9.0` `q4_0` `48.18`) · `719.74 tok/s PP`** | **`4.06 GiB` KV (`4.92×` < `f16`)** · `8.31 GiB` VRAM · `19.39 GiB` RSS | **PASS** |

*\*509K TG (`85.22 tok/s`, `~103.5 tok/s` steady-state on tokens 65–256) was measured at `-n 256` (short `-n 64` recorded `1,018.30 PP` / `55.67 TG` due to one-time cold-miss + graph-capture ramp in the 64-token window).*

### 2. Mobile & 16 GB RAM PC Low-Memory Showcase (3-Tier Expert Streaming & `ESE-JCD5`)

| Model & Footprint | Context & Hardware | Expert Mode | **Peak Host RSS (`VmHWM`)** | L1 / L2 / PCIe Telemetry | **PP / TG (`tok/s`)** | Gain / Verification |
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

### 3. Radix CoW, Chunked Prefill, KV Kernels, Auto-Tuner & Speculation

| Feature & Test Configuration | Baseline | **ESE Measured** | Key Metric & Quality Gate |
| --- | ---: | ---: | --- |
| **FlashKV Phase 6D MGF-Variance Scorer (`--flash-kv-mgf`)** | Standard sparse page scorer | **`100%` page hit · `+6.9%` TG** | **`7,040×`** PCIe reduction via Gaussian MGF variance-aware page scoring |
| **Clean-Room `KVBits` (`2 KB/tok` Split-K CUDA Kernel)** | Dense FP16 KV decode | **`32 MiB` @ 16K · `14.8×` decode** | **`0 B`** local-memory spills · Apache-2.0 clean-room kernel (`test-kvbits-attn`) |
| **`CacheSpec-MoE` (`--spec-type vram-draft`)** · Zero-DMA Self-Drafting | Standard streamed MoE decode | **`67.7%–73.4%` acc** (`60.6%` on `Hy4.1-flash`) | VRAM-resident mapped-host toggle · `0.01 ms` KV rollback · lossless greedy parity |
| **3-GPU Repeatable Auto-Tuner (`scripts/ese_auto_tuner.py`)** · `Qwen4-35B` | `62.31` (64K) / `35.17` (128K) | **`190.46 TG` (64K) · `170.22 TG` (128K)** | **`3.06×`** @ 64K & **`4.84×`** @ 128K (`All-GPU + MTP4 + FlashKV Sparse`) |
| **`DoSA++` Folded-Query Sparse Indexer (`--dosa-pp`)** · `128K` (`H=64`) | `16.465 ms` (3080) / `33.993 ms` (2080S) | **`2.662 ms` (`6.19×`) / `5.266 ms` (`6.45×`)** | **`99.99%`** prefill recall; `Q=1` decode **`100.00%`** exact |
| **8K Simultaneous Cold Burst (`-np 4`)** · `Gemma-4-26B` Radix CoW | `35.94 s` wall · `18,517 ms` TTFT · `32,457` cells | **`9.62 s` wall · `7,498 ms` TTFT · `8,403` cells** | **`3.74×` faster**, **`2.47×` lower TTFT**, **`3.86×` less KV** (`1.42 GiB` saved, `23,880` tok skipped) |
| **Live Decode Under 8K Prefill Bomb (`-np 4`)** · `--chunked-prefill-tokens 256` | `2,594.0 ms` max ITL · `89.7 ms` median ITL | **`598.3 ms` max ITL · `46.2 ms` median ITL** | **`4.34×` lower worst-case freeze**, **`1.94×` faster median decode ITL** |
| **Multi-GPU Zero-Flag `--auto-vram`** · `Gemma-4-26B` 60K `q4_0` | Manual `--expert-vram-cache-mib` + `--swa-compress` | **`984.34 PP · 108.75 tok/s TG`** (`14.17 GiB` RSS) | **`98.9%` L1 hit**, **`100.0%` KV** (`131,226×` PCIe red.), **`+734 MiB` VMM grow (`47.8 ms`)**, **NIAH PASS** |
| **`DFlash-2` Neural Speculation** · `Qwen3.8-27B` / `OrcaCyber-Nano (Q8_0)` | `28.42` / `30.72 tok/s` | **`56.83` (`2.00×`) / `58.27 tok/s` (`1.90×`)** | **`100%` exact parity** (`1.57×` on novel prose `31.00 -> 48.76 tok/s`) |
| **`Qwen4-35B` Single-GPU `per-step SAM -> MTP`** · Prose / Code | `125.04` / `112.82 tok/s` | **`149.85` (`+19.8%`) / `131.57 tok/s`** | Single 10 GB RTX 3080, zero extra VRAM for `SAM` |
| **Workspace-Prewarmed Shared `SAM` (`-np 4`, `--spec-sam-corpus`)** | `36.2 tok/s` per-slot (`Qwen4-35B`) | **`61.4 tok/s` (`+68%`) / up to `85.1 tok/s` per-slot** | `corpus_loads=1` (`167` files, `1.04M` tok in `798 ms`), **`98.6%` accept** across `-np 4` |

</details>

---

## ESE Studio (Desktop & Android)

### Desktop App & Mission Control HUD

Manage local GGUF libraries, inspect live hardware fit, edit full flag sets or per-model `.launch.txt` profiles, auto-tune multi-GPU splits, and monitor **Mission Control Telemetry HUD** (`/v1/ese/telemetry`) in one desktop application.

![ESE Studio Mission Control HUD showing live 4-session Radix CoW savings, 16 GB PC Fit Peak RSS badge, and 3-tier L1/L2/L3 gauges](docs/images/ese-studio-mission-control.jpg)

- **Desktop LAN Server & Native ESE Agent UI (New in `v2.15.0`).** Share models over Ethernet/Wi-Fi with Desktop-only **CPU, CUDA, Vulkan GPU, and Hybrid (`dGPU + iGPU`)** profiles (cleanly separated from Android AI Hotspot), and drive either your local server or a remote multi-GPU workstation straight from Studio's built-in **Agent & Swarm** pane.
- **Mission Control Telemetry HUD.** Live `tok/s`, GPU VRAM, Peak Host RSS (`16 GB PC FIT` indicator), 3-tier L1/L2/L3 hit rates, Sparse PLE Domain Cartridge router telemetry, and Radix CoW zero-copy KV savings across `-np 1..4` slots.
- **Full-Flag Configurator & Editable `.launch.txt` Profiles.** Structured tabs for context/batching, MoE placement, FlashKV/Speculation, Sparse PLE Cartridges, and raw CLI overrides — saved alongside each GGUF as versionable `.launch.txt` profiles.
- **Config Sweeper & Repeatable Auto-Tuner.** Benchmark `turbo3_tcq`, `--auto-vram`, `--flash-kv-mgf`, and speculation configs against your real hardware and save verified profiles.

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

### ESE Studio for Android (Galaxy S25 Ultra Live Captures)

Native Android app (Tauri v2) featuring **Saved Per-Model Profiles**, **AI Hotspot** (LAN OpenAI `--jinja` `/v1/chat/completions` server on `0.0.0.0:8080`), **1-Tap Hermes Mobile Quick-Connect**, **ARM64 `TurboKV` + `FlashKV` UFS 4.0 Prefix Cache + Dynamic SER**, **Tri-Silicon** (Oryon v2 CPU + Adreno 830 Vulkan + Hexagon v79 HTP NPU), **Thermal-Smart Root Boost 2.1**, and **OLED Dim** pocket mode:

| Models & Auto-Discovery | AI Hotspot & Saved Profiles | TurboKV, FlashKV & Root Boost | 1-Tap Hermes Mobile Connect |
| :---: | :---: | :---: | :---: |
| <img src="docs/media/android/ese_studio_android_models.png" alt="ESE Studio Android Models Tab" width="205"> | <img src="docs/media/android/ese_studio_android_hotspot.png" alt="ESE Studio Android AI Hotspot" width="205"> | <img src="docs/media/android/ese_studio_android_boost.png" alt="ESE Studio Android Settings and Root Boost" width="205"> | <img src="docs/media/android/ese_studio_android_hermes.png" alt="ESE Studio Android Hermes Mobile Quick-Connect" width="205"> |

---

## Quick Start & Desktop Installers

### Desktop Installers (ESE Studio + Launcher + Native Runtime)

1. **Choose your package** from the [v2.20.0 release page](https://github.com/xero00000/expert-streaming-engine/releases/tag/v2.20.0) using the [installation guide](docs/install.md).
2. **Add a model** via Studio's Model Hub or point Studio at an existing GGUF folder.
3. **Start chatting** — or follow the [beginner guide](docs/START_HERE.md) for your first launch.

**Release:** the v2.20.0 desktop installers include ESE Studio, the launcher, bundled `ese_agent`, and matching native runtimes. Get the packages and checksums from the [versioned release page](https://github.com/xero00000/expert-streaming-engine/releases/tag/v2.20.0). Always verify checksums for the exact version you download.

| Your system | v2.20.0 package |
| --- | --- |
| Windows x64 | `ESE-Studio_2.20.0_windows-x64-setup.exe` or MSI; both include CPU and CUDA runtimes (with automatic legacy-driver / CPU / Vulkan fallback) |
| Linux x86_64, CPU | `ESE-Studio_2.20.0_linux-x86_64_cpu.AppImage`, DEB or RPM (includes optional Vulkan fallback runtime) |
| Linux x86_64, NVIDIA | The matching `_cuda` AppImage, DEB or RPM; compatible NVIDIA driver required |

Windows installation, CPU fallback and signed NSIS update checks pass locally. Physical Windows NVIDIA inference is deferred and remains unqualified. Windows installers lack Authenticode signatures; updater signatures are separate. [Installation and update details →](docs/install.md)

### Command Line & Streaming Recipes

From a source checkout:

```bash
./ese doctor
./ese build                    # builds with CUDA when available; CPU otherwise
./ese plan /models/model.gguf  # inspect hardware fit and memory plan
./ese serve /models/model.gguf # start the local OpenAI-compatible server
```

Use ESE's flagship runtime modes directly with `llama-cli` / `llama-server`:

```bash
# 1) 145 GiB Hy4.1-flash on 26 GB multi-GPU VRAM: 3-Tier L1/L2/L3 + Lazy FP8 Engram + CacheSpec-MoE
llama-server -m Hy4.1-flash-Q3_K.gguf -ngl 999 -cmoe -fa on -c 8192 \
  --auto-vram --expert-l2-ram-mib 16384 --defer-ple --spec-type vram-draft:n_max=3

# 2) Zero-tuning Elastic VMM (--auto-vram): auto-sizes GPU expert cache, SWA compress & FlashKV
llama-server -m gemma-4-26B-A4B.gguf -ngl 999 -cmoe -fa on --auto-vram -c 65536

# 3) FlashKV Phase 6D MGF-Variance Scorer + 3-Tier 16 GB PC Low-Memory Mode
llama-cli -m Qwen4-35B-A3B.gguf -c 131072 -ngl 999 -cmoe -fa on \
  --expert-vram-cache-mib 6144 --expert-l2-ram-mib 6144 \
  --flash-kv-stream --flash-kv-sparse --flash-kv-mgf -ctk turbo3_tcq -ctv turbo3_tcq

# 4) CacheSpec-MoE: Zero-DMA VRAM-resident self-speculation (lossless greedy parity)
llama-cli -m gemma-4-26B-A4B.gguf -ngl 999 -cmoe -fa on \
  --auto-vram --spec-type vram-draft:n_max=3

# 5) 1M Context (1,048,576 tok) in 4.06 GiB KV on a Single 10 GB GPU (TurboKV 3.0)
llama-cli -m Qwen4-35B-A3B.gguf -c 1048576 -ngl 999 -cmoe -fa on \
  --expert-vram-cache-mib 8192 --flash-kv-stream --flash-kv-sparse \
  -ctk turbo3_tcq -ctv turbo3_tcq -b 512 -ub 512

# 6) High-Concurrency 64-Stream Multi-GPU Serving (Split Hot-L1, 64-Slot CUDA Graphs, Cohort Scheduling)
llama-server -m gemma-4-26B-A4B-IQ4_XS.gguf -ngl 999 -cmoe -fa on -np 64 -c 32768 \
  --expert-vram-cache-mib 5120,4096,4096 --ctx-checkpoints 1 --threads-http 80 --metrics

# 7) Multi-Client Radix CoW Prefix Sharing + Interleaved Chunked Prefill (-np 4) + Telemetry
llama-server -m gemma-4-26B-A4B.gguf -c 40960 -np 4 -ngl 999 -cmoe -fa on \
  --expert-vram-cache-mib 4096 --flash-kv-stream -ctk q4_0 -ctv q4_0 \
  --radix-prefix-sharing --chunked-prefill-tokens 256 --metrics

# 8) 64-Stream Qwen4-35B Serving (788.4 tok/s, 128K total ctx, 24.2 GiB VRAM on 3 Consumer GPUs)
llama-server -m Qwen4-35B-Alembic-v5-UD-IQ4_XS.gguf -ngl 999 -fa on -np 64 -c 131072 \
  --kv bc5_tmu -ictk q8_0 --ssm-state-bf16 -ts 32,32,36 -ub 256

# 9) Hardware TMU Texture KV Cache (--kv bc5_tmu, 4.125 b/e, 3.88x smaller than f16 on NVIDIA CUDA)
llama-server -m model.gguf -ngl 999 -fa on -c 65536 --kv bc5_tmu
```

> **Hardware TMU KV caches (`--kv bc5_tmu` / `--kv bc6h`):** Passing `--kv bc5_tmu` (or `-ctk bc5_tmu -ctv bc5_tmu`) stores K/V directly in GPU hardware-compressed `BC5_SNORM` texture arrays (~4.125 bits/element, `3.88×` smaller than `f16`, zero linear DRAM duplication) and decompresses them in fixed-function texture units (TMUs) during FlashAttention. `--kv bc6h` (~3.0-bit HDR `BC6H_SF16` texture compression, `5.33×` smaller than `f16`) is also available as an **experimental** format for testing ultra-compact hardware-decoded KV caches.

Windows source users can use `ese.cmd`; installed Windows packages include `ese.exe`. See the [engineering guide](docs/ENGINEERING_GUIDE.md) for build requirements, native controls, `/v1/ese/telemetry`, and tuning.

---

## Companion Ecosystem

| Project | Role | Highlights |
| --- | --- | --- |
| **[Vane (`.vane` / `vanec`)](https://github.com/xero00000/vane)** | Halide-style Kernel & Graph DSL | Schedule-separated compiler emitting ESE C++, Zero-TIM CUDA + Triton, MUSA, Metal, and AVX2 kernels with formal Lean 4 equivalence proofs. |
| **[`ese-moe-trainer`](https://github.com/xero00000/ese-moe-trainer)** | Local MoE Post-Trainer | Apache-2.0 asymmetric multi-GPU double-buffered frozen-expert trainer (SFT, RPO-DPO, Async `REINFORCE-K` with native F16 GGUF LoRA hot-export into ESE). Trained [`Qwen4-35B-Alembic-v3`](https://huggingface.co/xero0000/Qwen4-35B-Alembic-v3) on 26 GB VRAM (`+8.0 pp` 1-shot KernelBench L1+L2). |
| **[`ZeroDrift-IntRL`](https://github.com/xero00000/zerodrift-intrl)** | Bit-Exact INT4 RL Lab | Zero-drift quantized reinforcement learning for bit-exact INT4 rollout and update parity on consumer GPUs. |

---

## A Few Things to Know

- **Real hardware matters.** Every benchmark above was measured on specific hardware and quants — use `ese plan`, live `/v1/ese/telemetry`, and Studio's Config Sweeper to measure your own PC. See the [Technical Paper](docs/paper/ese_paper.md), [reference benchmarks](docs/ESE_BENCHMARKS.md), and [v2.20.0 release notes](docs/releases/v2.20.0.md).
- **Local chat stays local.** Model searches and downloads contact Hugging Face; update checks contact GitHub. Optional benchmark sharing is off by default and sends sanitized summaries only, never prompts or responses.
- **Platform qualification.** Linux CPU and Linux NVIDIA CUDA are tested end-to-end; Windows CPU installation and fallback pass locally, while physical Windows NVIDIA inference, AMD/Intel GPUs, and macOS remain unqualified. [Check your PC](docs/WHAT_CAN_MY_PC_RUN.md).

## Go Deeper

[Vane DSL (`vane`)](https://github.com/xero00000/vane) ·
[Local MoE Trainer (`ese-moe-trainer`)](https://github.com/xero00000/ese-moe-trainer) ·
[Bit-Exact INT4 RL (`ZeroDrift-IntRL`)](https://github.com/xero00000/zerodrift-intrl) ·
[Technical Paper](docs/paper/ese_paper.md) ·
[v2.20.0 Release Notes](docs/releases/v2.20.0.md) ·
[v2.19.0 Release Notes](docs/releases/v2.19.0.md) ·
[v2.18.0 Release Notes](docs/releases/v2.18.0.md) ·
[v2.17.0 Release Notes](docs/releases/v2.17.0.md) ·
[v2.16.0 Release Notes](docs/releases/v2.16.0.md) ·
[v2.15.0 Release Notes](docs/releases/v2.15.0.md) ·
[v2.14.0 Release Notes](docs/releases/v2.14.0.md) ·
[v2.13.1 Release Notes](docs/releases/v2.13.1.md) ·
[v2.13.0 Release Notes](docs/releases/v2.13.0.md) ·
[v2.12.3 Release Notes](docs/releases/v2.12.3.md) ·
[v2.12.2 Release Notes](docs/releases/v2.12.2.md) ·
[v2.12.0 Release Notes](docs/releases/v2.12.0.md) ·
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
