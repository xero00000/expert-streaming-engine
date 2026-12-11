<picture>
  <source media="(max-width: 600px)" srcset="docs/brand/ese-hero-mobile.svg">
  <img src="docs/brand/ese-hero.svg" alt="ESE — Bigger AI. The PC you already own. Put your SSD, RAM and GPU to work together." width="1280">
</picture>

# ESE v2.0.0 · Bigger AI. Million-Token Context. Fits a 16 GB PC.

**Run 26B–56 GiB MoE models up to 1M-token contexts — at up to `4.84×` stock speed and under 16 GB of system RAM — on a single 10 GB consumer GPU.**

Expert Streaming Engine (ESE) is a local inference engine and desktop app built on `ik_llama.cpp` and `llama.cpp`. It turns your NVIDIA GPU, system RAM, and NVMe SSD into a unified CUDA-Graph-native memory hierarchy: **True 3-Tier Expert Streaming** (`VRAM L1 -> Bounded Pinned RAM L2 -> io_uring O_DIRECT NVMe L3` via `--expert-l2-ram-mib`), **Elastic Unified CUDA VMM (`--auto-vram`)**, **FlashKV Phase 6C + `TurboKV 2.0`** (`turbo3_tcq` `4.92×` KV compression all the way to **1M context in `4.06 GiB` KV**), **Live Zero-Copy Radix CoW Prefix Sharing + Interleaved Chunked Prefill**, **Universal Speculative Decoding 2.0** (`DFlash2`, `SAM -> MTP`, and Workspace-Prewarmed Shared `SAM`), **Day-1 `Qwen4-Air` & `Qwen4` support**, and the **ESE Studio 2.0 Mission Control HUD**. CPU-only packages are available too.

**[Start here →](docs/START_HERE.md)** ·
[Live 1× Demos](#live-1-real-time-launch-demos-v200) ·
[16 GB PC Showcase](#1-16-gb-ram-pc-low-memory-showcase--3-tier-expert-streaming) ·
[v2.0.0 Benchmarks](#measured-benchmarks-v200) ·
[Technical Paper](docs/paper/ese_paper.md) ·
[Meet ESE Studio 2.0](#meet-ese-studio-20) ·
[Downloads](https://github.com/xero00000/expert-streaming-engine/releases)

[![Latest published release](https://img.shields.io/github/v/release/xero00000/expert-streaming-engine)](https://github.com/xero00000/expert-streaming-engine/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/xero00000/expert-streaming-engine/ese-ci.yml?branch=main&label=CI)](https://github.com/xero00000/expert-streaming-engine/actions/workflows/ese-ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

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

## Why ESE `v2.0.0`?

Holding every MoE expert weight and every token of a 128K–1M KV cache in VRAM hits a wall fast on consumer cards — while traditional host offloading stalls on per-layer CPU syncs, `-nkvo` collapses long-context decode to sub-1 tok/s, and naive pinning blows past 16 GB of system RAM. ESE `v2.0.0` unifies all three memory tiers inside whole-model CUDA Graphs:

| Capability | What it does | Headline result (`v2.0.0`) |
| --- | --- | --- |
| **True 3-Tier Expert Hierarchy & 16 GB PC Memory Diet (`--expert-l2-ram-mib`)** | Streams MoE weights across **VRAM L1 (`LFU-SLRU` CUDA Graph) → Bounded Pinned RAM L2 → Linux `io_uring O_DIRECT` NVMe L3** with zero `CUDA_Host` duplication, async Engram PLE streaming, and live `ESE Memory Diet` / `/v1/ese/telemetry` Peak Host RSS reporting. | Runs **`56 GiB Q8_0`** in **`3.15 GiB` Peak RSS** (`17.8×` < file; `10.21 GiB` w/ `6 GiB` L2, `2.88×` less disk I/O in auto 3-tier); runs **`25.5 GiB Qwen4-35B` @ 120K `turbo3_tcq`** in **`7.87–9.86 GiB` Peak RSS** (`96.3%` L2 hit, `824.65 PP / 39.50 TG`, **100% NIAH**) or **`14.55 GiB` Peak RSS** at **`968.49 PP / 93.92 TG`**. |
| **Elastic Unified CUDA VMM (`--auto-vram`) & Cross-GPU P2P FlashKV** | One single flag auto-sizes VRAM expert caches, auto-enables `--swa-compress` on SWA models, activates FlashKV Live/Sparse on overflow, pools remote VRAM via P2P, and dynamically grows/shrinks slabs via CUDA VMM (`0` PCIe bytes). | **`128.49 tok/s` (`4.84×` vs Stock `-cmoe` `26.53`)** on single RTX 3080 (`Gemma-4-26B` 4K, `+402 MiB` VMM grow in `25.9 ms`); **`651.68 PP / 65.36 TG`** on `Qwen4-35B 60K` (`13.88 GiB` RSS); **`984.34 PP / 108.75 TG`** on multi-GPU `Gemma-4 60K` (`98.9%` L1, `100%` KV). |
| **Live Zero-Copy Radix CoW Prefix Sharing & Chunked Prefill (`llama-server -np 4`)** | Coalesces simultaneous cold shared-prefix bursts (`--radix-prefix-sharing`) with zero-copy CoW KV attach (`0.02–0.08 ms`) and interleaves decode tokens between prefill chunks (`--chunked-prefill-tokens N`). | **`3.74×` faster 8K cold burst** (`35.94 s -> 9.62 s`), **`2.47×` lower TTFT**, **`3.86×` less KV memory** (`1.42 GiB` saved, `23,880` prefill tok skipped), and **`4.34×` lower worst-case decode freeze** (`2,594 ms -> 598 ms` max ITL) on single RTX 3080 (`Gemma-4-26B -np 4`). |
| **FlashKV Phase 6C & `TurboKV 2.0` (`turbo4_0` / `turbo3_tcq` up to 1M Context)** | GPU-resident short-context pool (`100%` hit `<=4K`), Q8 super-pages + 1-pass histogram Top-K, native zero-mask FA, incremental `kp_l`, Tensor Core QSA, 100%-NVMe `SQPOLL` Sparse KV, and **`4.92×` compressed `turbo3_tcq` up to 1M tokens**. | **1,044,368 tokens (1M) in `4.06 GiB` KV (`turbo3_tcq`) at `719.74 PP / 53.65 TG` (`+11.4%` vs `v1.9.0` `q4_0` `48.18`)** on single 10 GB RTX 3080 (**100% NIAH**); `q4_0` 1M reaches **`831.81 PP / 61.49 TG`**; **100% 32K RULER (`7/7`) & `+0.07%–0.31%` PPL**. |
| **Universal Speculative Decoding 2.0 (`DFlash2`, `SAM -> MTP`, Workspace `SAM`)** | Adds `DFlash` v1/v2 neural drafting, `Qwen4-35B` `per-step SAM -> MTP`, and **Workspace-Prewarmed Shared `SAM` (`--spec-sam-corpus`)** indexed once per server and shared lock-free across `-np 4` slots. | **`2.00×`** (`Qwen3.8-27B + DFlash2`, `28.42 -> 56.83 tok/s`); **`1.90×`** (`OrcaCyber-Nano + DFlash2-Q8_0`, `100%` parity); **`149.85 tok/s` (`+19.8%`)** on `Qwen4-35B` prose (`SAM -> MTP`); **`+68%` per-slot (`36.2 -> 61.4 tok/s`, `98.6%` accept)** via shared Workspace `SAM` (`1.04M` tok indexed in `798 ms`). |
| **ESE Studio 2.0 Mission Control HUD & Day-1 `Qwen4-Air` Support** | Live `/v1/ese/telemetry` Mission Control pane with 3-tier L1/L2/L3 gauges, Radix CoW & `-np` slot monitor, `16 GB PC FIT` Peak RSS badge, and Day-1 GGUF aliasing + dynamic QSA ratios for `Qwen4` / `Qwen4-Air`. | Un-gates full **Qwen 4 / Qwen4-Air** family (`qwen4`, `qwen4moe`, `qwen4air`, `qwen4exp`) across C++ engine and ESE Studio 2.0 with one-click Mission Control telemetry. |

---

## Measured Benchmarks (`v2.0.0`)

All runs below used greedy decoding (`-fa on --temp 0 --seed 42 --ignore-eos`) on a Ryzen 9 5950X with 46 GiB DDR4 and three heterogeneous NVIDIA GPUs: RTX 3060 Ti 8 GB (PCIe x4, 2.8 GB/s), RTX 2080 SUPER 8 GB (PCIe x1, 0.75 GB/s), and RTX 3080 10 GB (PCIe 4.0 x16, 23.4 GB/s). Matched multi-system `f16` KV baselines (`ESE` vs. Stock `ik_llama.cpp` `acb18b1da8` vs. Mainline `llama.cpp` `b12973`), 3-run spreads, Perplexity, 32K RULER, 32K LongBench, and `120K` ablations are in the [Technical Paper](docs/paper/ese_paper.md); full `v2.0.0` Pillar 1–6 tables are in the [v2.0.0 release notes](docs/releases/v2.0.0.md) and [Reference Benchmarks](docs/ESE_BENCHMARKS.md).

### 1. 16 GB RAM PC Low-Memory Showcase & 3-Tier Expert Streaming

Every row below ran on a **single 10 GB RTX 3080 (`CUDA_VISIBLE_DEVICES=2`)** (`-n 128`), verifying exact Peak Host RSS (`VmHWM`), Pinned RAM, GPU VRAM, and 100% NIAH recall:

| Model & File Footprint | Context & KV | Expert Mode | **Peak Host RSS (`VmHWM`)** | Pinned RAM | GPU VRAM | L1 / L2 / KV Telemetry | PP / TG (`tok/s`) | NIAH |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | :---: |
| **`Qwen4-35B Q8_0`** (`56 GiB`) | 4K `q4_0` | `--expert-l2-ram-mib 0` (`O_DIRECT`) | **`3.15 GiB`** (`17.8×` < file) | `0.06 GiB` | `7.18 GiB` | `0%` L2 · `55.5 GiB` `O_DIRECT` | `0.84 / 2.73` (SATA) | — |
| **`Qwen4-35B Q8_0`** (`56 GiB`) | 4K `q4_0` | `--expert-l2-ram-mib 6144` (`O_DIRECT`) | **`10.21 GiB`** (**`16 GB PC FIT`**) | `6.06 GiB` | `7.22 GiB` | **`30.1%` L2** (`16.72 GiB` saved, `-30.1%` I/O) | `1.02 / 1.53` (SATA) | — |
| **`Qwen4-35B IQ3_XXS`** (`25.5 GiB` + Engram) | **120K `turbo3_tcq`** | `4 GiB` L2 Ultra-Diet | **`7.87 GiB`** (`<50%` of 16 GB!) | `4.54 GiB` | `8.72 GiB` | **`93.3%` L1 · `88.2%` L2** (`954.4 GiB` L2) · `99.9%` KV | `471.67 / 36.33` | **PASS** |
| **`Qwen4-35B IQ3_XXS`** (`25.5 GiB` + Engram) | **120K `turbo3_tcq`** | `6 GiB` L2 Sweet-Spot | **`9.86 GiB`** (`>6 GiB` free!) | `6.54 GiB` | `8.73 GiB` | **`92.2%` L1 · `96.3%` L2** (`996.1 GiB` L2, `3.4×` < I/O) | **`824.65 / 39.50`** | **PASS** |
| **`Gemma-4-26B IQ4_XS`** (`13.3 GiB`) | **60K `turbo3_tcq`** | `8 GiB` L2 + `--swa-compress` | **`11.14 GiB`** (**`16 GB PC FIT`**) | `8.31 GiB` | `7.56 GiB` | **`97.5%` L2** (`604.8 GiB` L2) · **`100.0%` KV** | `254.46` PP (HDD L3) | **PASS** |
| **`Gemma-4-26B IQ4_XS`** (`13.3 GiB`) | **4K `f16`** | Single-flag **`--auto-vram`** | **`13.25 GiB`** (**`16 GB PC FIT`**) | `11.52 GiB` | `9.02 GiB` | **`96.0%` L1** · `+402 MiB` VMM grow (`25.9 ms`) | **`128.49 TG`** (**`4.84×`** vs Stock) | — |
| **`Qwen4-35B IQ3_XXS`** (`25.5 GiB` + Engram) | **120K `turbo3_tcq`** | Full UVA + Async PLE (`520 MiB` KV) | **`14.55–15.07 GiB`** (**`16 GB PC FIT`**) | `12.6 GiB` | `7.75–8.90 GiB` | `99.9%` KV · `1/1` CUDA Graph | **`968.49 / 93.92`** (`68.05` 1.1K stream) | **PASS** |
| **`Gemma-4-26B IQ4_XS`** (`13.3 GiB`) | **60K `turbo3_tcq`** | Full UVA + `--swa-compress` | **`15.98 GiB`** (**`16 GB PC FIT`**) | `11.5 GiB` | `8.43 GiB` | `2,860 MiB` KV (`4.92×` smaller) | **`957.92 / 51.16`** (`+72.0%` vs `f16`) | **PASS** |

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

1. **Choose your package** from the [v2.0.0 release page](https://github.com/xero00000/expert-streaming-engine/releases/tag/v2.0.0) using the [installation guide](docs/install.md).
2. **Add a model** via Studio's Model Hub or point Studio at an existing GGUF folder.
3. **Start chatting** — or follow the [beginner guide](docs/START_HERE.md) for your first launch.

**Release:** the v2.0.0 desktop installers include ESE Studio, the launcher and matching native runtimes. Get the packages and checksums from the [versioned release page](https://github.com/xero00000/expert-streaming-engine/releases/tag/v2.0.0). Always verify checksums for the exact version you download.

| Your system | v2.0.0 package |
| --- | --- |
| Windows x64 | `ESE-Studio_2.0.0_windows-x64-setup.exe` or MSI; both include CPU and CUDA runtimes |
| Linux x86_64, CPU | `ESE-Studio_2.0.0_linux-x86_64_cpu.AppImage`, DEB or RPM |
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

Use ESE `v2.0.0`'s flagship capabilities directly with `llama-cli` / `llama-server`:

```bash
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

## A Few Things to Know

- **Real hardware matters.** Every benchmark above was measured on specific hardware and quants — use `ese plan`, live `/v1/ese/telemetry`, and Studio's Config Sweeper to measure your own PC. See the [Technical Paper](docs/paper/ese_paper.md), [reference benchmarks](docs/ESE_BENCHMARKS.md), and [v2.0.0 release notes](docs/releases/v2.0.0.md).
- **Local chat stays local.** Model searches and downloads contact Hugging Face; update checks contact GitHub. Optional benchmark sharing is off by default and sends sanitized summaries only, never prompts or responses.
- **Platform qualification.** Linux CPU and Linux NVIDIA CUDA are tested end-to-end; Windows CPU installation and fallback pass locally, while physical Windows NVIDIA inference, AMD/Intel GPUs, and macOS remain unqualified. [Check your PC](docs/WHAT_CAN_MY_PC_RUN.md).

## Go Deeper

[Technical Paper](docs/paper/ese_paper.md) ·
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
