<picture>
  <source media="(max-width: 600px)" srcset="docs/brand/ese-hero-mobile.svg">
  <img src="docs/brand/ese-hero.svg" alt="ESE — Bigger AI. The PC you already own. Put your SSD, RAM and GPU to work together." width="1280">
</picture>

# ESE · Bigger AI. Million-Token Context. The PC You Already Own.

**Run larger MoE models up to 1M-token contexts — and serve up to 4 concurrent MoE sessions — on a single consumer GPU.**

Expert Streaming Engine (ESE) is a local inference engine and desktop app built on `ik_llama.cpp` and `llama.cpp`. It puts your NVIDIA GPUs, system RAM, and NVMe SSD to work together through **GPU-Resident Zero-Sync MoE Expert Streaming & Double-Buffered GPU Prefill** (SLRU VRAM expert caching, zero-copy prefill→decode handoff, line-rate UVA/P2P miss gathering, heterogeneous PCIe-aware multi-GPU splitting, Over-RAM `io_uring O_DIRECT` bounce streaming, and multi-sequence `-np 2..4` CUDA Graphs), **ESE FlashKV Phase 6C** (short-context GPU-resident identity pool, hierarchical 2-level super-pages, graduated **`TurboKV`** `turbo4_0`/`turbo3_tcq` `3.88×–4.92×` KV compression, and 3-tier `io_uring SQPOLL` NVMe streaming & prefix caching), **hybrid `SAM` speculative cascades**, and **ESE Studio**. CPU-only packages are available too.

**[Start here →](docs/START_HERE.md)** ·
[v1.9.0 Benchmarks](#measured-benchmarks-v190) ·
[Technical Paper](docs/paper/ese_paper.md) ·
[Meet ESE Studio](#meet-ese-studio) ·
[What can my PC run?](docs/WHAT_CAN_MY_PC_RUN.md) ·
[Downloads](https://github.com/xero00000/expert-streaming-engine/releases)

[![Latest published release](https://img.shields.io/github/v/release/xero00000/expert-streaming-engine)](https://github.com/xero00000/expert-streaming-engine/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/xero00000/expert-streaming-engine/ese-ci.yml?branch=main&label=CI)](https://github.com/xero00000/expert-streaming-engine/actions/workflows/ese-ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

---

## Why ESE?

Holding every MoE expert weight and every token of a 128K–1M KV cache in VRAM hits a wall fast on consumer cards — while traditional host expert offloading stalls on per-layer CPU syncs and `-nkvo` collapses long-context decode to sub-1 tok/s. ESE moves **both** caches onto the GPU inside CUDA Graphs:

| Capability | What it does | Headline result (`v1.9.0`) |
| --- | --- | --- |
| **GPU-Resident MoE Expert Streaming, Multi-Sequence `-np 4`, Heterogeneous Multi-GPU & Over-RAM Direct-IO** | Keeps dense layers + an adaptive GPU expert cache inside CUDA Graphs (`LFU-SLRU` + warp-parallel resolve + Shared-FFN overlap + auto confidence-gated lookahead) across `IQ3`/`IQ4`/`Q4`/`Q8_0`/`F16`/`BF16`, unlocks parallel **`llama-server -np 2..4`** MoE + FlashKV serving, probes per-GPU H2D PCIe bandwidth & budget-aware cache caps on heterogeneous rigs (plus Cross-GPU P2P overflow pooling), reclaims idle prefill + FlashKV staging VRAM in-place via VMM-slack `cuMemMap`, and streams Over-RAM models via a `28–96 MiB` pinned Bounce-Buffer with **Linux `io_uring O_DIRECT` (`COOP_TASKRUN`/`SQPOLL`) + overlapped async bounce lookahead**. | **`115.39–116.72 tok/s`** (`97.6%` of 3-GPU All-VRAM) at 4K and **`186.11 tok/s` aggregate (`1.52×`, `-np 4`)** on single RTX 3080 (`Qwen4-35B`); **`166.90 tok/s` (`1.89×` e2e, `-np 4`)** on `Gemma-4-26B`; **`3.45×–6.98×` faster PP and `1.54×–3.51×` faster TG** on heterogeneous multi-GPU (`1.96×–2.76×` under capped multi-GPU budgets); **`485.28 PP / 23.86 TG`** (`+28.2%` TG, `63.8 MiB` pinned) on `56 GiB Q8_0` (`+10.5%` cold `O_DIRECT` PP, `0` page cache); runs full **`106 GiB BF16`** on a single 10 GB card. |
| **ESE FlashKV Phase 6C (Resident Pool, Super-Pages, Zero-Mask FA & Graduated `TurboKV`)** | Short-context **GPU-resident identity pool** (`100%` hit, `0` misses `<=4K`, seamless transition across `4K`), compact Q8 descriptors (`-48.4%` VRAM) + 2-level hierarchical super-pages (`>128K`) + 1-pass histogram Top-K (`2.46×` faster at 1M), native zero-mask FlashAttention (`-94.8%` host RAM), incremental `kp_l` block-key cache (`-1.87 GiB` VRAM), fused Ampere Tensor Core QSA indexing, and **production `TurboKV` (`-ctk/-ctv turbo4_0` & `turbo3_tcq`)** with full CUDA Graph indirection & FlashKV Sparse integration. | **1,007,088 tokens (1M) at `831.81 tok/s` PP (`20.18 min`, `4.55×` vs `v1.0`) and `61.49 tok/s` TG (`2.35×` vs `v1.0`)** on single 10 GB RTX 3080 (`100%` NIAH); **`turbo4_0` (`3.88×` smaller KV) & `turbo3_tcq` (`4.92×` smaller KV)** achieve **100% 32K RULER (`7/7`)**, **100% 60K/120K NIAH** (`91.52`/`90.59` & `87.08`/`82.64 tok/s` on `Qwen4-35B`, `1/1` CUDA Graph), and **`+0.07%–0.31%` PPL delta** vs dense `f16`. |
| **Non-Blocking FlashKV Prefix Cache, Async `io_uring SQPOLL` NVMe Sparse & Batched V4.1 Engram** | Non-blocking background server prefix-cache ingest + RAM-0 async NVMe spill (`1.51×–3.19×` lower main-thread stall, `0.04 ms` dedup) over 3-tier `io_uring O_DIRECT NOCOW` (`SQPOLL`), 100%-NVMe Sparse Top-K live streaming (`--flash-kv-host-mib 1 --flash-kv-sparse`) with `26.7 MiB` pinned page LRU + AVX2 Quest scoring, plus `128`-entry `FIXED_FILE` batched `io_uring` DeepSeek-V4.1 Engram sidecar streaming (`1.78×–3.12×` faster cold-NVMe reads, up to `165.7K rows/s`). | **`8.02×` faster 100%-SSD 60K decode on `Qwen4-35B` (`5.44 -> 43.65 tok/s`, beating stock `ik_llama` RAM/VRAM `40.39` from NVMe!)**, **`5.11×` on `Gemma-4-26B` (`4.27 -> 21.80 tok/s`)**, **`3.19×` lower server prefix-save stall**, and **`8.7×–49.4×` faster warm TTFT** (up to `1,680 MiB/s` NVMe restore, `100%` NIAH PASS). |
| **Linear-Time `SAM`, Hybrid Two-Stage Speculative Cascades & ESE Studio** | Online `O(N)` Suffix Automaton (`--spec-type sam`, `0 MiB` VRAM) with **hybrid two-stage cascades (`SAM -> MTP / DFlash / DSpark / Draft`)** that capture exact structural spans in `<0.3 ms` CPU and seamlessly fall back to neural drafting on novel prose with zero throttling, `--swa-compress`, universal GPU greedy argmax, and ESE Studio with TurboKV, SAM, and concurrent MoE controls. | **`98.09 tok/s` (`3.13×`, `100%` exact parity)** on code refactoring and **`54.12 tok/s` (`1.71×`, `+74.2%` vs standalone `SAM`)** on novel prose via `SAM -> MTP` (`Qwen3.8-27B`); **`282.62 tok/s` at 4K** (`2.49×`) and **`175.19 tok/s` at 60K** (**`4.34×`** vs stock `ik_llama`, `100%` NIAH) via `SAM` on single RTX 3080 `Qwen4-35B`. |

---

## Measured Benchmarks (v1.9.0)

All runs below used greedy decoding (`-fa on --temp 0 --seed 42 --ignore-eos`) on a Ryzen 9 5950X with 46 GiB DDR4 and three heterogeneous NVIDIA GPUs: RTX 3060 Ti 8 GB (PCIe x4, 2.8 GB/s), RTX 2080 SUPER 8 GB (PCIe x1, 0.75 GB/s), and RTX 3080 10 GB (PCIe 4.0 x16, 23.4 GB/s). Matched multi-system `f16` KV baselines (`ESE` vs. Stock `ik_llama.cpp` `acb18b1da8` vs. Mainline `llama.cpp` `b12973`), 3-run spreads, Perplexity, 32K RULER, 32K LongBench, and `120K` ablations are in the [Technical Paper](docs/paper/ese_paper.md); full `v1.9.0` Phase 1–5 tables (Short-Context Resident Pool, `-np 2..4` Concurrent MoE, Graduated `TurboKV`, Over-RAM Direct-IO + Async Bounce Lookahead, and Hybrid `SAM` Cascades) are in the [v1.9.0 release notes](docs/releases/v1.9.0.md) and [Reference Benchmarks](docs/ESE_BENCHMARKS.md).

### 1. Single 10 GB RTX 3080 — `Qwen4-35B-A3B` Complete 4K → 1M (1,007,088 Tokens)

`CUDA_VISIBLE_DEVICES=2` only (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `14 GiB` weights + `11.5 GiB` streamed Engram table). Needle `EMERALD-9472-FALCON` buried at 50% prompt depth (up to **503,544 tokens deep** at 1M). Rows 60K, 120K, 250K, and 1M compare matched `-n 64` decode (`-ub 512`, `--expert-vram-cache-mib 8192`); 509K reports `-n 256` as noted.

| Prompt Context (Allocated) | KV Type | Stock `ik_llama` `-cmoe` | ESE v1.0.0 (TG · PP / TTFT) | **ESE v1.9.0 (TG · PP / TTFT)** | Expanded Slots / Hit | NIAH |
| --- | :---: | ---: | ---: | ---: | ---: | :---: |
| **4K** (`-c 4096–8192`, Resident Pool) | `q4_0` / `f16` | *(OOM `-ngl 999`)* | `109.92` / `113.9` steady | **`115.39 TG` (`100%` KV hit) · `793.69–988.47 PP`** *(`116.72 TG` VRAM peak; `282.62 TG` w/ `SAM`; `186.11 TG` at `-np 4`)* | **`5,732`** (`97.7%` hit, `0` KV misses) | — |
| **60K** (`59,368` / `-c 65536`) | `q4_0` | `40.39 tok/s` (`f16`) | `91.21 TG` · `999.14 PP` (`f16`) | **`103.05 tok/s TG` · `1,180.66 tok/s PP` (`50.3 s`)** *(`175.19 TG` w/ `SAM`; `91.52`/`87.08 TG` w/ `turbo4_0`/`turbo3_tcq`)* | **`5,690`** (`93.1%` hit, `99.8%` KV) | **PASS** |
| **120K** (`118,648` / `-c 131072`) | `q4_0` | `37.09 tok/s` (`f16`) | `82.09 TG` · `807.09 PP` (`f16`) | **`101.79 tok/s TG` · `1,170.99 tok/s PP` (`101.3 s`)** *(`108.08 TG` w/ `SAM`; `90.59`/`82.64 TG` w/ `turbo4_0`/`turbo3_tcq`)* | **`5,600`** (`92.5%` hit, `99.7%` KV) | **PASS** |
| **250K** (`254,488` / `-c 262144`) | `q4_0` | **OOM** (`f16`) | `66.72 TG` · `682.22 PP` (`6.2 min`) | **`88.58 tok/s TG` · `1,126.50 tok/s PP` (`3.77 min`)** | **`5,450`** (`91.7%` hit, `99.6%` KV) | **PASS** |
| **509K** (`508,888` / `-c 524288`) | `q4_0` | `27.75 tok/s` | `44.53 TG` · `407.96 PP` (`20.8 min`) | **`85.22 tok/s TG` (`-n 256`)\* · `1,011.00–1,018.30 tok/s PP` (`8.33–8.39 min`)** | **`5,165`** (`92.9%` hit, `99.8%` KV) | **PASS** |
| **1M** (`1,007,088` / `-c 1048576`) | `q4_0` | **OOM** (`q4_0`) | `26.16 TG` · `182.88 PP` (`91.8 min`) | **`61.49 tok/s TG` · `831.81 tok/s PP` (`20.18 min`)** | **`4,579`** (`88.6%` hit, `99.4%` KV) | **PASS** |

*\*509K TG (`85.22 tok/s`, `~103.5 tok/s` steady-state on tokens 65–256) was measured at `-n 256` (short `-n 64` recorded `1,018.30 PP` / `55.67 TG` due to one-time cold-miss + graph-capture ramp in the 64-token window).*

### 2. New in `v1.9.0` — Concurrent MoE Serving (`-np 4`), Graduated `TurboKV`, Over-RAM Direct-IO & Hybrid `SAM` Cascades

| Feature & Test Configuration | Baseline | **ESE `v1.9.0`** | Key Metric & Quality Gate |
| --- | ---: | ---: | --- |
| **Parallel MoE Serving (`-np 4`, Single RTX 3080)** · `Qwen4-35B` VRAM KV / FlashKV | `122.19` / `118.27 TG` (`-np 1`) | **`186.11` / `146.05 tok/s` agg TG** | **`1.52×`** / **`1.23×`**, `4/4` CUDA Graphs, `100%` `-np 2 == -np 4` exact |
| **Parallel MoE Serving (`-np 4`, Single RTX 3080)** · `Gemma-4-26B` `f16` FlashKV | `63.75` e2e · `93.20 TG` (`-np 1`) | **`120.62` e2e · `166.90 tok/s` agg TG** | **`1.89×` e2e / `1.79×` TG**, `92.5%` expert hit, `95.8%` FlashKV hit |
| **Budget-Aware Multi-GPU + Resident Pool (`4K`)** · `Qwen4-35B` 2-GPU `0,2` / 3-GPU `0,1,2` | `55.56` / `30.92 TG` (`v1.8.0`) | **`109.12` / `85.28 tok/s` TG** | **`1.96×`** / **`2.76×`**, `100.0%` KV hit (`0` misses), `1/1` Graph on every GPU |
| **Graduated `TurboKV` (`turbo4_0` / `turbo3_tcq`)** · `Qwen4-35B` 32K RULER + 60K/120K NIAH | `1,280 / 2,560 MiB` (`f16` host KV) | **`330 / 660 MiB` (`3.88×`) · `260 / 520 MiB` (`4.92×`)** | **100% 32K RULER (`7/7`)**, **100% 60K/120K NIAH**, `+0.07%–0.31%` PPL, `1/1` Graph |
| **Over-RAM `56 GiB Q8_0` Bounce + `io_uring O_DIRECT`** · Single RTX 3080 (`63.8 MiB` pinned) | `401.30 PP · 18.61 TG` (`v1.8` no-LA) | **`485.28 PP · 23.86 TG`** (0 flags) · **`+10.5%` cold `O_DIRECT` PP** | **`+20.9%` PP / `+28.2%` TG**, `66.65 GiB` (`47,262` `O_DIRECT` reads, `0` page cache), `100%` parity |
| **Hybrid `SAM -> MTP` Cascade** · `Qwen3.8-27B` Code Refactoring / Novel Prose | `31.30` / `31.67 TG` (non-spec) | **`98.09` (`3.13×`) / `54.12 tok/s` (`1.71×`)** | **`+50.4%`** over `MTP` on code (`100%` exact parity), **`+74.2%`** over `SAM` on prose |

### 3. Multi-GPU Head-to-Head — FlashKV Phase 6C Sparse vs All-VRAM vs Host-KV (`-nkvo`) vs Stock `ik_llama.cpp`

| Model & Prompt Context | Stock `ik_llama` All-VRAM | Stock / ESE Host-KV (`-nkvo`) | ESE All-VRAM | **ESE Phase 6C Sparse** | Speedup | NIAH |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Gemma-4-26B IQ4_XS** · **20K** (`f16`) | 91.66 tok/s (`7,040 MiB`) | — | 101.68 tok/s (`940 MiB`\*) | **105.39 tok/s** (`804 MiB`\*) | **+15.0% vs stock** | **PASS** |
| **Gemma-4-26B IQ4_XS** · **60K** (`f16`) | **OOM** (`14,080 MiB`) | 0.14 / 1.13 tok/s | 81.56 tok/s (`1,580 MiB`\*) | **108.25 tok/s** (`1,228 MiB`\*) | **+32.7% vs VRAM · 773× vs stock `-nkvo`** | **PASS** |
| **Gemma-4-26B IQ4_XS** · **120K** (`f16`) | **OOM** (`28,160 MiB`) | TIMEOUT (>900s) | 58.30 tok/s (`2,860 MiB`\*) | **96.27 tok/s** (`2,076 MiB`\*) | **+65.1% vs VRAM** | **PASS** |
| **Gemma-4-26B IQ4_XS** · **200K** (`f16`) | **OOM** (`56,320 MiB`) | — | **OOM** (`5,420 MiB`\*) | **87.94 tok/s** (`3,772 MiB`\*, 99.8% hit) | **Runs where VRAM OOMs** | **PASS** |
| **Qwen3.8-27B Q4_K_M** · **60K** (`f16`) | 22.11 tok/s (`4,246 MiB`) | — | 22.41 tok/s (`4,246 MiB`) | **25.89 tok/s** (`1,430 MiB`, 99.8% hit) | **+17.1% vs stock** | **PASS** |
| **Qwen3.8-27B Q4_K_M** · **120K** (`f16`) | **OOM** (`8,342 MiB`; `q4_0`: 16.37) | TIMEOUT (>900s both) | **OOM** (`q4_0`: 16.61) | **24.51 tok/s** (`2,454 MiB` full `f16`) | **+49.7% vs stock `q4_0`** | **PASS** |
| **Qwen4-35B IQ3_XXS** · **60K** (`f16`) | — | — | 48.14 tok/s (`1,503 MiB`) | **103.84 tok/s** (`607 MiB`, 99.8% hit) | **2.16× (+115.7%) vs VRAM** | **PASS** |
| **Qwen4-35B IQ3_XXS** · **250K** (`f16`) | — | — | 16.27 tok/s (`5,823 MiB`) | **65.53 tok/s** (`1,999 MiB`, 99.6% hit) | **4.03× (+302.8%) vs VRAM** | **PASS** |

*\*Gemma-4 ESE runs include `--swa-compress` (compacting 25 sliding-window layers from `n_ctx` down to the 1,024-token window). On heterogeneous multi-GPU rigs (`Gemma-4-26B Q8_0` `27 GiB`), PCIe Bandwidth-Aware Splitting keeps slow-PCIe GPUs 100%-resident (`0` slow misses) and lifts throughput **`6.98×` PP / `3.51×` TG** (`40.78 -> 284.73 PP`, `19.82 -> 69.53 TG`) on `1,2`, **`3.45×` PP / `1.54×` TG** (`142.55 -> 491.25 PP`, `45.56 -> 70.05 TG`) on `0,2`, and **`3.94×` PP / `+12.2%` TG** (`69.14 -> 272.09 PP`, `63.76 -> 71.55 TG`) on `0,1,2`.*

---

## Meet ESE Studio

Your model library, local chat, FlashKV / TurboKV / SAM controls, concurrent multi-session serving, and measured tuning tools in one desktop app.

![ESE Studio model library, showing model information and launch controls](docs/images/ese-studio-models.jpg)

- **Find your next model.** Search the Hugging Face GGUF Model Hub or add your existing model folder. See hardware-fit recommendations before downloading.
- **Talk to it locally.** Launch supported dense and MoE models with one click (1, 2, or 4 parallel sessions) and keep conversation history on your own machine.
- **Find settings worth keeping.** The Config Sweeper runs real launches (including `turbo4_0` KV and `SAM` speculation), verifies throughput, and saves working profiles.

<details>
<summary>See the chat and configuration screens</summary>

### Local chat

![ESE Studio chat screen before a model is started](docs/images/ese-studio-chat.jpg)

### Configuration sweeper

![ESE Studio configuration sweeper](docs/images/ese-studio-config-sweeper.jpg)

These are actual interface captures. The empty chat screen shows the starting state; it is not a generated conversation or performance demonstration.

</details>

---

## Start Here

### Desktop Installers (ESE Studio + Launcher + Native Runtime)

1. **Choose your package** from the [v1.9.0 release page](https://github.com/xero00000/expert-streaming-engine/releases/tag/v1.9.0) using the [installation guide](docs/install.md).
2. **Add a model** via Studio's Model Hub or point Studio at an existing GGUF folder.
3. **Start chatting** — or follow the [beginner guide](docs/START_HERE.md) for your first launch.

**Release:** the v1.9.0 desktop installers include ESE Studio, the launcher and matching native runtimes. Get the packages and checksums from the [versioned release page](https://github.com/xero00000/expert-streaming-engine/releases/tag/v1.9.0). Always verify checksums for the exact version you download.

| Your system | v1.9.0 package |
| --- | --- |
| Windows x64 | `ESE-Studio_1.9.0_windows-x64-setup.exe` or MSI; both include CPU and CUDA runtimes |
| Linux x86_64, CPU | `ESE-Studio_1.9.0_linux-x86_64_cpu.AppImage`, DEB or RPM |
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

Combine **GPU-Resident Zero-Sync MoE Expert Streaming**, **FlashKV Phase 6C**, **`TurboKV`**, **Parallel `-np 4` Serving**, and **Hybrid `SAM` Speculative Cascades** directly with `llama-cli` / `llama-server`:

```bash
# Large MoE model on a single GPU with TurboKV 4-bit (3.88x smaller KV) + FlashKV Sparse:
llama-cli -m moe-model.gguf -c 131072 -ngl 999 -cmoe -fa on \
  -ctk turbo4_0 -ctv turbo4_0 --expert-vram-cache-mib 6144 --flash-kv-stream --flash-kv-sparse

# Parallel 4-session MoE + FlashKV server on a single GPU:
llama-server -m moe-model.gguf -c 32768 -np 4 -ngl 999 -cmoe -fa on \
  --expert-vram-cache-mib 6144 --flash-kv-stream --flash-kv-sparse

# Hybrid two-stage SAM -> MTP (or SAM -> DFlash) speculative cascade:
llama-server -m model-with-mtp.gguf -c 32768 -ngl 999 -fa on \
  --spec-type sam:n_max=6,n_min=2 --spec-type mtp:n_max=2,p_min=0.0 --spec-ckpt-mode per-step

# 3-tier NVMe prefix cache + 100%-NVMe Sparse KV streaming:
llama-server -m model.gguf -c 131072 -ngl 999 -fa on \
  --flash-kv-dir /path/to/nvme-cache --flash-kv-stream --flash-kv-sparse --flash-kv-host-mib 1
```

Windows source users can use `ese.cmd`; installed Windows packages include `ese.exe`. See the [engineering guide](docs/ENGINEERING_GUIDE.md) for build requirements, native controls, API access, and tuning.

---

## A Few Things to Know

- **Real hardware matters.** Every benchmark above was measured on specific hardware and quants — use `ese plan` and Studio's Config Sweeper to measure your own PC. See the [Technical Paper](docs/paper/ese_paper.md), [reference benchmarks](docs/ESE_BENCHMARKS.md), and [v1.9.0 release notes](docs/releases/v1.9.0.md).
- **Local chat stays local.** Model searches and downloads contact Hugging Face; update checks contact GitHub. Optional benchmark sharing is off by default and sends sanitized summaries only, never prompts or responses.
- **Platform qualification.** Linux CPU and Linux NVIDIA CUDA are tested end-to-end; Windows CPU installation and fallback pass locally, while physical Windows NVIDIA inference, AMD/Intel GPUs, and macOS remain unqualified. [Check your PC](docs/WHAT_CAN_MY_PC_RUN.md).

## Go Deeper

[Technical Paper](docs/paper/ese_paper.md) ·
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
