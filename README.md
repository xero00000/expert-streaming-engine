<picture>
  <source media="(max-width: 600px)" srcset="docs/brand/ese-hero-mobile.svg">
  <img src="docs/brand/ese-hero.svg" alt="ESE — Bigger AI. The PC you already own. Put your SSD, RAM and GPU to work together." width="1280">
</picture>

# ESE · Bigger AI. Million-Token Context. The PC You Already Own.

**Run larger MoE models faster than 3-GPU All-VRAM (up to 103% at 4K) — and up to 1M-token contexts — on a single consumer GPU.**

Expert Streaming Engine (ESE) is a local inference engine and desktop app built on `ik_llama.cpp` and `llama.cpp`. It puts your NVIDIA GPUs, system RAM, and NVMe SSD to work together through **GPU-Resident Zero-Sync MoE Expert Streaming & Double-Buffered GPU Prefill** (SLRU VRAM expert caching, zero-copy prefill→decode handoff, line-rate UVA miss gathering, and multi-token speculative decode inside CUDA Graphs), **ESE FlashKV Phase 6B** (compact Q8 sparse descriptors, 64-SM multi-block Top-K, live RAM/NVMe KV streaming, and 3-tier `io_uring` NVMe prefix caching), **universal speculative decoding**, and **ESE Studio**. CPU-only packages are available too.

**[Start here →](docs/START_HERE.md)** ·
[v1.0.0 Benchmarks](#measured-benchmarks-v100) ·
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

| Capability | What it does | Headline result |
| --- | --- | --- |
| **GPU-Resident MoE Expert Streaming, LFU-SLRU & Post-Prefill VRAM Reclamation (v0.9.0–v1.0.0)** | Keeps dense layers + an adaptive GPU expert cache inside CUDA Graphs (`LFU-SLRU` + Shared-FFN overlap), reuses the slab for double-buffered GPU prefill, and reclaims idle prefill + FlashKV staging VRAM via `cudaMallocAsync` D2D resize (`+379–2,341 MiB`, 0 PCIe) + opt-in lookahead prefetch (`-cmoe --expert-vram-cache-mib N`). | **4.48× faster than Mainline `llama.cpp`** and **4.13× faster than Stock `ik_llama.cpp`** on `Gemma-4-26B` (`117.91` vs. `26.3` / `28.57` tok/s, matched `f16` KV); **2.59× faster than Mainline** on `Qwen4-35B-A3B` (`124.30` vs. `47.9` tok/s at `4K`; `104.44` tok/s at `120K`). |
| **ESE FlashKV Phase 6B, Zero-Mask FlashAttention & Fused Tensor Core QSA (v0.8.0–v1.4.0)** | Compact Q8 sparse descriptors (`-48.4%` VRAM), 64-SM multi-block Top-K (`49.1×` faster resolve at 1M), native zero-mask implicit causal FlashAttention (`-94.8%` host compute RAM), incremental `kp_l` block-key cache (`-1.87 GiB` VRAM at 1M), fused Ampere Tensor Core `ggml_indexer_topk` + early-exit radix Top-K, and `O(1)` identity KV layout (`--flash-kv-stream --flash-kv-sparse`). | **1,007,088 tokens (1M, `-ub 512`) at 817.19–824.80 tok/s PP (`20.35–20.54 min`, `4.47×–4.51×` vs `v1.0`) and 48.18 tok/s TG** (and **509K at `1,016.47 tok/s` PP / `76.38 tok/s` TG**) on a single 10 GB RTX 3080 (`100%` NIAH), **100% 32K RULER** (`7/7`), **100% 32K LongBench** (`3/3`), **`<0.15%` PPL delta** (`1.9443` vs. `1.9415`), and up to **4.03× faster than All-VRAM KV**. |
| **FlashKV Prefix Cache & NVMe Live Streaming** | 3-tier `io_uring O_DIRECT NOCOW` NVMe/RAM paged prefix cache (`--flash-kv-dir`) plus NVMe swap streaming (`--flash-kv-host-mib`) when KV exceeds system RAM, alongside `io_uring` Engram streaming (`--ngram-file`). | **8.7×–49.4× faster TTFT** (up to 1,680 MiB/s NVMe restore, 100% bit-exact); cuts KV VRAM **13.75×** and RAM **9.17×** with bit-exact parity. |
| **Universal Optimizations & ESE Studio** | `--swa-compress` (7.5× smaller SWA KV), universal GPU greedy argmax, 2.3× model-universal speculative decoding, and a desktop app for Hugging Face discovery, local chat, and measured sweeps. | **+15% to +303%** over upstream `ik_llama.cpp` across Gemma-4, Qwen3.8, and Qwen4 architectures. |

---

## Measured Benchmarks (v1.0.0)

All runs below used greedy decoding (`-fa on --temp 0 --seed 42 --ignore-eos`) on a Ryzen 9 5950X with 46 GiB DDR4 and three heterogeneous NVIDIA GPUs: RTX 3060 Ti 8 GB (PCIe x4, 2.8 GB/s), RTX 2080 SUPER 8 GB (PCIe x1, 0.75 GB/s), and RTX 3080 10 GB (PCIe 4.0 x16, 23.4 GB/s). Matched multi-system `f16` KV baselines (`ESE` vs. Stock `ik_llama.cpp` `acb18b1da8` vs. Mainline `llama.cpp` `b12973`), 3-run spreads, Perplexity, 32K RULER, 32K LongBench, and `120K` ablations are in the [Technical Paper](docs/paper/ese_paper.md) and [v1.0.0 release notes](docs/releases/v1.0.0.md). Historical release logs are in [v0.9.0](docs/releases/v0.9.0.md), [v0.8.0](docs/releases/v0.8.0.md), and [v0.7.0](docs/releases/v0.7.0.md).

### 1. Single 10 GB RTX 3080 — `Qwen4-35B-A3B` Complete 4K → 1M (1,007,088 Tokens)

`CUDA_VISIBLE_DEVICES=2` only (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `14 GiB` weights + `11.5 GiB` streamed Engram table). Needle `EMERALD-9472-FALCON` buried at 50% prompt depth (up to **503,544 tokens deep** at 1M). All 60K–1M rows compare matched `-n 64` decode (`-n 128` at 4K; steady-state TG excludes the one-time `40–134 ms` post-prefill VRAM resize).

| Prompt Context (Allocated) | KV Type | Stock `ik_llama` `-cmoe` | ESE v0.8.0 (TG / PP · TTFT) | **ESE v0.9.0 (TG / Steady · PP · TTFT)** | Expanded Slots / Hit | NIAH |
| --- | :---: | ---: | ---: | ---: | ---: | :---: |
| **4K** (`-c 4096`, `-n 128`) | `f16` | *(OOM `-ngl 999`)* | 123.09 tok/s | **109.92** / **113.9 tok/s** | `5,197` (`92.5%` hit) | — |
| **60K** (`59,368` / `-c 65536`) | `f16` | 40.39 tok/s | 98.38 / 992.48 (`59.8 s`) | **91.21** / **97.5** · **999.14 tok/s** (`59.4 s`) | `5,118` (`92.3%` hit) | **PASS** |
| **120K** (`118,648` / `-c 131072`) | `f16` | 37.09 tok/s | 89.89 / 867.20 (`136.8 s`) | **82.09** / **87.2** · **807.09 tok/s** (`147.0 s`) *(94.74 @ `-n 256`)* | `4,874` (`90.5%` · `92.8%`) | **PASS** |
| **250K** (`254,488` / `-c 262144`) | `f16` | **OOM** (`f16`) | — *(65.61 @ `q4_0`)* | **64.06** / **70.3** · **615.09 tok/s** (`6.9 min`) *(66.72 / 682.22 @ `q4_0`)* | `4,766` (`88.3%` · `36,444×` KV) | **PASS** |
| **509K** (`508,888` / `-c 524288`) | `q4_0` | 27.75 tok/s | 56.00 / 422.20 (`20.1 min`) | **44.53** / **47.0** · **407.96 tok/s** (`20.8 min`) *(**v1.4.0: `76.38 TG` · `1,016.47 PP` / `8.34 min`**)* | `4,141` (`83.1%` · v1.4 `4,894 / 90.7%`) | **PASS** |
| **1M** (`1,007,088` / `-c 1048576`) | `q4_0` | **OOM** (`q4_0`) | 32.34 / 180.53 (`93.0 min`) | **26.16** / **27.7** · **182.88 tok/s** (`91.8 min`) *(**v1.4.0 `-ub 512`: `48.18 TG` · `817.19 PP` / `20.54 min`**)* | `2,710` (`77.3%` · v1.4 `4,250 / 88.7%`) | **PASS** |

*On the same single 10 GB RTX 3080, 32K **RULER** (`MK-NIAH`, `MQ-NIAH`, `VT-4hop`, `AGG-Freq`) scores **100.0% (7/7)** on both Dense `f16` and ESE FlashKV Phase 6B Sparse `f16` (**90.1 tok/s** vs `63.6 tok/s`), and **`Gemma-4-26B-A4B IQ4_XS`** (`f16` KV) reaches **96.60 tok/s** (`100.2` steady) at 4K and **82.05 tok/s** (`-n 64`, `94.7%` zero-stall lookahead hit) / **88.24 tok/s** (`-n 256`, `92.1%` hit) at **120K** (**NIAH PASS**).*

### 2. Multi-GPU Head-to-Head — FlashKV Phase 6 Sparse vs All-VRAM vs Host-KV (`-nkvo`) vs Stock `ik_llama.cpp`

| Model & Prompt Context | Stock `ik_llama` All-VRAM | Stock / ESE Host-KV (`-nkvo`) | ESE All-VRAM | **ESE Phase 6 Sparse** | Speedup | NIAH |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Gemma-4-26B IQ4_XS** · **20K** (`f16`) | 91.66 tok/s (`7,040 MiB`) | — | 101.68 tok/s (`940 MiB`\*) | **105.39 tok/s** (`804 MiB`\*) | **+15.0% vs stock** | **PASS** |
| **Gemma-4-26B IQ4_XS** · **60K** (`f16`) | **OOM** (`14,080 MiB`) | 0.14 / 1.13 tok/s | 81.56 tok/s (`1,580 MiB`\*) | **108.25 tok/s** (`1,228 MiB`\*) | **+32.7% vs VRAM · 773× vs stock `-nkvo`** | **PASS** |
| **Gemma-4-26B IQ4_XS** · **120K** (`f16`) | **OOM** (`28,160 MiB`) | TIMEOUT (>900s) | 58.30 tok/s (`2,860 MiB`\*) | **96.27 tok/s** (`2,076 MiB`\*) | **+65.1% vs VRAM** | **PASS** |
| **Gemma-4-26B IQ4_XS** · **200K** (`f16`) | **OOM** (`56,320 MiB`) | — | **OOM** (`5,420 MiB`\*) | **87.94 tok/s** (`3,772 MiB`\*, 99.8% hit) | **Runs where VRAM OOMs** | **PASS** |
| **Qwen3.8-27B Q4_K_M** · **60K** (`f16`) | 22.11 tok/s (`4,246 MiB`) | — | 22.41 tok/s (`4,246 MiB`) | **25.89 tok/s** (`1,430 MiB`, 99.8% hit) | **+17.1% vs stock** | **PASS** |
| **Qwen3.8-27B Q4_K_M** · **120K** (`f16`) | **OOM** (`8,342 MiB`; `q4_0`: 16.37) | TIMEOUT (>900s both) | **OOM** (`q4_0`: 16.61) | **24.51 tok/s** (`2,454 MiB` full `f16`) | **+49.7% vs stock `q4_0`** | **PASS** |
| **Qwen4-35B IQ3_XXS** · **60K** (`f16`) | — | — | 48.14 tok/s (`1,503 MiB`) | **103.84 tok/s** (`607 MiB`, 99.8% hit) | **2.16× (+115.7%) vs VRAM** | **PASS** |
| **Qwen4-35B IQ3_XXS** · **250K** (`f16`) | — | — | 16.27 tok/s (`5,823 MiB`) | **65.53 tok/s** (`1,999 MiB`, 99.6% hit) | **4.03× (+302.8%) vs VRAM** | **PASS** |

*\*Gemma-4 ESE runs include `--swa-compress` (compacting 25 sliding-window layers from `n_ctx` down to the 1,024-token window). On Qwen3.8, `--flash-kv-sparse` runs across all 16 full-attention layers including 6 layers on a PCIe x1 (`0.75 GB/s`) link.*

---

## Meet ESE Studio

Your model library, local chat, FlashKV controls, and measured tuning tools in one desktop app.

![ESE Studio model library, showing model information and launch controls](docs/images/ese-studio-models.jpg)

- **Find your next model.** Search the Hugging Face GGUF Model Hub or add your existing model folder. See hardware-fit recommendations before downloading.
- **Talk to it locally.** Launch supported models with one click and keep conversation history on your own machine.
- **Find settings worth keeping.** The Config Sweeper runs real launches, verifies throughput, and saves working profiles.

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

1. **Choose your package** from the [v1.4.0 release page](https://github.com/xero00000/expert-streaming-engine/releases/tag/v1.4.0) using the [installation guide](docs/install.md).
2. **Add a model** via Studio's Model Hub or point Studio at an existing GGUF folder.
3. **Start chatting** — or follow the [beginner guide](docs/START_HERE.md) for your first launch.

**Release:** the v1.4.0 desktop installers include ESE Studio, the launcher and matching native runtimes. Get the packages and checksums from the [versioned release page](https://github.com/xero00000/expert-streaming-engine/releases/tag/v1.4.0). Always verify checksums for the exact version you download.

| Your system | v1.4.0 package |
| --- | --- |
| Windows x64 | `ESE-Studio_1.4.0_windows-x64-setup.exe` or MSI; both include CPU and CUDA runtimes |
| Linux x86_64, CPU | `ESE-Studio_1.4.0_linux-x86_64_cpu.AppImage`, DEB or RPM |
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

Combine **GPU-Resident Zero-Sync MoE Expert Streaming** and **FlashKV Phase 6 Sparse KV** directly with `llama-cli` / `llama-server`:

```bash
# Large MoE model on a single GPU (auto-fits GPU-resident SLRU expert cache + FlashKV):
llama-cli -m moe-model.gguf -c 131072 -ngl 999 -cmoe -fa on \
  --expert-vram-cache-mib 6144 --flash-kv-stream --flash-kv-sparse

# Gemma-4 long context on a single 10 GB GPU (SWA compression + FlashKV + GPU experts):
llama-cli -m gemma-4-26B-A4B.gguf -c 131072 -ngl 999 -cmoe -fa on \
  --expert-vram-cache-mib 6144 --swa-compress --flash-kv-stream --flash-kv-sparse

# 3-tier NVMe prefix cache + NVMe live KV spill when KV exceeds system RAM:
llama-server -m model.gguf -c 131072 -ngl 999 -fa on \
  --flash-kv-dir /path/to/nvme-cache --flash-kv-stream --flash-kv-host-mib 4096
```

Windows source users can use `ese.cmd`; installed Windows packages include `ese.exe`. See the [engineering guide](docs/ENGINEERING_GUIDE.md) for build requirements, native controls, API access, and tuning.

---

## A Few Things to Know

- **Real hardware matters.** Every benchmark above was measured on specific hardware and quants — use `ese plan` and Studio's Config Sweeper to measure your own PC. See the [Technical Paper](docs/paper/ese_paper.md), [reference benchmarks](docs/ESE_BENCHMARKS.md), and [v1.4.0 release notes](docs/releases/v1.4.0.md).
- **Local chat stays local.** Model searches and downloads contact Hugging Face; update checks contact GitHub. Optional benchmark sharing is off by default and sends sanitized summaries only, never prompts or responses.
- **Platform qualification.** Linux CPU and Linux NVIDIA CUDA are tested end-to-end; Windows CPU installation and fallback pass locally, while physical Windows NVIDIA inference, AMD/Intel GPUs, and macOS remain unqualified. [Check your PC](docs/WHAT_CAN_MY_PC_RUN.md).

## Go Deeper

[Technical Paper](docs/paper/ese_paper.md) ·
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
