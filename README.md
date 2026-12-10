<picture>
  <source media="(max-width: 600px)" srcset="docs/brand/ese-hero-mobile.svg">
  <img src="docs/brand/ese-hero.svg" alt="ESE — Bigger AI. The PC you already own. Put your SSD, RAM and GPU to work together." width="1280">
</picture>

# ESE · Bigger AI. Million-Token Context. The PC You Already Own.

**Run larger MoE models faster than 3-GPU All-VRAM (up to 103% at 4K) — and up to 1M-token contexts — on a single consumer GPU.**

Expert Streaming Engine (ESE) is a local inference engine and desktop app built on `ik_llama.cpp` and `llama.cpp`. It puts your NVIDIA GPUs, system RAM, and NVMe SSD to work together through **GPU-Resident Zero-Sync MoE Expert Streaming & Double-Buffered GPU Prefill** (SLRU VRAM expert caching, zero-copy prefill→decode handoff, line-rate UVA miss gathering, and multi-token speculative decode inside CUDA Graphs), **ESE FlashKV Phase 6B** (compact Q8 sparse descriptors, 64-SM multi-block Top-K, live RAM/NVMe KV streaming, and 3-tier `io_uring` NVMe prefix caching), **universal speculative decoding**, and **ESE Studio**. CPU-only packages are available too.

**[Start here →](docs/START_HERE.md)** ·
[v0.8.0 Benchmarks](#measured-benchmarks-v080) ·
[Meet ESE Studio](#meet-ese-studio) ·
[What can my PC run?](docs/WHAT_CAN_MY_PC_RUN.md) ·
[Downloads](https://github.com/xero00000/expert-streaming-engine/releases)

[![Latest published release](https://img.shields.io/github/v/release/xero00000/expert-streaming-engine)](https://github.com/xero00000/expert-streaming-engine/releases/latest)
[![CI](https://img.shields.io/github/actions/workflows/ese-ci.yml/badge.svg?branch=main)](https://github.com/xero00000/expert-streaming-engine/actions/workflows/ese-ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

---

## Why ESE?

Holding every MoE expert weight and every token of a 128K–1M KV cache in VRAM hits a wall fast on consumer cards — while traditional host expert offloading stalls on per-layer CPU syncs and `-nkvo` collapses long-context decode to sub-1 tok/s. ESE moves **both** caches onto the GPU inside CUDA Graphs:

| Capability | What it does | Headline result |
| --- | --- | --- |
| **GPU-Resident MoE Expert Streaming & Double-Buffered GPU Prefill (v0.8.0)** | Reuses the SLRU expert VRAM slab during prefill (Top-`R` pinned residents + ping-pong `cudaMemcpyAsync` + cross-layer lookahead), hands off to decode in `< 1 µs` with zero extra DMA, and supports multi-token speculative decode (`n_tokens = 1..16`) inside CUDA Graphs (`-cmoe --expert-vram-cache-mib N`). | **123.09 tok/s** on a single 10 GB RTX 3080 for `Qwen4-35B-A3B` at 4K (**102.9% of 3-GPU 26 GB All-VRAM**), **98.38 tok/s TG / 992.48 tok/s PP** at 60K (**2.44×** stock TG, **1.98×** v0.7.0 PP), **225.15 tok/s** speculative (`ngram-mod`), and **111.50 / 85.51 tok/s** on `Gemma-4-26B` at 4K / 120K. |
| **ESE FlashKV Phase 6B & Zero-Scratch QKV FlashAttention (v0.8.0)** | Compact Q8 sparse descriptors (`-48.4%` VRAM), 64-SM multi-block Top-K (`49.1×` faster resolve at 1M), native zero-scratch `Q4_0`/`Q8_0` FlashAttention prefill (`2,048 MiB` reclaimed at 1M), and bit-exact all-`-inf` mask-tile skipping (`--flash-kv-stream --flash-kv-sparse`). | **1,007,088 tokens (1M) at 32.34 tok/s TG / 180.53 tok/s PP** on a single 10 GB RTX 3080 (**+43.2% TG, -36.1 min TTFT vs v0.7.0**, 100% NIAH recall), **56.00 tok/s** at 509K (**2.02×** stock), and up to **4.03× faster than All-VRAM KV** at 250K. |
| **FlashKV Prefix Cache & NVMe Live Streaming** | 3-tier `io_uring O_DIRECT NOCOW` NVMe/RAM paged prefix cache (`--flash-kv-dir`) plus NVMe swap streaming (`--flash-kv-host-mib`) when KV exceeds system RAM, alongside `io_uring` Engram streaming (`--ngram-file`). | **8.7×–49.4× faster TTFT** (up to 1,680 MiB/s NVMe restore, 100% bit-exact); cuts KV VRAM **13.75×** and RAM **9.17×** with bit-exact parity. |
| **Universal Optimizations & ESE Studio** | `--swa-compress` (7.5× smaller SWA KV), universal GPU greedy argmax, 2.3× model-universal speculative decoding, and a desktop app for Hugging Face discovery, local chat, and measured sweeps. | **+15% to +303%** over upstream `ik_llama.cpp` across Gemma-4, Qwen3.8, and Qwen4 architectures. |

---

## Measured Benchmarks (v0.8.0)

All runs below used greedy decoding (`-fa on --temp 0 --seed 42 --ignore-eos`) on a Ryzen 9 5950X with 46 GiB DDR4 and three heterogeneous NVIDIA GPUs: RTX 3060 Ti 8 GB (PCIe x4, 2.8 GB/s), RTX 2080 SUPER 8 GB (PCIe x1, 0.75 GB/s), and RTX 3080 10 GB (PCIe 4.0 x16, 23.4 GB/s). Stock comparisons use upstream `ik_llama.cpp` (`acb18b1da8`) built with identical compiler and CUDA flags. Full telemetry, isolated microbenchmarks, and commands are in the [v0.8.0 release notes](docs/releases/v0.8.0.md), [v0.7.0 release notes](docs/releases/v0.7.0.md), and [v0.6.0 release notes](docs/releases/v0.6.0.md).

### 1. Single 10 GB RTX 3080 — `Qwen4-35B-A3B` Complete 4K → 1M (1,007,088 Tokens)

`CUDA_VISIBLE_DEVICES=2` only (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `14 GiB` weights + `11.5 GiB` streamed Engram table). Needle `EMERALD-9472-FALCON` buried at 50% prompt depth (up to **503,544 tokens deep** at 1M). For comparison, 3-GPU 100% All-VRAM (`26 GB` total VRAM) runs 4K at **119.58 tok/s**. All 60K–1M rows compare matched `-n 64` decode (`-n 128` at 4K).

| Prompt Context (Allocated) | KV Type | Stock `ik_llama` `-cmoe` | ESE v0.7.0 (TG / PP · TTFT) | **ESE v0.8.0 (TG / PP · TTFT)** | Gain vs v0.7.0 / Stock | NIAH |
| --- | :---: | ---: | ---: | ---: | ---: | :---: |
| **4K** (`-c 4096`, `-n 128`) | `f16` | *(OOM `-ngl 999`)* | 115.68 tok/s | **123.09 tok/s** (`5,063` slots, `93.0%` hit) | **+6.4% vs v0.7.0 · 102.9% of 3-GPU VRAM** | — |
| **60K** (`59,368` / `-c 65536`) | `f16` | 40.39 tok/s | 80.62 / 501.9 (`118.3 s`) | **98.38** / **992.48 tok/s** (`59.8 s`) *(104.42 / 1,426.17 @ `q4_0, -ub 1024`, `41.6 s`)* | **+22.0% TG · 1.98× PP vs v0.7.0 · 2.44× TG vs stock** | **PASS** |
| **120K** (`118,648` / `-c 131072`) | `f16` | 37.09 tok/s | 74.52 / 457.4 (`259.4 s`) | **89.89** / **867.20 tok/s** (`136.8 s`, `88.0%` exp hit) | **+20.6% TG · 1.90× PP vs v0.7.0 · 2.42× TG vs stock** | **PASS** |
| **250K** (`254,488` / `-c 262144`) | `q4_0`\* | **OOM** (`f16`) | 57.35 / 361.3 (`11.7 min`, `f16`) | **65.61** / **659.05 tok/s** (`6.4 min`, `84.7%` exp hit) | **+14.4% TG · 1.82× PP vs v0.7.0\* · runs where stock OOMs** | **PASS** |
| **509K** (`508,888` / `-c 524288`) | `q4_0` | 27.75 tok/s | 39.82 / 247.2 (`34.3 min`) | **56.00** / **422.20 tok/s** (`20.1 min`, `2,695` slots) | **+40.6% TG · 1.71× PP vs v0.7.0 · 2.02× TG vs stock** | **PASS** |
| **1M** (`1,007,088` / `-c 1048576`) | `q4_0` | **OOM** (`q4_0`) | 22.59 / 130.0 (`129.1 min`) | **32.34** / **180.53 tok/s** (`93.0 min`, `2,120` slots, **`107,760×`** KV) | **+43.2% TG · +38.9% PP (-36.1 min) vs v0.7.0** | **PASS** |

*\*4K, 60K, 120K (`f16` KV) and 509K, 1M (`q4_0` KV) match KV types identically across releases; at 250K, v0.8.0 used `q4_0` KV vs `f16` KV in v0.7.0/stock. On the same single 10 GB RTX 3080, multi-token speculative decode (`--spec-type ngram-mod:n_max=6,n_min=2,ngram_size_n=4`) reaches **225.15 tok/s** on `Qwen4-35B-A3B`, and **`Gemma-4-26B-A4B IQ4_XS`** (`14 GiB` MoE, `f16` KV) reaches **111.50 tok/s** at 4K (+18.6% vs v0.7.0) and **85.51 tok/s TG / 872.03 tok/s PP** at **120K** (`120,931` tokens, +26.1% TG vs v0.7.0, `99.9%` FlashKV hit = `44,936×` PCIe reduction, **NIAH PASS**); **`Gemma-4-26B Q8_0`** (`26.4 GiB`) streams prefill at **646.94 tok/s** (`21.24 GB/s` sustained, `1.63×` CPU MoE).*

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

1. **Choose your package** from the [v0.8.0 release page](https://github.com/xero00000/expert-streaming-engine/releases/tag/v0.8.0) using the [installation guide](docs/install.md).
2. **Add a model** via Studio's Model Hub or point Studio at an existing GGUF folder.
3. **Start chatting** — or follow the [beginner guide](docs/START_HERE.md) for your first launch.

**Release:** the v0.8.0 desktop installers include ESE Studio, the launcher and matching native runtimes. Get the packages and checksums from the [versioned release page](https://github.com/xero00000/expert-streaming-engine/releases/tag/v0.8.0). Always verify checksums for the exact version you download.

| Your system | v0.8.0 package |
| --- | --- |
| Windows x64 | `ESE-Studio_0.8.0_windows-x64-setup.exe` or MSI; both include CPU and CUDA runtimes |
| Linux x86_64, CPU | `ESE-Studio_0.8.0_linux-x86_64_cpu.AppImage`, DEB or RPM |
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

- **Real hardware matters.** Every benchmark above was measured on specific hardware and quants — use `ese plan` and Studio's Config Sweeper to measure your own PC. See [reference benchmarks](docs/ESE_BENCHMARKS.md) and [v0.8.0 release notes](docs/releases/v0.8.0.md).
- **Local chat stays local.** Model searches and downloads contact Hugging Face; update checks contact GitHub. Optional benchmark sharing is off by default and sends sanitized summaries only, never prompts or responses.
- **Platform qualification.** Linux CPU and Linux NVIDIA CUDA are tested end-to-end; Windows CPU installation and fallback pass locally, while physical Windows NVIDIA inference, AMD/Intel GPUs, and macOS remain unqualified. [Check your PC](docs/WHAT_CAN_MY_PC_RUN.md).

## Go Deeper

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
