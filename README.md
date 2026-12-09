<picture>
  <source media="(max-width: 600px)" srcset="docs/brand/ese-hero-mobile.svg">
  <img src="docs/brand/ese-hero.svg" alt="ESE — Bigger AI. The PC you already own. Put your SSD, RAM and GPU to work together." width="1280">
</picture>

# ESE · Bigger AI. Million-Token Context. The PC You Already Own.

**Run larger MoE models and up to 1M-token contexts on consumer GPUs — faster than holding the full KV cache in VRAM.**

Expert Streaming Engine (ESE) is a local inference engine and desktop app built on `ik_llama.cpp` and `llama.cpp`. It puts your NVIDIA GPUs, system RAM, and NVMe SSD to work together through **ESE FlashKV** (GPU-resident sparse KV page caching, live RAM/NVMe KV streaming, and 3-tier `io_uring` NVMe prefix caching), **Expert Streaming** (adaptive MoE expert caching and Engram streaming), **universal speculative decoding**, and **ESE Studio**. CPU-only packages are available too.

**[Start here →](docs/START_HERE.md)** ·
[v0.6.0 Benchmarks](#measured-benchmarks-v060) ·
[Meet ESE Studio](#meet-ese-studio) ·
[What can my PC run?](docs/WHAT_CAN_MY_PC_RUN.md) ·
[Downloads](https://github.com/xero00000/expert-streaming-engine/releases)

[![Latest published release](https://img.shields.io/github/v/release/xero00000/expert-streaming-engine)](https://github.com/xero00000/expert-streaming-engine/releases/latest)
[![CI](https://github.com/xero00000/expert-streaming-engine/actions/workflows/ese-ci.yml/badge.svg?branch=main)](https://github.com/xero00000/expert-streaming-engine/actions/workflows/ese-ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

---

## Why ESE?

Holding every expert weight and every token of a 128K–1M KV cache in VRAM hits a wall fast on consumer cards — and falling back to CPU KV offload (`-nkvo`) collapses generation to sub-1 tok/s. ESE solves both sides of the memory wall:

| Capability | What it does | Headline result |
| --- | --- | --- |
| **ESE FlashKV (Phase 6 GPU-Resident Sparse KV)** | Keeps authoritative KV history in pinned RAM while holding a compact `O(1)` True-LRU page cache + Quest K min/max descriptors on GPU with zero-copy UVA miss gather and full CUDA Graph replay (`--flash-kv-stream --flash-kv-sparse`). | **Up to 4.03× faster than All-VRAM KV** at 250K, **+65% at 120K**, **773× faster than stock `-nkvo`**, and **1,007,088 tokens (1M) at 20.11 tok/s on a single 10 GB RTX 3080** with 100% NIAH recall. |
| **FlashKV Prefix Cache & NVMe Live Streaming** | 3-tier `io_uring O_DIRECT NOCOW` NVMe/RAM paged prefix cache (`--flash-kv-dir`) plus NVMe swap streaming (`--flash-kv-host-mib`) when KV exceeds system RAM. | **8.7×–49.4× faster TTFT** (up to 1,680 MiB/s NVMe restore, 100% bit-exact); cuts KV VRAM **13.75×** and RAM **9.17×** with bit-exact parity. |
| **ESE Expert Streaming & Engram PLE** | Streams MoE specialist weights across NVMe, RAM, and an adaptive VRAM expert cache (`--expert-vram-cache-mib`, `--defer-experts`), and streams 11.5 GiB Engram tables via `io_uring` in 256 MiB RAM (`--ngram-file`). | Runs 35B–120B MoE models on consumer GPUs (e.g. `Qwen4-35B-A3B` on a single 10 GB RTX 3080 at **49.8 tok/s** @ 60K; historical `GPT-OSS 120B F16` on 18 GiB VRAM). |
| **Universal Optimizations & ESE Studio** | `--swa-compress` (7.5× smaller SWA KV), universal GPU greedy argmax, 2.3× model-universal speculative decoding, and a desktop app for Hugging Face discovery, local chat, and measured sweeps. | **+15% to +303%** over upstream `ik_llama.cpp` across Gemma-4, Qwen3.8, and Qwen4 architectures. |

---

## Measured Benchmarks (v0.6.0)

All runs below used greedy decoding (`-fa on --temp 0 --seed 42 --ignore-eos`) on a Ryzen 9 5950X with 46 GiB DDR4 and three heterogeneous NVIDIA GPUs: RTX 3060 Ti 8 GB (PCIe x4, 2.8 GB/s), RTX 2080 SUPER 8 GB (PCIe x1, 0.75 GB/s), and RTX 3080 10 GB (PCIe 4.0 x16, 21.4 GB/s). Stock comparisons use upstream `ik_llama.cpp` (`acb18b1da8`) built with identical compiler and CUDA flags. Full telemetry and commands are in the [v0.6.0 release notes](docs/releases/v0.6.0.md).

### 1. Single 10 GB RTX 3080 — `Qwen4-35B-A3B` from 60K to Full 1M (1,007,088 Tokens)

`CUDA_VISIBLE_DEVICES=2` only (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, 56.4B total params with 11.5 GiB Engram table). Needle `EMERALD-9472-FALCON` buried at 50% prompt depth (up to **503,544 tokens deep** at 1M):

| Prompt Context (Allocated) | KV Type | Stock `ik_llama` `-ngl 999` | Stock `ik_llama` `-cmoe` (All-VRAM KV) | **ESE v0.6.0** (`-cmoe` + ExpVRAM + Phase 6 Sparse) | KV VRAM Saved | NIAH Recall |
| --- | :---: | :---: | ---: | ---: | ---: | :---: |
| **60K** (`59,368` tok / `-c 65536`) | `f16` | OOM (`13.4 GiB`) | 40.39 tok/s (`1,549 MiB`) | **49.80 tok/s (+23.3%)** · `351 MiB` KV | **4.4×** | **PASS** |
| **120K** (`118,648` tok / `-c 131072`) | `f16` | OOM | 37.09 tok/s (`3,029 MiB`) | **47.18 tok/s (+27.2%)** · `559 MiB` KV | **5.4×** | **PASS** |
| **250K** (`254,488` tok / `-c 262144`) | `f16` | OOM | **OOM at runtime** (`5,989 MiB`) | **41.19 tok/s** · `975 MiB` KV (`34,559×` PCIe red.) | **6.1×** | **PASS** |
| **509K** (`508,888` tok / `-c 524288`) | `q4_0` | OOM | 27.75 tok/s (`4,545 MiB`; `f16` OOM) | **33.82 tok/s (+21.9%)** · `1,014 MiB` KV (`83,845×` PCIe red.) | **4.5×** | **PASS** |
| **1M** (`1,007,088` tok / `-c 1048576`) | `q4_0` | OOM | **OOM** (`9,025 MiB`; `f16` OOM `23.7 GiB`) | **20.11 tok/s** · `1,942 MiB` KV (99.5% hit, **`101,421×`** PCIe red.) | **3.0×** | **PASS** |

*At 1M (`-c 1048576`), even 3-GPU All-VRAM `q4_0` (26 GB combined VRAM) OOMs. On the single 10 GB RTX 3080, ESE ran 1,007,088 real prompt tokens with zero host swap (~20 GiB free RAM) and retrieved the needle verbatim on the first output token.*

### 2. Multi-GPU Head-to-Head — Phase 6 Sparse vs All-VRAM vs Host-KV (`-nkvo`) vs Stock `ik_llama.cpp`

| Model & Prompt Context | Stock `ik_llama` All-VRAM | Stock / ESE Host-KV (`-nkvo`) | ESE All-VRAM | **ESE v0.6.0 Phase 6 Sparse** | Speedup | NIAH |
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

1. **Choose your package** from the [v0.6.0 release page](https://github.com/xero00000/expert-streaming-engine/releases/tag/v0.6.0) using the [installation guide](docs/install.md).
2. **Add a model** via Studio's Model Hub or point Studio at an existing GGUF folder.
3. **Start chatting** — or follow the [beginner guide](docs/START_HERE.md) for your first launch.

**Release:** the v0.6.0 desktop installers include ESE Studio, the launcher and matching native runtimes. Get the packages and checksums from the [versioned release page](https://github.com/xero00000/expert-streaming-engine/releases/tag/v0.6.0). Always verify checksums for the exact version you download.

| Your system | v0.6.0 package |
| --- | --- |
| Windows x64 | `ESE-Studio_0.6.0_windows-x64-setup.exe` or MSI; both include CPU and CUDA runtimes |
| Linux x86_64, CPU | `ESE-Studio_0.6.0_linux-x86_64_cpu.AppImage`, DEB or RPM |
| Linux x86_64, NVIDIA | The matching `_cuda` AppImage, DEB or RPM; compatible NVIDIA driver required |

Windows installation, CPU fallback and signed NSIS update checks pass locally. Physical Windows NVIDIA inference is deferred and remains unqualified. Windows installers lack Authenticode signatures; updater signatures are separate. [Installation and update details →](docs/install.md)

### Command Line & FlashKV Quick Start

From a source checkout:

```bash
./ese doctor
./ese build                    # builds with CUDA when available; CPU otherwise
./ese plan /models/model.gguf  # inspect hardware fit and memory plan
./ese serve /models/model.gguf # start the local OpenAI-compatible server
```

Enable **Phase 6 GPU-resident Sparse KV** directly with `llama-cli` / `llama-server`:

```bash
# Long-context decode faster than All-VRAM (works on 1 GPU or multi-GPU):
llama-cli -m model.gguf -c 131072 -ngl 999 -fa on \
  --flash-kv-stream --flash-kv-sparse

# Gemma-4 long context (compacted SWA + GPU-resident sparse global KV):
llama-cli -m gemma-4-26B-A4B.gguf -c 262144 -ngl 999 -fa on \
  --swa-compress --flash-kv-stream --flash-kv-sparse

# 3-tier NVMe prefix cache + NVMe live KV spill when KV exceeds system RAM:
llama-server -m model.gguf -c 131072 -ngl 999 -fa on \
  --flash-kv-dir /path/to/nvme-cache --flash-kv-stream --flash-kv-host-mib 4096
```

Windows source users can use `ese.cmd`; installed Windows packages include `ese.exe`. See the [engineering guide](docs/ENGINEERING_GUIDE.md) for build requirements, native controls, API access, and tuning.

---

## A Few Things to Know

- **Real hardware matters.** Every benchmark above was measured on specific hardware and quants — use `ese plan` and Studio's Config Sweeper to measure your own PC. See [reference benchmarks](docs/ESE_BENCHMARKS.md) and [v0.6.0 release notes](docs/releases/v0.6.0.md).
- **Local chat stays local.** Model searches and downloads contact Hugging Face; update checks contact GitHub. Optional benchmark sharing is off by default and sends sanitized summaries only, never prompts or responses.
- **Platform qualification.** Linux CPU and Linux NVIDIA CUDA are tested end-to-end; Windows CPU installation and fallback pass locally, while physical Windows NVIDIA inference, AMD/Intel GPUs, and macOS remain unqualified. [Check your PC](docs/WHAT_CAN_MY_PC_RUN.md).

## Go Deeper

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
