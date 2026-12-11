# What can my PC run?

You do not need every weight of a large Mixture-of-Experts (MoE) model — or every token of a 128K–1M KV cache — to fit permanently inside GPU VRAM.

ESE combines three memory tiers so consumer PCs can run far bigger models and longer contexts than static VRAM placement allows:

1. **GPU-Resident Zero-Sync MoE Expert Streaming** — keeps dense layers + an adaptive GPU VRAM cache of hot experts on the GPU inside CUDA Graphs (single-stream and parallel `-np 2..4`), streaming cold misses from UVA-pinned system RAM (or Over-RAM `io_uring O_DIRECT` bounce buffers with async lookahead) at line rate and double-buffering GPU prefill over the same VRAM slab.
2. **ESE FlashKV Phase 6C + Graduated `TurboKV`** — stores full long-context KV history in pinned RAM or NVMe (`--flash-kv-host-mib`), uses a zero-overhead GPU-resident identity pool for `<=4K` prompts and hierarchical Q8 super-pages for `64K–1M`, compresses KV **`3.88×` (`turbo4_0`)** or **`4.92×` (`turbo3_tcq`)** vs `f16`, and persists 4 KiB-aligned `io_uring O_DIRECT` NVMe prefix caches asynchronously (`--flash-kv-dir`).
3. **Bounded RAM / SSD Expert Streaming** — when a huge MoE model exceeds even system RAM, `--defer-experts` + `--expert-ram-cache-mib` streams experts on demand from NVMe without blowing out host memory.

Dense (non-MoE) models benefit from **FlashKV** (long contexts that would otherwise OOM VRAM), `--swa-compress`, universal GPU argmax, and speculative decoding, though they do not use expert streaming.

## Check your hardware first

Run `ese doctor` (Windows: `ese.exe doctor`) to inspect free RAM and NVIDIA GPUs. Always budget from **available** memory — your OS desktop, browser, and other apps already consume VRAM and RAM. Make sure your SSD has space for **every model shard** plus normal free-space margin.

## Practical hardware tiers

| Your PC | Recommended package | What fits well |
| --- | --- | --- |
| **CPU-only PC** (16–64 GB RAM) | Linux `_cpu` or Windows installer (auto CPU runtime) | Small-to-medium dense models (3B–14B Q4) and small active-parameter MoE models (`-cmoe`) bounded by RAM bandwidth |
| **Single 8–10 GB NVIDIA GPU** + 32–48 GB RAM (e.g., RTX 3060 Ti / 3070 / 3080) | Linux `_cuda` or Windows installer | Dense 7B–14B resident; **26B–35B MoE** (`Gemma-4-26B-A4B`, `Qwen3/Qwen4-35B-A3B`) via GPU-resident expert cache + FlashKV from **4K up to 1M context** |
| **Single 12–24 GB NVIDIA GPU** + 32–64 GB RAM | Linux `_cuda` or Windows installer | Dense 14B–32B resident (plus 128K–256K+ via FlashKV); 35B–70B+ MoE with very high expert VRAM cache hit rates |
| **Multi-GPU heterogeneous rig** (e.g., mixed 8–10 GB Turing/Ampere cards) | Linux `_cuda` | 26B–35B models 100% VRAM-resident or 48B–120B+ MoE models split across GPUs with per-device expert caches and FlashKV (even across slow PCIe x1/x4 risers) |

*Platform limits:* Linux CPU and Linux NVIDIA CUDA (`sm_75` Turing and `sm_86` Ampere verified) are qualified end-to-end. Windows installation, CPU fallback, and signed NSIS updates pass locally; physical Windows NVIDIA inference, AMD/Intel GPUs, and macOS remain unqualified.

## Inspect a plan before launching

Check exact memory budgets without loading weights:

```bash
ese plan /models/model.gguf --context 65536
```

For split GGUFs, keep all shards (`-00001-of-0000N.gguf`) in the same folder and pass the first shard. Review the selected policy (`resident`, `hybrid`, `cache`, or `stream`), KV type, expert VRAM/RAM budgets, and device split before starting.

## Separate a capacity setting from a measured workload

Requesting `-c 131072` only allocates capacity. To verify real long-context performance on your PC, measure:

- actual filled prompt tokens and wall-clock **time to first token (TTFT)**;
- sustained decode throughput (`tok/s`) after filling the context;
- retrieval accuracy (for example needle-in-a-haystack or multi-needle checks across prompt depths);
- separate host RSS and GPU VRAM peaks.

## Verified configurations

| Configuration | Measured evidence | Scope & limits |
| --- | --- | --- |
| **Single 10 GB RTX 3080** (`CUDA_VISIBLE_DEVICES=2`, 46 GiB RAM, Ryzen 9 5950X) | `Qwen4-35B-A3B IQ3_XXS` (`14 GiB` + `11.5 GiB` Engram, `v1.9.0`): **115.39–116.72 tok/s** at 4K (`100%` FlashKV Resident Pool hit; `282.62 tok/s` with `SAM`; **`186.11 tok/s` aggregate at `-np 4`**), **103.05 tok/s** (`1,180.66 PP`; `175.19 tok/s` with `SAM`; `43.65 tok/s` 100%-NVMe Sparse `SQPOLL`; **`91.52`/`87.08 tok/s` with `turbo4_0`/`turbo3_tcq`**) at 60K, **101.79 tok/s** (`108.08 tok/s` with `SAM`; **`90.59`/`82.64 tok/s` with `turbo4_0`/`turbo3_tcq`**) at 120K, **88.58 tok/s** (`1,126.50 PP`) at 250K, **85.22 tok/s** (`-n 256`, `1,018.30 PP`) at 509K, **61.49 tok/s** (`831.81 PP`, `20.18 min`) at **1M (1,007,088 tokens)** — 100% NIAH 60K→1M + **100% 32K RULER (`7/7`)** across `f16`, `q4_0`, `turbo4_0`, `turbo3_tcq`. `Qwen4-35B Q8_0` (`56 GiB`): **542.34 PP / 47.35 TG** UVA-pinned and **`485.28 PP / 23.86 TG`** zero-flag Auto-Safe Bounce (`63.8 MiB` pinned, `+10.5%` cold `O_DIRECT` PP); `106 GiB BF16` runs end-to-end. `Gemma-4-26B IQ4_XS`: **109.12 tok/s** at 4K, **`166.90 tok/s` aggregate (`1.89×` e2e) at `-np 4`**, **83.86–88.24 tok/s** at 120K (`turbo4_0`/`turbo3_tcq` 100% NIAH PASS). | Linux CUDA (`sm_86`, PCIe 4.0 x16); Over-RAM models automatically switch to zero-copy `mmap` / `io_uring O_DIRECT` + `28–96 MiB` Bounce-Buffer streaming |
| **3-GPU Heterogeneous Rig** (RTX 3060 Ti x4 + RTX 2080 SUPER x1 + RTX 3080 x16) | `Gemma-4-26B Q8_0` (`27 GiB`, PCIe-aware split): **272.09 PP / 71.55 TG** on 3-GPU `0,1,2` (`3.94×` PP / `+12.2%` TG), **491.25 PP / 70.05 TG** on `0,2` (`3.45×` PP / `1.54×` TG), **284.73 PP / 69.53 TG** on `1,2` (`6.98×` PP / `3.51×` TG). Capped `Qwen4-35B` (`4K` Resident Pool): **109.12 TG** (`1.96×`) on `0,2` and **85.28 TG** (`2.76×`) on `0,1,2`. `Qwen3.8-27B` **Hybrid `SAM -> MTP`**: **`98.09 tok/s` (`3.13×`)** code refactoring / **`54.12 tok/s` (`1.71×`)** novel prose. `Gemma-4-26B IQ4_XS` 20K–200K (`108.25 → 87.94 tok/s`, NIAH PASS), `Qwen4-35B` 250K (`65.53 tok/s`, 4.03× All-VRAM). | Linux CUDA (`sm_75` + `sm_86`); Ada/Blackwell GPUs are not locally hardware-tested |
| **Linux CPU packages** (AppImage / DEB / RPM) | Launcher, driverless API/chat, bounded cache controls, and Ubuntu 24.04 / Fedora 44 package installs verified. | Small-model functional verification; large-model CPU throughput varies with DDR bandwidth |
| **Windows x64 installers** (NSIS / MSI) | Installation, CPU fallback, reference output parity, and signed NSIS updates verified locally. | Unsigned Authenticode (separate updater signature); physical Windows NVIDIA inference remains unqualified |

See [Reference benchmarks](ESE_BENCHMARKS.md), [Reproducible launch demo](LAUNCH_DEMO.md), [Profiles and tuning](ESE_PROFILES.md), and [Installation](install.md).
