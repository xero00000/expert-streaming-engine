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
| **Single 8–10 GB NVIDIA GPU + 16 GB System RAM** (e.g., RTX 3060 Ti / 3070 / 3080) | Linux `_cuda` or Windows installer | **26B–35B MoE (`Gemma-4-26B`, `Qwen4-35B` / `Qwen4-Air`)** up to **120K `turbo3_tcq`** inside **`7.87–15.07 GiB` Peak Host RSS** via `--expert-l2-ram-mib` 3-tier streaming (and even **`56 GiB Q8_0`** in `3.15–10.21 GiB` RSS!) |
| **Single 8–10 GB NVIDIA GPU + 32–48 GB RAM** | Linux `_cuda` or Windows installer | Dense 7B–14B resident; **26B–35B MoE** (`Gemma-4-26B-A4B`, `Qwen4-35B-A3B` / `Qwen4-Air`) from **4K up to 1M (`1,044,368` tok in `4.06 GiB` `turbo3_tcq` KV)**, plus `-np 4` Radix CoW multi-session serving |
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
| **Single 10 GB RTX 3080 (`v2.0.0`, 16 GB PC Low-Memory Diet & Full 4K→1M)** | **`Qwen4-35B-A3B` (`25.5 GiB` + Engram)**: **`7.87 GiB` Peak RSS** (`4 GiB` L2, `471.67 PP / 36.33 TG`), **`9.86 GiB` Peak RSS** (`6 GiB` L2, `96.3%` L2, `824.65 PP / 39.50 TG`), and **`14.55–15.07 GiB` Peak RSS** (`968.49 PP / 93.92 TG`) at 120K `turbo3_tcq` (all 100% NIAH); **`1M` (`1,044,368` tok) `turbo3_tcq` at `719.74 PP / 53.65 TG` in `4.06 GiB` KV** (`19.39 GiB` RSS, 100% NIAH) and `q4_0` 1M at `831.81 PP / 61.49 TG`. **`56 GiB Q8_0`**: **`3.15 GiB` Peak RSS** (L2 off) / **`10.21 GiB`** (`6 GiB` L2) / `65.2%` L2 (`2.88×` < I/O, auto 3-tier). **`Gemma-4-26B`**: **`128.49 tok/s` (`4.84×` vs Stock, `13.25 GiB` RSS)** via single-flag `--auto-vram`; **`3.74×` faster 8K `-np 4` Radix CoW burst (`3.86×` < KV)** and **`4.34×` lower prefill-bomb freeze** (`--chunked-prefill-tokens 256`); **`11.14–15.98 GiB` RSS** at 60K `turbo3_tcq` (`100%` NIAH). | Linux CUDA (`sm_86`, PCIe 4.0 x16); `--expert-l2-ram-mib` bounds L2 pinned RAM and uses Linux `io_uring O_DIRECT` L3 storage |
| **3-GPU Heterogeneous Rig** (RTX 3060 Ti x4 + RTX 2080 SUPER x1 + RTX 3080 x16) | `Gemma-4-26B Q8_0` (`27 GiB`, PCIe-aware split): **272.09 PP / 71.55 TG** on 3-GPU `0,1,2` (`3.94×` PP / `+12.2%` TG), **491.25 PP / 70.05 TG** on `0,2` (`3.45×` PP / `1.54×` TG), **284.73 PP / 69.53 TG** on `1,2` (`6.98×` PP / `3.51×` TG). Capped `Qwen4-35B` (`4K` Resident Pool): **109.12 TG** (`1.96×`) on `0,2` and **85.28 TG** (`2.76×`) on `0,1,2`. `Qwen3.8-27B` **Hybrid `SAM -> MTP`**: **`98.09 tok/s` (`3.13×`)** code refactoring / **`54.12 tok/s` (`1.71×`)** novel prose. `Gemma-4-26B IQ4_XS` 20K–200K (`108.25 → 87.94 tok/s`, NIAH PASS), `Qwen4-35B` 250K (`65.53 tok/s`, 4.03× All-VRAM). | Linux CUDA (`sm_75` + `sm_86`); Ada/Blackwell GPUs are not locally hardware-tested |
| **Linux CPU packages** (AppImage / DEB / RPM) | Launcher, driverless API/chat, bounded cache controls, and Ubuntu 24.04 / Fedora 44 package installs verified. | Small-model functional verification; large-model CPU throughput varies with DDR bandwidth |
| **Windows x64 installers** (NSIS / MSI) | Installation, CPU fallback, reference output parity, and signed NSIS updates verified locally. | Unsigned Authenticode (separate updater signature); physical Windows NVIDIA inference remains unqualified |

See [Reference benchmarks](ESE_BENCHMARKS.md), [Reproducible launch demo](LAUNCH_DEMO.md), [Profiles and tuning](ESE_PROFILES.md), and [Installation](install.md).
