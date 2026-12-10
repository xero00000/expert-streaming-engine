# ESE Engineering Guide

This guide covers command-line builds, native memory policies, GPU-resident MoE expert streaming, FlashKV long-context controls, and validation status. New to local AI? Start with the [beginner guide](START_HERE.md).

---

## 1. Command-Line Quick Start

Requirements: Python 3.10+, CMake, a C++ compiler, and optionally an NVIDIA CUDA toolkit. Linux is supported directly; Windows uses the Visual Studio 2022 C++ Build Tools and PowerShell.

```bash
git clone https://github.com/xero00000/expert-streaming-engine.git
cd expert-streaming-engine

./ese doctor
./ese build                    # auto-detects CUDA; use --backend cpu to force CPU
./ese plan /models/model.gguf  # inspect hardware fit and exact native command
./ese serve /models/model.gguf
```

Windows PowerShell equivalent:

```powershell
.\ese.cmd doctor
.\ese.cmd build --backend cpu   # or --backend cuda with NVIDIA CUDA toolkit
.\ese.cmd plan C:\Models\model.gguf
.\ese.cmd serve C:\Models\model.gguf
```

The server listens on `http://127.0.0.1:8080` by default (`curl http://127.0.0.1:8080/health`). Split GGUFs are validated automatically from any shard.

---

## 2. High-Performance Native Recipes (`llama-cli` / `llama-server`)

### GPU-Resident Zero-Sync MoE Expert Streaming + FlashKV Phase 6B

```bash
# Single 10 GB GPU: 35B MoE at 120K f16 KV (all decode inside 1 CUDA Graph)
llama-cli -m Qwen4-35B-A3B.gguf \
  -ngl 999 -cmoe --expert-vram-cache-mib 9000 \
  --flash-kv-stream --flash-kv-sparse \
  -c 131072 -b 512 -ub 512 -fa on -t 16

# Single 10 GB GPU: 35B MoE at 1M (1,048,576) context with native zero-scratch q4_0 KV
llama-cli -m Qwen4-35B-A3B.gguf \
  -ngl 999 -cmoe --expert-vram-cache-mib 9000 \
  --flash-kv-stream --flash-kv-sparse \
  -ctk q4_0 -ctv q4_0 -c 1048576 -b 512 -ub 256 -fa on -t 16

# Single 10 GB GPU: Gemma-4-26B at 120K f16 KV with SWA compression
llama-cli -m gemma-4-26B-A4B.gguf \
  -ngl 999 -cmoe --expert-vram-cache-mib 9000 \
  --swa-compress --flash-kv-stream --flash-kv-sparse \
  -c 131072 -b 512 -ub 512 -fa on -t 16

# 3-Tier NVMe Prefix Cache + NVMe KV Live Swap (when KV exceeds system RAM)
llama-server -m model.gguf -c 131072 -ngl 999 -fa on \
  --flash-kv-dir /path/to/nvme-cache --flash-kv-ram-mib 2048 --flash-kv-disk-mib 16384 \
  --flash-kv-stream --flash-kv-sparse --flash-kv-host-mib 4096

# Universal Speculative Decoding with GPU-Resident MoE Expert Cache (n_tokens = 1..16)
llama-cli -m Qwen4-35B-A3B.gguf \
  -ngl 999 -cmoe --expert-vram-cache-mib 9000 -fa on \
  --spec-type ngram-mod:n_max=6,n_min=2,ngram_size_n=4
```

See [Profiles and tuning](ESE_PROFILES.md) for the complete flag reference and environment tuning controls.

---

## 3. Execution Policies & Native Memory Controller

`./ese serve MODEL.gguf --policy auto` inspects GGUF metadata, all shards, free RAM, and per-GPU VRAM to choose between four execution policies:

| Policy | Use it when | Execution path |
| --- | --- | --- |
| `resident` | Model fits safely in VRAM, or is dense | Normal GPU offload (`-ngl 99`) and native `--fit` |
| `hybrid` | Static CPU/GPU MoE split | Dense tensors on GPU, experts on CPU (+ optional `--gpu-resident-moe N`) |
| `cache` | MoE fits RAM but not VRAM | Bounded RAM leases feeding per-device GPU expert caches |
| `stream` | Huge MoE exceeds safe host RAM | Deferred NVMe-backed experts (`--defer-experts`, `GGML_CUDA_NO_PINNED=1`) + bounded RAM/VRAM caches |

```bash
./ese serve MODEL.gguf --policy auto
./ese serve MODEL.gguf --policy hybrid --gpu-resident-moe 6
./ese serve MODEL.gguf --policy cache --expert-ram-cache 8GiB --expert-vram-cache 4GiB
./ese serve MODEL.gguf --policy stream --expert-storage-backend pread
./ese serve MODEL.gguf -c 131072 -- --flash-kv-stream --flash-kv-sparse --jinja --metrics
```

Direct native launches can also use the native resource controller (`--memory-policy auto --max-ram 40GiB --reserve-vram 1GiB --max-context 128K --metrics`), which computes a deterministic allocation plan before loading weights and exposes live state via `/props` and `/metrics`.

---

## 4. How Data Moves

```text
GGUF Shards & FlashKV NVMe Pool (4 KiB O_DIRECT NOCOW)
        │  io_uring / pread / mmap
        ▼
Pinned Host RAM (UVA-mapped MoE experts + authoritative full KV history)
        │  PCIe DMA (Copy Engine double-buffered prefill / 128-bit UVA decode gather)
        ▼
Per-Device GPU VRAM (inside whole-model CUDA Graphs):
  ├── Dense weights, routers, norms
  ├── GPU-Resident LFU-SLRU Expert Cache (with Shared/Dense-FFN overlap + post-prefill reclamation)
  └── FlashKV Phase 6B Sparse KV Cache (Q8 descriptors + 64-SM Top-K + True-LRU GPU pool)
        │
        ▼
llama-server (OpenAI-compatible API) / llama-cli / ESE Studio
```

See [ESE Architecture](ESE_ARCHITECTURE.md) for kernel-level details.

---

## 5. Useful Commands

```bash
./ese doctor --json
./ese build --backend cuda --clean
./ese plan MODEL.gguf --json
./ese serve MODEL.gguf --dry-run
./ese serve MODEL.gguf --slots 2 -c 131072
./ese serve MODEL.gguf --tensor-split 31,31,38
./ese serve MODEL.gguf --reserve-vram 1GiB
```

Run `./ese <command> --help` for the launcher CLI and `build/bin/llama-server --help` for the full native option surface.

---

## 6. Validation Status

| Area | Verified evidence |
| --- | --- |
| **GPU-Resident Expert Cache** | `test-gpu-expert-cache` CUDA unit suite (LRU/SLRU/LFU parity `max_abs_diff = 0.0`, CUDA Graph capture/replay, prefill warm-seeding, double-buffered GPU prefill 2-comp/3-comp, lookahead prefetch + Hot-tier protection, live grow/shrink resize) |
| **FlashKV Phase 6B & NVMe** | `test-flash-kv-stream` CUDA & CPU suites (Q8 descriptors, 64-SM multi-block Top-K, UVA sparse gather, `io_uring O_DIRECT` prefix restore, NVMe live swap) |
| **Single-GPU Long Context** | Single 10 GB RTX 3080 (`sm_86`): `Qwen4-35B-A3B` 4K → **1M (1,007,088 tokens)** (`123.09 → 32.34 tok/s`, 100% NIAH recall 60K→1M); `Gemma-4-26B` 4K → 120K (`111.50 → 85.51 tok/s`, NIAH PASS) |
| **Multi-GPU Heterogeneous** | Turing (`sm_75`, RTX 2080 SUPER PCIe x1) + Ampere (`sm_86`, RTX 3060 Ti PCIe x4 + RTX 3080 PCIe x16) verified end-to-end across `Gemma-4-26B`, `Qwen3.8-27B`, `Qwen4-35B`, `Kimi Linear 48B` |
| **Cross-Platform CI** | Linux CUDA CTests, Linux CPU-only CTests, Windows x64 MSVC/MinGW builds, 177 Python launcher/surface tests, 49 ESE Studio tests + `tsc` + Rust `clippy`/`test`, documentation link/version invariants |

*Scope limits:* Ada Lovelace (`sm_89`) and Blackwell (`sm_100+`) GPUs are not locally hardware-tested. Physical Windows NVIDIA inference, AMD/Intel GPUs, and macOS remain unqualified; Android/QNN stays a separate draft ([Android status](android.md)).

See [Reference benchmarks](ESE_BENCHMARKS.md) and [Reproducible launch demonstrations](LAUNCH_DEMO.md) for complete measured tables.
