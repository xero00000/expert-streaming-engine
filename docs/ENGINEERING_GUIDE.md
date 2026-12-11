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

### Elastic VMM (`--auto-vram`), 16 GB PC 3-Tier Expert Streaming, Radix CoW, TurboKV 2.0 & Speculative 2.0

```bash
# Single 10 GB GPU: Zero-tuning Elastic VMM (--auto-vram, 4.84x vs Stock on Gemma-4-26B)
llama-server -m gemma-4-26B-A4B.gguf -ngl 999 -cmoe -fa on --auto-vram -c 65536 --metrics

# 16 GB RAM PC: 35B MoE @ 120K TurboKV-3bit in 9.86 GiB Peak Host RSS (3-Tier L1/L2/L3)
llama-cli -m Qwen4-35B-A3B.gguf \
  -ngl 999 -cmoe --expert-vram-cache-mib 6144 --expert-l2-ram-mib 6144 \
  --flash-kv-stream --flash-kv-sparse \
  -ctk turbo3_tcq -ctv turbo3_tcq -c 131072 -b 512 -ub 512 -fa on -t 16

# Single 10 GB GPU: 35B MoE at 1M (1,048,576) context in 4.06 GiB KV (TurboKV 2.0)
llama-cli -m Qwen4-35B-A3B.gguf \
  -ngl 999 -cmoe --expert-vram-cache-mib 8192 \
  --flash-kv-stream --flash-kv-sparse \
  -ctk turbo3_tcq -ctv turbo3_tcq -c 1048576 -b 512 -ub 512 -fa on -t 16

# Single 10 GB GPU: Parallel 4-session Radix CoW Prefix Sharing + Chunked Prefill + Telemetry
llama-server -m gemma-4-26B-A4B.gguf \
  -ngl 999 -cmoe --expert-vram-cache-mib 4096 \
  --flash-kv-stream -ctk q4_0 -ctv q4_0 \
  --radix-prefix-sharing --chunked-prefill-tokens 256 \
  -c 40960 -np 4 -b 2048 -ub 512 -fa on --metrics

# Workspace-Prewarmed Shared SAM + Hybrid SAM -> MTP / DFlash2 Speculative Cascade
llama-server -m model-with-mtp.gguf \
  -ngl 999 -fa on -np 4 \
  --spec-type sam:n_max=6,n_min=2 --spec-sam-corpus /path/to/repo \
  --spec-type mtp:n_max=2,p_min=0.0 --spec-ckpt-mode per-step
```

Inspect live telemetry (Peak Host RSS, 3-tier L1/L2/L3 hit rates, FlashKV, Radix CoW savings, and `-np` slot states) at `GET http://127.0.0.1:8080/v1/ese/telemetry` or Prometheus `GET /metrics`. See [Profiles and tuning](ESE_PROFILES.md) for the complete flag reference and environment tuning controls.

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
  ├── GPU-Resident LFU-SLRU Expert Cache (Shared/Dense-FFN overlap + Direct-IO bounce + VMM reclamation)
  └── FlashKV Phase 6C Sparse KV Cache (Resident Pool + Q8 Super-Pages + 1-Pass Top-K + TurboKV)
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
| **GPU-Resident Expert Cache & Direct-IO** | `test-gpu-expert-cache` CUDA unit suite in both UVA and Over-RAM Bounce (`io_uring O_DIRECT` + `SQPOLL` + async bounce lookahead) modes (`max_abs_diff = 0.0`, CUDA Graphs, P2P overflow pooling, live grow/shrink resize) |
| **FlashKV Phase 6C, TurboKV & NVMe** | `test-flash-kv-stream`, `test-flash-kv`, and `test-turbo-kv-cuda` CUDA & CPU suites (Resident Identity Pool, multi-seq `-np 4`, `turbo4_0`/`turbo3_tcq` CUDA Graphs + sparse integration, `io_uring SQPOLL` NVMe sparse & async prefix cache) |
| **Single-GPU Long Context & `-np 4`** | Single 10 GB RTX 3080 (`sm_86`): `Qwen4-35B-A3B` 4K → **1M (1,007,088 tokens)** (`115.39–116.72 → 61.49 tok/s`, `20.18 min` 1M PP, 100% NIAH 60K→1M, 100% 32K RULER across `f16`/`q4_0`/`turbo4_0`/`turbo3_tcq`, `186.11 tok/s` at `-np 4`); `Gemma-4-26B` 4K → 120K (`109.12 → 83.86–88.24 tok/s`, `166.90 tok/s` at `-np 4`, NIAH PASS) |
| **Multi-GPU & Hybrid Spec Cascades** | Heterogeneous Turing (`sm_75`, PCIe x1) + Ampere (`sm_86`, PCIe x4/x16) verified (`3.45×–6.98×` PP / `1.54×–3.51×` TG on `Gemma-4 Q8_0`, `1.96×–2.76×` on capped `Qwen4-35B`); `test-speculative-cascade` + live `SAM -> MTP` (`98.09 tok/s` code / `54.12 tok/s` prose on `Qwen3.8-27B`) |
| **Cross-Platform CI** | Linux CUDA CTests, Linux CPU-only CTests, Windows x64 MSVC builds, Python launcher/surface tests, 50 ESE Studio frontend tests + `tsc` + 30 Rust `clippy`/`test` checks, documentation link/version invariants |

*Scope limits:* Ada Lovelace (`sm_89`) and Blackwell (`sm_100+`) GPUs are not locally hardware-tested. Physical Windows NVIDIA inference, AMD/Intel GPUs, and macOS remain unqualified; Android/QNN stays a separate draft ([Android status](android.md)).

See [Reference benchmarks](ESE_BENCHMARKS.md) and [Reproducible launch demonstrations](LAUNCH_DEMO.md) for complete measured tables.
