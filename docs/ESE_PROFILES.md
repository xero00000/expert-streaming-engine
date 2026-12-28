# ESE Profiles and Tuning

The easiest way to run ESE is through the launcher:

```bash
./ese plan MODEL.gguf   # inspect hardware fit, memory layout, and exact command
./ese serve MODEL.gguf  # launch the OpenAI-compatible server
```

For maximum long-context and single-GPU MoE performance, you can also invoke `llama-cli` / `llama-server` directly with ESE's GPU-resident expert streaming and FlashKV flags below.

---

## 1. Elastic Unified CUDA VMM (`--auto-vram`) & True 3-Tier Expert Streaming (Recommended for 8–16 GB GPUs & 16 GB PCs)

For zero-tuning single-GPU or multi-GPU MoE serving, pass **`--auto-vram`** alongside `-ngl 999 -cmoe -fa on` — ESE automatically probes available VRAM, sizes per-layer expert caches, enables `--swa-compress` on sliding-window models, engages FlashKV Live/Sparse on overflow, and grows/shrinks VRAM slabs live via CUDA VMM (`0` PCIe bytes). On **16 GB RAM PCs**, add **`--expert-l2-ram-mib N`** (e.g. `4096` or `6144`) to enforce a strict L2 pinned-RAM cap backed by `io_uring O_DIRECT` NVMe L3 with zero `CUDA_Host` duplication:

```bash
# Zero-tuning Elastic VMM (--auto-vram): 4.84x vs Stock on single 10 GB RTX 3080 (Gemma-4-26B)
llama-server -m gemma-4-26B-A4B.gguf \
  -ngl 999 -cmoe -fa on --auto-vram -c 65536

# 16 GB RAM PC 3-Tier Diet (L1 VRAM + 6 GiB L2 Pinned RAM + O_DIRECT NVMe L3, 9.86 GiB Peak RSS)
llama-cli -m Qwen4-35B-A3B.gguf \
  -ngl 999 -cmoe -fa on --expert-vram-cache-mib 6144 --expert-l2-ram-mib 6144 \
  --flash-kv-stream --flash-kv-sparse -ctk turbo3_tcq -ctv turbo3_tcq \
  -c 131072 -b 512 -ub 512 -t 16
```

Key behaviors:
- Automatically sizes per-layer VRAM expert slabs to fill up to `--expert-vram-cache-mib` while respecting `--expert-vram-reserve-mib` and dynamic CUDA pool headroom.
- Pins host expert tensors once via UVA (`cudaHostRegister`), uses **double-buffered GPU-streamed prefill** with Top-`R` pinned residents, hands off to decode in `< 1 µs` (`0` PCIe bytes), and runs single-token and multi-token speculative decode (`n_tokens = 1..16`) inside whole-model CUDA Graphs.
- Reclaims idle prefill compute buffers and idle FlashKV staging buffers on transition to single-token decode to expand per-layer expert cache slots automatically.

Diagnostic & tuning environment variables:
- `ESE_EXPERT_GPU_CACHE_POLICY=slru|lru` — eviction policy (default `slru` with LFU tie-breaker).
- `ESE_EXPERT_GPU_CACHE_RAM_RESERVE_MIB=N` — host RAM headroom required before UVA pinning (default `max(4 GiB, 25% total RAM)`).
- `ESE_EXPERT_DIRECT_IO=auto|1|0` — Linux `io_uring O_DIRECT` direct-to-bounce streaming for Over-RAM models (`auto` activates when expert weights exceed available physical RAM; `1` forces zero page-cache streaming; add `ESE_EXPERT_DIRECT_IO_SQPOLL=1` for kernel SQPOLL).
- `ESE_EXPERT_GPU_LOOKAHEAD=auto|1|0` — confidence-gated cross-layer expert lookahead (`auto` activates on constrained `<20%` caches in both UVA and Over-RAM Bounce modes).
- `ESE_EXPERT_GPU_NO_RECLAIM=1` — disable post-prefill idle VRAM reclamation for A/B comparison.
- `ESE_EXPERT_GPU_CACHE_DIAG_LAYERS=1` — print per-layer slot counts and hit rates on exit.

---

## 2. FlashKV Phase 6C Long Context & Graduated `TurboKV` (4K → 1M Tokens)

Combine **FlashKV live streaming** (`--flash-kv-stream`) with **Phase 6C GPU-resident sparse decode** (`--flash-kv-sparse`) and optional **`TurboKV` (`-ctk/-ctv turbo4_0` at `3.88×` or `turbo3_tcq` at `4.92×` KV compression)** so KV caches from 4K (zero-overhead resident identity pool) up to 1M tokens run at high speed without VRAM OOM or `-nkvo` collapse:

```bash
# 120K TurboKV 4-bit (3.88x smaller KV) + GPU-resident expert streaming on a single 10 GB RTX 3080
llama-cli -m Qwen4-35B-A3B.gguf \
  -ngl 999 -cmoe --expert-vram-cache-mib 8192 \
  --flash-kv-stream --flash-kv-sparse \
  -ctk turbo4_0 -ctv turbo4_0 -c 131072 -b 512 -ub 512 -fa on -t 16

# 1M (1,048,576) context on a single 10 GB RTX 3080 using native zero-scratch q4_0 KV
llama-cli -m Qwen4-35B-A3B.gguf \
  -ngl 999 -cmoe --expert-vram-cache-mib 8192 \
  --flash-kv-stream --flash-kv-sparse \
  -ctk q4_0 -ctv q4_0 -c 1048576 -b 512 -ub 512 -fa on -t 16

# Parallel 4-session MoE + FlashKV server on a single 10 GB GPU
llama-server -m Qwen4-35B-A3B.gguf \
  -ngl 999 -cmoe --expert-vram-cache-mib 8192 \
  --flash-kv-stream --flash-kv-sparse \
  -c 32768 -np 4 -b 512 -ub 512 -fa on -t 16
```

### Sliding-Window Models (Gemma-4)
Always pair Gemma-4 long contexts with `--swa-compress` so the 25 sliding-window layers allocate only their 1,024-token window instead of full `n_ctx` (`7.5×` smaller KV):

```bash
llama-cli -m gemma-4-26B-A4B.gguf \
  -ngl 999 -cmoe --expert-vram-cache-mib 9000 \
  --swa-compress --flash-kv-stream --flash-kv-sparse \
  -c 131072 -b 512 -ub 512 -fa on -t 16
```

### Hardware TMU Block-Compressed KV Caches (`--kv bc5_tmu` and Experimental `--kv bc6h`)
On NVIDIA CUDA GPUs, ESE can store the KV cache inside native GPU block-compressed textures and decode it through the GPU's dedicated Texture Mapping Units (TMUs) with zero linear-memory duplication:

- **`--kv bc5_tmu`** *(recommended TMU mode, ~4.125 bits/element, `3.88×` smaller than `f16`)*: Applies a fast 128-element Walsh-Hadamard rotation and packs K/V into hardware `BC5_SNORM` texture blocks with one FP16 scale per 128 elements (zero padding on head dimensions 128/256/512). Supports fused hardware `tex2D` FlashAttention decode (GQA, Split-K, sparse `kv_idx`, independent K/V) and Tensor-Core MMA prefill.
- **`--kv bc6h`** *(experimental, ~3.0 bits/element padded on `D=128/256`, `5.33×` smaller than `f16`)*: Uses GPU HDR `BC6H_SF16` Mode-11 texture blocks with zero external scales. Treat `bc6h` as **experimental** — prefer `bc5_tmu` or `turbo4_0` / `turbo3_tcq` for general production use.

```bash
# Hardware TMU BC5_SNORM KV cache (shorthand --kv sets both -ctk and -ctv)
llama-server -m Qwen4-35B-A3B.gguf -ngl 999 -cmoe -fa on -c 65536 --kv bc5_tmu

# Via the ESE launcher
./ese serve Qwen4-35B-A3B.gguf -c 65536 --kv bc5_tmu
```

### FlashKV Flag Reference

| Flag | Purpose |
| --- | --- |
| `--auto-vram` | Elastic Unified CUDA VMM: auto-sizes GPU expert caches, auto-enables `--swa-compress`, engages FlashKV on overflow, and dynamically grows/shrinks slabs (`0` PCIe) |
| `--expert-l2-ram-mib N` | True 3-tier L2 bounded pinned RAM cap in MiB (`-1` auto, `0` off, `>0` strict cap enabling `--defer-experts`, `--defer-ple`, async Engram & `O_DIRECT` L3) |
| `--[no-]radix-prefix-sharing` | Live zero-copy Radix CoW KV prefix sharing with simultaneous cold-burst Leader Coalescing (`llama-server -np 2..4`) |
| `--chunked-prefill-tokens N` | Interleave live decode tokens between prompt chunks of `N` tokens to prevent prefill head-of-line freezes (`llama-server -np 2..4`) |
| `--spec-sam-corpus PATH` | Pre-index a workspace directory once per server into a shared lock-free `SAM` automaton across `-np 1..4` slots |
| `--flash-kv-stream` | Stream all eligible full-attention KV layers via CUDA ping-pong staging (shorthand for `--flash-kv-vram-mib 1`) |
| `--flash-kv-vram-mib N` | Explicit live KV VRAM budget in MiB (`0` = disabled, `1` = stream all eligible layers) |
| `--flash-kv-sparse` | Enable Phase 6C GPU-resident sparse KV page cache + short-context identity pool (default Top-128 pages = 2,048 active tokens/layer) |
| `--flash-kv-top-k-pages N` | Override number of active sparse KV pages per layer during decode (each page = 16 tokens by default) |
| `-ctk / -ctv turbo4_0 \| turbo3_tcq` | Production `TurboKV` KV cache compression (`3.88×` / `4.92×` smaller than `f16`, CUDA Graph & FlashKV Sparse compatible; `--kv turbo4_0` in `ese`) |
| `--kv bc5_tmu` (`-ctk / -ctv bc5_tmu`) | Hardware TMU `BC5_SNORM` block-compressed KV cache (~4.1-bit, `3.88×` smaller than `f16`, zero linear DRAM duplication on CUDA; `--kv bc6h` is experimental ~3.0-bit HDR compression) |
| `--flash-kv-dir PATH` | Enable 3-tier `io_uring O_DIRECT NOCOW` NVMe/RAM paged KV prefix cache (`8.7×–49.4×` faster warm TTFT) |
| `--flash-kv-ram-mib N` | Warm RAM pool size in MiB for `--flash-kv-dir` (default `2048`) |
| `--flash-kv-disk-mib N` | NVMe pool capacity in MiB for `--flash-kv-dir` (default `16384`) |
| `--flash-kv-host-mib N` | Cap live streaming host RAM in MiB (`0` = RAM-only, `1` = spill all streamed layers to NVMe in `--flash-kv-dir`) |
| `--swa-compress` | Compact sliding-window attention KV layers to their window size instead of full `n_ctx` |

---

## 3. Speculative Decoding (`SAM` & Hybrid Two-Stage Cascades)

ESE's GPU-resident expert cache supports multi-token speculative verification (`n_tokens = 1..16`) inside CUDA Graphs. For code editing, RAG, summarization, and structured output, ESE's linear-time `O(N)` Suffix Automaton (`sam`, `0 MiB` VRAM) can run standalone or as Stage 1 in a **hybrid two-stage cascade** (`SAM -> MTP`, `SAM -> DFlash`, `SAM -> DSpark`, or `SAM -> Draft`) so novel prose falls back cleanly to neural drafting:

```bash
# Zero-VRAM self-speculative SAM (2.49x at 4K, 4.34x vs stock at 60K on single RTX 3080)
llama-cli -m Qwen4-35B-A3B.gguf \
  -ngl 999 -cmoe --expert-vram-cache-mib 8192 -fa on \
  --spec-type sam:n_max=6,n_min=2 --spec-ckpt-mode per-step

# Hybrid two-stage SAM -> MTP cascade (3.13x on code refactoring + 1.71x on novel prose)
llama-server -m Qwen3.8-27B-mtp.gguf -ngl 999 -fa on \
  --spec-type sam:n_max=6,n_min=2 --spec-type mtp:n_max=2,p_min=0.0 --spec-ckpt-mode per-step

# Hybrid two-stage SAM -> DFlash cascade
llama-server -m model.gguf -md draft-dflash.gguf -ngld 99 -ngl 999 -fa on \
  --spec-type sam:n_max=6,n_min=2 --spec-type dflash:n_max=8 --spec-ckpt-mode per-step
```

See [Speculative decoding](speculative.md) for `draft`, `mtp`, `suffix`, and two-stage configurations.

---

## 4. Launcher Execution Policies (`ese serve`)

`./ese serve MODEL.gguf --policy auto` automatically inspects GGUF metadata, shards, RAM, and per-GPU VRAM to choose one of four policies:

| Policy | When to use | Core flags |
| --- | --- | --- |
| `resident` | Model fits safely in VRAM, or is dense | `-ngl 99 -fa on -ctk TYPE -ctv TYPE` (adds `--fit` if dense exceeds VRAM) |
| `hybrid` | Static CPU/GPU MoE split | `-ngl 99 --cpu-moe` (optional `--gpu-resident-moe N`) |
| `cache` | MoE fits RAM but not VRAM | Bounded RAM leases + per-device VRAM expert cache (`--expert-ram-cache`, `--expert-vram-cache`) |
| `stream` | Huge MoE exceeds safe host RAM | `GGML_CUDA_NO_PINNED=1 --defer-experts --cpu-moe` + bounded RAM/VRAM caches (`pread` default) |

Examples:

```bash
./ese serve MODEL.gguf --policy resident --kv f16
./ese serve MODEL.gguf --policy hybrid --gpu-resident-moe 6
./ese serve MODEL.gguf --policy cache --expert-ram-cache 8GiB --expert-vram-cache 4GiB
./ese serve MODEL.gguf --policy stream --expert-storage-backend pread
./ese serve MODEL.gguf -c 131072 -- --flash-kv-stream --flash-kv-sparse --jinja --metrics
```

Everything after `--` is forwarded verbatim to `llama-server`.

---

## 5. Multi-GPU Splits, Batching, and Threads

- **Multi-GPU split:** Auto mode derives `--tensor-split` from currently free VRAM per card (override with `--tensor-split 31,31,38`). Heterogeneous cards (e.g., Turing `sm_75` + Ampere `sm_86`, mixed PCIe x1/x4/x16 links) are supported with per-device expert caches and FlashKV staging.
- **Batching:** `-b 512 -ub 512` (or `-ub 1024` for maximum prefill throughput at 60K–120K; use `-ub 256` at 1M context on 10 GB cards to maximize VRAM headroom).
- **Threads:** Decode typically peaks near physical core count (`-t 8` to `-t 16`), while CPU-MoE fallback prefill scales with wider `-tb` thread counts.
- **JSON plans:** Use `./ese plan MODEL.gguf --json` to inspect every detected input and generated native argument.

---

## 6. Troubleshooting

| Symptom | Fix |
| --- | --- |
| CUDA pool allocation rejected during huge prefill | Lower `-ub` (e.g., `-ub 256`), raise `--expert-vram-reserve-mib 512`, or enable `-ctk q4_0 -ctv q4_0` with `--flash-kv-stream --flash-kv-sparse` |
| Host RAM insufficient for UVA expert pinning | Free host RAM, pass `--flash-kv-host-mib 4096 --flash-kv-dir /nvme/cache` to spill KV to NVMe, or use `--policy stream --defer-experts` |
| Long-context Gemma-4 uses too much KV VRAM | Add `--swa-compress` alongside `--flash-kv-stream --flash-kv-sparse` |
| Split GGUF fails to load | Keep all `-00001-of-000NN.gguf` shards in the same directory; for Qwen4 Engram pass `--ngram-file <engram-file>` |
| Missing `llama-server` binary | Run `./ese build` or point `ESE_SERVER=/path/to/llama-server` |
