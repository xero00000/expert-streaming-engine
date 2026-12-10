# ESE Architecture

## Goal

Expert Streaming Engine (ESE) is a local inference engine and desktop platform built on `ik_llama.cpp` and `llama.cpp`. Its central architectural principle is that neither a sparse model's full expert weights nor a 128K–1M KV cache should need to fit permanently inside GPU VRAM — **and** offloading them must never collapse throughput into host-synchronized stalls.

ESE achieves this by moving **both** hot working sets (routed MoE experts and sparse KV pages) into compact GPU-resident VRAM caches managed entirely on the GPU inside whole-model **CUDA Graphs**, backed by UVA-pinned host RAM and 4 KiB-aligned `io_uring` NVMe pools.

---

## High-Level Data Plane

```text
NVMe SSD (GGUF shards + FlashKV 4 KiB O_DIRECT NOCOW prefix/swap pool)
   │  io_uring / pread / mmap (bounded RAM / Engram / KV swap)
   ▼
Pinned System RAM (UVA-mapped host expert weights + authoritative full KV history)
   │  Line-rate PCIe DMA (Hardware Copy Engine for prefill / 128-bit UVA gather for decode)
   ▼
GPU VRAM (per device, all decode ops inside 1 whole-model CUDA Graph):
   ├── Dense weights, routers, norms, embeddings (resident)
   ├── GPU-Resident MoE Expert Cache (per-layer compact slab [ne0, ne1, S_l])
   │     • 1-warp GPU LFU-SLRU resolve + remap_ids (0 CPU sync)
   │     • Overlapped UVA miss gather concurrent with Shared/Dense FFN
   │     • Double-buffered GPU-streamed prefill (Top-R residents + ping-pong DMA)
   │     • Post-prefill idle VRAM reclamation (rolling D2D slot expansion)
   └── ESE FlashKV Phase 6B Sparse KV Cache (per full-attention layer)
         • Compact Q8 per-page min/max descriptors (-48.4% VRAM vs F16)
         • 64-SM multi-block Top-K page selector + GPU True-LRU page pool
         • Native zero-scratch Q4_0/Q8_0 FlashAttention prefill (in-kernel cp.async)
         • Hardware BAR.SYNC.AND all-(-inf) mask-tile skipping
```

---

## 1. Control Plane (`ese`) vs Data Plane (`llama-server` / `llama-cli`)

The standard-library Python launcher (`tools/ese.py`, invoked via `./ese` or `ese.exe`) is the control plane:

1. Reads GGUF headers and scalar metadata without loading tensor payloads.
2. Discovers and validates all split shards (`-00001-of-000NN.gguf`).
3. Probes available host RAM and NVIDIA per-device VRAM (`ese doctor`).
4. Selects an execution policy (`resident`, `hybrid`, `cache`, or `stream`) or honors explicit overrides.
5. Computes proportional multi-GPU `--tensor-split` ratios from free VRAM.
6. Prints (`ese plan`) or executes (`ese serve`) the exact native `llama-server` command.

The C++/CUDA runtime (`llama-server` / `llama-cli`) is the data plane. It owns model loading, GPU-resident expert streaming, FlashKV live/sparse streaming, universal speculative decoding, CUDA Graph execution, and the OpenAI-compatible HTTP API.

---

## 2. GPU-Resident Zero-Sync MoE Expert Streaming

Legacy host-driven expert offloading stalls every layer on a GPU→CPU route readback, breaks CUDA Graphs into `2 × n_layers` fragments, and falls back to CPU MoE during prefill. ESE replaces this with a native CUDA pipeline (`ggml/src/ggml-cuda/expert-cache-gpu.cu`):

### Decode Path (100% Inside Whole-Model CUDA Graphs)
- **Compact per-layer VRAM slabs:** Each MoE layer owns a compact VRAM tensor `[ne0, ne1, S_l]` holding `S_l < n_expert` physical expert slots, plus a fixed-address VRAM `remap_ids` tensor.
- **One-time UVA host pinning:** Host expert weight spans are coalesced onto OS page boundaries, checked against a host-RAM headroom safety reserve, and pinned once via `cudaHostRegister` (with Linux `MAP_PRIVATE` `mprotect` promotion when mmap'd read-only).
- **1-warp GPU LFU-SLRU resolver (`gpu_expert_resolve_kernel`):** Runs on `compute_stream` immediately after `route_ready_node` (`ARGSORT`/`TOP_K`), deduplicates routed IDs in `O(1)`, locks hits, selects eviction victims using 2-tier Hot/Probation SLRU with a decaying 4-bit LFU tie-breaker, remaps logical IDs into physical slot IDs directly in VRAM, and writes a compact miss list (`d_miss_expert`, `d_miss_slot`, `d_n_misses`).
- **Overlapped UVA miss gather (`gpu_expert_gather_misses_uva_kernel`):** Forks onto `GGML_CUDA_GPU_EXPERT_STREAM` with a compact CTA grid so PCIe 4.0 x16 miss loads (`__ldcs` 128-bit streaming loads) run concurrently with Shared-Expert FFN (Qwen3/Qwen4/DeepSeek/GLM) or Dense FFN (Gemma-4) while leaving ~88% of GPU SMs free for compute. When zero misses occur, the gather kernel exits in `< 1 µs`.
- **Multi-token speculative decode:** Supports `n_tokens = 1..16` (up to `256` total routes/layer) with cross-token deduplication inside CUDA Graphs (`ngram-mod`, `draft`, `mtp`, `suffix`).

### Double-Buffered GPU-Streamed MoE Prefill
- Reuses each layer's already-allocated decode VRAM slab (`0` extra weight VRAM) by partitioning slots into a **Top-`R` frequency-pinned resident zone** (`[0..R-1]`) plus **two ping-pong streaming buffers** (`B` experts each).
- After ubatch 0, a one-time `~0.1 ms` histogram sort promotes the `R` hottest experts per layer into `[0..R-1]` for all remaining ubatches (saving ~40–45% of prefill PCIe DMA).
- Hardware Copy Engine `cudaMemcpyAsync` (coalescing contiguous expert runs) overlaps with Tensor Core `mmq_id` compute and prefetches layer `l+1`'s opening chunks across Attention/DeltaNet boundaries.
- **Zero-copy prefill → decode handoff:** On the first decode token, `gpu_expert_adopt_prefill_slots_kernel` adopts all `S_l` experts already residing in VRAM in `< 1 µs` (`0` PCIe bytes) and seeds LFU-SLRU Hot/Probation metadata from the prefill routing histogram.

### Post-Prefill Idle VRAM Reclamation
- Single-token decode requires far less compute workspace (`~45–80 MiB`) than long-context prefill (`500–2,080 MiB`) and does not touch FlashKV dense prefill staging buffers (`128–576 MiB`) once Phase 6B sparse decode is active.
- When transitioning from prefill to single-token decode, ESE releases idle prefill compute buffers, trims the CUDA VMM/legacy scratch pool, releases idle FlashKV dense staging buffers, and expands each layer's expert slab via rolling per-layer VRAM→VRAM D2D copies (`~6 ms` total, `0` PCIe traffic), automatically shrinking back if a subsequent multi-turn prefill arrives.

---

## 3. ESE FlashKV Phase 6B (Live Streaming, Sparse GPU Cache, NVMe Tier)

Holding full `f16` KV for 128K–1M contexts exceeds consumer VRAM, while `-nkvo` host-KV fallback collapses decode speed (`< 1 tok/s`). ESE FlashKV (`ggml/src/ggml-cuda/flash-kv-sparse.cu`, `src/llama-flash-kv.cpp`) solves both prefill and decode:

- **Live layer-pipelined KV streaming (`--flash-kv-stream`):** Keeps authoritative full KV tensors in CUDA-pinned host RAM (or NVMe swap via `--flash-kv-host-mib`) and streams layers through compact 1- or 2-slot VRAM staging buffers overlapped on a dedicated CUDA copy stream.
- **Phase 6B GPU-resident sparse page cache (`--flash-kv-sparse`):**
  - During prefill, computes compact **per-page Q8 min/max K descriptors** (`48.4%` smaller VRAM footprint than F16 descriptors).
  - During single-token decode, a **64-SM multi-block Top-K kernel** scores all context pages (up to 65,536 pages at 1M tokens) against query `Q` using exact Quest-style max-dot upper bounds, preserves sink + recent windows, and selects the top-`K` pages (default `128` pages × `16` tokens = `2,048` active tokens/layer).
  - A **GPU-resident True-LRU page pool** (`256` pages = `4,096` tokens/layer in VRAM) achieves `99.5%–99.9%` steady-state page hit rates (`13,900×–107,760×` effective PCIe traffic reduction), gathering rare page misses directly over UVA inside the same single whole-model CUDA Graph.
- **Native zero-scratch QKV FlashAttention prefill:** Expands `Q4_0`/`Q8_0` KV blocks in-kernel via `cp.async` without materializing full-context `K_f16`/`V_f16` scratch tensors (saving up to `2,048 MiB` peak VRAM at 1M context).
- **Hardware `BAR.SYNC.AND` mask-tile skipping & SWA compression:** Skips all-`-inf` causal/QSA mask tiles inside MMA FlashAttention (`fattn-mma-f16.cuh`) and compacts sliding-window attention layers from `n_ctx` down to `n_swa` (`--swa-compress`, up to `7.5×` KV reduction on Gemma-4).
- **3-tier `io_uring O_DIRECT NOCOW` NVMe prefix cache (`--flash-kv-dir`):** Persists reusable prompt KV pages across sessions at up to `1,680 MiB/s` restore (`8.7×–49.4×` faster warm TTFT, 100% bit-exact).

---

## 4. Bounded Host RAM / Disk Expert Hierarchy (`cache` & `stream`)

When an ultra-large MoE model (e.g., 60–120B+) exceeds even host RAM:

```text
resident  ordinary GPU offload / native --fit
hybrid    dense tensors on GPU, routed experts in CPU RAM (+ optional GPU MoE tail)
cache     mmap-backed bounded RAM expert leases feeding adaptive VRAM caches
stream    pread/io_uring deferred disk-backed experts (--defer-experts) + bounded RAM/VRAM caches
```

All four policies enforce explicit capacities and per-device safety reserves (`--expert-ram-cache-mib`, `--expert-vram-cache-mib`, `--expert-vram-reserve-mib`), lease-scoped lifetimes so in-flight tensors are never evicted, and fail-closed validation with no silent fallback.

---

## 5. Design Invariants

- **Bounded memory:** Every cache has an explicit capacity and per-device VRAM safety reserve.
- **Zero silent fallback:** Unsupported flags or missing hardware requirements fail closed with explicit diagnostics; accelerated paths log active status and telemetry.
- **Lossless parity:** All expert caching, prefill streaming, UVA gathers, mask skipping, and VRAM reclamation preserve bit-exact (`max_abs_diff = 0.0` in CUDA unit tests) outputs against full-VRAM references.
- **Observable telemetry:** Hit rates (separating raw hits from speculative prefetch hits), evictions, DMA bytes, FlashKV page hits, and effective PCIe reduction are reported in structured logs, `/props`, and `/metrics`.

---

## Repository Layout

```text
ese                              Executable launcher front door (Linux/macOS)
ese.cmd                          Windows PowerShell launcher wrapper
tools/ese.py                     GGUF inspector, hardware detector, policy planner
ggml/src/ggml-cuda/
  expert-cache-gpu.cu            GPU-resident LFU-SLRU expert cache + GPU prefill + lookahead
  flash-kv-sparse.cu             FlashKV Phase 6B Q8 descriptors + 64-SM Top-K + UVA page cache
  fattn-mma-f16.cuh              Native zero-scratch QKV FlashAttention + all-(-inf) tile skip
src/llama-flash-kv.cpp           FlashKV live streaming + 3-tier io_uring NVMe prefix/swap pools
studio/                          ESE Studio (Tauri 2 + React + Rust desktop app)
tests/                           C++/CUDA unit tests (test-gpu-expert-cache, test-flash-kv-stream, ...) + Python tests
docs/                            Architecture, profiles, benchmarks, release notes, validation logs
```
