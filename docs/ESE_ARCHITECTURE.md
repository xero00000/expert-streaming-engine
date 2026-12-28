# ESE Architecture

## Goal

Expert Streaming Engine (ESE) is a local inference engine and desktop platform built on `ik_llama.cpp` and `llama.cpp`. Its central architectural principle is that neither a sparse model's full expert weights nor a 128K–1M KV cache should need to fit permanently inside GPU VRAM — **and** offloading them must never collapse throughput into host-synchronized stalls.

ESE achieves this by moving **both** hot working sets (routed MoE experts and sparse KV pages) into compact GPU-resident VRAM caches managed entirely on the GPU inside whole-model **CUDA Graphs**, backed by UVA-pinned host RAM and 4 KiB-aligned `io_uring` NVMe pools.

---

## High-Level Data Plane

```text
NVMe SSD (L3: GGUF shards + FlashKV 4 KiB O_DIRECT NOCOW prefix/swap pool)
   │  io_uring O_DIRECT / SQPOLL / pread (3-tier expert fills, async Engram PLE, KV swap)
   ▼
Pinned System RAM (L2: --expert-l2-ram-mib bounded pinned expert cache or UVA + full KV history)
   │  Line-rate PCIe DMA (Copy Engine prefill / 8-CTA UVA + P2P gather / async bounce lookahead)
   ▼
GPU VRAM (L1: per device, all decode ops inside whole-model CUDA Graphs — including -np 2..4):
   ├── Dense weights, routers, norms, embeddings (resident)
   ├── GPU-Resident MoE Expert Cache (per-layer compact slab [ne0, ne1, S_l])
   │     • 1-warp GPU LFU-SLRU resolve + remap_ids (0 CPU sync, n_tokens = 1..16)
   │     • Overlapped UVA + Cross-GPU P2P miss gather concurrent with Shared/Dense FFN
   │     • Budget- & PCIe-bandwidth-aware heterogeneous multi-GPU layer split
   │     • Double-buffered GPU-streamed prefill (Top-R residents + ping-pong DMA)
   │     • Elastic Unified CUDA VMM (--auto-vram: auto SWA compress + live grow/shrink, 0 PCIe)
   └── ESE FlashKV Phase 6C + TurboKV 2.0 + Radix CoW (per full-attention layer)
         • Short-context GPU-resident identity pool (100% hit, 0 misses <=4K, live transition)
         • Live Zero-Copy Radix CoW Prefix Sharing (--radix-prefix-sharing) + Chunked Prefill
         • Compact Q8 descriptors (-48.4% VRAM) + 2-level hierarchical super-pages (>128K)
         • 1-pass histogram Top-K + parallel bitonic LRU + multi-sequence (seq_id, page) tags
         • Native zero-mask FlashAttention + incremental kp_l + fused Tensor Core QSA
         • TurboKV 2.0 (turbo4_0 3.88x / turbo3_tcq 4.92x up to 1M context in 4.06 GiB KV)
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
- **Multi-token speculative & multi-sequence (`-np 2..4`) decode:** Supports `n_tokens = 1..16` (up to `256` total routes/layer) with cross-token deduplication inside CUDA Graphs across both parallel `llama-server -np 2..4` sessions and speculative chains (`sam`, `sam -> mtp`, `sam -> dflash`, `sam -> dspark`, `sam -> draft`, `ngram-mod`).
- **Heterogeneous PCIe- & budget-aware multi-GPU split + Over-RAM `io_uring O_DIRECT` bounce:** Probes per-GPU H2D PCIe bandwidth and explicit `--expert-vram-cache-mib` caps to keep slow-PCIe GPUs 100%-resident (`0` slow misses) while routing streaming layers to fast-PCIe GPUs with Cross-GPU P2P overflow pooling. When host expert weights exceed safe pinned RAM headroom, ESE automatically uses a `28–96 MiB` double-buffered pinned bounce pool with an overlapped `bounce_prefetch_worker` thread and Linux raw-syscall `io_uring O_DIRECT` (`COOP_TASKRUN`/`SQPOLL`) when weights exceed physical available RAM (or `ESE_EXPERT_DIRECT_IO=1`).

### Double-Buffered GPU-Streamed MoE Prefill
- Reuses each layer's already-allocated decode VRAM slab (`0` extra weight VRAM) by partitioning slots into a **Top-`R` frequency-pinned resident zone** (`[0..R-1]`) plus **two ping-pong streaming buffers** (`B` experts each).
- After ubatch 0, a one-time `~0.1 ms` histogram sort promotes the `R` hottest experts per layer into `[0..R-1]` for all remaining ubatches (saving ~40–45% of prefill PCIe DMA).
- Hardware Copy Engine `cudaMemcpyAsync` (coalescing contiguous expert runs) overlaps with Tensor Core `mmq_id` compute and prefetches layer `l+1`'s opening chunks across Attention/DeltaNet boundaries.
- **Zero-copy prefill → decode handoff:** On the first decode token, `gpu_expert_adopt_prefill_slots_kernel` adopts all `S_l` experts already residing in VRAM in `< 1 µs` (`0` PCIe bytes) and seeds LFU-SLRU Hot/Probation metadata from the prefill routing histogram.

### Post-Prefill Idle VRAM Reclamation
- Single-token decode requires far less compute workspace (`~45–80 MiB`) than long-context prefill (`500–2,080 MiB`) and does not touch FlashKV dense prefill staging buffers (`128–576 MiB`) once Phase 6C sparse decode is active.
- When transitioning from prefill to single-token decode, ESE releases idle prefill compute buffers, trims the CUDA VMM/legacy scratch pool, releases idle FlashKV dense staging buffers, and expands each layer's expert slab via rolling per-layer VRAM→VRAM D2D copies (`~6 ms` total, `0` PCIe traffic), automatically shrinking back if a subsequent multi-turn prefill arrives.

---

## 3. ESE FlashKV Phase 6C (Live Streaming, Resident Pool, Sparse Super-Pages, TurboKV & NVMe Tier)

Holding full `f16` KV for 128K–1M contexts exceeds consumer VRAM, while `-nkvo` host-KV fallback collapses decode speed (`< 1 tok/s`). ESE FlashKV (`ggml/src/ggml-cuda/flash-kv-sparse.cu`, `ggml/src/ggml-cuda/turbo-kv.cu`, `src/llama-flash-kv.cpp`) solves both prefill and decode:

- **Live layer-pipelined KV streaming (`--flash-kv-stream`):** Keeps authoritative full KV tensors in CUDA-pinned host RAM (or NVMe swap via `--flash-kv-host-mib`) and streams layers through compact 1- or 2-slot VRAM staging buffers overlapped on a dedicated CUDA copy stream.
- **Phase 6C GPU-resident sparse page cache (`--flash-kv-sparse`):**
  - **Short-context GPU-resident identity pool (`1 <= tpages <= poolk`):** When total active context fits inside the GPU pool (`<= 4,096` tokens/layer at default `poolk=256`), FlashKV bypasses descriptor scoring, Top-K selection, and LRU eviction completely (`100.0%` hit, `0` misses, `1/1` CUDA Graph) and seamlessly switches to sparse selection the instant context crosses `poolk` pages.
  - **Compact Q8 descriptors & 2-level hierarchical super-pages (`>128K`):** Stores per-page Q8 min/max descriptors (`-48.4%` VRAM) grouped into coarse super-pages with 32-SM parallel head aggregation, 1-pass histogram Top-K (`2.46×` faster at 1M), parallel bitonic LRU eviction, and per-sequence `(seq_id, logical_page)` tags for multi-sequence `-np 2..4` serving.
  - **Graduated `TurboKV` (`-ctk/-ctv turbo4_0` & `turbo3_tcq`):** Compresses KV caches **`3.88×` (`turbo4_0`)** and **`4.92×` (`turbo3_tcq`)** vs `f16` using Walsh-Hadamard rotation + Lloyd-Max / trellis-coded quantization, full CUDA Graph destination-pointer indirection (`cdst_indirect`), hybrid Tensor-Core prefill, and native FlashKV Sparse + Qwen4Exp QSA + Gemma-4 support.
  - **Hardware TMU Block-Compressed KV (`--kv bc5_tmu`; `--kv bc6h` experimental):** Stores K/V directly in single-copy virtual-VA `cudaArray` hardware textures (`ggml/src/ggml-cuda/tmu-kv.cu`, `0.00 MiB` linear DRAM duplication) and decodes via dedicated GPU Texture Mapping Units (`tex2D`). `bc5_tmu` (~4.125-bit `BC5_SNORM` + FWHT-128, `3.88×` vs `f16`) is production-ready; `bc6h` (~3.0-bit padded `BC6H_SF16` HDR) is experimental.
- **Native zero-mask FlashAttention, incremental `kp_l` & fused Tensor Core QSA:** Eliminates host mask allocations (`-94.8%` host compute RAM), replaces full-length `kr_l` VRAM (`-1.87 GiB` at 1M), skips all-`-inf` tiles via `BAR.SYNC.AND`, and compacts SWA layers (`--swa-compress`, up to `7.5×` KV reduction on Gemma-4).
- **3-tier `io_uring O_DIRECT SQPOLL` NVMe prefix cache & 100%-NVMe Sparse KV (`--flash-kv-dir`):** Persists reusable prompt KV pages asynchronously via a non-blocking server background `ingest_thread` (`1.51×–3.19×` lower stall, up to `1,680 MiB/s` restore, `8.7×–49.4×` faster warm TTFT), and streams 100%-SSD sparse KV pages via a `26.7 MiB` pinned host LRU (`8.02×` faster SSD-KV decode).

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
- **Observable telemetry:** Hit rates (separating raw hits, L2 RAM hits, and speculative prefetch hits), evictions, DMA bytes, FlashKV page hits, Radix CoW zero-copy savings, and Peak Host RSS (`VmHWM`) are reported in structured logs (`ESE Memory Diet`), `/v1/ese/telemetry`, `/props`, `/metrics`, and ESE Studio 2.0 Mission Control HUD.

---

## Repository Layout

```text
ese                              Executable launcher front door (Linux/macOS)
ese.cmd                          Windows PowerShell launcher wrapper
tools/ese.py                     GGUF inspector, hardware detector, policy planner
ggml/src/ggml-cuda/
  expert-cache-gpu.cu            GPU-resident LFU-SLRU expert cache + GPU prefill + Direct-IO bounce + lookahead
  flash-kv-sparse.cu             FlashKV Phase 6C resident pool + Q8 super-pages + 1-pass Top-K + multi-seq cache
  turbo-kv.cu                    Graduated TurboKV (turbo4_0 / turbo3_tcq) with CUDA Graph indirection & MMA prefill
  tmu-kv.cu                      Hardware TMU block-compressed KV caches (bc5_tmu + experimental bc6h) with single-copy VMM cudaArray storage
  fattn-mma-f16.cuh              Native zero-scratch QKV FlashAttention + all-(-inf) tile skip
src/llama-flash-kv.cpp           FlashKV live streaming + 3-tier io_uring NVMe prefix/swap pools
studio/                          ESE Studio (Tauri 2 + React + Rust desktop app)
tests/                           C++/CUDA unit tests (test-gpu-expert-cache, test-flash-kv-stream, ...) + Python tests
docs/                            Architecture, profiles, benchmarks, release notes, validation logs
```
