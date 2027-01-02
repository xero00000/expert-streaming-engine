# Changelog

All notable user-visible changes to Expert Streaming Engine are recorded here.
Release dates use UTC and the release notes under `docs/releases/` remain the
authoritative historical record for each tag.

## [2.20.0] - 2027-01-02

### Added

- **Hardware-Roofline Speedups (Waves 1–4) Across CUDA, Sampler, Server Swarm & ARMv9/x86 CPU** (`ggml/src/ggml-cuda/{vecdotq.cuh,mmq.cuh,mmq_id_common.cuh,norm.cu,norm.cuh,topk-moe.cu,tmu-kv.cu,expert-cache-gpu.cu}`, `ggml/src/{ggml-cuda.cu,ggml.c,ggml-moe-prefetch.cpp}`, `src/{llama.cpp,llama-context.h,llama-build-context.cpp,llama-sampling.cpp,llama-expert-cache.cpp,llama-dflash.cpp,llama-fusespec.cpp,llama-deepseek-v41-runtime.cpp}`, `src/graphs/build_qwen4exp.cpp`, `common/sampling.cpp`, `examples/server/{server-queue.h,server-queue.cpp,server-context.cpp}`):
  - **256-Stream Swarm Speedup (`Qwen4-Alembic-Flash-10B`, 3 consumer GPUs):** Lifts full `1.05M`-context `80+80+96` live chat E2E (`81,428` tokens) from `484.1 → 556.5 tok/s` (`+15.0%`, **`897.7 tok/s`** all-live / **`998.0 tok/s`** peak) in `21.82 GiB` VRAM (`-440 MiB`), and hits **`1,347.2 tok/s`** pure decode (`temp=0.0`) / **`1,044.7 tok/s`** (`temp=0.7`) via sharded per-waiter `server_response` queues (`notify_one()`), uncapped `target_argmax_only <= 2048`, default-on `ESE_CUDA_BF16_WIRE` (`>= 16 KiB`), cached `inp_swarm_wh` upload, register-sign `IQ3_XXS`, 30-layer fused `SILU` `ssm_norm`, register-pipelined `BC5_TMU` decode, and Tensor-Core `LastKV + bc5_tmu` MMA LSE prefill (`1,318.4 tok/s`, 100% token-identical to `F16`).
  - **Zero-Flag Single-GPU Auto-Pinning (`+51.6%`) & Pinned Zero-Alloc Raw-Float Top-K (`+37.9%`):** Automatically pins `split_mode = NONE` to the fastest fitting GPU when `n_seq_max <= 4` (`96.4 → 146.1 tok/s` on `UD-IQ4_XS`), allocates `buf_output` in pinned `CUDA_Host` memory, and streams raw `float*` logits into a stack Top-K buffer (`101.25 → 139.67 tok/s` on `--temp 0.7`, `2,581 → 2,833.5 tok/s` `pp1371`).
  - **ARMv9 / CPU Edge Ceiling:** Replaces ARM `isb` barrier with `yield` + `acq_rel` atomics, adds zero-alloc NEON + AVX2 `ggml_delta_net_row_step_simd` with dynamic atomic head stealing, and auto-enables `repack_tensors` under `--no-mmap` on `__aarch64__`.

### Changed

- **Audited Dead-Code Purge & Website `v2.20.0` Refresh:** Removed `736` lines of pure `#if 0` dead code across 9 backend/runtime files (`llama.cpp`, `ggml-vulkan.cpp`, `solve_tri.cu`, `ggml-cuda.cu`, `softmax.cu`, `ggml-backend.cpp`, `iqk_cpu_ops.cpp`, `unary.cu`, `ggml-sycl.cpp`) and updated `website/` to `v2.20.0` with the new 256-stream optical-zoom hero showcase (`hero-256-streams.mp4`).

### Fixed

- **Planner 4 GiB `--expert-ram-cache-mib` Cap (`tools/ese.py`, GitHub `#33`):** Scaled default expert RAM cache capacity to fit the model within safe available host RAM headroom (`<= 80%` for `cache`, `<= 65%` for `stream`) instead of capping at `4096 MiB`, preventing heavy prefill eviction thrashing on multi-hundred-expert MoEs when ample host RAM is free.
- **Windows `ESE Studio CI` Rust Clippy (`studio/src-tauri/src/lan_remote.rs`):** Gated Linux-only `fs` and `path::Path` imports with `#[cfg(target_os = "linux")]` so `-D warnings` passes cleanly on Windows targets.
- **Latent `future_relay_ptr` Offset (`src/llama.cpp`):** Fixed `&ctx.future_relay_ptr[1]` → `[2]` matching the header offset layout.

## [2.19.0] - 2026-12-31

### Added

- **Native Embedded `LastKV` (`10L -> 1L` Donor KV, `38.8×` Compression w/ `bc5_tmu`) & `Q8_0` GDN State (`--ssm-state-q8`)** (`src/{llama-lastkv.h,llama-lastkv.cpp,llama-delta-net.cpp,llama-model-loader.cpp,llama.cpp}`, `src/graphs/build_qwen4exp.cpp`, `ggml/src/ggml-cuda/delta-net.cu`, `common/{common.h,common.cpp}`):
  - Loads embedded `DualSubspaceKVAdapter` weights (`lastkv.*`) so consumer QSA layers project far-context KV from a single donor layer (`L27`) plus a `128`-token sliding window (`--lastkv [auto|on|off]`), and halves 30-layer CUDA GatedDeltaNet recurrent state (`30 MiB -> 15 MiB/slot` via `--ssm-state-q8`).
  - Live verified with **[`Qwen4-Alembic-Flash-10B`](https://huggingface.co/xero0000/Qwen4-Alembic-Flash-10B)** (`64E`, `10.2B` / `3.1B` active): runs **`256` simultaneous live coding streams (`80 + 80 + 96` slots × `4,096` ctx = `1.05M` aggregate context) at `484.1 tok/s` in `22.25 GiB` VRAM** across 3 consumer GPUs (`RTX 3060 Ti 8G + RTX 2080S 8G + RTX 3080 10G`), hits **`127.4`–`135.6 tok/s`** single-stream MTP decode on `RTX 3060 Ti`, leads `8B–12B` peer models on `flash_eval_32` (`34.4%` `pass@1` / `50.0%` `pass@8`) and live-compiled Systems Gauntlet (`4/6` 1-shot → `5/6` Swarm vs. `0/6` peers), and runs **`65.40 tok/s` prefill / `14.36 tok/s` decode** in `85.59 MiB` KV+GDN state on a `12 GB` Galaxy S25 Ultra (`--no-mmap`).
- **Inference Top-K Expansion (`--moe-topk-alpha`) & Swarm Expert Diversity (`ESE_SWARM_EXPERT_DIV`)** (`src/graphs/build_qwen4exp.cpp`, `src/llama-mhc-loop.{h,cpp}`):
  - Expands inference MoE routing (`top-8 -> top-12`, held-out `val_code_ppl`: `1.5138 -> 1.5114`) and adds deterministic per-slot router diversity for multi-agent swarms.
- **ESE Studio Android → PC LAN Remote Agent Control & Mobile Viewport Scaling** (`studio/src-tauri/src/{lan_client.rs,lan_remote.rs,hotspot.rs,agent.rs,lib.rs}`, `studio/src/components/{RemoteAgentPane.tsx,HotspotPane.tsx,AgentPane.tsx}`, `studio/src/{App.tsx,App.css,lan-remote-client.ts,platform-ui.ts}`, `studio/index.html`, `studio/tests/remote-pc-agent-ui.test.mjs`):
  - Enables Android ESE Studio to pair over LAN with a Desktop ESE Studio workstation for remote coding-agent/swarm control, and fixes mobile responsive pane scaling and accidental pinch-zoom drift (`3/3` UI tests passing).

## [2.18.0] - 2026-12-30

### Added

- **Native Elastic Growing KV Cache (`--kv-auto` / `--kv-elastic`) + GGUF/VRAM Prescan** (`ggml/include/ggml-cuda.h`, `ggml/src/ggml-cuda.cu`, `ggml/src/ggml-cuda/tmu-kv.{cuh,cu}`, `include/llama.h`, `src/{llama-context.h,llama-cparams.h,llama.cpp}`, `common/{common.h,common.cpp}`, `examples/server/{server-context.h,server-context.cpp}`, `tools/ese.py`):
  - Eliminates fixed `-c` context guesswork and server restarts: prescans model KV footprint (including hybrid GDN/QSA layers, sparse RoPE bounding boxes, and compute-buffer headroom) against actual post-weight free VRAM to set a safe `soft_limit` automatically, booting at `4,096` tokens (`40.6 MiB` mapped KV on `bc5_tmu`, `100.0 MiB` on `q8_0`) and growing live on demand via zero-copy CUDA VMM slabs (`f16`/`q8_0`/`q4_0`) or GPU-direct `cudaMemcpy2DArrayToArrayAsync` (`bc5_tmu`).
  - Live verified on `Qwen4-35B-Alembic-v6-UD-IQ4_XS` (3 consumer GPUs, zero `-c` flag): `4K → 12K` in `4.85–5.00 ms`, `12K → 28K` in `7.37–8.36 ms`, `28K → 56K` in `10.37 ms`, **mid-generation boundary crossing** (`57,344 → 90,112` in `16.24 ms`, zero truncation), one-jump `4K → 128K` in `18.45–20.30 ms`, and **`6/6` PASS on `126,152`-token single-stream `bc5_tmu` NIAH** (10/50/90% depth, dense `1.37–1.42K pp / 45.2–48.7 tg` & `--tmu-sparse-kv` `1.43–1.47K pp / 46.5–48.9 tg` in `22.1–22.2 GiB` VRAM).
- **Dynamic DAG-Priority Peer-to-Peer Swarm (`--dynamic-swarm`, `--hot-slots N`)** (`agent/ese_agent/swarm/{router.py,blackboard.py,coordinator.py,worker.py}`, `agent/ese_agent/ese/slot_pool.py`, `agent/ese_agent/cli.py`, `agent/tests/test_dynamic_swarm_kv.py`):
  - Auto-sizes swarm worker count and per-task context budget from task DAG structure and server telemetry, prioritizing critical-path active peers in `HOT` VRAM slots while transparently spilling blocked peers to `30.00 MiB` `.gdn` cartridges (`63.17 ms` spill / `97.94 ms` restore verified live on GPU; `50/50` pytest passing).

### Changed

- **Verified Upstream `llama.cpp` CUDA & KV Speedups (`+6.3%` 16-Stream MoE Decode, 100% Bit-Exact)** (`ggml/src/ggml-cuda/{multiadd.cu,mmvq-templates.cuh}`, `src/llama-build-context.cpp`):
  - Ports 16-byte `float4` vectorized `multi_add` for Qwen4 mHC pre-mix (adapted from `#36036`) and single-iteration loop elimination for small-K subwarp & grouped MoE MMVQ (adapted from `#36163`), lifting `Qwen4-35B` `-np 16` `bc5_tmu` aggregate decode **`314.34 → 334.10 tok/s` (`+6.3%`)**, `-np 16` prefill **`1,203.32 → 1,220.95 tok/s` (`+1.5%`)**, and single-stream `tg128` **`92.75 → 94.08 tok/s` (`+1.4%`)** with bit-exact greedy parity.

### Fixed

- **RoPE K-Shift Magnitude Guard (`src/llama-build-context.cpp`, upstream `#36012`):** Avoids re-applying the RoPE magnitude scaling factor on KV K-shift rotations.
- **Elastic VMM Buffer Clear Bound (`ggml/src/ggml-cuda.cu`):** Bounds `ggml_backend_cuda_buffer_clear` to `mapped_bytes` rather than the full reserved VA span when clearing elastic VMM KV buffers.

## [2.17.0] - 2026-12-29

### Added

- **Native GDN Continual Learning Cartridges (`30.00 MiB`, O(1) State, `0` KV)** (`include/llama.h`, `src/{llama-context.h,llama-delta-net.cpp,llama-kda.cpp,llama.cpp}`, `common/{common.h,common.cpp}`, `examples/server/{server-context.h,server-context.cpp,server-task.h,server.cpp}`, `agent/ese_agent/ese/{client.py,cartridge.py}`, `agent/ese_agent/cli.py`, `agent/tests/test_cartridge.py`):
  - Adds `--gdn-cartridge`, `/slots/{id}?action=save-gdn|restore-gdn|clear-gdn`, and `ese cartridge` CLI commands to export/mount fixed-size BF16-portable `30.00 MiB` recurrent-state cartridges at `n_past = 0` (`49 ms` save / `101.5 ms` mount, cross-compatible between F32 and `--ssm-state-bf16`, beating `S=0` and `S=wrong` on unseen code & synthetic APIs with exact `diff = 0.000000` repeatability; `44/44` pytest passing).
- **KL-Anchored `482.6 KiB` Native GGUF TTT-LoRA Cartridges** (`tools/ttt_lora_cartridge.py`, `agent/ese_agent/cli.py`):
  - Builds native `482.6 KiB` `.lora.gguf` cartridges hot-swappable on live `llama-server --lora` at `n_past = 0` using a surprisal-weighted KL-anchored objective (`--kl-weight 3.0` default) that cuts unseen API answer PPL **`7.27×`** (single API) and **`6.36×`** (4 APIs packed in one `482.6 KiB` adapter) while keeping unrelated code generation byte-for-byte identical.
- **RoPE-Safe Bounding-Box + Participation-Ratio Adaptive Sparse `bc5_tmu` KV Decode (`--tmu-sparse-kv`)** (`ggml/include/ggml-cuda.h`, `ggml/src/ggml-cuda/{tmu-kv.cuh,tmu-kv.cu}`, `src/llama.cpp`, `common/common.cpp`):
  - Adds an SM-saturated 2-kernel sparse block selector filtering high-frequency RoPE channels ($\theta_j (B-1) \ge \pi/2$) with Participation-Ratio (`PR`) dynamic budget sizing: **`2.60×`** decode speedup at 64K (`23.08 -> 59.94 tok/s`, `1.76×` @ 32K, `1.29×` @ 16K on 36-layer `Qwen3-4B-MoE`) and **`+17.4%`** decode with **`3/3` NIAH PASS & `0.000 ΔPPL`** at 32K on `Qwen3.6-35B` (vs unfiltered Quest `2/3` NIAH fail).
- **Multi-GPU Parallel `cachestat` + `io_uring` `O_DIRECT` GGUF Loader (`load_all_data_multi`)** (`src/{llama-model-loader.h,llama-model-loader.cpp,llama.cpp}`):
  - Probes active GPU byte ranges via Linux `SYS_cachestat` (syscall 451), coalesces adjacent tensors (`gap <= 256 KiB`, up to `16 MiB` extents), and loads all discrete GPUs + host contexts simultaneously via zero-dependency `io_uring` `O_DIRECT` (cold) or parallel warm page-cache copies into per-GPU CUDA-pinned double-buffers (`1.41–1.44×` faster cold NVMe 3-GPU boot `17.4–17.8s -> 12.3s`, `1.33×` faster warm RAM boot `13.84s -> 10.38s`, 100% bit-exact greedy parity; `ESE_FAST_LOAD=0` legacy fallback).
- **Local-Teacher GPU Handoff / Self-Hibernate (`agent/ese_agent/ese/hibernate.py`, `agent/ese_agent/tools/gpu_handoff.py`, `agent/ese_agent/ese/client.py`, `agent/ese_agent/{cli.py,ui/tui.py,core/agent.py}`, `tools/ese.py`):**
  - Lets a locally hosted model safely save its exact KV/SSM cache (`POST /slots/{id}?action=save`), unload weights to `0 MiB` inference VRAM, run GPU training/eval/quantization jobs with full VRAM, reload weights, restore the exact KV/SSM cache (`POST /slots/{id}?action=restore`), and continue directly from the returned logs & `summary_files` (verified live on 3-GPU `Qwen4-35B` `bc5_tmu`: `1,579/1,579` = `100%` `cached_tokens` hit after full unload/reload).
  - Exposes self-teaching agent tools (`gpu_handoff_run`, `gpu_handoff_status`) + immutable system prompt guidance, TUI commands (`/hibernate`, `/wake`, `/train <cmd>`), CLI subcommands (`ese hibernate`, `ese wake`, `ese gpu-handoff`, `ese --resume-hibernate`), and default `--slot-save-path` on `ese serve`.

### Fixed

- **Slot Restore `n_past` Sync (`examples/server/server-context.cpp`):** Updates `slot->n_past` and resizes `slot->cache_tokens` after `SERVER_TASK_TYPE_SLOT_RESTORE` so restored slots immediately report exact restored token counts and trigger zero-reprefill prompt cache hits.
- **`-np 1` + `--ssm-state-bf16` + `--spec-ckpt-mode per-step` Init (`src/llama.cpp`):** Routes single-slot BF16 SSM speculative checkpoints through Zero-Replay Deferred Rollback (`llama_qwen4exp_ms_deferred_init`) instead of failing startup preallocation.

## [2.16.0] - 2026-12-29

### Added

- **Shared Multi-Slot Native GPU MTP (`-np 2..32`) & Parallel Speculative Sampling** (`include/llama.h`, `src/llama-context.h`, `src/llama.cpp`, `src/graphs/build_qwen4exp.cpp`, `common/{common.h,speculative.h,speculative.cpp}`, `examples/server/server-context.cpp`):
  - Shares one single 1-layer `ctx_mtp` across `slots[0..N-1]` (`+0.82–0.94 GiB` total VRAM), batches all active slots into 1 `llama_decode(ctx_mtp)` per draft depth and 1 batched accept pass via multi-row GPU `ggml_argmax_prob` (`<= 64` rows, 64K top-BPE shortlist), and adds zero-copy Radix CoW MTP prefix attachment (`common_speculative_mtp_copy_prefix`).
  - Parallelizes `speculative_decoding_accept()` across the CPU sampling thread pool (`+8%` wall speedup at `-np 16`).
  - Verified on `Qwen4-35B` (`IQ4_XS`, `bc5_tmu`, `--ssm-state-bf16`, 3 consumer GPUs): **`239.8 tok/s` gen (`59.9/stream`, `82.3%` accept)** at `-np 4`, **`270.2–297.5 tok/s`** at `-np 8`, and **`326.5–336.2 tok/s` (`71.8–73.3%` accept, `2.77×` vs pre-v2.16 SAM)** at `-np 16`.
- **Zero-Replay Deferred DeltaNet, SSM-Conv1D & PLE Rollback (F32 & BF16 SSM)** (`ggml/src/ggml-cuda-batch-copy.h`, `ggml/src/ggml-cuda.cu`, `include/llama.h`, `src/llama.cpp`, `src/graphs/build_qwen4exp.cpp`, `common/speculative.cpp`):
  - Logs compact 260-float rank-1 DeltaNet updates plus Conv1D and layer-1 PLE inputs during target verification and commits accepted prefixes in one `~0.2 ms` batched GPU pass (`LLAMA_SPEC_CKPT_RESTORE_DIRECT`, zero target replay, `+112 MiB/GPU` at `-np 32` vs prior OOM).
- **Fused 1-Launch Multi-Run DeltaNet & SSM-Conv1D CUDA Kernels + Batched `Qwen4Exp` Radix Prompt-Tail Co-Batching** (`ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cuda/{delta-net,ssm-conv}.cu`, `src/llama-delta-net.{h,cpp}`, `src/graphs/build_qwen4exp.cpp`, `examples/server/server-context.cpp`):
  - Cuts 63-slot Radix follower prompt fan-out **11.6× (`13,084 ms → 1,131 ms`)** and reaches **`587.8 tok/s` gen / `485.9 tok/s` wall** at `-np 64` (`23.79 GiB` VRAM).
- **Turbo `64×` Parallel Thought Collapse & Smart `qwen4exp` Auto-Planning** (`agent/ese_agent/ese/thought_collapse.py`, `agent/ese_agent/{cli.py,ui/tui.py}`, `tools/ese.py`):
  - Fixes Radix CoW prompt prefix sharing (moves branch strategy suffix to end of `user_prompt`) and adds live background verification early-exit + straggler cutoff, cutting 64× collapse wall time **2.95× (`24.2 min → 8.2 min`, peak `491.3 tok/s`)**.
  - Auto-selects `--ese-ple-mode mmap` (Linux), `--ssm-state-bf16` (`slots > 1`), and `--spec-type mtp:n_max=1,p_min=0.0` (`1 <= slots <= 16` on CUDA) for `qwen4exp` in `tools/ese.py`.

### Fixed

- **Critical `--ssm-state-bf16`, `target_argmax_only` & `MTP` Fixes** (`src/llama.cpp`, `examples/server/server-context.cpp`):
  - Copies `s_ssm_l` in `llama_kv_cache_try_direct_s_copy` (BF16 SSM Radix CoW), allocates `s_ssm_l_shadow` in `checkpoint_alloc_shadows`, serializes/restores `s_ssm_l` in slot snapshots, adds a split-ubatch RAII guard for `target_argmax_only`, and fixes `MTP` `n_decoded == 0` hidden-row indexing (`slot.i_batch - i`).

## [2.15.0] - 2026-12-29

### Added

- **Desktop Vulkan Backend, Hardware TMU `bc5_tmu` on Vulkan & Dual-GPU (`dGPU + iGPU`) Support** (`ggml/src/ggml-vulkan.cpp`, `ggml/src/vulkan-shaders/{mul_mat_vec_q4_0_laptop,mul_mat_vec_q4_k_laptop,mul_mat_vec_iq4_xs_laptop,tmu_bc5_common,tmu_bc5_encode,tmu_bc5_decode,tmu_bc5_sync,flash_attn_bc5_tmu,flash_attn_bc5_split_k_reduce}.comp`, `ggml/src/vulkan-shaders/vulkan-shaders-gen.cpp`, `tests/test-tmu-kv-vulkan.cpp`, `tools/hardware_profile.py`, `tools/ese.py`, `studio/scripts/{stage-runtime,windows-cpu-runtime}.mjs`, `.github/workflows/{studio-ci,release}.yml`):
  - Adds custom non-DP4A coalesced `uvec4` laptop matvec compute shaders (`Q4_0`, `Q4_K`, `IQ4_XS`) with subgroup-16/32 and optional native FP16 variants, auto-dispatched on non-DP4A, Intel iGPU, and Maxwell GPUs.
  - Ports Hardware TMU `bc5_tmu` (`VK_FORMAT_BC5_SNORM_BLOCK` + `FWHT-128`, `4.125 b/e`, `3.88×` vs FP16) to `ggml-vulkan` with both zero-copy mutable `R32G32B32A32_UINT` storage views and `vkCmdCopyBufferToImage` staging fallback for older GPUs, wired across `CPY`, `GET_ROWS`, `SET_ROWS`, and fused FlashAttention (`BC5`/`F16`/`Q4_0`/`Q8_0` and mixed head dims).
  - Adds `tests/test-tmu-kv-vulkan.cpp` (`33/33` parity cases) and verifies honest Surface Book Maxwell `1 GiB` Vulkan performance (`330.9 tok/s` `pp512`).
  - Adds Vulkan GPU enumeration, CUDA/Vulkan deduplication, packaged Vulkan runtime selection, `--dual-gpu` `dGPU + iGPU` auto-planning with low-bandwidth iGPU guardrails, and Desktop-only **Vulkan GPU** / **Hybrid (`dGPU + iGPU`)** LAN Server modes in ESE Studio (leaving Android untouched).
- **Native Desktop ESE Agent UI & NDJSON Bridge** (`studio/src/components/AgentPane.tsx`, `studio/src-tauri/src/agent.rs`, `agent/ese_agent/studio_bridge.py`, `agent/tests/test_studio_bridge.py`, `studio/tests/desktop-agent-ui.test.mjs`):
  - Adds an integrated Desktop ESE Agent & Swarm UI inside ESE Studio supporting both local servers and remote LAN multi-GPU workstations (`http://<lan-ip>:8080/v1`), structured tool-approval prompts, workspace switching, and memory inspection.
  - Stages `ese_agent` into desktop Studio bundles and standalone Windows `ese.exe` so `ese agent` works out of the box.
- **Dedicated Desktop LAN Server UX** (`studio/src/platform-ui.ts`, `studio/src/components/HotspotPane.tsx`, `studio/src-tauri/src/hotspot.rs`, `studio/tests/desktop-lan-server-ui.test.mjs`):
  - Cleanly separates Desktop **LAN Server** (Linux/Windows CPU, CUDA, Vulkan, and Dual-GPU modes) from Android's **AI Hotspot** mobile UX.

### Changed

- **Widened Graph Split-Input Capacity (`GGML_SCHED_MAX_SPLIT_INPUTS=256`)** (`ggml/src/ggml-backend.cpp`):
  - Raises `GGML_SCHED_MAX_SPLIT_INPUTS` from `64` to `256` to support multi-slot per-layer embedding and loop-adapter graphs without split-buffer overflow.

### Fixed

- **8 Live-QA Windows Reliability Fixes** (`tools/ese.py`, `tools/hardware_profile.py`, `ese.cmd`, `agent/ese_agent/`, `studio/src-tauri/src/{lib,hotspot,hub,sweep,telemetry}.rs`, `studio/scripts/linuxdeploy-runtime.c`):
  - Routes Windows oversized MoE auto-policy cleanly to CPU-backed `hybrid` offloading instead of Linux-only bounded-RAM `cache`/`stream` modes.
  - Hardens legacy NVIDIA driver / pre-Turing fallback (including pre-R495 drivers rejecting `compute_cap` and Maxwell/Pascal `sm_50`/`sm_61` GPUs) to select packaged Vulkan or CPU runtimes automatically.
  - Fixes Windows NTFS FlashKV persistence (`--flash-kv-no-direct` + `\\?\` / `\\?\UNC\` verbatim prefix stripping across Studio), unlocking `17.8×` faster warm context reload.
  - Uses Windows `taskkill.exe /PID <pid> /T /F` process-tree teardown and `CREATE_NO_WINDOW` across managed servers, sweeps, probes, and agent subprocesses.
  - Hardens `ese.cmd`, `ese_agent` TUI/CLI, and subprocess I/O against Windows `cp437` console encoding crashes.
  - Adds KV `head_dim` divisibility validation (`32` for `q4_0`/`q8_0`, `128` for `turbo4_0`/`turbo3_tcq`/`bc5_tmu`) in `tools/ese.py` before launch.
  - Excludes host `libvulkan.so*` from Linux AppImage bundling in `studio/scripts/linuxdeploy-runtime.c`.

## [2.14.0] - 2026-12-28

### Added

- **Hardware TMU Block-Compressed KV Caches (`--kv bc5_tmu`, `--kv bc6h` Experimental)** (`ggml/include/ggml-tmu-kv.h`, `ggml/src/ggml-tmu-kv.cpp`, `ggml/src/ggml-cuda/tmu-kv.{cu,cuh}`, `ggml/src/ggml-cuda.cu`, `ggml/src/ggml-cuda/{fattn,cpy,getrows,set-rows}.cu`, `tools/ese.py`, `scripts/ese_auto_tuner.py`, `studio/`, `tests/test-tmu-kv-cuda.cpp`):
  - Adds `GGML_TYPE_BC5_TMU` (`4.125 bits/element`, `3.88×` smaller than FP16) backed by persistent `cudaArray` + `surf2Dwrite` + `tex2D<float2>` hardware TMU decoding with single-copy CUDA VMM reservation (`0.00 MiB` duplicate linear DRAM), `FWHT-128` pre-rotation, and bit-exact NVIDIA Turing/Ampere `36/72/144` palette matching.
  - Verified on `Qwen4-35B-Alembic-v5` (3 consumer GPUs): full `wikitext-2-raw` (`145 × 2048 = 296,960` tokens, paired `--kl-divergence` vs FP16 `6.0083`) **`6.0238`** (`+0.26%`, Mean KLD `0.01257`, `95.05%` same top-1) vs `q4_0` (`6.0123`, KLD `0.00872`) and `turbo4_0` (`6.0154`, KLD `0.00900`), while `bc6h` degrades (`7.4012`, KLD `0.28488`); **100% NIAH recall at 26.3K & 34.5K**, and **`71.83 tok/s`** at 26K decode (faster than `q4_0` `70.10` and `+3–5.4%` faster than `turbo4_0` `69.73`).
  - Exposes `bc5_tmu` as a first-class KV option across CLI (`--kv bc5_tmu`), `ese_auto_tuner.py`, ESE Studio Settings / Model Config Drawer / Config Sweeper, and marks `bc6h` (`5.33×` padded) explicitly experimental.
- **Qwen4-35B High-Concurrency Serving Overhaul (`64 Streams @ 788.4 tok/s`, `128K` Total Context)** (`ggml/src/ggml-cuda/{delta-net.cu,ssm-conv.cu,indexer_topk.cu,mmvq.cu,mmvq-templates.cuh,mmvq-args.h}`, `src/graphs/build_qwen4exp.cpp`, `src/llama-delta-net.{h,cpp}`, `src/llama.cpp`):
  - Hoists DeltaNet dense projections outside per-sequence loops with 1-launch CUDA-Graph-safe indexed multi-seq `ssm_conv` and `delta_net` kernels, adds direct batched physical-`kv_idx` QSA attention on `bc5_tmu`/quantized KV, upgrades pinned H2D staging to auto-grow up to `8 MiB`, replaces `O(N*kv.n)` scans with `O(1)` incremental row tracking, widens grouped MoE MMVQ (`mmvq_moe_group`) up to `N <= 64`, and adds opt-in `--ssm-state-bf16` (`-47.5%` recurrent slot VRAM).
  - Verified on 3 consumer GPUs (`RTX 3060 Ti 8G + RTX 2080S 8G + RTX 3080 10G`, `24.2 GiB` VRAM): **`788.4 tok/s`** across **64 concurrent streams** (`12.3 tok/s/stream`, up from OOM at 32 streams; `+1.70×` at `-np 8/16`, `456.6 tok/s` at `-np 32 × 4K`, `617.6 tok/s` at `-np 48`).
- **Native Nemotron 3 / 3.5 MTP Self-Speculation & Lossless Mamba-2 Rollback** (`src/llama-hparams.cpp`, `src/graphs/`, `common/speculative.cpp`, `convert_hf_to_gguf.py`, `gguf-py/`, `tests/test-nemotron-mtp.cpp`):
  - Preserves and runs native NextN/MTP blocks on `NEMOTRON_H` / `NEMOTRON_H_MOE` models with bit-exact Mamba-2 conv + SSM state checkpointing and rollback.
- **`mHC-Loop-v2` Dynamic Looping & 3-Graph Split Decode** (`src/llama.cpp`, `src/graphs/`, `src/llama-context.h`):
  - Adds delta routing, adaptive per-token halting, and 3-graph split decode.
- **Unified `ese` Coding Agent, Single-Task Swarm, Continuous Learning & Harness² (`agent/`)**:
  - Adds the ESE-native autonomous coding agent, single-task swarm runner, continuous learning memory, and Harness² verification evolver.
- **Flagship ESE Product Website (`website/`)**:
  - Launches the interactive 3-tier Rig Planner (`bc5_tmu`, `turbo3_tcq`, `kvbits`, `q4_0`), verified Benchmarks Leaderboard, Hugging Face Model Hub, and consumer-rig vs. cloud A100 economics comparison.

### Changed

- **Verified P0 `"cutlass"` `ptxas` Kernel Wins** (`ggml/src/ggml-cuda/{mmq.cuh,mmq_id_common.cuh,mmvq-templates.cuh,tmu-kv.cu}`):
  - Applies 3 verified P0 `sm_86` `ptxas` kernel wins (`mul_mat_q_id<Q4_K>` `0 B` spills / `145 -> 126` regs; `mul_mat_q<Q4_K>` `300 -> 8 B` spills; `fused_mul_mat_vec_q<IQ4_XS, 1>` `71 -> 64` regs / `+14.3%` occupancy) plus `BC5+BC5` decode spill elimination (`16 -> 0 B`, `+2.1–4.2%`).

### Fixed

- **`mhc_loop_split_v2` Multi-Request Crash** (`src/llama.cpp`):
  - Preserves and resizes split-slot `cache_copies` and `dsa_cache_copies` across slot invalidation and reuse (verified at `103.5 tok/s` across consecutive server requests).

## [2.13.1] - 2026-12-28

### Fixed

- **Qwen4Exp Missing-PLE Error Diagnostics & Companion `.gguf_file` Auto-Discovery (Issue #32)** (`src/llama-hparams.cpp`, `common/common.cpp`, `tools/ese.py`, `studio/src-tauri/src/hub.rs`, `studio/src/App.tsx`, `tests/test-qwen4exp-fixture.cpp`, `tests/test_ese_launcher.py`):
  - Splits `per_layer_token_embd.weight == nullptr` from the PLE shape check in `src/llama-hparams.cpp` to emit an actionable error message naming split shards and `--ngram-file <engram-table.gguf_file> --defer-ple`.
  - Automatically bundles companion `*engram*.gguf_file` / `*ple*.gguf_file` tables into Hugging Face Hub download variants in ESE Studio (`hub.rs`) so `start_download` fetches them alongside the `.gguf`.
  - Automatically discovers sibling `*engram*.gguf_file` / `*ple*.gguf_file` tables in `tools/ese.py` (fixing `ese plan`, `ese serve`, Studio launches, and Config Sweeper) and as a belt-and-suspenders fallback in `common/common.cpp` for direct `llama-cli` / `llama-server` invocations on single-file `qwen4exp` GGUFs missing inline `per_layer_token_embd.weight`, preserving `ngram_file` and `defer_ple` through the metadata-only resource probe.
- **Windows Python Auto-Discovery for Studio Auto-Tuner** (`studio/src-tauri/src/lib.rs`):
  - Adds a store-stub-safe Windows Python resolver for Studio terminal commands (`python` / `python3`) that skips `WindowsApps` App Execution Aliases, refreshes `PATH` from Windows Registry (`HKCU` / `HKLM`) without requiring a reboot, probes `py.exe -3`, and scans standard Python 3.10+ and Conda installation paths newest-first.

## [2.13.0] - 2026-12-28

### Added

- **High-Concurrency MoE Scaling (`-np 8 / 16 / 32 / 64`)** (`ggml/src/ggml-cuda/expert-cache-gpu.{cu,cuh}`, `ggml/include/ggml-gpu-expert-cache.h`, `ggml/src/ggml-cuda.cu`, `src/llama-build-context.cpp`, `src/llama-delta-net.cpp`, `src/llama-model.h`, `src/llama.cpp`, `src/graphs/build_qwen4exp.cpp`, `include/llama.h`, `common/common.{h,cpp}`, `examples/server/server-context.cpp`):
  - Adds Split Hot-Pinned L1 + Transient Miss-Stream scratchpad caching (`n_tokens = 2..64`, `ESE_EXPERT_TRANSIENT_SPLIT`), 100%-resident `ge_static_resident` static-VRAM bypass + identity remap, slot-0 alias fixes, an `8 MiB` bounce-graph threshold, safe L2 floor clamping, and an R2 speculative-verify / multi-slot PCIe gate.
  - Extends `--expert-vram-cache-mib N[,N...]` to accept comma-separated per-GPU caps (`0` = auto-fit per device) with exact slow-PCIe packing and no-op decode reclaim/restore guards.
  - Extends `MMQ_ID` CUDA Graphs up to `64` concurrent tokens with a bounded per-GPU LRU CUDA Graph cache (`ESE_CUDA_MAX_CACHED_GRAPHS`, default `8/GPU`) and graceful `cudaGraphInstantiate` OOM eviction / eager fallback.
  - Lifts on-GPU `target_argmax` from `<= 8` to `<= 128` outputs, eliminating `67.1 MiB/step` of 262K-vocab FP32 logit PCIe readback (`+31%` sustained / `+36%` peak throughput at `-np 64`).
  - Adds a deterministic parallel multi-slot sampling/logprobs worker pool (`ESE_SAMPLING_THREADS`), starvation-free prefix + 64-bit recent-token bitmask Expert-Cohort scheduling (`ESE_MAX_DECODE_COHORT`), direct async D2D Radix CoW recurrent state copy, fast rollback skip in `llama_state_seq_set_data` (`ESE_STATE_SET_ROLLBACK`), batched projection hoisting in `build_nemochonk_gdp`, and scaled `max_nodes()` for high-concurrency hybrid recurrent MoEs.
  - Verified live on 64 simultaneous `Gemma-4-26B-A4B` (`IQ4_XS`) streams across 3 consumer GPUs (`RTX 3080 10G + RTX 3060 Ti 8G + RTX 2080 SUPER 8G`, `26 GB` total VRAM, `--threads-http 80`): **`674.2 tok/s` sustained** / **`960 tok/s` peak** (1s), **`326 W`** avg GPU power, **`19.4 GiB`** VRAM, and **`13.8 GiB`** peak host RAM (`16 GB PC FIT`).

### Fixed

- **Mid-Generation `--ctx-checkpoints 1` Storm & Hybrid Prefill/Decode Separation** (`examples/server/server-context.cpp`):
  - Prevents redundant mid-generation state checkpoints under single prompt-end checkpoint mode (`--ctx-checkpoints 1`) and cleanly separates hybrid prefill and decode batches under high concurrent slot counts.

## [2.12.3] - 2026-12-27

### Fixed

- **Multi-Prompt Prefill Stall on Fully Preloaded VRAM Expert Layers** (`ggml/src/ggml-cuda/expert-cache-gpu.cu`):
  - Guards `st.prefill_resident_valid = false` behind `if (!st.vram_preloaded_full)` in `ggml_cuda_gpu_expert_prepare_micro_pass`, `ggml_cuda_gpu_expert_prepare`, and `ggml_cuda_gpu_expert_prepare_decode_async` so layers whose experts are already fully preloaded in VRAM (`n_slots >= n_expert`) are not unnecessarily invalidated on every decode step and re-copied H2D over PCIe on subsequent prompts (eliminates a 14.7×–18.6× multi-prompt prefill stall).
- **CUDA 12.x Conditional Graph Node Recapture Handling** (`ggml/src/ggml-cuda.cu`):
  - Handles non-`cudaSuccess` returns from `cudaGraphNodeGetType(node, &type)` inside `cuda_graph_capture_requires_fresh_instance` (encountered on CUDA 12.x conditional graph nodes during multi-slot active-slot transitions) by clearing the last CUDA error via `cudaGetLastError()` and returning `true` to cleanly re-instantiate the graph instead of aborting.

## [2.12.2] - 2026-12-27

### Added

- **Native Block-Scaled `GGML_TYPE_MXFP8` (Type 63 + Legacy Type-43 Auto-Detection)** (`ggml/include/ggml.h`, `ggml/src/ggml-common.h`, `ggml/src/ggml-quants.{h,c}`, `ggml/src/ggml.c`, `ggml/src/ggml-cuda/{f8.cuh,getrows.cu,convert.cu}`, `ggml/src/ggml-cuda.cu`, `src/llama-model-loader.h`, `src/llama.cpp`, `tests/test-mxfp8-engram.cpp`, `tests/CMakeLists.txt`):
  - Adds native OCP interleaved `block_mxfp8` (`GGML_TYPE_MXFP8 = 63`, 33 B per 32 values: 1 E8M0 scale + 32 E4M3fn values) with exact CPU/CUDA `get_rows` and dequantization/quantization (`0.0` ULP parity).
  - Auto-detects block-scaled MXFP8 tensors stored under legacy GGUF type `43` (including `DeepSeek-V4.1-Flash-1214` `per_layer_token_embd.weight`) via stored byte-extent validation while keeping genuine 1-byte `GGML_TYPE_F8_E4M3` intact and rejecting corrupted extents.
  - Auto-enables `--defer-ple` on `deepseek41` models with >16 GiB `per_layer_token_embd.weight` when `mmap` is active and `mlock` is disabled.

### Changed

- **64-Core / 512 GiB–2 TiB Workstation Scaling & HugePages** (`ggml/src/ggml-cuda/expert-cache-gpu.cu`, `ggml/src/ggml-backend.cpp`, `src/llama-deepseek-v41-dspark.cpp`, `src/llama-mmap.{h,cpp}`, `src/llama-model-loader.cpp`):
  - Scales hybrid worker pool defaults up to `min(63, n_phys - 1)` (env clamp `1..128`), generalizes CCD-local partitioning up to 8 CCD groups, and adds a cached startup host-gather bandwidth probe driving both Zipf prefill splits and the hybrid decode auto-gate (logged clearly at startup).
  - Caps `ram_reserve_bytes` and `--expert-l2-ram-mib auto` `cudaHostAlloc` pinning at `64 GiB` (overrideable via explicit `--expert-l2-ram-mib <N>` or `ESE_AUTO_L2_CAP_MIB`) so 512 GiB–2 TiB hosts retain UVA headroom and avoid multi-minute auto-pinning stalls.
  - Lifts 8-thread clamps in `ggml_backend_prefetch_init` and DSpark CPU backend (`min(32, hw_threads / 2)`), and enables best-effort Linux `MADV_HUGEPAGE` on large expert/mmap arenas while applying `MADV_NOHUGEPAGE` to sparse deferred PLE/Engram spans.

### Fixed

- **Linux GCC >= 13 + NVCC < 13 AMX Header Build Guard** (`ggml/src/CMakeLists.txt`):
  - Automatically defines `_AMX*INTRIN_H_INCLUDED` for CUDA compiles when Linux GCC `>= 13.0` is paired with NVCC `< 13.0`.

## [2.12.1] - 2026-12-27

### Added

- **End-to-End `KVBits` (`2,052 B/tok`) Runtime Integration (`--kvbits <codec.kvbits|auto>`)** (`src/llama-kvbits.{h,cpp}`, `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.h`, `src/llama-model.h`, `src/llama.cpp`, `src/CMakeLists.txt`, `common/common.{h,cpp}`, `examples/server/server-context.cpp`, `tools/ese.py`, `ggml/include/ggml-kvbits.h`, `ggml/src/ggml-cuda/kvbits-attn.cu`, `tests/test-kvbits-runtime.cpp`, `tests/test-kvbits-attn.cpp`, `tests/CMakeLists.txt`):
  - Adds the clean-room Apache-2.0 `KVBT` v1 binary `.kvbits` sidecar loader (FP32 and FP16 weights) and GPU-resident shared INT4 cyclic-ring KV cache manager (`2,052 B/tok` at `R=4096`) with zero overhead when disabled.
  - Wires `--kvbits <codec.kvbits|auto>` CLI and ESE launcher option parsing (`tools/ese.py`), C API (`llama_kvbits_*`), context lifecycle sync, and live `/v1/ese/telemetry` `kvbits` reporting (`active`, `cuda_active`, `bytes_per_token`, `vram_bytes`, `fp16_equiv_bytes`, `compression_ratio`, `encode_calls`, `attn_calls`).
  - Adds `test-kvbits-runtime` (FP32/FP16 sidecar round-trip and end-to-end CUDA parity) and expands `test-kvbits-attn` (`S_slice == 0` rejection and 4-stream concurrent Split-K stress test; verified leak-free under `compute-sanitizer`).

### Fixed

- **Split-Tensor FFN LoRA Guard, `build_hy_v4_flash` Graph Guard & Graph Reuse Fingerprinting** (`src/llama-build-context.cpp`, `src/graphs/build_hy_v4_flash.cpp`, `src/llama.cpp`):
  - Guards split-tensor FFN `ggml_fused_up_gate` against active LoRA adapters and dispatches `type_op` (`SILU`, `RELU`, `GELU`, `SITU`, `SWIGLU_OAI`) accurately in the non-fused split fallback.
  - Passes graph `gf` into both `llm_build_ffn` calls in `build_hy_v4_flash` and guards `ggml_build_forward_expand(graph, cur)` against a null `graph` pointer.
  - Enforces `seq_fingerprint` equality inside `llama_context::can_reuse_graph()`.
- **`KVBits` Stream-Ordered Split-K Scratch & `S_slice` Validation** (`ggml/src/ggml-cuda/kvbits-attn.cu`, `ggml/include/ggml-kvbits.h`, `tests/test-kvbits-attn.cpp`):
  - Replaces global `g_kvbits_scratch` with stream-ordered `cudaMallocAsync`/`cudaFreeAsync` Split-K scratch (plus synchronized fallback) and requires `S_slice > 0`, eliminating multi-stream scratch races (0 leaks under `compute-sanitizer`).
- **`CacheSpec-MoE` (`vram-draft`) Explicit `n_max_user_set` & Multi-Slot Checkpoint Sizing** (`common/common.{h,cpp}`, `common/speculative.cpp`, `common/speculative-vram-draft-impl.h`, `examples/server/server-context.cpp`):
  - Tracks explicit `n_max_user_set` in `common_params_speculative` so user-specified `vram-draft:n_max=...` limits are preserved, and sizes recurrent checkpoints to `llama_n_seq_max` / `draft_seq_id + 1`.
- **ESE Studio `SweepManager` Mode Iteration & Multi-Slot Overlap Barrier** (`studio/src-tauri/src/sweep.rs`):
  - Aligns `SweepPlan` `flash_kv_modes` and `speculative_modes` iteration and adds a synchronized start barrier with 96-token bursts for multi-slot `/health` overlap trials.

## [2.12.0] - 2026-12-27

### Added

- **Day-1 `Hy4.1-flash` (`hy_v4_flash`) Architecture, Zero-RAM Lazy FP8 Engram & Pooled DSA** (`src/graphs/build_hy_v4_flash.cpp`, `src/llama-arch.{h,cpp}`, `src/llama-hparams.{h,cpp}`, `src/llama-load-tensors.cpp`, `src/llama-model-loader.cpp`, `src/llama-model.{h,cpp}`, `src/llama-vocab.cpp`, `src/llama.cpp`, `ggml/src/ggml.c`, `ggml/src/ggml-cuda/fattn-new-mma.cu`):
  - Adds full `hy_v4_flash` graph and loader support: 4-stream iHC hyper-connections, hybrid 64-head SWA + 32-head Pooled DSA Gated Absorbed MLA with sinks, sandwich RMS norms, leading dense block + LatentMoE (`1536` latent width / `512` routed experts), clamped routed-expert SwiGLU, and `hy_v4` pre-tokenizer mapping.
  - Preserves raw 1-byte `GGML_TYPE_F8_E4M3` `per_layer_token_embd.weight` (`59.01 GiB`) for zero-RAM lazy Engram `mmap` (`--defer-ple`), adds `GGML_TYPE_F8_E4M3` handling in `ggml_compute_forward_get_rows`, and records `cell.tok` in `llama_kv_cache_find_slot` so multi-turn Engram rolling hashes recover prior token history accurately.
  - Verified live on `145 GiB Hy4.1-flash-Q3_K` across 26 GB multi-GPU VRAM (`1.88 tok/s` TG, `83.7%` L1 hit, `27.33 GiB` Peak Host RSS, `100%` exact Pooled DSA needle retrieval at `2,725` tokens at `14.19 tok/s` PP).
- **`CacheSpec-MoE` (`--spec-type vram-draft` / `cachespec`) Zero-DMA Self-Speculative Drafting** (`common/speculative-vram-draft-impl.h`, `common/speculative.cpp`, `ggml/include/ggml-gpu-expert-cache.h`, `ggml/src/ggml-cuda/expert-cache-gpu.cu`, `include/llama.h`, `src/llama.cpp`, `common/common.{h,cpp}`, `examples/server/server-context.cpp`):
  - Adds a zero-copy mapped-host toggle inside CUDA-graphed expert resolve kernels for zero-DMA VRAM-resident self-speculative drafting with `0.01 ms` KV rollback and lossless 0-byte greedy parity (`67.7%–73.4%` acceptance; `60.6%` across all 41 MoE layers on `Hy4.1-flash`).
- **FlashKV Phase 6D MGF-Variance Page Scorer (`--flash-kv-mgf`)** (`ggml/src/ggml-cuda/flash-kv-sparse.cu`, `ggml/include/ggml-flash-kv-stream.h`, `common/common.{h,cpp}`, `include/llama.h`, `src/llama-cparams.h`, `src/llama.cpp`):
  - Adds Gaussian Moment-Generating-Function (MGF) variance-aware sparse KV page scoring (`100.0%` hit rate, `7,040×` PCIe reduction, `+6.9%` TG).
- **Clean-Room Apache-2.0 `KVBits` (`2 KB/token` Split-K CUDA Kernel)** (`ggml/include/ggml-kvbits.h`, `ggml/src/ggml-cuda/kvbits-attn.cu`, `tests/test-kvbits-attn.cpp`, `ggml/src/CMakeLists.txt`, `tests/CMakeLists.txt`):
  - Adds a clean-room Apache-2.0 Split-K CUDA decode attention kernel and regression test suite (`0 B` register spills, `3.57e-08` FP64 parity, `14.8×` decode speedup at 16K context in `32.06 MiB`).
- **Brand, Storefront & ESE Studio Reface + v2.12 Controls** (`docs/brand/ese-hero.svg`, `docs/brand/ese-hero-mobile.svg`, `README.md`, `studio/src/App.css`, `studio/src/components/{MissionControlPane,ModelConfigDrawer}.tsx`, `studio/src/launch-config.ts`, `studio/tests/launch-config.test.mjs`):
  - Redesigns hero SVGs and streamlines `README.md` with Obsidian + Emerald branding and the companion **[Vane `v0.3.0`](https://github.com/xero00000/vane)** ecosystem link.
  - Refaces ESE Studio to Obsidian + Emerald/Sky telemetry styling, wires `--flash-kv-mgf` and `CacheSpec-MoE` into the Model Config Drawer, and adds a live editable Local Power vs. API Cost Estimator strip in Mission Control.

### Fixed

- **R2 Hybrid GPU+CPU `Q8_{0,1,2}_X4` Superblock Chunking** (`ggml/src/ggml-cuda/expert-cache-gpu.cu`):
  - Fixes activation quantization chunking for `GGML_TYPE_Q8_{0,1,2}_X4` to emit 4-block (128-element) interleaved superblocks instead of `nb4=0` unpacked blocks (`3.14×` faster prefill, `0`-byte diff vs pure GPU across 96 tokens on `Gemma-4`).
- **Turing (`sm_75`) 576/512 FlashMLA Shared-Memory Overflow** (`ggml/src/ggml-cuda/fattn-new-mma.cu`):
  - Caps Turing `sm_75` 576/512 FlashMLA `ncols` to `32` (`58.5 KiB <= 64 KiB` dynamic smem) to prevent shared-memory overflows on RTX 20-series GPUs.
- **LoRA-Aware MoE Cache Bypass, State-Machine Hardening & Studio/Collector Fixes** (`src/graphs/build_{deepseek4,gemma4,qwen35,qwen4exp}.cpp`, `src/llama-build-context.{h,cpp}`, `src/llama.cpp`, `studio/src-tauri/src/{lib,sweep,telemetry}.rs`, `studio/src/{App.tsx,App.css,types.ts}`, `telemetry/collector/src/index.ts`, `scripts/publish-community-benchmarks.mjs`, `COMMUNITY_BENCHMARKS.md`):
  - Bypasses resident MoE cache paths cleanly when LoRA adapters modify routed experts, hardens runtime/sweep state machines and telemetry collector handling, and styles Studio success/info notices separately so red remains error-only (#30).

## [2.11.1] - 2026-12-26

### Fixed

- **ESE Studio Profile Saving (`unsupported unit type`), Linux `"Report error"` Opener & Duplicate Auto-Tuner Panels (GitHub Issues #30, #31)** (`studio/src-tauri/src/lib.rs`, `studio/src/App.tsx`, `studio/tests/package-metadata.test.mjs`):
  - Recursively strips JSON `null` keys from `ModelProfile.launch_config` before TOML serialization and orders TOML table fields after scalar fields in `ModelProfile`, fixing `"unsupported unit type"` when saving profiles and `.launch.txt` files.
  - Adds an allowlisted `open_external_url` Tauri command that strips Linux AppImage env vars before launching `xdg-open` / `gio open` / `sensible-browser` (with clipboard fallback), clears stale global notices on view switch or chat send, and hides `"Report error"` on informational notices.
  - Removes duplicate `Repeatable Auto-Tuner` panels from Chat, Models, Model hub, and Settings so it renders exclusively in Config sweeper.
- **`Qwen4Exp` Multi-Slot Quantized KV Flash-Attention & CPU `iqk_topk_moe` Input** (`src/graphs/build_qwen4exp.cpp`, `ggml/src/ggml.c`):
  - Casts gathered `F32` K/V rows to `F16` under flash-attention for multi-slot (`-np >= 2`) quantized KV serving on `Qwen4Exp`, and fixes CPU `iqk_topk_moe` fusion input handling.

### Added

- **Native `mHC-LoopMoE` Runtime & MoE Top-K Eq. 4 Alpha Flags** (`src/graphs/build_qwen4exp.cpp`, `src/llama-mhc-loop.{h,cpp}`, `common/common.{h,cpp}`):
  - Adds native runtime execution for selective `mHC-LoopMoE` adapters (in-graph Oracle Benefit-Gate selection, exact pre-step `ssm_conv1d` snapshot, Pass-1 PLE reuse) and MoE top-k Eq. 4 alpha scaling controls, plus the public ESE Discord badge (`README.md`).

## [2.11.0] - 2026-12-24

### Added

- **ESE Studio Full-Flag Configurator & Editable `.launch.txt` Per-Model Profiles (GitHub Issue #29)** (`studio/src/components/ModelConfigDrawer.tsx`, `studio/src/launch-config.ts`, `studio/src-tauri/src/lib.rs`, `studio/src/{App.tsx,types.ts}`, `studio/tests/launch-config.test.mjs`):
  - Exposes all ESE and `llama-server` flags in an organized multi-tab Model Config Drawer with live CLI preview, direct `-c` context display/editing, and editable per-model `.launch.txt` profile persistence (`Custom .txt` badge).
- **Repeatable Hardware Auto-Tuner (`scripts/ese_auto_tuner.py`)** (`scripts/ese_auto_tuner.py`, `tests/test_ese_auto_tuner.py`):
  - Adds a repeatable multi-GPU configuration sweeper with CUDA server auto-detection, last-GPU output/logits/MTP reserve in `--tensor-split`, safe `--cpu-moe` fallback for `qwen4exp`, and All-GPU Resident + MTP4 + PLE `mmap` fast paths — verified live on 3-GPU `Qwen4-35B-Alembic-v3-UD-IQ4_XS` at **`190.46 tok/s` (`64K`, `3.06×` over `ESE Auto`)** and **`170.22 tok/s` (`128K`, `4.84×` over `ESE Auto`)**.
- **Sparse PLE Domain Cartridges, O(1) IDF-EMA Auto-Router & Live Mission Control Telemetry HUD** (`include/llama.h`, `src/llama.cpp`, `src/llama-qwen4exp-ple-cartridge.{h,cpp}`, `src/graphs/build_qwen4exp.cpp`, `examples/server/server-context.cpp`, `tools/ese.py`, `studio/src/components/MissionControlPane.tsx`):
  - Adds host-RAM Sparse PLE Domain Cartridges (`--ple-cartridge`, `--ple-cartridge-router`, `--ple-cartridge-temp`, `--ple-cartridge-topk`) with an O(1) IDF-EMA domain auto-router (`~37 MiB` host RAM, `0 MiB` VRAM), live `/v1/ese/telemetry` reporting (`llama_get_ple_cartridge_telemetry`), and a real-time Mission Control HUD panel.
- **Opt-In `--dosa-pp-fast` MMA Indexer & Offline PTX/SASS Auditor** (`ggml/src/ggml-cuda/indexer_topk.cu`, `common/common.cpp`, `scripts/audit_ptx_sass.py`):
  - Adds opt-in `--dosa-pp-fast` (`ESE_INDEXER_DOSA_PP_FAST=1`) targeting `99.9%` recall for higher long-context prefill throughput alongside default `--dosa-pp` (`99.99%`), plus a zero-dependency offline PTX/SASS concurrency & register-spill auditor.

## [2.10.0] - 2026-12-23

### Added

- **Wave-3 CUDA Compute Multipliers: Expert-Grouped MoE `MMVQ` (`T=3..16`) & Gated DeltaNet `v2` / `BF16`–`FP16` WMMA** (`ggml/src/ggml-cuda/{mmvq-templates.cuh,mmvq.cu,mmq_id.cu,delta-net.cu,delta-net-chunk.cu,ggml-cuda.cu}`):
  - Zero-atomic warp-scan expert group builders + fused `up+gate` (`COLS=1..4`, `+36.6%–+39.6%`) and hoisted-`Q8_1` 4-row `down_proj` (`+12.6%–+14.8%`) with full CUDA Graph capture up to `T=16`, lifting 3-GPU `Qwen4-35B` `-ub 8..16` **`+8.8%` to `+23.0%`** at exact PPL parity.
  - `delta_net_tiled_f32_v2<128, 128, 8>` default (`0` stack spill, **`+23.8%`** GDN prefill kernel speedup across Ampere & Turing) + `BF16`/`FP16` chunked WMMA (`GDN_CHUNK=1`, halving smem/scratch and unlocking Turing `sm_75`).
- **Wave-4 Native `FuseSpec` Single-Pass Row-Gated Self-Speculative Decoding** (`src/llama-fusespec.{h,cpp}`, `common/speculative-fusespec-impl.h`, `src/llama-build-context.cpp`, `src/graphs/build_qwen4exp.cpp`, `src/llama-delta-net.cpp`, `tests/test-fusespec.cpp`):
  - Full single-pass Row-Gated LoRA (`verify_leak = 0.0`), 4-layer causal Micro-Verifier with early-layer tap fusion, top-256 Bigram Correction Head, ephemeral multi-branch Hybrid GDN & PLE execution, single-file `.gguf` bundle (`--spec-type fusespec --fusespec-adapter`), host-RAM shadow, transposed Bigram (`128×` fewer FLOPs), top-K softmax (`970×` fewer `exp()`), and `LLAMA_FUSESPEC_PROFILE=1` telemetry (`2.26×` runtime speedup).
- **Wave-5 Single-Pass GPU `ggml_argmax_prob`, MoE Cumulative-Survival MTP & $U(T)$-Aware FuseSpec DP** (`ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cuda/{argmax.cu,common.cuh,ggml-cuda.cu}`, `include/llama.h`, `src/llama.cpp`, `src/llama-fusespec.{h,cpp}`, `common/speculative.cpp`):
  - Single-pass GPU online-softmax `ggml_argmax_prob` relaying `{argmax_id, p_max}` in 8 bytes over `FutureRelay` + MoE cumulative-survival stopping: lifts `Qwen4-35B` `mtp:n_max=4,p_min=0.45` **`+16.0%`** (`155.42 → 180.24 tok/s`, draft time `2.43×` faster) and `n_max=5,p_min=0.45` **`+17.6%`** (`149.10 → 175.37 tok/s`), while preserving `188.12–197.31 tok/s` at `n_max=2,p_min=0`.
  - MoE $U(T)$-aware throughput objective in `llama_fusespec_select_prefixes_dp` (**`+18.3%`** live `Qwen4-35B` FuseSpec `21.55 → 25.50 tok/s`) + zero-overhead `ESE_MOE_UNION_DIAG=1`.

### Changed

- **Multi-GPU `Q8_0` Hidden-Stream Wire at `n_tokens >= 8`** (`src/graphs/build_qwen4exp.cpp`):
  - Lowers the default inter-GPU `Q8_0` wire threshold (`ESE_QWEN4EXP_WIRE`) from `n_tokens >= 128` to `n_tokens >= 8` (`pp8 +2.1%`, `pp16 +6.9%` / `+4.6%` steady-state, `pp32 +4.6%`, `pp64 +7.4%`, `pp512 +10.9%` on slow-PCIe multi-GPU rigs), keeping `T=1..7` single-token decode & MTP bit-exact `F32`.

### Fixed

- **Multi-Slot Radix CoW + `Qwen4Exp` KV Extent Crash & Checkpoint Recurrent State Overwrite** (`src/llama.cpp`):
  - Replaces the stride-`pad` fallback in `llama_kv_cache_cell_max` with an exact reverse scan and floors `max_cell` at `kv_self.head + n_tokens`, fixing `GGML_ASSERT(kv_head + current_raw_keys->ne[1] <= n_kv)` under fragmented `-np >= 2` Radix CoW serving and preventing silent `kv_self.n` truncation across `pad`-boundary holes.
  - Resets `kv_self.cells[seq_id].src = seq_id` (and refreshes `do_copy`) in `read_kv_cache_data` after restoring explicit recurrent/hybrid state bytes (`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`), preventing `llama_kv_cache_update` from overwriting restored FlashStates checkpoints with donor live state (`1,065/1,065` exact greedy parity verified live on `-np 2` Radix CoW).

## [2.9.0] - 2026-12-23

### Added

- **Wave-2 Universal `DoSA++` Folded-Query Sparse Attention Indexer (`--dosa-pp`)** (`ggml/src/ggml-cuda/indexer_topk.cu`, `common/common.cpp`, `tests/test-dosa-pp-indexer.cpp`, `tests/CMakeLists.txt`):
  - Training-free 3-stage `DoSA++` acceleration inside `ggml_indexer_topk` across `DeepSeek-V3.2`, `DeepSeek-V4.1`, `GLM-5`, and `Qwen4` QSA (`--dosa-pp` / `--no-dosa-pp` or `ESE_INDEXER_DOSA_PP=1`), auto-scoped to long-context prefill while keeping single-token decode (`Q=1`) `100%` exact.
  - Measured live CUDA Graph speedups (`-ub 512`, `Q8_0` keys): **`6.19×`–`6.45×`** on `DeepSeek-V3.2/V4.1` `128K` `H=64` (**`99.99%` recall**), **`4.55×`–`4.78×`** on `GLM-5` `128K` `H=32` (**`99.99%` recall**), and **`1.80×`–`2.00×`** on `Qwen4` QSA `512K` `H=4` (**`99.90%` recall**).
- **Wave-1 CUDA Compute Multipliers & Graph Safety** (`src/llama-qwen4exp-ops.cpp`, `src/graphs/build_qwen4exp.cpp`, `ggml/src/ggml-cuda.cu`, `ggml/src/ggml-cuda/{indexer_topk.cu,fattn-mma-f16.cu,fattn-mma-f16.cuh,fattn.cu,argmax.cu,common.cuh,graph.cuh,mmq_id.cu,quantize_id.cu,quantize_id.cuh}`):
  - Enables fused FP16 MMA Tensor Cores for `Q8_0` QSA indexer keys + single-token decode radix-select Top-K.
  - Enables Turing `sm_75` native `Q4_0`/`Q8_0` FlashAttention MMA loads (eliminating full-KV FP16 dequantization on prefill/MTP verify).
  - Makes `ggml_argmax` pool-free and tracks CUDA pool epochs in graph update validation.
  - Restores LoRA-compatible 64K MTP draft vocabulary shortlists and adds resident MoE 1× `Q8_1` activation sharing + fused SwiGLU/GEGLU→`Q8_1`.
- **Companion Trainer Link** (`README.md`): Links [`ese-moe-trainer`](https://github.com/xero00000/ese-moe-trainer) from the main documentation.

## [2.8.1] - 2026-12-22

### Fixed

- **Gemma 4 `--dry-run` / `--memory-policy` Crash & `--jinja` Support (GitHub Issue #29)** (`src/llama.cpp`, `common/common.{h,cpp}`, `examples/server/server-context.cpp`, `tools/ese.py`, `studio/src/{flash-kv.ts,App.tsx}`, `tests/test_ese_launcher.py`, `studio/tests/flash-kv.test.mjs`):
  - Skips Gemma 4 router gate scaling (`llm_scale_gate_inp_s`), Qwen3.5/DFlash output requantization (`llm_requantize_output_tensor`), and BitNet scale reads during `dry_run` and guards against null tensor buffers (`!tensor->buffer`), fixing `GGML_ASSERT(buf != NULL && "tensor buffer not set")` when launching `Gemma-4-26B-A4B` through ESE Studio, Config Sweeper, or `--memory-policy`.
  - Auto-enables Jinja chat templates for `gemma4` in `llama-server` (with `--no-jinja` override), auto-includes `--jinja` in `ese plan` / `ese serve` for `gemma4` and GGUFs with `tokenizer.chat_template` (plus first-class `--jinja` / `--no-jinja` CLI flags), and adds a **Jinja chat templates (`--jinja`)** selector in ESE Studio Settings.
- **IQ3_KS_R16 UBSAN Misaligned Load, Q2_0 CPU `vec_dot_type` & Hybrid Slot Guard** (`ggml/src/iqk/iqk_gemm_legacy_quants.cpp`, `ggml/src/ggml.c`, `ggml/src/ggml-cuda/expert-cache-gpu.cu`):
  - Uses `std::memcpy`-based `iqk_load_i32_unaligned` for `iq3_ks_r16` `block_q8_0::qs` tail reads so Clang ASAN/UBSAN `test-expert-cache` passes cleanly.
  - Sets `GGML_TYPE_Q2_0` CPU `vec_dot_type` to `Q8_0` and guards multi-token hybrid slot overflow.

## [2.8.0] - 2026-12-22

### Added

- **Pass 1 & Pass 2 Lossless Compute Multipliers — CUDA Kernels, MoE Streaming, Multi-GPU P2P & Speculative Decoding**
  (`ggml/src/ggml-cuda.cu`, `ggml/src/ggml-cuda/{iqk_mmvq_templates.cuh,mmq.cuh,mmq_id.cu,mmq_id_common.cuh,mmvq-templates.cuh,norm.cu,unary.cu,concat.cu,cpy.cu,fma.cu,quantize.cu,indexer_topk.cu,turbo-kv.cu,expert-cache-gpu.cu}`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml.c`, `ggml/src/iqk/{iqk_flash_attn.cpp,iqk_gemm_legacy_quants.cpp,iqk_mul_mat.cpp}`, `src/llama.cpp`, `src/llama-deepseek-v41-{engram,dspark}.cpp`, `src/llama-delta-net.cpp`, `src/llama-dsv4.cpp`, `src/llama-expert-cache.cpp`, `src/llama-flash-kv-nvme-stream.cpp`, `src/graphs/{build_nemochonk.cpp,build_qwen4exp.cpp,build_qwen35.cpp,build_deepseek4.cpp}`):
  - **CUDA MoE & Kernel Fusions**: 1-warp batched IQK MMVQ kernels (`iqk_mmvq_templates.cuh`), MMQ XY-tile scheduling (`mmq.cuh`, `mmq_id_common.cuh`), fused NemoChonk `norm`/`unary`/`concat`/`fma` micro-kernels, `TurboKV` GQA8 vector path, and FlashKV Phase 6C SuperPage 160K acceleration (`165.3 us -> 126.2–133.6 us`).
  - **Multi-GPU P2P Donor Unlock & 3-Way Hybrid Overlap**: Unlocks P2P VRAM overflow donation from fast-PCIe (`>= 12 GB/s`) partial-cache GPUs with spare slack VRAM to slow-PCIe peers, adds slow-PCIe 3-Way Hybrid CPU + 2-Pass GPU overlap, skips wasted D2H eviction writes for 1-hit probation victims once L2 is full, protects target L1 experts from draft-only miss eviction, and preserves L3/CCD-local physical core ordering.
  - **Zero-Sync 4-Slot Pinned H2D Staging Ring**: Eliminates per-split blocking `cudaStreamSynchronize` on small (`<= 256 KiB`) non-weight host inputs across multi-split CPU-MoE graphs (`+7.2%` vs `v2.7.1`, `+13.6%` matched vs Pass 1 on Qwen4-35B `tg128`), plus opt-in non-P2P BF16 wire compression (`ESE_CUDA_BF16_WIRE=1`).
  - **Lossless MTP Shortlist, Lean-MTP & Fused GPU DSpark**: Adds top-64K MTP draft vocab shortlist (`ESE_MTP_DRAFT_VOCAB=65536`, verified 100% bit-exact on Qwen4 & NemoChonk, `~2–3.8×` smaller MTP `lm_head` on CPU/mobile) + GPU `ggml_argmax` across Qwen4/NemoChonk/Qwen3.5 MoE, lossless lean-MTP (`ESE_MTP_EXPERTS=4` default on NemoChonk: `-20.7%` draft latency, `19.42 -> 19.66 t/s`, `71` vs `70` accepted tokens; opt-in `0` default on fine-grained 256-expert models), Qwen3.5 `PREFETCH_LOOKAHEAD`, Qwen4 QSA `block_mask` caching, masked CPU MoE empty-ID early exit (`ggml.c`), and fused 5-step GPU Markov DSpark (`~8 MiB -> 20 B` single readback).
  - **Mobile / Vulkan / QNN Acceleration**: OpenMP parallel FP32/quant→FP16 weight & activation conversion in `ggml-qnn.cpp`, removal of invalid dynamic `[[unroll]]` across 11 Vulkan K-quant/IQ-quant GEMV shaders (fixing Adreno 830 QGP compiler fallbacks), and Vulkan `{RMS_NORM, MUL}` fusion in `ggml-vulkan.cpp`.
  - **Measured Speedups (`-ub 1024 -r 3`)**: Lifts 3-GPU `NemoChonk-95B` (`-ncmoe 41 --defer-experts`) **`pp512 +70.0%`** (`58.10 -> 98.78 t/s`), **`pp2048 +7.7%`** (`114.17 -> 123.00 t/s`), **`tg256 +4.9%`** (`16.83 -> 17.65 t/s`, **`19.66 t/s`** with MTP), and RTX 3080 `Qwen4-35B` (`-ncmoe 40`) **`tg128 +7.2%`** (`32.16 -> 34.48 t/s`, **`36.14 t/s`** with MTP).

### Changed

- **Pre-Push CI Guard (`scripts/pre-push-check.sh`)**: Adds local CI pre-flight script verifying Studio Rust `fmt`/`clippy -D warnings`/unit tests, non-interactive frontend `tsc`/`vite build`/tests, `check-docs.py`, and `test_release_assets.py` before pushing.

## [2.7.1] - 2026-12-21

### Fixed

- **ESE Studio Linux AppImage Python Environment & Terminal Output Race (GitHub Issue #28)** (`studio/src-tauri/src/{lib.rs,hub.rs,sweep.rs,telemetry.rs}`, `studio/src/{App.tsx,components/TerminalPane.tsx}`):
  - Sanitizes AppImage-injected `PYTHONHOME`, `PYTHONPATH`, `LD_LIBRARY_PATH`, and related `$APPDIR`-rooted environment paths on every child process spawned by ESE Studio (`ese`, `llama-server`, `hermes`, `nvidia-smi`, and terminal apps) while preserving user-configured host paths, fixing `Fatal Python error: Failed to import encodings module` on Linux AppImage launches.
  - Replaces `TerminalPane`'s async `listen("terminal-output")` registration with a synchronous subscription bus in `App.tsx` and tracks early `terminal-exit` events so fast-exiting commands never leave a blank first terminal tab or stuck `running` status.
- **Specialized IQ2/IQ3 MoE MMVQ `-2` Hit-Preserve Sentinel** (`ggml/src/ggml-cuda/template-instances/mmvq-instance-{iq2_xxs,iq2_xs,iq2_s,iq3_xxs,iq3_s}.cu`, `tests/test-gpu-expert-cache.cpp`):
  - Handles `i02 == -2` (early `return;`) before `if (i02 < 0)` zeroing across all 8 specialized fused up+gate and subwarp16 MoE MMVQ kernels so Pass-2 miss replay and micro-pass overflow decode never overwrite Pass-1 hit outputs; adds bit-exact (`max_abs_diff = 0.0`) 2-pass regression tests across all 5 IQ2/IQ3 formats.
- **DeltaNet Prefill Default (`GDN_CHUNK`) & Server System-Prompt CoW Loop** (`ggml/src/ggml-cuda/delta-net.cu`, `examples/server/server-context.cpp`):
  - Reverts Ampere+ chunked DeltaNet WY prefill back to opt-in (`GDN_CHUNK=1`) after matched RTX 3080 A/B confirmed `delta_net_tiled_f32` is `+3.8%` (`-ub 1024`) to `+5.0%` (`-ub 2048`) faster while saving `~128 MiB` scratch VRAM and 6 launches/layer.
  - Fixes an off-by-one loop bound (`i < params_base.n_parallel`) in `server_context::system_prompt_update()` so system-prompt KV CoW copies only to valid slot sequence IDs `0..n_parallel-1`.

## [2.7.0] - 2026-12-19

### Added

- **Hybrid CPU+GPU Zipf Prefill Split (`ggml/src/ggml-cuda/expert-cache-gpu.cu`)**:
  - Counts exact per-expert token assignments (`gpu_expert_count_ubatch_kernel`) and offloads light-tail RAM-resident non-resident experts (`1..16` tokens) via lock-free dynamic work-stealing on the multi-core CPU worker pool in parallel with GPU Resident-`R` + heavy-expert chunks, with persistent per-thread scratch (`ESE_EXPERT_HYBRID_PREFILL=0` opt-out).
  - Saves **93.5–107 GiB of PCIe DMA** on 16K NemoChonk-95B prefill and lifts NemoChonk-95B `pp512` **`+26.5%`** (`52.28 -> 66.16 t/s`, `124.75 t/s` `-r 3`) and `pp2048` **`+60.9%`** (`115.13 -> 185.28 t/s`, **`297.8 t/s` warm**).
- **Native Rectangular `[d=128, v=64]` `r=3` Fused NemoChonk GDP Kernel (`ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cuda/delta-net.cu`, `src/llama-delta-net.cpp`, `src/llama-hparams.h`, `src/llama.cpp`)**:
  - Adds `ggml_delta_net_gdp` (specialized CUDA `delta_net_gdp_f32<128, 64, 3, 256, 4>` + CPU fallback + fused in-place state update) across all 33/41 NemoChonk GDP layers: eliminates 50% state zero-padding, 2 dummy `q=0` steps, 429 kernel launches/token, **-126 MiB** prefill compute VRAM, and **6× smaller** `per_step_ssm` MTP checkpoint buffers (`66.6 MiB` total, **80.6% MTP acceptance**).
- **Native NemoChonk NoPE DSA Sparse Indexer (`top_k=2048`) & All-30-IQK Batched MoE MMVQ (`src/graphs/build_nemochonk.cpp`, `src/llama.cpp`, `ggml/src/ggml-cuda/{iqk_mmvq_templates.cuh,mmvq.cu,fattn-new-mma.cu}`)**:
  - Wires NemoChonk's native NoPE DSA sparse indexer (`indexer_q_norm`, `indexer_attn_q_b`, `indexer_attn_k`, `indexer_k_norm`, `indexer_proj`, `ggml_indexer_topk` `top_k=2048`; opt-out `ESE_DISABLE_NEMOCHONK_DSA=1`) and unlocks native `D=256` MQA sparse MMA (`gqa_ratio % 16 == 0`), verified with **100% verbatim 16K NIAH recall** and **`31.91 t/s`** 16K decode (`+9.0%` vs `v2.6.0`).
  - Adds batched MoE MMVQ (`n_tokens_moe`, `-1` zeroing, `-2` hit-preserve) for all 30 IQK quant types (`IQ3_K`, `IQ4_K`, `IQ1_KT`, etc.), unlocking CUDA Graphs, 2-Pass Overlap, and batched MTP verify for IQK MoE models.

### Changed

- **Compute Multipliers — Zero-Sync CUDA Runtime, Graphs, FlashAttention, FlashKV, DeltaNet WY & Desktop Parallel PLE `pread`**
  (`ggml/src/ggml-cuda.cu`, `ggml/src/ggml-cuda/{graph.cuh,cpy.cu,fattn.cu,fattn-mma-f16.cu,fattn-new-mma.cu,mmq_id*,mmvq-templates.cuh,flash-kv-sparse.cu,delta-net.cu}`, `ggml/src/ggml-backend.cpp`, `src/llama.cpp`, `src/llama-build-context.cpp`, `src/llama-expert-cache.cpp`):
  - Eliminates per-split `cudaStreamSynchronize` + heap `std::unordered_set` in `ggml_backend_cuda_copy_all_inputs`, adds `cpy_scan_uid` fast path in CUDA Graph validation, raises `_GraphedBreak` cap `64 -> 512`, adds `F16`/`BF16`/`I32` self-copy kernels for graph capture, and bumps `sched->splits[i].graph.uid` on active expert cache publish/rollback.
  - Routes `Q->ne[1] == 1` quantized KV directly to `fattn_vec_f32` when `mma_f16` cannot run native Q-KV, lowers `min_rows_unpack` `8192 -> 512`, and unlocks native `D=512` `Q8_0`/`Q4_0` FA for `Q->ne[1] <= ncols1` MTP verify.
  - Fixes `mmq_id_select_tile_ncols` (`n_experts_total`) and `compute_row_ids` `case 10:` (`write_inverse = true`), adds multi-col `MXFP4` MMVQ, overlaps Resident-`R` GPU compute before Chunk-0 `io_uring`, releases mailbox L2/P2P hits before victim absorption, and collapses Hybrid CPU decode barriers from `18–36` → **3/layer** with 2-CCD partitioning.
  - Generalizes KV identity tracking to all non-recurrent models (O(1) sparse checks + surgical FlashKV VRAM tail invalidation on spec rollback), lowers FlashKV super-page threshold `8192 -> 2048` (>32K), enables Ampere+ DeltaNet chunked WY prefill by default for `n_tokens >= 128` (`GDN_CHUNK=0` opt-out), and enables desktop Linux 8-thread `pread_pool` for PLE `mmap`.
  - Lifts `Qwen4-35B` GSQ MTP `2K tg128` **`+11.1%`** (`88.50 -> 98.35 t/s`), `16K tg128` **`+12.4%`** (`119.20 -> 133.99 t/s`), `16K pp` **`+3.2%`** (`1,603 -> 1,654 t/s`), and `NemoChonk-95B` `tg256` **`+12.3%`** (`23.53 -> 26.42 t/s`, **`37.67 t/s` warm**).

## [2.6.0] - 2026-12-18

### Added

- **Day-One Meta `Muse Glimmer 1.5` 30B Full Stack: Hybrid SWA KV Cache, `Q4_1` CUDA FA, Vision Projector & ATEM Parser**
  (`ggml/src/CMakeLists.txt`, `ggml/src/ggml-cuda/fattn-vec-{f16,f32}.cu`, `include/llama.h`, `src/llama.cpp`, `src/llama-model.h`, `src/graphs/build_muse_glimmer.cpp`, `common/common.{h,cpp}`, `common/chat.cpp`, `common/jinja/{parser,value}.cpp`, `examples/mtmd/{clip-impl.h,clip.cpp,mtmd.cpp}`):
  - Adds `--cache-type-k-swa` / `--cache-type-v-swa` (`-ctks` / `-ctvs`, `LLAMA_ARG_CACHE_TYPE_{K,V}_SWA`) so hybrid sliding-window architectures can keep local SWA layers in `F16` while quantizing global layers to `Q4_1`, matching Meta's QAD training recipe, with `q4_1-q4_1` FlashAttention vector kernels enabled in the default CUDA & ROCm builds.
  - Enables `--swa-compress` for `LLM_ARCH_MUSE_GLIMMER` (compacting 39/52 SWA-2048 layers to 2560 rows: **51.2×** fewer SWA rows at `128K`, **204.8×** at `512K`, fitting up to **`512K` context fully on-GPU** across 25 GiB consumer VRAM).
  - Ports the `muse-glimmer` / `muse-glimmer-1.5` 50-layer ViT-G/14 vision projector (`ij` bilinear pos-embd interpolation, `pt=2` Conv3d slab sum, sparse window + global every 4th/last layer, 2D RoPE, pixel-shuffle downsample, 3-layer erf-GELU MLP; `849 ms` GPU encode on `CUDA0`, coexisting live with DFlash-2 at `128K`).
  - Ports the Muse Glimmer ATEM chat & tool-calling parser (`self`/`commentary`/`user` recipients + `<atem:function_calls>`) and adds Jinja bare test-argument parsing + `test_is_sameas` builtin (`334/334` `test-jinja` tests, `1,473` assertions).

### Changed

- **DFlash-2 Batched 3D Selector Lattice, SWA Compression Inheritance & Dense-Model Speculative Depth**
  (`src/graphs/build_dflash.cpp`, `common/speculative.cpp`, `common/speculative-dflash-impl.h`):
  - Replaces the 15-iteration sequential DFlash-2 selector loop with a single batched 3D `ggml_mul_mat` and skips redundant `ggml_cont_2d` copies in `build_dflash2_conv`.
  - Propagates `--swa-compress` into DFlash-family draft contexts (shrinking DFlash-2 custom cross-KV from `640+ MiB` to **`45 MiB`**, host ring from `4,158 MiB` to **`260 MiB`**, and K/V scheduler reserve from `4,990 MiB` to **`~312 MiB`**).
  - Gates `ESE_SPEC_EXPERT_AWARE` adaptive depth capping to MoE models so dense models keep constant Tensor-Core `batch=16` verification (`62.5 ms` vs `72.4 ms` `pp8`), skips unused draft logit requests on DFlash-2, and adds `draft-dflash` / `draft-dflash2` CLI aliases.
  - On a 3-GPU consumer rig (RTX 3060 Ti + RTX 2080 SUPER + RTX 3080), single-GPU DFlash-2 (`--device-draft CUDA2`, `7.2–7.6 ms/step`) lifts `Muse Glimmer 1.5` 30B `Q4_K` from `31.50 tok/s` AR to **`71.36 tok/s`** at `128K` with live GPU vision (**`60.44 tok/s`** multimodal) and **`69.85 tok/s`** at **`512K`** on-GPU (bit-exact greedy code parity).

## [2.5.0] - 2026-12-17

### Added

- **Day-One `NemoChonk` (`Mistral 5 Nano 95B-A7B`) Architecture, Custom `tekken-num3` Tokenizer & Native 3-Token MTP**
  (`src/graphs/build_nemochonk.cpp`, `src/llama-delta-net.{h,cpp}`, `src/llama-arch.{h,cpp}`, `src/llama-hparams.{h,cpp}`, `src/llama-load-tensors.cpp`, `src/llama-model.{h,cpp}`, `src/llama-vocab.{h,cpp}`, `src/unicode.cpp`, `src/llama.cpp`, `src/CMakeLists.txt`):
  - Adds full native support for Mistral 5 `NemoChonk` hybrid architecture: 32 Gated Delta Product (GDP, Householder `r=2`) recurrent layers + 8 NoPE MQA layers + 512-expert Latent Shortcut `ReLU²`-softcap MoE + 3-stream Wide Residual (`hc_*`).
  - Adds native C++ `tekken-num3` regex pre-tokenizer (digit-3-grouping Tekken rules) directly in `src/unicode.cpp` and `src/llama-vocab.cpp`.
  - Adds native recycled 3-token Multi-Token Prediction (`blk.40.*`, NoPE MQA + shared expert + 512 MXFP4 routed experts) with exact Householder-aware `per-step` GDP state checkpointing (`(r * max_tokens - 1)` SSM slots + token-level conv checkpoints) achieving **75–80% draft acceptance** with zero re-decode on rejection.
- **2-Tensor `RELU_SQR` GPU Expert Prefill Streaming & Fused Decode Overlap**
  (`ggml/src/ggml.c`, `ggml/src/ggml-cuda.cu`, `ggml/src/ggml-cuda/expert-cache-gpu.cu`, `src/llama-build-context.cpp`):
  - Enables GPU expert prefill streaming (`mmq_id` + fused softcap-`ReLU²` activation kernel) for 2-tensor (`ffn_up_exps` + `ffn_down_exps`, no separate gate) MoE models, lifting canonical 95B `pp512` **`2.0×`** (`42.36 -> 85.00 tok/s`) and `pp2048` **`+48%`** (`113.06 -> 167.27 tok/s`, `~215+` warm).
  - Adds single-launch batched `GGML_UNARY_OP_RELU` softcap-`ReLU²` decode with `-2` sentinel preservation for Two-Pass Hit/Miss Overlap, Pre-Attention exact MoE routing overlap (routing + latent projection scheduled before attention/GDP), and `ge_ids` `ggml_gallocr` liveness protection across overlap/split boundaries.
- **15-Core Physical-Core 1:1 Pinned R2 Hybrid GPU+CPU Miss-Compute**
  (`ggml/src/ggml-cuda/expert-cache-gpu.cu`):
  - Discovers Linux physical CPU topology (`/sys/devices/system/cpu/cpu*/topology/{physical_package_id,core_id}`), pins 1 worker per physical core (reserving 1 core for CUDA/OS on >=8-core CPUs to eliminate SMT contention on multi-CCD Ryzen CPUs), and unwraps no-op `RESHAPE` views so Hybrid CPU overlaps miss compute with Attention + Shared FFN.
  - On a 3-GPU consumer rig (RTX 3060 Ti + RTX 2080 SUPER + RTX 3080, 25 GiB VRAM total), lifts `NemoChonk-95B` `tg256` from `14.85` -> **`26.26 tok/s`** (`~32–34 tok/s` warm) on our near-lossless `Q8_0 + MXFP4 (up) + IQ3_K (down)` quant (`45.43 GiB`, WikiText-2 PPL `6.230` vs `6.175` canonical, `+0.055` / `0.0106` KLD, `95.65%` same top-1), and **`31.04 tok/s`** (`~38–40 tok/s` warm) on `Q8_0 + IQ3_K` (`41.17 GiB`), with verified `128K` context via FlashKV.

## [2.4.1] - 2026-12-16

### Added

- **Android ARM64 Full-Stack Acceleration: `TurboKV`, Hardware CRC32C `FlashKV`, Dynamic SER & NEON Trellis**
  (`ggml/include/ggml-turbo-kv.h`, `ggml/src/ggml-turbo-kv.cpp`, `ggml/src/ggml.c`, `ggml/src/iqk/iqk_gemm_ktquants.cpp`, `src/llama-flash-kv.cpp`, `src/llama-build-context.cpp`, `src/llama-model-loader.{h,cpp}`, `src/llama.cpp`, `src/llama-expert-cache.cpp`):
  - Adds NEON-vectorized CPU/ARM64 `TurboKV` (`ggml_turbo*_vec_dot_f32` for all 7 formats + zero-copy `F32` `Q_ptr` in generic FlashAttention; `35.75 MiB` KV for `8K` context on `Qwen4-35B-A3B`).
  - Adds ARM64 hardware CRC32C (`__ARM_FEATURE_CRC32`) for `FlashKV` UFS 4.0 `io_uring` prefix caching (`1.03 ms` background write-behind, **`4.94×` faster TTFT** `6,197 ms -> 1,255 ms` restoring 176 prefix tokens on S25 Ultra).
  - Adds parallel `mka`/`mka_hi` ARM64 NEON `Trellis3` + vectorized `IQ2_KT` loads + 2-row prefetching, router-triggered MoE `POSIX_MADV_WILLNEED` overlap, `AnonDense` heap residency, 8-expert zero-contention work-stealing, and re-enabled opt-in Dynamic SER (`-ser 4,0.15`, lifting UFS-streamed `Qwen4-35B-A3B` **`+37%–56%`** to **`12.91 tok/s`**).
- **ESE Studio Android: Saved Per-Model Profiles, 1-Tap Hermes Mobile Quick-Connect & Thermal-Smart Root Boost 2.1**
  (`studio/src-tauri/src/{hotspot.rs,lib.rs}`, `studio/src/components/HotspotPane.tsx`, `studio/src/{types.ts,App.css}`, `AndroidManifest.xml`):
  - Adds persistent per-model AI Hotspot profiles (`hotspot_profiles.json`) with 1-tap `★` chips, automatic restore on model swap, auto-update on start, and smart architecture defaults (`Qwen4` vs `Gemma-4`).
  - Adds 1-tap Hermes Mobile (`ai.nousresearch.hermes.mobile`) detection, OpenAI config snippet copy, direct app launch, `--jinja` template support, and Android `-b 256 -ub 128` mobile batch limits.
  - Upgrades Root Boost to Thermal-Smart `walt` + unlocked `scaling_max_freq` (`+69%` sustained over pinned `performance`), direct F2FS `/dev/fuse` bypass (`+47%` faster cold Turn 1), and clean `su kill -TERM` stop.
- **Official `Gemma-4-26B-A4B-It` Mobile GGUF (`7.49 GiB`, `12/12` Executable Pass)**
  ([`xero0000/Gemma-4-26B-A4B-It-ESE-Mobile-GGUF`](https://huggingface.co/xero0000/Gemma-4-26B-A4B-It-ESE-Mobile-GGUF)):
  - Pairs `IQ1_KT`/`IQ2_KT` (`ESE_KT_JCD=5`) on `ffn_gate_up_exps` with width-704-native `IQ3_KS_R16` on `ffn_down_exps`, achieving **12/12 (100%)** on executable Python/DP/graph/math/JSON benchmarks (`157.5 tok/s` CUDA) and **`49.46 tok/s` PP / `14.46 tok/s` burst / `11.83 tok/s` sustained** on Galaxy S25 Ultra.
- **Persistent `main`-Branch GitHub Actions Linux CUDA Caching** (`.github/workflows/cuda-cache.yml`, `.github/workflows/release.yml`):
  - Warms Linux CUDA 12.8 SDK and `ccache` directly on `refs/heads/main` and skips caching the redundant ~1 GiB CUDA build directory so tag releases reuse warm caches without hitting GitHub's 10 GiB eviction cap.

### Fixed

- **Gemma-4 Compute Buffer Diet & `IQ3_KS_R16` Expert Streaming / CUDA Parity**
  (`src/graphs/build_gemma4.cpp`, `src/llama-expert-cache.{h,cpp}`, `src/llama-model-loader.cpp`, `ggml/src/ggml-cuda.cu`, `tests/test-expert-cache.cpp`):
  - Switches Gemma-4 final logit softcapping to `ggml_softcap_inplace` (reclaiming **`900 MiB`** combined with `-ub 128` on Android: `1,029.50 -> 130.75 MiB`).
  - Propagates exact `row_bytes` (`ggml_row_size`) in expert descriptors so fractional-byte-per-row `IQ3_KS_R16` streams cleanly under `--defer-experts` (verified bit-exact in `test-expert-cache`).
  - Fixes 4 `ggml_cuda_should_use_mmq` → `ggml_cuda_can_use_mmq_id` call sites in `ggml/src/ggml-cuda.cu` preventing `mmq_id.cu:365` aborts on `IQ3_KS_R16` MoE models.

## [2.4.0] - 2026-12-16

### Added

- **Android ARM64 Engine: Qualcomm QNN Hexagon v79 HTP Backend, Adreno 830 Vulkan Fixes & Seccomp Guard**
  (`ggml/include/ggml-qnn.h`, `ggml/src/ggml-qnn.cpp`, `ggml/src/ggml-vulkan.cpp`, `src/llama-flash-kv-io.cpp`, `src/llama-expert-cache.cpp`):
  - Adds native Qualcomm QNN Hexagon v79 HTP backend (`libQnnHtp.so`) with a 384 MiB persistent FP16 weight cache, expanded quant support (`Q2_K..Q6_K`, `IQ4_NL`, `IQ4_XS`), and `ESE_QNN_MIN_N` (default `32`) prefill gating.
  - Fixes Adreno 830 Vulkan UMA `dst_uma` resolution, guards broken `mul_mat_vec_q*_k` K-quant GEMV shaders, and disables Qualcomm KGSL `Vulkan_Host` (fixing a `6.7×` Oryon v2 CPU slowdown).
  - Guards `io_uring_setup` behind `/proc/self/status` `Seccomp: 2` detection on Android to prevent Zygote sandbox `SIGSYS` crashes.
- **ESE Studio Android Port, AI Hotspot, KernelSU Root Performance Boost & OLED Dim**
  (`studio/src-tauri/src/{hotspot.rs,lib.rs,telemetry.rs}`, `studio/src/components/HotspotPane.tsx`, `studio/src/{App.tsx,App.css,types.ts}`, `studio/scripts/build-android.sh`, `studio/src-tauri/tauri.android.conf.json`):
  - Ports ESE Studio directly to Android (Tauri v2) with responsive mobile layouts, matching adaptive icon, LAN-connectable OpenAI `/v1/chat/completions` AI Hotspot (`0.0.0.0:8080`, 2s startup, `4.00 GiB` RSS on 35B + Engram), Tri-Silicon mode, OLED Dim pocket overlay, and opt-in Root Boost locking full `3.53 GHz` / `4.47 GHz` clocks screen-off with automatic `walt` restore.
- **`ESE-JCD` Multi-Pass Trellis Quantization, `ESE-HTQ`, & Official `Qwen4-35B-A3B` Mobile GGUF Release**
  (`ggml/src/ggml-cuda/kt-encoder.cu`, `ggml/src/iqk/iqk_quantize.cpp`, `src/llama-quantize.cpp`, `tools/make_mobile_qwen4_quant.sh`):
  - Adds `ESE_KT_JCD=3|5` multi-pass Joint Scale + Codeword Coordinate Descent for standard `IQ1_KT`/`IQ2_KT` Trellis GGUFs (`-0.0275` PPL free at identical size; **`-0.1556` PPL** combined with Qwen4 architecture-aware F16 Engram/Indexer + Q8_0 DeltaNet/HC + 56 `IQ2_KT` / 64 `IQ1_KT` + Q3_K MTP in `xero0000/Qwen4-35B-A3B-ESE-Mobile-GGUF`, hitting **`17.48 tok/s`** warm in-RAM on Galaxy S25 Ultra).
  - Adds `ESE_HTQ_BLOCK` Randomized Signed Block-Hadamard preconditioning and `ESE_QUANTIZE_SKIP_REGEX`.

### Fixed

- **Trellis `_KT`/`_KS` `--defer-experts` Geometry Validation** (`src/llama-expert-cache.{h,cpp}`, `src/llama-model-loader.cpp`): accounts for `row_meta_bytes` (e.g., 4-byte per-row scale on `IQ1_KT`/`IQ2_KT`) so deferred expert streaming and bounded LFU RAM caches work across all Trellis and `_KS` quant types.
- **Fused-MoE Hadamard Activation Rotation** (`src/llama-build-context.cpp`): applies memoized `hadamard_rotation` to `branch_cur` before `ggml_moe_up_gate` / `ggml_moe_up_gate_ext` and resolves original tensor rotations when GPU expert cache wrappers are active.

## [2.3.0] - 2026-12-16

### Added

- **`.ese-expert-store` Contiguous 4 KiB Slot-Packed NVMe Cache & Matrix-Granularity Pipelining**
  (`ggml/src/ggml-cuda/expert-cache-gpu.{cuh,cu}`, `ggml/src/ggml-cuda.cu`, `common/common.{h,cpp}`, `src/llama.cpp`, `tools/ese.py`):
  - Adds `--expert-store-dir <dir>` (`ESE_EXPERT_STORE_DIR`) creating an FNV-1a fingerprinted 4 KiB-aligned `<dir>/ese_expert_store_<fp16>.bin` (`magic="ESEEXP01"`, atomic `.tmp -> fdatasync -> rename`, warm reuse across restarts) wired into all 5 `O_DIRECT` read sites, reducing scattered 3-component GGUF reads to **1 aligned `READ_FIXED` SQE per expert** (`test_expert_store_slot_packed`: `3.0×` fewer IOPS, `max_abs_diff = 0.0`).
  - Adds Matrix-Granularity (`GATE+UP -> DOWN`) pipelined 3-tier streaming (`ESE_EXPERT_MATRIX_PIPELINE=auto|0|1`), opt-in Policy-D tail-miss capping (`ESE_EXPERT_POLICY_D_MAX_MISSES=N`), and `1.15×` boundary-layer criticality pressure protection (`ESE_EXPERT_CRITICALITY`).
- **Micro-Pass Overflow Verify, DSpark Fixed-Window Graph, `rs_replay` & Expert-Aware Tree Pruner**
  (`ggml/src/ggml-cuda/expert-cache-gpu.{cuh,cu}`, `ggml/src/ggml-cuda.cu`, `src/llama-build-context.cpp`, `src/llama-deepseek-v41-dspark.cpp`, `src/llama.cpp`, `common/speculative.{h,cpp}`):
  - Removes the `n_tokens * k_used <= n_slots` cliff for speculative verify and `-np 2..8` batches via multi-micro-pass `-2` hit-preserve execution inside 1 unbroken CUDA Graph (`test_micro_pass_overflow_decode`: `n_tok=6`, `n_slots=8`, 3 micro-passes, `max_abs_diff = 0.0`).
  - Pre-allocates DSpark `propose_cache` once at `sliding_window` capacity with dynamic `-INFINITY` masking, adds `common_speculative_prune_tree_expert_aware()`, and adds `ESE_SPEC_RS_REPLAY=1` deferred-commit compact recurrent checkpointing.
- **Keyed Breakable CUDA Graphs, `FutureRelay` & Consumer CUDA Kernel Suite**
  (`ggml/src/ggml-cuda.cu`, `src/llama-context.h`, `src/llama.cpp`, `ggml/src/ggml-cuda/mmq_id.cu`, `multiadd.cu`, `fattn-mma-f16.cuh`):
  - Adds `ESE_CUDA_BREAKABLE_GRAPHS=1` partitioning `SPLIT_MODE_GRAPH` cgraphs around isolated `GGML_OP_REDUCE` break nodes into executable CUDA Graph segments, plus `FutureRelay` CUDA-pinned async argmax token readback.
  - Adds narrow `mmq-few-id` Tensor Core tile selection (`8/16/24/32` when `avg <= 16.0`, opt-out `ESE_CUDA_DISABLE_MMQ_ID_FEW_TILE=1`), 128-bit `float4` 2D-grid vectorized `mul_multi_add_f32` MoE finalize kernels, and `0.85×` wave-balanced split-KV capping.
- **`TurboKV 3.0` Asymmetric `DK ≠ DV`, Split-Tier K/V, ARC FlashKV, 3-Stream Full-Duplex KV, CacheBlend & DWQ**
  (`ggml/src/ggml-cuda/turbo-kv.cu`, `src/llama-flash-kv-nvme-stream.{h,cpp}`, `src/llama-flash-kv.cpp`, `ggml/src/ggml-cuda.cu`, `ggml/src/ggml-cuda/fattn.{cuh,cu}`, `rope.{cuh,cu}`, `examples/server/server-context.cpp`, `tools/ese_dwq_calibrate.py`):
  - Adds native asymmetric `DK ≠ DV` multi-block rotated-space FlashAttention + SM-aware `turbo_choose_splits` in `TurboKV 3.0`.
  - Adds `--flash-kv-split-tier` (`ESE_FLASH_KV_SPLIT_TIER=1`) keeping full K direct-mapped in pinned Tier-1 RAM while streaming only Top-K V pages from NVMe (verified bit-exact in `test-flash-kv-stream`), upgrades FlashKV RAM replacement to **ARC (`T1/T2/B1/B2`)** + opt-in `ESE_FLASH_KV_LAZY_OFFLOAD=1`, and splits D2H writeback onto dedicated `GGML_CUDA_FLASH_KV_D2H_STREAM` for 3-stream full-duplex `H2D(L+1) || Compute(L) || D2H(L-1)` pipelining.
  - Adds base-2 log-sum-exp `ggml_cuda_flash_attn_cascade_merge_f32`, single-kernel fused `ggml_cuda_re_rope_delta_{f32,f16}`, role-tiered Radix priority (`system > user > assistant`), `--cache-blend` 16-tok overlap detection, `ESE_RAGGED_PREFILL_DECODE=1` unified ragged batching, and offline zero-runtime-cost `tools/ese_dwq_calibrate.py` (`tests/test_dwq_calibrate.py`, `33.2%` weighted-MSE reduction).
- **Dual-Path Mapped Pinned-Host Consumer PCIe AllReduce** (`ggml/src/ggml-cuda/reduce.cu`):
  - Adds a 4-slot mapped pinned-host ring (`cudaHostAllocMapped | cudaHostAllocPortable`) with monotonic arrival tokens for non-P2P consumer multi-GPU rigs (`<= 64 KiB`, `F32`/`F16`/`BF16`, opt-out `ESE_CUDA_DISABLE_HOST_ALLREDUCE=1`), verified at **`341.03 tok/s`** (`2/2` executable CUDA graphs per GPU, 256/256 byte-exact) on 2-GPU `-sm graph -ts 1,1`.

## [2.2.0] - 2026-12-16

### Added

- **2-Pass Hit/Miss Overlapped MoE Execution inside 1 Unbroken CUDA Graph (`ESE_EXPERT_GPU_TWO_PASS=1`)**
  (`ggml/src/ggml-cuda/mmvq-templates.cuh`, `ggml/src/ggml-cuda/expert-cache-gpu.{cuh,cu}`, `ggml/src/ggml-cuda.cu`):
  - Splits `gpu_expert_resolve_kernel` remapping into Pass-1 L1 hits (`d_remap_ids`, `-1` for misses) and Pass-2 L1 misses (`st.d_remap_misses`, `-2` hit-preserve sentinel), so `compute_stream` immediately executes L1-resident hit experts concurrently while `aux_stream` streams cold misses into disjoint victim slots.
  - Adds the `-2` hit-preserve sentinel to `mul_mat_vec_q_moe`, `mul_mat_vec_q_moe_subwarp`, `fused_mul_mat_vec_q_moe`, `gpu_expert_mul_mat_vec_fp16_bf16_id_kernel`, and `gpu_expert_fused_up_gate_fp16_bf16_id_kernel` (supporting both quantized batched MMVQ and vectorized `BF16`/`F16`, both post-route and inline forks, `n_tokens = 1..8`).
  - Lifts RTX 3080 `Gemma-4-26B IQ4_XS` (`3,000 MiB` cache) speculative verify (`--spec-type suffix:n_max=6`) **`+6.6%` (`78.24 -> 83.39 tok/s`)** and plain decode **`+0.8%` (`89.47 -> 90.17 tok/s`)** with **256/256 byte-exact parity** inside 1–2 CUDA graphs; `test_two_pass_hit_miss_overlap` passes with **`max_abs_diff = 0.0`** on `Q4_0` and `BF16` (`n_tokens = 1, 4`).
- **Multi-Token Batched Zero-Repack Hybrid GPU+CPU (`n_tokens = 1..8`) & Batched 3-Tier Verify**
  (`ggml/src/ggml-cuda/expert-cache-gpu.cu`, `ggml/src/ggml-cuda.cu`, `src/llama-build-context.cpp`, `src/graphs/build_gemma4.cpp`):
  - Extends `hybrid_cpu_slot` (`k_hybrid_max_batch = 8`, `k_hybrid_max_routes = 64`), resolve/scatter kernels, and `hybrid_cpu_worker::service_hybrid` to deduplicate unique cold experts across tokens in a verify batch and score them via multi-column `iqk_mul_mat` inside 1 CUDA Graph; raises `bounce_mailbox_slot` `k_mailbox_max_evict` (`16 -> 64`) for Exclusive L2 victim preservation.
  - Unlocks `w_down_s` models (`Gemma-4`), moves `cur_moe` (`ffn_pre_norm_2`) ahead of the overlapped router in `build_gemma4.cpp`, and adds a universal `x_in` liveness guard in `ggml-cuda.cu`.
  - On RTX 3060 Ti (`2.85 GB/s` PCIe x4), lifts `Gemma-4-26B IQ4_XS` + `--spec-type suffix:n_max=6` **`+19.5%` (`15.02 -> 17.95 tok/s`, `5,059` unique exps / `5,290` routes on CPU, `15.54 GiB` PCIe saved, 256/256 byte-identical, 1 CUDA graph)**.
- **Cross-Layer Online Predictive NVMe-to-L2 Prefetch (`L -> L+1`)**
  (`ggml/src/ggml-cuda/expert-cache-gpu.cu`):
  - Adds `cross_layer_l2_predictor` (4-way Space-Saving online co-activation table, `< 256 KiB` RAM, `0` VRAM), `cross_layer_l2_engine` (adaptive precision throttle + probation-only L2 insertion), and non-blocking `direct_io_uring_ctx::submit_async()` / `poll_or_wait_async()`, wired into both `bounce_mailbox_worker` and `bounce_prefetch_worker` (`ESE_EXPERT_L2_CROSS_PREFETCH=auto|0|1`, `ESE_EXPERT_L2_CROSS_PREFETCH_K=1..4`).
  - Lifts `56 GiB Qwen4-35B Q8_0` 3-tier `4 GiB` L2 decode **`+8.8%` (`2.62 -> 2.85 tok/s`)** in `7.16–7.17 GiB` Peak RSS with **`37.0%–58.0%`** real `L->L+1` NVMe->L2 hit accuracy (`75.0%` in `test_cross_layer_l2_prefetch`, `max_abs_diff = 0.0`).
- **Heterogeneous Multi-GPU PCIe-Topology-Aware `--auto-vram` & Expanded Telemetry**
  (`src/llama.cpp`, `include/llama.h`, `ggml/include/ggml-gpu-expert-cache.h`, `examples/server/server-context.cpp`):
  - Adds a Fast-GPU 100%-Residency Rebalance Pass in `--auto-vram`, sorts cross-GPU P2P Expert & FlashKV donors by descending probed PCIe H2D bandwidth (feeding slowest-PCIe constrained consumers first), and blocks slow x1/x4 donors (`< 4 GB/s`) from feeding fast x16 GPUs (`>= 12 GB/s`).
  - Lifts 3-GPU (`3060 Ti x4 + 2080S x1 + 3080 x16`) `Gemma-4-26B IQ4_XS` `--auto-vram` prefill **`+86.8%` (`34.68 -> 64.77 tok/s`)** and decode **`+6.9%` (`106.57 -> 113.92 tok/s`)** while dropping pinned RAM from **`7.30 GiB -> 0.00 GiB`** (30/30 layers 100%-resident).
  - Exposes `l2_victim_writes/bytes`, `l2_cross_prefetches/hits`, and `hybrid_cpu_experts/routes/bytes_saved` in `ggml_gpu_expert_stats`, `llama_ese_telemetry`, CLI `ESE Memory Diet`, and `GET /v1/ese/telemetry`.

## [2.1.1] - 2026-12-16

### Fixed

- **Windows MSVC CUDA, Clang ASAN/UBSAN & Studio CI**
  (`ggml/src/ggml-cuda/expert-cache-gpu.cu`, `ggml/src/ggml-cuda/expert-f32.cu`, `src/graphs/build_deepseek4.cpp`, `src/llama-delta-net.cpp`, `studio/tests/package-metadata.test.mjs`):
  - Replaced GCC/POSIX-only `__atomic_*`, `__builtin_ia32_pause()`, and `posix_memalign()` in `expert-cache-gpu.cu` with portable MSVC/GCC helpers (`_InterlockedExchange`, `_mm_pause()`, `#ifdef __linux__`) and resolved NVCC/MSVC `#221-D` / `#177-D` warnings.
  - Fixed DeepSeek-V4.1 `dsv41_replay` struct-initializer bug (`{ true, false, replay_keep }`) caught by Clang `-Wc++11-narrowing`, wired `gate_op` in `delta_net::build_gated_output()`, and updated Studio `package-metadata.test.mjs` for the parallelized `publish` release gate.
- **CUDA & Expert Streaming Hardening**
  (`ggml/src/ggml-cuda/expert-cache-gpu.cu`, `flash-kv-sparse.cu`, `turbo-kv.cu`, `rope.cu`, `ggml-cuda.cu`):
  - Fixed hybrid CPU `slot->cpu_expert[]` post-`done_flag` overwrite race, multi-GPU UVA L2 slot pinning (`slot_cpu_pin`), mid-init UVA→Bounce device restore, partial `io_uring_enter` `to_submit` hang, `s_cnt == 0` missing `done_flag`, elastic VMM resize stream sync + `vram_preloaded_full` handling, `is_hybrid_step` QAT/unary guards, per-layer `last_step_used_hybrid` lookahead guardrail, partial init leaks, and stat reset completeness.
  - Fixed FlashKV mixed super-page/medium-page null-deref, `n_super > 8192` OOB `d_agg`, `ESE_FLASH_KV_SUPER_THRESHOLD` upper clamp (`4096 -> 65536`), per-device graph conditional check, and warm-tail rollback `d_slot_to_page`; fixed TurboKV `% 0` UB; fixed RoPE `nelem`, `dst2->op_params[15]`, and `k_rope_cache` double negation; enabled CUDA Graphs for zero-sync `BF16`/`F16` MoE decode and fixed `ggml_cuda_graph_forget_bindings` leaks.
- **Core Runtime, Server, Speculative, Jinja & CLI Hardening**
  (`src/llama.cpp`, `src/llama-context.h`, `src/llama-build-context.cpp`, `src/llama-dsv4.cpp`, `src/graphs/build_deepseek4.cpp`, `src/llama-deepseek-v41-dspark.cpp`, `examples/server/server-context.{h,cpp}`, `common/speculative.cpp`, `common/jinja/*`, `tools/ese.py`, `scripts/premerge-test.sh`):
  - Made `expert_prefetch_slices`/`bytes`/`failures` atomic; added `LLM_ARCH_INKLING2_LOOP` to `llama_rope_type()`; hardened KV cache clear/swap/seq_keep/transform/restore invalidation, non-causal SWA masks, `llm_build_ffn` `up -> tmp` (Step35/BailingMoE3), 5-arg `build_output` `else`, compacted SWA `kv_view_offset`, DSV4 per-step restore & `engram_gate_mask` replay slicing, and DSpark alloc cache invalidation.
  - Fixed server `SLOT_COMMAND_LOAD_PROMPT` `slot.release()`, dangling `ctx_sampling`, `combined_cv` resize, EOG partial-stop text drop, `spill_checkpoint` failure recovery & move reload, double `pos_next()`, `on_finish_multitask` `&& -> ||`, single `transient_lease` leaks, `init()` multimodal spec leak, `prev_elb_params`, `input_suffix` mutation, and decode-fail spill cleanup.
  - Fixed speculative `common_speculative_accept` null deref, `run_round` commit check & checkpoint cleanup, suffix `tree.clear()` + `p_min`, draft detokenize/decode guards, MTP context-shift invalidation; fixed Jinja `for ... else`, macro kwargs, exception-safe `filter_statement`, negative string indexing, array/none `in`, and argumented filter coercion; fixed `ese.py` split-GGUF glob escaping, `_plan_with_port`, `mkdir` error handling, and `premerge-test.sh` `--fail` + `cache` policy.

### Removed

- Deleted 0-byte stray `llama-mmap.h` at repo root and 5 orphaned upstream Makefile/llama.cpp scripts (`scripts/build-info.sh`, `scripts/get-flags.mk`, `scripts/pod-llama.sh`, `scripts/server-llm.sh`, `scripts/sync_vendor.py`).
- Removed dead symbols and unreachable helpers across CUDA (`d_turbo_rotation_forward`/`inverse`, unused `ggml_cuda_re_rope_delta_*`, unused `ge_pp_*` events), runtime (`why_not_reuse_previous`, unreachable `build_mhc_post` body, `csa_mask_data`/`hca_mask_data`), server (`chat_templates`, `check_no_mtmd`, `request_completion`, `request_cancel`, `split_multiprompt_task`), speculative (`redecoded_hidden`), Jinja (`type_to_string`, `extract_pointee_unique`, `render_string_parts`), and CLI (`DEFAULT_SERVER`).

## [2.1.0] - 2026-12-16

### Added

- **Zero-SM-Occupancy Graphed 3-Tier Expert Engine**
  (`ggml/src/ggml-cuda/expert-cache-gpu.cu`):
  - Dynamic `cuStreamWaitValue32_v2` host-mailbox synchronization keeps 3-tier Over-RAM `io_uring O_DIRECT` streaming inside **1 unbroken executable CUDA Graph** (`0 -> 1` cached graph) with zero GPU busy-spin occupancy.
  - Dedicated worker-owned `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN` ring with `IORING_OP_READ_FIXED` registered staging buffers, 4×-unrolled SM80+ `ld/st.global.L1::no_allocate.v4.b32` UVA gather, and a lock-free multi-chunk GPU↔CPU `chunk_ack` overflow handshake (zero CUDA runtime API calls on the host worker).
  - Smart `ESE_EXPERT_BOUNCE_GRAPH=auto` crossover automatically enables the Graphed Mailbox for `<= 2 MiB` experts (`IQ1..Q5`) and full-duplex hardware DMA copy engines for huge `> 2 MiB` experts (`Q8_0`/`BF16`).
  - Lifts `Qwen4-35B` 120K `6 GiB` L2 `turbo3_tcq` 16 GB PC decode **`+42.8%` (`39.50 -> 56.40 tok/s`)** and prefill **`+10.8%` (`824.65 -> 913.46 tok/s`)** in `9.84 GiB` Peak RSS (**100% NIAH PASS**), and lifts 4K `4 GiB` L2 3-tier decode **`+11.5%` (`48.37 -> 53.93 tok/s`)** with bit-exact parity.
- **Zero-Repack Hybrid GPU + CPU Miss-Compute (`ESE_EXPERT_HYBRID_CPU=auto|0|1`)**
  (`ggml/src/ggml-cuda/expert-cache-gpu.{cuh,cu}`, `ggml/src/ggml-cuda.cu`, `src/llama-build-context.cpp`):
  - Auto-measures per-GPU PCIe H2D bandwidth at cache init (`< 8.0 GB/s` enables `mode=auto-pcie`; fast `21 GB/s` PCIe 4.0 x16 cards stay pure-GPU automatically).
  - Evaluates cold misses (`freq < 4`) on 8 AVX2+FMA+F16C threads (`iqk_mul_mat` + `vec_dot`) directly on stock unrepacked GGUF weights concurrently with GPU Shared-FFN & L1-hit GPU experts inside 1 CUDA Graph, then scatters via `cuStreamWaitValue32_v2`.
  - On RTX 3060 Ti (`2.87 GB/s` PCIe x4): lifts `Qwen4-35B` 2-tier UVA **`+19.6%` (`50.30 -> 60.15 tok/s`, hit `92.9% -> 97.3%`, `5.66 GiB` PCIe saved)** and 3-tier `O_DIRECT` **`+17.8%` (`26.86 -> 31.64 tok/s`, L2 hits `12.5% -> 46.4%`, `5.61 GiB` PCIe saved)**.
- **Zero-Sync Persistent WMMA BF16/F16 Grouped MoE Prefill, Graph-Safe Zero Fill & Self-Healing Graphs**
  (`ggml/src/ggml-cuda/expert-cache-gpu.cu`, `ggml/src/ggml-cuda.cu`, `ggml/src/ggml-cuda/{graph.cuh,common.cuh,rope.cuh,rope.cu}`):
  - Replaces per-chunk host `cudaStreamSynchronize` + serial `cublasGemmEx` loops in BF16/F16 MoE prefill with persistent device-side WMMA grouped GEMM (`gpu_expert_grouped_gemm_wmma_kernel<IS_BF16>`, opt-out `ESE_EXPERT_PREFILL_CUBLAS=1`).
  - Adds 128-bit graph-safe `ese_zero_bytes_cuda`, safely guarded `ggml_cuda_op_fused_rms_rope_fast` (+ single-head variant), blocking-sync event mode (`ESE_CUDA_SYNC_MODE=auto|block|spin`), and self-healing CUDA graph cooldown (`>= 32` steps, update threshold `4 -> 8`).
- **TurboKV 3.0, N-GPU Peer VRAM Directory, Cache Intelligence & Engine Quick Wins**
  (`ggml/src/ggml-cuda/turbo-kv.cu`, `ggml/src/ggml-cuda/quantize.cu`, `src/llama.cpp`, `examples/server/server-context.cpp`, `common/speculative.cpp`, `common/jinja/*`, `src/llama-deepseek-v41-dspark.cpp`):
  - Warp-shuffle in-register `turbo_fwht_128<64|128>`, automatic boundary-layer `Q8_0` protection (`[0, 1, L-2, L-1]`) for ultra-low-bit formats, and VRAM-aware zero-scratch MMA threshold (`min(128 MiB, free_vram/8)`).
  - Expands N-GPU Dynamic Peer VRAM Directory to up to 4 donor GPUs per layer (`Gemma-4-26B` 60K 3-GPU `--auto-vram` prefill **`+10.0%`**, `984.34 -> 1,082.24 tok/s`, `99.0%` L1 hit).
  - Adds 64-bit SWAR 4-bit Count-Min Sketch 2nd-chance L2 admission (`ESE_EXPERT_L2_ADMIT_MIN=2`), Belady-approx `Cyclic-CRF-LCNU` eviction, 16-token chunk-hashed Radix CoW + quadratic position-weighted FlashStates checkpoint eviction (`Gemma-4 -np 4` med ITL `46.2 -> 44.6 ms`), EMA expert-union-aware speculative depth (`ESE_SPEC_EXPERT_AWARE=1`), Jinja `**`/`//`/`**kwargs` (`334/334` tests PASS), quantized-domain `Q8_1` sum precision fix, `GGML_GPU_EXPERT_MAX_BATCH` `16 -> 32`, and persistent DSpark graphs.
- **Optimized CI & Release Pipeline**
  (`.github/workflows/release.yml`, `.github/workflows/studio-ci.yml`, `.github/scripts/setup-cuda-linux.py`, `scripts/bump-release.py`):
  - Parallelizes `native-regressions`, `linux-studio`, and `windows-studio` (all gating `publish`), caches the pinned Linux CUDA 12.8 SDK, enables `nvcc --threads=2` + `--parallel 4` + `4G` `ccache` on Linux, combines Windows `msi,nsis` into a single Tauri build pass, and adds `scripts/bump-release.py` for 1-command version bumping and local pre-flight release verification.

### Fixed

- Fixed `--swa-compress` graph-reuse assertion failure on `Gemma-4-26B` (`--auto-vram` crossing 256-row SWA pad boundaries during long decode) by validating `swa_window_view` inside `can_reuse_graph()`.
- Fixed outward 4 KiB page rounding in `cudaHostRegister` spilling onto adjacent `brk`-heap allocations by registering exact tensor spans while page-aligning only `mprotect()`.
- Fixed ubatch-0 `freq > 0` gate in `apply_prefill_freq_promotion()` that prevented experts unseen in ubatch 0 from filling unused L2 pinned RAM slots during long-context prefill.

## [2.0.0] - 2026-12-11

### Added

- **True 3-Tier Expert Hierarchy (`VRAM L1 -> Bounded Pinned RAM L2 -> io_uring O_DIRECT NVMe L3`) & 16 GB RAM PC Low-Memory Diet**
  (`common/common.cpp`, `src/llama.cpp`, `ggml/include/ggml-gpu-expert-cache.h`, `ggml/src/ggml-cuda/expert-cache-gpu.{cuh,cu}`, `include/llama.h`, `examples/server/server.cpp`):
  - Adds `--expert-l2-ram-mib N` (`-1` auto, `0` off, `>0` strict MiB cap), automatically enabling `--defer-experts`, `--defer-ple`, async Engram streaming, zero `CUDA_Host` buffer duplication, and direct `O_DIRECT` L3 storage reads.
  - Adds unified `llama_get_ese_telemetry()`, CLI `ESE Memory Diet` exit summary, live HTTP `GET /v1/ese/telemetry`, and Prometheus `/metrics` gauges (`Peak Host RSS / VmHWM`, pinned RAM, GPU VRAM, L1/L2/L3 hit rates, FlashKV, and Radix CoW savings).
  - Runs `56 GiB Qwen4-35B Q8_0` on a single 10 GB RTX 3080 in **`3.15 GiB` Peak Host RSS** (`17.8×` smaller than file, L2 off) or **`10.21 GiB`** (`6 GiB` L2, `30.1%` hit, `-30.1%` disk reads); auto 3-tier hits **`65.2%` L2 (`36.22 GiB` saved, `2.88×` less disk I/O, `+26.4%` cold SATA TG)**.
  - Runs `25.5 GiB Qwen4-35B` @ 120K `turbo3_tcq` in **`7.87 GiB` (`4 GiB` L2, `93.3%` L1 / `88.2%` L2, `471.67 PP / 36.33 TG`)**, **`9.86 GiB` (`6 GiB` L2, `96.3%` L2, `3.4×` less NVMe I/O, `824.65 PP / 39.50 TG`)**, or **`14.55–15.07 GiB` (`968.49 PP / 93.92 TG`, `68.05 tok/s` over 1.1K stream)**, all **100% NIAH PASS**; `Gemma-4-26B` @ 60K `turbo3_tcq` fits in **`11.14 GiB` (`8 GiB` L2, `97.5%` L2, `100%` KV)** or **`15.98 GiB` (`957.92 PP / 51.16 TG`, `+72.0%` vs `f16`)**.
- **Live Zero-Copy Radix CoW Prefix Sharing & Interleaved Chunked Prefill (`llama-server -np 2..4`)**
  (`examples/server/server-context.{h,cpp}`, `src/llama.cpp`):
  - Adds `--[no-]radix-prefix-sharing` with simultaneous cold-burst Leader Coalescing, zero-copy `llama_kv_cache_seq_cp` CoW attach (`0.02–0.08 ms`), and automatic FlashKV GPU-sparse cache invalidation on CoW attach, plus `--chunked-prefill-tokens N` to interleave live decode tokens between prefill chunks.
  - On `Gemma-4-26B` (`-np 4`, single 10 GB RTX 3080): cuts an 8K simultaneous cold burst **`3.74×`** (`35.94 s -> 9.62 s`), lowers avg TTFT **`2.47×`** (`18,517 -> 7,498 ms`), cuts KV memory **`3.86×`** (`32,457 -> 8,403` cells, `1,453.5 MiB` saved zero-copy, `23,880` prefill tokens skipped), and reduces worst-case decode freeze under an 8K unshared prefill bomb **`4.34×`** (`2,594.0 -> 598.3 ms` max ITL; `1.94×` faster median ITL).
- **Elastic Unified CUDA VMM Fabric (`--auto-vram`) & Cross-GPU P2P FlashKV**
  (`src/llama.cpp`, `ggml/src/ggml-cuda/expert-cache-gpu.cu`, `ggml/src/ggml-cuda/flash-kv-sparse.cu`):
  - Single-flag `--auto-vram` auto-sizes GPU expert caches, auto-enables `--swa-compress` on single-sequence SWA models, activates FlashKV Live/Sparse on overflow, pools Cross-GPU P2P FlashKV VRAM, and grows/shrinks slabs live via CUDA VMM (`0` PCIe bytes).
  - Delivers **`128.49 tok/s` (`4.84×` vs Stock `-cmoe` `26.53`, `13.25 GiB` RSS, `+402 MiB` VMM grow)** on single-GPU `Gemma-4-26B` 4K, **`651.68 PP / 65.36 TG` (`13.88 GiB` RSS, `+270 MiB` VMM grow)** on single-GPU `Qwen4-35B` 60K, and **`984.34 PP / 108.75 TG` (`14.17 GiB` RSS, `98.9%` L1, `100%` KV, `+734 MiB` VMM grow)** on multi-GPU `Gemma-4-26B` 60K.
- **TurboKV 2.0 (`turbo3_tcq` 1M Context Proof)**
  (`src/llama.cpp`, `ggml/src/ggml-cuda/turbo-kv.cu`):
  - Scales `turbo3_tcq` (`4.92×` KV compression) to **1M context (`1,044,368` tokens)** on a single 10 GB RTX 3080 at **`719.74 PP / 53.65 TG` (`+11.4%` vs `v1.9.0` `q4_0` `48.18`)** in **`4,160 MiB` (`4.06 GiB`) KV**, `8.31 GiB` VRAM, `19.39 GiB` Peak RSS, **100% NIAH PASS**, while disallowing unsafe in-place RoPE shifts (`get_can_shift()`) on TurboKV types and restoring prefill caches cleanly before `need_reserve`.
- **Universal Speculative Decoding 2.0 (`DFlash2`, `Qwen4-35B SAM -> MTP`, Workspace-Prewarmed Shared `SAM`)**
  (`common/speculative.{h,cpp}`, `examples/server/server-context.cpp`):
  - Adds `DFlash` v1/v2 support (**`2.00×`** on `Qwen3.8-27B` `28.42 -> 56.83 tok/s`; **`1.90×`** on `OrcaCyber-Nano` `30.72 -> 58.27 tok/s`, `100%` exact parity; `1.57×` on novel prose), `Qwen4-35B` single-GPU `per-step SAM -> MTP` (**`+19.8%`** prose `125.04 -> 149.85 tok/s`; code `112.82 -> 131.57 tok/s`), and **Workspace-Prewarmed Shared `SAM` (`--spec-sam-corpus`)** indexed once (`167` files, `1.04M` tok in `798 ms`) and shared across `-np 4` (`Qwen4-35B` **`+68%` per-slot `36.2 -> 61.4 tok/s`**, `Gemma-4-26B` up to **`85.1 tok/s` per-slot**, `98.6%` accept).
- **ESE Studio 2.0 Mission Control HUD, Day-1 `Qwen4-Air` Readiness & 1× Real-Time Launch Videos**
  (`src/llama-arch.cpp`, `src/llama-hparams.cpp`, `studio/src/MissionControlPane.tsx`, `studio/src/App.tsx`, `studio/src-tauri/src/lib.rs`, `docs/media/*.mp4`, `docs/images/ese-studio-mission-control.jpg`):
  - Ships ESE Studio 2.0 Mission Control HUD polling `/v1/ese/telemetry` (3-tier L1/L2/L3 gauges, Radix CoW & `-np` slot monitor, `16 GB PC FIT` Peak RSS badge, and Settings controls).
  - Adds Day-1 `Qwen4-Air` support (`qwen4`, `qwen4moe`, `qwen4_moe`, `qwen4air`, `qwen4_air` architecture aliases + dynamic QSA `compress_ratios`) and un-gates the entire Qwen 4 family in ESE Studio (`"Qwen 4"`, `launchable: true`).
  - Ships three 1× real-time `< 5 MB` H.264 launch demo videos in `docs/media/`.

### Fixed

- Fixed duplicate `Access-Control-Allow-Origin` response header on `/v1/ese/telemetry` that caused browser CORS rejections when Studio polled a live `llama-server`.
- Fixed `kv_radix_saved_bytes` telemetry accounting for 1D KV tensors (`ne[1] == 1`) by dividing by `kv.row_count[il]` / `kv.size`.
- Added safety stream join for forked GPU expert gather streams before `cudaStreamEndCapture` in `ggml/src/ggml-cuda.cu`.

## [1.9.0] - 2026-12-11

### Added

- **Short-Context FlashKV GPU-Resident Identity Pool & Budget-Aware Heterogeneous Multi-GPU Split**
  (`ggml/src/ggml-cuda/flash-kv-sparse.cu`, `include/llama.h`, `src/llama.cpp`, `tests/test-flash-kv-stream.cpp`):
  - Adds a GPU-resident identity pool fast path (`1 <= tpages <= poolk`, `<= 4,096` tokens/layer)
    that bypasses descriptor scoring, Top-K selection, and LRU eviction (`100.0%` hit, `0` misses,
    `max_dense_err = 0.00e+00`, `1/1` executable CUDA Graph, `+598 MiB` VRAM reclaimed ->
    `115.39 tok/s` TG on single RTX 3080) with seamless live transition across `4,095 -> 4,096`
    (`109.17 tok/s` TG, exact needle recall).
  - Threads explicit `expert_vram_cache_bytes` into heterogeneous PCIe-aware multi-GPU split
    planning, lifting capped `Qwen4-35B` decode **`1.96×`** (`55.56 -> 109.12 tok/s` on 2-GPU `0,2`)
    and **`2.76×`** (`30.92 -> 85.28 tok/s` on 3-GPU `0,1,2`) with `1/1` CUDA Graphs on every GPU.
- **Parallel Multi-Sequence MoE + FlashKV Serving (`llama-server -np 2..4`)**
  (`ggml/src/ggml-cuda/flash-kv-sparse.cu`, `src/graphs/build_qwen4exp.cpp`,
  `src/graphs/build_gemma4.cpp`, `src/llama-build-context.cpp`, `src/llama.cpp`, `tools/ese.py`,
  `studio/src/App.tsx`, `tests/test-flash-kv-stream.cpp`, `tests/test_ese_launcher.py`):
  - Adds per-sequence `(seq_id, logical_page)` FlashKV sparse page tagging (`max_dense_err = 0.0`),
    batched `Qwen4-35B` PLE streaming, contiguous mixed-prefill splitting, and launcher/Studio
    concurrent MoE unlock.
  - On a single 10 GB RTX 3080, `-np 4` scales `Qwen4-35B` to **`186.11 tok/s` aggregate TG
    (`1.52×`, `4/4` CUDA Graphs)** with VRAM KV and **`146.05 tok/s` (`1.23×`, `100%` `-np 2 == -np 4`
    exact)** with FlashKV, and scales `Gemma-4-26B` `f16` FlashKV to **`166.90 tok/s` (`1.89×` e2e)**.
- **Production Graduation of `TurboKV` (`turbo4_0` & `turbo3_tcq`)**
  (`ggml/src/ggml-cuda/turbo-kv.{cuh,cu}`, `ggml/src/ggml-cuda/cpy.cu`, `ggml/src/ggml-cuda/fattn.cu`,
  `src/llama-qwen4exp-ops.cpp`, `common/common.cpp`, `tools/ese.py`, `tests/test-flash-kv-stream.cpp`,
  `tests/test_turbo_kv_visibility.py`):
  - Exposes `-ctk`/`-ctv turbo4_0` (`3.88×` smaller than `f16`) and `turbo3_tcq` (`4.92×` smaller
    than `f16`) in CLI, `ese --kv`, and ESE Studio with full CUDA Graph destination-pointer
    indirection (`cdst_indirect`), FlashKV Sparse integration, Qwen4Exp QSA support, and Gemma-4
    support.
  - Passes **`100.0%` 32K RULER (`7/7`)**, **`100%` 60K/120K NIAH** (`Qwen4-35B`: `91.52`/`90.59` &
    `87.08`/`82.64 tok/s`; `Gemma-4-26B`: `1,060.79`/`883.02 PP` & `70.30`/`66.91 TG`, all `1/1`
    executable CUDA Graphs), and **`+0.07%–0.31%` Holdout PPL delta** vs dense `f16`.
- **Over-RAM Direct `io_uring O_DIRECT` Bounce & Async Bounce Lookahead**
  (`src/llama-mmap.{h,cpp}`, `ggml/include/ggml-gpu-expert-cache.h`,
  `ggml/src/ggml-cuda/expert-cache-gpu.{cuh,cu}`, `ggml/src/ggml-cuda.cu`, `src/llama.cpp`,
  `tests/test-gpu-expert-cache.cpp`):
  - Adds zero-dependency Linux raw-syscall `io_uring O_DIRECT` (`COOP_TASKRUN` / `SQPOLL` with full
    `seq_cst` + `IORING_ENTER_SQ_WAKEUP` handling + `IORING_REGISTER_FILES`) direct-to-bounce reads
    and an overlapped `bounce_prefetch_worker` thread for async bounce lookahead (`ESE_EXPERT_DIRECT_IO`).
  - Zero-flag `56 GiB Qwen4-35B Q8_0` Auto-Safe Bounce reaches **`485.28 PP (+20.9%) / 23.86 TG
    (+28.2%)`** (`63.8 MiB` pinned, `100%` exact); explicit `O_DIRECT` streams `66.65 GiB` (`47,262`
    reads, `+10.5%` cold SATA PP, `0` page cache, `77.4%` LA prec) and `168.64–182.88 PP / 16.66–16.78 TG`
    from NVMe SSD (`100%` parity across `COOP_TASKRUN` & `SQPOLL`).
- **Hybrid Two-Stage `SAM` Speculative Cascades (`SAM -> MTP / DFlash / DSpark / Draft`)**
  (`common/common.cpp`, `common/speculative.cpp`, `examples/server/server-context.cpp`,
  `tests/test-speculative-cascade.cpp`):
  - Unlocks `DFlash`/`DSpark` as Stage-2 fallbacks after self-spec (`sam` / `suffix` / `ngram-mod`),
    adds `reset_pending()` to prevent adaptive `eff_p_min` throttling when Stage 1 falls through,
    and fixes `llama-server` composite text-history forwarding.
  - `Qwen3.8-27B` `SAM -> MTP` reaches **`98.09 tok/s` (`3.13×`, `+50.4%` vs `MTP`, `100%` exact
    parity)** on code refactoring and **`54.12 tok/s` (`1.71×`, `+74.2%` vs `SAM`)** on novel prose.
- **ESE Studio UI/Sweeper Refresh, `v1.9.0` Technical Paper & Documentation Cleanup**
  (`studio/src/flash-kv.ts`, `studio/src/App.tsx`, `studio/src-tauri/src/sweep.rs`,
  `studio/tests/flash-kv.test.mjs`, `docs/paper/ese_paper.md`, `README.md`, `docs/*.md`):
  - Exposes `TurboKV` (`turbo4_0`/`turbo3_tcq`) and `SAM` in Studio Settings and Config Sweeper
    (`exhaustive` / `max-throughput`), updates `docs/paper/ese_paper.md` to `v1.9.0`, and removes
    all outdated version labels across `README.md` and `docs/`.

## [1.8.0] - 2026-12-11

*(Supersedes `v1.7.0`, whose Windows CI build failed on an `#ifdef __linux__` member guard and did not publish a GitHub release; `v1.8.0` includes all `v1.7.0` subsystems plus the Windows fix and the features below.)*

### Added

- **Heterogeneous Multi-GPU PCIe Bandwidth-Aware Layer Split & Cross-GPU P2P Overflow Expert Pool**
  (`ggml/include/ggml-gpu-expert-cache.h`, `ggml/src/ggml-cuda/expert-cache-gpu.cu`,
  `src/llama.cpp`, `tests/test-gpu-expert-cache.cpp`):
  - Probes per-GPU H2D PCIe bandwidth (`ggml_backend_cuda_probe_h2d_gbps`) during `llm_load_tensors`
    when host MoE offloading (`-cmoe`, `-ncmoe`, `--fit`, `-ot exps=CPU`) runs on heterogeneous
    multi-GPU rigs (`max_bw >= 1.5 * min_bw`), caps slow-PCIe GPUs (`bw < 0.50 * max_bw`) to
    contiguous 100%-resident layer slices (`0` slow-PCIe misses and `0` slow-PCIe prefill chunk
    streaming), and routes streaming layers onto fast-PCIe GPUs (`ESE_DISABLE_HETEROGENEOUS_SPLIT=1`
    opt-out). Also fixes zero-filled default CLI `tensor_split` arrays being misclassified as
    explicit user splits.
  - Adds zero-sync Cross-GPU P2P overflow expert pooling inside `gpu_expert_gather_misses_uva_kernel`
    (CUDA Graphs), Bounce-Buffer (`cudaMemcpyPeerAsync`), and prefill paths (`ESE_EXPERT_GPU_P2P=0`
    opt-out; `p2p_hits`/`p2p_bytes` stats), fixes per-device CUDA Graph conditional caching
    (`ese_cuda_graph_conditional_enabled(int device)`), and moves Over-RAM Bounce-Buffer events to
    per-device arrays (`ev_bounce_h2d[GGML_CUDA_MAX_DEVICES][2]`).
  - On `Gemma-4-26B-A4B Q8_0` (`~27 GiB`, uncapped `--expert-vram-cache-mib 9000`): lifts 2-GPU
    `1,2` (`0.75 + 21.36 GB/s`) **`6.98×` PP (`40.78 -> 284.73 tok/s`) and `3.51×` TG (`19.82 ->
    69.53 tok/s`, `+250.8%`)**, 2-GPU `0,2` (`2.83 + 21.59 GB/s`) **`3.45×` PP (`142.55 -> 491.25
    tok/s`) and `1.54×` TG (`45.56 -> 70.05 tok/s`, `+53.8%`)**, and 3-GPU `0,1,2` **`3.94×` PP
    (`69.14 -> 272.09 tok/s`) and `+12.2%` TG (`63.76 -> 71.55 tok/s`)**; lifts constrained-cap
    `Qwen4-35B` prefill **`1.77×–3.61×`**.
- **Batched `io_uring` DeepSeek-V4.1 Engram Sidecar**
  (`src/llama-expert-cache.cpp`, `src/llama-deepseek-v41-runtime.{h,cpp}`,
  `tests/test-deepseek-v41-runtime.cpp`):
  - Upgrades `llama_expert_cache::file_source` on Linux to a `128`-entry `io_uring` ring with
    `IORING_SETUP_COOP_TASKRUN` (plus opt-in `ESE_EXPERT_IO_URING_SQPOLL=1`),
    `IORING_REGISTER_FILES` (`IOSQE_FIXED_FILE`), and `128`-SQE batch submission.
  - Defaults DeepSeek-V4.1 Engram sidecar reads to `io_uring` on Linux with automatic `pread`
    fallback (`ESE_DEEPSEEK_V41_ENGRAM_BACKEND` override), raises `row_store` source batch width
    from `24 -> 64`, and overlaps both Engram layers across multi-token batches — delivering
    **`1.78×–3.12×` faster cold-NVMe reads** (`66.6K–165.7K rows/s`; `3.12×` at batch 8).
- **Non-Blocking Background Server Prefix-Cache Saves**
  (`src/llama-flash-kv.cpp`, `src/llama.cpp`, `examples/server/server-context.{h,cpp}`,
  `tests/test-flash-kv.cpp`):
  - Moves FlashKV CPU strip-repacking, CRC32C checksums, RAM admission, and RAM-full/RAM-0 async
    NVMe spill writes (`64`-page batches, zero blocking `write_sync`) onto a dedicated pooled
    background `ingest_thread` with upfront `pending_ingest_keys` dedup and transparent
    read-after-write draining, plus an `O(n_tokens)` identity-KV fast path in
    `llama_flash_kv_save_seq` and per-slot `flash_kv_saved_pages` cursor in `llama-server`.
  - Cuts real-NVMe (`O_DIRECT` + `io_uring`) main-thread prefix-save stall latency
    **`1.51×–3.19×`** (`90 MiB` RAM-0 spill `64.97 -> 20.40 ms`; `360 MiB` `235.07 -> 106.79 ms`)
    with `0.038–0.174 ms` in-flight duplicate dedup.

### Fixed

- **Windows MSVC `sqpoll_active` Build Fix** (`src/llama-flash-kv-io.cpp`):
  - Moved `bool sqpoll_active = false;` outside `#if defined(__linux__)` in
    `llama_flash_kv::io_link::impl` so `io_link::stats()` compiles cleanly on Windows MSVC.

## [1.7.0] - 2026-12-11 (superseded by v1.8.0)

### Added

- **Linear-Time Suffix Automaton (`SAM`) Speculative Drafter & Batched FlashKV Sparse Verification**
  (`common/suffix-tree.{h,cpp}`, `common/speculative.cpp`, `include/llama.h`, `src/llama.cpp`,
  `src/llama-build-context.cpp`, `src/graphs/build_qwen4exp.cpp`,
  `ggml/src/ggml-cuda/flash-kv-sparse.cu`, `tests/test-ngram-cache.cpp`):
  - Adds an online `O(N)` suffix automaton (`--spec-type sam:n_max=6,n_min=2`) building 256K
    states in `12.41 ms` (`1.12 µs/query`), paired with batched FlashKV Sparse multi-token
    verification and surgical warm-tail rollback (`--spec-ckpt-mode per-step`, `0` full-prefill
    restores on rejection).
  - Delivers **`282.62 tok/s` at 4K** (`2.49×` non-spec, `+25.5%` vs `v0.8.0` `ngram-mod`),
    **`175.19 tok/s` at 60K** (`1.70×` vs `v1.6.0`, **`4.34×`** vs stock `ik_llama.cpp`, 100%
    NIAH PASS), and **`108.08 tok/s` TG / `1,177.92 tok/s` PP at 120K** (`+16.5%` vs matched
    non-spec on low-repetition prose, `3.04×` vs stock, 100% NIAH PASS) on a single 10 GB RTX
    3080 with bit-exact greedy parity.
- **Multi-Layer Concurrent Async `io_uring` (`SQPOLL`) + NVMe Sparse Top-K + Parallel 4-Head AVX2 Quest Scorer**
  (`src/llama-flash-kv-io.{h,cpp}`, `src/llama-flash-kv-nvme-stream.{h,cpp}`,
  `src/llama-flash-kv-sparse.{h,cpp}`, `ggml/src/ggml-cuda.cu`, `src/llama-context.h`,
  `src/llama.cpp`, `src/llama-build-context.cpp`, `src/graphs/build_qwen4exp.cpp`,
  `tests/test-flash-kv-stream.cpp`):
  - Adds optional zero-syscall `IORING_SETUP_SQPOLL` (`ESE_FLASH_KV_SQPOLL=1` with graceful
    `COOP_TASKRUN` fallback), rewrites `nvme_live_streamer::worker_loop()` into a true multi-slot
    concurrent async event loop, enables `--flash-kv-sparse` on 100%-NVMe-streamed KV layers with
    a per-layer CUDA-pinned Host Page LRU Cache (`26.7 MiB` for 10 layers on Qwen4), overlapped
    prefill descriptor indexing, and a parallel 4-head AVX2 Quest scorer (`3.15×` faster CPU
    scoring, `1,787 -> 567 µs/step`).
  - Lifts real-NVMe 60K (`O_DIRECT=1, NOCOW=1, SQPOLL=1`, `--flash-kv-host-mib 1`) **`Qwen4-35B`
    `8.02×` from `5.44 -> 43.65 tok/s`** (`95.3%` page hit, 100% NIAH PASS — beating stock
    `ik_llama.cpp`'s `40.39 tok/s` RAM/VRAM speed while keeping 100% of KV on NVMe!) and
    **`Gemma-4-26B` `5.11×` from `4.27 -> 21.80 tok/s`** (`92.7%` hit, `13.75×` KV VRAM
    reduction, 100% NIAH PASS).
- **Auto-Adaptive Confidence-Gated Expert Lookahead Prefetch**
  (`ggml/src/ggml-cuda/expert-cache-gpu.cu`, `src/graphs/build_qwen4exp.cpp`,
  `src/graphs/build_gemma4.cpp`, `tests/test-gpu-expert-cache.cpp`):
  - Adds relative-margin router confidence gating (`ESE_EXPERT_GPU_LOOKAHEAD_CONF`, default
    `0.25f`), per-step adaptive `max_pf`, gated-residual `hc_ffn` prediction on `Qwen4`
    (`26.5% -> 66.8–70.3%` precision), and `auto` activation on constrained caches (`Gemma-4`
    `< 35%` coverage; `Qwen4` full-attn `bytes_per_slot >= 2 MiB` & `< 30%` coverage), lifting
    `Gemma-4-26B` at `1500 MiB` (`~11%` coverage) **`+7.6%` (`59.41 -> 63.91 tok/s`, `86.1%`
    precision, `-29%` speculative DMA)** while staying `0 ns` OFF on high-coverage caches.
- **Hybrid Tensor-Core `TurboKV` Prefill & Portable CUDA 12.4+/13.x Graph Conditional Miss-Skip**
  (`ggml/src/ggml-cuda/turbo-kv.{cu,cuh}`, `ggml/src/ggml-cuda/fattn.cu`,
  `ggml/src/ggml-cuda/expert-cache-gpu.cu`, `ggml/src/ggml-cuda/flash-kv-sparse.cu`,
  `tests/test-turbo-kv-cuda.cpp`):
  - Adds a two-regime internal TurboKV prefill pipeline: rotated-domain zero-WHT unpack
    (`k_turbo_unpack_rotated_f16` with register-shuffle FP16 codebook) + `fattn-mma-f16`
    (**`1.22×–1.48×` faster**, reaching **`63.61 TFLOP/s`** on `turbo4_0 D=256 64K` and
    **`54.19 TFLOP/s`** on `turbo4_0 D=128 16K`), plus automatic zero-scratch PTX `mma.sync`
    (`k_turbo_flash_attn_mma_prefill`, `268.0 -> 2.0 MiB` scratch at `D=128 64K`) above `128 MiB`
    (`ESE_TURBO_KV_SCRATCH_LIMIT_MIB`). TurboKV remains staged off the main `-ctk`/`-ctv` CLI.
  - Adds CUDA 12.4–12.8 & 13.0+ portable `cudaGraphConditionalHandle` hardware miss-skip for
    both GPU Expert Streaming and FlashKV Sparse (default ON for Hopper/Blackwell `sm_90+`,
    opt-in `ESE_GRAPH_CONDITIONAL=1` on `sm_8x` after Ampere A/B testing showed ~6–8 µs
    conditional sub-graph overhead vs our ~1.2 µs flat early-exit gather kernel).

## [1.6.0] - 2026-12-11

### Added

- **Hierarchical 2-Level FlashKV Super-Pages & 32-SM Parallel Head Aggregation**
  (`ggml/src/ggml-cuda/flash-kv-sparse.cu`, `tests/test-flash-kv-stream.cpp`):
  - Groups `16` fine pages (`256` tokens) per `Q8` min/max super-page (`+6.25%` descriptor VRAM,
    auto-enabled above `8,192` pages / `128K`, overrideable via `ESE_FLASH_KV_SUPER_THRESHOLD`,
    `ESE_FLASH_KV_SUPER_SPAN_MULT`, or `ESE_FLASH_KV_NO_SUPERPAGE=1`) inside the single static
    CUDA Graph with incremental prefill and decode updates.
  - Replaces the single-SM head-reduction scan with a 32-SM `flash_kv_sparse_mb_agg_fast_kernel`,
    adds 1-pass 2048-bin shared-memory histogram Top-K with warp-ballot fine-candidate expansion
    and resident-page union (preserving exact sticky-LRU hysteresis), upgrades
    `flash_kv_sparse_resolve_cache_kernel` to 1-pass histogram + 8-iter register tie-break with
    `O(picked)` flag clears, and adds parallel 256-thread shared-memory bitonic True-LRU eviction
    for multi-miss bursts (`n_miss_wanted >= 4`).
  - Cuts FlashKV scoring+resolve latency **`2.46×` at 1M** (`264.4 -> 163.7 µs/layer`,
    `-1.01 ms/tok`) and **`1.73×` at 512K** (`184.7 -> 146.6 µs/layer`), adding `Phase6C` 160K
    default + `ESE_TEST_FLASH_KV_1M=1` (`256K`/`512K`/`1M`) regression benchmarks.
- **Single-Pass `src1` `Q8_1` MoE Prefill & Fused Active-Only `w_down` Quantization**
  (`ggml/src/ggml-cuda/expert-cache-gpu.cu`):
  - Quantizes all `n_tokens` rows of `src1` once per layer into an L2-resident `block_q8_1_mmq`
    slab with coalesced warp-per-block active-row gather (`gpu_expert_gather_q8_1_mmq_kernel`)
    and fuses `SILU`/`GELU`/`SWIGLU_OAI` + active-only `w_down` `Q8_1` quantization directly into
    `src1_quantized` (`gpu_expert_fused_mul_unary_to_q8_1_mmq_kernel`, `ESE_PREFILL_Q8_MODE=0..3`
    default `3`), eliminating `par_node` FP32 HBM round-trips and redundant chunk quantizations
    with `0.0` `max_abs_diff` unit parity.
- **Zero-Sync Ubatch-0→Ubatch-1 Prefill Promotion & Warp-Parallel `gpu_expert_resolve_kernel`**
  (`ggml/src/ggml-cuda/expert-cache-gpu.cu`):
  - Overlaps per-layer `1 KiB` async `D2H` expert frequency reads (`cudaEvent_t`) across ubatch 0
    and promotes lazily right before each layer's ubatch-1 prefetch (`0 µs` wait), removing the
    blocking `cudaStreamSynchronize` + 40 sync `cudaMemcpy` calls.
  - Parallelizes single-token hit deduplication/locking via `__ballot_sync` + `__popc` and
    register-caches Step-2 LFU-SLRU victim selection (`n_slots <= 256`) in a single global pass
    with 100% bit-identical eviction order.
  - Lifts single-10 GB RTX 3080 `Qwen4-35B-A3B IQ3_XXS` across the full ladder (all 100% NIAH
    PASS): **`1,180.66 PP` / `103.05 TG`** at 60K (`+7.6%` vs `v1.4.0`), **`1,170.99 PP` /
    `101.79 TG`** at 120K (`+13.7%`, >100 tok/s), **`1,126.50 PP` / `88.58 TG`** at 250K,
    **`1,011.00–1,018.30 PP` / `85.22 TG`** (`-n 256`; `~103.5` steady-state) at 509K, and
    **`831.81 PP` (`20.18 min`, `4.55×` vs `v1.0.0`) / `61.49 TG` (`+27.6%` vs `v1.4.0`, `2.35×`
    vs `v1.0.0`)** at **1M (1,007,088 tokens)**.

## [1.5.0] - 2026-12-11

### Added

- **Native `BF16` & `F16` GPU MoE Expert Streaming (Decode + Tensor Core Prefill)**
  (`ggml/src/ggml-cuda.cu`, `ggml/src/ggml-cuda/expert-cache-gpu.cu`, `tests/test-gpu-expert-cache.cpp`):
  - Adds zero-sync 128-bit vectorized `gpu_expert_mul_mat_vec_fp16_bf16_id_kernel` and fused
    `gpu_expert_fused_up_gate_fp16_bf16_id_kernel` (`SILU`/`GELU`/`SWIGLU_OAI`, CUDA-Graph-safe)
    for native `BF16`/`F16` decode inside the GPU-resident SLRU expert cache.
  - Adds native `BF16` (`sm_80+`) and `F16` (`sm_70+`) Tensor Core `cublasGemmEx`
    (`CUBLAS_COMPUTE_32F`) prefill streaming inside `ggml_cuda_gpu_expert_prefill_stream_fused`,
    verified with `0.0` decode `max_abs_diff` unit parity in both UVA and Over-RAM Bounce modes.
- **Automatic OOM-Safe 3-Tier Over-RAM Bounce-Buffer GPU Expert Streaming**
  (`src/llama.cpp`, `ggml/src/ggml-cuda/expert-cache-gpu.cuh`, `ggml/src/ggml-cuda/expert-cache-gpu.cu`,
  `ggml/src/ggml-cuda.cu`):
  - Reserves `max(4 GiB, 25% of total RAM)` unpinned host headroom by default (overrideable via
    `ESE_EXPERT_GPU_CACHE_RAM_RESERVE_MIB`) and automatically keeps zero-copy OS `mmap` + a
    `51–96 MiB` double-buffered pinned bounce buffer with a 6-thread striped `bounce_copy_pool`
    and component-pipelined H2D DMA when model experts exceed safe pinned RAM headroom.
  - Enables `Q8_0` (`56 GiB`) on a 10 GB RTX 3080 + 46 GiB desktop using only **`51 MiB` pinned
    RAM** (`352.25 tok/s` PP / `22.94 tok/s` TG warm page cache; `542.34 PP` / `47.35 TG` at 4K
    and `388.80 PP` / `40.51 TG` with 100% NIAH PASS at 60K in UVA-pinned mode) and runs full
    unquantized **`106 GiB` `BF16` `Qwen4-35B-A3B`** end-to-end with zero OOM or swap growth.
- **Sparse Active-Expert Prefill Filtering, VMM-Slack Slot Packing & Legacy-Cache Leak Fix**
  (`ggml/src/ggml-cuda/expert-cache-gpu.cu`, `src/llama.cpp`, `src/llama-build-context.cpp`,
  `ggml/src/ggml-backend.cpp`):
  - Marks active routed experts (`< 2 µs`) on short prompts and over-RAM models to stream only
    active experts (`3.1×–4.8×` less prefill DMA; `605 ms` 17-token TTFT on `IQ3_XXS`).
  - Charges exact 2 MiB CUDA VMM physical deltas, claims 0-byte VMM slack slots first, lowers
    VMM decode reserve from `896` to `640 MiB`, skips the 256-expert CPU warmup scan when GPU
    expert streaming is active, and fixes `ggml_backend_sched_set_expert_cache_capacity(0, ...)`
    to clear `active_expert_cache_slots = 0` (eliminating `115–402 MiB` legacy warmup VRAM leaks).
  - Lifts single-RTX-3080 `Qwen4-35B IQ3_XXS` to **`116.72 tok/s` at 4K** (`+5.1%` vs `v1.4.0`,
    `97.6%` of 3-GPU All-VRAM, `5,705` slots) and **`1,192.00 tok/s` PP / `99.63 tok/s` TG at 60K**
    (`5,699` slots, `92.7%` hit, 100% NIAH PASS).
- **Multi-Type `Qwen4Exp` PLE/Engram Loader & `Qwen4Moe` GGUF Conversion**
  (`src/llama-model.h`, `src/llama-qwen4exp-ple*.{h,cpp}`, `src/llama-load-tensors.cpp`,
  `tests/test-qwen4exp-ple.cpp`, `convert_hf_to_gguf.py`):
  - Supports `Q8_0`, `BF16`, `F16`, `F32`, and all single-row ggml types in deferred `io_uring`
    PLE streaming (`fast_cache` limit `1024 B`, `384 B` stack buffer) and adds `Qwen4Moe` HF→GGUF
    conversion with fused 3D expert splitting.
- **Incremental GitHub Release Build Caching** (`.github/workflows/release.yml`):
  - Adds `fetch-depth: 0`, `Ninja`, `ccache` (Linux CUDA), prefix `restore-keys`, and
    `prepare-restored-build.py` across `native-regressions`, `linux-studio`, and the Windows CPU
    fallback build while preserving full signed installer generation.

## [1.4.0] - 2026-12-11

### Added

- **Incremental `kp_l` Pooled Block-Key Cache & Compact `kr_tail_l` Staging (`Qwen4-35B`)**
  (`src/llama-context.h`, `src/llama.cpp`, `src/graphs/build_qwen4exp.cpp`):
  - Replaces full-length `F16 [128, n_ctx]` `kr_l` VRAM (`2,560 MiB` at 1M) under
    `--flash-kv-stream` (`n_seq_max == 1`, `ESE_DISABLE_QWEN4_KP_CACHE=1` opt-out) with an
    incremental `F16` pooled block-key cache `kp_l` (`640 MiB` at 1M) plus a `2,048`-row
    `kr_tail_l` staging buffer (`5 MiB`), saving **`1.87 GiB` VRAM at 1M** (`-955 MiB` at 509K,
    `-475 MiB` at 250K) and capping `CUDA0 compute` flat at **`521.5 MiB`** through 1M.
  - Hands freed VRAM directly to the GPU expert cache (`3,592 -> 4,250` slots / `88.7%` hit at
    1M vs `2,567` / `78.2%` in `v1.3.0`; `4,425 -> 4,894` / `90.7%` hit at 509K) while
    preserving CUDA Graph reuse via `patch_dsa_cache_copies` on `kr_tail_l`.
- **Fused Tensor Core QSA Scorer (`ggml_indexer_topk`), `ggml_qsa_score_mask` & Early-Exit Radix Top-K**
  (`ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cuda/indexer_topk.cuh`,
  `ggml/src/ggml-cuda/indexer_topk.cu`, `ggml/src/ggml-cuda/argsort.cu`,
  `src/llama-qwen4exp-ops.cpp`, `tests/test-qwen4exp-qsa-selection.cpp`):
  - Wires `qwen4exp_build_qsa_top_blocks_compact` directly through fused Ampere MMA Tensor Core
    `ggml_indexer_topk` (`k_indexer_score` with `ntok = 16 / nhead = 4` query packing and
    `rows_per_block = 64`), eliminating intermediate `[n_blocks, n_heads, q_chunk]` tensors and
    unnecessary CUB `sorted` pool scratch (`ESE_DISABLE_FUSED_QSA_TOPK=1` opt-out).
  - Adds `ggml_qsa_score_mask` (`k_qsa_score_reduce_mask` CUDA + CPU fallback) with
    `GGML_PREC_F32_ACC`, wires early-exit `k_topk_select` into `ggml_cuda_op_argsort` for
    `ggml_top_k` (`ESE_CUDA_DISABLE_RADIX_TOPK=1` opt-out), and adds F64-oracle
    `check_compact_qsa` unit tests on both CUDA and CPU.
- **`O(1)` Incremental Identity KV Layout Fast Path**
  (`src/llama-context.h`, `src/llama.cpp`, `src/graphs/build_qwen4exp.cpp`):
  - Eliminates redundant per-token and per-ubatch `O(n_kv)` `std::set` CPU scans across
    `llama_kv_cache_find_slot`, `llama_kv_cache_cell_max`, `can_reuse_graph`,
    `llama_flash_kv_will_use_gpu_sparse`, `llama_qwen4exp_attention_layout`, and
    `llama_qwen4exp_set_attention_inputs` for contiguous single-sequence ordered KV caches (reset
    cleanly on any non-append mutation).
  - Lifts single-RTX-3080 `Qwen4-35B` throughput across the full ladder (all 100% NIAH PASS):
    **`1,028.11 tok/s`** PP / **`95.75`** TG at 60K, **`1,022.30`** PP / **`89.49`** TG at 120K,
    **`1,003.65`** PP / **`84.78`** TG (`+29.7%`) at 250K, **`1,016.47 tok/s` (`8.34 min`, `2.49×`
    vs `v1.0`)** PP / **`76.38 tok/s` (`+89.2%`)** TG at 509K, and **`817.19–824.80 tok/s`
    (`20.35–20.54 min`, `4.47×–4.51×` vs `v1.0`)** PP / **`48.18 tok/s` (`+64.5%`)** TG at 1M.

## [1.3.0] - 2026-12-10

### Added

- **Zero-Mask Implicit Causal FlashAttention** (`ggml/src/ggml-cuda/fattn-common.cuh`,
  `ggml/src/ggml-cuda/fattn-mma-f16.cuh`, `ggml/src/ggml-cuda/fattn-new-mma.cu`,
  `ggml/src/ggml-cuda/fattn.cu`, `ggml/src/ggml.c`, `src/llama-context.h`,
  `src/llama-build-context.cpp`, `src/llama.cpp`):
  - Encodes single-sequence causal masks as a compact `I32 [1, pad(n_tokens)]` per-query
    `valid_end` vector populated in `O(n_tokens log n_kv)` with native MMA register masking,
    on-demand non-MMA materialization, and CPU fallback (`ESE_DISABLE_IMPLICIT_CAUSAL_MASK=1`
    opt-out). Cuts `Gemma-4-26B` `120K` `CUDA_Host` compute buffer **`135.01 -> 7.01 MiB`
    (`-94.8%`)** with bit-identical output and **`837.25 -> 851.22 tok/s`** prefill.
- **Zero-Dense-Mask & Query-Chunked Inplace QSA (`Qwen4-35B`)**
  (`src/graphs/build_qwen4exp.cpp`, `src/llama-qwen4exp-ops.h`, `src/llama-qwen4exp-ops.cpp`,
  `ggml/src/ggml-cuda/indexer_topk.cu`, `ggml/src/ggml-cuda/fattn-mma-kv.cuh`,
  `ggml/src/ggml-cuda/fattn-new-mma.cu`, `ggml/src/ggml.c`, `src/llama.cpp`):
  - Eliminates dense `causal_mask`, `mask_transposed`, and `sparse_mask` buffers, adds
    `k_visible_topk_to_index` + native sparse `Q4_0`/`Q8_0` `D=256` `cp.async` gather, and
    introduces `qwen4exp_build_qsa_top_blocks_compact` to cap compute VRAM at **`521.5 MiB`**
    (250K–509K) and **`700.0 MiB`** at 1M with full `-ub 512`.
  - Accelerates `Qwen4-35B` prefill on a single 10 GB RTX 3080 across the full ladder:
    **`+6.7%`** at `60K` (`988.3 tok/s`), **`+12.7%`** at `120K` (`951.2 tok/s`),
    **`+21.7%`** at `250K` (`864.9 tok/s`), **`1.79×`** at `509K` (`728.3 tok/s`, `11.6 min`),
    and **`2.59×`** at `1M` (`473.7 tok/s`, `35.4 min` vs `91.8 min`, plus **`+11.9%`** decode
    `26.16 -> 29.28 tok/s`), all with 100% NIAH recall.

### Changed

- **Expert Cache Lookahead, `io_uring` & Exact Launcher Sizing**
  (`ggml/src/ggml-cuda/expert-cache-gpu.cu`, `src/llama-flash-kv-io.cpp`, `tools/ese.py`,
  `tests/test_ese_launcher.py`):
  - Tuned default lookahead cap `get_lookahead_max_pf` from `2` to `1` (`+1.3%` on `Qwen4-35B`
    at `111.03 tok/s`, `+6.7%` on `Gemma-4-26B` at `109.12 tok/s` vs `max_pf=2`).
  - Enabled `IORING_SETUP_COOP_TASKRUN | IORING_SETUP_TASKRUN_FLAG` in FlashKV `io_uring`
    with automatic fallback on kernels `< 5.19`.
  - Replaced the `total_bytes // 4` non-expert weight heuristic in `tools/ese.py` with exact
    GGUF non-expert tensor byte summation (`ModelInfo.non_expert_bytes`).

## [1.2.0] - 2026-12-10

### Added

- **Zero-Copy `cuMemMap` CUDA VMM Expert Cache** (`ggml/include/ggml-cuda.h`,
  `ggml/src/ggml-cuda.cu`, `ggml/src/ggml-cuda/expert-cache-gpu.cu`, `src/llama-context.h`,
  `src/llama.cpp`):
  - Added `ggml_cuda_vmm_slab` (`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap` /
    `cuMemUnmap`) for in-place 2 MiB granule expert cache resizing without D2D copies or
    `max_layer_base_bytes` headroom (`5,187 -> 5,441` slots in **`26.8 ms`**, `96.8%` hit rate on
    `Qwen4-35B` `4K`).
- **Batched Sparse FlashKV Verification (`n_tokens <= 8`)**
  (`ggml/src/ggml-cuda/flash-kv-sparse.cu`, `src/llama-build-context.cpp`, `src/llama.cpp`):
  - Extended `flash_kv_sparse_decode_commit_row_kernel` (`n_commit_rows`), `use_sparse_decode`,
    and causal `inp_KQ_mask_flash_kv_sparse` updates so speculative verification batches compose
    with Phase 6B Sparse FlashKV (`92.80 tok/s`, `79.2%` token acceptance at `60K` `Qwen4-35B`).
- **`llama-server` `system_tokens` FlashKV Prefix Cache & Studio Sweeper v2**
  (`examples/server/server-context.cpp`, `studio/src-tauri/src/sweep.rs`,
  `studio/src-tauri/src/telemetry.rs`):
  - Enabled FlashKV prefix save/restore when `--system-prompt` is active, and added
    `flash_kv_modes` / `speculative_modes` to Studio's `SweepPlan` and `run_trial`.

## [1.1.0] - 2026-12-10

### Added

- **Dynamic Per-Layer Expert Cache Slot Rebalancing** (`ggml/include/ggml-gpu-expert-cache.h`,
  `ggml/src/ggml-cuda/expert-cache-gpu.cu`, `src/llama.cpp`):
  - Added `ggml_backend_cuda_gpu_expert_cache_get_layer_pressure` and D'Hondt-weighted allocation
    in `llama_gpu_expert_cache_reclaim_for_decode` (50% fair base + 50% weighted by misses and
    prefill tail), shifting `Qwen4-35B` `120K` slots to `[122–149/layer]`.
- **FlashKV Paged Prefix Cache in `llama-cli`** (`examples/main/main.cpp`):
  - Wired `llama_flash_kv_init`, `llama_flash_kv_restore_prefix`, and `llama_flash_kv_save_seq`
    into `llama-cli`'s `session_tokens` path (`30,288 / 30,293` tokens restored on `Gemma-4-26B`
    `30K`, reducing prompt eval from `27,044 ms` to `220.69 ms`).

### Changed

- **Expert Cache Hit-Rate & Resize Optimizations** (`ggml/src/ggml-cuda/expert-cache-gpu.cu`):
  - Added periodic SLRU Hot-tier aging/demotion (`(step & 63u) == 0u`), consumed lookahead
    prefetch promotion (`d_slot_hits[sl] += 1u`), and full `0–255` LFU frequency buckets,
    lifting `Qwen4-35B` `120K` expert hit rate from `92.8%` to **`96.1%`** (`106.27 tok/s`) and
    `Gemma-4-26B` `120K` zero-stall hit to **`96.8%`** (`845.27 tok/s` PP).
  - Replaced D2H/H2D shrink round-trip in `resize_layer` with `gpu_expert_invalidate_dropped_slots_kernel`.
- **FlashKV Phase 6B & `io_uring` Optimizations** (`ggml/src/ggml-cuda/flash-kv-sparse.cu`,
  `src/llama.cpp`, `src/llama-context.h`, `src/llama-build-context.cpp`, `src/llama-flash-kv-io.h`,
  `src/llama-flash-kv.h`):
  - Switched `d_scores` to `FP16` (`2×` lower VRAM and R+W bandwidth), skipped redundant
    `inp_KQ_mask_flash_kv_sparse` H2D uploads during steady-state decode, and raised `io_uring`
    defaults (`queue_depth = 64`, `max_coalesce_bytes = 1 MiB`).
- **Long-Context Speculative `ngram_mod` Scaling** (`common/speculative.cpp`):
  - Scaled hash table capacity (`8M` at `>128K`, `16M` at `>512K`), raised `f_thold` (`0.25 -> 0.50`),
    and lowered incremental indexing stride (`32 -> 8`).

## [1.0.0] - 2026-12-10

### Added

- **Technical Paper & Reproducible Evaluation Suite** (`docs/paper/ese_paper.md`,
  `docs/paper/scripts/`, `docs/paper/results/`):
  - Strictly matched `f16` KV multi-system benchmarks (`ESE` vs. Stock `ik_llama.cpp` `acb18b1da8`
    vs. Mainline `llama.cpp` `b12973`) on a single 10 GB RTX 3080 across `4K`, `60K`, and `120K`
    (`-n 64` and `-n 256` with 3-run medians and `[min, max]` spreads): up to **4.48×** faster than
    Mainline `llama.cpp` and **4.13×** faster than Stock `ik_llama.cpp` on `Gemma-4-26B`, and up to
    **2.59×** faster than Mainline `llama.cpp` on `Qwen4-35B-A3B` (completing `120K` in `2.4 min`
    where Mainline stalls and Stock `ik_llama.cpp` OOMs/fails).
  - Long-context quality suite beyond NIAH on `Qwen4-35B-A3B`: **Holdout Perplexity**
    (`1.9415` Dense `f16` vs. `1.9443` Phase 6B Sparse `q4_0`, `<0.15%` delta), **32K RULER**
    (`4/4` tasks, `7/7` items = **100%** across `MK-NIAH`, `MQ-NIAH`, `VT-4hop`, `AGG-Freq`), and
    **32K LongBench-style deterministic suite** (`3/3` = **100%**).
  - Isolated `120K` `Qwen4-35B-A3B` caching ablation (`LRU` -> `SLRU` -> `LFU-SLRU` ->
    `+Shared-FFN` -> `+Mempool Reclaim`) reaching **`90.5%`** expert cache hit rate and
    **`-37.5%`** evictions (`1,986 -> 1,242`).

### Changed

- Bumped ESE CLI (`tools/ese.py`), ESE Studio (`studio/`), installers (`docs/install.md`,
  `studio/README.md`), and benchmark documentation (`README.md`, `docs/ESE_BENCHMARKS.md`) to
  `v1.0.0`.

## [0.9.0] - 2026-12-10

### Added

- **Post-Prefill Idle VRAM Reclamation & Stream-Ordered Mempool Live Resize**
  (`ggml/include/ggml-alloc.h`, `ggml/include/ggml-backend.h`, `ggml/include/ggml-cuda.{h,cu}`,
  `ggml/src/ggml-alloc.c`, `ggml/src/ggml-backend.cpp`,
  `ggml/src/ggml-cuda/expert-cache-gpu.{cu,cuh}`, `src/llama-context.h`, `src/llama.cpp`):
  - Releases idle prefill compute buffers (`ggml_backend_sched_release_compute_buffers`),
    trims the CUDA scratch pool (`ggml_backend_cuda_trim_pool`), and reclaims idle FlashKV
    dense staging buffers during Phase 6B sparse decode (`llama_flash_kv_reclaim_staging`),
    expanding per-layer GPU expert caches in-place via rolling `cudaMallocAsync`/D2D copies
    (`+379 MiB` to `+2,341 MiB` VRAM, 0 PCIe bytes, `40–134 ms`).
  - Automatically shrinks slabs and restores FlashKV staging on subsequent multi-token
    turns (`n_tokens > GGML_GPU_EXPERT_MAX_BATCH`) while keeping expanded caches active
    across speculative verification batches (`ESE_EXPERT_GPU_NO_RECLAIM=1` disables).
- **LFU-SLRU Eviction, Universal Shared-FFN Overlap & Race-Free Decode Resolve**
  (`ggml/src/ggml-cuda/expert-cache-gpu.cu`, `src/llama-build-context.cpp`):
  - Adds decaying per-expert access frequency tie-breaking (`d_expert_freq`, softly seeded
    from prefill histograms) to SLRU eviction (`ESE_EXPERT_GPU_CACHE_NO_LFU=1` disables).
  - Overlaps Shared Expert FFN execution concurrently with 8-CTA forked UVA miss gathers
    inside a single CUDA Graph (`ESE_EXPERT_GPU_CACHE_NO_SHARED_OVERLAP=1` disables), and
    executes `gpu_expert_resolve_kernel` inline on `compute_stream` immediately after
    `route_ready_node` to prevent `ggml_gallocr` aliasing of routing IDs.
- **Opt-In Cross-Layer Speculative Lookahead Prefetch**
  (`src/graphs/build_qwen4exp.cpp`, `src/graphs/build_gemma4.cpp`):
  - Pre-attention `GGML_GPU_EXPERT_STEP_PREFETCH_LOOKAHEAD` (`ESE_EXPERT_GPU_LOOKAHEAD=1`
    or `probe`) prefetches predicted misses into Probation slots without evicting Hot slots
    (lifting `Gemma-4-26B` 120K decode to **82.05 tok/s** and **`94.7%`** zero-stall hit rate).
- **Full Documentation Audit & CI Badge Fix**
  - Updated all primary guides under `docs/` and fixed the broken CI badge in `README.md`.

### Verified

- **32K RULER Quality Suite (`Qwen4-35B-A3B`)**: **100.0% (`4/4` tasks, `7/7` items)** across
  `MK-NIAH`, `MQ-NIAH`, `VT-4hop`, and `AGG-Freq` on Dense `f16`, Dense `q4_0`, ESE FlashKV
  Phase 6B Sparse `f16` (**90.1 tok/s** TG), and Phase 6B Sparse `q4_0` (**84.3 tok/s** TG).
- **Single 10 GB RTX 3080 (`4K → 1M`)**: `Qwen4-35B-A3B` reaches **94.74 tok/s TG** at 120K
  (`-n 256`, `f16` KV), **64.06 tok/s TG** at 250K (`f16` KV), **44.53 tok/s TG** at 509K
  (`4,141` expanded slots, `83.1%` hit), and **26.16 tok/s TG / 182.88 tok/s PP** at **1M
  (1,007,088 tokens)** (`2,710` expanded slots, `105,467×` FlashKV reduction, **100% NIAH PASS**).

## [0.8.0] - 2026-12-10

### Added

- **GPU-Streamed Double-Buffered Chunked MoE Prefill & Instant Decode Handoff**
  (`ggml/include/ggml-gpu-expert-cache.h`, `ggml/src/ggml-cuda/expert-cache-gpu.{cu,cuh}`,
  `ggml/src/ggml-cuda.cu`, `src/llama-build-context.cpp`, `src/llama.cpp`,
  `tests/test-gpu-expert-cache.cpp`):
  - Reuses the already-allocated per-layer GPU expert cache VRAM slab during prefill
    with zero extra weight VRAM: Top-`R` frequency-pinned resident experts (promoted once
    from ubatch 0's histogram) plus two ping-pong `cudaMemcpyAsync` streaming buffers
    (`B = 12` when `n_slots >= 96`, `B = 8` when `>= 32`) with coalesced contiguous H2D
    transfers and cross-layer lookahead prefetch across Attention/DeltaNet/Shared FFN.
  - Sparse-indexed fused SiLU/GELU activation (`gpu_expert_fused_mul_unary_indexed_kernel`)
    supporting both 2-component (`up_gate + down`) and 3-component (`up + gate + down`)
    MoE layouts with sorted `ids_dst` reuse (`max_abs_diff = 0.0` vs CPU reference).
  - Instant `< 1 µs` zero-copy decode handoff (`ggml_cuda_gpu_expert_prepare_decode_handoff`,
    executed outside CUDA Graph capture) adopting all `n_slots` resident VRAM experts into
    SLRU Hot/Probation tiers so decode starts warm on token 0.
  - Multi-token GPU-resident expert decode (`n_tokens = 1..16`, strided `ids_row_stride_elems`
    support, CUDA Graph capture/replay for `n_tokens = 1..8`), enabling `ngram-mod`
    speculative decoding at **225.15 tok/s** on a single 10 GB RTX 3080.
- **ESE FlashKV Phase 6B — Q8 Sparse Descriptors & 64-SM Multi-Block Top-K**
  (`ggml/src/ggml-cuda/flash-kv-sparse.cu`, `tests/test-flash-kv-stream.cpp`):
  - Replaces FP16 min/max page descriptors with per-64-dim `int8_t` mid/span + `half2`
    scale descriptors + exact FP32 open-page accumulators, cutting 1M descriptor VRAM
    by **-48.4%** (`1,280 → 660.7 MiB` on `Qwen4-35B`).
  - Vectorized 128-bit `int4` `__ldcs` + `ggml_cuda_dp4a` half-warp scoring and 5-kernel
    64-SM multi-block histogram Top-K resolve (`>= 2,048` pages), cutting isolated 1M
    Top-K resolve from `1,234.1 → 25.1 µs/layer` (**49.1× faster**) and total 1M sparse
    overhead from `1,773.4 → 328.2 µs/layer` (**5.40× faster**).
- **Native Zero-Scratch `Q4_0`/`Q8_0` FlashAttention Prefill & All-`-inf` Mask-Tile Skipping**
  (`ggml/src/ggml-cuda/fattn-mma-f16.{cuh,cu}`, `fattn-mma-f16-instance-ncols1_*.cu`,
  `src/llama.cpp`):
  - Instantiates `ncols=64` native `cp.async` quantized-KV FlashAttention for
    `D ∈ {128, 256}` × `{Q8_0, Q4_0}` (`ggml_nrows(K) >= 8192` on Ampere+), reclaiming
    `1,024 MiB` at 509K and `2,048 MiB` at 1M (`647 → 2,120` GPU-resident expert slots at
    1M, **3.28×** more) with 32/32 bit-exact parity.
  - Adds hardware `BAR.SYNC.AND` (`__syncthreads_and`) interior all-`-inf` mask-tile
    skipping (`flash_attn_ext_f16_next_active_tile`), skipping empty sparse-attention tiles
    before issuing `cp.async` K/V loads.
- **Long-Context CUDA Pool & QSA Optimizations**
  (`ggml/src/ggml-cuda/argsort.cu`, `ggml/src/ggml-cuda/sumrows.cu`, `src/llama.cpp`):
  - Row-chunks batched CUB `argsort` calls (`> 4M` elements) into `~64 MiB` peak pool
    slices (**16× lower** peak pool VRAM at 509K–1M) with 64-bit indexing.
  - Adds a 256-row/block `float4` small-`ncols` kernel (`k_sum_rows_small_f32`) for
    `ncols <= 16` (`>25×` faster QSA head reduction).
  - Switches GPU-resident expert cache budgeting to an additive safety floor + dynamic
    pool headroom formula (`max(expert_vram_reserve_bytes, 512/384 MiB) + 128–256 MiB`).
- **Auto-Wired Launcher & Studio GPU Expert Cache Controls**
  (`tools/ese.py`, `studio/src/flash-kv.ts`, `studio/src/App.tsx`,
  `tests/test_ese_launcher.py`, `studio/tests/flash-kv.test.mjs`):
  - Auto-wires full usable per-device VRAM headroom into `--expert-vram-cache-mib` for
    `hybrid` MoE launches (preserving KV headroom at short contexts and auto-selecting
    `-b 512 -ub 256` at `>= 512K` on `<= 12 GiB` GPUs), and exposes `Auto / Custom / Off`
    Expert VRAM Cache controls in ESE Studio.

### Changed

- **Single 10 GB RTX 3080 (`Qwen4-35B-A3B`) 4K → 1M benchmarks**: reaches
  **123.09 tok/s** at 4K (`+6.4%` vs v0.7.0 — **102.9% of 3-GPU 26 GB All-VRAM**),
  **98.38 tok/s TG / 992.48 tok/s PP** (`59.8 s`) at 60K (`f16`; **104.42 TG / 1,426.17 PP**
  at `q4_0, -ub 1024`), **89.89 tok/s TG / 867.20 tok/s PP** (`136.8 s`) at 120K (`f16`,
  **2.42×** stock TG), **65.61 tok/s TG / 659.05 tok/s PP** (`6.4 min`) at 250K (`q4_0`),
  **56.00 tok/s TG / 422.20 tok/s PP** (`20.1 min`) at 509K (`q4_0`, **+40.6%** TG vs v0.7.0,
  **2.02×** stock), and **32.34 tok/s TG / 180.53 tok/s PP** (`93.0 min`) at **1M
  (`1,007,088` tokens)** (`+43.2%` TG, `-36.1 min` TTFT vs v0.7.0) with **100% NIAH recall**
  across 60K → 1M. On **`Gemma-4-26B-A4B IQ4_XS`**, reaches **111.50 tok/s** at 4K
  (`+18.6%`) and **85.51 tok/s TG / 872.03 tok/s PP** at 120K (`+26.1%` TG, **NIAH PASS**);
  **`Gemma-4-26B Q8_0`** (`26.4 GiB`) streams prefill at **646.94 tok/s** (`21.24 GB/s`
  sustained, `1.63×` CPU MoE).
- **Refreshed `README.md`** and release metadata for `v0.8.0`.

## [0.7.0] - 2026-12-09

### Added

- **GPU-Resident Zero-Sync MoE Expert Streaming ("Phase 6 for Experts")**
  (`ggml/include/ggml-gpu-expert-cache.h`, `ggml/src/ggml-cuda/expert-cache-gpu.{cu,cuh}`,
  `ggml/src/ggml-cuda.cu`, `src/llama-context.h`, `src/llama-build-context.{h,cpp}`,
  `src/graphs/build_gemma4.cpp`, `src/llama.cpp`):
  - Moves MoE expert VRAM caching (`-cmoe --expert-vram-cache-mib N`) completely onto
    the GPU inside CUDA Graphs (`1` decode CUDA Graph per GPU, `fused_mmad=1`),
    eliminating per-layer CPU syncs, host `cudaMemcpyAsync` loops, and per-token CUDA
    Graph recaptures across all MoE architectures wired through `llm_build_moe_ffn`.
  - 1-warp (`32`-thread) zero-`__syncthreads()` `gpu_expert_resolve_kernel` with
    routed-ID deduplication, active-step hit protection, and scan-resistant 2-tier
    Hot/Probation **SLRU** eviction (`ESE_EXPERT_GPU_CACHE_POLICY=slru|lru`, default
    `slru`).
  - Fixed-grid (`64×256`) 128-bit vectorized `__ldcs` UVA miss-gather kernel
    (`gpu_expert_gather_misses_uva_kernel`) reaching `23.39–23.45 GB/s` sustained
    (99.8–100% of `cudaMemcpyAsync` peak) with `~1 µs` early exit on all-hit layers
    and OS page-aligned host span coalescing + RAM headroom checks.
  - Captured multi-stream CUDA Graph Fork/Join overlap (`GGML_CUDA_GPU_EXPERT_STREAM`)
    overlapping PCIe UVA miss gathering with parallel Dense FFN execution in
    `build_gemma4.cpp`, plus automatic VRAM mirroring of tiny host-overridden
    `ffn_down_exps.scale` tensors.
  - **Single 10 GB RTX 3080 (`Qwen4-35B-A3B`) 4K → 1M benchmarks**: reaches
    **115.68 tok/s** at 4K (+79.0% vs v0.6.0 — **96.7% of 3-GPU 26 GB All-VRAM**),
    **80.62 tok/s** at 60K (+61.9% vs v0.6.0, +99.6% vs stock `ik_llama.cpp`),
    **74.52 tok/s** at 120K (+57.9% vs v0.6.0, +100.9% vs stock at matched `-n 64`;
    **87.85 tok/s** in a longer `-n 256` steady-state run, +86.2% vs v0.6.0's
    `-n 64` baseline), **57.35 tok/s** at 250K (+39.2%), **39.82 tok/s** at
    509K (+17.7% vs v0.6.0, +43.5% vs stock), and **22.59 tok/s** at full **1M
    (`1,007,088` tokens)** (+12.3% vs v0.6.0), with **100% NIAH recall** across
    the 60K → 1M needle tests. On **`Gemma-4-26B-A4B IQ4_XS`**, reaches
    **94.02 tok/s** at 4K and **67.82 tok/s** at 120K (`820.8 tok/s` PP, 100%
    NIAH recall).
  - Added CUDA unit/integration test suite `tests/test-gpu-expert-cache.cpp` covering
    `F16`/`Q4_0`, `LRU`/`SLRU`, duplicate IDs, heavy evictions, CUDA Graph replay
    (`max_abs_diff = 0.0`), 2-component (`up_gate + down`) layout, SLRU scan
    resistance, and `reset()`.

### Changed

- **Exact FlashAttention KV-Dequant Pool Reserve (`src/llama.cpp`)**: Auto-capping
  the GPU-resident expert cache now reserves exact `K_f16 + V_f16` FlashAttention
  prefill dequantization scratch in `ggml_cuda_pool` when `type_k != F16` or
  `type_v != F16`, preventing mid-prefill CUDA pool allocation rejections at 509K and
  1M contexts while keeping GPU-resident experts active.
- **Refreshed `README.md`** with the complete v0.7.0 single-10GB-GPU 4K → 1M
  GPU-resident Experts + FlashKV benchmark ladder.

## [0.6.0] - 2026-12-09

### Added

- **ESE FlashKV Phase 6 — GPU-Resident Per-Layer Sparse KV Page Cache**
  (`ggml/src/ggml-cuda/flash-kv-sparse.{cu,cuh}`, `ggml/src/ggml-cuda.cu`,
  `src/llama-build-context.cpp`, `src/llama.cpp`, `src/graphs/build_qwen4exp.cpp`):
  - Moves the entire `--flash-kv-stream --flash-kv-sparse` decode path onto the GPU
    inside CUDA Graphs (`1 cached graph, 1 executable` per GPU) with zero per-layer CPU
    synchronization, zero host callbacks, and zero per-span `cudaMemcpyAsync` loops.
  - Zero-spill compile-time templated `GQA ∈ {1, 2, 4, 6, 8, 12, 16}` vectorized
    128-bit `uint4` Quest scoring across 32 page tiles (`181.6 → 19.2 µs/layer` median)
    and register-resident sharpness-weighted Top-K + span-normalized peak-protected
    sticky hysteresis + 256-thread parallel True-LRU over an oversized `2×` VRAM pool
    (`68.3 → 27.3 µs/layer` median).
  - Final-prefill VRAM→VRAM (D2D) warm cache seeding (`~275 µs` vs `~168 ms` cold PCIe
    load), vectorized 128-bit zero-copy UVA direct miss gather (`99.5–99.9%` hit rate,
    up to `101,421×` effective PCIe reduction), and 1-row UVA writeback with post-FA
    page-boundary rotation.
  - Native `qwen4exp` QSA integration enabling full CUDA Graph replay during sparse
    decode (`2.16×` faster at 60K and `4.03×` faster at 250K vs All-VRAM).
  - **1M context on a single 10 GB RTX 3080**: runs `Qwen4-35B-A3B` across
    `1,007,088` real prompt tokens (`-c 1048576`, `q4_0` KV) at **20.11 tok/s** with
    100% NIAH recall (`1,942 MiB` KV VRAM, 99.5% hit rate, zero host swap), where
    upstream `ik_llama.cpp` OOMs at 250K (`f16`) and 1M (`q4_0`).
  - **Multi-GPU long-context speedups vs All-VRAM and `-nkvo`**: `Gemma-4-26B` reaches
    **108.25 tok/s** at 60K (+32.7% vs ESE All-VRAM, **773×** vs stock `-nkvo`),
    **96.27 tok/s** at 120K (+65.1% vs All-VRAM), and **87.94 tok/s** at 200K where
    All-VRAM OOMs; `Qwen3.8-27B` reaches **24.51 tok/s** at 120K in full `f16` where
    All-VRAM `f16` OOMs (+49.7% vs stock `q4_0` All-VRAM).
  - Added 5 Phase 6 CUDA integration tests in `tests/test-flash-kv-stream.cpp` covering
    Ampere (`sm_86`) and Turing (`sm_75`), `F16`/`Q4_0`, `GQA=4/6/8`, `D=512`, D2D warm
    seeding, two-needle topic switching, page rotations, invalidation recovery, and
    bit-exact host KV parity.

### Changed

- **Single-Layer GPU Sparse Streaming & Mask Upload Optimization** (`src/llama.cpp`,
  `src/llama-build-context.cpp`):
  - Streams lone global attention layers on multi-GPU splits when `--flash-kv-sparse`
    is active (streaming 5/5 Gemma-4 global layers and eliminating dense full-context
    `KQ_mask` P2P transfers, +15–23 tok/s at 60K–200K).
  - Updates only row 0 (`8 KiB`) of `inp_KQ_mask_flash_kv_sparse` on steady-state
    single-token decode steps.
- **Refreshed `README.md`** with v0.6.0 FlashKV + Expert Streaming overview and
  verified single-GPU 1M and multi-GPU long-context head-to-head benchmarks.

### Fixed

- Fixed a pre-existing `--swa-compress` assertion crash on compacted sliding-window
  V-caches (`kv.rows(il)` vs `kv.size` in `src/llama-build-context.cpp`), cutting
  Gemma-4 KV VRAM by 7.5× (`7,040 → 940 MiB` at 32K).

## [0.5.0] - 2026-12-08

### Added

- **ESE FlashKV Phase 5A — NVMe-Backed Live KV Streaming** (`--flash-kv-host-mib`,
  launcher `--flash-kv-host SIZE`):
  - Single-owner `io_uring O_DIRECT NOCOW` NVMe swap ring (`src/llama-flash-kv-nvme-stream.*`)
    with 2- or 3-slot CUDA-pinned 4 KiB-aligned host ring, exact sub-4 KiB sector
    preservation, SWA-windowed NVMe reads, defrag/prefix-cache interop, and automatic
    swap-file cleanup.
  - On single RTX 3080 10 GB (`Gemma-4-26B`, 32K `f16` KV = `7,040 MiB`, 10.9K prompt):
    cuts KV VRAM **13.75×** (`512 MiB`) and host RAM **9.17×** (`768 MiB` all-NVMe)
    with **100% bit-exact** parity against RAM-only streaming.
- **ESE FlashKV Phase 5B — Opt-In Sparse Top-K Page Streaming** (`--flash-kv-sparse`,
  `--flash-kv-top-k-pages N`):
  - Variance-damped Quest-style per-page K min/max descriptor index (`16 tok/page`,
    `src/llama-flash-kv-sparse.*`) with runtime-dispatched AVX2+FMA+F16C scoring
    (42.7× faster descriptor updates than scalar; portable scalar fallback) and
    sharpness-ordered round-robin per-head Top-R page union.
  - Achieves **100% 23.3K NIAH recall** on `Qwen3.8-27B` with **11.37×** PCIe reduction
    and **5.78× faster decode** (`1.31 → 7.57 tok/s`), and **100% 21.8K NIAH recall** on
    `Gemma-4-26B` (`D=512`, **10.67×** PCIe reduction on global layers).
- **Launcher Auto-Planning & ESE Studio FlashKV UI** (`tools/ese.py`,
  `studio/src/flash-kv.ts`, `studio/src/App.tsx`):
  - Automatic `--flash-kv-vram-mib` / `--flash-kv-host-mib` overflow planning in `ese`
    plus full Settings UI controls and live CLI flag preview in ESE Studio.
- **Internal TurboKV × FlashKV Live Streaming Synergy** (`tests/test-flash-kv-stream.cpp`,
  CLI-gated):
  - Verified bit-exact live RAM and NVMe streaming for `turbo4_0`, `turbo3_tcq`, and
    `D=256` `turbo4_0` KV caches (3.88×–4.92× lower PCIe/RAM/NVMe traffic than F16).

### Changed

- **Chunked CUDA Gated DeltaNet (`ggml/src/ggml-cuda/delta-net-chunk.cu`) — +23% Speedup**:
  - Fused the 3-kernel + 2-buffer triangular solve into a single in-place shared-memory
    `invert_unit_lower_tri_cuda<64>`, added warp-parallel `cumsum`, and eliminated two
    redundant DRAM clamping round-trips in `compute_wu_cuda` (`16.59 → 13.50 ms` at
    `T=4096`; remains opt-in via `GDN_CHUNK=1` since FP32 tiled stays 3.5× faster on
    consumer Ampere).
- **Internal TurboKV CUDA Backend (`ggml/src/ggml-cuda/turbo-kv.cu`, CLI-gated) — 82–91% of F16 End-to-End Decode**:
  - End-to-end `test-turbo-kv-quality` decode throughput improved from ~18–20% to
    82–91% of F16 across Turing and Ampere (isolated kernels 18.5×–104.3× faster via
    coalesced transposed rotation tables, 7-step `O(D log D)` shared-memory FWHT,
    128-thread parallel block quantization, ping-pong Viterbi DP, 4-block tiled FP16
    dequantization, and FlashDecoding Split-K direct Flash Attention for
    `D = 128, 256, 384, 512`; bit-exact `memcmp == 0` encode parity and `< 2.1e-6`
    attention parity). Remains gated off in the CLI pending per-model VBR quality budgets.

## [0.4.0] - 2026-12-08

### Added

- **ESE FlashKV — 3-Tier NVMe/RAM Paged KV Prefix Cache** (`--flash-kv-dir`,
  `--flash-kv-ram-mib`, `--flash-kv-disk-mib`, `--flash-kv-page-tokens`,
  `--flash-kv-queue-depth`, `--flash-kv-no-persist`, `--flash-kv-no-direct`):
  - Raw Linux `io_uring` NVMe engine (`src/llama-flash-kv-io.*`, zero `liburing`
    dependency) with `O_DIRECT`, btrfs `FS_NOCOW_FL`, registered fixed files and
    buffers, 256 KiB coalescing, CUDA-pinned 4 KiB staging, and portable
    multi-threaded `pread`/`pwrite` fallback.
  - Content-addressed 128-bit Merkle prefix store (`src/llama-flash-kv.*`) with
    runtime-dispatched SSE4.2 64-bit CRC32C verification, `MADV_HUGEPAGE` warm
    RAM tier, 3-stage overlapped restore (`NVMe io_uring || CPU strip repack ||
    per-GPU async H2D`), hybrid DeltaNet/recurrent state sidecars, and
    persistent `flashkv.index` manifest across server restarts.
  - Bit-exact end-to-end restore speedups at ~6K prompt tokens: `Gemma-4-26B`
    cold NVMe `216.8 ms` (`1,680 MiB/s` = 95% NVMe peak, `8.7×` faster than
    cold prefill), `Qwen3.8-27B` hybrid DeltaNet `129.6 ms` RAM / `227.1 ms`
    cold NVMe (`37.8×` faster; legacy `--cache-ram` missed 100%), `Qwen4-35B`
    hybrid+QSA+PLE `45.1 ms` RAM / `105.2 ms` cold NVMe (`49.4×` faster).
- **ESE FlashKV — Live Layer-Pipelined CUDA KV Streaming**
  (`--flash-kv-vram-mib N`, `--flash-kv-stream`):
  - Keeps authoritative full KV in CUDA-pinned host RAM and overlaps dedicated
    `copy_stream` lookahead H2D + minimal delta D2H against `compute_stream`
    native CUDA FlashAttention through 1- or 2-slot per-GPU VRAM staging
    aliases with zero CPU synchronization (`ggml-flash-kv-stream.h`,
    `ggml-cuda.cu`, `src/llama.cpp`, `src/llama-build-context.cpp`).
  - Hardware PCIe-speed-aware placement auto-probes per-GPU pinned H2D GB/s at
    init to keep slow-PCIe GPUs resident first and stream overflow layers from
    fastest-PCIe GPUs first, with automatic single-slot staging on fast buses
    when hybrid/sparse compute gaps cover H2D latency.
  - SWA-windowed H2D skips masked-out leading rows on sliding-window layers
    (zeroed on GPU `copy_stream`), cutting PCIe H2D traffic by 5×–10× while
    preserving 100% bit-exact FlashAttention parity.
  - Real-model 32K context results (~10.9K prompt, bit-exact vs VRAM resident):
    - Single RTX 3080 10 GB (`Gemma-4-26B` 32K `f16` KV, `7,040 MiB` OOM in
      VRAM): **13.75× KV VRAM reduction** (`7,040 → 512 MiB`), `988.3 tok/s` PP,
      `19.92 tok/s` TG (`2.73×` faster than `-nkvo`).
    - 3-GPU `Qwen3.8-27B` (32K `f16` KV): `--flash-kv-vram-mib 1600` saves
      `640 MiB` VRAM at `659.2 tok/s` PP (99.5% of all-VRAM) and `24.96 tok/s`
      TG (92.4% of all-VRAM, `11.1×` faster than `-nkvo`).
    - 3-GPU `Gemma-4-26B` (32K `f16` KV): `--flash-kv-vram-mib 5200` saves
      `2,048 MiB` VRAM at `3,786.9 tok/s` PP and `33.74 tok/s` TG (`52.7×`
      faster than `-nkvo`); `--flash-kv-stream` shrinks KV VRAM `4.58×`
      (`7,040 → 1,536 MiB`) at `4.55×` PP / `5.83×` TG over `-nkvo`.
    - 3-GPU `Qwen4-35B-A3B` (32K `q4_0` KV): `--flash-kv-stream` achieves
      bit-exact `28.10 tok/s` TG (`3.41×` faster than `-nkvo`).
    - Combined `--flash-kv-dir` + `--flash-kv-vram-mib 256` on `Qwen3.8-27B`
      streams all 16 attention layers (`2.20×` less KV VRAM) with `149.5×` warm
      RAM (`123.5 ms`) and `66.5×` cold NVMe (`277.6 ms`) bit-exact restores.
- Add CTest coverage (`test-flash-kv-io`, `test-flash-kv`,
  `test-flash-kv-stream`) and register all FlashKV value flags in
  `tools/ese.py`.

## [0.3.2] - 2026-12-08

### Performance

- Extend universal engine speedups across dense, MoE, quantized-KV, ternary
  `PQ2_0`, speculative MTP, and expert streaming paths, outperforming upstream
  stock `ik_llama.cpp` (`acb18b1da8`) on every benchmarked workload on a
  heterogeneous 3-GPU Turing + Ampere rig:
  - **Qwen4-35B-A3B GSQ IQ3_XXS** (`q4_0` KV, 64K, MTP): `85.62` → `157.09 tok/s`
    (`1.83×`) vs stock default (`79.48` → `170.14 tok/s`, `2.14×` vs stock
    `-dple`), 4K prefill `964.4` → `1,819.1 tok/s` (`1.89×`), 4K decode `86.89`
    → `147.36 tok/s` (`1.70×`) with ~11 GiB less pinned host RAM.
  - **Dense 27B MTP** (`Qwen3.8-27B IQ3_S`): `27.44` → `43.27 tok/s` (`1.58×`)
    short, `27.11` → `50.97 tok/s` (`1.88×`) at 4K context, `+16.0%` 4K prefill.
  - **MoE Concurrent 4-Slot** (`Gemma-4-26B-A4B IQ4_XS`, `-np 4`): `178.25` →
    `251.90 tok/s` (`1.41×`, `+41.3%`).
  - **Ternary `PQ2_0` 27B**: `43.82` → `54.53 tok/s` (`1.24×`, `+19.0%` over
    ESE 0.3.1), 4K decode `45.28` → `53.23 tok/s` (`1.18×`).
  - **MoE Single-Stream** (`Gemma-4-26B-A4B IQ4_XS`): `101.38` → `123.57 tok/s`
    (`1.22×` vs stock, `+14.5%` over ESE 0.3.1) on `q4_0` KV; `+19.7%` on `q8_0`
    KV; `+11.7%` on `f16` KV; `+22.6%` with n-gram speculative decoding.
  - **Hybrid CPU MoE & Expert VRAM Cache**: hybrid 4K prefill `387.0` →
    `581.2 tok/s` (`1.50×` vs stock, `+52.6%` over ESE 0.3.1); expert VRAM
    cache streaming `21.64` → `29.41 tok/s` (`+35.9%` over ESE 0.3.1).
- Enable universal GPU greedy argmax across all model architectures, skipping
  full-vocabulary FP32 logits D2H transfers.
- Add 4-warp packed MoE MMVQ for 1–2 tokens and shared-memory `s_grid` LUT
  caching + single-unpack multi-column loads for `IQ3_*`, `IQ2_*`, and `IQ4_NL`.
- Add native `Q4_0`/`Q8_0` `fattn-vec-f32` decode kernels (`D=256` SWA and
  `D=512`), native `D=512` QKV MMA FlashAttention, and warp-cooperative
  `Q4_0`/`Q8_0` KV cache writes.
- Overhaul ternary `PQ2_0` and Hadamard execution: barrier-free 2-row/warp
  `PQ2_0` MMVQ (39 regs, 0 SMEM), warp-shuffle Hadamard butterfly + fused
  signed-Hadamard to `q8_1_cache`, and GPU `FUSED_UP_GATE` for `PQ2_0`.
- Size MoE `mmq_id` prefill tile width to routed tokens per expert with early
  skip of empty `jt` tiles, and switch fused RMS/add norm kernels to 1-pass
  `float4` register caching.
- Enable CUDA graphs on standalone `MUL_MAT_ID` streaming splits, non-blocking
  active-expert staging, per-component `compute_event` sync, and CPU-side MoE
  reduction.

### Fixed

- Fix double-Hadamard transform bug on `PQ2_0` `down` projections when GPU
  `FUSED_UP_GATE` is active.
- Fix crash when combining `-rtr` with `--expert-vram-cache-mib` in expert
  streaming.

## [0.3.1] - 2026-12-08

### Performance

- Deliver a **2.0×–2.4× decode speedup** and **1.46×–1.56× prefill speedup**
  over ESE 0.3.0 on Qwen4-35B-A3B GSQ IQ3_XXS 64K (with MTP, mmap Engram, and
  vision) on a heterogeneous 3-GPU Turing + Ampere rig:
  - Default split (`q8_0` KV): `short` `73.3` → `158.3 tok/s` (`2.16×`),
    `vision` `80.5` → `179.4 tok/s` (`2.23×`), `btree128` `74.7` → `182.2 tok/s`
    (`2.44×`), `mid1k` `92.5` → `206.7 tok/s` (`2.23×`), `long4k` `81.9` →
    `160.4 tok/s` (`1.96×`, prefill `1,276` → `1,942 tok/s`), `long16k` `57.0` →
    `113.1 tok/s` (`1.98×`, prefill `1,123` → `1,644 tok/s`).
  - Tuned split (`q4_0` KV): `mid1k` `92.9` → `217.6 tok/s` (`2.34×`), `long4k`
    `83.7` → `170.2 tok/s` (prefill `1,328` → `2,077 tok/s`), `long16k` `73.3` →
    `146.8 tok/s` (`2.00×`).
- Overhaul CUDA MMVQ and MoE kernels: multi-token MoE MMVQ batching, single-unpack
  multi-column MMVQ, 4-warps/block small-K packing, barrier-free `Q5_K`/`Q6_K`,
  subwarp `Q8_0` (`[256→N]`), same-expert `W=4` `IQ2`/`IQ3` MoE kernels, register
  sign negation + shared-memory LUT caching, `Q8_1` activation cache, and producer
  fusions (`RMS_NORM`, `HC_POST`, `MUL_SIGMOID`, `SCALE→SILU→MMVQ`).
- Add native `Q8_0` and `Q4_0` KV FlashAttention MMA kernels for speculative
  decode batches (`D=256, ncols2=8, ncols1={2,4}`) and fine-grained Stream-K
  decode slicing.
- Hoist `ROWS_PER_WARP=2` DeltaNet recurrent decode to a single `__syncthreads()`
  and add deferred speculative SSM rank-1 replay overlapped with MTP drafting.
- Add async multi-GPU P2P handoff in `copy_all_inputs`, GPU greedy argmax for
  main and MTP steps, batched D2D prefix-state restore, MTP CUDA graph reuse +
  output reservation cap, `O(1)` PLE rollback/staging, and bounded KV slot scans.

### Fixed

- Fix chunked Gated DeltaNet state layout (`repeat_type`, `src7`, zero-copy `v`)
  and speculative `n_probs` restore.

## [0.3.0] - 2026-12-07

### Added

- Merge upstream `ik_llama.cpp` improvements (`3ed960ed3b`), including Nemotron-H
  / Mamba-2, Raon-1, Gemma 4, fused multi-add/scale CUDA ops, and FlashAttention
  quantized KV decode improvements.
- Enable Qwen4Exp (`qwen4exp`) inference by default in release builds, including
  PLE/Engram (`--ple`), multimodal vision (`--mmproj`), QSA sparse attention,
  and multi-token prediction (`--spec-type mtp`).
- Add `falcon_h1` and `inkling2_loop` model graph support and Studio sweep
  balanced/latency/max-safe-context objective scoring.

### Performance

- Accelerate Qwen4-35B-A3B GSQ IQ3_XXS 64K decode by ~4× (`18.4` → `74.8 tok/s`
  with MTP, `65.1 tok/s` without MTP) and 4.6K prefill by ~2× (`600` → `1,217
  tok/s`) on a heterogeneous 3-GPU Turing + Ampere rig:
  - Rewrite CUDA `delta_net_recurrent_f32` as a coalesced warp-per-row kernel
    with warp-shuffle reductions (~4.7× faster) and fix the `delta_net_tiled_f32`
    prefill→decode state layout mismatch via a coalesced 32×32 shared-memory
    transpose.
  - Wire Qwen4Exp per-step prefix journals directly into `ggml_delta_net` /
    `ggml_ssm_conv`, enable MTP CUDA graph reuse across draft/update steps,
    eliminate duplicate PCIe D2H logits copies, and skip redundant 65.8 MiB/step
    D2D base-state checkpoints on committed-seed MTP verify.
  - Add packed `k_get_rows_dim1_small` for narrow row gathers (QSA block map),
    zero-copy identity-order KV/indexer views, Turing BF16 FP16-Tensor-Core
    routing, and small-batch `k_simple_gemm_T` dispatch.

### Fixed

- Fix DeltaNet prefill→decode `[value, key]` vs `[key, value]` state transpose
  corruption on GPU, improving Qwen4Exp MTP draft acceptance rates.
- Fix upstream merge regressions across `ggml_type` enum IDs, KV cache
  allocation, `default_layer_device` selection, `mtmd` double initialization,
  speculative sequence-scoped checkpoint discard, and no-MTP `n_outputs == 0`
  prompt chunk evaluation.

## [0.2.1] - 2026-10-22

### Improved

- Reuse compatible expert-cache payloads across layer layouts and overlap
  independent RAM-cache reads within their configured limits.
- Improve memory accounting, allocation-failure recovery and server request
  handling so failed work leaves the runtime ready for the next request.
- Refresh the GitHub introduction and add a beginner guide covering model
  discovery, a first local conversation and basic troubleshooting.

### Fixed

- Bundle the Microsoft C++ and OpenMP runtime dependencies needed by Windows
  Studio and its native servers.
- Select the separate Windows CPU runtime when NVIDIA hardware is unavailable.
- Keep DEB/RPM update checks with the package manager instead of offering an
  AppImage replacement.
- Use bounded MSI cabinets so the complete CUDA payload can be packaged.

### Packaging and updates

- Provide separate Linux CPU/CUDA AppImage, DEB and RPM packages, plus Windows
  MSI and setup EXE installers containing both native runtimes.
- Verify AppImage and NSIS updater signatures and installed-update behavior;
  Linux update feeds preserve the installed CPU/CUDA variant.
- Keep synchronous expert loading as the default, with bounded parallel loading
  available through `--expert-load-workers` for advanced configurations.

### Qualification

- Local source checks, scoped correctness/recovery tests, Linux package
  installation, Windows installer/CPU fallback and signed-update checks pass.
- Physical Windows NVIDIA inference and extended context/concurrency checks are
  deferred and remain unqualified. Experimental Qwen admission stays disabled
  in production builds. Windows installers lack Authenticode signatures.

See [the release notes](docs/releases/v0.2.1.md) and
[detailed validation scope](docs/RELEASE_NOTES_V0_2_1.md).

## [0.2.0] - 2026-08-25

### Added

- Topology-bound, model-backed hardware calibration and deterministic workload
  verification for adaptive CPU/GPU MoE routing.
- A one-way native runtime guard that revokes mixed expert routing when live
  CPU, upload, or fallback telemetry contradicts the verified profile.
- Idle-safe runtime KV, expert-cache, and transient MTP/projector rebalancing
  with dry-run admission, coherent resource reporting, and reversible
  multi-pool publication.
- Configurable 1/2/4-session local serving and concurrency-focused sweeps for
  dense resident models in ESE Studio.
- Native `kimi-linear` GGUF execution for Kimi Linear 48B-A3B, including its
  hybrid KDA/MLA graph, 256-expert top-8 routing, and bounded sidecar-backed
  expert caching on CPU, Turing, and Ampere CUDA paths.

### Changed

- MoE prefill and decode can use calibrated heterogeneous CPU/GPU work,
  bounded double-buffered expert streaming, and per-device adaptive caches
  without requiring the complete expert set in RAM or VRAM.
- Multi-session launch remains fail-closed for MoE, hybrid, cache, and stream
  plans until those modes have equivalent multi-sequence parity evidence.
- Documentation now distinguishes the supported `main` branch from deleted
  historical research lines.
- Build, installation, container, Android, and Studio configuration guidance
  now describes ESE rather than inherited upstream projects.
- Documentation CI checks local links, release-version consistency, supported
  branch references, and accidental upstream installation instructions.

### Fixed

- KV, expert-cache, and transient-owner replacement failures now restore the
  exact prior physical owners and logical resource plan before inference
  resumes.
- Concurrent request cancellation, deferred transient-residency work, and
  protocol stop reasons no longer interfere across local sessions.
- Graceful shutdown no longer schedules a decode continuation after task-queue
  admission closes; active and deferred transient leases are drained without
  an uncaught queue exception.
- Byte-sized expert caches are no longer silently limited to 64 physical
  `(layer, expert)` slots, and free-VRAM-clamped caches retain allocation
  headroom for backend quantization padding instead of aborting during decode.
- Configuration sweeps now perform inference during capacity checks and apply
  the exact tested multi-GPU tensor split instead of retaining a stale profile.

See [the v0.2.0 release notes](docs/releases/v0.2.0.md).

## [0.1.2] - 2026-08-24

### Fixed

- Windows Studio packages include the CUDA-enabled native runtime and required
  CUDA/cuBLAS redistributable libraries while retaining CPU fallback.
- Installed Windows hardware discovery no longer requires source-build tools.
- Failed configuration sweeps expose the native server diagnostic.
- Visible Studio failures offer a privacy-scrubbed, editable GitHub bug-report
  draft.
- The tag workflow allows enough time for CUDA, MSI, and NSIS packaging to
  complete on the hosted Windows runner.

See [the v0.1.2 release notes](docs/releases/v0.1.2.md).

## [0.1.1] - 2026-08-22

### Added

- Unified Studio installers containing the matching ESE launcher and native
  `llama-server` runtime.
- Signed AppImage and NSIS update artifacts, visible update progress, verified
  installation, recovery, and restart from Studio Settings.
- Linux and Windows source-install dependency preflight.

### Changed

- Studio now uses its bundled version-matched ESE runtime instead of silently
  preferring an unrelated launcher on `PATH`.

See [the v0.1.1 release notes](docs/releases/v0.1.1.md).

## [0.1.0] - 2026-08-21

### Added

- `ese` front door with `doctor`, `build`, `plan`, and `serve` commands.
- GGUF metadata inspection, split-shard validation, JSON plans, native-option
  passthrough, and hardware-aware multi-GPU planning.
- Automatic `resident`, `hybrid`, `cache`, and `stream` policy selection.
- Native global resource controller with deterministic RAM, VRAM, context, KV,
  expert-cache, transient-module, workspace, staging, and reserve accounting.
- Bounded NVMe to RAM to per-device VRAM expert hierarchy with mmap, pread, and
  io_uring sources, adaptive admission, route-aware prefetch, and observable
  eviction/lifetime behavior.
- Failure-atomic transient MTP/mmproj management, adaptive speculative depth,
  and mapped draft-vocabulary support.
- Turbo KV, TCQ, and VBR foundations. These codecs remain internal or
  experimental until their remaining quality and lifecycle gates pass.
- ESE Studio for Linux with GGUF discovery, app terminals, Hugging Face model
  downloads, measured configuration sweeps, and optional privacy-filtered
  community benchmark sharing.
- Deterministic launcher tests, native parser-surface guards, sanitizer tests,
  CPU builds, and model-backed CUDA validation.

See [the v0.1.0 release notes](docs/releases/v0.1.0.md).

[Unreleased]: https://github.com/xero00000/expert-streaming-engine/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/xero00000/expert-streaming-engine/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/xero00000/expert-streaming-engine/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/xero00000/expert-streaming-engine/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/xero00000/expert-streaming-engine/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/xero00000/expert-streaming-engine/releases/tag/v0.1.0
