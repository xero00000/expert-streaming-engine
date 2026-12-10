# ESE Profiles and Tuning

The easiest way to run ESE is through the launcher:

```bash
./ese plan MODEL.gguf   # inspect hardware fit, memory layout, and exact command
./ese serve MODEL.gguf  # launch the OpenAI-compatible server
```

For maximum long-context and single-GPU MoE performance, you can also invoke `llama-cli` / `llama-server` directly with ESE's GPU-resident expert streaming and FlashKV flags below.

---

## 1. GPU-Resident Zero-Sync MoE Expert Streaming (Recommended for MoE on 8–16 GB GPUs)

When an MoE model's dense layers fit in VRAM but its routed experts exceed VRAM (for example a 26B–35B MoE on an 8–10 GB GPU, or a 70B–120B MoE on 16–24 GB), enable the GPU-resident expert cache with `-cmoe` (or `-ot exps=CPU`) plus `--expert-vram-cache-mib`:

```bash
llama-cli -m moe-model.gguf \
  -ngl 999 -cmoe -fa on \
  --expert-vram-cache-mib 8192 \
  -c 4096 -b 512 -ub 512 -t 16
```

Key behaviors:
- Automatically sizes per-layer VRAM expert slabs to fill up to `--expert-vram-cache-mib` while respecting `--expert-vram-reserve-mib` and dynamic CUDA pool headroom.
- Pins host expert tensors once via UVA (`cudaHostRegister`), uses **double-buffered GPU-streamed prefill** with Top-`R` pinned residents, hands off to decode in `< 1 µs` (`0` PCIe bytes), and runs single-token and multi-token speculative decode (`n_tokens = 1..16`) inside whole-model CUDA Graphs.
- Reclaims idle prefill compute buffers and idle FlashKV staging buffers on transition to single-token decode to expand per-layer expert cache slots automatically.

Diagnostic & tuning environment variables:
- `ESE_EXPERT_GPU_CACHE_POLICY=slru|lru` — eviction policy (default `slru` with LFU tie-breaker).
- `ESE_EXPERT_GPU_CACHE_RAM_RESERVE_MIB=N` — host RAM headroom required before UVA pinning (default `4096` MiB).
- `ESE_EXPERT_GPU_NO_RECLAIM=1` — disable post-prefill idle VRAM reclamation for A/B comparison.
- `ESE_EXPERT_GPU_CACHE_DIAG_LAYERS=1` — print per-layer slot counts and hit rates on exit.

---

## 2. FlashKV Long Context (64K → 1M Tokens on Consumer GPUs)

Combine **FlashKV live streaming** (`--flash-kv-stream`) with **Phase 6B GPU-resident sparse decode** (`--flash-kv-sparse`) so KV caches up to 1M tokens run at high speed without VRAM OOM or `-nkvo` host-KV collapse:

```bash
# 120K f16 KV + GPU-resident expert streaming on a single 10 GB RTX 3080
llama-cli -m Qwen4-35B-A3B.gguf \
  -ngl 999 -cmoe --expert-vram-cache-mib 9000 \
  --flash-kv-stream --flash-kv-sparse \
  -c 131072 -b 512 -ub 512 -fa on -t 16

# 1M (1,048,576) context on a single 10 GB RTX 3080 using native zero-scratch q4_0 KV
llama-cli -m Qwen4-35B-A3B.gguf \
  -ngl 999 -cmoe --expert-vram-cache-mib 9000 \
  --flash-kv-stream --flash-kv-sparse \
  -ctk q4_0 -ctv q4_0 -c 1048576 -b 512 -ub 256 -fa on -t 16
```

### Sliding-Window Models (Gemma-4)
Always pair Gemma-4 long contexts with `--swa-compress` so the 25 sliding-window layers allocate only their 1,024-token window instead of full `n_ctx` (`7.5×` smaller KV):

```bash
llama-cli -m gemma-4-26B-A4B.gguf \
  -ngl 999 -cmoe --expert-vram-cache-mib 9000 \
  --swa-compress --flash-kv-stream --flash-kv-sparse \
  -c 131072 -b 512 -ub 512 -fa on -t 16
```

### FlashKV Flag Reference

| Flag | Purpose |
| --- | --- |
| `--flash-kv-stream` | Stream all eligible full-attention KV layers via CUDA ping-pong staging (shorthand for `--flash-kv-vram-mib 1`) |
| `--flash-kv-vram-mib N` | Explicit live KV VRAM budget in MiB (`0` = disabled, `1` = stream all eligible layers) |
| `--flash-kv-sparse` | Enable Phase 6B GPU-resident sparse KV page cache (shorthand for `--flash-kv-top-k-pages 128`, 2,048 active tokens/layer) |
| `--flash-kv-top-k-pages N` | Override number of active sparse KV pages per layer during decode (each page = 16 tokens by default) |
| `--flash-kv-dir PATH` | Enable 3-tier `io_uring O_DIRECT NOCOW` NVMe/RAM paged KV prefix cache (`8.7×–49.4×` faster warm TTFT) |
| `--flash-kv-ram-mib N` | Warm RAM pool size in MiB for `--flash-kv-dir` (default `2048`) |
| `--flash-kv-disk-mib N` | NVMe pool capacity in MiB for `--flash-kv-dir` (default `16384`) |
| `--flash-kv-host-mib N` | Cap live streaming host RAM in MiB (`0` = RAM-only, `1` = spill all streamed layers to NVMe in `--flash-kv-dir`) |
| `--swa-compress` | Compact sliding-window attention KV layers to their window size instead of full `n_ctx` |

---

## 3. Speculative Decoding

ESE's GPU-resident expert cache supports multi-token speculative verification (`n_tokens = 1..16`) inside CUDA Graphs. For code editing, RAG, summarization, and structured output, self-speculative `ngram-mod` requires zero draft model VRAM:

```bash
llama-cli -m Qwen4-35B-A3B.gguf \
  -ngl 999 -cmoe --expert-vram-cache-mib 9000 -fa on \
  --spec-type ngram-mod:n_max=6,n_min=2,ngram_size_n=4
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
