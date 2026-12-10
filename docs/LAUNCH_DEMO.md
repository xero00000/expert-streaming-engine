# Reproducible launch demonstrations

This document tracks reproducible filled-context flagship demonstrations on real consumer hardware, including exact hardware, model quants, flags, wall-clock TTFT, decode throughput, retrieval verification, and baseline failure records (OOM / timeouts).

## Flagship 1: Single 10 GB RTX 3080 — 35B MoE across 4K → 1M Context

**Status: verified end-to-end (v0.9.0)** on a single consumer 10 GB GPU from 2020 (`CUDA_VISIBLE_DEVICES=2`, NVIDIA GeForce RTX 3080 10 GB, PCIe 4.0 x16, Ryzen 9 5950X, 46 GiB DDR4, Linux x86_64).

- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (`14 GiB` weights + `11.5 GiB` `io_uring`-streamed Engram `IQ4_NL` table; 40 layers, 256 experts, top-8 active).
- **Workload:** Greedy decoding (`-fa on --temp 0 --seed 42 --ignore-eos`), synthetic long-context haystack with unique needle `EMERALD-9472-FALCON` buried at 50% prompt depth (up to **503,544 tokens deep** at 1M), `-n 64` generated tokens (`-n 128` at 4K; steady-state TG excludes the one-time `40–134 ms` post-prefill VRAM resize).
- **Stock baseline:** Upstream `ik_llama.cpp` (`acb18b1da8`), compiled with identical CUDA flags on the same GPU.

| Filled Prompt (Allocated) | KV Type | Stock `ik_llama` `-cmoe` | ESE v0.9.0 Decode TG (Steady) | ESE v0.9.0 Prefill PP (TTFT) | Expanded Expert Slots / Hit | FlashKV Red. | NIAH |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **4K** (`-c 4096`, `-n 128`) | `f16` | OOM (`-ngl 999`) | **109.92** (`113.9 tok/s`) | — | 5,197 / 92.5% | Resident | — |
| **60K** (`59,368` / `-c 65536`) | `f16` | 40.39 tok/s | **91.21** (`97.5 tok/s`) | **999.14 tok/s** (`59.4 s`) | 5,118 / 92.3% | 11,580× | **PASS** |
| **120K** (`118,648` / `-c 131072`) | `f16` | 37.09 tok/s | **82.09** (`87.2 tok/s`) *(94.74 @ `-n 256`)* | **807.09 tok/s** (`147.0 s`) | 4,874 / 90.5% *(92.8%)* | 19,554× | **PASS** |
| **250K** (`254,488` / `-c 262144`) | `f16` | OOM (`f16`) | **64.06** (`70.3 tok/s`) | **615.09 tok/s** (`6.9 min`) | 4,766 / 88.3% | 36,444× | **PASS** |
| **250K** (`254,488` / `-c 262144`) | `q4_0` | — | **66.72** (`70.7 tok/s`) | **682.22 tok/s** (`6.2 min`) | 4,860 / 89.7% | 30,648× | **PASS** |
| **509K** (`508,888` / `-c 524288`) | `q4_0` | 27.75 tok/s | **44.53** (`47.0 tok/s`) | **407.96 tok/s** (`20.8 min`) | 4,141 / 83.1% | 82,127× | **PASS** |
| **1M** (`1,007,088` / `-c 1048576`) | `q4_0` | OOM (`q4_0`) | **26.16** (`27.7 tok/s`) | **182.88 tok/s** (`91.8 min`) | 2,710 / 77.3% | **105,467×** | **PASS** |

Reference command (120K `f16` KV example; add `-ctk q4_0 -ctv q4_0 -ub 256` for 1M):

```bash
CUDA_VISIBLE_DEVICES=2 ./build/bin/llama-cli \
  -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --ngram-file Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  -ngl 999 -cmoe --expert-vram-cache-mib 9000 \
  --flash-kv-stream --flash-kv-sparse \
  -c 131072 -b 512 -ub 512 -fa on -t 16 \
  --temp 0 --seed 42 -n 64 -f prompt_120k.txt
```

## Flagship 2: Single 10 GB RTX 3080 — `Gemma-4-26B-A4B` at 4K & 120K

- **Model:** `gemma-4-26B-A4B-it-vram14-iq4xs-imat.gguf` (`14 GiB` MoE, 30 layers, 128 experts, top-8 active, 25 SWA + 5 full-attention layers).
- **Results (v0.9.0, `f16` KV, `--swa-compress --flash-kv-stream --flash-kv-sparse`):**
  - **4K:** **96.60 tok/s** TG (`100.2` steady-state, `1,323 → 1,678` expanded slots, `90.9%` hit).
  - **120K (`120,931` tokens, `-n 64`):** **76.80 tok/s** TG (`82.9` steady-state) / **793.76 tok/s** PP (`152.4 s` TTFT), `1,322 → 1,783` slots (`+1,416 MiB` reclaimed), **NIAH PASS**; with `ESE_EXPERT_GPU_LOOKAHEAD=1`: **82.05 tok/s** TG (**`94.7%`** zero-stall hit rate).
  - **120K (`-n 256`):** **88.24 tok/s** TG (`1,864` slots, `92.1%` hit), `99.9%` FlashKV hit (`66,534×` PCIe reduction), **NIAH PASS**.

See [Reference benchmarks](ESE_BENCHMARKS.md) and the [v0.9.0 release notes](releases/v0.9.0.md) for the 32K RULER quality table, multi-GPU tables, FlashKV prefix cache measurements, and speculative decoding numbers.

## Evidence standards for new demonstrations

Any new benchmark or hardware claim added to ESE documentation must record:

| Field | Required evidence |
| --- | --- |
| Exact model | Publisher, quant breakdown, and complete filenames/shards |
| Hardware | CPU, installed/available RAM, selected GPU(s), VRAM, driver, OS, and PCIe link |
| Runtime | ESE version/commit, exact launch command, and relevant environment variables |
| Context | Actual filled prompt-token count and allocated `-c`, with zero silent truncation |
| Matched baselines | Identical KV precision (`f16` vs `f16`, `q4_0` vs `q4_0`) and decode length (`-n`) across compared systems |
| Speed | Separate prompt processing (`PP tok/s` + exact wall-clock TTFT) and decode (`TG tok/s`) |
| Quality | Retrieval or long-context evaluation (NIAH / RULER / perplexity) — never speed alone |
| Failure record | Explicit OOMs, timeouts, and unsupported configurations alongside passing rows |

See [Reference benchmarks](ESE_BENCHMARKS.md) and the [v0.9.0 release notes](releases/v0.9.0.md) for full multi-GPU tables, FlashKV prefix cache measurements, and speculative decoding numbers.
