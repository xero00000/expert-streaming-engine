#!/usr/bin/env bash
set -euo pipefail
ESE=/home/xero/Desktop/test/ESE-current/build_cuda_release/bin/llama-cli
ML=/home/xero/Desktop/test/llama.cpp-qwen4/build/bin/llama-cli
QWEN=/home/xero/Desktop/test/models/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
ENGRAM=/home/xero/Desktop/test/models/qwen4-engram/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
GEMMA=/home/xero/Desktop/test/models/gemma-4-26B-A4B-it-vram14-iq4xs-imat.gguf
SCRATCH=/home/xero/.gemini/antigravity/brain/6c13f384-e81f-4c23-bf62-d87f70900b43/scratch
OUT=/home/xero/Desktop/test/ESE-current/docs/paper/results/extras
mkdir -p "$OUT"

echo "=== 1. FlashKV NVMe Prefix Cache (60K f16 Cold vs Warm TTFT) ==="
PFX_DIR=/tmp/ese_paper_pfx_60k
rm -rf "$PFX_DIR" && mkdir -p "$PFX_DIR"
t0=$(date +%s.%N)
CUDA_VISIBLE_DEVICES=2 "$ESE" -m "$QWEN" --ngram-file "$ENGRAM" -ngl 99 -ot exps=CPU --expert-vram-cache-mib 9000 --flash-kv-stream --flash-kv-sparse --flash-kv-dir "$PFX_DIR" -fa on -c 65536 -b 512 -ub 512 -t 16 --temp 0 --seed 42 -n 16 --no-display-prompt -f "$SCRATCH/niah_60k_nothink.txt" >"$OUT/pfx_cold.txt" 2>"$OUT/pfx_cold.log"
t1=$(date +%s.%N)
echo "  Cold wall=$(awk "BEGIN {printf \"%.2f\", $t1-$t0}")s"
grep -E "prompt eval time|       eval time|prefix" "$OUT/pfx_cold.log" | tail -n 8 || true

t2=$(date +%s.%N)
CUDA_VISIBLE_DEVICES=2 "$ESE" -m "$QWEN" --ngram-file "$ENGRAM" -ngl 99 -ot exps=CPU --expert-vram-cache-mib 9000 --flash-kv-stream --flash-kv-sparse --flash-kv-dir "$PFX_DIR" -fa on -c 65536 -b 512 -ub 512 -t 16 --temp 0 --seed 42 -n 16 --no-display-prompt -f "$SCRATCH/niah_60k_nothink.txt" >"$OUT/pfx_warm.txt" 2>"$OUT/pfx_warm.log"
t3=$(date +%s.%N)
echo "  Warm wall=$(awk "BEGIN {printf \"%.2f\", $t3-$t2}")s"
grep -E "prompt eval time|       eval time|prefix" "$OUT/pfx_warm.log" | tail -n 8 || true
rm -rf "$PFX_DIR"

echo "=== 2. 120K Qwen4 Ablation (LRU vs SLRU vs LFU-SLRU vs +SFFN vs +Reclaim) ==="
Q120=(-m "$QWEN" --ngram-file "$ENGRAM" -ngl 99 -ot exps=CPU --expert-vram-cache-mib 9000 --flash-kv-stream --flash-kv-sparse -fa on -c 131072 -b 512 -ub 512 -t 16 --temp 0 --seed 42 --ignore-eos -n 64 --no-display-prompt -f "$SCRATCH/niah_120k_nothink.txt")
for ab in \
  "abl_lru:ESE_EXPERT_GPU_CACHE_POLICY=lru ESE_EXPERT_GPU_CACHE_NO_LFU=1 ESE_EXPERT_GPU_CACHE_NO_SHARED_OVERLAP=1 ESE_EXPERT_GPU_NO_RECLAIM=1" \
  "abl_slru:ESE_EXPERT_GPU_CACHE_NO_LFU=1 ESE_EXPERT_GPU_CACHE_NO_SHARED_OVERLAP=1 ESE_EXPERT_GPU_NO_RECLAIM=1" \
  "abl_lfu_slru:ESE_EXPERT_GPU_CACHE_NO_SHARED_OVERLAP=1 ESE_EXPERT_GPU_NO_RECLAIM=1" \
  "abl_lfu_sffn:ESE_EXPERT_GPU_NO_RECLAIM=1" \
  "abl_full:ESE_PAPER_ABL=1"; do
  name="${ab%%:*}"
  envs="${ab#*:}"
  echo "--- $name ---"
  env CUDA_VISIBLE_DEVICES=2 $envs "$ESE" "${Q120[@]}" >"$OUT/${name}.txt" 2>"$OUT/${name}.log"
  grep -E "eval time|GPU-resident expert cache stats" "$OUT/${name}.log" || true
done

echo "=== 3. Warm 3-rep Qwen4 4K f16 (-n 64) ==="
Q4K=(-m "$QWEN" --ngram-file "$ENGRAM" -ngl 99 -ot exps=CPU --expert-vram-cache-mib 9000 --flash-kv-stream --flash-kv-sparse -fa on -c 8192 -b 512 -ub 512 -t 16 --temp 0 --seed 42 --ignore-eos -n 64 --no-display-prompt -f "$SCRATCH/niah_4k.txt")
CUDA_VISIBLE_DEVICES=2 "$ESE" "${Q4K[@]}" >/dev/null 2>&1 || true
for r in 1 2 3; do
  echo "--- q4k_rep$r ---"
  CUDA_VISIBLE_DEVICES=2 "$ESE" "${Q4K[@]}" >"$OUT/q4k_rep${r}.txt" 2>"$OUT/q4k_rep${r}.log"
  grep -E "eval time|steady-state" "$OUT/q4k_rep${r}.log" || true
done
