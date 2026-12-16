#!/usr/bin/env bash
set -euo pipefail

# Build Qwen4-35B-A3B mobile- and low-RAM-optimized Trellis quantizations
# using ESE-JCD5 (5-pass GPU Joint Scale + Codeword Coordinate Descent) and
# Qwen4 architecture-aware precision allocation.
#
# Usage:
#   SRC_GGUF=/path/to/Qwen4-35B-A3B-BF16.gguf \
#   IMATRIX=/path/to/qwen4-35b.imatrix.dat \
#   ./tools/make_mobile_qwen4_quant.sh [sota|compact|automix]

PROFILE="${1:-sota}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QBIN="${QBIN:-$ROOT_DIR/build_cuda_release/bin/llama-quantize}"
SRC_GGUF="${SRC_GGUF:?Set SRC_GGUF to your Qwen4-35B-A3B BF16 GGUF path}"
IMATRIX="${IMATRIX:?Set IMATRIX to your calibrated .dat importance matrix path}"
OUT_DIR="${OUT_DIR:-$PWD}"
CUDA_DEVS="${CUDA_DEVS:-CUDA0}"
THREADS="${THREADS:-16}"
JCD_PASSES="${ESE_KT_JCD:-5}"

mkdir -p "$OUT_DIR"

EXTRA_ARGS=(--imatrix "$IMATRIX" --cuda-quantize -dev "$CUDA_DEVS")
if [ -n "${TENSOR_SPLIT:-}" ]; then
  EXTRA_ARGS+=(-ts "$TENSOR_SPLIT")
fi

case "$PROFILE" in
  sota)
    # Recommended flagship mobile quant (~9.46 GiB):
    # - F16 Engram (ple_key/ple_value) & QSA sparse attention indexers
    # - Q8_0 Gated DeltaNet gates (ssm_beta_alpha) & HC residual injectors
    # - IQ2_KT + ESE-JCD5 on all 40 ffn_down_exps + final 8 layers (blk.32-39) gate/up
    # - IQ1_KT + ESE-JCD5 on blk.0-31 gate/up
    # - Q3_K on blk.40 MTP draft experts
    OUT_GGUF="$OUT_DIR/Qwen4-35B-A3B-ESE-SOTA-IQ1_KT-JCD${JCD_PASSES}.gguf"
    CUSTOM_Q='ple_(key|value)\.weight=f16,indexer\.(k|q)_proj\.weight=f16,ssm_beta_alpha\.weight=q8_0,hc_(attn|ffn)_down_inject\.weight=q8_0,hc_head_.*\.weight=q8_0,blk\.([0-9]|[1-3][0-9])\.ffn_down_exps\.weight=iq2_kt,blk\.(3[2-9])\.ffn_(gate|up)_exps\.weight=iq2_kt,blk\.([0-9]|[1-2][0-9]|3[0-1])\.ffn_(gate|up)_exps\.weight=iq1_kt,blk\.40\.ffn_(gate|up|down)_exps\.weight=q3_k'
    EXTRA_ARGS+=(--token-embedding-type iq4_nl --output-tensor-type q5_K)
    ;;
  automix)
    # Balanced mid-size mobile quant (~9.20 GiB)
    OUT_GGUF="$OUT_DIR/Qwen4-35B-A3B-ESE-AutoMix-IQ1_KT-JCD${JCD_PASSES}.gguf"
    CUSTOM_Q='blk\.(0|1|2|3|36|37|38|39)\.ffn_down_exps\.weight=iq2_kt,blk\.(7|11|15|19|23|27|31|35)\.ffn_down_exps\.weight=iq2_kt,blk\.(0|1|2|38|39)\.ffn_(gate|up)_exps\.weight=iq2_kt,blk\.([0-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps\.weight=iq1_kt,blk\.40\.ffn_(gate|up|down)_exps\.weight=q3_k,hc_(attn|ffn|head).*\.weight=q8_0'
    ;;
  compact)
    # Smallest footprint mobile quant (~8.90 GiB)
    OUT_GGUF="$OUT_DIR/Qwen4-35B-A3B-ESE-Compact-IQ1_KT-JCD${JCD_PASSES}.gguf"
    CUSTOM_Q='blk\.([0-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps\.weight=iq1_kt,blk\.40\.ffn_(gate|up|down)_exps\.weight=q3_k,hc_(attn|ffn|head).*\.weight=q8_0'
    ;;
  *)
    echo "Unknown profile: $PROFILE (expected: sota | automix | compact)" >&2
    exit 1
    ;;
esac

echo "Building Qwen4-35B-A3B profile '$PROFILE' -> $OUT_GGUF (ESE_KT_JCD=$JCD_PASSES)"
ESE_KT_JCD="$JCD_PASSES" \
ESE_QUANTIZE_SKIP_REGEX='^per_layer_token_embd\.weight$' \
  "$QBIN" "${EXTRA_ARGS[@]}" --custom-q "$CUSTOM_Q" "$SRC_GGUF" "$OUT_GGUF" Q4_K_M "$THREADS"
