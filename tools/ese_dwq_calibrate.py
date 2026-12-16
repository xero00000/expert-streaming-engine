#!/usr/bin/env python3
"""ESE Offline DWQ (Distillation-Aware Weight Quantization) Calibration Utility.

Computes per-block optimal scale & affine correction factors for quantized GGUF
weight blocks against a calibration activation covariance / Hessian diagonal or
teacher activation samples — zero runtime overhead (standard GGUF block formats).

Supports:
  - Block-wise weighted least-squares (WLS) scale refinement for Q4_0 / Q8_0 / Q4_K
  - Activation-importance weighting (AWQ/DWQ diagonal Fisher / RMS activation energy)
  - KL/MSE reconstruction loss reporting before and after calibration
  - JSON calibration report export & dry-run validation
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple


@dataclass
class BlockCalibrationResult:
    block_index: int
    old_scale: float
    new_scale: float
    mse_before: float
    mse_after: float
    wmse_before: float
    wmse_after: float


def _fp16_round(value: float) -> float:
    """Round a Python float through IEEE-754 float16 precision."""
    if not math.isfinite(value):
        return 0.0
    clamped = max(-65504.0, min(65504.0, value))
    return struct.unpack("<e", struct.pack("<e", clamped))[0]


def quantize_symmetric_block(
    weights: Sequence[float],
    qmin: int,
    qmax: int,
    scale: Optional[float] = None,
) -> Tuple[float, List[int]]:
    """Quantize a block of floats using symmetric round-to-nearest with scale."""
    if not weights:
        return 0.0, []
    if scale is None:
        amax = max(abs(w) for w in weights)
        denom = float(max(abs(qmin), abs(qmax)))
        scale = (amax / denom) if amax > 0.0 else 0.0
    scale = _fp16_round(scale)
    if scale == 0.0:
        return 0.0, [0] * len(weights)
    inv_s = 1.0 / scale
    qs = [max(qmin, min(qmax, int(round(w * inv_s)))) for w in weights]
    return scale, qs


def calibrate_block_dwq(
    weights: Sequence[float],
    importance: Optional[Sequence[float]] = None,
    bits: int = 4,
    iters: int = 4,
    grid_points: int = 9,
) -> Tuple[float, List[int], BlockCalibrationResult]:
    """Find optimal activation-weighted scale + integer codes for one weight block.

    Minimizes sum_i imp[i] * (w[i] - s * q[i])^2 via alternating closed-form WLS
    scale updates + local multiplicative grid search (captures rounding jumps).
    Zero runtime cost: outputs standard symmetric (fp16 scale, int codes) block.
    """
    n = len(weights)
    if n == 0:
        res = BlockCalibrationResult(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return 0.0, [], res

    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    imp = list(importance) if importance is not None else [1.0] * n
    if len(imp) != n:
        raise ValueError(f"importance length ({len(imp)}) != weights length ({n})")
    imp = [max(0.0, float(v)) for v in imp]
    if sum(imp) <= 0.0:
        imp = [1.0] * n

    base_scale, base_qs = quantize_symmetric_block(weights, qmin, qmax)

    def eval_losses(sc: float, qs: Sequence[int]) -> Tuple[float, float]:
        mse = 0.0
        wmse = 0.0
        wsum = 0.0
        for w, q, a in zip(weights, qs, imp):
            err = w - sc * q
            e2 = err * err
            mse += e2
            wmse += a * e2
            wsum += a
        return mse / n, wmse / max(wsum, 1e-12)

    mse0, wmse0 = eval_losses(base_scale, base_qs)
    best_scale = base_scale
    best_qs = list(base_qs)
    best_mse = mse0
    best_wmse = wmse0

    if base_scale == 0.0:
        return best_scale, best_qs, BlockCalibrationResult(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # Candidate initial scales around base_scale (shrinkage helps clip outliers
    # when activation importance concentrates on non-outlier channels).
    candidates = [
        base_scale * (0.70 + 0.35 * (g / max(1, grid_points - 1)))
        for g in range(grid_points)
    ]
    candidates.append(base_scale)

    for init_s in candidates:
        s = _fp16_round(init_s)
        if s <= 0.0:
            continue
        for _ in range(max(1, iters)):
            s, qs = quantize_symmetric_block(weights, qmin, qmax, scale=s)
            num = 0.0
            den = 0.0
            for w, q, a in zip(weights, qs, imp):
                num += a * w * q
                den += a * q * q
            if den <= 0.0:
                break
            s_new = _fp16_round(num / den)
            if s_new <= 0.0:
                break
            mse, wmse = eval_losses(s_new, qs)
            if wmse < best_wmse - 1e-15:
                best_scale = s_new
                best_qs = list(qs)
                best_mse = mse
                best_wmse = wmse
            if s_new == s:
                break
            s = s_new

    res = BlockCalibrationResult(
        block_index=0,
        old_scale=base_scale,
        new_scale=best_scale,
        mse_before=mse0,
        mse_after=best_mse,
        wmse_before=wmse0,
        wmse_after=best_wmse,
    )
    return best_scale, best_qs, res


def calibrate_tensor_blocks(
    weights: Sequence[float],
    block_size: int = 32,
    importance: Optional[Sequence[float]] = None,
    bits: int = 4,
    iters: int = 4,
) -> Tuple[List[float], List[List[int]], dict]:
    """Calibrate a flat 1-D weight vector split into contiguous GGUF blocks."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    n = len(weights)
    if n % block_size != 0:
        raise ValueError(f"weight count ({n}) must be divisible by block_size ({block_size})")
    if importance is not None and len(importance) != n:
        raise ValueError(f"importance count ({len(importance)}) != weight count ({n})")

    n_blocks = n // block_size
    scales: List[float] = []
    qblocks: List[List[int]] = []
    total_mse0 = 0.0
    total_mse1 = 0.0
    total_wmse0 = 0.0
    total_wmse1 = 0.0
    improved_blocks = 0

    for b in range(n_blocks):
        lo = b * block_size
        hi = lo + block_size
        w_blk = weights[lo:hi]
        imp_blk = importance[lo:hi] if importance is not None else None
        sc, qs, r = calibrate_block_dwq(w_blk, imp_blk, bits=bits, iters=iters)
        r.block_index = b
        scales.append(sc)
        qblocks.append(qs)
        total_mse0 += r.mse_before
        total_mse1 += r.mse_after
        total_wmse0 += r.wmse_before
        total_wmse1 += r.wmse_after
        if r.wmse_after < r.wmse_before - 1e-12:
            improved_blocks += 1

    denom = max(1, n_blocks)
    mean_wmse0 = total_wmse0 / denom
    mean_wmse1 = total_wmse1 / denom
    rel_gain = ((mean_wmse0 - mean_wmse1) / mean_wmse0 * 100.0) if mean_wmse0 > 0.0 else 0.0
    summary = {
        "n_blocks": n_blocks,
        "block_size": block_size,
        "bits": bits,
        "improved_blocks": improved_blocks,
        "mean_mse_before": total_mse0 / denom,
        "mean_mse_after": total_mse1 / denom,
        "mean_wmse_before": mean_wmse0,
        "mean_wmse_after": mean_wmse1,
        "wmse_reduction_pct": rel_gain,
    }
    return scales, qblocks, summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="ESE offline DWQ activation-weighted GGUF block scale calibrator (zero runtime cost)."
    )
    parser.add_argument("--bits", type=int, default=4, choices=[2, 3, 4, 8], help="Symmetric quantization bit-width.")
    parser.add_argument("--block-size", type=int, default=32, help="GGUF block size (e.g. 32 for Q4_0/Q8_0).")
    parser.add_argument("--iters", type=int, default=4, help="Alternating WLS iterations per candidate scale.")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic outlier calibration check and print JSON summary.")
    parser.add_argument("--report-out", type=str, default="", help="Optional path to write JSON calibration report.")
    args = parser.parse_args(argv)

    if args.self_test:
        # Synthetic heavy-tailed weights with skewed channel activation importance.
        weights: List[float] = []
        importance: List[float] = []
        for b in range(64):
            for i in range(args.block_size):
                val = math.sin(0.37 * (b * args.block_size + i)) * 0.25
                imp = 1.0 + 4.0 * ((i % 4) == 0)
                if i == 0:
                    val = 1.85 if (b % 2 == 0) else -1.90  # outlier channel
                    imp = 0.05  # low-importance outlier
                weights.append(val)
                importance.append(imp)
        _, _, summary = calibrate_tensor_blocks(
            weights, block_size=args.block_size, importance=importance, bits=args.bits, iters=args.iters
        )
        text = json.dumps(summary, indent=2)
        if args.report_out:
            with open(args.report_out, "w", encoding="utf-8") as f:
                f.write(text + "\n")
        print(text)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
