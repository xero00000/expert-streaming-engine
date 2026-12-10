#!/usr/bin/env python3
"""Perplexity evaluation across Dense f16/q4_0 and ESE FlashKV Phase 6B Sparse f16/q4_0.

Uses a repeated holdout corpus (or single holdout.txt) at -c 32768 so Phase 6B sparse
page selection activates on later chunks, comparing perplexity directly.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path


def run_ppl(bin_path: str, model: str, ngram_file: str, text_file: str, extra_args: list[str], label: str, gpu: str) -> dict:
    cmd = [
        bin_path, "-m", model, "-ngl", "99", "-fa", "on",
        "-c", "8192", "-b", "512", "-ub", "512", "-t", "16",
        "-f", text_file, "--chunks", "3",
    ]
    if ngram_file:
        cmd += ["--ngram-file", ngram_file]
    cmd += extra_args
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    combined = proc.stdout + "\n" + proc.stderr
    m_ppl = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)", combined)
    if not m_ppl:
        m_ppl = re.search(r"\[\d+\]([\d.]+)", combined)
    ppl = float(m_ppl.group(1)) if m_ppl else None
    err = float(m_ppl.group(2)) if (m_ppl and m_ppl.lastindex and m_ppl.lastindex >= 2) else None
    sparse_hits = re.findall(r"FlashKV GPU-resident sparse stats:.*", combined)
    print(f"[{label}] rc={proc.returncode} | PPL={ppl} +/- {err} | sparse={sparse_hits[-1] if sparse_hits else 'none'}", flush=True)
    return {
        "label": label,
        "rc": proc.returncode,
        "ppl": ppl,
        "ppl_err": err,
        "sparse_stats": sparse_hits[-1] if sparse_hits else None,
        "tail": combined[-600:],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="/home/xero/Desktop/test/ESE-current/build_cuda_release/bin/llama-perplexity")
    ap.add_argument("--model", required=True)
    ap.add_argument("--ngram-file", default="")
    ap.add_argument("--corpus", default="/home/xero/Desktop/test/datasets/holdout.txt")
    ap.add_argument("--gpu", default="2")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    # Build a ~120 KB corpus by concatenating holdout.txt twice (~24K+ tokens) so 24 chunks of 512 tokens
    # span past the 4,096-token FlashKV sparse pool threshold.
    raw = Path(args.corpus).read_text()
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write(raw + "\n\n" + raw + "\n\n" + raw)
        tmp_corpus = tf.name

    try:
        configs = [
            ("dense_f16", ["-ot", "exps=CPU", "--expert-vram-cache-mib", "9000"]),
            ("dense_q4_0", ["-ot", "exps=CPU", "--expert-vram-cache-mib", "9000", "-ctk", "q4_0", "-ctv", "q4_0"]),
            ("sparse_f16", ["-ot", "exps=CPU", "--expert-vram-cache-mib", "9000", "--flash-kv-stream", "--flash-kv-sparse", "--flash-kv-top-k-pages", "64"]),
            ("sparse_q4_0", ["-ot", "exps=CPU", "--expert-vram-cache-mib", "9000", "--flash-kv-stream", "--flash-kv-sparse", "--flash-kv-top-k-pages", "64", "-ctk", "q4_0", "-ctv", "q4_0"]),
        ]
        results = [run_ppl(args.bin, args.model, args.ngram_file, tmp_corpus, extra, name, args.gpu) for name, extra in configs]
    finally:
        try:
            os.unlink(tmp_corpus)
        except OSError:
            pass

    Path(args.out_json).write_text(json.dumps({"model": args.model, "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
