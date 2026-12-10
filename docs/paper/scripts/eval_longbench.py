#!/usr/bin/env python3
"""Deterministic LongBench-style long-context evaluation (MultiFieldQA, PassageRetrieval, FactVerification).

Evaluates long-context reasoning & synthesis beyond needle retrieval across Dense f16,
Dense q4_0, ESE FlashKV Phase 6B Sparse f16, and ESE FlashKV Phase 6B Sparse q4_0.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import tempfile
import time
from pathlib import Path

DOMAINS = [
    ("Distributed Consensus", "raft log compaction snapshots prevent unbounded disk growth across follower replicas"),
    ("NVMe Queue Scheduling", "io_uring submission queues batch direct page reads without kernel syscall overhead"),
    ("CUDA Stream Pipelining", "asynchronous host-to-device transfers overlap PCIe DMA with independent Tensor Core GEMMs"),
    ("Sparse Attention Indexing", "quantized page descriptors bound key-vector inner products to prune cold history blocks"),
    ("Mixture-of-Experts Routing", "top-k gating networks activate only a compact subset of feed-forward experts per token"),
    ("Virtual Memory Paging", "slab allocators keep pinned page tables aligned to 4 KiB sector boundaries for DMA"),
]


def build_longbench_tasks(target_words: int = 18000, seed: int = 2027) -> list[dict]:
    rng = random.Random(seed)
    tasks: list[dict] = []

    # 1. MultiFieldQA: combine two separated numeric facts (depth ~18% and ~79%)
    docs1 = []
    words = 0
    idx = 0
    while words < target_words:
        dom, desc = DOMAINS[rng.randrange(len(DOMAINS))]
        s = f"[Report {idx:04d} - {dom}] Engineering telemetry confirms that {desc} under steady-state load."
        docs1.append(s)
        words += len(s.split())
        idx += 1
    p_a = int(0.18 * len(docs1))
    p_b = int(0.79 * len(docs1))
    docs1.insert(p_a, "[Report FACT-A] Cluster Alpha sustained 412 GB/s memory bandwidth during the morning window.")
    docs1.insert(p_b + 1, "[Report FACT-B] Cluster Alpha allocated 188 GB/s of that bandwidth exclusively to KV transfers.")
    tasks.append({
        "name": "MultiFieldQA",
        "prompt": (
            "Read the engineering reports carefully and compute the exact answer.\n\n"
            + "\n".join(docs1)
            + "\n\nQuestion: Subtract Cluster Alpha's KV transfer bandwidth (from FACT-B) from its total "
              "sustained memory bandwidth (from FACT-A). Reply with ONLY the integer number in GB/s.\nAnswer:"
        ),
        "expected": ["224"],
    })

    # 2. PassageRetrieval: identify exact [Passage ID] matching a detailed paraphrase (depth ~54%)
    docs2 = []
    words = 0
    idx = 0
    while words < target_words:
        dom, desc = DOMAINS[rng.randrange(len(DOMAINS))]
        s = f"[Passage P-{idx:04d}] Topic={dom}: standard operating telemetry shows {desc} with nominal variance."
        docs2.append(s)
        words += len(s.split())
        idx += 1
    target_idx = int(0.54 * len(docs2))
    docs2[target_idx] = (
        f"[Passage P-{target_idx:04d}] Topic=Cryogenic Superconductors: niobium-titanium coils held at 4.2 Kelvin "
        "exhibited zero resistive drift across a 72-hour continuous quench-protection test."
    )
    tasks.append({
        "name": "PassageRetrieval",
        "prompt": (
            "Find the single passage ID whose text matches the summary below.\n\n"
            + "\n".join(docs2)
            + "\n\nSummary: A 72-hour test at 4.2 Kelvin showed zero resistive drift in niobium-titanium coils.\n"
              "Question: Which exact Passage ID (e.g. P-0001) matches this summary? Reply with ONLY the ID.\nAnswer:"
        ),
        "expected": [f"P-{target_idx:04d}"],
    })

    # 3. FactVerification: spot the single true/false spec claim across separated specs (~26%, ~68%)
    docs3 = []
    words = 0
    idx = 0
    while words < target_words:
        dom, desc = DOMAINS[rng.randrange(len(DOMAINS))]
        s = f"[Spec {idx:04d}] Subsystem {dom} enforces {desc}."
        docs3.append(s)
        words += len(s.split())
        idx += 1
    docs3.insert(int(0.26 * len(docs3)), "[Spec CORE-1] The Helios-9 controller uses a 256-bit bus width and 16-KiB page granularity.")
    docs3.insert(int(0.68 * len(docs3)), "[Spec CORE-2] The Helios-9 controller operates at 1.45 GHz boost clock with passive cooling disabled.")
    tasks.append({
        "name": "FactVerification",
        "prompt": (
            "Verify the four claims against the specifications above.\n\n"
            + "\n".join(docs3)
            + "\n\nClaims:\n"
              "A) Helios-9 uses a 256-bit bus width.\n"
              "B) Helios-9 uses 16-KiB page granularity.\n"
              "C) Helios-9 operates at 1.45 GHz boost clock.\n"
              "D) Helios-9 has passive cooling enabled.\n"
              "Question: Which single claim letter (A, B, C, or D) is CONTRADICTED by the specifications? "
              "Reply with ONLY the single letter.\nAnswer:"
        ),
        "expected": ["D"],
    })
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ngram-file", default="")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--target-words", type=int, default=18000)
    ap.add_argument("--cuda-visible-devices", default="2")
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--nothink", action="store_true")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    tasks = build_longbench_tasks(args.target_words)
    results = []
    passed = 0
    for t in tasks:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
            tf.write(t["prompt"] + ("\n<think>\n</think>\n" if args.nothink else ""))
            p = tf.name
        try:
            cmd = [
                args.bin, "-m", args.model, "-ngl", "999", "-fa", "on",
                "-c", str(args.ctx), "-b", "512", "-ub", "512", "-t", "16",
                "--temp", "0", "--seed", "42", "-n", "24", "--no-display-prompt", "-f", p,
            ]
            if args.ngram_file:
                cmd += ["--ngram-file", args.ngram_file]
            if args.extra_args.strip():
                cmd += args.extra_args.strip().split()
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
            ans = proc.stdout.strip()
            ok = proc.returncode == 0 and all(e in ans for e in t["expected"])
            if ok:
                passed += 1
            results.append({"task": t["name"], "pass": ok, "expected": t["expected"], "answer": ans[:120]})
            print(f"[{args.label}] {t['name']:18s} | {'PASS' if ok else 'FAIL'} | ans={ans[:60]!r}", flush=True)
        finally:
            try:
                os.unlink(p)
            except OSError:
                pass
    summary = {"label": args.label, "ctx": args.ctx, "passed": passed, "total": len(tasks), "results": results}
    print(f"SUMMARY [{args.label}]: {passed}/{len(tasks)} ({100.0 * passed / len(tasks):.1f}%)", flush=True)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2))
    return 0 if passed == len(tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
