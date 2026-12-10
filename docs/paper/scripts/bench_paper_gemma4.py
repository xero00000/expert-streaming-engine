#!/usr/bin/env python3
"""Matched-config 3-engine comparison on Gemma-4-26B-A4B IQ4_XS (4K, 60K, 120K, f16 KV, -n 64 & -n 256).

Compares:
  - ESE v1.0.0 (-cmoe --expert-vram-cache-mib 9000 --swa-compress --flash-kv-stream --flash-kv-sparse)
  - Stock ik_llama.cpp (acb18b1da8, -cmoe)
  - Mainline llama.cpp (b12973 / 59b7165, -ot exps=CPU)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path


def parse_out(txt: str, wall_s: float) -> dict:
    out: dict = {"wall_s": round(wall_s, 3)}
    m_pp = re.search(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?([\d.]+)\s*tokens per second", txt)
    if m_pp:
        out["pp_ms"] = float(m_pp.group(1))
        out["prompt_tokens"] = int(m_pp.group(2))
        out["pp_tps"] = float(m_pp.group(3))
    m_tg = re.search(r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*(?:runs|tokens).*?([\d.]+)\s*tokens per second", txt)
    if m_tg:
        out["tg_ms"] = float(m_tg.group(1))
        out["gen_tokens"] = int(m_tg.group(2))
        out["tg_tps"] = float(m_tg.group(3))
    m_ml = re.search(r"\[\s*Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s\s*\]", txt)
    if m_ml and "tg_tps" not in out:
        out["pp_tps"] = float(m_ml.group(1))
        out["tg_tps"] = float(m_ml.group(2))
    m_rec = re.search(r"expanded GPU expert cache\s+\d+\s+->\s+(\d+)\s+slots.*?in\s+([\d.]+)\s*ms", txt)
    if m_rec:
        out["expanded_slots"] = int(m_rec.group(1))
        out["reclaim_ms"] = float(m_rec.group(2))
        if "tg_ms" in out and "gen_tokens" in out and out["tg_ms"] > out["reclaim_ms"]:
            out["steady_tg_tps"] = round(out["gen_tokens"] * 1000.0 / (out["tg_ms"] - out["reclaim_ms"]), 2)
    return out


def run_once(cmd: list[str], gpu: str, timeout_s: int) -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
        dt = time.monotonic() - t0
        combined = proc.stdout + "\n" + proc.stderr
        if proc.returncode != 0:
            oom = "out of memory" in combined.lower() or "alloc_buffer" in combined.lower() or "failed to allocate" in combined.lower()
            return {"status": "OOM" if oom else f"ERR({proc.returncode})", "wall_s": round(dt, 2), "tail": combined[-400:]}
        m = parse_out(combined, dt)
        m["status"] = "OK"
        return m
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "wall_s": timeout_s}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ese-bin", default="/home/xero/Desktop/test/ESE-current/build_cuda_release/bin/llama-cli")
    ap.add_argument("--stock-ik-bin", default="/tmp/stock_ik_build/bin/llama-cli")
    ap.add_argument("--mainline-bin", default="/home/xero/Desktop/test/llama.cpp-qwen4/build/bin/llama-cli")
    ap.add_argument("--gemma-model", default="/home/xero/Desktop/test/models/gemma-4-26B-A4B-it-vram14-iq4xs-imat.gguf")
    ap.add_argument("--scratch", default="/home/xero/.gemini/antigravity/brain/6c13f384-e81f-4c23-bf62-d87f70900b43/scratch")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--gpu", default="2")
    args = ap.parse_args()

    s = Path(args.scratch)
    results = []

    def bench(name: str, cmd: list[str], reps: int = 3, timeout_s: int = 600):
        runs = []
        for _ in range(reps):
            r = run_once(cmd, args.gpu, timeout_s)
            runs.append(r)
            if r["status"] != "OK":
                break
        ok = [r for r in runs if r.get("status") == "OK" and "tg_tps" in r]
        if ok:
            tgs = [r["tg_tps"] for r in ok]
            pps = [r["pp_tps"] for r in ok if "pp_tps" in r]
            steadies = [r["steady_tg_tps"] for r in ok if "steady_tg_tps" in r]
            rec = {
                "name": name, "status": "OK", "n_runs": len(ok),
                "tg_median": round(statistics.median(tgs), 2),
                "tg_min": round(min(tgs), 2), "tg_max": round(max(tgs), 2),
                "steady_tg_median": round(statistics.median(steadies), 2) if steadies else None,
                "pp_median": round(statistics.median(pps), 2) if pps else None,
                "runs": runs,
            }
            print(f"MEDIAN [{name}]: TG={rec['tg_median']} [{rec['tg_min']}..{rec['tg_max']}] | steady={rec['steady_tg_median']} | PP={rec['pp_median']}", flush=True)
        else:
            rec = {"name": name, "status": runs[0].get("status", "ERR"), "runs": runs}
            print(f"STATUS [{name}]: {rec['status']} | {runs[0].get('tail','')[-120:]!r}", flush=True)
        results.append(rec)

    p4k = "<|turn>user\nExplain PCIe DMA overlap in MoE inference in 2 sentences.<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    f60k = str(s / "niah_60k_nothink.txt")
    f120k = str(s / "niah_120k_nothink.txt")

    # 4K Gemma-4 (f16 KV, -n 64 and -n 256)
    for n_tok in (64, 256):
        bench(f"ese_gemma4_4k_f16_n{n_tok}", [
            args.ese_bin, "-m", args.gemma_model, "-ngl", "99", "-ot", "exps=CPU",
            "--expert-vram-cache-mib", "9000", "-fa", "on", "-c", "4096", "-b", "512", "-ub", "512", "-t", "16",
            "--temp", "0", "--seed", "42", "--ignore-eos", "-n", str(n_tok), "--no-display-prompt", "-p", p4k,
        ], reps=3)
        bench(f"stock_ik_gemma4_4k_f16_n{n_tok}", [
            args.stock_ik_bin, "-m", args.gemma_model, "-ngl", "99", "-cmoe",
            "-fa", "on", "-c", "4096", "-b", "512", "-ub", "512", "-t", "16",
            "--temp", "0", "--seed", "42", "--ignore-eos", "-n", str(n_tok), "--no-display-prompt", "-p", p4k,
        ], reps=3)
        bench(f"mainline_gemma4_4k_f16_n{n_tok}", [
            args.mainline_bin, "-m", args.gemma_model, "-ngl", "99", "-ot", "exps=CPU",
            "-fa", "on", "-c", "4096", "-b", "512", "-ub", "512", "-t", "16",
            "--temp", "0", "--seed", "42", "--ignore-eos", "-n", str(n_tok), "--single-turn", "--no-display-prompt", "-p", p4k,
        ], reps=3)

    # 60K Gemma-4 (f16 KV, -n 64)
    bench("ese_gemma4_60k_f16_n64", [
        args.ese_bin, "-m", args.gemma_model, "-ngl", "99", "-ot", "exps=CPU",
        "--expert-vram-cache-mib", "9000", "--swa-compress", "--flash-kv-stream", "--flash-kv-sparse",
        "-fa", "on", "-c", "65536", "-b", "512", "-ub", "512", "-t", "16",
        "--temp", "0", "--seed", "42", "--ignore-eos", "-n", "64", "--no-display-prompt", "-f", f60k,
    ], reps=1)
    bench("stock_ik_gemma4_60k_f16_n64", [
        args.stock_ik_bin, "-m", args.gemma_model, "-ngl", "99", "-cmoe",
        "-fa", "on", "-c", "65536", "-b", "512", "-ub", "512", "-t", "16",
        "--temp", "0", "--seed", "42", "--ignore-eos", "-n", "64", "--no-display-prompt", "-f", f60k,
    ], reps=1)
    bench("mainline_gemma4_60k_f16_n64", [
        args.mainline_bin, "-m", args.gemma_model, "-ngl", "99", "-ot", "exps=CPU",
        "-fa", "on", "-c", "65536", "-b", "512", "-ub", "512", "-t", "16",
        "--temp", "0", "--seed", "42", "--ignore-eos", "-n", "64", "--single-turn", "--no-display-prompt", "-f", f60k,
    ], reps=1)

    # 120K Gemma-4 (f16 KV, -n 64) - stock & mainline expected OOM without FlashKV+SWA!
    bench("stock_ik_gemma4_120k_f16_n64", [
        args.stock_ik_bin, "-m", args.gemma_model, "-ngl", "99", "-cmoe",
        "-fa", "on", "-c", "131072", "-b", "512", "-ub", "512", "-t", "16",
        "--temp", "0", "--seed", "42", "--ignore-eos", "-n", "64", "--no-display-prompt", "-f", f120k,
    ], reps=1)
    bench("mainline_gemma4_120k_f16_n64", [
        args.mainline_bin, "-m", args.gemma_model, "-ngl", "99", "-ot", "exps=CPU",
        "-fa", "on", "-c", "131072", "-b", "512", "-ub", "512", "-t", "16",
        "--temp", "0", "--seed", "42", "--ignore-eos", "-n", "64", "--single-turn", "--no-display-prompt", "-f", f120k,
    ], reps=1)

    Path(args.out_json).write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
