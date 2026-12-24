#!/usr/bin/env python3
"""Zero-Dependency Offline PTX & SASS Concurrency/Performance Audit Helper for ESE.

Inspired by `lightseekorg/tokenspeed#5117` (3-layer GPU kernel verification funnel:
contract audit -> target-arch PTX/SASS inspection -> adversarial NaN-poisoned GPU tests).

Scans compiled CUDA binaries (`.so`, executables) or dumped `.ptx` files via `cuobjdump`
and flags mechanical PTX-MCM concurrency & performance red flags:
  1. `PTX_MEMBAR_HOT`: `membar.gl` / `membar.sys` (`__threadfence`) count & loop/warp usage
     (flags redundant per-thread/per-warp fences like TokenSpeed's 511-fence `air_top_p` find).
  2. `PTX_RELAXED_GLOBAL_ATOMIC`: global atomics (`atom.global` / `red.global`) without
     `.acq_rel` / `.sys` / `.gpu` release-acquire semantics or adjacent `membar`.
  3. `PTX_MBARRIER_NO_INVAL`: `mbarrier.init` without a matching `mbarrier.inval`.
  4. `PTX_TMA_NO_PROXY_FENCE`: `cp.async.bulk` (TMA) without `fence.proxy.async`.
  5. `SASS_LOCAL_SPILL`: `LDL` / `STL` local-memory register spills in SASS (consumer-GPU perf killer).

Usage:
  python3 scripts/audit_ptx_sass.py build_cuda_release/ggml/src/libggml.so --filter "dosa|mmq|fattn|qwen4"
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class KernelFinding:
    kernel: str
    severity: str  # "WARN" | "INFO"
    rule: str
    detail: str


@dataclass
class KernelAudit:
    kernel: str
    ptx_lines: int = 0
    membar_gl: int = 0
    membar_sys: int = 0
    bar_sync: int = 0
    atom_global: int = 0
    atom_acq_rel: int = 0
    mbarrier_init: int = 0
    mbarrier_inval: int = 0
    tma_ops: int = 0
    proxy_fences: int = 0
    sass_ldl: int = 0
    sass_stl: int = 0
    findings: list[KernelFinding] = field(default_factory=list)


def find_cuobjdump() -> str:
    p = shutil.which("cuobjdump")
    if p:
        return p
    for cand in sorted(Path("/usr/local").glob("cuda*/bin/cuobjdump"), reverse=True):
        if cand.is_file():
            return str(cand)
    for cand in (Path("/opt/cuda/bin/cuobjdump"),):
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError("cuobjdump not found in PATH or /usr/local/cuda*/bin")


ENTRY_RE = re.compile(r"\.visible\s+\.entry\s+([A-Za-z0-9_$.]+)\s*\(")
SASS_FUNC_RE = re.compile(r"Function\s*:\s*([A-Za-z0-9_$.]+)")


def audit_ptx_text(ptx_text: str, name_filter: re.Pattern[str] | None = None) -> dict[str, KernelAudit]:
    audits: dict[str, KernelAudit] = {}
    cur_name: str | None = None
    cur_lines: list[str] = []

    def _flush() -> None:
        nonlocal cur_name, cur_lines
        if cur_name is None:
            return
        if name_filter is not None and not name_filter.search(cur_name):
            cur_name = None
            cur_lines = []
            return
        body = "\n".join(cur_lines)
        ka = audits.get(cur_name) or KernelAudit(kernel=cur_name)
        ka.ptx_lines += len(cur_lines)
        ka.membar_gl += len(re.findall(r"\bmembar\.gl\b", body))
        ka.membar_sys += len(re.findall(r"\bmembar\.sys\b", body))
        ka.bar_sync += len(re.findall(r"\bbar\.sync\b|\bbarrier\.sync\b", body))
        # Count actual atom/red instructions targeting global memory
        global_atoms = re.findall(r"\b(?:atom|red)(?:\.[^;\s]+)*\.global\b", body)
        ka.atom_global = len(global_atoms)
        ka.atom_acq_rel = sum(1 for a in global_atoms if (".acq_rel" in a or ".release" in a or ".acquire" in a))
        ka.mbarrier_init += len(re.findall(r"\bmbarrier\.init\b", body))
        ka.mbarrier_inval += len(re.findall(r"\bmbarrier\.inval\b", body))
        ka.tma_ops += len(re.findall(r"\bcp\.async\.bulk\b", body))
        ka.proxy_fences += len(re.findall(r"\bfence\.proxy\.async\b", body))

        # Rule evaluations
        if ka.mbarrier_init > 0 and ka.mbarrier_inval == 0:
            ka.findings.append(KernelFinding(
                kernel=cur_name,
                severity="WARN",
                rule="PTX_MBARRIER_NO_INVAL",
                detail=f"{ka.mbarrier_init} mbarrier.init without matching mbarrier.inval",
            ))
        if ka.tma_ops > 0 and ka.proxy_fences == 0:
            ka.findings.append(KernelFinding(
                kernel=cur_name,
                severity="WARN",
                rule="PTX_TMA_NO_PROXY_FENCE",
                detail=f"{ka.tma_ops} cp.async.bulk TMA ops without fence.proxy.async",
            ))
        relaxed_atoms = ka.atom_global - ka.atom_acq_rel
        if relaxed_atoms > 0 and (ka.membar_gl + ka.membar_sys) == 0:
            ka.findings.append(KernelFinding(
                kernel=cur_name,
                severity="INFO",
                rule="PTX_RELAXED_GLOBAL_ATOMIC",
                detail=f"{relaxed_atoms}/{ka.atom_global} global atomics lack .acq_rel and kernel has 0 membar.gl/sys",
            ))
        if (ka.membar_gl + ka.membar_sys) >= 2:
            ka.findings.append(KernelFinding(
                kernel=cur_name,
                severity="INFO",
                rule="PTX_MEMBAR_HOT",
                detail=f"{ka.membar_gl} membar.gl + {ka.membar_sys} membar.sys (check for redundant per-thread fences)",
            ))

        audits[cur_name] = ka
        cur_name = None
        cur_lines = []

    brace_depth = 0
    in_entry = False
    for line in ptx_text.splitlines():
        if not in_entry:
            m = ENTRY_RE.search(line)
            if m:
                cur_name = m.group(1)
                cur_lines = [line]
                brace_depth = line.count("{") - line.count("}")
                in_entry = True
        else:
            cur_lines.append(line)
            brace_depth += line.count("{") - line.count("}")
            if brace_depth <= 0 and "}" in line:
                _flush()
                in_entry = False
    _flush()
    return audits


def audit_sass_text(sass_text: str, audits: dict[str, KernelAudit], name_filter: re.Pattern[str] | None = None) -> None:
    cur_name: str | None = None
    ldl = 0
    stl = 0

    def _flush() -> None:
        nonlocal cur_name, ldl, stl
        if cur_name is None:
            return
        if name_filter is not None and not name_filter.search(cur_name):
            cur_name = None
            ldl = stl = 0
            return
        ka = audits.get(cur_name) or KernelAudit(kernel=cur_name)
        ka.sass_ldl += ldl
        ka.sass_stl += stl
        if (ldl + stl) > 0:
            ka.findings.append(KernelFinding(
                kernel=cur_name,
                severity="WARN" if (ldl + stl) >= 8 else "INFO",
                rule="SASS_LOCAL_SPILL",
                detail=f"Local-memory register spills: {ldl} LDL, {stl} STL",
            ))
        audits[cur_name] = ka
        cur_name = None
        ldl = stl = 0

    for line in sass_text.splitlines():
        m = SASS_FUNC_RE.search(line)
        if m:
            _flush()
            cur_name = m.group(1)
            continue
        if cur_name is not None:
            if re.search(r"\bLDL(?:\.[A-Z0-9]+)?\b", line):
                ldl += 1
            if re.search(r"\bSTL(?:\.[A-Z0-9]+)?\b", line):
                stl += 1
    _flush()


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-dependency offline PTX/SASS concurrency & spill audit for ESE")
    p.add_argument("target", help="Compiled CUDA binary (.so / executable) or .ptx file")
    p.add_argument("--filter", default="", help="Regex filter for kernel names (e.g. 'dosa|mmq|fattn|qwen4')")
    p.add_argument("--arch", default="sm_86", help="Target GPU arch for SASS dump (default: sm_86)")
    p.add_argument("--sass", action="store_true", help="Also inspect SASS for local-memory register spills (LDL/STL)")
    p.add_argument("--json-out", default="", help="Optional JSON report path")
    args = p.parse_args()

    target = Path(args.target)
    if not target.is_file():
        raise SystemExit(f"Target not found: {target}")
    flt = re.compile(args.filter, re.IGNORECASE) if args.filter else None

    if target.suffix == ".ptx":
        audits = audit_ptx_text(target.read_text(encoding="utf-8", errors="ignore"), flt)
    else:
        cuobj = find_cuobjdump()
        ptx_proc = subprocess.run([cuobj, "--dump-ptx", str(target)], capture_output=True, text=True, check=False)
        audits = audit_ptx_text(ptx_proc.stdout, flt)
        if args.sass:
            # Discover native cubin functions matching --filter & --arch via instant --list-text
            lt_proc = subprocess.run([cuobj, "--list-text", str(target)], capture_output=True, text=True, check=False)
            matched_funcs: list[str] = []
            seen: set[str] = set()
            arch_suffix = f".{args.arch}.elf.bin"
            for ln in lt_proc.stdout.splitlines():
                if arch_suffix not in ln:
                    continue
                m = re.search(r"-\s*(_Z[A-Za-z0-9_]+|[A-Za-z0-9_]+)" + re.escape(arch_suffix), ln)
                if not m:
                    continue
                fn = m.group(1)
                if fn not in seen and (flt is None or flt.search(fn)):
                    seen.add(fn)
                    matched_funcs.append(fn)
            if matched_funcs:
                # Batch --function queries (20 at a time) so command-line length stays bounded
                for i in range(0, len(matched_funcs), 20):
                    batch = matched_funcs[i : i + 20]
                    sass_cmd = [cuobj, "--dump-sass", f"--gpu-architecture={args.arch}", "--function", ",".join(batch), str(target)]
                    sass_proc = subprocess.run(sass_cmd, capture_output=True, text=True, check=False)
                    audit_sass_text(sass_proc.stdout, audits, flt)

    warns = [f for ka in audits.values() for f in ka.findings if f.severity == "WARN"]
    infos = [f for ka in audits.values() for f in ka.findings if f.severity == "INFO"]
    print(f"[audit_ptx_sass] Scanned {len(audits)} matching kernels in {target.name} | WARN={len(warns)} INFO={len(infos)}")
    for f in warns + infos[:30]:
        print(f"  [{f.severity}] {f.rule:26s} | {f.kernel[:72]:72s} | {f.detail}")

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps({k: asdict(v) for k, v in sorted(audits.items())}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
