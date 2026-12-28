#!/usr/bin/env python3
"""Repeatable ESE Model Auto-Tuner & Launch Profile Generator.

Probes local GPUs (single or heterogeneous multi-GPU), host RAM, CPU cores,
and GGUF model metadata, then sweeps a high-signal matrix of ESE launcher +
native llama-server configurations:
  - ESE auto planner baseline
  - Resident + GPU dense + CPU experts + tuned --expert-vram-cache-mib (+ --swa-compress for 1-slot)
  - Hybrid / Cache policies with KV precision sweep (f16, q8_0, q4_0, turbo4_0, bc5_tmu)
  - Multi-GPU tensor-split variants & Qwen4 PLE mmap cache tuning
  - Optional --dosa-pp-fast and SAM self-speculative checks

For each candidate, measures real prompt processing (pp tok/s), generation
(tg tok/s), TTFT, peak GPU VRAM, and stability, checkpointing every trial.
Writes a ranked JSON report and an ESE-Studio-ready editable `.launch.txt`
flag profile that users or AI assistants can further tweak before launch.

Standard-library only. Safe `--dry-run` mode previews the full candidate matrix
without touching GPUs.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

DEFAULT_CODE_PROMPT = (
    "You are an expert Python & systems engineer. Given the following requirements, write a "
    "clean, production-ready Python module `ttl_lru.py` implementing a thread-safe O(1) LRU cache "
    "with per-entry TTL expiration, lazy + bounded background eviction, hit/miss/eviction telemetry "
    "counters, max-bytes memory capping, and context-manager transaction support. Include clear "
    "docstrings, type annotations, and 4 concise pytest unit tests covering expiration, capacity "
    "eviction, byte-cap eviction, and concurrent readers/writers. Keep explanations minimal and "
    "output the complete code cleanly."
)
DEFAULT_PROMPT = DEFAULT_CODE_PROMPT


@dataclasses.dataclass(frozen=True)
class GPUDevice:
    index: int
    name: str
    total_mib: int
    free_mib: int


@dataclasses.dataclass(frozen=True)
class SystemProbe:
    gpus: tuple[GPUDevice, ...]
    ram_total_mib: int
    ram_avail_mib: int
    logical_cpus: int
    recommended_threads: int

    @property
    def total_vram_mib(self) -> int:
        return sum(g.total_mib for g in self.gpus)

    @property
    def free_vram_mib(self) -> int:
        return sum(g.free_mib for g in self.gpus)


@dataclasses.dataclass(frozen=True)
class ModelProbe:
    path: Path
    size_bytes: int
    architecture: str
    is_moe: bool
    is_qwen4: bool
    has_mtp: bool
    est_gpu_bytes: int
    trained_context: int | None
    name: str


@dataclasses.dataclass(frozen=True)
class TunerCandidate:
    id: str
    label: str
    policy: str
    context: int
    slots: int
    kv_type: str
    batch_size: int
    ubatch_size: int
    threads: int
    ese_args: tuple[str, ...]
    native_args: tuple[str, ...]
    notes: str = ""

    def full_ese_args(
        self,
        model_path: Path,
        host: str = "127.0.0.1",
        port: int = 8080,
        server_binary: Path | None = None,
    ) -> list[str]:
        args = [
            "serve",
            str(model_path),
            *(["--binary", str(server_binary)] if server_binary is not None else []),
            "--policy",
            self.policy,
            "-c",
            str(self.context),
            "--slots",
            str(self.slots),
            "--kv",
            self.kv_type,
            "--batch-size",
            str(self.batch_size),
            "--ubatch-size",
            str(self.ubatch_size),
            "--threads",
            str(self.threads),
            "--host",
            host,
            "--port",
            str(port),
            *self.ese_args,
        ]
        if self.native_args:
            args.append("--")
            args.extend(self.native_args)
        return args

    def flags_for_profile(self) -> list[str]:
        """Return reusable ESE + native flags (excluding serve/model/host/port)."""
        flags = [
            "--policy",
            self.policy,
            "-c",
            str(self.context),
            "--slots",
            str(self.slots),
            "--kv",
            self.kv_type,
            "--batch-size",
            str(self.batch_size),
            "--ubatch-size",
            str(self.ubatch_size),
            "--threads",
            str(self.threads),
            *self.ese_args,
        ]
        if self.native_args:
            flags.append("--")
            flags.extend(self.native_args)
        return flags


@dataclasses.dataclass
class TrialMeasurement:
    candidate_id: str
    label: str
    policy: str
    context: int
    slots: int
    kv_type: str
    batch_size: int
    ubatch_size: int
    threads: int
    flags: list[str]
    stable: bool
    tg_tps: float | None = None
    pp_tps: float | None = None
    ttft_ms: float | None = None
    peak_vram_mib: int | None = None
    startup_seconds: float = 0.0
    elapsed_seconds: float = 0.0
    error: str | None = None
    notes: str = ""


def _run_capture(cmd: Sequence[str], timeout: float = 10.0) -> str | None:
    try:
        proc = subprocess.run(
            list(cmd),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
        )
        return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def probe_gpus() -> tuple[GPUDevice, ...]:
    out = _run_capture(
        (
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        )
    )
    if not out:
        return ()
    devices: list[GPUDevice] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        try:
            devices.append(
                GPUDevice(
                    index=int(parts[0]),
                    name=parts[1],
                    total_mib=int(float(parts[2])),
                    free_mib=int(float(parts[3])),
                )
            )
        except ValueError:
            continue
    return tuple(devices)


def current_vram_used_mib() -> int | None:
    out = _run_capture(
        (
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        )
    )
    if not out:
        return None
    total = 0
    found = False
    for line in out.splitlines():
        try:
            total += int(float(line.strip()))
            found = True
        except ValueError:
            continue
    return total if found else None


def probe_host_ram_mib() -> tuple[int, int]:
    if sys.platform.startswith("linux"):
        vals: dict[str, int] = {}
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if ":" not in line:
                    continue
                k, rest = line.split(":", 1)
                vals[k] = int(rest.strip().split()[0]) // 1024
        except (OSError, ValueError, IndexError):
            pass
        if vals.get("MemTotal"):
            return vals["MemTotal"], vals.get("MemAvailable", vals.get("MemFree", 0))
    return 0, 0


def probe_system(override_threads: int | None = None) -> SystemProbe:
    gpus = probe_gpus()
    ram_total, ram_avail = probe_host_ram_mib()
    logical = max(1, os.cpu_count() or 1)
    # Physical core estimate (HT/SMT on x86_64): half logical cores, clamped 4..16 unless tiny CPU.
    rec_threads = override_threads if override_threads and override_threads > 0 else max(
        1, min(16, max(4, logical // 2)) if logical >= 4 else logical
    )
    return SystemProbe(
        gpus=gpus,
        ram_total_mib=ram_total,
        ram_avail_mib=ram_avail,
        logical_cpus=logical,
        recommended_threads=rec_threads,
    )


def locate_ese_binary(explicit: str | None = None) -> Path:
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file():
            return path.resolve()
        raise FileNotFoundError(f"ESE binary not found: {path}")
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / ("ese.cmd" if os.name == "nt" else "ese"),
        Path.home() / ".local/bin/ese",
        Path.home() / "bin/ese",
    ]
    found_in_path = shutil.which("ese")
    if found_in_path:
        candidates.append(Path(found_in_path))
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate `ese` launcher. Pass --ese /path/to/ese or add `ese` to PATH."
    )


def locate_server_binary(explicit: str | None = None, ese_binary: Path | None = None) -> Path | None:
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file():
            return path.resolve()
        raise FileNotFoundError(f"llama-server binary not found: {path}")
    env_bin = os.environ.get("ESE_SERVER")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin).resolve()
    roots: list[Path] = [Path(__file__).resolve().parent.parent]
    if ese_binary is not None:
        roots.append(ese_binary.resolve().parent)
    roots.append(Path.home() / ".local/share/ese-studio/ese")
    # Prefer CUDA release builds before generic build/bin
    rel_paths = (
        Path("build_cuda_release/bin") / exe_name,
        Path("build_cuda/bin") / exe_name,
        Path("build/bin") / exe_name,
        Path("bin") / exe_name,
    )
    for root in roots:
        for rel in rel_paths:
            cand = root / rel
            if cand.is_file():
                return cand.resolve()
    in_path = shutil.which(exe_name)
    return Path(in_path).resolve() if in_path else None


def probe_model(model_path: Path, ese_binary: Path, server_binary: Path | None = None) -> ModelProbe:
    path = model_path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Model file does not exist: {path}")
    size_bytes = path.stat().st_size
    arch = ""
    is_moe = False
    trained_ctx: int | None = None
    name = path.stem

    # Use `ese plan --json` to reuse exact GGUF shard + metadata inspection.
    plan_cmd = [str(ese_binary), "plan", str(path), "--json"]
    if server_binary is not None:
        plan_cmd.extend(["--binary", str(server_binary)])
    proc = subprocess.run(
        plan_cmd,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )
    if proc.returncode == 0:
        try:
            payload = json.loads(proc.stdout)
            model_info = payload.get("model", {})
            arch = str(model_info.get("architecture") or "").lower()
            is_moe = bool(model_info.get("is_moe", False))
            if model_info.get("total_bytes"):
                size_bytes = int(model_info["total_bytes"])
            if model_info.get("name"):
                name = str(model_info["name"])
        except (ValueError, KeyError, TypeError):
            pass

    lower_hint = f"{arch} {name} {path.name}".lower()
    is_qwen4 = any(
        tok in lower_hint for tok in ("qwen4", "qwen4exp", "qwen4moe", "qwen4air", "alembic")
    )
    if not is_moe and any(tok in lower_hint for tok in ("moe", "a3b", "a2b", "mixtral", "deepseek", "qwen4")):
        is_moe = True
    # Qwen4 GGUFs include per-layer token embeddings (~10-11 GiB on 35B) that live in host mmap
    # when --ese-ple-mode mmap is enabled, PLUS token_embd (~0.6 GiB) can stay on CPU.
    est_gpu_bytes = int(size_bytes * 0.64) if (is_qwen4 and size_bytes > 18 * GIB) else size_bytes
    has_mtp = is_qwen4 or "mtp" in lower_hint

    return ModelProbe(
        path=path,
        size_bytes=size_bytes,
        architecture=arch or "unknown",
        is_moe=is_moe,
        is_qwen4=is_qwen4,
        has_mtp=has_mtp,
        est_gpu_bytes=est_gpu_bytes,
        trained_context=trained_ctx,
        name=name,
    )


def _compute_tensor_split_variants(
    gpus: Sequence[GPUDevice], *, last_gpu_reserve_mib: int = 0
) -> list[tuple[str, str]]:
    """Return (tag, split_str) variants for heterogeneous multi-GPU rigs.

    In layer-split mode, the last GPU carries the output/lm_head layer, larger
    logits compute buffer (~1 GiB), and optional MTP head/KV. Subtracting
    `last_gpu_reserve_mib` from the final GPU prevents CUDA-graph OOMs on the
    last card while keeping earlier cards well-utilized.
    """
    if len(gpus) < 2:
        return []
    eff = [max(256, g.free_mib) for g in gpus]
    if last_gpu_reserve_mib > 0:
        eff[-1] = max(256, eff[-1] - last_gpu_reserve_mib)
    eff_sum = max(1, sum(eff))
    balanced = ",".join(str(max(1, round(100 * v / eff_sum))) for v in eff)
    variants: list[tuple[str, str]] = [("balanced", balanced)]

    # Also emit raw free-VRAM proportional split if meaningfully different
    raw_sum = max(1, sum(max(256, g.free_mib) for g in gpus))
    prop = ",".join(str(max(1, round(100 * max(256, g.free_mib) / raw_sum))) for g in gpus)
    if prop != balanced:
        variants.append(("raw-prop", prop))
    return variants


def _estimate_resident_expert_cache_mib(system: SystemProbe, model: ModelProbe, context: int, kv_type: str) -> int:
    """Estimate a safe per-GPU/total --expert-vram-cache-mib budget for resident + -ot exps=CPU."""
    if not system.gpus:
        return 0
    # Dense weights + KV cache budget heuristic: leave ~2.2-3.5 GiB headroom per GPU for dense/KV/graph
    # on large single GPUs, or scale conservatively on smaller 8-10 GB cards.
    kv_mult = {
        "f16": 1.0,
        "q8_0": 0.55,
        "q4_0": 0.32,
        "turbo4_0": 0.28,
        "bc5_tmu": 0.28,
        "turbo3_tcq": 0.22,
        "bc6h": 0.21,
    }.get(kv_type, 0.55)
    est_kv_mib = int((context / 32768.0) * 1400 * kv_mult)
    total_free = system.free_vram_mib
    dense_reserve = min(int(model.size_bytes / MIB * 0.28), int(total_free * 0.45))
    safety = 1536 * len(system.gpus)
    avail_for_cache = max(0, total_free - dense_reserve - est_kv_mib - safety)
    per_gpu_cap = max(0, avail_for_cache // max(1, len(system.gpus)))
    # Round down to 512 MiB step
    return (per_gpu_cap // 512) * 512


def build_candidate_matrix(
    system: SystemProbe,
    model: ModelProbe,
    *,
    mode: str = "standard",
    objective: str = "max-throughput",
    contexts: Sequence[int] = (65536,),
    slots_list: Sequence[int] = (1,),
    kv_types: Sequence[str] | None = None,
    threads: int | None = None,
    include_swa_compress: bool = True,
    include_dosa_pp_fast: bool = False,
    include_sam: bool = False,
    extra_native_args: Sequence[str] = (),
) -> list[TunerCandidate]:
    """Generate a high-signal, deduplicated candidate matrix."""
    t_base = threads if threads and threads > 0 else system.recommended_threads
    if kv_types:
        kvs = list(kv_types)
    elif mode == "quick":
        kvs = ["f16", "q8_0"]
    elif mode == "thorough":
        kvs = ["f16", "q8_0", "q4_0", "turbo4_0"]
    else:
        kvs = ["f16", "q8_0", "q4_0"]

    split_variants = _compute_tensor_split_variants(
        system.gpus, last_gpu_reserve_mib=1280 if model.has_mtp else 900
    )
    qwen4_ple_native: tuple[str, ...] = (
        ("--ese-ple-mode", "mmap", "--ese-ple-cache-mib", "256") if model.is_qwen4 else ()
    )
    extra_tail = tuple(extra_native_args)
    fits_all_gpu = bool(system.gpus) and (model.est_gpu_bytes <= int(system.free_vram_mib * MIB * 0.94))
    primary_split = split_variants[0][1] if split_variants else None
    mtp_split_variants = _compute_tensor_split_variants(system.gpus, last_gpu_reserve_mib=1536)
    mtp_split = mtp_split_variants[0][1] if mtp_split_variants else primary_split

    candidates: list[TunerCandidate] = []
    seen_keys: set[tuple[Any, ...]] = set()

    def add_candidate(cand: TunerCandidate) -> None:
        key = (
            cand.policy,
            cand.context,
            cand.slots,
            cand.kv_type,
            cand.batch_size,
            cand.ubatch_size,
            cand.threads,
            cand.ese_args,
            cand.native_args,
        )
        if key not in seen_keys:
            seen_keys.add(key)
            candidates.append(cand)

    idx = 0
    for ctx in contexts:
        for slots in slots_list:
            # 0. All-GPU Resident Champion Path (when active GPU weights fit in total free VRAM,
            #    e.g., Qwen4-35B with --ese-ple-mode mmap + -ot token_embd.weight=CPU across 24-26 GB VRAM).
            if fits_all_gpu:
                res_kvs = ["q4_0"] if mode == "quick" else [kv for kv in ("q4_0", "q8_0", "f16") if kv in kvs] or ["q4_0"]
                for kv in res_kvs:
                    split_args: tuple[str, ...] = ("--tensor-split", primary_split) if primary_split else ()
                    use_sparse_fkv = ctx >= 131072
                    fkv_ese: tuple[str, ...] = (
                        ("--flash-kv-stream", "--flash-kv-sparse") if use_sparse_fkv else ("--no-auto-flash-kv",)
                    )
                    idx_native: tuple[str, ...] = ("--indexer-cache-type-k", "q8_0") if (use_sparse_fkv and model.is_qwen4) else ()
                    base_res_native = (
                        "-ot", "token_embd.weight=CPU",
                        "--no-warmup",
                        *qwen4_ple_native,
                        *idx_native,
                        *extra_tail,
                    )
                    # Standard All-GPU Resident (ub=1024, b=4096)
                    idx += 1
                    add_candidate(
                        TunerCandidate(
                            id=f"allgpu-{idx}",
                            label=f"All-GPU Resident · c={ctx} np={slots} kv={kv} ub=1024",
                            policy="resident",
                            context=ctx,
                            slots=slots,
                            kv_type=kv,
                            batch_size=4096,
                            ubatch_size=1024,
                            threads=t_base,
                            ese_args=("--gpu-layers", "99", *split_args, *fkv_ese, "--jinja"),
                            native_args=base_res_native,
                            notes="All layers on GPU (token_embd CPU + PLE mmap), high-throughput ub=1024",
                        )
                    )
                    # All-GPU Resident + Wave-5 GPU MTP4 speculative decode (massive 1.7-2.2x boost on Qwen4!)
                    if model.has_mtp and slots == 1:
                        mtp_split_args: tuple[str, ...] = ("--tensor-split", mtp_split) if mtp_split else ()
                        idx += 1
                        add_candidate(
                            TunerCandidate(
                                id=f"allgpu-mtp4-{idx}",
                                label=f"All-GPU Resident+MTP4 · c={ctx} kv={kv} ub=1024",
                                policy="resident",
                                context=ctx,
                                slots=1,
                                kv_type=kv,
                                batch_size=4096,
                                ubatch_size=1024,
                                threads=t_base,
                                ese_args=("--gpu-layers", "99", *mtp_split_args, *fkv_ese, "--jinja"),
                                native_args=(
                                    "--spec-type", "mtp:n_max=4,p_min=0.45",
                                    "--spec-ckpt-mode", "per-step",
                                    *base_res_native,
                                ),
                                notes="All-GPU resident + Wave-5 GPU MTP4 speculative drafting (1-slot champion)",
                            )
                        )
                        if include_sam:
                            idx += 1
                            add_candidate(
                                TunerCandidate(
                                    id=f"allgpu-sam-mtp4-{idx}",
                                    label=f"All-GPU SAM->MTP4 · c={ctx} kv={kv} ub=1024",
                                    policy="resident",
                                    context=ctx,
                                    slots=1,
                                    kv_type=kv,
                                    batch_size=4096,
                                    ubatch_size=1024,
                                    threads=t_base,
                                    ese_args=("--gpu-layers", "99", *mtp_split_args, *fkv_ese, "--jinja"),
                                    native_args=(
                                        "--spec-type", "sam:n_max=6,n_min=2",
                                        "--spec-type", "mtp:n_max=4,p_min=0.45",
                                        "--spec-ckpt-mode", "per-step",
                                        *base_res_native,
                                    ),
                                    notes="Two-stage SAM -> MTP4 speculative drafting on All-GPU resident",
                                )
                            )
                    # If heterogeneous 3-GPU, also test GPU0-headroom split (e.g., 29,35,36) in standard/thorough
                    if len(system.gpus) == 3 and mode in ("standard", "thorough") and model.has_mtp and slots == 1 and kv == res_kvs[0]:
                        idx += 1
                        add_candidate(
                            TunerCandidate(
                                id=f"allgpu-mtp4-split29-{idx}",
                                label=f"All-GPU+MTP4 (split 29,35,36) · c={ctx} kv={kv}",
                                policy="resident",
                                context=ctx,
                                slots=1,
                                kv_type=kv,
                                batch_size=4096,
                                ubatch_size=1024,
                                threads=t_base,
                                ese_args=("--gpu-layers", "99", "--tensor-split", "29,35,36", *fkv_ese, "--jinja"),
                                native_args=(
                                    "--spec-type", "mtp:n_max=4,p_min=0.45",
                                    "--spec-ckpt-mode", "per-step",
                                    *base_res_native,
                                ),
                                notes="Heterogeneous 3-GPU headroom-balanced split + MTP4",
                            )
                        )

            # 1. ESE Auto Planner baseline across KV types
            for kv in kvs:
                idx += 1
                add_candidate(
                    TunerCandidate(
                        id=f"auto-{idx}",
                        label=f"ESE Auto · c={ctx} np={slots} kv={kv}",
                        policy="auto",
                        context=ctx,
                        slots=slots,
                        kv_type=kv,
                        batch_size=512,
                        ubatch_size=512,
                        threads=t_base,
                        ese_args=("--jinja",),
                        native_args=("--no-warmup", *qwen4_ple_native, *extra_tail),
                        notes="Baseline ESE planner auto-fit",
                    )
                )

            # 2. MoE Fast Offload Path: Resident dense on GPU + CPU experts + manual expert VRAM cache
            # Directly captures the proven 40+ tok/s single-GPU recipe (with optional --swa-compress for 1-slot)!
            # Note: on Qwen4 hybrid DeltaNet+QSA models, use `--cpu-moe` (not raw `-ot exps=CPU`) to avoid
            # overriding non-FFN expert tensors.
            if model.is_moe and system.gpus:
                fast_kvs = ["f16"] if mode == "quick" else [kv for kv in ("f16", "q8_0") if kv in kvs] or [kvs[0]]
                cpu_exps_flags = ("--cpu-moe",) if model.is_qwen4 else ("-ot", "exps=CPU")
                for kv in fast_kvs:
                    est_cache = _estimate_resident_expert_cache_mib(system, model, ctx, kv)
                    cache_grid = [est_cache] if est_cache >= 1024 else [2048]
                    if mode == "thorough" and est_cache >= 2048:
                        cache_grid = sorted({max(1024, est_cache - 1024), est_cache, est_cache + 1024})
                    for cache_mib in cache_grid:
                        native = [
                            *cpu_exps_flags,
                            "--expert-vram-cache-mib", str(cache_mib),
                            "--no-warmup",
                            *qwen4_ple_native,
                            *extra_tail,
                        ]
                        idx += 1
                        add_candidate(
                            TunerCandidate(
                                id=f"resident-exps-{idx}",
                                label=f"Resident+ExpsCPU · c={ctx} np={slots} kv={kv} cache={cache_mib}M",
                                policy="resident",
                                context=ctx,
                                slots=slots,
                                kv_type=kv,
                                batch_size=512,
                                ubatch_size=512,
                                threads=t_base,
                                ese_args=("--gpu-layers", "99", "--no-auto-flash-kv", "--jinja"),
                                native_args=tuple(native),
                                notes="Dense layers resident on GPU, experts on CPU + adaptive VRAM cache",
                            )
                        )
                        # Single-slot SWA KV compression variant (e.g., Qwen4 / Gemma / hybrid SWA)
                        if include_swa_compress and slots == 1:
                            idx += 1
                            add_candidate(
                                TunerCandidate(
                                    id=f"resident-exps-swa-{idx}",
                                    label=f"Resident+ExpsCPU+SWA · c={ctx} kv={kv} cache={cache_mib}M",
                                    policy="resident",
                                    context=ctx,
                                    slots=1,
                                    kv_type=kv,
                                    batch_size=512,
                                    ubatch_size=512,
                                    threads=t_base,
                                    ese_args=("--gpu-layers", "99", "--no-auto-flash-kv", "--jinja"),
                                    native_args=tuple([*native, "--swa-compress"]),
                                    notes="Resident dense + CPU experts + SWA KV compression (1-slot)",
                                )
                            )

                # 3. Cache policy with adaptive VRAM expert cache & larger batch prefill
                if mode in ("standard", "thorough"):
                    for batch_sz in ([512, 1024] if mode == "thorough" else [512]):
                        kv_pick = "f16" if "f16" in kvs else kvs[0]
                        idx += 1
                        add_candidate(
                            TunerCandidate(
                                id=f"cache-{idx}",
                                label=f"Cache Policy · c={ctx} np={slots} kv={kv_pick} b={batch_sz}",
                                policy="cache",
                                context=ctx,
                                slots=slots,
                                kv_type=kv_pick,
                                batch_size=batch_sz,
                                ubatch_size=min(batch_sz, 512),
                                threads=t_base,
                                ese_args=("--jinja",),
                                native_args=(*qwen4_ple_native, *extra_tail),
                                notes="Bounded RAM expert cache + adaptive per-GPU VRAM cache",
                            )
                        )

            # 4. Multi-GPU heterogeneous tensor-split sweep
            if len(split_variants) >= 2 and mode in ("standard", "thorough"):
                for tag, split_str in split_variants[1:]:
                    kv_pick = "f16" if "f16" in kvs else kvs[0]
                    idx += 1
                    add_candidate(
                        TunerCandidate(
                            id=f"split-{tag}-{idx}",
                            label=f"Multi-GPU Split ({split_str}) · c={ctx} np={slots} kv={kv_pick}",
                            policy="auto",
                            context=ctx,
                            slots=slots,
                            kv_type=kv_pick,
                            batch_size=512,
                            ubatch_size=512,
                            threads=t_base,
                            ese_args=("--tensor-split", split_str, "--jinja"),
                            native_args=(*qwen4_ple_native, *extra_tail),
                            notes=f"Heterogeneous multi-GPU split ({tag})",
                        )
                    )

            # 5. Optional DoSA++ fast mode (Qwen4 QSA / DeepSeek DSA sparse attention)
            if include_dosa_pp_fast and (model.is_qwen4 or "deepseek" in model.architecture):
                kv_pick = "f16" if "f16" in kvs else kvs[0]
                idx += 1
                add_candidate(
                    TunerCandidate(
                        id=f"dosapp-{idx}",
                        label=f"DoSA++ Fast · c={ctx} np={slots} kv={kv_pick}",
                        policy="auto",
                        context=ctx,
                        slots=slots,
                        kv_type=kv_pick,
                        batch_size=512,
                        ubatch_size=512,
                        threads=t_base,
                        ese_args=("--jinja",),
                        native_args=("--dosa-pp-fast", *qwen4_ple_native, *extra_tail),
                        notes="Opt-in DoSA++ fast sparse indexer scan",
                    )
                )

            # 6. Optional SAM self-speculative drafting
            if include_sam:
                kv_pick = "f16" if "f16" in kvs else kvs[0]
                idx += 1
                add_candidate(
                    TunerCandidate(
                        id=f"sam-{idx}",
                        label=f"SAM Self-Spec · c={ctx} np={slots} kv={kv_pick}",
                        policy="auto",
                        context=ctx,
                        slots=slots,
                        kv_type=kv_pick,
                        batch_size=512,
                        ubatch_size=512,
                        threads=t_base,
                        ese_args=("--jinja",),
                        native_args=("--spec-type", "sam:n_max=6,n_min=2", *qwen4_ple_native, *extra_tail),
                        notes="0-VRAM Suffix Automaton self-speculative decoding",
                    )
                )

    return candidates


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_get_json(url: str, timeout: float = 3.0) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None
    return None


def _http_post_json(url: str, body: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)


def _terminate_process(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name != "nt":
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=8.0)
    except subprocess.TimeoutExpired:
        try:
            if os.name != "nt":
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except OSError:
            proc.kill()
        proc.wait(timeout=5.0)


def run_candidate_trial(
    ese_binary: Path,
    model_path: Path,
    candidate: TunerCandidate,
    *,
    server_binary: Path | None = None,
    prompt: str = DEFAULT_PROMPT,
    n_predict: int = 96,
    repetitions: int = 2,
    startup_timeout: float = 180.0,
    request_timeout: float = 180.0,
    log_dir: Path | None = None,
) -> TrialMeasurement:
    started = time.perf_counter()
    port = _free_port()
    cmd = [
        str(ese_binary),
        *candidate.full_ese_args(model_path, host="127.0.0.1", port=port, server_binary=server_binary),
    ]
    log_file_path = (log_dir / f"{candidate.id}.log") if log_dir else None

    result = TrialMeasurement(
        candidate_id=candidate.id,
        label=candidate.label,
        policy=candidate.policy,
        context=candidate.context,
        slots=candidate.slots,
        kv_type=candidate.kv_type,
        batch_size=candidate.batch_size,
        ubatch_size=candidate.ubatch_size,
        threads=candidate.threads,
        flags=candidate.flags_for_profile(),
        stable=False,
        notes=candidate.notes,
    )

    log_handle = None
    proc: subprocess.Popen[Any] | None = None
    try:
        if log_file_path:
            log_file_path.parent.mkdir(parents=True, exist_ok=True)
            log_handle = log_file_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            stdout=log_handle or subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            start_new_session=(os.name != "nt"),
        )
        health_url = f"http://127.0.0.1:{port}/health"
        t_wait = time.perf_counter()
        ready = False
        peak_vram = current_vram_used_mib() or 0
        while time.perf_counter() - t_wait < startup_timeout:
            if proc.poll() is not None:
                err_tail = ""
                if log_file_path and log_file_path.is_file():
                    lines = log_file_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    err_tail = " | ".join(lines[-4:])
                result.error = f"server exited rc={proc.returncode}: {err_tail[:260]}"
                return result
            health = _http_get_json(health_url, timeout=2.0)
            if health and health.get("status") in ("ok", "ready"):
                ready = True
                break
            v = current_vram_used_mib()
            if v is not None:
                peak_vram = max(peak_vram, v)
            time.sleep(0.5)

        if not ready:
            result.error = f"server health check timed out after {startup_timeout:.0f}s"
            return result

        result.startup_seconds = round(time.perf_counter() - t_wait, 2)
        comp_url = f"http://127.0.0.1:{port}/completion"

        # Warmup (short)
        _http_post_json(
            comp_url,
            {"prompt": "Hello", "n_predict": 8, "temperature": 0.0, "cache_prompt": False},
            timeout=request_timeout,
        )

        tg_samples: list[float] = []
        pp_samples: list[float] = []
        ttft_samples: list[float] = []
        for _ in range(max(1, repetitions)):
            t_req = time.perf_counter()
            resp = _http_post_json(
                comp_url,
                {
                    "prompt": prompt,
                    "n_predict": n_predict,
                    "temperature": 0.0,
                    "cache_prompt": False,
                },
                timeout=request_timeout,
            )
            wall = time.perf_counter() - t_req
            v = current_vram_used_mib()
            if v is not None:
                peak_vram = max(peak_vram, v)
            timings = resp.get("timings", {}) if isinstance(resp, dict) else {}
            tg = timings.get("predicted_per_second")
            pp = timings.get("prompt_per_second")
            prompt_ms = timings.get("prompt_ms")
            if tg is None and timings.get("predicted_n") and timings.get("predicted_ms"):
                tg = float(timings["predicted_n"]) / (float(timings["predicted_ms"]) / 1000.0)
            if tg is None and wall > 0:
                tokens_pred = resp.get("tokens_predicted", n_predict)
                tg = float(tokens_pred) / wall
            if tg is not None and tg > 0:
                tg_samples.append(float(tg))
            if pp is not None and pp > 0:
                pp_samples.append(float(pp))
            if prompt_ms is not None and prompt_ms >= 0:
                ttft_samples.append(float(prompt_ms))

        if not tg_samples:
            result.error = "no valid throughput samples returned"
            return result

        result.stable = True
        result.tg_tps = round(statistics.median(tg_samples), 2)
        result.pp_tps = round(statistics.median(pp_samples), 1) if pp_samples else None
        result.ttft_ms = round(statistics.median(ttft_samples), 1) if ttft_samples else None
        result.peak_vram_mib = peak_vram if peak_vram > 0 else None
        return result
    except Exception as exc:
        result.error = str(exc)[:300]
        return result
    finally:
        if proc is not None:
            _terminate_process(proc)
        if log_handle is not None:
            log_handle.close()
        result.elapsed_seconds = round(time.perf_counter() - started, 2)


def score_measurement(m: TrialMeasurement, objective: str) -> tuple[float, ...]:
    if not m.stable:
        return (-1.0,)
    tg = m.tg_tps or 0.0
    pp = m.pp_tps or 0.0
    if objective == "max-context":
        return (float(m.context), tg, pp)
    if objective == "max-concurrency":
        return (float(m.slots), tg, pp)
    if objective == "balanced":
        kv_bonus = {
            "turbo3_tcq": 1.04,
            "turbo4_0": 1.03,
            "bc5_tmu": 1.03,
            "q4_0": 1.02,
            "q8_0": 1.0,
            "f16": 0.96,
        }.get(
            m.kv_type, 1.0
        )
        return (tg * kv_bonus + 0.02 * pp, float(m.context))
    # Default: max-throughput
    return (tg, pp, float(m.context))


def format_launch_profile_txt(
    winner: TrialMeasurement,
    model: ModelProbe,
    system: SystemProbe,
    objective: str,
) -> str:
    gpu_desc = ", ".join(f"{g.name} ({g.total_mib} MiB)" for g in system.gpus) or "CPU-only"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# ESE Launch Profile — {model.name}",
        f"# Generated by scripts/ese_auto_tuner.py ({now})",
        f"# Hardware: {gpu_desc} | RAM: {system.ram_total_mib} MiB | Objective: {objective}",
        f"# Measured: tg={winner.tg_tps or 0:.2f} tok/s | pp={winner.pp_tps or 0:.1f} tok/s | peak_vram={winner.peak_vram_mib or 0} MiB",
        "# Edit any flag below freely (lines starting with # are comments; native llama-server flags follow --).",
        shlex.join(winner.flags),
        "",
    ]
    return "\n".join(lines)


def _parse_int_list(raw: str) -> list[int]:
    vals: list[int] = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        v = int(p)
        if v <= 0:
            raise ValueError(f"Expected positive integer, got {p!r}")
        if v not in vals:
            vals.append(v)
    return vals


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ese_auto_tuner.py",
        description="Repeatable ESE model sweeper & editable .launch.txt profile generator.",
    )
    p.add_argument("model", type=Path, help="Path to GGUF model (or first shard)")
    p.add_argument("--ese", help="Path to ese launcher binary (auto-detected if omitted)")
    p.add_argument("--binary", help="Path to llama-server binary (auto-detected from build_cuda_release/build if omitted)")
    p.add_argument("--mode", choices=("quick", "standard", "thorough"), default="standard")
    p.add_argument(
        "--objective",
        choices=("max-throughput", "balanced", "max-context", "max-concurrency"),
        default="max-throughput",
    )
    p.add_argument(
        "--contexts",
        default="65536",
        help="Comma-separated context sizes to test (e.g. 65536,131072)",
    )
    p.add_argument(
        "--slots",
        default="1",
        help="Comma-separated slot counts to test (e.g. 1,2,4)",
    )
    p.add_argument(
        "--kv-types",
        help="Optional comma-separated KV types (e.g. f16,q8_0,q4_0,turbo4_0,bc5_tmu)",
    )
    p.add_argument("--threads", type=int, help="Override CPU thread count (-t)")
    p.add_argument("--n-predict", type=int, default=96, help="Tokens generated per trial")
    p.add_argument("--reps", type=int, default=2, help="Repetitions per trial (median reported)")
    p.add_argument("--startup-timeout", type=float, default=180.0)
    p.add_argument("--request-timeout", type=float, default=180.0)
    p.add_argument("--no-swa-compress", action="store_true", help="Skip --swa-compress candidates")
    p.add_argument("--include-dosa-pp-fast", action="store_true", help="Include --dosa-pp-fast candidates")
    p.add_argument("--include-sam", action="store_true", help="Include SAM self-speculative candidates")
    p.add_argument("--extra-native", default="", help="Extra native llama-server flags appended to every trial")
    p.add_argument("--out-json", type=Path, help="Path to write full JSON results")
    p.add_argument("--out-flags", type=Path, help="Path to write winning editable .launch.txt profile")
    p.add_argument("--log-dir", type=Path, help="Directory for per-trial server logs")
    p.add_argument("--dry-run", action="store_true", help="Print candidate matrix without launching servers")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    ese_binary = locate_ese_binary(args.ese)
    server_binary = locate_server_binary(args.binary, ese_binary=ese_binary)
    system = probe_system(override_threads=args.threads)
    model = probe_model(args.model, ese_binary, server_binary=server_binary)
    contexts = _parse_int_list(args.contexts)
    slots_list = _parse_int_list(args.slots)
    kv_types = [k.strip() for k in args.kv_types.split(",") if k.strip()] if args.kv_types else None
    extra_native = tuple(shlex.split(args.extra_native)) if args.extra_native.strip() else ()

    candidates = build_candidate_matrix(
        system,
        model,
        mode=args.mode,
        objective=args.objective,
        contexts=contexts,
        slots_list=slots_list,
        kv_types=kv_types,
        threads=args.threads,
        include_swa_compress=not args.no_swa_compress,
        include_dosa_pp_fast=args.include_dosa_pp_fast,
        include_sam=args.include_sam,
        extra_native_args=extra_native,
    )

    if args.dry_run:
        payload = {
            "dry_run": True,
            "ese_binary": str(ese_binary),
            "model": {
                "name": model.name,
                "path": str(model.path),
                "size_gib": round(model.size_bytes / GIB, 2),
                "architecture": model.architecture,
                "is_moe": model.is_moe,
                "is_qwen4": model.is_qwen4,
            },
            "system": {
                "gpus": [dataclasses.asdict(g) for g in system.gpus],
                "ram_total_mib": system.ram_total_mib,
                "ram_avail_mib": system.ram_avail_mib,
                "logical_cpus": system.logical_cpus,
                "recommended_threads": system.recommended_threads,
            },
            "candidate_count": len(candidates),
            "candidates": [
                {
                    "id": c.id,
                    "label": c.label,
                    "flags": c.flags_for_profile(),
                    "cli": shlex.join([str(ese_binary), *c.full_ese_args(model.path)]),
                    "notes": c.notes,
                }
                for c in candidates
            ],
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"=== ESE Auto-Tuner DRY RUN ({len(candidates)} candidates) ===")
            print(f"Model : {model.name} ({model.architecture}, {model.size_bytes / GIB:.2f} GiB, MoE={model.is_moe})")
            gpu_summary = ", ".join(f"[{g.index}] {g.name} ({g.free_mib}/{g.total_mib} MiB free)" for g in system.gpus)
            print(f"GPUs  : {gpu_summary or 'CPU-only'}")
            print(f"Host  : {system.ram_avail_mib}/{system.ram_total_mib} MiB RAM | {system.logical_cpus} CPUs (t={system.recommended_threads})")
            print("-" * 88)
            for idx, c in enumerate(candidates, 1):
                print(f"[{idx:02d}] {c.label}")
                print(f"     flags: {shlex.join(c.flags_for_profile())}")
        return 0

    print(f"=== ESE Repeatable Auto-Tuner ({len(candidates)} candidates · mode={args.mode} · objective={args.objective}) ===", flush=True)
    print(f"Model : {model.name} ({model.architecture}, {model.size_bytes / GIB:.2f} GiB)", flush=True)
    for g in system.gpus:
        print(f"GPU {g.index} : {g.name} ({g.free_mib}/{g.total_mib} MiB free)", flush=True)
    print(f"ESE   : {ese_binary}", flush=True)

    log_dir = args.log_dir or (Path.home() / ".cache/ese/auto-tuner-logs" / datetime.now().strftime("%Y%m%d-%H%M%S"))
    measurements: list[TrialMeasurement] = []

    for idx, cand in enumerate(candidates, 1):
        print(f"\n[{idx}/{len(candidates)}] Testing {cand.label} ...", flush=True)
        print(f"  flags: {shlex.join(cand.flags_for_profile())}", flush=True)
        m = run_candidate_trial(
            ese_binary,
            model.path,
            cand,
            server_binary=server_binary,
            n_predict=args.n_predict,
            repetitions=args.reps,
            startup_timeout=args.startup_timeout,
            request_timeout=args.request_timeout,
            log_dir=log_dir,
        )
        measurements.append(m)
        if m.stable:
            print(
                f"  -> OK | tg={m.tg_tps:.2f} tok/s | pp={m.pp_tps or 0:.1f} tok/s | "
                f"ttft={m.ttft_ms or 0:.0f} ms | peak_vram={m.peak_vram_mib or 0} MiB | {m.elapsed_seconds:.1f}s",
                flush=True,
            )
        else:
            print(f"  -> FAIL ({m.elapsed_seconds:.1f}s): {m.error}", flush=True)

        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps(
                    {
                        "model": str(model.path),
                        "objective": args.objective,
                        "mode": args.mode,
                        "results": [dataclasses.asdict(x) for x in measurements],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    ranked = sorted(measurements, key=lambda x: score_measurement(x, args.objective), reverse=True)
    stable_ranked = [m for m in ranked if m.stable]

    print("\n=== RANKED RESULTS ===", flush=True)
    print(f"{'Rank':<5} {'Status':<6} {'tg tok/s':>9} {'pp tok/s':>9} {'VRAM MiB':>9}  Label", flush=True)
    print("-" * 88, flush=True)
    for rank, m in enumerate(ranked, 1):
        status = "OK" if m.stable else "FAIL"
        tg_s = f"{m.tg_tps:.2f}" if m.tg_tps is not None else "—"
        pp_s = f"{m.pp_tps:.1f}" if m.pp_tps is not None else "—"
        vr_s = str(m.peak_vram_mib) if m.peak_vram_mib is not None else "—"
        print(f"#{rank:<4} {status:<6} {tg_s:>9} {pp_s:>9} {vr_s:>9}  {m.label}", flush=True)

    if not stable_ranked:
        print("\nERROR: No candidate completed cleanly. Check logs in:", log_dir, file=sys.stderr)
        return 2

    winner = stable_ranked[0]
    flags_txt = format_launch_profile_txt(winner, model, system, args.objective)
    out_flags = args.out_flags or (model.path.with_suffix(".launch.txt"))
    out_flags.parent.mkdir(parents=True, exist_ok=True)
    out_flags.write_text(flags_txt, encoding="utf-8")

    print(f"\nWINNER: {winner.label}")
    print(f"  tg={winner.tg_tps:.2f} tok/s | pp={winner.pp_tps or 0:.1f} tok/s | flags saved to: {out_flags}")
    print(f"  Flags: {shlex.join(winner.flags)}")
    summary = {
        "winner": dataclasses.asdict(winner),
        "flags_path": str(out_flags),
        "json_path": str(args.out_json) if args.out_json else None,
    }
    print(f"ESE_TUNER_RESULT_JSON:{json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
