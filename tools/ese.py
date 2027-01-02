#!/usr/bin/env python3
"""Unified launcher and memory planner for Expert Streaming Engine.

The launcher is intentionally standard-library only. It chooses one of the
native execution paths that this branch actually exposes:

* resident: ordinary GPU offload / native auto-fit;
* hybrid: dense tensors on GPU with routed experts on CPU, optionally keeping
  a user-selected MoE tail on GPU;
* cache: bounded RAM expert leases feeding the adaptive per-device VRAM cache;
* stream: the same hierarchy with deferred source residency and explicit
  storage I/O.

``ese plan`` always prints the exact environment and native command. Native
llama-server options can be appended after ``--``.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import dataclasses
import glob
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Sequence

from tools.hardware_profile import (
    HardwareProfileError,
    build_hardware_profile,
    collect_hardware_identity,
    cuda_device_uuids,
    cuda_driver_and_compute_capabilities,
    default_profile_path,
    hardware_fingerprint,
    load_hardware_profile,
    planner_profile_reasons,
    save_hardware_profile,
    stale_profile_reasons,
    vulkan_devices,
)

GIB = 1024**3
MIB = 1024**2
DEFAULT_HARDWARE_BENCH = Path("build/bin") / (
    "ese-hardware-bench.exe" if os.name == "nt" else "ese-hardware-bench"
)
KNOWN_KV_TYPES = ("auto", "f16", "q8_0", "q4_0", "turbo4_0", "turbo3_tcq", "bc5_tmu", "bc6h")
POLICIES = ("auto", "resident", "hybrid", "cache", "stream")
HYBRID_VERIFICATION_VERSION = 4
HYBRID_MAX_CALIBRATION_DRIFT = 4.0
# Packaged CUDA binaries are built with CUDA 12.x for sm_75+ (75-real;86-real;86-virtual).
DEFAULT_MIN_CUDA_DRIVER_VERSION = 12000
DEFAULT_MIN_CUDA_COMPUTE_CAPABILITY = (7, 5)


def default_hybrid_verification_path() -> Path:
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_root / "ese" / "hybrid-verifications.json"


class ESEError(RuntimeError):
    """Actionable launcher error."""


@dataclasses.dataclass(frozen=True)
class GPUInfo:
    index: int
    name: str
    total_bytes: int
    free_bytes: int
    uuid: str = ""
    nvml_index: int | None = None
    backend: str = "cuda"
    device_type: str = "discrete"
    vendor: str = "nvidia"
    max_storage_buffer_range: int = 0
    bc5_tmu_capable: bool = False
    estimated_bandwidth_gbps: float = 0.0
    vulkan_index: int | None = None

    @property
    def ggml_device_name(self) -> str:
        prefix = "Vulkan" if self.backend == "vulkan" else "CUDA"
        return f"{prefix}{self.index}"


@dataclasses.dataclass(frozen=True)
class HostMemory:
    total_bytes: int
    available_bytes: int


@dataclasses.dataclass(frozen=True)
class ModelInfo:
    requested_path: Path
    shards: tuple[Path, ...]
    total_bytes: int
    metadata: dict[str, Any]
    non_expert_bytes: int | None = None
    has_ple_tensor: bool | None = None

    @property
    def split_count(self) -> int:
        raw = self.metadata.get("split.count")
        if isinstance(raw, bool):
            return 0
        try:
            return int(raw) if raw is not None else 0
        except (TypeError, ValueError):
            return 0

    @property
    def architecture(self) -> str:
        return str(self.metadata.get("general.architecture", "")).lower()

    @property
    def name(self) -> str:
        return str(
            self.metadata.get("general.name")
            or self.metadata.get("general.basename")
            or self.requested_path.stem
        )

    @property
    def block_count(self) -> int | None:
        return _first_positive_int(
            self.metadata,
            (
                f"{self.architecture}.block_count",
                "llama.block_count",
                "general.block_count",
            ),
        )

    @property
    def expert_count(self) -> int | None:
        return _first_positive_int(
            self.metadata,
            (
                f"{self.architecture}.expert_count",
                f"{self.architecture}.expert_used_count",
                "llama.expert_count",
                "general.expert_count",
            ),
        )

    @property
    def expert_used_count(self) -> int | None:
        return _first_positive_int(
            self.metadata,
            (
                f"{self.architecture}.expert_used_count",
                "llama.expert_used_count",
                "general.expert_used_count",
            ),
        )

    @property
    def nextn_predict_layers(self) -> int:
        return (
            _first_positive_int(
                self.metadata,
                (
                    f"{self.architecture}.nextn_predict_layers",
                    "llama.nextn_predict_layers",
                ),
            )
            or 0
        )

    @property
    def is_moe(self) -> bool:
        if (self.expert_count or 0) > 1:
            return True
        text = f"{self.architecture} {self.name}".lower()
        return any(token in text for token in ("moe", "mixtral", "gpt-oss", "deepseek"))

    @property
    def has_chat_template(self) -> bool:
        template = self.metadata.get("tokenizer.chat_template")
        return isinstance(template, str) and bool(template.strip())


@dataclasses.dataclass(frozen=True)
class HardwareInfo:
    host: HostMemory
    gpus: tuple[GPUInfo, ...]
    logical_cpus: int

    @property
    def total_vram(self) -> int:
        return sum(g.total_bytes for g in self.gpus)

    @property
    def free_vram(self) -> int:
        return sum(g.free_bytes for g in self.gpus)


@dataclasses.dataclass(frozen=True)
class _NativePlacement:
    hardware: HardwareInfo
    gpu_layers: int | None
    tensor_split: str | None
    split_mode: str
    extra_args: tuple[str, ...]


# Native options with a following value. Skip their values when locating
# placement flags, so a literal prompt or filename such as "--device" stays data.
_NATIVE_VALUE_FLAGS = frozenset({
    '--adaptive-decay', '--adaptive-target', '--alias', '--allowlist-keyword', '--allowlist-keyword-delay',
    '--allowlist-pieces', '--allowlist-unicode-rule', '--api-key', '--api-key-file', '--attention',
    '--attention-max-batch', '--audio', '--banned-n', '--banned-string-file', '--batch-size',
    '--binary-file', '--cache-ram', '--cache-ram-n-min', '--cache-ram-similarity', '--cache-type-k-first',
    '--cache-type-k-last', '--cache-type-v-first', '--cache-type-v-last', '--cfg-negative-prompt', '--cfg-negative-prompt-file',
    '--cfg-scale', '--chat-template', '--chat-template-file', '--chat-template-kwargs', '--chunk',
    '--chunk-separator', '--chunk-size', '--chunked-prefill-tokens', '--chunks', '--context-file', '--context-shift',
    '--control-vector', '--control-vector-layer-range', '--control-vector-scaled', '--ctx-checkpoints', '--ctx-checkpoints-eviction',
    '--ctx-checkpoints-interval', '--ctx-checkpoints-tolerance', '--ctx-size', '--ctx-size-draft', '--cuda-params',
    '--defrag-thold', '--device', '--device-draft', '--draft', '--draft-max',
    '--draft-min', '--draft-n', '--draft-n-min', '--draft-output', '--draft-output-file',
    '--draft-p-min', '--draft-params', '--dry-allowed-length', '--dry-base', '--dry-multiplier',
    '--dry-penalty-last-n', '--dry-sequence-breaker', '--dsa-top-k', '--dynatemp-exp', '--dynatemp-range',
    '--embd-normalize', '--embd-output-format', '--embd-separator', '--ese-ple-cache-mib', '--ese-ple-mode',
    '--ese-ple-queue-depth', '--expert-cache-min-observations', '--expert-hybrid-cpu-ns-per-expert', '--expert-hybrid-gpu-experts', '--expert-hybrid-maximum-drift-ppm',
    '--expert-hybrid-minimum-cpu-calls', '--expert-hybrid-upload-ns-per-expert', '--expert-l2-ram-mib', '--expert-load-workers', '--expert-prefill-staging-mib', '--expert-ram-cache-mib',
    '--expert-ram-staging-mib', '--expert-storage-backend', '--expert-store-dir', '--expert-vram-cache-mib', '--expert-vram-reserve-mib', '--expiring-logit-bias-file',
    '--file', '--fit-margin', '--flash-attn', '--flash-kv-dir', '--flash-kv-disk-mib', '--flash-kv-host-mib',
    '--flash-kv-page-tokens', '--flash-kv-queue-depth', '--flash-kv-ram-mib', '--flash-kv-top-k-pages', '--flash-kv-vram-mib', '--frequency-penalty', '--from-chunk',
    '--fused-delta-net', '--fusespec-adapter', '--fusespec-max-branches', '--gdn-cartridge', '--gpu-fit-margin', '--gpu-layers', '--gpu-layers-draft', '--grammar',
    '--grammar-file', '--graph-attn-precision', '--graph-reduce-type', '--grp-attn-n', '--grp-attn-w',
    '--hellaswag-tasks', '--hf-file', '--hf-repo', '--host', '--image',
    '--image-max-tokens', '--image-min-tokens', '--in-file', '--in-prefix', '--in-suffix',
    '--json-schema', '--junk', '--keep', '--kl-divergence-base', '--kv-grow-step', '--kv-max-ctx', '--log-format',
    '--logdir', '--logit-bias', '--lookup-cache-dynamic', '--lookup-cache-static', '--lora',
    '--lora-scaled', '--main-gpu', '--max-context', '--max-extra-alloc', '--max-gpu',
    '--max-ram', '--memory-policy', '--method', '--min-kv-quality', '--min-p',
    '--mirostat', '--mirostat-ent', '--mirostat-lr', '--mla-use', '--mmproj',
    '--mmproj-url', '--model', '--model-draft', '--model-url', '--mtmd-kq-type',
    '--mtp-requantize-output-tensor', '--multiple-choice-tasks', '--n-cpu-moe', '--n-gpu-layers', '--n-gpu-layers-draft',
    '--n-predict', '--n-repetitions', '--negative-file', '--numa', '--offload-policy',
    '--output', '--output-draft', '--output-file', '--output-format', '--output-frequency',
    '--override-kv', '--override-tensor', '--p-split', '--parallel', '--path',
    '--pca-batch', '--pca-iter', '--pooling', '--port', '--pos',
    '--positive-file', '--ppl-output-type', '--ppl-stride', '--predict', '--prefetch-experts-threads',
    '--presence-penalty', '--print-token-count', '--prompt', '--prompt-cache', '--reasoning',
    '--reasoning-budget', '--reasoning-budget-message', '--reasoning-format', '--reasoning-tokens', '--recurrent-ckpt-mode',
    '--repeat-last-n', '--repeat-penalty', '--reserve-vram', '--resource-preference', '--reverse-prompt',
    '--rope-freq-base', '--rope-freq-scale', '--rope-scale', '--rope-scaling', '--rpc',
    '--samplers', '--sampling-seq', '--save-all-logits', '--save-frequency', '--seed',
    '--sequences', '--slot-prompt-similarity', '--slot-save-path', '--smart-expert-reduction', '--spec-ckpt-mode',
    '--spec-ngram-min-hits', '--spec-ngram-size-m', '--spec-ngram-size-n', '--spec-replace', '--spec-stage',
    '--spec-type', '--split-mode', '--sql-save-file', '--sqlite-zstd-ext-file', '--ssl-cert-file',
    '--ssl-key-file', '--suffix-corpus', '--suffix-max-depth', '--suffix-pattern-len', '--system-prompt-file',
    '--temp', '--tensor-split', '--tfs', '--threads', '--threads-batch',
    '--threads-batch-draft', '--threads-draft', '--threads-http', '--threads-mtmd', '--timeout',
    '--top-k', '--top-n-sigma', '--top-p', '--transient-mmproj-mib', '--transient-mtp-mib',
    '--transient-vram-budget-mib', '--transient-vram-reserve-mib', '--typical', '--ubatch-size', '--verbosity',
    '--webui', '--winogrande-tasks', '--worst-graph-tokens', '--xtc-probability', '--xtc-threshold',
    '--yarn-attn-factor', '--yarn-beta-fast', '--yarn-beta-slow', '--yarn-ext-factor', '--yarn-orig-ctx',
    '-a', '-amb', '-b', '-bf', '-c',
    '-cd', '-cram', '-cram-n-min', '-crs', '-ctk-first',
    '-ctk-last', '-ctv-first', '-ctv-last', '-ctx-ckpt', '-ctx-ckpt-e',
    '-ctx-ckpt-i', '-ctx-ckpt-t', '-cuda', '-dev', '-devd',
    '-draft', '-dsatk', '-dt', '-f', '-fa',
    '-fdn', '-gan', '-gap', '-gaw', '-gfm',
    '-grt', '-hff', '-hfr', '-j', '-l',
    '-lcd', '-lcs', '-ld', '-m', '-md',
    '-mea', '-mg', '-mla', '-mtprot', '-mu',
    '-n', '-ncmoe', '-ngl', '-ngld', '-np',
    '-npl', '-npp', '-nrep', '-ns', '-ntg',
    '-o', '-ofreq', '-okv', '-op', '-ot',
    '-p', '-ps', '-ptc', '-r', '-rea',
    '-s', '-ser', '-sm', '-spf', '-sps',
    '-t', '-tb', '-tbd', '-td', '-tm',
    '-to', '-ts', '-ub', '-wgt',
    '--cache-type-k', '--cache-type-k-swa', '--cache-type-v', '--cache-type-v-swa', '--cpu-mask', '--cpu-range', '--ctx-checkpoints-live-n', '--ctx-checkpoints-spill-dir', '--ctx-ckpt-live-n', '--ctx-ckpt-spill-dir', '--dsv41-replay-keep', '--fp8-precision', '--indexer-cache-type-k', '--kv', '--kvbits', '--loop-adapter', '--loop-beta', '--loop-entropy-thresh', '--loop-gate', '--loop-gate-thresh', '--loop-halt-thresh', '--loop-layers', '--loop-max', '--loop-max-passes', '--moe-cache-cpu-share', '--moe-cache-mib', '--moe-cache-policy', '--moe-experts', '--moe-weight-scale', '--ngram-file', '--nvfp4-precision', '--ple', '--ple-cartridge', '--ple-cartridge-router', '--ple-cartridge-temp', '--ple-cartridge-topk', '-cm', '-cr', '-ctk', '-ctks', '-ctv', '-ctvs', '-ictk', '-prexp-t',
})


def _native_placement(
    hardware: HardwareInfo,
    extra_args: Sequence[str],
    *,
    gpu_layers: int | None = None,
    tensor_split: str | None = None,
) -> _NativePlacement:
    """Apply native placement overrides before launcher budgets and calibration."""
    extra = list(extra_args)
    if extra and extra[0] == "--":
        extra.pop(0)
    aliases = {
        "-dev": "--device", "--device": "--device",
        "-mg": "--main-gpu", "--main-gpu": "--main-gpu",
        "-sm": "--split-mode", "--split-mode": "--split-mode",
        "-ts": "--tensor-split", "--tensor-split": "--tensor-split",
        "-ngl": "--gpu-layers", "--gpu-layers": "--gpu-layers",
        "--n-gpu-layers": "--gpu-layers",
    }
    placement: dict[str, str] = {}
    forwarded: list[str] = []
    index = 0
    while index < len(extra):
        option = extra[index].replace("_", "-")
        canonical = aliases.get(option)
        if canonical is None:
            forwarded.append(extra[index])
            index += 1
            if option in _NATIVE_VALUE_FLAGS and index < len(extra):
                forwarded.append(extra[index])
                index += 1
            continue
        if index + 1 == len(extra):
            raise ESEError(f"{option} requires a value")
        value = extra[index + 1]
        if canonical in ("--main-gpu", "--gpu-layers"):
            if re.fullmatch(r"[+-]?\d+", value) is None:
                raise ESEError(f"{option} requires an integer")
            number = int(value)
            if number < (-1 if canonical == "--gpu-layers" else 0):
                raise ESEError(f"{option} has an invalid negative value")
            if canonical == "--gpu-layers":
                gpu_layers = None if number == -1 else number
        elif canonical == "--split-mode" and value not in ("none", "layer", "graph", "attn"):
            raise ESEError("--split-mode must be none, layer, graph, or attn")
        elif canonical == "--tensor-split":
            tensor_split = value
        placement[canonical] = value
        index += 2

    selected = hardware.gpus
    if "--device" in placement:
        names = placement["--device"].split(",")
        if names in (["none"], ["CPU"]):
            selected = ()
            placement["--device"] = "none"
        else:
            by_name = {f"CUDA{gpu.index}": gpu for gpu in hardware.gpus}
            if len(set(names)) != len(names):
                raise ESEError("--device cannot contain duplicate CUDA devices")
            unavailable = [name for name in names if name not in by_name]
            if unavailable:
                if not hardware.gpus and all(name and not name.startswith("CUDA") for name in names):
                    # CUDA telemetry does not describe Metal, Vulkan, RPC, or
                    # other native backends. Preserve their existing passthrough
                    # behavior without assigning them NVIDIA memory budgets.
                    selected = ()
                else:
                    raise ESEError(f"--device names an unavailable CUDA device: {unavailable[0]}")
            else:
                selected = tuple(by_name[name] for name in names)
    if tensor_split is not None:
        try:
            weights = [float(value) for value in re.split(r"[,/]+", tensor_split)]
        except ValueError as exc:
            raise ESEError("--tensor-split requires comma- or slash-separated numbers") from exc
        if not weights or any(not math.isfinite(value) or value < 0 for value in weights):
            raise ESEError("--tensor-split weights must be finite and nonnegative")
        if selected and len(weights) > len(selected):
            raise ESEError("--tensor-split has more weights than the selected device list")
    main_gpu = int(placement.get("--main-gpu", "0"))
    if selected and main_gpu >= len(selected):
        raise ESEError("--main-gpu index is outside the selected device list")
    split_mode = placement.get("--split-mode", "layer")
    if selected and split_mode == "none":
        selected = (selected[main_gpu],)
    if gpu_layers == 0:
        selected = ()
    for option in ("--device", "--split-mode", "--main-gpu"):
        if option in placement:
            forwarded.extend((option, placement[option]))
    return _NativePlacement(
        dataclasses.replace(hardware, gpus=selected), gpu_layers, tensor_split,
        split_mode, tuple(forwarded),
    )


def _placement_hardware_identity(
    hardware: HardwareInfo, identity: dict[str, Any]
) -> dict[str, Any]:
    # Measurements are bound to physical UUIDs in selected order. Native CUDA
    # ordinals can differ from a calibration made with restricted visibility.
    if all(gpu.uuid for gpu in hardware.gpus):
        return {**identity, "cuda_devices": [gpu.uuid for gpu in hardware.gpus]}
    return identity


@dataclasses.dataclass(frozen=True)
class LaunchPlan:
    policy: str
    reason: str
    model: ModelInfo
    hardware: HardwareInfo
    binary: Path
    environment: dict[str, str]
    arguments: tuple[str, ...]
    context: int = 0
    slots: int = 1
    hybrid_gpu_experts: int = 0
    hybrid_selection: str = "automatic hybrid routing was not evaluated"
    flash_kv_dir: Path | None = None
    flash_kv_ram_mib: int | None = None
    flash_kv_disk_mib: int | None = None
    flash_kv_stream_mode: str = "off"
    flash_kv_vram_mib: int | None = None
    flash_kv_host_mib: int | None = None
    estimated_kv_bytes: int | None = None
    flash_kv_selection: str = "not evaluated"
    dual_gpu_selection: str = "single-tier GPU placement"
    kv_auto: bool = False
    kv_soft_limit: int | None = None
    kv_bytes_per_token: int | None = None
    kv_initial_ctx: int | None = None

    def command(self) -> tuple[str, ...]:
        return (str(self.binary), *self.arguments)

    def shell_command(self) -> str:
        if os.name == "nt":
            env_prefix = " && ".join(
                f'set "{key}={value}"' for key, value in sorted(self.environment.items())
            )
            cmd = subprocess.list2cmdline(self.command())
            return f"{env_prefix} && {cmd}" if env_prefix else cmd
        env = " ".join(
            f"{key}={shlex.quote(value)}" for key, value in sorted(self.environment.items())
        )
        return f"{env} {shlex.join(self.command())}".strip()

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "reason": self.reason,
            "model": {
                "path": str(self.model.requested_path),
                "shards": [str(p) for p in self.model.shards],
                "total_bytes": self.model.total_bytes,
                "total_human": human_bytes(self.model.total_bytes),
                "name": self.model.name,
                "architecture": self.model.architecture or None,
                "block_count": self.model.block_count,
                "expert_count": self.model.expert_count,
                "is_moe": self.model.is_moe,
            },
            "hardware": {
                "ram_total_bytes": self.hardware.host.total_bytes,
                "ram_available_bytes": self.hardware.host.available_bytes,
                "ram_available_human": human_bytes(self.hardware.host.available_bytes),
                "logical_cpus": self.hardware.logical_cpus,
                "gpus": [dataclasses.asdict(g) for g in self.hardware.gpus],
                "vram_total_bytes": self.hardware.total_vram,
                "vram_free_bytes": self.hardware.free_vram,
                "vram_free_human": human_bytes(self.hardware.free_vram),
            },
            "environment": dict(self.environment),
            "hybrid_routing": {
                "gpu_experts": self.hybrid_gpu_experts,
                "selection": self.hybrid_selection,
            },
            "concurrency": {
                "slots": self.slots,
                "total_context": self.context,
                "context_per_slot": self.context // self.slots,
                "adaptive_expert_cache": "--expert-vram-cache-mib" in self.arguments,
                "kqv_offload": "-nkvo" not in self.arguments,
            },
            "flash_kv": {
                "prefix_dir": str(self.flash_kv_dir) if self.flash_kv_dir is not None else None,
                "ram_mib": self.flash_kv_ram_mib,
                "disk_mib": self.flash_kv_disk_mib,
                "stream_mode": self.flash_kv_stream_mode,
                "vram_budget_mib": self.flash_kv_vram_mib,
                "host_budget_mib": self.flash_kv_host_mib,
                "estimated_kv_bytes": self.estimated_kv_bytes,
                "estimated_kv_human": (
                    human_bytes(self.estimated_kv_bytes)
                    if self.estimated_kv_bytes is not None
                    else None
                ),
                "selection": self.flash_kv_selection,
            },
            "dual_gpu": {
                "selection": self.dual_gpu_selection,
            },
            "elastic_kv": {
                "active": self.kv_auto,
                "initial_ctx": self.kv_initial_ctx,
                "soft_limit": self.kv_soft_limit,
                "bytes_per_token": self.kv_bytes_per_token,
            },
            "arguments": list(self.arguments),
            "command": list(self.command()),
            "shell_command": self.shell_command(),
        }


def model_fingerprint(model: ModelInfo) -> str:
    """Bind verification to shard contents without hashing a multi-hundred-GB model."""
    digest = hashlib.sha256()
    sample_bytes = 64 * 1024
    for index, shard in enumerate(model.shards):
        size = shard.stat().st_size
        digest.update(struct.pack("<IQ", index, size))
        with shard.open("rb") as handle:
            first = handle.read(min(sample_bytes, size))
            digest.update(struct.pack("<Q", len(first)))
            digest.update(first)
            if size > sample_bytes:
                handle.seek(max(0, size - sample_bytes))
                last = handle.read(sample_bytes)
                digest.update(struct.pack("<Q", len(last)))
                digest.update(last)
    return digest.hexdigest()


def _hybrid_plan_signature(plan: LaunchPlan) -> str:
    # Model contents are bound separately. The listener address does not affect
    # decode, but context, KV, batching, threading, cache bounds, and native
    # overrides all remain part of the workload evidence.
    ignored_with_value = {
        "-m", "--host", "--port", "--max-ram", "--slot-save-path",
    }
    relevant: list[str] = []
    arguments = list(plan.arguments)
    index = 0
    while index < len(arguments):
        value = arguments[index]
        if value in ignored_with_value and index + 1 < len(arguments):
            index += 2
            continue
        relevant.append(value)
        index += 1
    payload = {
        "policy": plan.policy,
        "arguments": relevant,
        "environment": dict(sorted(plan.environment.items())),
        "hybrid_gpu_experts": plan.hybrid_gpu_experts,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _hybrid_verification_key(
    plan: LaunchPlan, current_identity: dict[str, Any]
) -> tuple[str, str, str, str]:
    model_id = model_fingerprint(plan.model)
    hardware_id = hardware_fingerprint(current_identity)
    plan_id = _hybrid_plan_signature(plan)
    key = hashlib.sha256(f"{model_id}:{hardware_id}:{plan_id}".encode("ascii")).hexdigest()
    return key, model_id, hardware_id, plan_id


def _load_hybrid_verifications(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"version": HYBRID_VERIFICATION_VERSION, "entries": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ESEError(f"cannot read hybrid verification evidence: {exc}") from exc
    if (
        not isinstance(data, dict)
        or data.get("version") != HYBRID_VERIFICATION_VERSION
        or not isinstance(data.get("entries"), dict)
    ):
        raise ESEError("hybrid verification evidence has an unsupported schema")
    return data


def _recorded_hybrid_telemetry_is_valid(record: dict[str, Any]) -> bool:
    summary = record.get("telemetry_summary")
    if not isinstance(summary, dict):
        return False
    required_nonnegative = (
        "layers",
        "misses",
        "route_positions",
        "gpu_route_positions",
        "forced_fallbacks",
        "predicted_upload_ns_per_expert",
        "upload_calibration_drift_ppm",
        "cpu_compute_ns",
        "cpu_compute_calls",
        "predicted_cpu_ns_per_expert",
        "cpu_calibration_drift_ppm",
    )
    for field in required_nonnegative:
        value = summary.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return False
    return (
        summary["layers"] > 0
        and summary["misses"] >= 3
        and 0 < summary["gpu_route_positions"] < summary["route_positions"]
        and summary["forced_fallbacks"] == 0
        and summary["predicted_upload_ns_per_expert"] > 0
        and summary["cpu_compute_ns"] > 0
        and summary["cpu_compute_calls"] >= 3
        and summary["predicted_cpu_ns_per_expert"] > 0
        and summary["upload_calibration_drift_ppm"]
        <= round(HYBRID_MAX_CALIBRATION_DRIFT * 1_000_000)
        and summary["cpu_calibration_drift_ppm"]
        <= round(HYBRID_MAX_CALIBRATION_DRIFT * 1_000_000)
    )


def hybrid_verification_reason(
    plan: LaunchPlan,
    current_identity: dict[str, Any],
    path: Path,
) -> str | None:
    try:
        evidence = _load_hybrid_verifications(path)
        key, model_id, hardware_id, plan_id = _hybrid_verification_key(plan, current_identity)
    except (ESEError, OSError) as exc:
        return str(exc)
    record = evidence["entries"].get(key)
    if not isinstance(record, dict):
        return "no matching workload A/B verification is recorded"
    if (
        record.get("model_fingerprint") != model_id
        or record.get("hardware_fingerprint") != hardware_id
        or record.get("plan_signature") != plan_id
    ):
        return "workload A/B verification does not match the current model, hardware, or plan"
    if record.get("output_parity") is not True:
        return "workload A/B verification failed deterministic output parity"
    if record.get("telemetry_valid") is not True or not _recorded_hybrid_telemetry_is_valid(record):
        return "workload A/B verification failed live hybrid telemetry checks"
    if record.get("passed") is not True:
        return "measured hybrid workload did not beat the established path"
    speedup = record.get("speedup")
    minimum = record.get("minimum_speedup")
    if (
        isinstance(speedup, bool)
        or isinstance(minimum, bool)
        or not isinstance(speedup, (int, float))
        or not isinstance(minimum, (int, float))
        or not math.isfinite(float(speedup))
        or not math.isfinite(float(minimum))
        or minimum <= 1.0
        or speedup < minimum
    ):
        return "workload A/B verification has invalid performance evidence"
    return None


def _save_hybrid_verification(
    path: Path,
    plan: LaunchPlan,
    current_identity: dict[str, Any],
    result: dict[str, Any],
) -> None:
    evidence = _load_hybrid_verifications(path)
    key, model_id, hardware_id, plan_id = _hybrid_verification_key(plan, current_identity)
    record = {
        **result,
        "model_fingerprint": model_id,
        "hardware_fingerprint": hardware_id,
        "plan_signature": plan_id,
        "gpu_experts": plan.hybrid_gpu_experts,
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }
    evidence["entries"][key] = record
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(evidence, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _first_positive_int(metadata: dict[str, Any], keys: Iterable[str]) -> int | None:
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, bool):
            continue
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            continue
        if parsed > 0:
            return parsed
    return None


def human_bytes(value: int) -> str:
    number = float(max(0, value))
    for suffix in ("B", "KiB", "MiB", "GiB", "TiB", "PiB"):
        if number < 1024.0 or suffix == "PiB":
            return f"{int(number)} {suffix}" if suffix == "B" else f"{number:.2f} {suffix}"
        number /= 1024.0
    raise AssertionError("unreachable")


_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgtp](?:i?b)?|b)?\s*$", re.IGNORECASE)


def parse_size(value: str) -> int:
    match = _SIZE_RE.match(value)
    if not match:
        raise argparse.ArgumentTypeError(
            f"invalid size {value!r}; examples: 1024M, 8GiB, 1.5T"
        )
    suffix = (match.group(2) or "b").lower()
    multipliers = {
        "b": 1,
        "k": 1000,
        "kb": 1000,
        "kib": 1024,
        "m": 1000**2,
        "mb": 1000**2,
        "mib": 1024**2,
        "g": 1000**3,
        "gb": 1000**3,
        "gib": 1024**3,
        "t": 1000**4,
        "tb": 1000**4,
        "tib": 1024**4,
        "p": 1000**5,
        "pb": 1000**5,
        "pib": 1024**5,
    }
    return int(float(match.group(1)) * multipliers[suffix])


def _run_capture(command: Sequence[str]) -> str | None:
    kwargs: dict[str, Any] = {
        "check": True,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.DEVNULL,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": 8,
    }
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if creationflags:
            kwargs["creationflags"] = creationflags
    try:
        completed = subprocess.run(list(command), **kwargs)
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def _find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if os.name == "nt":
        system_root = Path(os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows")
        program_files = Path(os.environ.get("ProgramFiles") or r"C:\Program Files")
        for candidate in (
            system_root / "System32" / "nvidia-smi.exe",
            program_files / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
        ):
            if candidate.is_file():
                return str(candidate)
    return None


def detect_nvidia_gpus() -> tuple[GPUInfo, ...]:
    nvidia_smi = _find_nvidia_smi() or "nvidia-smi"
    output = _run_capture(
        (
            nvidia_smi,
            "--query-gpu=index,uuid,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        )
    )
    if not output:
        return ()
    telemetry: dict[str, GPUInfo] = {}
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            continue
        try:
            gpu = GPUInfo(
                index=int(parts[0]),
                uuid=parts[1].lower(),
                nvml_index=int(parts[0]),
                name=parts[2],
                total_bytes=int(float(parts[3]) * MIB),
                free_bytes=int(float(parts[4]) * MIB),
            )
        except ValueError:
            continue
        if gpu.uuid in telemetry:
            raise ESEError("NVIDIA memory telemetry contains duplicate GPU identities")
        telemetry[gpu.uuid] = gpu
    visible = cuda_device_uuids()
    if visible is None:
        raise ESEError("cannot discover CUDA devices; check the NVIDIA driver or use a CPU runtime")
    result: list[GPUInfo] = []
    for ordinal, device_uuid in enumerate(visible):
        gpu = telemetry.get(device_uuid.lower())
        if gpu is None:
            raise ESEError(f"memory telemetry is unavailable for CUDA device {ordinal} ({device_uuid})")
        result.append(dataclasses.replace(gpu, index=ordinal, uuid=device_uuid))
    return tuple(result)


def detect_host_memory() -> HostMemory:
    if sys.platform.startswith("linux"):
        values: dict[str, int] = {}
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if ":" not in line:
                    continue
                key, raw = line.split(":", 1)
                values[key] = int(raw.strip().split()[0]) * 1024
        except (OSError, ValueError, IndexError):
            pass
        if values.get("MemTotal"):
            return HostMemory(
                total_bytes=values["MemTotal"],
                available_bytes=values.get("MemAvailable", values.get("MemFree", 0)),
            )

    if sys.platform == "darwin":
        total_raw = _run_capture(("sysctl", "-n", "hw.memsize"))
        if total_raw and total_raw.isdigit():
            total = int(total_raw)
            return HostMemory(total_bytes=total, available_bytes=total)

    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return HostMemory(int(status.ullTotalPhys), int(status.ullAvailPhys))

    return HostMemory(total_bytes=0, available_bytes=0)


def detect_hardware() -> HardwareInfo:
    return HardwareInfo(
        host=detect_host_memory(),
        gpus=detect_nvidia_gpus(),
        logical_cpus=max(1, os.cpu_count() or 1),
    )


def deduplicate_vulkan_visible_devices(
    vk_devs: Sequence[dict[str, Any]],
    *,
    cuda_active: bool,
    cuda_gpu_names: Sequence[str] = (),
) -> str | None:
    """Return a deduplicated ``GGML_VK_VISIBLE_DEVICES`` value for CUDA+Vulkan hybrid runs.

    When CUDA is already exposing NVIDIA dGPUs, excludes NVIDIA Vulkan adapters (or
    adapters matching an exposed CUDA GPU name) so the same dGPU is never double-counted
    as both ``CUDA0`` and ``Vulkan0``. Returns ``None`` when no filtering is needed.
    """
    if not cuda_active or not vk_devs:
        return None
    cuda_names_lower = {name.strip().lower() for name in cuda_gpu_names if name and name.strip()}
    kept_indices: list[str] = []
    removed_any = False
    for entry in vk_devs:
        dev_type = str(entry.get("device_type", "")).lower()
        if dev_type == "cpu":
            removed_any = True
            continue
        vendor = str(entry.get("vendor", "")).lower()
        name = str(entry.get("name", "")).strip().lower()
        if vendor == "nvidia" or (name and name in cuda_names_lower):
            removed_any = True
            continue
        kept_indices.append(str(int(entry.get("index", len(kept_indices)))))
    if not removed_any:
        return None
    return ",".join(kept_indices)


def detect_vulkan_gpus(
    vk_devs: Sequence[dict[str, Any]] | None = None,
    *,
    exclude_nvidia: bool = False,
) -> tuple[GPUInfo, ...]:
    raw = vulkan_devices() if vk_devs is None else vk_devs
    if not raw:
        return ()
    result: list[GPUInfo] = []
    for entry in raw:
        dev_type = str(entry.get("device_type", "other")).lower()
        if dev_type == "cpu":
            continue
        vendor = str(entry.get("vendor", "other")).lower()
        if exclude_nvidia and vendor == "nvidia":
            continue
        vram = max(0, int(entry.get("vram_bytes") or 0))
        # Reserve conservative headroom (~10%) since Vulkan memory properties report heap totals.
        est_free = int(vram * 0.90) if vram > 0 else 0
        vk_idx = int(entry.get("index", len(result)))
        result.append(
            GPUInfo(
                index=len(result),
                name=str(entry.get("name") or f"Vulkan GPU {vk_idx}"),
                total_bytes=vram,
                free_bytes=est_free,
                backend="vulkan",
                device_type=dev_type,
                vendor=vendor,
                max_storage_buffer_range=int(entry.get("max_storage_buffer_range") or 0),
                bc5_tmu_capable=bool(entry.get("bc5_tmu_capable", False)),
                estimated_bandwidth_gbps=float(entry.get("estimated_bandwidth_gbps") or 0.0),
                vulkan_index=vk_idx,
            )
        )
    return tuple(result)


def _is_low_bandwidth_legacy_igpu(gpu: GPUInfo) -> bool:
    if gpu.device_type != "integrated":
        return False
    if 0 < gpu.max_storage_buffer_range < 256 * MIB:
        return True
    if 0.0 < gpu.estimated_bandwidth_gbps <= 20.0:
        return True
    lower = gpu.name.lower()
    legacy_tokens = (
        "hd graphics 4",
        "hd graphics 5",
        "hd graphics 6",
        "uhd graphics 6",
        "iris graphics 5",
        "iris plus graphics 6",
        "vega 3",
        "vega 6",
        "vega 8",
    )
    return any(token in lower for token in legacy_tokens)


def plan_dual_gpu_placement(
    gpus: Sequence[GPUInfo],
    model: ModelInfo,
    *,
    dual_gpu: bool = False,
    reserve_vram: int = GIB,
) -> dict[str, Any]:
    """Compute a dGPU + iGPU placement plan with zero-split legacy iGPU guardrails."""
    discrete = [g for g in gpus if g.device_type == "discrete"]
    integrated = [g for g in gpus if g.device_type == "integrated"]

    if not dual_gpu:
        if discrete and integrated:
            # Default safe behavior when both dGPU and iGPU exist: avoid unintentional
            # ping-pong across a low-bandwidth legacy iGPU unless --dual-gpu is requested.
            legacy_igpus = [g for g in integrated if _is_low_bandwidth_legacy_igpu(g)]
            if legacy_igpus:
                primary = discrete[0]
                return {
                    "active": False,
                    "device_arg": primary.ggml_device_name,
                    "tensor_split": None,
                    "override_tensors": (),
                    "prefer_bc5_tmu": False,
                    "reason": (
                        f"zero-split guardrail: pinned to discrete GPU {primary.name} "
                        f"({primary.ggml_device_name}); skipped low-bandwidth legacy iGPU "
                        f"{legacy_igpus[0].name} for decode"
                    ),
                }
        return {
            "active": False,
            "device_arg": None,
            "tensor_split": None,
            "override_tensors": (),
            "prefer_bc5_tmu": False,
            "reason": "single-tier GPU placement",
        }

    if not discrete or not integrated:
        if len(gpus) >= 2:
            return {
                "active": True,
                "device_arg": ",".join(g.ggml_device_name for g in gpus),
                "tensor_split": auto_tensor_split(gpus),
                "override_tensors": (),
                "prefer_bc5_tmu": False,
                "reason": (
                    f"multi-GPU placement across {len(gpus)} homogeneous GPUs "
                    f"({', '.join(g.ggml_device_name for g in gpus)})"
                ),
            }
        return {
            "active": False,
            "device_arg": gpus[0].ggml_device_name if gpus else None,
            "tensor_split": None,
            "override_tensors": (),
            "prefer_bc5_tmu": False,
            "reason": "dual-GPU requested, but only one GPU tier was detected",
        }

    dgpu = max(discrete, key=lambda g: (g.free_bytes, g.total_bytes))
    igpu = max(integrated, key=lambda g: (g.free_bytes, g.total_bytes))

    # Zero-split guardrail: never split decode layers onto a legacy low-bandwidth iGPU
    # (e.g., Intel HD 520 Skylake Gen9 with 128 MiB maxStorageBufferRange), which
    # regresses token generation via system-RAM ping-pong.
    if _is_low_bandwidth_legacy_igpu(igpu):
        return {
            "active": False,
            "device_arg": dgpu.ggml_device_name,
            "tensor_split": None,
            "override_tensors": (f"output\\.weight={dgpu.ggml_device_name}",),
            "prefer_bc5_tmu": dgpu.bc5_tmu_capable and dgpu.free_bytes < 4 * GIB,
            "reason": (
                f"zero-split guardrail: pinned hot dense layers, output.weight, and KV cache to "
                f"{dgpu.name} ({dgpu.ggml_device_name}); excluded low-bandwidth legacy iGPU "
                f"{igpu.name} to prevent decode ping-pong regression"
            ),
        }

    # Dedicated dGPU + modern UMA iGPU (e.g. Intel Arc/Iris Xe, AMD 780M/890M):
    # weight proportional split by bandwidth * usable VRAM budget so dGPU holds
    # hot dense layers / output.weight / KV while iGPU assists overflow layers.
    d_usable = max(256 * MIB, dgpu.free_bytes - min(reserve_vram, dgpu.free_bytes // 4))
    i_usable = max(256 * MIB, igpu.free_bytes - min(reserve_vram, igpu.free_bytes // 4))
    d_bw = dgpu.estimated_bandwidth_gbps if dgpu.estimated_bandwidth_gbps > 0 else 160.0
    i_bw = igpu.estimated_bandwidth_gbps if igpu.estimated_bandwidth_gbps > 0 else 48.0

    # Blend capacity (65%) and bandwidth advantage (35%), while capping iGPU share if dGPU fits model.
    if model.total_bytes > 0 and model.total_bytes <= int(d_usable * 0.85):
        return {
            "active": False,
            "device_arg": dgpu.ggml_device_name,
            "tensor_split": None,
            "override_tensors": (f"output\\.weight={dgpu.ggml_device_name}",),
            "prefer_bc5_tmu": False,
            "reason": (
                f"model ({human_bytes(model.total_bytes)}) fits within dedicated dGPU "
                f"{dgpu.name} ({dgpu.ggml_device_name}); avoiding unnecessary iGPU split"
            ),
        }

    d_score = (d_usable / GIB) * (0.65 + 0.35 * (d_bw / max(1.0, i_bw)))
    i_score = (i_usable / GIB) * 0.65
    total_score = max(1e-6, d_score + i_score)
    d_pct = max(25, min(90, round(d_score * 100.0 / total_score)))
    i_pct = 100 - d_pct
    dev_arg = f"{dgpu.ggml_device_name},{igpu.ggml_device_name}"
    split_arg = f"{d_pct},{i_pct}"
    return {
        "active": True,
        "device_arg": dev_arg,
        "tensor_split": split_arg,
        "override_tensors": (f"output\\.weight={dgpu.ggml_device_name}",),
        "prefer_bc5_tmu": dgpu.bc5_tmu_capable and dgpu.free_bytes < 4 * GIB,
        "reason": (
            f"hybrid dGPU+iGPU split {split_arg} across {dgpu.name} ({dgpu.ggml_device_name}) "
            f"and {igpu.name} ({igpu.ggml_device_name}); output.weight & KV pinned to dGPU"
        ),
    }


def _server_supports_cuda(binary: Path) -> bool:
    override = os.environ.get("ESE_SERVER_BACKEND", "").strip().lower()
    if override in {"cuda", "cpu", "vulkan"}:
        return override == "cuda"

    marker = binary.parent / "ese-runtime.json"
    try:
        value = json.loads(marker.read_text(encoding="utf-8"))
        if isinstance(value.get("cuda"), bool):
            return value["cuda"]
    except (OSError, ValueError, AttributeError):
        pass

    cache = binary.parent.parent / "CMakeCache.txt"
    try:
        return bool(
            re.search(r"^GGML_CUDA:BOOL=ON\s*$", cache.read_text(encoding="utf-8"), re.MULTILINE)
        )
    except OSError:
        return False


def _server_supports_vulkan(binary: Path) -> bool:
    override = os.environ.get("ESE_SERVER_BACKEND", "").strip().lower()
    if override in {"vulkan", "dual_gpu"}:
        return True
    if override in {"cpu", "cuda"}:
        return False

    marker = binary.parent / "ese-runtime.json"
    try:
        value = json.loads(marker.read_text(encoding="utf-8"))
        if isinstance(value.get("vulkan"), bool):
            return value["vulkan"]
    except (OSError, ValueError, AttributeError):
        pass

    cache = binary.parent.parent / "CMakeCache.txt"
    try:
        return bool(
            re.search(r"^GGML_VULKAN:BOOL=ON\s*$", cache.read_text(encoding="utf-8"), re.MULTILINE)
        )
    except OSError:
        return False


def _hardware_for_server(binary: Path) -> HardwareInfo:
    has_cuda = _server_supports_cuda(binary)
    has_vulkan = _server_supports_vulkan(binary)
    if has_cuda and has_vulkan:
        cuda_hw = detect_hardware()
        vk_gpus = detect_vulkan_gpus(exclude_nvidia=bool(cuda_hw.gpus))
        return HardwareInfo(
            host=cuda_hw.host,
            gpus=(*cuda_hw.gpus, *vk_gpus),
            logical_cpus=cuda_hw.logical_cpus,
        )
    if has_cuda:
        return detect_hardware()
    if has_vulkan:
        return HardwareInfo(
            host=detect_host_memory(),
            gpus=detect_vulkan_gpus(),
            logical_cpus=max(1, os.cpu_count() or 1),
        )
    return HardwareInfo(
        host=detect_host_memory(), gpus=(), logical_cpus=max(1, os.cpu_count() or 1)
    )


_SPLIT_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<part>\d{5})-of-(?P<count>\d{5})\.gguf$",
    re.IGNORECASE,
)


def discover_model_shards(path: Path) -> tuple[Path, ...]:
    requested = path.expanduser().resolve()
    if not requested.is_file():
        raise ESEError(f"model file does not exist: {requested}")
    match = _SPLIT_RE.match(requested.name)
    if not match:
        return (requested,)
    expected = int(match.group("count"))
    escaped_parent = glob.escape(str(requested.parent))
    escaped_prefix = glob.escape(match.group("prefix"))
    pattern = os.path.join(escaped_parent, f"{escaped_prefix}-?????-of-{expected:05d}.gguf")
    candidates = sorted(Path(item).resolve() for item in glob.glob(pattern))
    if len(candidates) != expected:
        raise ESEError(
            f"split GGUF is incomplete: expected {expected} shards, found {len(candidates)}"
        )
    return tuple(candidates)


_GGUF_STRING = 8
_GGUF_ARRAY = 9
_GGUF_SCALARS: dict[int, str] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}


def _read_exact(handle: BinaryIO, size: int) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise ESEError("truncated GGUF metadata")
    return data


def _read_u32(handle: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(handle, 4))[0]


def _read_u64(handle: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(handle, 8))[0]


def _read_gguf_string(handle: BinaryIO, *, decode: bool = True) -> str:
    length = _read_u64(handle)
    if length > 64 * MIB:
        raise ESEError(f"unreasonable GGUF string length: {length}")
    raw = _read_exact(handle, length)
    return raw.decode("utf-8", errors="replace") if decode else ""


def _read_gguf_value(handle: BinaryIO, value_type: int, *, depth: int = 0) -> Any:
    if depth > 4:
        raise ESEError("GGUF metadata nesting is too deep")
    scalar_format = _GGUF_SCALARS.get(value_type)
    if scalar_format:
        return struct.unpack(scalar_format, _read_exact(handle, struct.calcsize(scalar_format)))[0]
    if value_type == _GGUF_STRING:
        return _read_gguf_string(handle)
    if value_type == _GGUF_ARRAY:
        element_type = _read_u32(handle)
        length = _read_u64(handle)
        if length > 100_000_000:
            raise ESEError(f"unreasonable GGUF array length: {length}")
        scalar_format = _GGUF_SCALARS.get(element_type)
        if scalar_format:
            elem_size = struct.calcsize(scalar_format)
            if 0 < length <= 256:
                raw = _read_exact(handle, elem_size * length)
                return list(struct.unpack(f"<{length}{scalar_format[1:]}", raw))
            handle.seek(elem_size * length, os.SEEK_CUR)
        elif element_type == _GGUF_STRING:
            for _ in range(length):
                _read_gguf_string(handle, decode=False)
        else:
            for _ in range(length):
                _read_gguf_value(handle, element_type, depth=depth + 1)
        return {"type": element_type, "length": length}
    raise ESEError(f"unsupported GGUF metadata value type: {value_type}")


def read_gguf_index(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read GGUF metadata and tensor descriptors without loading tensor payloads."""
    with path.open("rb") as handle:
        if _read_exact(handle, 4) != b"GGUF":
            raise ESEError(f"not a GGUF file: {path}")
        version = _read_u32(handle)
        if version not in (2, 3):
            raise ESEError(f"unsupported GGUF version {version}; expected 2 or 3")
        tensor_count = _read_u64(handle)
        metadata_count = _read_u64(handle)
        if tensor_count > 10_000_000:
            raise ESEError(f"unreasonable GGUF tensor count: {tensor_count}")
        if metadata_count > 1_000_000:
            raise ESEError(f"unreasonable GGUF metadata count: {metadata_count}")
        metadata: dict[str, Any] = {"_gguf.version": version}
        for _ in range(metadata_count):
            key = _read_gguf_string(handle)
            metadata[key] = _read_gguf_value(handle, _read_u32(handle))
        tensors: list[dict[str, Any]] = []
        for _ in range(tensor_count):
            name = _read_gguf_string(handle)
            dimensions_count = _read_u32(handle)
            if not 1 <= dimensions_count <= 4:
                raise ESEError(f"invalid GGUF tensor rank {dimensions_count}: {name}")
            dimensions = tuple(_read_u64(handle) for _ in range(dimensions_count))
            ggml_type = _read_u32(handle)
            offset = _read_u64(handle)
            tensors.append(
                {"name": name, "dimensions": dimensions, "ggml_type": ggml_type, "offset": offset}
            )
        alignment = int(metadata.get("general.alignment", 32))
        if alignment <= 0 or alignment > MIB or alignment & (alignment - 1):
            raise ESEError(f"invalid GGUF alignment: {alignment}")
        data_offset = (handle.tell() + alignment - 1) // alignment * alignment
        payload_bytes = max(0, path.stat().st_size - data_offset)
        offsets = sorted({int(tensor["offset"]) for tensor in tensors})
        if offsets and (offsets[0] < 0 or offsets[-1] > payload_bytes):
            raise ESEError(f"GGUF tensor offset is outside the data payload: {path}")
        next_offset = {
            offset: offsets[index + 1] if index + 1 < len(offsets) else payload_bytes
            for index, offset in enumerate(offsets)
        }
        for tensor in tensors:
            tensor["span_bytes"] = max(0, next_offset[int(tensor["offset"])] - int(tensor["offset"]))
            tensor["data_offset"] = data_offset + int(tensor["offset"])
        return metadata, tensors


def read_gguf_metadata(path: Path) -> dict[str, Any]:
    return read_gguf_index(path)[0]


_EXPERT_TENSOR_RE = re.compile(r"\.ffn_(?:gate|up|down|gate_up)_exps(?:\.weight)?$", re.I)
_EXPERT_COMPONENT_RE = re.compile(
    r"^(?P<layer>.+)\.ffn_(?P<component>gate|up|down|gate_up)_exps(?:\.weight)?$",
    re.I,
)


def inspect_expert_geometries(path: Path) -> list[dict[str, Any]]:
    """Return unique real expert component formats/geometries from all shards."""
    candidates: list[dict[str, Any]] = []
    for shard in discover_model_shards(path):
        _, tensors = read_gguf_index(shard)
        for tensor in tensors:
            dimensions = tensor["dimensions"]
            if not _EXPERT_TENSOR_RE.search(tensor["name"]) or len(dimensions) < 3:
                continue
            expert_count = int(dimensions[-1])
            if expert_count <= 0 or tensor["span_bytes"] <= 0:
                continue
            candidates.append(
                {
                    **tensor,
                    "expert_count": expert_count,
                    "expert_component_bytes": int(tensor["span_bytes"]) // expert_count,
                    "shard": str(shard),
                }
            )
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    for item in candidates:
        key = (
            item["ggml_type"], tuple(item["dimensions"]),
            item["expert_component_bytes"], item["expert_count"],
        )
        unique.setdefault(key, item)
    return sorted(
        unique.values(),
        key=lambda item: (item["ggml_type"], tuple(item["dimensions"]), item["expert_component_bytes"]),
    )


def inspect_expert_geometry(path: Path) -> dict[str, Any] | None:
    geometries = inspect_expert_geometries(path)
    return max(geometries, key=lambda item: item["expert_component_bytes"]) if geometries else None


def inspect_expert_layer_formats(path: Path) -> tuple[tuple[tuple[int, int, int, int], ...], ...]:
    """Return unique per-layer expert component multisets used by decode."""
    layers: dict[str, list[tuple[int, int, int, int]]] = {}
    for shard in discover_model_shards(path):
        _, tensors = read_gguf_index(shard)
        for tensor in tensors:
            match = _EXPERT_COMPONENT_RE.match(tensor["name"])
            dimensions = tensor["dimensions"]
            if not match or len(dimensions) < 3:
                continue
            expert_count = int(dimensions[-1])
            span_bytes = int(tensor["span_bytes"])
            if expert_count <= 0 or span_bytes <= 0:
                continue
            layers.setdefault(match.group("layer"), []).append(
                (
                    int(tensor["ggml_type"]),
                    int(dimensions[0]),
                    int(dimensions[1]),
                    span_bytes // expert_count,
                )
            )
    return tuple(sorted({tuple(sorted(components)) for components in layers.values()}))


def _solve_calibrated_hybrid(
    profile: dict[str, Any],
    layer_formats: Sequence[Sequence[tuple[int, int, int, int]]],
    expert_used: int,
) -> tuple[int, str]:
    """Mirror the native integer split solver and fail closed on missing formats."""
    if expert_used < 2:
        return 0, "model does not expose a mixed top-k expert route"
    contention = profile.get("measurements", {}).get("cpu_cache_contention", {})
    devices = contention.get("devices", []) if isinstance(contention, dict) else []
    if not layer_formats or not isinstance(devices, list) or not devices:
        return 0, "profile or model has no calibrated expert layout"

    solved: list[int] = []
    for device in devices:
        if not isinstance(device, dict) or not isinstance(device.get("backend"), str):
            return 0, "profile has an invalid calibrated backend"
        entries = device.get("profiles", [])
        if not isinstance(entries, list):
            return 0, f"profile has no calibrated formats for {device['backend']}"
        costs: dict[tuple[int, int, int, int], tuple[float, float]] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            try:
                key = tuple(int(entry[name]) for name in (
                    "ggml_type_id", "input_width", "expert_width",
                    "bytes_per_expert_component",
                ))
                costs[key] = (
                    float(entry["cpu_ns_per_expert_component"]),
                    float(entry["upload_ns_per_expert_component"]),
                )
            except (KeyError, TypeError, ValueError):
                continue
        for components in layer_formats:
            try:
                cpu_ns = sum(costs[tuple(component)][0] for component in components)
                upload_ns = sum(costs[tuple(component)][1] for component in components)
            except KeyError:
                return 0, f"profile has no exact component match for {device['backend']}"
            if not cpu_ns > 0 or not upload_ns > 0:
                return 0, f"profile contains invalid costs for {device['backend']}"
            best_uploads = min(
                range(expert_used + 1),
                key=lambda uploads: max(
                    (expert_used - uploads) * cpu_ns,
                    uploads * upload_ns,
                ),
            )
            solved.append(best_uploads)

    conservative = min(solved, default=0)
    if conservative == 0:
        return 0, "calibration selected the established all-CPU expert path"
    if conservative >= expert_used:
        return 0, "calibration selected the established all-GPU cache path"
    return conservative, (
        f"planner-ready calibration selected {conservative} GPU and "
        f"{expert_used - conservative} CPU route positions"
    )


def calibrated_hybrid_gpu_experts(
    model: ModelInfo,
    profile_path: Path,
    current_identity: dict[str, Any],
) -> tuple[int, str]:
    try:
        profile = load_hardware_profile(profile_path)
    except HardwareProfileError as exc:
        return 0, f"automatic hybrid routing disabled: {exc}"
    reasons = planner_profile_reasons(profile, current_identity)
    if reasons:
        return 0, f"automatic hybrid routing disabled: {reasons[0]}"
    expert_used = model.expert_used_count
    if expert_used is None:
        return 0, "automatic hybrid routing disabled: model top-k metadata is unavailable"
    try:
        layouts = inspect_expert_layer_formats(model.requested_path)
    except ESEError as exc:
        return 0, f"automatic hybrid routing disabled: {exc}"
    return _solve_calibrated_hybrid(profile, layouts, expert_used)


def _calibrated_expert_cost_bounds(
    model: ModelInfo, profile_path: Path
) -> tuple[float, float]:
    try:
        profile = load_hardware_profile(profile_path)
    except HardwareProfileError as exc:
        raise ESEError(f"cannot load calibrated upload costs: {exc}") from exc
    layouts = inspect_expert_layer_formats(model.requested_path)
    contention = profile.get("measurements", {}).get("cpu_cache_contention", {})
    devices = contention.get("devices", []) if isinstance(contention, dict) else []
    if not layouts or not isinstance(devices, list) or not devices:
        raise ESEError("calibration has no model upload-cost matrix")
    predicted_cpu: list[float] = []
    predicted_upload: list[float] = []
    for device in devices:
        if not isinstance(device, dict) or not isinstance(device.get("profiles"), list):
            raise ESEError("calibration has an invalid device upload-cost matrix")
        costs: dict[tuple[int, int, int, int], tuple[float, float]] = {}
        for entry in device["profiles"]:
            if not isinstance(entry, dict):
                continue
            try:
                key = tuple(int(entry[name]) for name in (
                    "ggml_type_id",
                    "input_width",
                    "expert_width",
                    "bytes_per_expert_component",
                ))
                cpu_value = float(entry["cpu_ns_per_expert_component"])
                upload_value = float(entry["upload_ns_per_expert_component"])
            except (KeyError, TypeError, ValueError):
                continue
            if (
                math.isfinite(cpu_value)
                and cpu_value > 0
                and math.isfinite(upload_value)
                and upload_value > 0
            ):
                costs[key] = (cpu_value, upload_value)
        for components in layouts:
            try:
                component_costs = [costs[tuple(component)] for component in components]
            except KeyError as exc:
                raise ESEError("calibration has no exact cost for a model component") from exc
            predicted_cpu.append(sum(cost[0] for cost in component_costs))
            predicted_upload.append(sum(cost[1] for cost in component_costs))
    if (
        not predicted_cpu
        or not predicted_upload
        or not all(math.isfinite(value) and value > 0 for value in predicted_cpu)
        or not all(math.isfinite(value) and value > 0 for value in predicted_upload)
    ):
        raise ESEError("calibration produced no valid expert cost bounds")
    return max(predicted_cpu), max(predicted_upload)


def _common_prefix_len(left: str, right: str) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def discover_sibling_engram_file(model_path: Path) -> Path | None:
    """Locate a sibling companion Engram/PLE .gguf_file next to a model file."""
    parent = model_path.parent
    if not parent.is_dir():
        return None
    try:
        entries = list(parent.iterdir())
    except OSError:
        return None
    try:
        model_resolved = model_path.resolve()
    except OSError:
        model_resolved = model_path
    model_stem = model_path.stem.lower()
    candidates: list[Path] = []
    for entry in entries:
        try:
            if not entry.is_file():
                continue
            resolved = entry.resolve()
        except OSError:
            continue
        if resolved == model_resolved:
            continue
        lower = entry.name.lower()
        if (
            lower.endswith(".gguf_file")
            and ("engram" in lower or "ple" in lower)
            and "imatrix" not in lower
        ):
            candidates.append(resolved)
    if not candidates:
        return None
    candidates.sort(
        key=lambda cand: (
            -_common_prefix_len(model_stem, cand.stem.lower()),
            cand.name.lower(),
            cand.name,
        )
    )
    return candidates[0]


def inspect_model(path: Path) -> ModelInfo:
    shards = discover_model_shards(path)
    non_expert_bytes: int | None = None
    has_ple_tensor: bool | None = None
    try:
        metadata, first_tensors = read_gguf_index(shards[0])
        has_ple_tensor = any(t["name"] == "per_layer_token_embd.weight" for t in first_tensors)
        total_non_expert = sum(
            int(t["span_bytes"])
            for t in first_tensors
            if not _EXPERT_TENSOR_RE.search(t["name"])
        )
        for shard in shards[1:]:
            _, shard_tensors = read_gguf_index(shard)
            if not has_ple_tensor:
                has_ple_tensor = any(
                    t["name"] == "per_layer_token_embd.weight" for t in shard_tensors
                )
            total_non_expert += sum(
                int(t["span_bytes"])
                for t in shard_tensors
                if not _EXPERT_TENSOR_RE.search(t["name"])
            )
        if first_tensors or len(shards) > 1:
            non_expert_bytes = total_non_expert
    except ESEError as exc:
        metadata = {"_ese.metadata_warning": str(exc)}
    return ModelInfo(
        requested_path=shards[0],
        shards=shards,
        total_bytes=sum(item.stat().st_size for item in shards),
        metadata=metadata,
        non_expert_bytes=non_expert_bytes,
        has_ple_tensor=has_ple_tensor,
    )


def _model_text(model: ModelInfo) -> str:
    return f"{model.architecture} {model.name} {model.requested_path.name}".lower()


def select_policy(
    model: ModelInfo,
    hardware: HardwareInfo,
    requested: str = "auto",
) -> tuple[str, str]:
    if requested != "auto":
        return requested, f"selected explicitly with --policy {requested}"

    free_vram = hardware.free_vram
    available_ram = hardware.host.available_bytes
    text = _model_text(model)

    if model.is_moe and available_ram and model.total_bytes > int(available_ram * 0.90):
        if os.name == "nt":
            return (
                "hybrid",
                f"MoE size {human_bytes(model.total_bytes)} exceeds 90% of available RAM "
                f"({human_bytes(available_ram)}); use CPU-backed hybrid MoE offloading on Windows "
                "(bounded RAM expert cache requires Linux)",
            )
        return (
            "stream",
            f"MoE size {human_bytes(model.total_bytes)} exceeds 90% of available RAM "
            f"({human_bytes(available_ram)}); use deferred disk-backed experts",
        )
    if "gpt-oss" in text and available_ram and model.total_bytes > max(
        free_vram, int(available_ram * 0.70)
    ):
        if os.name == "nt":
            return (
                "hybrid",
                "GPT-OSS exceeds the safe resident-memory budget; use CPU-backed hybrid MoE offloading on Windows "
                "(bounded RAM expert cache requires Linux)",
            )
        return (
            "stream",
            "GPT-OSS exceeds the safe resident-memory budget; use deferred experts",
        )
    if model.is_moe and (not free_vram or model.total_bytes > int(free_vram * 0.85)):
        if os.name == "nt":
            return (
                "hybrid",
                "MoE weights do not fit safely in free VRAM; use CPU-backed hybrid MoE offloading on Windows "
                "(bounded RAM expert cache requires Linux)",
            )
        return (
            "cache",
            "MoE weights do not fit safely in free VRAM; use bounded RAM leases and adaptive VRAM residency",
        )
    if free_vram and model.total_bytes <= int(free_vram * 0.85):
        return (
            "resident",
            f"model fits within 85% of detected free VRAM ({human_bytes(free_vram)})",
        )
    if model.is_moe:
        if os.name == "nt":
            return (
                "hybrid",
                "GPU capacity was not detected; use CPU-backed hybrid MoE offloading on Windows "
                "(bounded RAM expert cache requires Linux)",
            )
        return "cache", "GPU capacity was not detected; use the bounded RAM expert tier on CPU"
    return "resident", "dense/non-MoE model; use the native resident/auto-fit path"


def auto_tensor_split(gpus: Sequence[GPUInfo]) -> str | None:
    if len(gpus) < 2:
        return None
    weights = [max(1, gpu.free_bytes) for gpu in gpus]
    total = sum(weights)
    percentages = [round(value * 100 / total) for value in weights]
    percentages[-1] += 100 - sum(percentages)
    return ",".join(str(max(1, value)) for value in percentages)


def _mib_ceil(value: int, option: str) -> str:
    if value < MIB:
        raise ESEError(f"{option} must be at least 1MiB")
    return str((value + MIB - 1) // MIB)


def _mib_nonnegative(value: int, option: str) -> str:
    if value < 0:
        raise ESEError(f"{option} cannot be negative")
    return str((value + MIB - 1) // MIB)


def _default_expert_ram_cache(
    hardware: HardwareInfo,
    model: ModelInfo | None = None,
    selected_policy: str = "cache",
) -> int:
    available = hardware.host.available_bytes
    if available <= 0:
        return 512 * MIB
    if selected_policy == "stream":
        cap = int(available * 0.65)
    else:
        reserve = max(4 * GIB, min(8 * GIB, available // 5))
        cap = min(max(512 * MIB, available - reserve), int(available * 0.80))
    if model is not None and model.total_bytes > 0:
        target = min(model.total_bytes, cap)
    else:
        target = min(4 * GIB, available // 8) if available < 16 * GIB else cap
    return max(MIB, target)


def _default_expert_vram_cache(hardware: HardwareInfo, reserve_vram: int) -> int:
    if not hardware.gpus:
        return 0
    usable_per_device = min(max(0, gpu.free_bytes - reserve_vram) for gpu in hardware.gpus)
    # The native GPU-resident zero-sync expert cache clamps cleanly against exact
    # post-KV / post-compute free VRAM minus --expert-vram-reserve-mib, so pass
    # the full usable headroom rather than capping at a legacy 2 GiB slice.
    return usable_per_device if usable_per_device >= 64 * MIB else 0


def _kv_headroom_expert_floor(hardware: HardwareInfo, reserve_vram: int) -> int:
    if not hardware.gpus:
        return 0
    usable_per_device = min(max(0, gpu.free_bytes - reserve_vram) for gpu in hardware.gpus)
    candidate = min(2 * GIB, usable_per_device // 4)
    return candidate if candidate >= 64 * MIB else 0


def _default_moe_batch_args(
    hardware: HardwareInfo,
    context: int,
    batch_size: int | None,
    ubatch_size: int | None,
) -> tuple[str, ...]:
    tight_long_ctx = (
        context >= 524_288
        and bool(hardware.gpus)
        and min(gpu.total_bytes for gpu in hardware.gpus) <= 12 * GIB
    )
    default_b = 512 if tight_long_ctx else 1024
    default_ub = 256 if tight_long_ctx else 512
    return ("-b", str(batch_size or default_b), "-ub", str(ubatch_size or default_ub))


_KV_BYTES_PER_ELEMENT: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
    "turbo4_0": 66.0 / 128.0,
    "turbo3_tcq": 52.0 / 128.0,
    "bc5_tmu": 66.0 / 128.0,
    "bc6h": 18.0 / 48.0,
}

_FLASH_KV_INELIGIBLE_ARCHES = frozenset({
    "mamba", "mamba2", "rwkv6", "rwkv7", "deepseek2", "glm_dsa", "glm5next",
    "openpangu", "t5", "t5encoder", "inkling2_loop", "deepseek4", "deepseek41",
})


def _meta_value(metadata: dict[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in metadata:
            return metadata[key]
    return None


def _meta_per_layer_int(value: Any, n_layers: int) -> list[int] | None:
    if isinstance(value, (list, tuple)):
        if len(value) >= n_layers and all(isinstance(v, int) and not isinstance(v, bool) for v in value[:n_layers]):
            return [int(v) for v in value[:n_layers]]
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return [int(value)] * n_layers
    return None


def _meta_per_layer_bool(value: Any, n_layers: int) -> list[bool] | None:
    if isinstance(value, (list, tuple)) and len(value) >= n_layers:
        return [bool(v) for v in value[:n_layers]]
    if isinstance(value, (bool, int)):
        return [bool(value)] * n_layers
    return None


def flash_kv_stream_eligible(model: ModelInfo) -> bool:
    arch = model.architecture
    if arch in _FLASH_KV_INELIGIBLE_ARCHES:
        return False
    lora_kv = _first_positive_int(
        model.metadata,
        (f"{arch}.attention.kv_lora_rank", "llama.attention.kv_lora_rank"),
    )
    if lora_kv:
        return False
    blocks = model.block_count
    if not blocks or blocks < 2:
        return False
    return True


def estimate_kv_bytes(model: ModelInfo, context: int, kv_type: str) -> int | None:
    """Estimate total K+V cache bytes across attention layers from GGUF metadata."""
    if context <= 0:
        return None
    bpe = _KV_BYTES_PER_ELEMENT.get(kv_type.lower())
    if bpe is None:
        return None
    arch = model.architecture
    blocks = model.block_count
    if not blocks or blocks <= 0:
        return None

    n_head = _meta_per_layer_int(
        _meta_value(model.metadata, (f"{arch}.attention.head_count", "llama.attention.head_count")),
        blocks,
    )
    n_head_kv = _meta_per_layer_int(
        _meta_value(model.metadata, (f"{arch}.attention.head_count_kv", "llama.attention.head_count_kv")),
        blocks,
    )
    if n_head_kv is None:
        n_head_kv = n_head
    if n_head_kv is None:
        return None

    n_embd = _first_positive_int(
        model.metadata,
        (f"{arch}.embedding_length", "llama.embedding_length"),
    )
    key_len = _meta_per_layer_int(
        _meta_value(model.metadata, (f"{arch}.attention.key_length", "llama.attention.key_length")),
        blocks,
    )
    if key_len is None:
        if n_embd and n_head and all(h > 0 for h in n_head):
            key_len = [max(1, n_embd // h) for h in n_head]
        else:
            return None
    val_len = _meta_per_layer_int(
        _meta_value(model.metadata, (f"{arch}.attention.value_length", "llama.attention.value_length")),
        blocks,
    )
    if val_len is None:
        val_len = key_len

    swa_key_len = _first_positive_int(
        model.metadata,
        (f"{arch}.attention.key_length_swa", "llama.attention.key_length_swa"),
    )
    swa_val_len = _first_positive_int(
        model.metadata,
        (f"{arch}.attention.value_length_swa", "llama.attention.value_length_swa"),
    ) or swa_key_len
    swa_pattern = _meta_per_layer_bool(
        _meta_value(model.metadata, (f"{arch}.attention.sliding_window_pattern",)),
        blocks,
    )

    # Hybrid recurrent/attention models (e.g. Qwen3.5/3.8/Qwen4) only allocate KV on full_attention_interval layers.
    full_interval = _first_positive_int(
        model.metadata,
        (f"{arch}.full_attention_interval", "llama.full_attention_interval"),
    )
    nextn = _first_positive_int(
        model.metadata,
        (f"{arch}.nextn_predict_layers", "llama.nextn_predict_layers"),
    ) or 0
    main_blocks = blocks - nextn if (0 < nextn < blocks) else blocks
    n_shared_kv = _first_positive_int(
        model.metadata,
        (f"{arch}.attention.shared_kv_layers",),
    ) or 0
    kv_layer_limit = main_blocks - n_shared_kv if (0 < n_shared_kv < main_blocks) else main_blocks

    total = 0.0
    attn_layers = 0
    for il in range(kv_layer_limit):
        if full_interval and full_interval > 1 and ((il + 1) % full_interval != 0):
            continue
        hk = n_head_kv[il]
        if hk <= 0:
            continue
        attn_layers += 1
        is_swa = bool(swa_pattern[il]) if swa_pattern is not None else False
        dk = swa_key_len if (is_swa and swa_key_len) else key_len[il]
        dv = swa_val_len if (is_swa and swa_val_len) else val_len[il]
        total += float(context) * float(hk) * float(dk + dv) * bpe
    if attn_layers == 0:
        return None
    return int(round(total))


def prescan_kv_profile(
    model: ModelInfo,
    hardware: HardwareInfo,
    kv_type: str,
    *,
    policy: str = "resident",
    reserve_vram: int = GIB,
    slots: int = 1,
    expert_vram_cache: int | None = None,
) -> dict[str, Any]:
    """Prescan GGUF metadata + available VRAM to derive an Elastic KV soft context ceiling."""
    est_4k = estimate_kv_bytes(model, 4096, kv_type)
    bytes_per_token = int(math.ceil(est_4k / 4096.0)) if est_4k else None
    arch = model.architecture
    model_ctx = _first_positive_int(
        model.metadata,
        (f"{arch}.context_length", "llama.context_length"),
    ) if arch else None

    n_gpus = len(hardware.gpus)
    if n_gpus > 0:
        compute_headroom = sum(min(512 * MIB, g.total_bytes // 16) for g in hardware.gpus)
        if policy == "resident":
            weights_vram = model.total_bytes
            extra_vram = 0
        else:
            if model.non_expert_bytes is not None and model.non_expert_bytes > 0:
                weights_vram = min(model.total_bytes, model.non_expert_bytes)
            else:
                weights_vram = min(model.total_bytes, max(model.total_bytes // 4, 256 * MIB))
            extra_vram = (
                (expert_vram_cache if expert_vram_cache is not None else _kv_headroom_expert_floor(hardware, reserve_vram))
                * n_gpus
                if policy in ("hybrid", "cache", "stream")
                else 0
            )
        available_kv_vram = max(
            0,
            hardware.free_vram - weights_vram - extra_vram - reserve_vram * n_gpus - compute_headroom,
        )
    else:
        available_kv_vram = max(0, hardware.host.available_bytes // 4)

    min_init = max(4096, int(slots) * 2048)
    cap_ctx = min(model_ctx, 262_144) if model_ctx else 131_072
    if bytes_per_token and bytes_per_token > 0 and available_kv_vram > 0:
        raw_soft = int((available_kv_vram * 0.85) // bytes_per_token)
        raw_soft = (raw_soft // 256) * 256
        soft_limit = max(min_init, min(cap_ctx, raw_soft)) if raw_soft >= 2048 else min_init
    else:
        soft_limit = min(cap_ctx, max(min_init, 32_768))
    initial_ctx = min(soft_limit, ((min_init + 255) // 256) * 256)
    return {
        "kv_type": kv_type,
        "bytes_per_token": bytes_per_token,
        "available_kv_vram_bytes": available_kv_vram,
        "initial_ctx": initial_ctx,
        "soft_limit": soft_limit,
        "model_context_length": model_ctx,
    }


_KV_BLOCK_SIZES: dict[str, int] = {
    "q8_0": 32,
    "q4_0": 32,
    "turbo4_0": 128,
    "turbo3_tcq": 128,
    "bc5_tmu": 128,
}


def _model_head_dims(model: ModelInfo | None) -> tuple[int, int] | None:
    if model is None or model.architecture == "qwen4exp":
        return None
    arch = model.architecture
    if not arch:
        return None
    k_val = _first_positive_int(
        model.metadata,
        (f"{arch}.attention.key_length", "llama.attention.key_length"),
    )
    v_val = _first_positive_int(
        model.metadata,
        (f"{arch}.attention.value_length", "llama.attention.value_length"),
    )
    if k_val is None:
        embd = _first_positive_int(
            model.metadata,
            (f"{arch}.embedding_length", "llama.embedding_length"),
        )
        heads = _first_positive_int(
            model.metadata,
            (f"{arch}.attention.head_count", "llama.attention.head_count"),
        )
        if embd and heads:
            k_val = embd // heads
    if k_val is None or k_val <= 0:
        return None
    return (k_val, v_val if (v_val and v_val > 0) else k_val)


def choose_kv_type(
    requested: str,
    context: int,
    hardware: HardwareInfo,
    reserve_vram: int,
    model: ModelInfo | None = None,
) -> str:
    head_dims = _model_head_dims(model)
    if requested != "auto":
        block = _KV_BLOCK_SIZES.get(requested.lower())
        if block and head_dims is not None:
            dk, dv = head_dims
            if dk % block != 0 or dv % block != 0:
                raise ESEError(
                    f"--kv {requested} requires attention head_dim divisible by {block} "
                    f"(model has head_dim_k={dk}, head_dim_v={dv}); use a compatible KV type such as q8_0, q4_0, or f16"
                )
        return requested
    usable_vram = max(0, hardware.free_vram - reserve_vram)
    selected = (
        "q4_0"
        if (context > 131_072 or (hardware.gpus and usable_vram < 4 * GIB))
        else "q8_0"
    )
    block = _KV_BLOCK_SIZES.get(selected)
    if block and head_dims is not None:
        dk, dv = head_dims
        if dk % block != 0 or dv % block != 0:
            return "f16"
    return selected


def _default_threads(logical_cpus: int) -> tuple[int, int]:
    decode = max(1, min(8, logical_cpus // 2 if logical_cpus > 2 else logical_cpus))
    batch = max(decode, min(32, logical_cpus))
    return decode, batch


def _moe_placement_args(
    model: ModelInfo,
    gpu_resident_moe: int | None,
    *,
    require_cpu_layer: bool,
) -> list[str]:
    keep = 0 if gpu_resident_moe is None else gpu_resident_moe
    if keep < 0:
        raise ESEError("--gpu-resident-moe cannot be negative")
    blocks = model.block_count
    if keep == 0:
        return ["--cpu-moe"]
    if blocks is None:
        raise ESEError(
            "--gpu-resident-moe requires a readable GGUF block_count; "
            "use --cpu-moe after -- as a conservative fallback"
        )
    if keep > blocks or (require_cpu_layer and keep >= blocks):
        limit = blocks - 1 if require_cpu_layer else blocks
        raise ESEError(f"--gpu-resident-moe must be at most {limit} for this model")
    if keep == blocks:
        return []
    return ["--n-cpu-moe", str(blocks - keep)]


def build_launch_plan(
    *,
    model: ModelInfo,
    hardware: HardwareInfo,
    binary: Path,
    policy: str = "auto",
    context: int = 65_536,
    slots: int = 1,
    host: str = "127.0.0.1",
    port: int = 8080,
    threads: int | None = None,
    batch_threads: int | None = None,
    batch_size: int | None = None,
    ubatch_size: int | None = None,
    kv_type: str = "auto",
    reserve_vram: int = GIB,
    gpu_layers: int | None = None,
    gpu_resident_moe: int | None = None,
    tensor_split: str | None = None,
    prefetch_tail: int = 0,
    expert_ram_cache: int | None = None,
    expert_ram_staging: int | None = None,
    expert_vram_cache: int | None = None,
    expert_prefill_staging: int | None = None,
    expert_storage_backend: str | None = None,
    expert_load_workers: int = 0,
    expert_cache_min_observations: int = 2,
    hybrid_gpu_experts: int = 0,
    hybrid_cpu_ns_per_expert: int = 0,
    hybrid_upload_ns_per_expert: int = 0,
    hybrid_maximum_drift_ppm: int = 4_000_000,
    hybrid_minimum_cpu_calls: int = 64,
    hybrid_selection: str = "automatic hybrid routing was not evaluated",
    flash_kv_dir: Path | None = None,
    flash_kv_ram: int | None = None,
    flash_kv_disk: int | None = None,
    flash_kv_vram: int | None = None,
    flash_kv_host: int | None = None,
    flash_kv_top_k_pages: int | None = None,
    flash_kv_stream: bool = False,
    auto_flash_kv: bool = True,
    dual_gpu: bool = False,
    kv_auto: bool = False,
    kv_max_ctx: int | None = None,
    kv_grow_step: int | None = None,
    jinja: bool | None = None,
    extra_args: Sequence[str] = (),
) -> LaunchPlan:
    placement = _native_placement(
        hardware, extra_args, gpu_layers=gpu_layers, tensor_split=tensor_split,
    )
    hardware = placement.hardware
    gpu_layers = placement.gpu_layers
    tensor_split = placement.tensor_split
    if slots < 1:
        raise ESEError("--slots must be positive")
    if context < slots or context % slots:
        raise ESEError("--context must divide evenly across --slots")
    if reserve_vram < 0:
        raise ESEError("--reserve-vram cannot be negative")
    if gpu_layers is not None and gpu_layers < 0:
        raise ESEError("--gpu-layers cannot be negative")
    if not 0 <= prefetch_tail <= 32:
        raise ESEError("--prefetch-tail must be between 0 and 32")
    selected_policy, reason = select_policy(model, hardware, policy)
    if slots > 1:
        single_seq_only_archs = {
            "openpangu",
            "deepseek41",
            "nemotron_h",
            "falcon_h1",
            "inkling2_loop",
        }
        if model.architecture in single_seq_only_archs:
            raise ESEError(
                f"concurrent sessions are not supported for {model.architecture} "
                f"(single-sequence recurrent state only; use --slots 1)"
            )
        if any(arg == "--swa-compress" for arg in extra_args):
            raise ESEError(
                "--swa-compress currently supports a single session only; "
                "omit --swa-compress or use --slots 1"
            )
    decode_default, batch_default = _default_threads(hardware.logical_cpus)
    threads = threads or decode_default
    batch_threads = batch_threads or batch_default
    dual_plan = plan_dual_gpu_placement(
        hardware.gpus,
        model,
        dual_gpu=dual_gpu,
        reserve_vram=reserve_vram,
    )
    effective_kv_request = kv_type
    if effective_kv_request == "auto" and dual_plan.get("prefer_bc5_tmu"):
        head_dims = _model_head_dims(model)
        if head_dims is None or (head_dims[0] % 128 == 0 and head_dims[1] % 128 == 0):
            effective_kv_request = "bc5_tmu"
    kv = choose_kv_type(effective_kv_request, context, hardware, reserve_vram, model=model)
    split = tensor_split or (
        None
        if placement.split_mode == "none"
        else (dual_plan.get("tensor_split") or auto_tensor_split(hardware.gpus))
    )
    if expert_storage_backend not in (None, "mmap", "pread", "io_uring"):
        raise ESEError("--expert-storage-backend must be mmap, pread, or io_uring")
    if not 0 <= expert_load_workers <= 8:
        raise ESEError("--expert-load-workers must be between 0 and 8")
    if expert_load_workers and selected_policy not in ("cache", "stream"):
        raise ESEError("--expert-load-workers requires cache or stream policy")
    if expert_cache_min_observations < 1:
        raise ESEError("--expert-cache-min-observations must be at least 1")
    if expert_prefill_staging is not None and expert_prefill_staging < 0:
        raise ESEError("--expert-prefill-staging cannot be negative")
    if expert_prefill_staging and selected_policy not in ("cache", "stream"):
        raise ESEError("--expert-prefill-staging requires cache or stream policy")
    if hybrid_gpu_experts < 0 or hybrid_gpu_experts > 64:
        raise ESEError("hybrid GPU experts must be between 0 and 64")
    if hybrid_gpu_experts and (
        hybrid_cpu_ns_per_expert <= 0 or hybrid_upload_ns_per_expert <= 0
    ):
        raise ESEError("hybrid routing requires positive calibrated runtime guard costs")
    if hybrid_maximum_drift_ppm < 1_000_000:
        raise ESEError("hybrid runtime guard drift must be at least 1000000 ppm")
    if hybrid_minimum_cpu_calls < 1:
        raise ESEError("hybrid runtime guard requires at least one CPU call")

    args: list[str] = ["-m", str(model.requested_path)]
    if gpu_layers is None:
        args.extend([
            "--memory-policy",
            policy,
            "--max-ram",
            f"{hardware.host.available_bytes}B",
            "--reserve-vram",
            f"{reserve_vram}B",
            "--min-kv-quality",
            "turbo4",
            "--max-context",
            str(context),
            "--resource-preference",
            "balanced",
        ])
    args.extend([
        "-c",
        str(context),
        "-np",
        str(slots),
        "--host",
        host,
        "--port",
        str(port),
        "-t",
        str(threads),
        "-tb",
        str(batch_threads),
        "-fa",
        "on",
        "-ctk",
        kv,
        "-ctv",
        kv,
    ])
    extra_set = set(placement.extra_args)
    kv_auto_effective = bool(kv_auto or "--kv-auto" in extra_set or "--kv-elastic" in extra_set or kv_max_ctx is not None)
    kv_prescan: dict[str, Any] = prescan_kv_profile(
        model,
        hardware,
        kv,
        policy=selected_policy,
        reserve_vram=reserve_vram,
        slots=slots,
        expert_vram_cache=expert_vram_cache,
    )
    resolved_kv_soft_limit = (
        int(kv_max_ctx)
        if kv_max_ctx is not None and kv_max_ctx > 0
        else kv_prescan.get("soft_limit")
    )
    resolved_kv_initial_ctx = kv_prescan.get("initial_ctx")
    if kv_auto_effective:
        if "--kv-auto" not in extra_set and "--kv-elastic" not in extra_set:
            args.append("--kv-auto")
        if kv_max_ctx is not None and kv_max_ctx > 0 and "--kv-max-ctx" not in extra_set:
            args.extend(("--kv-max-ctx", str(int(kv_max_ctx))))
        if kv_grow_step is not None and kv_grow_step > 0 and "--kv-grow-step" not in extra_set:
            args.extend(("--kv-grow-step", str(int(kv_grow_step))))
        # Replace fixed -c with initial auto-start size when --kv-auto is active so VRAM starts tiny
        for idx_arg in range(len(args) - 1):
            if args[idx_arg] == "-c":
                args[idx_arg + 1] = "0"
                break
    has_explicit_ngram = any(
        arg in ("--ngram-file", "--ple")
        or arg.startswith("--ngram-file=")
        or arg.startswith("--ple=")
        for arg in placement.extra_args
    )
    if (
        not has_explicit_ngram
        and model.architecture == "qwen4exp"
        and len(model.shards) <= 1
        and model.split_count <= 1
        and model.has_ple_tensor is False
    ):
        sibling_engram = discover_sibling_engram_file(model.requested_path)
        if sibling_engram is not None:
            args.extend(("--ngram-file", str(sibling_engram)))
            if "--defer-ple" not in extra_set:
                args.append("--defer-ple")
    if model.architecture == "qwen4exp":
        has_explicit_ple_mode = any(
            arg == "--ese-ple-mode" or arg.startswith("--ese-ple-mode=")
            for arg in placement.extra_args
        )
        if os.name != "nt" and not has_explicit_ple_mode:
            args.extend(("--ese-ple-mode", "mmap"))
        has_explicit_ssm_bf16 = any(
            arg in ("--ssm-state-bf16", "--no-ssm-state-bf16")
            for arg in placement.extra_args
        )
        if slots > 1 and not has_explicit_ssm_bf16:
            args.append("--ssm-state-bf16")
        has_explicit_spec = any(
            arg in ("--spec-type", "-md", "--model-draft", "--draft", "--draft-max", "--no-spec")
            or arg.startswith("--spec-type=")
            for arg in placement.extra_args
        )
        has_cuda_gpu = any(g.backend == "cuda" for g in hardware.gpus)
        if (
            1 <= slots <= 16
            and model.nextn_predict_layers > 0
            and has_cuda_gpu
            and not has_explicit_spec
        ):
            args.extend(("--spec-type", "mtp:n_max=1,p_min=0.0"))
    if "--jinja" not in extra_set and "--no-jinja" not in extra_set:
        if jinja is True:
            args.append("--jinja")
        elif jinja is False:
            args.append("--no-jinja")
        elif model.architecture == "gemma4" or model.has_chat_template:
            args.append("--jinja")
    env: dict[str, str] = {}
    has_explicit_device = any(
        arg in ("-dev", "--device") or arg.startswith("--device=")
        for arg in placement.extra_args
    )
    if dual_plan.get("device_arg") and not has_explicit_device:
        args.extend(("-dev", str(dual_plan["device_arg"])))
    for override_spec in dual_plan.get("override_tensors", ()):
        if override_spec not in extra_set:
            args.extend(("--override-tensor", str(override_spec)))
    cuda_gpus = [g for g in hardware.gpus if g.backend == "cuda"]
    vk_gpus = [g for g in hardware.gpus if g.backend == "vulkan"]
    if cuda_gpus and vk_gpus:
        vk_indices = [
            str(g.vulkan_index if g.vulkan_index is not None else g.index)
            for g in vk_gpus
            if g.vendor != "nvidia"
        ]
        env["GGML_VK_VISIBLE_DEVICES"] = ",".join(vk_indices)
    if split:
        args.extend(("--tensor-split", split))
    if expert_prefill_staging is not None:
        args.extend((
            "--expert-prefill-staging-mib",
            _mib_nonnegative(expert_prefill_staging, "--expert-prefill-staging"),
        ))

    if selected_policy == "resident":
        args.extend(("-ngl", str(gpu_layers if gpu_layers is not None else 99)))
        if gpu_layers is None and hardware.gpus and model.total_bytes > int(hardware.free_vram * 0.85):
            args.append("--fit")
        if batch_size is not None:
            args.extend(("-b", str(batch_size)))
        if ubatch_size is not None:
            args.extend(("-ub", str(ubatch_size)))

    elif selected_policy == "hybrid":
        if gpu_layers is not None:
            raise ESEError("--gpu-layers currently requires --policy resident")
        if not model.is_moe:
            raise ESEError("--policy hybrid requires a sparse MoE model")
        args.extend(("-ngl", "99"))
        args.extend(
            _moe_placement_args(model, gpu_resident_moe, require_cpu_layer=False)
        )
        vram_cache = (
            expert_vram_cache
            if expert_vram_cache is not None
            else _default_expert_vram_cache(hardware, reserve_vram)
        )
        if vram_cache and "--expert-vram-cache-mib" not in set(placement.extra_args):
            args.extend(
                (
                    "--expert-vram-cache-mib",
                    _mib_ceil(vram_cache, "--expert-vram-cache"),
                    "--expert-vram-reserve-mib",
                    _mib_nonnegative(reserve_vram, "--reserve-vram"),
                )
            )
        args.extend(_default_moe_batch_args(hardware, context, batch_size, ubatch_size))

    elif selected_policy in ("cache", "stream"):
        if os.name == "nt":
            raise ESEError(
                f"--policy {selected_policy} uses the bounded expert RAM cache, which currently requires Linux; "
                "use --policy hybrid or --policy resident on Windows"
            )
        if gpu_layers is not None:
            raise ESEError("--gpu-layers currently requires --policy resident")
        if not model.is_moe:
            raise ESEError(f"--policy {selected_policy} requires a sparse MoE model")
        # Streaming must not pin the model's potentially enormous CPU tensor
        # storage. Keep bounded exact CUDA staging available independently;
        # GGML_CUDA_NO_PINNED remains the user's global emergency kill switch.
        env["GGML_CUDA_NO_MODEL_PINNED"] = "1"
        backend = expert_storage_backend or ("pread" if selected_policy == "stream" else "mmap")
        if hybrid_gpu_experts and backend != "pread":
            hybrid_gpu_experts = 0
            hybrid_selection = (
                "automatic hybrid routing disabled: planner calibration covers "
                "the pread bounded-lease path"
            )
        if prefetch_tail > 0:
            if backend != "mmap":
                raise ESEError("--prefetch-tail requires --expert-storage-backend mmap")
            env["LLAMA_EXPERT_PREFETCH"] = "1"
            env["LLAMA_EXPERT_PREFETCH_TAIL"] = str(min(prefetch_tail, 32))

        ram_cache = (
            _default_expert_ram_cache(hardware, model=model, selected_policy=selected_policy)
            if expert_ram_cache is None
            else expert_ram_cache
        )
        vram_cache = (
            expert_vram_cache
            if expert_vram_cache is not None
            else _default_expert_vram_cache(hardware, reserve_vram)
        )
        if (
            hybrid_gpu_experts == 0
            and hybrid_selection == "calibration selected the established all-CPU expert path"
        ):
            # A positive adaptive cache sends decode experts to the GPU even
            # without a mixed split. Apply the selected CPU endpoint to its
            # cache capacity as well as the route count.
            vram_cache = 0
        args.extend(("-ngl", "99"))
        if selected_policy == "stream":
            args.append("--defer-experts")
        args.extend(
            _moe_placement_args(model, gpu_resident_moe, require_cpu_layer=True)
        )
        args.extend(
            (
                "--expert-ram-cache-mib",
                _mib_ceil(ram_cache, "--expert-ram-cache"),
                "--expert-storage-backend",
                backend,
                "--expert-cache-min-observations",
                str(expert_cache_min_observations),
            )
        )
        if expert_ram_staging is not None:
            if expert_ram_staging > ram_cache:
                raise ESEError("--expert-ram-staging cannot exceed --expert-ram-cache")
            args.extend(
                (
                    "--expert-ram-staging-mib",
                    _mib_ceil(expert_ram_staging, "--expert-ram-staging"),
                )
            )
        if expert_load_workers:
            args.extend(("--expert-load-workers", str(expert_load_workers)))
        if vram_cache:
            args.extend(
                (
                    "--expert-vram-cache-mib",
                    _mib_ceil(vram_cache, "--expert-vram-cache"),
                    "--expert-vram-reserve-mib",
                    _mib_nonnegative(reserve_vram, "--reserve-vram"),
                )
            )
            if hybrid_gpu_experts:
                args.extend(
                    (
                        "--expert-hybrid-gpu-experts",
                        str(hybrid_gpu_experts),
                        "--expert-hybrid-cpu-ns-per-expert",
                        str(hybrid_cpu_ns_per_expert),
                        "--expert-hybrid-upload-ns-per-expert",
                        str(hybrid_upload_ns_per_expert),
                        "--expert-hybrid-maximum-drift-ppm",
                        str(hybrid_maximum_drift_ppm),
                        "--expert-hybrid-minimum-cpu-calls",
                        str(hybrid_minimum_cpu_calls),
                    )
                )
        elif hybrid_gpu_experts:
            hybrid_gpu_experts = 0
            hybrid_selection = "automatic hybrid routing disabled: expert VRAM cache is unavailable"
        args.extend(_default_moe_batch_args(hardware, context, batch_size, ubatch_size))

    else:
        raise ESEError(f"unknown policy: {selected_policy}")

    args.extend(placement.extra_args)

    # ESE FlashKV planning: prefix cache options + automatic/explicit live CUDA KV streaming.
    native_has_nkvo = "-nkvo" in extra_set or "--no-kv-offload" in extra_set
    native_has_stream = "--flash-kv-stream" in extra_set or "--flash-kv-vram-mib" in extra_set

    resolved_flash_kv_dir: Path | None = flash_kv_dir
    resolved_flash_kv_ram_mib: int | None = None
    resolved_flash_kv_disk_mib: int | None = None
    if flash_kv_ram is not None:
        if flash_kv_ram < 0:
            raise ESEError("--flash-kv-ram cannot be negative")
        resolved_flash_kv_ram_mib = int(_mib_nonnegative(flash_kv_ram, "--flash-kv-ram"))
    if flash_kv_disk is not None:
        if flash_kv_disk < MIB:
            raise ESEError("--flash-kv-disk must be at least 1MiB")
        resolved_flash_kv_disk_mib = int(_mib_ceil(flash_kv_disk, "--flash-kv-disk"))
    if flash_kv_vram is not None and flash_kv_vram < 0:
        raise ESEError("--flash-kv-vram cannot be negative")
    if flash_kv_host is not None and flash_kv_host < 0:
        raise ESEError("--flash-kv-host cannot be negative")
    if flash_kv_stream and flash_kv_vram is not None:
        raise ESEError("--flash-kv-stream cannot be combined with --flash-kv-vram")
    if flash_kv_host is not None and flash_kv_host > 0 and resolved_flash_kv_dir is None and "--flash-kv-dir" not in extra_set:
        raise ESEError("--flash-kv-host requires --flash-kv-dir PATH for the NVMe swap ring")
    if flash_kv_top_k_pages is not None and flash_kv_top_k_pages < 0:
        raise ESEError("--flash-kv-top-k-pages cannot be negative")

    if resolved_flash_kv_dir is not None and "--flash-kv-dir" not in extra_set:
        args.extend(("--flash-kv-dir", str(resolved_flash_kv_dir)))
    if resolved_flash_kv_ram_mib is not None and "--flash-kv-ram-mib" not in extra_set:
        args.extend(("--flash-kv-ram-mib", str(resolved_flash_kv_ram_mib)))
    if resolved_flash_kv_disk_mib is not None and "--flash-kv-disk-mib" not in extra_set:
        args.extend(("--flash-kv-disk-mib", str(resolved_flash_kv_disk_mib)))

    estimated_kv = estimate_kv_bytes(model, context, kv)
    flash_kv_stream_mode = "off"
    resolved_flash_kv_vram_mib: int | None = None
    resolved_flash_kv_host_mib: int | None = None
    flash_kv_selection = "live KV streaming not needed"

    if native_has_stream:
        flash_kv_stream_mode = "explicit"
        flash_kv_selection = "configured via forwarded native FlashKV flags"
    elif flash_kv_stream:
        if not hardware.gpus:
            raise ESEError("--flash-kv-stream requires at least one CUDA GPU")
        if native_has_nkvo:
            raise ESEError("--flash-kv-stream cannot be combined with -nkvo / --no-kv-offload")
        flash_kv_stream_mode = "all"
        resolved_flash_kv_vram_mib = 1
        flash_kv_selection = "explicit --flash-kv-stream (stream all eligible attention KV layers)"
        args.append("--flash-kv-stream")
    elif flash_kv_vram is not None:
        if flash_kv_vram == 0:
            flash_kv_stream_mode = "off"
            flash_kv_selection = "live KV streaming disabled by --flash-kv-vram 0"
        else:
            if not hardware.gpus:
                raise ESEError("--flash-kv-vram requires at least one CUDA GPU")
            if native_has_nkvo:
                raise ESEError("--flash-kv-vram cannot be combined with -nkvo / --no-kv-offload")
            mib = int(_mib_ceil(flash_kv_vram, "--flash-kv-vram"))
            flash_kv_stream_mode = "budget"
            resolved_flash_kv_vram_mib = mib
            flash_kv_selection = f"explicit --flash-kv-vram-mib {mib} (PCIe-speed-aware overflow streaming)"
            args.extend(("--flash-kv-vram-mib", str(mib)))
    elif not auto_flash_kv:
        flash_kv_selection = "automatic live KV streaming disabled by --no-auto-flash-kv"
    elif native_has_nkvo:
        flash_kv_selection = "disabled because -nkvo / --no-kv-offload was requested"
    elif not hardware.gpus:
        flash_kv_selection = "CPU-only execution; CUDA live KV streaming unavailable"
    elif placement.split_mode in ("graph", "attn"):
        flash_kv_selection = f"disabled under --split-mode {placement.split_mode}"
    elif not flash_kv_stream_eligible(model):
        flash_kv_selection = "model architecture uses resident MLA/recurrent KV"
    elif estimated_kv is not None:
        n_gpus = len(hardware.gpus)
        compute_headroom = sum(min(512 * MIB, g.total_bytes // 16) for g in hardware.gpus)
        if selected_policy == "resident":
            weights_vram = model.total_bytes
            extra_vram = 0
        else:
            # Hybrid/cache/stream keep non-expert weights on GPU + a baseline expert VRAM floor
            # (the runtime gives remaining post-KV VRAM to GPU experts). Use exact GGUF non-expert
            # tensor byte sum when available instead of a coarse 25% total_bytes heuristic.
            if model.non_expert_bytes is not None and model.non_expert_bytes > 0:
                weights_vram = min(model.total_bytes, model.non_expert_bytes)
            else:
                weights_vram = min(model.total_bytes, max(model.total_bytes // 4, 256 * MIB))
            extra_vram = (
                (expert_vram_cache if expert_vram_cache is not None else _kv_headroom_expert_floor(hardware, reserve_vram))
                * n_gpus
                if selected_policy in ("hybrid", "cache", "stream")
                else 0
            )
        available_kv_vram = max(
            0,
            hardware.free_vram - weights_vram - extra_vram - reserve_vram * n_gpus - compute_headroom,
        )
        if estimated_kv > available_kv_vram:
            host_ok = hardware.host.available_bytes >= estimated_kv + GIB
            nvme_ok = (
                (resolved_flash_kv_dir is not None or "--flash-kv-dir" in extra_set)
                and hardware.host.available_bytes >= 2 * GIB
            )
            if host_ok or nvme_ok:
                if available_kv_vram <= 256 * MIB:
                    flash_kv_stream_mode = "auto"
                    resolved_flash_kv_vram_mib = 1
                    flash_kv_selection = (
                        f"auto-enabled --flash-kv-stream: estimated KV ({human_bytes(estimated_kv)}) "
                        f"exceeds free KV VRAM headroom ({human_bytes(available_kv_vram)})"
                    )
                    args.append("--flash-kv-stream")
                else:
                    budget_mib = max(256, available_kv_vram // MIB)
                    flash_kv_stream_mode = "auto"
                    resolved_flash_kv_vram_mib = budget_mib
                    flash_kv_selection = (
                        f"auto-enabled --flash-kv-vram-mib {budget_mib}: estimated KV "
                        f"({human_bytes(estimated_kv)}) exceeds free KV VRAM headroom "
                        f"({human_bytes(available_kv_vram)}); keeping slow-PCIe GPUs resident first"
                    )
                    args.extend(("--flash-kv-vram-mib", str(budget_mib)))
                if not host_ok and nvme_ok and flash_kv_host is None and "--flash-kv-host-mib" not in extra_set:
                    host_budget_mib = max(1, (hardware.host.available_bytes - 2 * GIB) // MIB)
                    resolved_flash_kv_host_mib = host_budget_mib
                    args.extend(("--flash-kv-host-mib", str(host_budget_mib)))
                    flash_kv_selection += (
                        f"; auto-enabled --flash-kv-host-mib {host_budget_mib} NVMe live spill "
                        f"(available RAM {human_bytes(hardware.host.available_bytes)})"
                    )
            else:
                flash_kv_selection = (
                    f"estimated KV ({human_bytes(estimated_kv)}) exceeds VRAM headroom "
                    f"({human_bytes(available_kv_vram)}), and available host RAM "
                    f"({human_bytes(hardware.host.available_bytes)}) is too tight for pinned streaming "
                    f"(pass --flash-kv-dir PATH to enable NVMe live spill)"
                )
        else:
            flash_kv_selection = (
                f"estimated KV ({human_bytes(estimated_kv)}) fits within KV VRAM headroom "
                f"({human_bytes(available_kv_vram)}); keeping all KV resident"
            )

    if flash_kv_host is not None and "--flash-kv-host-mib" not in extra_set:
        if flash_kv_host == 0:
            resolved_flash_kv_host_mib = 0
        else:
            host_mib = 1 if flash_kv_host <= MIB else int(_mib_ceil(flash_kv_host, "--flash-kv-host"))
            resolved_flash_kv_host_mib = host_mib
            args.extend(("--flash-kv-host-mib", str(host_mib)))
            if flash_kv_stream_mode == "off" and not native_has_stream and hardware.gpus and not native_has_nkvo:
                flash_kv_stream_mode = "all"
                resolved_flash_kv_vram_mib = 1
                args.append("--flash-kv-stream")
                flash_kv_selection = f"enabled --flash-kv-stream with --flash-kv-host-mib {host_mib} NVMe live spill"

    if flash_kv_top_k_pages is not None and flash_kv_top_k_pages > 0 and "--flash-kv-top-k-pages" not in extra_set and "--flash-kv-sparse" not in extra_set:
        args.extend(("--flash-kv-top-k-pages", str(int(flash_kv_top_k_pages))))
        if flash_kv_stream_mode == "off" and not native_has_stream and hardware.gpus and not native_has_nkvo:
            flash_kv_stream_mode = "all"
            resolved_flash_kv_vram_mib = 1
            args.append("--flash-kv-stream")
            flash_kv_selection = f"enabled --flash-kv-stream with opt-in sparse Top-K ({flash_kv_top_k_pages} pages)"

    return LaunchPlan(
        policy=selected_policy,
        reason=reason,
        model=model,
        hardware=hardware,
        binary=binary,
        environment=env,
        arguments=tuple(args),
        context=context,
        slots=slots,
        hybrid_gpu_experts=hybrid_gpu_experts if selected_policy in ("cache", "stream") else 0,
        hybrid_selection=(
            hybrid_selection
            if selected_policy in ("cache", "stream")
            else "automatic hybrid routing is not used by the selected policy"
        ),
        flash_kv_dir=resolved_flash_kv_dir,
        flash_kv_ram_mib=resolved_flash_kv_ram_mib,
        flash_kv_disk_mib=resolved_flash_kv_disk_mib,
        flash_kv_stream_mode=flash_kv_stream_mode,
        flash_kv_vram_mib=resolved_flash_kv_vram_mib,
        flash_kv_host_mib=resolved_flash_kv_host_mib,
        estimated_kv_bytes=estimated_kv,
        flash_kv_selection=flash_kv_selection,
        dual_gpu_selection=str(dual_plan.get("reason", "single-tier GPU placement")),
        kv_auto=kv_auto_effective,
        kv_soft_limit=resolved_kv_soft_limit,
        kv_bytes_per_token=kv_prescan.get("bytes_per_token"),
        kv_initial_ctx=resolved_kv_initial_ctx if kv_auto_effective else context,
    )


def _repo_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def _execution_environment(plan: LaunchPlan) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(plan.environment)
    if os.name != "nt":
        runtime_library_dir = str(plan.binary.parent)
        inherited_library_path = environment.get("LD_LIBRARY_PATH")
        environment["LD_LIBRARY_PATH"] = (
            f"{runtime_library_dir}{os.pathsep}{inherited_library_path}"
            if inherited_library_path
            else runtime_library_dir
        )
    return environment


def _plan_with_port(plan: LaunchPlan, port: int) -> LaunchPlan:
    arguments = list(plan.arguments)
    replaced = False
    idx = 0
    while idx < len(arguments):
        if arguments[idx] == "--port":
            if idx + 1 >= len(arguments):
                raise ESEError("planned server command has no valid --port option")
            arguments[idx + 1] = str(port)
            replaced = True
            idx += 2
        else:
            idx += 1
    if not replaced:
        raise ESEError("planned server command has no valid --port option")
    return dataclasses.replace(plan, arguments=tuple(arguments))


def _baseline_hybrid_plan(plan: LaunchPlan) -> LaunchPlan:
    arguments = list(plan.arguments)
    if "--expert-hybrid-gpu-experts" not in arguments:
        raise ESEError("calibration did not produce a mixed hybrid plan to validate")
    for option in (
        "--expert-hybrid-gpu-experts",
        "--expert-hybrid-cpu-ns-per-expert",
        "--expert-hybrid-upload-ns-per-expert",
        "--expert-hybrid-maximum-drift-ppm",
        "--expert-hybrid-minimum-cpu-calls",
    ):
        try:
            position = arguments.index(option)
        except ValueError:
            continue
        del arguments[position : position + 2]
    return dataclasses.replace(
        plan,
        arguments=tuple(arguments),
        hybrid_gpu_experts=0,
        hybrid_selection="workload A/B established-path control",
    )


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _http_json(
    port: int,
    path: str,
    payload: dict[str, Any] | None,
    timeout: float,
) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            parsed = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        raise ESEError(f"server request {path} failed: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ESEError(f"server request {path} returned non-object JSON")
    return parsed


def _parse_expert_cache_telemetry(log_path: Path) -> dict[str, Any]:
    prefix = "expert_cache_stats: "
    guard_prefix = "expert_hybrid_guard: "
    layers: list[dict[str, Any]] = []
    totals: list[dict[str, Any]] = []
    guard_failures: list[dict[str, Any]] = []
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise ESEError(f"cannot read server telemetry: {exc}") from exc
    for line in lines:
        guard_position = line.find(guard_prefix)
        if guard_position >= 0:
            try:
                guard = json.loads(line[guard_position + len(guard_prefix) :])
            except json.JSONDecodeError as exc:
                raise ESEError(f"server emitted malformed hybrid-guard telemetry: {exc}") from exc
            if not isinstance(guard, dict):
                raise ESEError("server emitted non-object hybrid-guard telemetry")
            guard_failures.append(guard)
        position = line.find(prefix)
        if position < 0:
            continue
        try:
            item = json.loads(line[position + len(prefix) :])
        except json.JSONDecodeError as exc:
            raise ESEError(f"server emitted malformed expert-cache telemetry: {exc}") from exc
        if not isinstance(item, dict):
            raise ESEError("server emitted non-object expert-cache telemetry")
        if item.get("level") == "vram-layer":
            layers.append(item)
        elif item.get("level") == "vram-total":
            totals.append(item)
    return {"layers": layers, "totals": totals, "guard_failures": guard_failures}


def _validated_hybrid_telemetry(telemetry: dict[str, Any]) -> dict[str, int]:
    layers = telemetry.get("layers")
    totals = telemetry.get("totals")
    guard_failures = telemetry.get("guard_failures")
    if not isinstance(guard_failures, list):
        raise ESEError("hybrid server omitted runtime-guard telemetry state")
    if guard_failures:
        first = guard_failures[0]
        reason = first.get("reason", "unknown") if isinstance(first, dict) else "unknown"
        detail = ""
        if isinstance(first, dict) and reason == "cpu-drift":
            observed = first.get("cpu_compute_ns")
            calls = first.get("cpu_compute_calls")
            predicted = first.get("cpu_ns_per_expert")
            positions = first.get("cpu_route_positions")
            if all(isinstance(value, int) and value > 0 for value in (observed, calls, predicted, positions)):
                drift = observed / (calls * predicted * positions)
                detail = f", observed/predicted={drift:.3f}x"
        elif isinstance(first, dict) and reason == "upload-drift":
            misses = first.get("misses")
            predicted = first.get("upload_ns_per_expert")
            observed_values = [first.get(name) for name in (
                "lease_acquire_ns", "transfer_submit_ns", "transfer_wait_ns"
            )]
            if (
                isinstance(misses, int) and misses > 0
                and isinstance(predicted, int) and predicted > 0
                and all(isinstance(value, int) and value >= 0 for value in observed_values)
            ):
                drift = sum(observed_values) / (misses * predicted)
                detail = f", observed/predicted={drift:.3f}x"
        raise ESEError(
            f"hybrid runtime guard revoked the mixed route during validation ({reason}{detail})"
        )
    if not isinstance(layers, list) or not layers:
        raise ESEError("hybrid server emitted no per-layer expert-cache telemetry")
    if not isinstance(totals, list) or len(totals) != 1 or not isinstance(totals[0], dict):
        raise ESEError("hybrid server did not emit exactly one aggregate expert-cache record")
    total = totals[0]
    layer_fields = (
        "routes",
        "route_positions",
        "gpu_route_positions",
        "hits",
        "misses",
        "lease_acquire_ns",
        "lease_uploads",
        "transfer_submit_ns",
        "transfer_wait_ns",
        "load_bytes",
        "cpu_compute_ns",
        "cpu_compute_calls",
    )
    sums = {field: 0 for field in layer_fields}
    seen_layers: set[int] = set()
    for item in layers:
        if not isinstance(item, dict):
            raise ESEError("hybrid server emitted a non-object per-layer telemetry record")
        layer = item.get("layer")
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
            raise ESEError("hybrid server emitted an invalid telemetry layer index")
        if layer in seen_layers:
            raise ESEError(f"hybrid server emitted duplicate telemetry for layer {layer}")
        seen_layers.add(layer)
        for field in layer_fields:
            value = item.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ESEError(f"hybrid layer telemetry has invalid {field}")
            sums[field] += value

    for field in (
        "hits",
        "misses",
        "lease_uploads",
        "transfer_submit_ns",
        "transfer_wait_ns",
        "load_bytes",
        "cpu_compute_ns",
        "cpu_compute_calls",
    ):
        value = total.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ESEError(f"hybrid aggregate telemetry has invalid {field}")
        if value != sums[field]:
            raise ESEError(f"hybrid per-layer {field} does not reconcile with its aggregate")
    forced_fallbacks = total.get("forced_fallbacks")
    if (
        isinstance(forced_fallbacks, bool)
        or not isinstance(forced_fallbacks, int)
        or forced_fallbacks < 0
    ):
        raise ESEError("hybrid aggregate telemetry has invalid forced_fallbacks")
    if forced_fallbacks != 0:
        raise ESEError("hybrid execution used a forbidden host-tensor fallback")
    if sums["routes"] <= 0 or sums["route_positions"] <= 0:
        raise ESEError("hybrid telemetry did not observe routed expert work")
    if not 0 < sums["gpu_route_positions"] < sums["route_positions"]:
        raise ESEError("hybrid telemetry did not prove both CPU and GPU route partitions")
    return {
        "layers": len(seen_layers),
        **sums,
        "forced_fallbacks": forced_fallbacks,
    }


def _validated_calibration_drift(
    telemetry_summary: dict[str, int], predicted_upload_ns_per_expert: float
) -> float:
    if not math.isfinite(predicted_upload_ns_per_expert) or predicted_upload_ns_per_expert <= 0:
        raise ESEError("calibrated expert upload prediction is invalid")
    misses = telemetry_summary.get("misses", 0)
    if misses < 3:
        raise ESEError("hybrid workload observed too few cache misses to validate calibration")
    observed_ns = sum(
        telemetry_summary.get(field, 0)
        for field in ("lease_acquire_ns", "transfer_submit_ns", "transfer_wait_ns")
    )
    if observed_ns <= 0:
        raise ESEError("hybrid workload reported no measured upload-path time")
    drift = observed_ns / (predicted_upload_ns_per_expert * misses)
    if not math.isfinite(drift) or drift > HYBRID_MAX_CALIBRATION_DRIFT:
        raise ESEError(
            "live upload-path timing contradicts calibration "
            f"({drift:.3f}x observed/predicted; limit {HYBRID_MAX_CALIBRATION_DRIFT:.1f}x)"
        )
    return drift


def _validated_cpu_calibration_drift(
    telemetry_summary: dict[str, int],
    predicted_cpu_ns_per_expert: float,
    cpu_route_positions: int,
) -> float:
    if not math.isfinite(predicted_cpu_ns_per_expert) or predicted_cpu_ns_per_expert <= 0:
        raise ESEError("calibrated expert CPU prediction is invalid")
    if cpu_route_positions <= 0:
        raise ESEError("hybrid plan has no CPU route positions")
    calls = telemetry_summary.get("cpu_compute_calls", 0)
    observed_ns = telemetry_summary.get("cpu_compute_ns", 0)
    if calls < 3 or observed_ns <= 0:
        raise ESEError("hybrid workload observed too little CPU-branch timing data")
    predicted_ns = predicted_cpu_ns_per_expert * cpu_route_positions * calls
    drift = observed_ns / predicted_ns
    if not math.isfinite(drift) or drift > HYBRID_MAX_CALIBRATION_DRIFT:
        raise ESEError(
            "live CPU-branch timing contradicts calibration "
            f"({drift:.3f}x observed/predicted; limit {HYBRID_MAX_CALIBRATION_DRIFT:.1f}x)"
        )
    return drift


def _completion_result(
    port: int, prompt: str, tokens: int, seed: int, timeout: float
) -> tuple[str, float]:
    from fractions import Fraction

    response = _http_json(
        port,
        "/completion",
        {
            "prompt": prompt,
            "n_predict": tokens,
            "temperature": 0,
            "seed": seed,
            "cache_prompt": False,
            "ignore_eos": True,
        },
        timeout,
    )
    if not isinstance(response, dict):
        raise ESEError("completion response must be an object")
    content = response.get("content")
    timings = response.get("timings")
    if not isinstance(content, str) or not isinstance(timings, dict):
        raise ESEError("completion response omitted content or timings")
    for count in (response.get("tokens_predicted"), timings.get("predicted_n")):
        if type(count) is not int or count != tokens:
            raise ESEError("completion did not generate the full requested token count")
    prompt_n = timings.get("prompt_n")
    if (type(prompt_n) is not int or prompt_n <= 0
            or type(response.get("tokens_evaluated")) is not int
            or response["tokens_evaluated"] != prompt_n
            or response.get("truncated") is not False):
        raise ESEError("completion prompt counts are inconsistent or truncated")
    predicted_ms = timings.get("predicted_ms")
    if (type(predicted_ms) not in (int, float)
            or (type(predicted_ms) is float and not math.isfinite(predicted_ms))
            or predicted_ms <= 0):
        raise ESEError("completion response omitted valid decode duration")
    try:
        speed = float(Fraction(tokens) * 1000 / Fraction(predicted_ms))
    except (ValueError, OverflowError, ZeroDivisionError) as exc:
        raise ESEError("completion throughput is unrepresentable") from exc
    if not math.isfinite(speed) or speed <= 0:
        raise ESEError("completion throughput must be finite and positive")
    reported_speed = timings.get("predicted_per_second")
    if reported_speed is not None:
        if isinstance(reported_speed, bool) or not isinstance(reported_speed, (int, float)):
            raise ESEError("completion decode throughput contradicts its counts and duration")
        try:
            reported_value = float(reported_speed)
        except (ValueError, OverflowError) as exc:
            raise ESEError("completion decode throughput contradicts its counts and duration") from exc
        if (not math.isfinite(reported_value) or reported_value <= 0
                or not math.isclose(reported_value, speed, rel_tol=0.001, abs_tol=0.001)):
            raise ESEError("completion decode throughput contradicts its counts and duration")
    return hashlib.sha256(content.encode("utf-8")).hexdigest(), speed


def _run_hybrid_validation_server(
    plan: LaunchPlan,
    *,
    label: str,
    prompt: str,
    tokens: int,
    samples: int,
    warmups: int,
    startup_timeout: float,
    request_timeout: float,
    log_path: Path,
) -> dict[str, Any]:
    port = _free_tcp_port()
    plan = _plan_with_port(plan, port)
    result: dict[str, Any] | None = None
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            plan.command(),
            env=_execution_environment(plan),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + startup_timeout
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise ESEError(
                        f"{label} server exited during startup with code {process.returncode}"
                    )
                try:
                    _http_json(port, "/health", None, 2.0)
                    break
                except ESEError:
                    time.sleep(0.25)
            else:
                raise ESEError(
                    f"{label} server did not become healthy within {startup_timeout:.0f}s"
                )

            for index in range(warmups):
                _completion_result(
                    port, prompt, tokens, 1234 + index, request_timeout
                )
            hashes: list[str] = []
            speeds: list[float] = []
            for index in range(samples):
                output_hash, speed = _completion_result(
                    port,
                    prompt,
                    tokens,
                    4321 + index,
                    request_timeout,
                )
                hashes.append(output_hash)
                speeds.append(speed)
            result = {
                "output_hashes": hashes,
                "tokens_per_second_samples": speeds,
                "tokens_per_second_median": statistics.median(speeds),
            }
        except ESEError as exc:
            log.flush()
            try:
                tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
            except OSError:
                tail = []
            detail = "\n".join(tail)
            raise ESEError(f"{exc}\n{detail}" if detail else str(exc)) from exc
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
    if result is None:
        raise ESEError(f"{label} server produced no validation result")
    result["expert_cache_telemetry"] = _parse_expert_cache_telemetry(log_path)
    return result


def _validate_hybrid(args: argparse.Namespace) -> int:
    if args.samples < 3:
        raise ESEError("--samples must be at least 3")
    if args.tokens < 2:
        raise ESEError("--tokens must be at least 2")
    if args.warmups < 0:
        raise ESEError("--warmups cannot be negative")
    if not math.isfinite(args.minimum_speedup) or args.minimum_speedup <= 1.0:
        raise ESEError("--minimum-speedup must be greater than 1.0")
    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0:
        raise ESEError("--startup-timeout must be positive")
    if not math.isfinite(args.request_timeout) or args.request_timeout <= 0:
        raise ESEError("--request-timeout must be positive")

    candidate = _plan_from_args(args, require_hybrid_verification=False)
    if candidate.hybrid_gpu_experts <= 0:
        raise ESEError(candidate.hybrid_selection)
    baseline = _baseline_hybrid_plan(candidate)
    current_identity = _placement_hardware_identity(candidate.hardware, collect_hardware_identity())
    evidence_path = args.hybrid_verification.expanduser().resolve()
    prompt = args.prompt or (
        "A careful local ESE benchmark validates deterministic expert routing, "
        "output parity, and stable decode throughput. " * 32
    )
    if args.evidence_dir is not None:
        args.evidence_dir = args.evidence_dir.expanduser().resolve()
        try:
            args.evidence_dir.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            raise ESEError(f"cannot create evidence directory {args.evidence_dir}: {exc}") from exc
        evidence_context = contextlib.nullcontext(str(args.evidence_dir))
    else:
        evidence_context = tempfile.TemporaryDirectory(prefix="ese-hybrid-validation-")
    with evidence_context as temporary:
        root = Path(temporary)
        baseline_result = _run_hybrid_validation_server(
            baseline,
            label="established-path",
            prompt=prompt,
            tokens=args.tokens,
            samples=args.samples,
            warmups=args.warmups,
            startup_timeout=args.startup_timeout,
            request_timeout=args.request_timeout,
            log_path=root / "baseline.log",
        )
        hybrid_result = _run_hybrid_validation_server(
            candidate,
            label="hybrid",
            prompt=prompt,
            tokens=args.tokens,
            samples=args.samples,
            warmups=args.warmups,
            startup_timeout=args.startup_timeout,
            request_timeout=args.request_timeout,
            log_path=root / "hybrid.log",
        )

    output_parity = baseline_result["output_hashes"] == hybrid_result["output_hashes"]
    baseline_speed = float(baseline_result["tokens_per_second_median"])
    hybrid_speed = float(hybrid_result["tokens_per_second_median"])
    speedup = hybrid_speed / baseline_speed
    telemetry_reason = None
    try:
        telemetry_summary = _validated_hybrid_telemetry(
            hybrid_result["expert_cache_telemetry"]
        )
        predicted_cpu_ns, predicted_upload_ns = _calibrated_expert_cost_bounds(
            candidate.model, args.hardware_profile
        )
        telemetry_summary["predicted_upload_ns_per_expert"] = round(predicted_upload_ns)
        telemetry_summary["upload_calibration_drift_ppm"] = round(
            _validated_calibration_drift(telemetry_summary, predicted_upload_ns) * 1_000_000
        )
        telemetry_summary["predicted_cpu_ns_per_expert"] = round(predicted_cpu_ns)
        cpu_positions = (candidate.model.expert_used_count or 0) - candidate.hybrid_gpu_experts
        telemetry_summary["cpu_calibration_drift_ppm"] = round(
            _validated_cpu_calibration_drift(
                telemetry_summary, predicted_cpu_ns, cpu_positions
            )
            * 1_000_000
        )
        telemetry_valid = True
    except ESEError as exc:
        telemetry_summary = {}
        telemetry_valid = False
        telemetry_reason = str(exc)
    passed = output_parity and telemetry_valid and speedup >= args.minimum_speedup
    result = {
        "passed": passed,
        "output_parity": output_parity,
        "output_hashes": hybrid_result["output_hashes"] if output_parity else [],
        "telemetry_valid": telemetry_valid,
        "telemetry_reason": telemetry_reason,
        "telemetry_summary": telemetry_summary,
        "baseline_tokens_per_second": baseline_speed,
        "hybrid_tokens_per_second": hybrid_speed,
        "speedup": speedup,
        "minimum_speedup": args.minimum_speedup,
        "samples": args.samples,
        "warmups": args.warmups,
        "tokens_per_sample": args.tokens,
    }
    _save_hybrid_verification(evidence_path, candidate, current_identity, result)
    output = {**result, "evidence": str(evidence_path), "gpu_experts": candidate.hybrid_gpu_experts}
    if args.json:
        print(json.dumps(output, indent=2, sort_keys=True))
    else:
        print(f"Hybrid workload verification: {'PASS' if passed else 'FAIL'}")
        print(f"Output parity: {'exact' if output_parity else 'failed'}")
        print(f"Live telemetry: {'valid' if telemetry_valid else telemetry_reason}")
        print(f"Established path: {baseline_speed:.3f} tok/s")
        print(f"Hybrid path:      {hybrid_speed:.3f} tok/s ({speedup:.3f}x)")
        print(f"Evidence: {evidence_path}")
    return 0 if passed else 2


def _cuda_runtime_requirements(binary: Path) -> tuple[int, tuple[int, int]]:
    min_driver = DEFAULT_MIN_CUDA_DRIVER_VERSION
    min_cc = DEFAULT_MIN_CUDA_COMPUTE_CAPABILITY
    marker = binary.parent / "ese-runtime.json"
    try:
        value = json.loads(marker.read_text(encoding="utf-8"))
        if isinstance(value.get("min_driver_cuda_version"), int):
            min_driver = value["min_driver_cuda_version"]
        cc = value.get("min_compute_capability")
        if (
            isinstance(cc, list)
            and len(cc) == 2
            and all(isinstance(part, int) for part in cc)
        ):
            min_cc = (cc[0], cc[1])
    except (OSError, ValueError, AttributeError):
        pass
    return min_driver, min_cc


def _cuda_runtime_is_compatible(binary: Path) -> bool:
    """Return True when the host CUDA driver and at least one visible GPU can run this binary."""
    info = cuda_driver_and_compute_capabilities()
    if info is None:
        return True
    driver_version, capabilities = info
    min_driver, min_cc = _cuda_runtime_requirements(binary)
    if driver_version < min_driver:
        return False
    if not capabilities:
        return False
    return any(cc >= min_cc for cc in capabilities)


def _select_packaged_binary(binary: Path, binary_root: Path, *, server_name: str) -> Path:
    """Select packaged Vulkan or CPU fallback runtime before loading an incompatible CUDA binary."""
    vulkan = binary_root / "vulkan" / "bin" / server_name
    cpu = binary_root / "cpu" / "bin" / server_name
    has_vulkan_bundle = vulkan.is_file()
    has_cpu_bundle = cpu.is_file()
    if not has_vulkan_bundle and not has_cpu_bundle:
        return binary

    if has_cpu_bundle:
        try:
            marker = json.loads(cpu.with_name("ese-runtime.json").read_text(encoding="utf-8"))
            valid_cpu = marker.get("cuda") is False
        except (OSError, ValueError, AttributeError):
            valid_cpu = False
        if not valid_cpu:
            raise ESEError("packaged CPU runtime is missing its CPU-only runtime marker")

    if has_vulkan_bundle:
        try:
            vk_marker = json.loads(vulkan.with_name("ese-runtime.json").read_text(encoding="utf-8"))
            valid_vk = vk_marker.get("cuda") is False and vk_marker.get("vulkan") is True
        except (OSError, ValueError, AttributeError):
            valid_vk = False
        if not valid_vk:
            raise ESEError("packaged Vulkan runtime is missing its Vulkan runtime marker")

    backend = os.environ.get("ESE_SERVER_BACKEND", "").strip().lower()
    if backend == "cpu" and has_cpu_bundle:
        return cpu.resolve()
    if backend in ("vulkan", "dual_gpu") and has_vulkan_bundle:
        return vulkan.resolve()
    if backend == "cuda":
        return binary
    if _server_supports_cuda(binary) and (
        not cuda_device_uuids() or not _cuda_runtime_is_compatible(binary)
    ):
        if has_vulkan_bundle and detect_vulkan_gpus():
            return vulkan.resolve()
        if has_cpu_bundle:
            return cpu.resolve()
    return binary


def _select_packaged_windows_binary(binary: Path, binary_root: Path) -> Path:
    """Select a separate packaged Vulkan or CPU server before loading a CUDA-linked PE."""
    return _select_packaged_binary(binary, binary_root, server_name="llama-server.exe")


def _resolve_binary(value: str | None, build_dir: Path | None = None) -> Path:
    server_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    if value:
        requested = Path(value).expanduser()
        if os.name == "nt" and not requested.suffix:
            requested = requested.with_suffix(".exe")
        return requested.resolve()
    if os.environ.get("ESE_SERVER"):
        requested = Path(os.environ["ESE_SERVER"]).expanduser()
        if os.name == "nt" and not requested.suffix:
            requested = requested.with_suffix(".exe")
        return requested.resolve()
    root = _repo_root()
    binary_root = build_dir if build_dir else root / "build"
    candidates = [
        binary_root / "bin" / server_name,
        binary_root / "bin" / "Release" / server_name,
        binary_root / "bin" / "RelWithDebInfo" / server_name,
        binary_root / "bin" / "Debug" / server_name,
    ]
    binary = next((candidate.resolve() for candidate in candidates if candidate.is_file()), candidates[0].resolve())
    if build_dir is None:
        if os.name == "nt":
            return _select_packaged_windows_binary(binary, binary_root)
        return _select_packaged_binary(binary, binary_root, server_name=server_name)
    return binary


def _windows_msvc_installation() -> str | None:
    if os.name != "nt":
        return None
    program_files = os.environ.get("ProgramFiles(x86)") or os.environ.get("ProgramFiles")
    if not program_files:
        return None
    vswhere = Path(program_files) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return None
    return _run_capture(
        (
            str(vswhere),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        )
    )


def _print_plan(plan: LaunchPlan, as_json: bool) -> None:
    if as_json:
        print(json.dumps(plan.as_dict(), indent=2, sort_keys=True))
        return
    print(f"Policy : {plan.policy}")
    print(f"Reason : {plan.reason}")
    print(f"Hybrid : {plan.hybrid_selection}")
    print(f"FlashKV: {plan.flash_kv_selection}")
    print(
        f"Slots  : {plan.slots} concurrent; "
        f"{plan.context // plan.slots} context each ({plan.context} total)"
    )
    print(
        f"Model  : {plan.model.name} | {human_bytes(plan.model.total_bytes)} | "
        f"{len(plan.model.shards)} shard(s)"
    )
    print(
        f"GGUF   : arch={plan.model.architecture or 'unknown'}, "
        f"blocks={plan.model.block_count or 'unknown'}, "
        f"experts={plan.model.expert_count or 'unknown'}"
    )
    print(
        f"Host   : RAM available {human_bytes(plan.hardware.host.available_bytes)}; "
        f"VRAM free {human_bytes(plan.hardware.free_vram)} across "
        f"{len(plan.hardware.gpus)} NVIDIA GPU(s)"
    )
    print("Command:")
    print(f"  {plan.shell_command()}")


def _doctor(as_json: bool) -> int:
    root = _repo_root()
    cmake = shutil.which("cmake")
    ninja = shutil.which("ninja")
    compiler = (
        shutil.which("c++")
        or shutil.which("g++")
        or shutil.which("clang++")
        or _windows_msvc_installation()
    )
    server = _resolve_binary(None)
    server_cuda = _server_supports_cuda(server)
    server_vulkan = _server_supports_vulkan(server)
    hardware = (
        _hardware_for_server(server)
        if server.is_file() and (not server_cuda or server_vulkan)
        else detect_hardware()
    )
    checks = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "repo_root": str(root),
        "cmake": cmake,
        "ninja": ninja,
        "compiler": compiler,
        "server": str(server),
        "server_exists": server.is_file(),
        "server_cuda": server_cuda,
        "server_vulkan": server_vulkan,
        "build_ready": bool(cmake and compiler),
        "ram_total": hardware.host.total_bytes,
        "ram_available": hardware.host.available_bytes,
        "gpus": [dataclasses.asdict(gpu) for gpu in hardware.gpus],
    }
    if as_json:
        print(json.dumps(checks, indent=2, sort_keys=True))
    else:
        print("Expert Streaming Engine doctor")
        print(f"  Platform : {checks['platform']}")
        print(f"  Python   : {checks['python']}")
        print(f"  CMake    : {cmake or 'missing'}")
        print(f"  Ninja    : {ninja or 'optional/not found'}")
        print(f"  Compiler : {compiler or 'missing'}")
        print(f"  Server   : {server} ({'ready' if server.is_file() else 'not built'})")
        print(
            f"  RAM      : {human_bytes(hardware.host.available_bytes)} available / "
            f"{human_bytes(hardware.host.total_bytes)} total"
        )
        if hardware.gpus:
            for gpu in hardware.gpus:
                print(
                    f"  GPU {gpu.index:<2}: {gpu.name} - "
                    f"{human_bytes(gpu.free_bytes)} free / {human_bytes(gpu.total_bytes)}"
                )
        else:
            print("  NVIDIA GPU: not detected")
    # ``doctor`` is also the stable machine-readable hardware probe used by
    # Studio.  A packaged runtime does not need CMake or a compiler, so their
    # absence must not turn a valid hardware report into a failed probe.
    # Callers that care about source-build readiness can inspect build_ready.
    return 0


def _build(args: argparse.Namespace) -> int:
    root = _repo_root()
    build_dir = Path(args.build_dir).expanduser().resolve()
    if args.clean and build_dir.exists():
        shutil.rmtree(build_dir)
    backend = args.backend
    if backend == "auto":
        backend = "cuda" if _find_nvidia_smi() or shutil.which("nvcc") else "cpu"

    configure = [
        "cmake",
        "-S",
        str(root),
        "-B",
        str(build_dir),
        f"-DCMAKE_BUILD_TYPE={args.build_type}",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=ON",
        "-DLLAMA_BUILD_SERVER=ON",
        f"-DGGML_CUDA={'ON' if backend == 'cuda' else 'OFF'}",
        f"-DGGML_VULKAN={'ON' if backend == 'vulkan' else 'OFF'}",
    ]
    if os.name == "nt":
        configure.extend(("-A", "x64"))
    elif shutil.which("ninja"):
        configure.extend(("-G", "Ninja"))
    print("+", shlex.join(configure))
    subprocess.run(configure, cwd=root, check=True)
    build = [
        "cmake",
        "--build",
        str(build_dir),
        "--config",
        args.build_type,
        "--target",
        "llama-server",
        "ese-hardware-bench",
        "-j",
        str(args.jobs),
    ]
    print("+", shlex.join(build))
    subprocess.run(build, cwd=root, check=True)
    print(f"Built server: {_resolve_binary(None, build_dir)}")
    print(f"Built calibration tool: {build_dir / 'bin' / 'ese-hardware-bench'}")
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    benchmark = Path(args.benchmark).expanduser().resolve()
    if not benchmark.is_file():
        raise ESEError(
            f"hardware benchmark not found: {benchmark}; build the "
            "ese-hardware-bench target or pass --benchmark"
        )
    model_path: Path | None = None
    expert_geometries: list[dict[str, Any]] = []
    if args.model is not None:
        requested_model = args.model.expanduser().resolve()
        if requested_model.is_dir():
            models = sorted(requested_model.glob("*.gguf"))
            if not models:
                raise ESEError(f"calibration model directory contains no GGUF files: {requested_model}")
            model_path = models[0]
        elif requested_model.is_file():
            model_path = requested_model
        else:
            raise ESEError(f"calibration model not found: {requested_model}")
        expert_geometries = inspect_expert_geometries(model_path)
        if not expert_geometries:
            raise ESEError(f"no routed expert tensors found in calibration model: {model_path}")
    identity = collect_hardware_identity()
    command = [
        str(benchmark),
        "--json",
        "--iterations",
        str(args.iterations),
        "--bytes",
        str(args.bytes),
    ]
    physical_cores = identity.get("cpu", {}).get("physical_cores", 0)
    if isinstance(physical_cores, int) and physical_cores > 0:
        command.extend(("--threads", str(physical_cores)))
    if model_path is not None:
        command.extend(("--model", str(model_path)))
        for geometry in expert_geometries:
            dimensions = geometry["dimensions"]
            command.extend(
                (
                    "--model-expert-spec",
                    "|".join(
                        str(value) for value in (
                            geometry["ggml_type"], dimensions[0], dimensions[1],
                            geometry["expert_count"], geometry["expert_component_bytes"],
                            geometry["data_offset"], geometry["shard"],
                        )
                    ),
                )
            )
    completed = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "unknown error"
        raise ESEError(f"hardware calibration failed: {detail}")
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise ESEError("hardware benchmark did not return valid JSON") from exc
    if not isinstance(result, dict) or not isinstance(result.get("measurements"), dict):
        raise ESEError("hardware benchmark JSON is missing measurements")
    source = result.get("benchmark_source")
    if not isinstance(source, dict):
        source = {}
    source = {
        **source,
        "binary": str(benchmark),
        "command": command,
    }
    try:
        profile = build_hardware_profile(
            identity, result["measurements"], benchmark_source=source
        )
        target = save_hardware_profile(profile, args.output)
    except HardwareProfileError as exc:
        raise ESEError(str(exc)) from exc
    payload = {
        "profile": str(target),
        "hardware_fingerprint": profile["hardware_fingerprint"],
        "measurements": profile["measurements"],
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"Hardware calibration saved: {target}")
        print(f"Fingerprint: {profile['hardware_fingerprint']}")
    return 0


def _hardware_profile_status(args: argparse.Namespace) -> int:
    try:
        profile = load_hardware_profile(args.profile)
        identity = collect_hardware_identity()
        reasons = stale_profile_reasons(profile, identity)
        planner_reasons = planner_profile_reasons(profile, identity)
    except HardwareProfileError as exc:
        raise ESEError(str(exc)) from exc
    payload = {
        "profile": str(args.profile),
        "valid": not reasons,
        "stale_reasons": reasons,
        "planner_ready": not planner_reasons,
        "planner_reasons": planner_reasons,
        "created_at": profile["created_at"],
        "hardware_fingerprint": profile["hardware_fingerprint"],
        "benchmark_source": profile["benchmark_source"],
        "measurements": profile["measurements"],
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"Hardware profile: {args.profile}")
        print(f"Status: {'ready' if not reasons else 'stale'}")
        for reason in reasons:
            print(f"  - {reason}")
        print(f"Planner: {'ready' if not planner_reasons else 'not ready'}")
        for reason in planner_reasons:
            print(f"  - {reason}")
    return 0 if not reasons else 2


def _add_plan_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("model", type=Path, help="GGUF file or first shard")
    parser.add_argument(
        "--policy",
        choices=POLICIES,
        default="auto",
        help="resident, static hybrid, bounded cache, or deferred stream; auto is recommended",
    )
    parser.add_argument("--binary", help="path to llama-server (or set ESE_SERVER)")
    parser.add_argument("-c", "--context", type=int, default=65_536)
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--batch-threads", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--ubatch-size", type=int)
    parser.add_argument(
        "--kv",
        choices=KNOWN_KV_TYPES,
        default="auto",
        help="KV cache format (bc5_tmu uses GPU hardware TMU texture compression at ~4.1-bit; bc6h is experimental)",
    )
    parser.add_argument(
        "--kv-auto",
        "--kv-elastic",
        dest="kv_auto",
        action="store_true",
        help="enable Elastic KV (boot tiny and grow live in VRAM up to a GGUF + free-VRAM prescanned soft limit)",
    )
    parser.add_argument(
        "--kv-max-ctx",
        type=int,
        default=None,
        metavar="N",
        help="override the prescanned soft context ceiling when using --kv-auto",
    )
    parser.add_argument(
        "--kv-grow-step",
        type=int,
        default=None,
        metavar="N",
        help="token chunk size for each Elastic KV growth step when using --kv-auto",
    )
    parser.add_argument(
        "--reserve-vram",
        type=parse_size,
        default=GIB,
        metavar="SIZE",
        help="VRAM safety reserve used by KV planning (default: 1GiB)",
    )
    parser.add_argument(
        "--gpu-layers",
        type=int,
        help="resident policy: fixed repeating-layer GPU offload count (disables native --fit)",
    )
    parser.add_argument(
        "--gpu-resident-moe",
        type=int,
        help="hybrid/stream: number of final MoE layers retained on GPU",
    )
    parser.add_argument(
        "--tensor-split",
        help="manual split such as 46,54; default is proportional to free VRAM",
    )
    parser.add_argument(
        "--dual-gpu",
        action="store_true",
        help=(
            "enable hybrid dGPU + iGPU placement with bandwidth/VRAM proportional split "
            "and zero-split guardrails on low-bandwidth legacy iGPUs"
        ),
    )
    parser.add_argument(
        "--prefetch-tail",
        type=int,
        default=0,
        help="mmap-backed cache/stream: stage N router-logit near-miss experts (0-32)",
    )
    parser.add_argument(
        "--expert-ram-cache",
        type=parse_size,
        help="cache/stream RAM expert capacity (default: one eighth of available RAM, capped at 4GiB)",
    )
    parser.add_argument(
        "--expert-ram-staging",
        type=parse_size,
        help=(
            "cache/stream reusable I/O staging bound "
            "(default: max(largest expert component, min(cache, 64MiB)))"
        ),
    )
    parser.add_argument(
        "--expert-vram-cache",
        type=parse_size,
        help="adaptive expert cache per GPU (default: one quarter of free VRAM after reserve, capped at 2GiB)",
    )
    parser.add_argument(
        "--expert-prefill-staging",
        type=parse_size,
        help=(
            "total two-lane whole-layer prefill staging per GPU; omitted lets "
            "the native planner size it automatically, 0 disables it"
        ),
    )
    parser.add_argument(
        "--expert-storage-backend",
        choices=("mmap", "pread", "io_uring"),
        help="exact expert source backend (default: mmap for cache, pread for stream)",
    )
    parser.add_argument(
        "--expert-load-workers",
        type=int,
        choices=range(9),
        default=0,
        help="parallel GPU-route expert reads sharing the RAM staging budget (0..8; default: synchronous)",
    )
    parser.add_argument(
        "--expert-cache-min-observations",
        type=int,
        default=2,
        help="minimum routes before adaptive VRAM admission (default: 2)",
    )
    parser.add_argument(
        "--hardware-profile",
        type=Path,
        default=default_profile_path(),
        help="topology-bound calibration profile used for automatic hybrid routing",
    )
    parser.add_argument(
        "--no-auto-hybrid",
        action="store_true",
        help="disable calibrated CPU/GPU expert route splitting",
    )
    parser.add_argument(
        "--hybrid-candidate",
        type=int,
        help=(
            "advanced: evaluate a mixed GPU route-position count; it remains disabled "
            "until this exact candidate passes validate-hybrid"
        ),
    )
    parser.add_argument(
        "--hybrid-verification",
        type=Path,
        default=default_hybrid_verification_path(),
        help="hardware/model/config-bound workload A/B verification evidence",
    )
    parser.add_argument(
        "--flash-kv-dir",
        type=Path,
        help="enable ESE FlashKV 4 KiB-aligned NVMe paged KV prefix cache in PATH",
    )
    parser.add_argument(
        "--flash-kv-ram",
        type=parse_size,
        metavar="SIZE",
        help="ESE FlashKV warm RAM prefix cache pool size (e.g. 2GiB)",
    )
    parser.add_argument(
        "--flash-kv-disk",
        type=parse_size,
        metavar="SIZE",
        help="ESE FlashKV NVMe prefix cache pool capacity (e.g. 16GiB)",
    )
    parser.add_argument(
        "--flash-kv-vram",
        type=parse_size,
        metavar="SIZE",
        help="ESE FlashKV live CUDA KV streaming VRAM budget (0 disables live streaming)",
    )
    parser.add_argument(
        "--flash-kv-host",
        type=parse_size,
        metavar="SIZE",
        help="ESE FlashKV live streaming host RAM budget (requires --flash-kv-dir; spills overflow to NVMe)",
    )
    parser.add_argument(
        "--flash-kv-top-k-pages",
        type=int,
        metavar="N",
        help="opt-in ESE FlashKV sparse Top-K page budget per full-attention layer during decode (16 tok/page)",
    )
    parser.add_argument(
        "--flash-kv-sparse",
        action="store_true",
        help="shorthand for --flash-kv-top-k-pages 128 (Phase 6B GPU-resident sparse decode, 1M-ready)",
    )
    parser.add_argument(
        "--flash-kv-stream",
        action="store_true",
        help="stream all eligible attention KV layers via CUDA ping-pong staging",
    )
    parser.add_argument(
        "--no-auto-flash-kv",
        action="store_true",
        help="disable automatic FlashKV live streaming when KV cache overflows VRAM",
    )
    jinja_group = parser.add_mutually_exclusive_group()
    jinja_group.add_argument(
        "--jinja",
        dest="jinja",
        action="store_true",
        default=None,
        help="enable llama-server Jinja chat templates (auto-enabled for Gemma 4 and GGUFs with tokenizer.chat_template)",
    )
    jinja_group.add_argument(
        "--no-jinja",
        dest="jinja",
        action="store_false",
        help="disable Jinja chat templates (overrides automatic detection)",
    )
    parser.add_argument("--json", action="store_true")


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ese",
        description=(
            "One front door for ESE Agent and resident, hybrid, cached, and disk-streamed ESE inference. "
            "Run bare `ese` (no subcommand) to launch the interactive ESE Agent TUI."
        ),
    )
    parser.add_argument("--version", action="version", version="ese 2.20.0")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser(
        "agent",
        help="launch the ESE-native autonomous coding and swarm agent (default when no subcommand is given)",
        add_help=False,
    )

    doctor = commands.add_parser("doctor", help="inspect build tools, RAM, and GPUs")
    doctor.add_argument("--json", action="store_true")

    build = commands.add_parser("build", help="configure and build llama-server")
    build.add_argument("--backend", choices=("auto", "cuda", "vulkan", "cpu"), default="auto")
    build.add_argument("--build-dir", default=str(_repo_root() / "build"))
    build.add_argument("--build-type", default="Release")
    build.add_argument("--jobs", type=int, default=max(1, os.cpu_count() or 1))
    build.add_argument("--clean", action="store_true")

    calibrate = commands.add_parser(
        "calibrate", help="measure this machine and save a topology-bound performance profile"
    )
    calibrate.add_argument(
        "--benchmark",
        default=str(_repo_root() / DEFAULT_HARDWARE_BENCH),
        help="path to the native ESE hardware benchmark",
    )
    calibrate.add_argument(
        "--model",
        type=Path,
        help="GGUF file, first shard, or directory for model-backed expert calibration",
    )
    calibrate.add_argument("--iterations", type=int, default=21)
    calibrate.add_argument("--bytes", type=parse_size, default=256 * MIB, metavar="SIZE")
    calibrate.add_argument("--output", type=Path, default=default_profile_path())
    calibrate.add_argument("--json", action="store_true")

    profile = commands.add_parser(
        "hardware-profile", help="inspect profile validity for the current topology"
    )
    profile.add_argument("--profile", type=Path, default=default_profile_path())
    profile.add_argument("--json", action="store_true")

    validate_hybrid = commands.add_parser(
        "validate-hybrid",
        help="A/B test calibrated hybrid decode before allowing automatic activation",
    )
    _add_plan_arguments(validate_hybrid)
    validate_hybrid.add_argument("--samples", type=int, default=5)
    validate_hybrid.add_argument("--warmups", type=int, default=1)
    validate_hybrid.add_argument("--tokens", type=int, default=16)
    validate_hybrid.add_argument("--minimum-speedup", type=float, default=1.02)
    validate_hybrid.add_argument("--prompt")
    validate_hybrid.add_argument("--startup-timeout", type=float, default=600.0)
    validate_hybrid.add_argument("--request-timeout", type=float, default=600.0)
    validate_hybrid.add_argument(
        "--evidence-dir", type=Path,
        help="retain native A/B server logs in a new directory, including on failure",
    )

    plan = commands.add_parser("plan", help="inspect the policy and native command")
    _add_plan_arguments(plan)

    serve = commands.add_parser("serve", help="plan and execute llama-server")
    _add_plan_arguments(serve)
    serve.add_argument("--dry-run", action="store_true")
    return parser


def _plan_from_args(
    args: argparse.Namespace, *, require_hybrid_verification: bool = True
) -> LaunchPlan:
    if args.context <= 0:
        raise ESEError("--context must be positive")
    if args.slots <= 0:
        raise ESEError("--slots must be positive")
    if not 1 <= args.port <= 65535:
        raise ESEError("--port must be between 1 and 65535")
    model = inspect_model(args.model)
    binary = _resolve_binary(args.binary)
    # A CPU-only packaged server must not inherit driver-visible GPUs from the
    # host.  Runtime-aware detection also lets the Windows CUDA marker select
    # GPU planning without requiring build tools in the installed package.
    hardware = _hardware_for_server(binary)
    placement = _native_placement(
        hardware, args.extra, gpu_layers=getattr(args, "gpu_layers", None),
        tensor_split=args.tensor_split,
    )
    hybrid_gpu_experts = 0
    current_identity: dict[str, Any] | None = None
    selected_policy, _ = select_policy(model, placement.hardware, args.policy)
    hybrid_selection = "automatic hybrid routing is not used by the selected policy"
    hybrid_candidate = getattr(args, "hybrid_candidate", None)
    if hybrid_candidate is not None and selected_policy not in ("cache", "stream"):
        raise ESEError("--hybrid-candidate requires the cache or stream policy")
    if args.no_auto_hybrid and hybrid_candidate is not None:
        raise ESEError("--hybrid-candidate cannot be combined with --no-auto-hybrid")
    if selected_policy in ("cache", "stream") and args.no_auto_hybrid:
        hybrid_selection = "automatic hybrid routing disabled by --no-auto-hybrid"
    elif selected_policy in ("cache", "stream"):
        if not placement.hardware.gpus:
            hybrid_selection = "automatic hybrid routing disabled: no CUDA device is selected"
        elif placement.split_mode in ("graph", "attn"):
            hybrid_selection = (
                "automatic hybrid routing disabled: native graph/attention splits "
                "change the calibrated expert component layouts"
            )
        else:
            current_identity = _placement_hardware_identity(
                placement.hardware, collect_hardware_identity(),
            )
            hybrid_gpu_experts, hybrid_selection = calibrated_hybrid_gpu_experts(
                model, args.hardware_profile, current_identity
            )
        if hybrid_candidate is not None:
            expert_used = model.expert_used_count
            if expert_used is None or not 1 <= hybrid_candidate < expert_used:
                raise ESEError(
                    "--hybrid-candidate must be between 1 and one less than model top-k"
                )
            conservative_endpoint = hybrid_selection in (
                "calibration selected the established all-CPU expert path",
                "calibration selected the established all-GPU cache path",
            )
            if hybrid_gpu_experts <= 0 and not conservative_endpoint:
                raise ESEError(
                    f"--hybrid-candidate requires valid exact calibration: {hybrid_selection}"
                )
            hybrid_gpu_experts = hybrid_candidate
            hybrid_selection = (
                f"advanced evidence-gated candidate selected {hybrid_candidate} GPU and "
                f"{expert_used - hybrid_candidate} CPU route positions"
            )
    hybrid_cpu_ns_per_expert = 0
    hybrid_upload_ns_per_expert = 0
    if hybrid_gpu_experts > 0:
        predicted_cpu_ns, predicted_upload_ns = _calibrated_expert_cost_bounds(
            model, args.hardware_profile
        )
        hybrid_cpu_ns_per_expert = max(1, round(predicted_cpu_ns))
        hybrid_upload_ns_per_expert = max(1, round(predicted_upload_ns))
    plan_arguments = dict(
        model=model,
        hardware=hardware,
        binary=binary,
        policy=args.policy,
        context=args.context,
        slots=args.slots,
        host=args.host,
        port=args.port,
        threads=args.threads,
        batch_threads=args.batch_threads,
        batch_size=args.batch_size,
        ubatch_size=args.ubatch_size,
        kv_type=args.kv,
        reserve_vram=args.reserve_vram,
        gpu_layers=getattr(args, "gpu_layers", None),
        gpu_resident_moe=args.gpu_resident_moe,
        tensor_split=args.tensor_split,
        prefetch_tail=args.prefetch_tail,
        expert_ram_cache=args.expert_ram_cache,
        expert_ram_staging=args.expert_ram_staging,
        expert_vram_cache=args.expert_vram_cache,
        expert_prefill_staging=getattr(args, "expert_prefill_staging", None),
        expert_storage_backend=args.expert_storage_backend,
        expert_load_workers=getattr(args, "expert_load_workers", 0),
        expert_cache_min_observations=args.expert_cache_min_observations,
        hybrid_gpu_experts=hybrid_gpu_experts,
        hybrid_cpu_ns_per_expert=hybrid_cpu_ns_per_expert,
        hybrid_upload_ns_per_expert=hybrid_upload_ns_per_expert,
        hybrid_selection=hybrid_selection,
        flash_kv_dir=getattr(args, "flash_kv_dir", None),
        flash_kv_ram=getattr(args, "flash_kv_ram", None),
        flash_kv_disk=getattr(args, "flash_kv_disk", None),
        flash_kv_vram=getattr(args, "flash_kv_vram", None),
        flash_kv_host=getattr(args, "flash_kv_host", None),
        flash_kv_top_k_pages=(
            getattr(args, "flash_kv_top_k_pages", None)
            if getattr(args, "flash_kv_top_k_pages", None) is not None
            else (128 if getattr(args, "flash_kv_sparse", False) else None)
        ),
        flash_kv_stream=getattr(args, "flash_kv_stream", False),
        auto_flash_kv=not getattr(args, "no_auto_flash_kv", False),
        dual_gpu=getattr(args, "dual_gpu", False),
        kv_auto=getattr(args, "kv_auto", False),
        kv_max_ctx=getattr(args, "kv_max_ctx", None),
        kv_grow_step=getattr(args, "kv_grow_step", None),
        jinja=getattr(args, "jinja", None),
        extra_args=args.extra,
    )
    plan = build_launch_plan(**plan_arguments)
    if require_hybrid_verification and plan.hybrid_gpu_experts > 0:
        if current_identity is None:
            current_identity = _placement_hardware_identity(
                plan.hardware, collect_hardware_identity(),
            )
        reason = hybrid_verification_reason(
            plan, current_identity, args.hybrid_verification.expanduser().resolve()
        )
        if reason:
            plan_arguments["hybrid_gpu_experts"] = 0
            plan_arguments["hybrid_selection"] = (
                f"automatic hybrid routing disabled: {reason}; run `ese validate-hybrid`"
            )
            plan = build_launch_plan(**plan_arguments)
    return plan


_ENGINE_SUBCOMMANDS = frozenset(
    {
        "doctor",
        "build",
        "calibrate",
        "hardware-profile",
        "profile",
        "validate-hybrid",
        "plan",
        "serve",
    }
)

_AGENT_TRIGGER_FLAGS = frozenset(
    {
        "-p",
        "--print",
        "--prompt",
        "--swarm",
        "--dynamic-swarm",
        "--hot-slots",
        "--race",
        "--think",
        "--evolve",
        "--evolve-mode",
        "--demo-boot",
        "--no-boot",
        "--theme",
        "--resume",
        "--resume-hibernate",
        "--yolo",
        "--safe",
        "--auto",
        "--auto-edit",
        "--endpoint",
        "--model",
        "--api-key",
        "--slots",
        "--workers",
        "--worktrees",
        "--no-worktrees",
        "--verify-cmd",
        "--offline",
        "--studio-json",
    }
)


def _should_dispatch_agent(raw: Sequence[str]) -> tuple[bool, list[str]]:
    """Return `(True, agent_args)` when CLI invocation targets the ESE Agent runtime."""
    if not raw:
        return True, []
    first = raw[0]
    if first == "agent":
        return True, list(raw[1:])
    if first in _ENGINE_SUBCOMMANDS or first in ("-h", "--help", "--version"):
        return False, list(raw)
    flag_head = first.split("=", 1)[0]
    if flag_head in _AGENT_TRIGGER_FLAGS or not first.startswith("-"):
        return True, list(raw)
    return False, list(raw)


def _run_ese_agent(agent_args: Sequence[str]) -> int:
    """Delegate directly to `ese_agent.cli:main`, locating `agent/` next to `tools/ese.py`."""
    agent_root = _repo_root() / "agent"
    if agent_root.is_dir():
        agent_str = str(agent_root)
        if agent_str not in sys.path:
            sys.path.insert(0, agent_str)
    try:
        from ese_agent.cli import main as agent_main
    except ImportError as exc:
        print(
            f"ESE Agent package could not be imported ({exc}). "
            f"Ensure {agent_root} exists or install `ese-agent`.",
            file=sys.stderr,
        )
        return 1
    return int(agent_main(list(agent_args)))


def _configure_console_io() -> None:
    if os.name != "nt":
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except Exception:
                pass


def main(argv: Sequence[str] | None = None) -> int:
    _configure_console_io()
    raw = list(sys.argv[1:] if argv is None else argv)
    dispatch_agent, agent_args = _should_dispatch_agent(raw)
    if dispatch_agent:
        return _run_ese_agent(agent_args)

    parser = _make_parser()
    native_args: list[str] = []
    if "--" in raw:
        separator = raw.index("--")
        native_args = raw[separator + 1 :]
        raw = raw[:separator]
    args = parser.parse_args(raw)
    if args.command in ("plan", "serve", "validate-hybrid"):
        args.extra = native_args
    elif native_args:
        parser.error(
            "native arguments after -- are supported only by plan, serve, and validate-hybrid"
        )

    try:
        if args.command == "doctor":
            return _doctor(args.json)
        if args.command == "build":
            return _build(args)
        if args.command == "calibrate":
            if args.iterations < 3:
                raise ESEError("--iterations must be at least 3")
            if args.bytes < MIB:
                raise ESEError("--bytes must be at least 1MiB")
            return _calibrate(args)
        if args.command == "hardware-profile":
            return _hardware_profile_status(args)
        if args.command == "validate-hybrid":
            return _validate_hybrid(args)
        plan = _plan_from_args(args)
        _print_plan(plan, args.json)
        if args.command == "plan" or args.dry_run:
            return 0
        if not plan.binary.is_file():
            raise ESEError(
                f"server binary not found: {plan.binary}; run './ese build' or pass --binary"
            )
        environment = _execution_environment(plan)
        cmd = list(plan.command())
        if (
            args.command == "serve"
            and os.environ.get("ESE_DISABLE_SLOT_SAVE", "").strip() != "1"
            and not any(a == "--slot-save-path" or a.startswith("--slot-save-path=") for a in cmd)
        ):
            slot_save_dir = Path(
                os.environ.get("ESE_SLOT_SAVE_DIR") or str(Path.home() / ".cache" / "ese" / "slot_saves")
            ).expanduser()
            try:
                slot_save_dir.mkdir(parents=True, exist_ok=True)
                cmd.extend(["--slot-save-path", str(slot_save_dir)])
            except OSError:
                pass
        if os.name == "nt":
            return subprocess.run(cmd, env=environment, check=False).returncode
        os.execvpe(str(plan.binary), cmd, environment)
        return 0
    except ESEError as exc:
        parser.error(str(exc))
    except subprocess.CalledProcessError as exc:
        return int(exc.returncode or 1)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
