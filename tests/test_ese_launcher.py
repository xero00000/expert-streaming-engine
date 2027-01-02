from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from tools.ese import (
    ESEError,
    GIB,
    MIB,
    GPUInfo,
    HardwareInfo,
    HostMemory,
    ModelInfo,
    inspect_model,
    auto_tensor_split,
    deduplicate_vulkan_visible_devices,
    detect_nvidia_gpus,
    detect_vulkan_gpus,
    build_launch_plan,
    plan_dual_gpu_placement,
    discover_model_shards,
    discover_sibling_engram_file,
    estimate_kv_bytes,
    flash_kv_stream_eligible,
    inspect_expert_geometry,
    inspect_expert_geometries,
    inspect_expert_layer_formats,
    parse_size,
    read_gguf_metadata,
    read_gguf_index,
    select_policy,
    _execution_environment,
    _baseline_hybrid_plan,
    _parse_expert_cache_telemetry,
    _plan_from_args,
    _make_parser,
    _doctor,
    _find_nvidia_smi,
    _hardware_for_server,
    _server_supports_cuda,
    _select_packaged_windows_binary,
    _resolve_binary,
    _native_placement,
    _placement_hardware_identity,
    _NATIVE_VALUE_FLAGS,
    _repo_root,
    _save_hybrid_verification,
    _solve_calibrated_hybrid,
    _validated_hybrid_telemetry,
    _validated_calibration_drift,
    _validated_cpu_calibration_drift,
    hybrid_verification_reason,
    model_fingerprint,
)


def _gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def write_minimal_gguf(path: Path, metadata: dict[str, object]) -> None:
    values = []
    for key, value in metadata.items():
        if isinstance(value, str):
            values.append(_gguf_string(key) + struct.pack("<I", 8) + _gguf_string(value))
        elif isinstance(value, int):
            values.append(_gguf_string(key) + struct.pack("<I", 4) + struct.pack("<I", value))
        else:
            raise TypeError(value)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(values)) + b"".join(values))


def write_tensor_gguf(path: Path) -> None:
    metadata = _gguf_string("general.alignment") + struct.pack("<II", 4, 32)
    tensors = b"".join(
        (
            _gguf_string("blk.0.ffn_gate_exps.weight")
            + struct.pack("<IQQQIQ", 3, 16, 32, 2, 1, 0),
            _gguf_string("output.weight") + struct.pack("<IQQIQ", 2, 16, 16, 1, 1024),
        )
    )
    header = b"GGUF" + struct.pack("<IQQ", 3, 2, 1) + metadata + tensors
    data_offset = (len(header) + 31) // 32 * 32
    path.write_bytes(header + bytes(data_offset - len(header)) + bytes(2048))


def moe_model(size: int = 40 * GIB) -> ModelInfo:
    return ModelInfo(
        requested_path=Path("/model.gguf"),
        shards=(Path("/model.gguf"),),
        total_bytes=size,
        metadata={
            "general.architecture": "gpt-oss",
            "gpt-oss.expert_count": 128,
            "gpt-oss.expert_used_count": 4,
            "gpt-oss.block_count": 36,
        },
    )


def dense_model(size: int = 4 * GIB) -> ModelInfo:
    return ModelInfo(
        requested_path=Path("/dense.gguf"),
        shards=(Path("/dense.gguf"),),
        total_bytes=size,
        metadata={
            "general.architecture": "llama",
            "llama.block_count": 32,
        },
    )


def hardware(*free_gib: int, ram_available: int = 100) -> HardwareInfo:
    return HardwareInfo(
        host=HostMemory(128 * GIB, ram_available * GIB),
        gpus=tuple(
            GPUInfo(index, f"GPU {index}", max(free + 2, 8) * GIB, free * GIB)
            for index, free in enumerate(free_gib)
        ),
        logical_cpus=32,
    )


def verified_telemetry_summary() -> dict[str, int]:
    return {
        "layers": 4,
        "misses": 8,
        "route_positions": 16,
        "gpu_route_positions": 8,
        "forced_fallbacks": 0,
        "predicted_upload_ns_per_expert": 100,
        "upload_calibration_drift_ppm": 1_000_000,
        "cpu_compute_ns": 1_000,
        "cpu_compute_calls": 8,
        "predicted_cpu_ns_per_expert": 100,
        "cpu_calibration_drift_ppm": 1_250_000,
    }


class LauncherTests(unittest.TestCase):
    def test_native_device_order_controls_hardware_and_automatic_split(self) -> None:
        for device, expected, split in [
            ("CUDA2,CUDA0", [2, 0], "75,25"),
            ("CUDA2", [2], None),
            ("none", [], None),
            ("CPU", [], None),
        ]:
            with self.subTest(device=device):
                plan = build_launch_plan(
                    model=dense_model(), hardware=hardware(8, 16, 24),
                    binary=Path("/server"), policy="resident",
                    extra_args=("--device", device),
                )
                self.assertEqual([gpu.index for gpu in plan.hardware.gpus], expected)
                self.assertEqual(plan.hardware.free_vram, sum(hardware(8, 16, 24).gpus[i].free_bytes for i in expected))
                if split is None:
                    self.assertNotIn("--tensor-split", plan.arguments)
                else:
                    self.assertEqual(plan.arguments[plan.arguments.index("--tensor-split") + 1], split)

    def test_native_single_gpu_uses_local_index_in_selected_order(self) -> None:
        plan = build_launch_plan(
            model=dense_model(), hardware=hardware(8, 16, 24),
            binary=Path("/server"), policy="resident",
            extra_args=("-dev", "CUDA2,CUDA0", "-sm", "none", "-mg", "1"),
        )
        self.assertEqual([gpu.index for gpu in plan.hardware.gpus], [0])
        self.assertEqual(plan.hardware.free_vram, 8 * GIB)
        self.assertNotIn("--tensor-split", plan.arguments)
        self.assertEqual(plan.arguments[-6:], ("--device", "CUDA2,CUDA0", "--split-mode", "none", "--main-gpu", "1"))

    def test_non_cuda_device_passthrough_keeps_nvidia_budgets_empty(self) -> None:
        for device in ("Metal", "Vulkan0", "ROCm0", "localhost:9000|0"):
            with self.subTest(device=device):
                selected = _native_placement(hardware(), ("--device", device))
                self.assertEqual(selected.hardware.gpus, ())
                self.assertEqual(selected.extra_args, ("--device", device))

    def test_native_gpu_layers_and_split_override_launcher_values(self) -> None:
        for alias in ("-ngl", "--gpu-layers", "--n-gpu-layers", "--n_gpu_layers"):
            with self.subTest(alias=alias):
                plan = build_launch_plan(
                    model=dense_model(), hardware=hardware(8, 16, 24),
                    binary=Path("/server"), policy="resident", gpu_layers=18,
                    tensor_split="1,1,1", extra_args=(alias, "0", "-ts", "0/0/100"),
                )
                self.assertEqual(plan.arguments.count("-ngl"), 1)
                self.assertEqual(plan.arguments[plan.arguments.index("-ngl") + 1], "0")
                self.assertEqual(plan.hardware.gpus, ())
                self.assertNotIn("--memory-policy", plan.arguments)
                self.assertNotIn("--fit", plan.arguments)
                self.assertEqual(plan.arguments.count("--tensor-split"), 1)
                self.assertEqual(plan.arguments[plan.arguments.index("--tensor-split") + 1], "0/0/100")
        automatic = _native_placement(hardware(8), ("-ngl", "-1"))
        self.assertIsNone(automatic.gpu_layers)
        cpu = build_launch_plan(
            model=dense_model(), hardware=hardware(2, 24), binary=Path("/server"),
            policy="resident", context=4096, extra_args=("--device", "CUDA0", "-ngl", "0"),
        )
        self.assertEqual(cpu.arguments[cpu.arguments.index("-ctk") + 1], "q8_0")

    def test_native_placement_rejects_unavailable_or_invalid_overrides(self) -> None:
        for extra, reason in [
            (("--device", "CUDA3"), "unavailable CUDA"),
            (("--device", "CUDA0,CUDA0"), "duplicate"),
            (("--device", "CUDA0,"), "unavailable CUDA"),
            (("--device", "CUDA0", "--main-gpu", "1"), "outside"),
            (("--main-gpu", "-1"), "negative"),
            (("-ngl", "NaN"), "integer"),
            (("--split-mode", "row"), "split-mode"),
            (("--tensor-split", "nan,1"), "finite"),
            (("--tensor-split", "inf,1"), "finite"),
            (("--tensor-split", "-1,1"), "nonnegative"),
            (("--tensor-split", "1,1,1,1"), "more weights"),
            (("--tensor-split", "1,"), "numbers"),
            (("--device",), "requires a value"),
        ]:
            with self.subTest(extra=extra), self.assertRaisesRegex(ESEError, reason):
                _native_placement(hardware(8, 16, 24), extra)
        with self.assertRaisesRegex(ESEError, "unavailable CUDA"):
            _native_placement(hardware(), ("--device", "CUDA0"))
        zero = _native_placement(hardware(8, 16), ("--tensor-split", "0,0"))
        self.assertEqual(zero.tensor_split, "0,0")

    def test_native_value_arguments_do_not_become_placement_flags(self) -> None:
        placement_flags = {"--device", "-dev", "--main-gpu", "-mg", "--split-mode", "-sm", "--tensor-split", "-ts", "--gpu-layers", "--n-gpu-layers", "-ngl"}
        for option in sorted(_NATIVE_VALUE_FLAGS - placement_flags):
            with self.subTest(option=option):
                selected = _native_placement(hardware(8, 16, 24), (option, "--device", "--no-mmap", "--device", "CUDA2"))
                self.assertEqual([gpu.index for gpu in selected.hardware.gpus], [2])
                self.assertEqual(selected.extra_args[:3], (option, "--device", "--no-mmap"))

    def test_native_value_argument_table_matches_the_current_parser(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "common/common.cpp").read_text()
        mask = re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', lambda match: " " * len(match.group()), source, flags=re.S)
        flags = set()
        for match in re.finditer(r"\bif\s*\(\s*arg\s*==", mask):
            start = mask.find("{", match.end())
            end, depth = start + 1, 1
            while depth and end < len(mask):
                depth += (mask[end] == "{") - (mask[end] == "}")
                end += 1
            if "CHECK_ARG" in mask[start:end]:
                flags.update(re.findall(r'arg\s*==\s*"([^"\n]+)"', source[match.start():start]))
        self.assertEqual(_NATIVE_VALUE_FLAGS, flags)

    def test_native_selected_uuid_order_binds_calibration_identity(self) -> None:
        detected = dataclasses.replace(hardware(8, 16, 24), gpus=tuple(
            dataclasses.replace(gpu, uuid=f"GPU-{gpu.index}") for gpu in hardware(8, 16, 24).gpus
        ))
        original = {"cuda_devices": ["GPU-0", "GPU-1", "GPU-2"], "cpu": {}, "gpus": []}
        selected = _native_placement(detected, ("--device", "CUDA2,CUDA0"))
        identity = _placement_hardware_identity(selected.hardware, original)
        self.assertEqual(identity["cuda_devices"], ["GPU-2", "GPU-0"])
        self.assertEqual(original["cuda_devices"], ["GPU-0", "GPU-1", "GPU-2"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.gguf"
            write_minimal_gguf(path, {"general.architecture": "gpt-oss", "gpt-oss.expert_count": 8, "gpt-oss.expert_used_count": 3, "gpt-oss.block_count": 4})
            args = _make_parser().parse_args(["plan", str(path), "--policy", "cache"])
            args.extra = ("--device", "CUDA2,CUDA0")
            with (
                mock.patch("tools.ese._resolve_binary", return_value=Path("/server")),
                mock.patch("tools.ese._hardware_for_server", return_value=detected),
                mock.patch("tools.ese.collect_hardware_identity", return_value=original),
                mock.patch("tools.ese.calibrated_hybrid_gpu_experts", return_value=(0, "automatic hybrid routing disabled: fixture")) as calibrate,
            ):
                plan = _plan_from_args(args)
            self.assertEqual(calibrate.call_args.args[2]["cuda_devices"], ["GPU-2", "GPU-0"])
            self.assertEqual([gpu.index for gpu in plan.hardware.gpus], [2, 0])

    def test_native_cpu_or_component_split_skips_incompatible_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.gguf"
            write_minimal_gguf(path, {"general.architecture": "gpt-oss", "gpt-oss.expert_count": 8, "gpt-oss.expert_used_count": 3, "gpt-oss.block_count": 4})
            for extra, reason in [
                (("--device", "none"), "no CUDA device"),
                (("--split-mode", "graph"), "component layouts"),
                (("--split-mode", "attn"), "component layouts"),
            ]:
                with self.subTest(extra=extra):
                    args = _make_parser().parse_args(["plan", str(path), "--policy", "cache"])
                    args.extra = extra
                    with (
                        mock.patch("tools.ese._resolve_binary", return_value=Path("/server")),
                        mock.patch("tools.ese._hardware_for_server", return_value=hardware(8, 16, 24)),
                        mock.patch("tools.ese.collect_hardware_identity") as identity,
                        mock.patch("tools.ese.calibrated_hybrid_gpu_experts") as calibrate,
                    ):
                        plan = _plan_from_args(args)
                    self.assertEqual(plan.hybrid_gpu_experts, 0)
                    self.assertIn(reason, plan.hybrid_selection)
                    identity.assert_not_called()
                    calibrate.assert_not_called()

    def test_gpu_detection_matches_cuda_visible_uuid_order(self) -> None:
        def capture(command):
            if "uuid" in command[1]:
                return "0, GPU-a, Card A, 8192, 6144\n1, GPU-b, Card B, 10240, 9216\n2, GPU-c, Card C, 8192, 7168"
            return "0, Card A, 8192, 6144\n1, Card B, 10240, 9216\n2, Card C, 8192, 7168"

        for visible, names, nvml_indices, split in [
            (("GPU-b", "GPU-a", "GPU-c"), ["Card B", "Card A", "Card C"], [1, 0, 2], "41,27,32"),
            (("GPU-b", "GPU-a"), ["Card B", "Card A"], [1, 0], "60,40"),
            (("GPU-c",), ["Card C"], [2], None),
            ((), [], [], None),
        ]:
            with (
                self.subTest(visible=visible),
                mock.patch("tools.ese._run_capture", side_effect=capture),
                mock.patch("tools.ese.cuda_device_uuids", return_value=visible, create=True),
            ):
                detected = detect_nvidia_gpus()
                self.assertEqual([gpu.name for gpu in detected], names)
                self.assertEqual([gpu.index for gpu in detected], list(range(len(visible))))
                self.assertEqual([gpu.nvml_index for gpu in detected], nvml_indices)
                self.assertEqual([gpu.uuid for gpu in detected], list(visible))
                self.assertEqual(auto_tensor_split(detected), split)

    def test_gpu_detection_rejects_unknown_cuda_mapping(self) -> None:
        for visible, reason in [(None, "cannot discover CUDA"), (("GPU-missing",), "memory telemetry")]:
            with (
                self.subTest(visible=visible),
                mock.patch("tools.ese._run_capture", return_value="0, GPU-a, Card A, 8192, 6144"),
                mock.patch("tools.ese.cuda_device_uuids", return_value=visible),
            ):
                with self.assertRaisesRegex(ESEError, reason):
                    detect_nvidia_gpus()

    def test_gpu_detection_rejects_duplicate_telemetry_uuid(self) -> None:
        with mock.patch("tools.ese._run_capture", return_value=(
            "0, GPU-a, Card A, 8192, 6144\n1, GPU-a, Card A, 8192, 6144"
        )):
            with self.assertRaisesRegex(ESEError, "duplicate GPU identities"):
                detect_nvidia_gpus()

    def test_gpu_detection_without_telemetry_remains_empty(self) -> None:
        with (
            mock.patch("tools.ese._run_capture", return_value=None),
            mock.patch("tools.ese.cuda_device_uuids") as discover,
        ):
            self.assertEqual(detect_nvidia_gpus(), ())
            discover.assert_not_called()

    def test_cpu_runtime_does_not_require_cuda_discovery(self) -> None:
        with (
            mock.patch("tools.ese._server_supports_cuda", return_value=False),
            mock.patch("tools.ese.detect_hardware", side_effect=ESEError("bad CUDA driver")) as detect,
            mock.patch("tools.ese.detect_host_memory", return_value=HostMemory(128 * GIB, 100 * GIB)),
        ):
            detected = _hardware_for_server(Path("/cpu-server"))
            self.assertEqual(detected.gpus, ())
            self.assertEqual(detected.host.available_bytes, 100 * GIB)
            detect.assert_not_called()

    def test_calibrated_cpu_endpoint_disables_decode_gpu_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            model_path = Path(temp) / "model.gguf"
            write_minimal_gguf(model_path, {
                "general.architecture": "gpt-oss", "gpt-oss.expert_count": 8,
                "gpt-oss.expert_used_count": 3, "gpt-oss.block_count": 4,
            })
            key = {
                "ggml_type_id": 1, "input_width": 32,
                "expert_width": 32, "bytes_per_expert_component": 64,
            }
            for policy, cache_args in [
                ("cache", []), ("cache", ["--expert-vram-cache", "256MiB"]),
                ("stream", []), ("stream", ["--expert-vram-cache", "256MiB"]),
            ]:
                args = _make_parser().parse_args([
                    "plan", str(model_path), "--policy", policy,
                    "--expert-storage-backend", "pread", *cache_args,
                ])
                args.extra = ()
                for cpu_cost, upload_cost, expected_cache in [
                    (1.0, 1_000_000.0, False),
                    (1_000_000.0, 1.0, True),
                ]:
                    with self.subTest(policy=policy, cache_args=cache_args, cpu_cost=cpu_cost):
                        profile = {"measurements": {"cpu_cache_contention": {"devices": [{
                            "backend": "CUDA0", "profiles": [{
                                **key, "cpu_ns_per_expert_component": cpu_cost,
                                "upload_ns_per_expert_component": upload_cost,
                            }],
                        }]}}}
                        choice = _solve_calibrated_hybrid(profile, [(tuple(key.values()),)], 3)
                        self.assertEqual(choice[0], 0)
                        with (
                            mock.patch("tools.ese._resolve_binary", return_value=Path("/server")),
                            mock.patch("tools.ese._hardware_for_server", return_value=hardware(20)),
                            mock.patch("tools.ese.collect_hardware_identity", return_value={"cpu": {}, "gpus": []}),
                            mock.patch("tools.ese.calibrated_hybrid_gpu_experts", return_value=choice),
                        ):
                            plan = _plan_from_args(args)
                        self.assertEqual("--expert-vram-cache-mib" in plan.arguments, expected_cache)
                        self.assertIn("--cpu-moe", plan.arguments)
                        self.assertEqual(plan.hybrid_gpu_experts, 0)
                        self.assertEqual(plan.hybrid_selection, choice[1])

    def test_cpu_endpoint_allows_explicit_mixed_candidate_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            model_path = Path(temp) / "model.gguf"
            write_minimal_gguf(model_path, {
                "general.architecture": "gpt-oss", "gpt-oss.expert_count": 8,
                "gpt-oss.expert_used_count": 3, "gpt-oss.block_count": 4,
            })
            args = _make_parser().parse_args([
                "plan", str(model_path), "--policy", "cache",
                "--expert-storage-backend", "pread",
                "--expert-vram-cache", "256MiB", "--hybrid-candidate", "1",
            ])
            args.extra = ()
            with (
                mock.patch("tools.ese._resolve_binary", return_value=Path("/server")),
                mock.patch("tools.ese._hardware_for_server", return_value=hardware(20)),
                mock.patch("tools.ese.collect_hardware_identity", return_value={"cpu": {}, "gpus": []}),
                mock.patch("tools.ese.calibrated_hybrid_gpu_experts", return_value=(
                    0, "calibration selected the established all-CPU expert path",
                )),
                mock.patch("tools.ese._calibrated_expert_cost_bounds", return_value=(100.0, 200.0)),
            ):
                plan = _plan_from_args(args, require_hybrid_verification=False)
            self.assertEqual(plan.hybrid_gpu_experts, 1)
            position = plan.arguments.index("--expert-vram-cache-mib")
            self.assertEqual(plan.arguments[position + 1], "256")
            position = plan.arguments.index("--expert-hybrid-gpu-experts")
            self.assertEqual(plan.arguments[position + 1], "1")

    def test_automatic_plan_requires_matching_workload_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model_path = root / "model.gguf"
            write_minimal_gguf(model_path, {
                "general.architecture": "gpt-oss", "gpt-oss.expert_count": 8,
                "gpt-oss.expert_used_count": 3, "gpt-oss.block_count": 4,
            })
            evidence = root / "hybrid.json"
            args = argparse.Namespace(
                model=model_path, context=4096, slots=1, port=8080, policy="cache",
                no_auto_hybrid=False, hardware_profile=root / "profile.json",
                hybrid_candidate=None,
                hybrid_verification=evidence, binary="/server", host="127.0.0.1",
                threads=4, batch_threads=8, batch_size=64, ubatch_size=32,
                kv="q8_0", reserve_vram=GIB, gpu_resident_moe=None,
                tensor_split=None, prefetch_tail=0, expert_ram_cache=256 * 1024**2,
                expert_ram_staging=32 * 1024**2, expert_vram_cache=256 * 1024**2,
                expert_storage_backend="pread", expert_cache_min_observations=1,
                extra=(),
            )
            identity = {"cpu": {"model": "test"}, "gpus": [{"uuid": "GPU-test"}]}
            with (
                mock.patch("tools.ese._hardware_for_server", return_value=hardware(20)),
                mock.patch("tools.ese.collect_hardware_identity", return_value=identity),
                mock.patch(
                    "tools.ese.calibrated_hybrid_gpu_experts",
                    return_value=(1, "calibrated"),
                ),
                mock.patch(
                    "tools.ese._calibrated_expert_cost_bounds",
                    return_value=(100.0, 200.0),
                ),
            ):
                blocked = _plan_from_args(args)
                self.assertEqual(blocked.hybrid_gpu_experts, 0)
                self.assertIn("validate-hybrid", blocked.hybrid_selection)

                candidate = _plan_from_args(args, require_hybrid_verification=False)
                _save_hybrid_verification(evidence, candidate, identity, {
                    "passed": True, "output_parity": True, "speedup": 1.2,
                    "minimum_speedup": 1.02, "telemetry_valid": True,
                    "telemetry_summary": verified_telemetry_summary(),
                })
                allowed = _plan_from_args(args)
                self.assertEqual(allowed.hybrid_gpu_experts, 1)

                args.hybrid_candidate = 2
                blocked_candidate = _plan_from_args(args)
                self.assertEqual(blocked_candidate.hybrid_gpu_experts, 0)
                candidate_two = _plan_from_args(args, require_hybrid_verification=False)
                self.assertEqual(candidate_two.hybrid_gpu_experts, 2)
                _save_hybrid_verification(evidence, candidate_two, identity, {
                    "passed": True, "output_parity": True, "speedup": 1.3,
                    "minimum_speedup": 1.02, "telemetry_valid": True,
                    "telemetry_summary": verified_telemetry_summary(),
                })
                allowed_candidate = _plan_from_args(args)
                self.assertEqual(allowed_candidate.hybrid_gpu_experts, 2)

                args.policy = "resident"
                with self.assertRaisesRegex(ESEError, "cache or stream"):
                    _plan_from_args(args)

    def test_hybrid_workload_evidence_is_model_hardware_and_plan_bound(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model_path = root / "model.gguf"
            write_minimal_gguf(
                model_path,
                {
                    "general.architecture": "gpt-oss",
                    "gpt-oss.expert_count": 8,
                    "gpt-oss.expert_used_count": 2,
                    "gpt-oss.block_count": 4,
                },
            )
            model = ModelInfo(
                requested_path=model_path,
                shards=(model_path,),
                total_bytes=model_path.stat().st_size,
                metadata={
                    "general.architecture": "gpt-oss",
                    "gpt-oss.expert_count": 8,
                    "gpt-oss.expert_used_count": 2,
                    "gpt-oss.block_count": 4,
                },
            )
            plan = build_launch_plan(
                model=model,
                hardware=hardware(20),
                binary=Path("/server"),
                policy="cache",
                context=4096,
                expert_storage_backend="pread",
                expert_vram_cache=256 * 1024**2,
                hybrid_gpu_experts=1,
                hybrid_cpu_ns_per_expert=100,
                hybrid_upload_ns_per_expert=200,
            )
            evidence = root / "hybrid.json"
            identity = {"cpu": {"model": "test"}, "gpus": [{"uuid": "GPU-test"}]}
            result = {
                "passed": True,
                "output_parity": True,
                "speedup": 1.25,
                "minimum_speedup": 1.02,
                "telemetry_valid": True,
                "telemetry_summary": verified_telemetry_summary(),
            }
            _save_hybrid_verification(evidence, plan, identity, result)
            self.assertIsNone(hybrid_verification_reason(plan, identity, evidence))
            self.assertEqual(os.stat(evidence).st_mode & 0o777, 0o600)

            changed_identity = {"cpu": {"model": "other"}, "gpus": [{"uuid": "GPU-test"}]}
            self.assertIn(
                "no matching workload A/B verification",
                hybrid_verification_reason(plan, changed_identity, evidence) or "",
            )
            changed_workload = build_launch_plan(
                model=model,
                hardware=hardware(20),
                binary=Path("/server"),
                policy="cache",
                context=8192,
                expert_storage_backend="pread",
                expert_vram_cache=256 * 1024**2,
                hybrid_gpu_experts=1,
                hybrid_cpu_ns_per_expert=100,
                hybrid_upload_ns_per_expert=200,
            )
            self.assertIn(
                "no matching workload A/B verification",
                hybrid_verification_reason(changed_workload, identity, evidence) or "",
            )
            saved = json.loads(evidence.read_text(encoding="utf-8"))
            recorded_model_id = next(iter(saved["entries"].values()))["model_fingerprint"]
            model_path.write_bytes(model_path.read_bytes() + b"changed")
            self.assertNotEqual(model_fingerprint(model), recorded_model_id)

    def test_losing_hybrid_evidence_fails_closed_and_baseline_removes_split(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            model_path = Path(temp) / "model.gguf"
            write_minimal_gguf(model_path, {"general.architecture": "gpt-oss"})
            model = ModelInfo(model_path, (model_path,), model_path.stat().st_size, {
                "general.architecture": "gpt-oss", "gpt-oss.expert_count": 8,
                "gpt-oss.expert_used_count": 2, "gpt-oss.block_count": 4,
            })
            plan = build_launch_plan(
                model=model, hardware=hardware(20), binary=Path("/server"), policy="cache",
                expert_storage_backend="pread", expert_vram_cache=256 * 1024**2,
                hybrid_gpu_experts=1,
                hybrid_cpu_ns_per_expert=100, hybrid_upload_ns_per_expert=200,
            )
            baseline = _baseline_hybrid_plan(plan)
            self.assertNotIn("--expert-hybrid-gpu-experts", baseline.arguments)
            self.assertNotIn("--expert-hybrid-cpu-ns-per-expert", baseline.arguments)
            self.assertNotIn("--expert-hybrid-upload-ns-per-expert", baseline.arguments)
            identity = {"cpu": {}, "gpus": []}
            evidence = Path(temp) / "hybrid.json"
            _save_hybrid_verification(evidence, plan, identity, {
                "passed": True, "output_parity": True, "speedup": 1.2,
                "minimum_speedup": 1.02,
            })
            self.assertIn(
                "failed live hybrid telemetry checks",
                hybrid_verification_reason(plan, identity, evidence) or "",
            )
            _save_hybrid_verification(evidence, plan, identity, {
                "passed": False, "output_parity": True, "speedup": 0.95,
                "minimum_speedup": 1.02, "telemetry_valid": True,
                "telemetry_summary": verified_telemetry_summary(),
            })
            self.assertIn(
                "did not beat",
                hybrid_verification_reason(plan, identity, evidence) or "",
            )
            _save_hybrid_verification(evidence, plan, identity, {
                "passed": True, "output_parity": True, "speedup": float("nan"),
                "minimum_speedup": 1.02, "telemetry_valid": True,
                "telemetry_summary": verified_telemetry_summary(),
            })
            self.assertIn(
                "invalid performance evidence",
                hybrid_verification_reason(plan, identity, evidence) or "",
            )

    def test_hybrid_telemetry_must_reconcile_and_prove_mixed_routing(self) -> None:
        layer = {
            "level": "vram-layer", "layer": 4, "routes": 6,
            "route_positions": 12, "gpu_route_positions": 6,
            "route_readback_ns": 100, "hits": 3, "misses": 3,
            "lease_acquire_ns": 200, "lease_uploads": 9,
            "transfer_submit_ns": 300, "transfer_wait_ns": 400,
            "load_bytes": 500, "cpu_compute_ns": 600,
            "cpu_compute_calls": 6,
        }
        total = {
            "level": "vram-total", "hits": 3, "misses": 3,
            "lease_uploads": 9, "transfer_submit_ns": 300,
            "transfer_wait_ns": 400, "load_bytes": 500,
            "forced_fallbacks": 0, "cpu_compute_ns": 600,
            "cpu_compute_calls": 6,
        }
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "server.log"
            log.write_text(
                "noise\nexpert_cache_stats: " + json.dumps(layer) +
                "\nexpert_cache_stats: " + json.dumps(total) + "\n",
                encoding="utf-8",
            )
            telemetry = _parse_expert_cache_telemetry(log)
        summary = _validated_hybrid_telemetry(telemetry)
        self.assertEqual(summary["layers"], 1)
        self.assertEqual(summary["gpu_route_positions"], 6)
        self.assertLess(_validated_calibration_drift(summary, 400.0), 4.0)
        self.assertLess(_validated_cpu_calibration_drift(summary, 100.0, 2), 4.0)

        broken = json.loads(json.dumps(telemetry))
        broken["totals"][0]["load_bytes"] = 499
        with self.assertRaisesRegex(ESEError, "does not reconcile"):
            _validated_hybrid_telemetry(broken)
        fallback = json.loads(json.dumps(telemetry))
        fallback["totals"][0]["forced_fallbacks"] = 1
        with self.assertRaisesRegex(ESEError, "forbidden host-tensor fallback"):
            _validated_hybrid_telemetry(fallback)
        revoked = json.loads(json.dumps(telemetry))
        revoked["guard_failures"] = [{"status": 3}]
        with self.assertRaisesRegex(ESEError, "runtime guard revoked"):
            _validated_hybrid_telemetry(revoked)
        with self.assertRaisesRegex(ESEError, "contradicts calibration"):
            _validated_calibration_drift(summary, 10.0)
        with self.assertRaisesRegex(ESEError, "CPU-branch timing contradicts"):
            _validated_cpu_calibration_drift(summary, 1.0, 2)

    def test_calibrated_hybrid_solver_is_conservative_across_devices(self) -> None:
        key = {
            "ggml_type_id": 16,
            "input_width": 4096,
            "expert_width": 2048,
            "bytes_per_expert_component": 2162688,
        }
        profile = {
            "measurements": {
                "cpu_cache_contention": {
                    "devices": [
                        {
                            "backend": "CUDA0",
                            "profiles": [{
                                **key,
                                "cpu_ns_per_expert_component": 120000.0,
                                "upload_ns_per_expert_component": 90000.0,
                            }],
                        },
                        {
                            "backend": "CUDA1",
                            "profiles": [{
                                **key,
                                "cpu_ns_per_expert_component": 120000.0,
                                "upload_ns_per_expert_component": 150000.0,
                            }],
                        },
                    ]
                }
            }
        }
        uploads, reason = _solve_calibrated_hybrid(
            profile, [(tuple(key.values()), tuple(key.values()))], 7
        )
        self.assertEqual(uploads, 3)
        self.assertIn("3 GPU and 4 CPU", reason)

        single_device = {
            "measurements": {
                "cpu_cache_contention": {
                    "devices": profile["measurements"]["cpu_cache_contention"]["devices"][:1]
                }
            }
        }
        uploads, _ = _solve_calibrated_hybrid(
            single_device, [(tuple(key.values()), tuple(key.values()))], 7
        )
        self.assertEqual(uploads, 4)  # same golden case as the native solver

        missing = dict(key)
        missing["ggml_type_id"] = 19
        uploads, reason = _solve_calibrated_hybrid(
            profile, [(tuple(missing.values()),)], 7
        )
        self.assertEqual(uploads, 0)
        self.assertIn("no exact component match", reason)

        for cpu_cost, upload_cost, expected in (
            (1.0, 1_000_000.0, "all-CPU"),
            (1_000_000.0, 1.0, "all-GPU"),
        ):
            extreme = {
                "measurements": {
                    "cpu_cache_contention": {
                        "devices": [{
                            "backend": "CUDA0",
                            "profiles": [{
                                **key,
                                "cpu_ns_per_expert_component": cpu_cost,
                                "upload_ns_per_expert_component": upload_cost,
                            }],
                        }]
                    }
                }
            }
            uploads, reason = _solve_calibrated_hybrid(
                extreme, [(tuple(key.values()),)], 7
            )
            self.assertEqual(uploads, 0)
            self.assertIn(expected, reason)

    def test_cache_plan_applies_a_verified_hybrid_split(self) -> None:
        plan = build_launch_plan(
            model=moe_model(),
            hardware=hardware(20),
            binary=Path("/server"),
            policy="cache",
            expert_vram_cache=256 * 1024**2,
            expert_storage_backend="pread",
            hybrid_gpu_experts=2,
            hybrid_cpu_ns_per_expert=100,
            hybrid_upload_ns_per_expert=200,
            hybrid_selection="verified test profile",
        )
        position = plan.arguments.index("--expert-hybrid-gpu-experts")
        self.assertEqual(plan.arguments[position + 1], "2")
        cpu_guard = plan.arguments.index("--expert-hybrid-cpu-ns-per-expert")
        upload_guard = plan.arguments.index("--expert-hybrid-upload-ns-per-expert")
        self.assertEqual(plan.arguments[cpu_guard + 1], "100")
        self.assertEqual(plan.arguments[upload_guard + 1], "200")
        self.assertEqual(plan.hybrid_gpu_experts, 2)
        self.assertEqual(plan.as_dict()["hybrid_routing"]["selection"], "verified test profile")

        mmap_plan = build_launch_plan(
            model=moe_model(),
            hardware=hardware(20),
            binary=Path("/server"),
            policy="cache",
            expert_vram_cache=256 * 1024**2,
            hybrid_gpu_experts=2,
            hybrid_cpu_ns_per_expert=100,
            hybrid_upload_ns_per_expert=200,
        )
        self.assertNotIn("--expert-hybrid-gpu-experts", mmap_plan.arguments)
        self.assertIn("pread bounded-lease", mmap_plan.hybrid_selection)
    def test_cpu_runtime_ignores_driver_visible_gpus(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            binary = Path(temp) / "build" / "bin" / "llama-server.exe"
            binary.parent.mkdir(parents=True)
            binary.touch()
            with mock.patch("tools.ese.detect_hardware", return_value=hardware(12, 20)):
                detected = _hardware_for_server(binary)
            self.assertEqual(detected.gpus, ())

    def test_runtime_marker_enables_cuda_planning(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            binary = Path(temp) / "llama-server.exe"
            binary.touch()
            binary.with_name("ese-runtime.json").write_text('{"cuda": true}')
            self.assertTrue(_server_supports_cuda(binary))

    def test_packaged_windows_cpu_selection_before_cuda_binary_load(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "build"
            cuda = root / "bin" / "llama-server.exe"
            cpu = root / "cpu" / "bin" / "llama-server.exe"
            for path, enabled in ((cuda, True), (cpu, False)):
                path.parent.mkdir(parents=True)
                path.touch()
                path.with_name("ese-runtime.json").write_text(json.dumps({"cuda": enabled}))
            with mock.patch.dict(os.environ, {}, clear=True):
                for devices in (None, (), ("GPU-visible",)):
                    with (
                        self.subTest(devices=devices),
                        mock.patch("tools.ese.cuda_device_uuids", return_value=devices),
                        mock.patch("tools.ese.cuda_driver_and_compute_capabilities", return_value=(12040, ((8, 6),))),
                    ):
                        self.assertEqual(_select_packaged_windows_binary(cuda, root), cuda if devices else cpu.resolve())
                with mock.patch.dict(os.environ, {"ESE_SERVER_BACKEND": "cpu"}), mock.patch("tools.ese.cuda_device_uuids", side_effect=AssertionError("CPU must not initialize CUDA")):
                    self.assertEqual(_select_packaged_windows_binary(cuda, root), cpu.resolve())
                with mock.patch.dict(os.environ, {"ESE_SERVER_BACKEND": "cuda"}), mock.patch("tools.ese.cuda_device_uuids", side_effect=AssertionError("CUDA override remains explicit")):
                    self.assertEqual(_select_packaged_windows_binary(cuda, root), cuda)
                cpu.unlink()
                with mock.patch("tools.ese.cuda_device_uuids", side_effect=AssertionError("No CPU bundle means unchanged behavior")):
                    self.assertEqual(_select_packaged_windows_binary(cuda, root), cuda)

    def test_windows_nvsmi_discovery_finds_standard_install_paths(self) -> None:
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp:
            sys_root = Path(temp) / "Windows"
            prog_files = Path(temp) / "Program Files"
            nvsmi = prog_files / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe"
            nvsmi.parent.mkdir(parents=True)
            nvsmi.touch()
            windows_os = SimpleNamespace(
                name="nt",
                environ={"SystemRoot": str(sys_root), "ProgramFiles": str(prog_files)},
            )
            with (
                mock.patch("tools.ese.os", windows_os),
                mock.patch("tools.ese.shutil.which", return_value=None),
            ):
                self.assertEqual(_find_nvidia_smi(), str(nvsmi))

            sys32_smi = sys_root / "System32" / "nvidia-smi.exe"
            sys32_smi.parent.mkdir(parents=True)
            sys32_smi.touch()
            with (
                mock.patch("tools.ese.os", windows_os),
                mock.patch("tools.ese.shutil.which", return_value=None),
            ):
                self.assertEqual(_find_nvidia_smi(), str(sys32_smi))

    def test_packaged_windows_cpu_fallback_for_pre_cuda12_driver_and_maxwell_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "build"
            cuda = root / "bin" / "llama-server.exe"
            cpu = root / "cpu" / "bin" / "llama-server.exe"
            for path, payload in (
                (cuda, {"cuda": True, "min_driver_cuda_version": 12000, "min_compute_capability": [7, 5]}),
                (cpu, {"cuda": False}),
            ):
                path.parent.mkdir(parents=True)
                path.touch()
                path.with_name("ese-runtime.json").write_text(json.dumps(payload))

            with mock.patch.dict(os.environ, {}, clear=True):
                # 1. Surface Book Driver 472.12 (CUDA 11.4 = 11040, Maxwell sm_50): falls back to CPU.
                with (
                    mock.patch("tools.ese.cuda_device_uuids", return_value=("GPU-maxwell",)),
                    mock.patch("tools.ese.cuda_driver_and_compute_capabilities", return_value=(11040, ((5, 0),))),
                ):
                    self.assertEqual(_select_packaged_windows_binary(cuda, root), cpu.resolve())

                # 2. Pre-CUDA-12 driver even with Turing sm_75: falls back to CPU.
                with (
                    mock.patch("tools.ese.cuda_device_uuids", return_value=("GPU-turing",)),
                    mock.patch("tools.ese.cuda_driver_and_compute_capabilities", return_value=(11040, ((7, 5),))),
                ):
                    self.assertEqual(_select_packaged_windows_binary(cuda, root), cpu.resolve())

                # 3. CUDA 12 driver but pre-Turing Maxwell sm_50 / Pascal sm_61 GPU: falls back to CPU.
                for old_cc in (((5, 0),), ((6, 1),)):
                    with (
                        self.subTest(cc=old_cc),
                        mock.patch("tools.ese.cuda_device_uuids", return_value=("GPU-old",)),
                        mock.patch("tools.ese.cuda_driver_and_compute_capabilities", return_value=(12040, old_cc)),
                    ):
                        self.assertEqual(_select_packaged_windows_binary(cuda, root), cpu.resolve())

                # 4. CUDA 12 driver + Turing sm_75 / Ampere sm_86 GPU: selects CUDA binary.
                for modern_cc in (((7, 5),), ((8, 6),)):
                    with (
                        self.subTest(cc=modern_cc),
                        mock.patch("tools.ese.cuda_device_uuids", return_value=("GPU-modern",)),
                        mock.patch("tools.ese.cuda_driver_and_compute_capabilities", return_value=(12040, modern_cc)),
                    ):
                        self.assertEqual(_select_packaged_windows_binary(cuda, root), cuda)

                # 5. doctor --json stays consistent (gpus == [], server_cuda == False) when CPU fallback is selected.
                output = StringIO()
                with (
                    mock.patch("tools.ese._resolve_binary", return_value=cpu.resolve()),
                    mock.patch("tools.ese.detect_hardware", side_effect=AssertionError("CPU fallback doctor must not report incompatible CUDA GPUs")),
                    mock.patch("tools.ese.detect_host_memory", return_value=HostMemory(16 * GIB, 10 * GIB)),
                    redirect_stdout(output),
                ):
                    self.assertEqual(_doctor(True), 0)
                report = json.loads(output.getvalue())
                self.assertEqual(report["server"], str(cpu.resolve()))
                self.assertFalse(report["server_cuda"])
                self.assertEqual(report["gpus"], [])

    def test_packaged_windows_cpu_selection_preserves_explicit_binary_overrides(self) -> None:
        from types import SimpleNamespace
        windows_os = SimpleNamespace(name="nt", environ=os.environ)
        with tempfile.TemporaryDirectory() as temp, mock.patch("tools.ese.os", windows_os), mock.patch("tools.ese._select_packaged_windows_binary", side_effect=AssertionError("Explicit binary must win")):
            explicit = Path(temp) / "explicit-server.exe"
            environment = Path(temp) / "environment-server.exe"
            self.assertEqual(_resolve_binary(str(explicit)), explicit.resolve())
            with mock.patch.dict(os.environ, {"ESE_SERVER": str(environment)}):
                self.assertEqual(_resolve_binary(None), environment.resolve())

    def test_packaged_windows_cpu_selection_rejects_cuda_payload_in_cpu_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "build"
            cpu = root / "cpu" / "bin" / "llama-server.exe"
            cpu.parent.mkdir(parents=True)
            cpu.touch()
            cpu.with_name("ese-runtime.json").write_text('{"cuda": true}')
            with self.assertRaisesRegex(ESEError, "CPU-only runtime marker"):
                _select_packaged_windows_binary(root / "bin" / "llama-server.exe", root)

    def test_json_doctor_is_a_runtime_probe_without_build_tools(self) -> None:
        output = StringIO()
        with (
            mock.patch("tools.ese.detect_hardware", return_value=hardware(12)),
            mock.patch("tools.ese.shutil.which", return_value=None),
            mock.patch("tools.ese._windows_msvc_installation", return_value=None),
            redirect_stdout(output),
        ):
            self.assertEqual(_doctor(True), 0)
        report = __import__("json").loads(output.getvalue())
        self.assertFalse(report["build_ready"])
        self.assertEqual(report["gpus"][0]["free_bytes"], 12 * GIB)

    def test_frozen_launcher_uses_executable_directory_as_runtime_root(self) -> None:
        with (
            mock.patch.object(sys, "frozen", True, create=True),
            mock.patch.object(sys, "executable", "/opt/ese/ese.exe"),
        ):
            self.assertEqual(_repo_root(), Path("/opt/ese"))

    def test_execution_environment_prefers_bundled_native_libraries(self) -> None:
        plan = build_launch_plan(
            model=moe_model(),
            hardware=hardware(20),
            binary=Path("/opt/ese/build/bin/llama-server"),
            policy="cache",
        )
        with mock.patch.dict("os.environ", {"LD_LIBRARY_PATH": "/system/libs"}, clear=True):
            environment = _execution_environment(plan)
        self.assertEqual(environment["LD_LIBRARY_PATH"], "/opt/ese/build/bin:/system/libs")

    def test_parse_size(self) -> None:
        self.assertEqual(parse_size("8GiB"), 8 * GIB)
        self.assertEqual(parse_size("1.5G"), 1_500_000_000)
        self.assertEqual(parse_size("512M"), 512_000_000)

    def test_read_minimal_gguf(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.gguf"
            write_minimal_gguf(
                path,
                {
                    "general.architecture": "gpt-oss",
                    "general.name": "GPT-OSS Test",
                    "gpt-oss.block_count": 36,
                    "gpt-oss.expert_count": 128,
                },
            )
            metadata = read_gguf_metadata(path)
            self.assertEqual(metadata["general.architecture"], "gpt-oss")
            self.assertEqual(metadata["gpt-oss.block_count"], 36)

    def test_expert_layer_formats_preserve_component_multiplicity(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.gguf"
            write_tensor_gguf(path)
            self.assertEqual(
                inspect_expert_layer_formats(path),
                (((1, 16, 32, 512),),),
            )

    def test_read_tensor_index_and_expert_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.gguf"
            write_tensor_gguf(path)
            metadata, tensors = read_gguf_index(path)
            self.assertEqual(metadata["general.alignment"], 32)
            self.assertEqual(tensors[0]["dimensions"], (16, 32, 2))
            self.assertEqual(tensors[0]["span_bytes"], 1024)
            expert = inspect_expert_geometry(path)
            self.assertIsNotNone(expert)
            self.assertEqual(expert["ggml_type"], 1)
            self.assertEqual(expert["expert_component_bytes"], 512)
            self.assertEqual(len(inspect_expert_geometries(path)), 1)

    def test_discover_split_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = [root / f"model-{part:05d}-of-00003.gguf" for part in (1, 2, 3)]
            for path in paths:
                path.write_bytes(b"x")
            self.assertEqual(discover_model_shards(paths[0]), tuple(p.resolve() for p in paths))

    def test_stream_policy_when_model_exceeds_ram(self) -> None:
        policy, _ = select_policy(moe_model(70 * GIB), hardware(20, ram_available=48))
        self.assertEqual(policy, "stream")

    def test_auto_uses_bounded_cache_when_moe_exceeds_vram(self) -> None:
        policy, _ = select_policy(moe_model(), hardware(20))
        self.assertEqual(policy, "cache")

    def test_default_ram_cache_scales_with_available_ram_issue_33(self) -> None:
        # Regression test for GitHub #33: 8 GiB VRAM + 45 GiB free RAM with a 34.1 GiB
        # Qwen4-35B-A3B MoE must size --expert-ram-cache-mib to fit the model within safe
        # host RAM headroom rather than capping at 4096 MiB and thrashing during 20K prefill.
        model_bytes = int(34.10 * GIB)
        qwen4_model = ModelInfo(
            requested_path=Path("/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
            shards=(Path("/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),),
            total_bytes=model_bytes,
            metadata={
                "general.architecture": "qwen4exp",
                "qwen4exp.expert_count": 256,
                "qwen4exp.expert_used_count": 8,
                "qwen4exp.block_count": 41,
            },
        )
        plan = build_launch_plan(
            model=qwen4_model,
            hardware=hardware(8, ram_available=45),
            binary=Path("/server"),
            policy="auto",
            context=65536,
        )
        pos = plan.arguments.index("--expert-ram-cache-mib")
        ram_cache_mib = int(plan.arguments[pos + 1])
        self.assertGreaterEqual(ram_cache_mib, 34000)
        self.assertLessEqual(ram_cache_mib, int(45 * 1024 * 0.80) + 1)

        # Streaming policy (model > RAM) should also scale beyond 4 GiB safely.
        stream_plan = build_launch_plan(
            model=moe_model(70 * GIB),
            hardware=hardware(8, ram_available=45),
            binary=Path("/server"),
            policy="auto",
        )
        spos = stream_plan.arguments.index("--expert-ram-cache-mib")
        stream_ram_mib = int(stream_plan.arguments[spos + 1])
        self.assertGreaterEqual(stream_ram_mib, 28000)
        self.assertLessEqual(stream_ram_mib, int(45 * 1024 * 0.65) + 1)

    def test_launcher_delegates_limits_to_native_controller(self) -> None:
        plan = build_launch_plan(
            model=moe_model(),
            hardware=hardware(7, 9, ram_available=47),
            binary=Path("/server"),
            policy="auto",
            context=128 * 1024,
            reserve_vram=GIB,
        )
        expected = {
            "--memory-policy": "auto",
            "--max-ram": f"{47 * GIB}B",
            "--reserve-vram": f"{GIB}B",
            "--min-kv-quality": "turbo4",
            "--max-context": str(128 * 1024),
            "--resource-preference": "balanced",
        }
        for flag, value in expected.items():
            position = plan.arguments.index(flag)
            self.assertEqual(plan.arguments[position + 1], value)

    def test_hybrid_policy_uses_supported_cpu_moe_flag(self) -> None:
        plan = build_launch_plan(
            model=moe_model(),
            hardware=hardware(20),
            binary=Path("/server"),
            policy="hybrid",
        )
        self.assertIn("--cpu-moe", plan.arguments)
        self.assertNotIn("--moe-cache", plan.arguments)
        self.assertNotIn("--moe-cache-expert-parallel", plan.arguments)

    def test_hybrid_gpu_tail_maps_to_n_cpu_moe(self) -> None:
        plan = build_launch_plan(
            model=moe_model(),
            hardware=hardware(7, 9),
            binary=Path("/server"),
            policy="hybrid",
            gpu_resident_moe=6,
        )
        position = plan.arguments.index("--n-cpu-moe")
        self.assertEqual(plan.arguments[position + 1], "30")
        self.assertEqual(auto_tensor_split(plan.hardware.gpus), "44,56")

    def test_stream_plan_sets_deferred_expert_environment(self) -> None:
        plan = build_launch_plan(
            model=moe_model(61 * GIB),
            hardware=hardware(7, 9, ram_available=47),
            binary=Path("/server"),
            policy="stream",
            gpu_resident_moe=6,
            prefetch_tail=4,
            expert_storage_backend="mmap",
        )
        self.assertEqual(plan.environment["GGML_CUDA_NO_MODEL_PINNED"], "1")
        self.assertNotIn("GGML_CUDA_NO_PINNED", plan.environment)
        self.assertEqual(plan.environment["LLAMA_EXPERT_PREFETCH"], "1")
        self.assertEqual(plan.environment["LLAMA_EXPERT_PREFETCH_TAIL"], "4")
        self.assertIn("--defer-experts", plan.arguments)
        self.assertIn("--expert-ram-cache-mib", plan.arguments)
        self.assertIn("--expert-vram-cache-mib", plan.arguments)
        self.assertIn("--expert-vram-reserve-mib", plan.arguments)
        backend = plan.arguments.index("--expert-storage-backend")
        self.assertEqual(plan.arguments[backend + 1], "mmap")
        position = plan.arguments.index("--n-cpu-moe")
        self.assertEqual(plan.arguments[position + 1], "30")

    def test_cache_and_stream_share_bounded_native_hierarchy(self) -> None:
        cache = build_launch_plan(
            model=moe_model(),
            hardware=hardware(7, 9, ram_available=47),
            binary=Path("/server"),
            policy="cache",
            expert_ram_cache=768 * 1024**2,
            expert_ram_staging=32 * 1024**2,
            expert_vram_cache=256 * 1024**2,
        )
        self.assertNotIn("--defer-experts", cache.arguments)
        self.assertIn("--cpu-moe", cache.arguments)
        expected = {
            "--expert-ram-cache-mib": "768",
            "--expert-ram-staging-mib": "32",
            "--expert-vram-cache-mib": "256",
            "--expert-vram-reserve-mib": "1024",
            "--expert-storage-backend": "mmap",
            "--expert-cache-min-observations": "2",
        }
        for flag, value in expected.items():
            position = cache.arguments.index(flag)
            self.assertEqual(cache.arguments[position + 1], value)

        stream = build_launch_plan(
            model=moe_model(70 * GIB),
            hardware=hardware(20, ram_available=48),
            binary=Path("/server"),
            policy="stream",
        )
        backend = stream.arguments.index("--expert-storage-backend")
        self.assertEqual(stream.arguments[backend + 1], "pread")
        self.assertNotIn("LLAMA_EXPERT_PREFETCH", stream.environment)

        with self.assertRaises(ESEError):
            build_launch_plan(
                model=moe_model(),
                hardware=hardware(20),
                binary=Path("/server"),
                policy="stream",
                prefetch_tail=1,
            )

    def test_expert_load_workers_preserve_bounded_cache_plan(self) -> None:
        for policy in ("cache", "stream"):
            for workers in (0, 1, 4, 8):
                with self.subTest(policy=policy, workers=workers):
                    plan = build_launch_plan(
                        model=moe_model(), hardware=hardware(20),
                        binary=Path("/server"), policy=policy,
                        expert_load_workers=workers,
                        expert_ram_cache=768 * 1024**2,
                        expert_ram_staging=32 * 1024**2,
                    )
                    for flag, value in (("--expert-ram-cache-mib", "768"),
                                        ("--expert-ram-staging-mib", "32")):
                        self.assertEqual(plan.arguments[plan.arguments.index(flag) + 1], value)
                    if workers:
                        self.assertEqual(plan.arguments.count("--expert-load-workers"), 1)
                        self.assertEqual(
                            plan.arguments[plan.arguments.index("--expert-load-workers") + 1],
                            str(workers),
                        )
                    else:
                        self.assertNotIn("--expert-load-workers", plan.arguments)
                    self.assertEqual("--defer-experts" in plan.arguments, policy == "stream")

    def test_expert_load_workers_reject_unavailable_policies_and_counts(self) -> None:
        for policy, workers in (("resident", 1), ("hybrid", 4), ("cache", -1), ("stream", 9)):
            with self.subTest(policy=policy, workers=workers), self.assertRaisesRegex(
                ESEError, "--expert-load-workers"
            ):
                build_launch_plan(
                    model=moe_model(), hardware=hardware(20),
                    binary=Path("/server"), policy=policy, expert_load_workers=workers,
                )

    def test_expert_load_worker_cli_option_reaches_native_plan(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.gguf"
            write_minimal_gguf(path, {
                "general.architecture": "gpt-oss", "gpt-oss.expert_count": 128,
                "gpt-oss.expert_used_count": 4, "gpt-oss.block_count": 36,
            })
            args = _make_parser().parse_args([
                "plan", str(path), "--policy", "stream", "--expert-load-workers", "4",
                "--no-auto-hybrid",
            ])
            args.extra = ()
            with mock.patch("tools.ese._hardware_for_server", return_value=hardware(20)), \
                    mock.patch("tools.ese._resolve_binary", return_value=Path("/server")):
                plan = _plan_from_args(args)
            self.assertEqual(plan.arguments[plan.arguments.index("--expert-load-workers") + 1], "4")

    def test_parallel_slots_are_enabled_for_resident_models(self) -> None:
        plan = build_launch_plan(
            model=dense_model(),
            hardware=hardware(7, 9, ram_available=47),
            binary=Path("/server"),
            policy="resident",
            context=8192,
            slots=2,
        )

        parallel = plan.arguments.index("-np")
        self.assertEqual(plan.arguments[parallel + 1], "2")
        self.assertNotIn("--expert-vram-cache-mib", plan.arguments)
        self.assertNotIn("--expert-prefill-staging-mib", plan.arguments)
        self.assertNotIn("-no-mmad", plan.arguments)
        self.assertNotIn("-nkvo", plan.arguments)
        self.assertEqual(plan.as_dict()["concurrency"], {
            "slots": 2,
            "total_context": 8192,
            "context_per_slot": 4096,
            "adaptive_expert_cache": False,
            "kqv_offload": True,
        })

    def test_parallel_slots_support_moe_and_offload_policies(self) -> None:
        for policy in ("resident", "hybrid", "cache", "stream"):
            with self.subTest(policy=policy):
                plan = build_launch_plan(
                    model=moe_model(),
                    hardware=hardware(7, 9, ram_available=47),
                    binary=Path("/server"),
                    policy=policy,
                    context=8192,
                    slots=2,
                )
                parallel = plan.arguments.index("-np")
                self.assertEqual(plan.arguments[parallel + 1], "2")
                self.assertEqual(plan.as_dict()["concurrency"]["slots"], 2)
                self.assertEqual(plan.as_dict()["concurrency"]["context_per_slot"], 4096)

        single_seq_model = ModelInfo(
            requested_path=Path("/models/openpangu.gguf"),
            shards=(Path("/models/openpangu.gguf"),),
            total_bytes=16 * 1024**3,
            metadata={
                "general.architecture": "openpangu",
                "openpangu.block_count": 32,
                "openpangu.expert_count": 64,
                "openpangu.expert_used_count": 8,
            },
        )
        with self.assertRaisesRegex(ESEError, "single-sequence recurrent state only"):
            build_launch_plan(
                model=single_seq_model,
                hardware=hardware(7, 9),
                binary=Path("/server"),
                policy="cache",
                context=8192,
                slots=2,
            )

        with self.assertRaisesRegex(ESEError, "--swa-compress"):
            build_launch_plan(
                model=moe_model(),
                hardware=hardware(7, 9),
                binary=Path("/server"),
                policy="cache",
                context=8192,
                slots=2,
                extra_args=("--swa-compress",),
            )

    def test_parallel_slots_require_even_total_context(self) -> None:
        with self.assertRaisesRegex(ESEError, "divide evenly"):
            build_launch_plan(
                model=moe_model(),
                hardware=hardware(20),
                binary=Path("/server"),
                policy="cache",
                context=4097,
                slots=2,
            )

    def test_prefill_staging_is_auto_by_default_and_explicitly_controllable(self) -> None:
        automatic = build_launch_plan(
            model=moe_model(),
            hardware=hardware(20),
            binary=Path("/server"),
            policy="cache",
        )
        self.assertNotIn("--expert-prefill-staging-mib", automatic.arguments)

        explicit = build_launch_plan(
            model=moe_model(),
            hardware=hardware(20),
            binary=Path("/server"),
            policy="stream",
            expert_prefill_staging=513 * 1024**2,
        )
        position = explicit.arguments.index("--expert-prefill-staging-mib")
        self.assertEqual(explicit.arguments[position + 1], "513")

        with self.assertRaisesRegex(ESEError, "cache or stream"):
            build_launch_plan(
                model=moe_model(),
                hardware=hardware(20),
                binary=Path("/server"),
                policy="resident",
                expert_prefill_staging=64 * 1024**2,
            )

    def test_dense_oversized_resident_plan_uses_native_fit(self) -> None:
        model = ModelInfo(
            requested_path=Path("/dense.gguf"),
            shards=(Path("/dense.gguf"),),
            total_bytes=30 * GIB,
            metadata={"general.architecture": "llama", "llama.block_count": 40},
        )
        plan = build_launch_plan(
            model=model,
            hardware=hardware(20),
            binary=Path("/server"),
            policy="resident",
        )
        self.assertIn("--fit", plan.arguments)

    def test_fixed_resident_gpu_layers_disable_native_fit(self) -> None:
        plan = build_launch_plan(
            model=dense_model(40 * GIB),
            hardware=hardware(20),
            binary=Path("/server"),
            policy="resident",
            gpu_layers=18,
        )
        self.assertNotIn("--fit", plan.arguments)
        self.assertNotIn("--memory-policy", plan.arguments)
        self.assertNotIn("--max-ram", plan.arguments)
        self.assertNotIn("--resource-preference", plan.arguments)
        index = plan.arguments.index("-ngl")
        self.assertEqual(plan.arguments[index + 1], "18")

    def test_estimate_kv_bytes_handles_dense_hybrid_and_gemma4_swa(self) -> None:
        qwen_hybrid = ModelInfo(
            requested_path=Path("/qwen.gguf"),
            shards=(Path("/qwen.gguf"),),
            total_bytes=16 * GIB,
            metadata={
                "general.architecture": "qwen35",
                "qwen35.block_count": 65,
                "qwen35.nextn_predict_layers": 1,
                "qwen35.full_attention_interval": 4,
                "qwen35.attention.head_count": 24,
                "qwen35.attention.head_count_kv": 4,
                "qwen35.attention.key_length": 256,
                "qwen35.attention.value_length": 256,
            },
        )
        # 16 attention layers * 32768 * 4 * 512 * 2B = 2 GiB exact
        self.assertEqual(estimate_kv_bytes(qwen_hybrid, 32_768, "f16"), 2 * GIB)
        self.assertTrue(flash_kv_stream_eligible(qwen_hybrid))

        gemma4 = ModelInfo(
            requested_path=Path("/gemma4.gguf"),
            shards=(Path("/gemma4.gguf"),),
            total_bytes=13 * GIB,
            metadata={
                "general.architecture": "gemma4",
                "gemma4.block_count": 30,
                "gemma4.attention.head_count": 16,
                "gemma4.attention.head_count_kv": [8 if (i + 1) % 6 != 0 else 2 for i in range(30)],
                "gemma4.attention.key_length": 512,
                "gemma4.attention.value_length": 512,
                "gemma4.attention.key_length_swa": 256,
                "gemma4.attention.value_length_swa": 256,
                "gemma4.attention.sliding_window_pattern": [(i + 1) % 6 != 0 for i in range(30)],
            },
        )
        # 25 SWA (256 MiB each) + 5 Full (128 MiB each) = 7,040 MiB exact
        self.assertEqual(estimate_kv_bytes(gemma4, 32_768, "f16"), 7040 * 1024**2)

        mla = ModelInfo(
            requested_path=Path("/deepseek.gguf"),
            shards=(Path("/deepseek.gguf"),),
            total_bytes=16 * GIB,
            metadata={
                "general.architecture": "deepseek2",
                "deepseek2.block_count": 60,
                "deepseek2.attention.kv_lora_rank": 512,
            },
        )
        self.assertFalse(flash_kv_stream_eligible(mla))

    def test_auto_flash_kv_enables_budget_or_stream_on_vram_overflow(self) -> None:
        model = ModelInfo(
            requested_path=Path("/qwen.gguf"),
            shards=(Path("/qwen.gguf"),),
            total_bytes=16 * GIB,
            metadata={
                "general.architecture": "qwen35",
                "qwen35.block_count": 65,
                "qwen35.nextn_predict_layers": 1,
                "qwen35.full_attention_interval": 4,
                "qwen35.attention.head_count": 24,
                "qwen35.attention.head_count_kv": 4,
                "qwen35.attention.key_length": 256,
                "qwen35.attention.value_length": 256,
            },
        )
        # 20 GiB free VRAM, 16 GiB model, 1 GiB reserve, 512 MiB headroom => ~2.5 GiB KV headroom.
        # At 64K F16 KV = 4 GiB > 2.5 GiB => auto-enables --flash-kv-vram-mib!
        plan = build_launch_plan(
            model=model,
            hardware=hardware(20, ram_available=64),
            binary=Path("/server"),
            policy="resident",
            context=65_536,
            kv_type="f16",
        )
        self.assertIn("--flash-kv-vram-mib", plan.arguments)
        self.assertEqual(plan.flash_kv_stream_mode, "auto")
        self.assertEqual(plan.as_dict()["flash_kv"]["stream_mode"], "auto")
        self.assertGreater(plan.flash_kv_vram_mib or 0, 256)

        # At 16K F16 KV = 1 GiB <= 2.5 GiB headroom => stays resident!
        fits = build_launch_plan(
            model=model,
            hardware=hardware(20, ram_available=64),
            binary=Path("/server"),
            policy="resident",
            context=16_384,
            kv_type="f16",
        )
        self.assertNotIn("--flash-kv-vram-mib", fits.arguments)
        self.assertNotIn("--flash-kv-stream", fits.arguments)
        self.assertEqual(fits.flash_kv_stream_mode, "off")

        # When free VRAM headroom <= 256 MiB => auto-enables --flash-kv-stream!
        tight = build_launch_plan(
            model=model,
            hardware=hardware(17, ram_available=64),
            binary=Path("/server"),
            policy="resident",
            context=65_536,
            kv_type="f16",
        )
        self.assertIn("--flash-kv-stream", tight.arguments)
        self.assertEqual(tight.flash_kv_stream_mode, "auto")

    def test_auto_flash_kv_respects_opt_out_nkvo_cpu_and_tight_ram(self) -> None:
        model = ModelInfo(
            requested_path=Path("/qwen.gguf"),
            shards=(Path("/qwen.gguf"),),
            total_bytes=16 * GIB,
            metadata={
                "general.architecture": "qwen35",
                "qwen35.block_count": 65,
                "qwen35.nextn_predict_layers": 1,
                "qwen35.full_attention_interval": 4,
                "qwen35.attention.head_count": 24,
                "qwen35.attention.head_count_kv": 4,
                "qwen35.attention.key_length": 256,
                "qwen35.attention.value_length": 256,
            },
        )
        # Opt-out via auto_flash_kv=False or flash_kv_vram=0
        for kwargs in ({"auto_flash_kv": False}, {"flash_kv_vram": 0}, {"extra_args": ("-nkvo",)}):
            p = build_launch_plan(
                model=model,
                hardware=hardware(20, ram_available=64),
                binary=Path("/server"),
                policy="resident",
                context=65_536,
                kv_type="f16",
                **kwargs,
            )
            self.assertNotIn("--flash-kv-vram-mib", p.arguments)
            self.assertNotIn("--flash-kv-stream", p.arguments)

        # CPU-only never emits CUDA live KV streaming
        cpu_hw = HardwareInfo(HostMemory(64 * GIB, 48 * GIB), (), 16)
        p_cpu = build_launch_plan(
            model=model, hardware=cpu_hw, binary=Path("/server"),
            policy="resident", context=65_536, kv_type="f16",
        )
        self.assertNotIn("--flash-kv-vram-mib", p_cpu.arguments)
        self.assertNotIn("--flash-kv-stream", p_cpu.arguments)

        # Tight host RAM (< KV + 1 GiB) refuses to auto-pin 4 GiB KV in RAM
        p_tight_ram = build_launch_plan(
            model=model, hardware=hardware(20, ram_available=3), binary=Path("/server"),
            policy="resident", context=65_536, kv_type="f16",
        )
        self.assertNotIn("--flash-kv-vram-mib", p_tight_ram.arguments)
        self.assertNotIn("--flash-kv-stream", p_tight_ram.arguments)

    def test_explicit_flash_kv_prefix_and_stream_flags(self) -> None:
        plan = build_launch_plan(
            model=dense_model(8 * GIB),
            hardware=hardware(16, ram_available=64),
            binary=Path("/server"),
            policy="resident",
            flash_kv_dir=Path("/nvme/flashkv"),
            flash_kv_ram=4 * GIB,
            flash_kv_disk=32 * GIB,
            flash_kv_stream=True,
        )
        self.assertIn("--flash-kv-dir", plan.arguments)
        self.assertEqual(plan.arguments[plan.arguments.index("--flash-kv-dir") + 1], "/nvme/flashkv")
        self.assertEqual(plan.arguments[plan.arguments.index("--flash-kv-ram-mib") + 1], "4096")
        self.assertEqual(plan.arguments[plan.arguments.index("--flash-kv-disk-mib") + 1], "32768")
        self.assertIn("--flash-kv-stream", plan.arguments)
        fk = plan.as_dict()["flash_kv"]
        self.assertEqual(fk["prefix_dir"], "/nvme/flashkv")
        self.assertEqual(fk["ram_mib"], 4096)
        self.assertEqual(fk["disk_mib"], 32768)
        self.assertEqual(fk["stream_mode"], "all")

        with self.assertRaisesRegex(ESEError, "CUDA GPU"):
            build_launch_plan(
                model=dense_model(8 * GIB),
                hardware=HardwareInfo(HostMemory(64 * GIB, 48 * GIB), (), 16),
                binary=Path("/server"),
                policy="resident",
                flash_kv_stream=True,
            )

    def test_flash_kv_host_nvme_spill_explicit_and_auto(self):
        hw_tight_ram = HardwareInfo(
            HostMemory(16 * GIB, 4 * GIB),
            (GPUInfo(0, "RTX 3080", 10 * GIB, 9 * GIB),),
            16,
        )
        # 8 GiB KV on 10 GiB GPU with only 4 GiB available RAM:
        # without --flash-kv-dir, cannot safely pin 8 GiB in RAM;
        # with --flash-kv-dir, auto-enables both VRAM streaming and NVMe host spill!
        big_kv_model = ModelInfo(
            requested_path=Path("/llama8b.gguf"),
            shards=(Path("/llama8b.gguf"),),
            total_bytes=6 * GIB,
            metadata={
                "general.architecture": "llama",
                "llama.block_count": 32,
                "llama.attention.head_count": 32,
                "llama.attention.head_count_kv": 8,
                "llama.attention.key_length": 128,
                "llama.attention.value_length": 128,
            },
        )
        no_dir = build_launch_plan(
            model=big_kv_model,
            hardware=hw_tight_ram,
            binary=Path("/server"),
            policy="resident",
            context=65536,
            kv_type="f16",
        )
        self.assertEqual(no_dir.flash_kv_stream_mode, "off")
        self.assertIn("--flash-kv-dir", no_dir.flash_kv_selection)

        with_dir = build_launch_plan(
            model=big_kv_model,
            hardware=hw_tight_ram,
            binary=Path("/server"),
            policy="resident",
            context=65536,
            kv_type="f16",
            flash_kv_dir=Path("/nvme/pool"),
        )
        self.assertEqual(with_dir.flash_kv_stream_mode, "auto")
        self.assertIn("--flash-kv-host-mib", with_dir.arguments)
        self.assertEqual(with_dir.as_dict()["flash_kv"]["host_budget_mib"], 2048)

        # Explicit --flash-kv-host requires --flash-kv-dir.
        with self.assertRaisesRegex(ESEError, "--flash-kv-dir"):
            build_launch_plan(
                model=big_kv_model,
                hardware=hw_tight_ram,
                binary=Path("/server"),
                policy="resident",
                flash_kv_host=1 * GIB,
            )

        explicit_host = build_launch_plan(
            model=big_kv_model,
            hardware=hw_tight_ram,
            binary=Path("/server"),
            policy="resident",
            context=4096,
            flash_kv_dir=Path("/nvme/pool"),
            flash_kv_host=1 * GIB,
        )
        self.assertIn("--flash-kv-stream", explicit_host.arguments)
        self.assertEqual(explicit_host.arguments[explicit_host.arguments.index("--flash-kv-host-mib") + 1], "1024")

    def test_flash_kv_sparse_top_k_cli_and_plan(self):
        hw = HardwareInfo(
            HostMemory(64 * GIB, 48 * GIB),
            (GPUInfo(0, "RTX 3080", 10 * GIB, 9 * GIB),),
            16,
        )
        model = ModelInfo(
            requested_path=Path("/qwen27b.gguf"),
            shards=(Path("/qwen27b.gguf"),),
            total_bytes=6 * GIB,
            metadata={
                "general.architecture": "llama",
                "llama.block_count": 32,
                "llama.attention.head_count": 32,
                "llama.attention.head_count_kv": 8,
                "llama.attention.key_length": 128,
                "llama.attention.value_length": 128,
            },
        )
        # When KV overflows VRAM, auto-planning keeps VRAM budget + adds sparse Top-K.
        plan = build_launch_plan(
            model=model,
            hardware=hw,
            binary=Path("/server"),
            policy="resident",
            context=32768,
            flash_kv_top_k_pages=128,
        )
        self.assertIn("--flash-kv-vram-mib", plan.arguments)
        self.assertEqual(plan.arguments[plan.arguments.index("--flash-kv-top-k-pages") + 1], "128")

        # When KV fits in VRAM, explicit --flash-kv-top-k-pages enables --flash-kv-stream automatically.
        plan_fit = build_launch_plan(
            model=model,
            hardware=hw,
            binary=Path("/server"),
            policy="resident",
            context=4096,
            flash_kv_top_k_pages=128,
        )
        self.assertIn("--flash-kv-stream", plan_fit.arguments)
        self.assertEqual(plan_fit.arguments[plan_fit.arguments.index("--flash-kv-top-k-pages") + 1], "128")

        with self.assertRaisesRegex(ESEError, "negative"):
            build_launch_plan(
                model=model,
                hardware=hw,
                binary=Path("/server"),
                policy="resident",
                flash_kv_top_k_pages=-4,
            )

        parser = _make_parser()
        parsed = parser.parse_args(["plan", "/qwen27b.gguf", "--flash-kv-sparse"])
        self.assertTrue(parsed.flash_kv_sparse)
        self.assertIsNone(parsed.flash_kv_top_k_pages)

    def test_v080_gpu_expert_auto_wiring_and_1m_single_gpu_ubatch_guard(self) -> None:
        hw_3080 = HardwareInfo(
            HostMemory(46 * GIB, 38 * GIB),
            (GPUInfo(0, "RTX 3080", 10 * GIB, 9 * GIB),),
            16,
        )
        qwen4 = ModelInfo(
            requested_path=Path("/qwen4-35b.gguf"),
            shards=(Path("/qwen4-35b.gguf"),),
            total_bytes=14 * GIB,
            metadata={
                "general.architecture": "qwen35",
                "qwen35.block_count": 40,
                "qwen35.expert_count": 256,
                "qwen35.expert_used_count": 8,
                "qwen35.full_attention_interval": 4,
                "qwen35.attention.head_count": 16,
                "qwen35.attention.head_count_kv": 4,
                "qwen35.attention.key_length": 256,
                "qwen35.attention.value_length": 256,
            },
        )
        # Hybrid policy auto-wires GPU-resident expert cache using full usable VRAM headroom (> 2 GiB).
        hybrid = build_launch_plan(
            model=qwen4,
            hardware=hw_3080,
            binary=Path("/server"),
            policy="hybrid",
            context=65_536,
        )
        self.assertIn("--cpu-moe", hybrid.arguments)
        self.assertIn("--expert-vram-cache-mib", hybrid.arguments)
        cache_mib = int(hybrid.arguments[hybrid.arguments.index("--expert-vram-cache-mib") + 1])
        self.assertGreaterEqual(cache_mib, 8192)
        self.assertEqual(hybrid.arguments[hybrid.arguments.index("-ub") + 1], "512")

        # Explicit --expert-vram-cache 0 disables GPU expert cache cleanly.
        hybrid_off = build_launch_plan(
            model=qwen4,
            hardware=hw_3080,
            binary=Path("/server"),
            policy="hybrid",
            context=65_536,
            expert_vram_cache=0,
        )
        self.assertNotIn("--expert-vram-cache-mib", hybrid_off.arguments)

        # At 1M context on a 10 GB GPU, auto-planning selects -ub 256, q4_0 KV,
        # GPU-resident expert cache, and FlashKV streaming (and sparse Top-K when opted in).
        plan_1m = build_launch_plan(
            model=qwen4,
            hardware=hw_3080,
            binary=Path("/server"),
            policy="auto",
            context=1_048_576,
            flash_kv_top_k_pages=128,
        )
        self.assertEqual(plan_1m.arguments[plan_1m.arguments.index("-ctk") + 1], "q4_0")
        self.assertEqual(plan_1m.arguments[plan_1m.arguments.index("-ub") + 1], "256")
        self.assertEqual(plan_1m.arguments[plan_1m.arguments.index("-b") + 1], "512")
        self.assertIn("--expert-vram-cache-mib", plan_1m.arguments)
        self.assertEqual(plan_1m.arguments[plan_1m.arguments.index("--flash-kv-top-k-pages") + 1], "128")
        self.assertTrue(
            "--flash-kv-stream" in plan_1m.arguments or "--flash-kv-vram-mib" in plan_1m.arguments
        )

    def test_exact_non_expert_bytes_for_flash_kv_headroom(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            model_path = Path(temp) / "tiny.gguf"
            write_tensor_gguf(model_path)
            info = inspect_model(model_path)
            # write_tensor_gguf writes 1024 B expert tensor + 1024 B output.weight
            self.assertEqual(info.non_expert_bytes, 1024)

        # Compare FlashKV VRAM budgeting with heuristic (total/4 = 4 GiB) vs exact non_expert_bytes (1.5 GiB).
        hw = hardware(10, ram_available=64)
        base_meta = {
            "general.architecture": "qwen35",
            "qwen35.block_count": 40,
            "qwen35.expert_count": 256,
            "qwen35.expert_used_count": 8,
            "qwen35.full_attention_interval": 4,
            "qwen35.attention.head_count": 16,
            "qwen35.attention.head_count_kv": 4,
            "qwen35.attention.key_length": 256,
            "qwen35.attention.value_length": 256,
        }
        heuristic_model = ModelInfo(
            requested_path=Path("/qwen4-heur.gguf"),
            shards=(Path("/qwen4-heur.gguf"),),
            total_bytes=16 * GIB,
            metadata=base_meta,
        )
        exact_model = ModelInfo(
            requested_path=Path("/qwen4-exact.gguf"),
            shards=(Path("/qwen4-exact.gguf"),),
            total_bytes=16 * GIB,
            metadata=base_meta,
            non_expert_bytes=int(1.5 * GIB),
        )
        plan_heur = build_launch_plan(
            model=heuristic_model,
            hardware=hw,
            binary=Path("/server"),
            policy="hybrid",
            context=262_144,
            kv_type="f16",
            expert_vram_cache=2 * GIB,
        )
        plan_exact = build_launch_plan(
            model=exact_model,
            hardware=hw,
            binary=Path("/server"),
            policy="hybrid",
            context=262_144,
            kv_type="f16",
            expert_vram_cache=2 * GIB,
        )
        self.assertEqual(plan_heur.flash_kv_stream_mode, "auto")
        self.assertEqual(plan_exact.flash_kv_stream_mode, "auto")
        # Exact 1.5 GiB non-expert size frees ~2.5 GiB more KV VRAM headroom than the 4 GiB total/4 heuristic.
        self.assertGreater((plan_exact.flash_kv_vram_mib or 0), (plan_heur.flash_kv_vram_mib or 0) + 2000)

    def test_jinja_auto_enabled_for_gemma4_and_chat_templates_and_cli_controllable(self) -> None:
        hw = hardware(8, ram_available=32)
        gemma4_moe = ModelInfo(
            requested_path=Path("/gemma-4-26b-a4b.gguf"),
            shards=(Path("/gemma-4-26b-a4b.gguf"),),
            total_bytes=16 * GIB,
            metadata={
                "general.architecture": "gemma4",
                "gemma4.block_count": 30,
                "gemma4.expert_count": 128,
                "gemma4.expert_used_count": 8,
            },
        )
        gemma4_plan = build_launch_plan(
            model=gemma4_moe, hardware=hw, binary=Path("/server"), policy="auto",
        )
        self.assertIn("--jinja", gemma4_plan.arguments)
        self.assertNotIn("--no-jinja", gemma4_plan.arguments)

        templated_dense = ModelInfo(
            requested_path=Path("/instruct.gguf"),
            shards=(Path("/instruct.gguf"),),
            total_bytes=4 * GIB,
            metadata={
                "general.architecture": "llama",
                "llama.block_count": 32,
                "tokenizer.chat_template": "{% for message in messages %}{{ message['content'] }}{% endfor %}",
            },
        )
        templated_plan = build_launch_plan(
            model=templated_dense, hardware=hw, binary=Path("/server"), policy="resident",
        )
        self.assertIn("--jinja", templated_plan.arguments)

        # Opting out via jinja=False emits --no-jinja and suppresses --jinja.
        opted_out = build_launch_plan(
            model=gemma4_moe, hardware=hw, binary=Path("/server"), policy="auto", jinja=False,
        )
        self.assertNotIn("--jinja", opted_out.arguments)
        self.assertIn("--no-jinja", opted_out.arguments)

        # Bare model without chat template omits --jinja by default, adds it when requested.
        bare_default = build_launch_plan(
            model=dense_model(), hardware=hw, binary=Path("/server"), policy="resident",
        )
        self.assertNotIn("--jinja", bare_default.arguments)
        bare_forced = build_launch_plan(
            model=dense_model(), hardware=hw, binary=Path("/server"), policy="resident", jinja=True,
        )
        self.assertIn("--jinja", bare_forced.arguments)

        # Forwarded native --jinja / --no-jinja after -- is never duplicated.
        dedup = build_launch_plan(
            model=gemma4_moe, hardware=hw, binary=Path("/server"), policy="auto",
            jinja=True, extra_args=("--jinja",),
        )
        self.assertEqual(dedup.arguments.count("--jinja"), 1)
        native_off = build_launch_plan(
            model=gemma4_moe, hardware=hw, binary=Path("/server"), policy="auto",
            extra_args=("--no-jinja",),
        )
        self.assertNotIn("--jinja", native_off.arguments)
        self.assertEqual(native_off.arguments.count("--no-jinja"), 1)

        # CLI accepts first-class --jinja and --no-jinja on plan and serve.
        parser = _make_parser()
        with tempfile.TemporaryDirectory() as temp:
            model_path = Path(temp) / "gemma-4-12b-it.gguf"
            write_minimal_gguf(
                model_path,
                {
                    "general.architecture": "gemma4",
                    "gemma4.block_count": 30,
                    "tokenizer.chat_template": "<|turn>user\n{{ messages[0]['content'] }}<turn|>",
                },
            )
            for subcmd, extra_cli, expected_flag, forbidden_flag in [
                ("plan", [], "--jinja", "--no-jinja"),
                ("serve", ["--jinja"], "--jinja", "--no-jinja"),
                ("serve", ["--no-jinja"], "--no-jinja", "--jinja"),
            ]:
                with self.subTest(subcmd=subcmd, extra_cli=extra_cli):
                    parsed = parser.parse_args([subcmd, str(model_path), *extra_cli])
                    parsed.extra = ()
                    with (
                        mock.patch("tools.ese._resolve_binary", return_value=Path("/server")),
                        mock.patch("tools.ese._hardware_for_server", return_value=hw),
                    ):
                        plan = _plan_from_args(parsed)
                    self.assertIn(expected_flag, plan.arguments)
                    self.assertNotIn(forbidden_flag, plan.arguments)

    def test_qwen4exp_sibling_engram_auto_discovery(self) -> None:
        def write_qwen4exp_gguf(
            path: Path,
            *,
            include_ple: bool,
            split_count: int | None = None,
        ) -> None:
            kvs = [
                _gguf_string("general.architecture") + struct.pack("<I", 8) + _gguf_string("qwen4exp"),
                _gguf_string("general.alignment") + struct.pack("<II", 4, 32),
                _gguf_string("qwen4exp.block_count") + struct.pack("<II", 4, 48),
                _gguf_string("qwen4exp.expert_count") + struct.pack("<II", 4, 256),
                _gguf_string("qwen4exp.expert_used_count") + struct.pack("<II", 4, 10),
            ]
            if split_count is not None:
                kvs.append(_gguf_string("split.count") + struct.pack("<IH", 2, split_count))
            tensor_records = [
                _gguf_string("blk.0.ffn_gate_exps.weight")
                + struct.pack("<IQQQIQ", 3, 16, 32, 2, 1, 0),
            ]
            if include_ple:
                tensor_records.append(
                    _gguf_string("per_layer_token_embd.weight")
                    + struct.pack("<IQQIQ", 2, 16, 16, 1, 1024)
                )
            header = (
                b"GGUF"
                + struct.pack("<IQQ", 3, len(tensor_records), len(kvs))
                + b"".join(kvs)
                + b"".join(tensor_records)
            )
            data_offset = (len(header) + 31) // 32 * 32
            path.write_bytes(header + bytes(data_offset - len(header)) + bytes(2048))

        hw = hardware(10, ram_available=64)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model_missing_ple = root / "Qwen4-35B-A3B-IQ4_XS.gguf"
            write_qwen4exp_gguf(model_missing_ple, include_ple=False)

            # Non-engram junk files are ignored.
            (root / "notes.gguf_file").write_bytes(b"junk")
            (root / "engram-imatrix.gguf_file").write_bytes(b"junk")
            self.assertIsNone(discover_sibling_engram_file(model_missing_ple))

            # Multiple sibling engram tables -> prefers prefix-matched model stem.
            other_engram = root / "Alpha-Other-engram-IQ4_NL.gguf_file"
            matched_engram = root / "Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
            other_engram.write_bytes(b"GGUF")
            matched_engram.write_bytes(b"GGUF")

            info_missing = inspect_model(model_missing_ple)
            self.assertFalse(info_missing.has_ple_tensor)
            self.assertEqual(discover_sibling_engram_file(model_missing_ple), matched_engram.resolve())

            plan_auto = build_launch_plan(
                model=info_missing, hardware=hw, binary=Path("/server"), policy="hybrid",
            )
            self.assertIn("--ngram-file", plan_auto.arguments)
            self.assertEqual(
                plan_auto.arguments[plan_auto.arguments.index("--ngram-file") + 1],
                str(matched_engram.resolve()),
            )
            self.assertIn("--defer-ple", plan_auto.arguments)

            # Explicit --ngram-file or --ple suppresses automatic sibling injection.
            for explicit_flag in ("--ngram-file", "--ple"):
                with self.subTest(explicit_flag=explicit_flag):
                    plan_explicit = build_launch_plan(
                        model=info_missing,
                        hardware=hw,
                        binary=Path("/server"),
                        policy="hybrid",
                        extra_args=(explicit_flag, str(other_engram)),
                    )
                    self.assertEqual(
                        plan_explicit.arguments.count("--ngram-file")
                        + plan_explicit.arguments.count("--ple"),
                        1,
                    )
                    self.assertNotIn(str(matched_engram.resolve()), plan_explicit.arguments)

            # Inline per_layer_token_embd.weight suppresses automatic injection.
            model_inline_ple = root / "Qwen4-35B-A3B-inline.gguf"
            write_qwen4exp_gguf(model_inline_ple, include_ple=True)
            info_inline = inspect_model(model_inline_ple)
            self.assertTrue(info_inline.has_ple_tensor)
            plan_inline = build_launch_plan(
                model=info_inline, hardware=hw, binary=Path("/server"), policy="hybrid",
            )
            self.assertNotIn("--ngram-file", plan_inline.arguments)
            self.assertNotIn("--defer-ple", plan_inline.arguments)

            # Multi-shard split.count > 1 suppresses single-file sibling injection.
            model_split_meta = root / "Qwen4-35B-A3B-splitflag.gguf"
            write_qwen4exp_gguf(model_split_meta, include_ple=False, split_count=2)
            info_split = inspect_model(model_split_meta)
            plan_split = build_launch_plan(
                model=info_split, hardware=hw, binary=Path("/server"), policy="hybrid",
            )
            self.assertNotIn("--ngram-file", plan_split.arguments)
            self.assertNotIn("--defer-ple", plan_split.arguments)

    def test_qwen4exp_swarm_mmap_ple_bf16_ssm_and_mtp_d1_auto_selection(self) -> None:
        model = ModelInfo(
            requested_path=Path("/qwen4.gguf"),
            shards=(Path("/qwen4.gguf"),),
            total_bytes=20 * GIB,
            metadata={
                "general.architecture": "qwen4exp",
                "qwen4exp.block_count": 41,
                "qwen4exp.expert_count": 256,
                "qwen4exp.expert_used_count": 8,
                "qwen4exp.nextn_predict_layers": 1,
            },
            has_ple_tensor=True,
        )
        hw = hardware(10, 8, 8, ram_available=32)

        # Single-user swarm sweet spot (-np 4, -np 16): mmap PLE + BF16 SSM + Shared GPU MTP d=1
        for np_slots in (4, 16):
            plan = build_launch_plan(
                model=model, hardware=hw, binary=Path("/server"),
                policy="resident", context=65536, slots=np_slots,
            )
            self.assertEqual(plan.arguments[plan.arguments.index("--ese-ple-mode") + 1], "mmap")
            self.assertIn("--ssm-state-bf16", plan.arguments)
            self.assertEqual(plan.arguments[plan.arguments.index("--spec-type") + 1], "mtp:n_max=1,p_min=0.0")

        # High concurrency (-np 32, -np 64): compute-saturated -> mmap PLE + BF16 SSM, no auto MTP
        plan32 = build_launch_plan(
            model=model, hardware=hw, binary=Path("/server"),
            policy="resident", context=65536, slots=32,
        )
        self.assertEqual(plan32.arguments[plan32.arguments.index("--ese-ple-mode") + 1], "mmap")
        self.assertIn("--ssm-state-bf16", plan32.arguments)
        self.assertNotIn("--spec-type", plan32.arguments)

        # Explicit overrides win
        plan_override = build_launch_plan(
            model=model, hardware=hw, binary=Path("/server"),
            policy="resident", context=32768, slots=4,
            extra_args=("--ese-ple-mode", "auto", "--spec-type", "sam:n_max=6"),
        )
        self.assertEqual(plan_override.arguments.count("--ese-ple-mode"), 1)
        self.assertEqual(plan_override.arguments.count("--spec-type"), 1)

    def test_tmu_kv_types_cli_plan_and_byte_estimates(self) -> None:
        parser = _make_parser()
        model = ModelInfo(
            requested_path=Path("/model.gguf"),
            shards=(Path("/model.gguf"),),
            total_bytes=4 * GIB,
            metadata={
                "general.architecture": "llama",
                "llama.block_count": 32,
                "llama.attention.head_count": 32,
                "llama.attention.head_count_kv": 8,
                "llama.attention.key_length": 128,
                "llama.attention.value_length": 128,
            },
        )
        hw = hardware(10)
        for kv_type in ("bc5_tmu", "bc6h"):
            with self.subTest(kv_type=kv_type):
                parsed = parser.parse_args(["plan", "/model.gguf", "--kv", kv_type])
                self.assertEqual(parsed.kv, kv_type)
                plan = build_launch_plan(
                    model=model,
                    hardware=hw,
                    binary=Path("/server"),
                    policy="resident",
                    context=8192,
                    kv_type=kv_type,
                )
                self.assertEqual(plan.arguments[plan.arguments.index("-ctk") + 1], kv_type)
                self.assertEqual(plan.arguments[plan.arguments.index("-ctv") + 1], kv_type)

        self.assertEqual(
            estimate_kv_bytes(model, 8192, "bc5_tmu"),
            estimate_kv_bytes(model, 8192, "turbo4_0"),
        )
        bc6h_bytes = estimate_kv_bytes(model, 8192, "bc6h")
        self.assertIsNotNone(bc6h_bytes)
        self.assertLess(bc6h_bytes, estimate_kv_bytes(model, 8192, "bc5_tmu"))

    def test_windows_auto_policy_uses_hybrid_for_moe_and_rejects_linux_only_cache_stream(self) -> None:
        model = moe_model(size=10 * GIB)
        cpu_only_hw = hardware(ram_available=16)
        small_gpu_hw = hardware(1, ram_available=16)
        win_binary = Path(r"C:\ESE Studio\ese\build\cpu\bin\llama-server.exe")
        with mock.patch("tools.ese.os.name", "nt"):
            for hw in (cpu_only_hw, small_gpu_hw):
                policy, reason = select_policy(model, hw, "auto")
                self.assertEqual(policy, "hybrid")
                self.assertIn("Windows", reason)
                plan = build_launch_plan(
                    model=model,
                    hardware=hw,
                    binary=win_binary,
                    policy="auto",
                    context=4096,
                )
                self.assertEqual(plan.policy, "hybrid")
                self.assertIn("--cpu-moe", plan.arguments)
                self.assertNotIn("--expert-ram-cache-mib", plan.arguments)
                self.assertNotIn("--defer-experts", plan.arguments)
            for linux_only in ("cache", "stream"):
                with self.assertRaisesRegex(ESEError, "requires Linux"):
                    build_launch_plan(
                        model=model,
                        hardware=cpu_only_hw,
                        binary=win_binary,
                        policy=linux_only,
                        context=4096,
                    )

    def test_kv_type_head_dim_compatibility_guards_against_ggml_assert(self) -> None:
        # Qwen2.5-0.5B has head_dim=64 -> turbo4_0 / turbo3_tcq (block 128) must fail cleanly
        qwen05 = ModelInfo(
            requested_path=Path("/qwen05.gguf"),
            shards=(Path("/qwen05.gguf"),),
            total_bytes=1 * GIB,
            metadata={
                "general.architecture": "qwen2",
                "qwen2.block_count": 24,
                "qwen2.embedding_length": 896,
                "qwen2.attention.head_count": 14,
            },
        )
        hw = hardware(ram_available=16)
        for bad_kv in ("turbo4_0", "turbo3_tcq", "bc5_tmu"):
            with self.subTest(kv=bad_kv), self.assertRaisesRegex(ESEError, "head_dim divisible by 128"):
                build_launch_plan(model=qwen05, hardware=hw, binary=Path("/server"), kv_type=bad_kv, context=2048)
        ok_plan = build_launch_plan(model=qwen05, hardware=hw, binary=Path("/server"), kv_type="auto", context=2048)
        self.assertEqual(ok_plan.arguments[ok_plan.arguments.index("-ctk") + 1], "q8_0")

        # TinyMoE with head_dim=48 (not divisible by 32) -> auto must fall back to f16
        tiny_moe = ModelInfo(
            requested_path=Path("/tinymoe.gguf"),
            shards=(Path("/tinymoe.gguf"),),
            total_bytes=200 * 1024 * 1024,
            metadata={
                "general.architecture": "llama",
                "llama.block_count": 10,
                "llama.embedding_length": 384,
                "llama.attention.head_count": 8,
                "llama.expert_count": 8,
            },
        )
        tiny_plan = build_launch_plan(model=tiny_moe, hardware=hw, binary=Path("/server"), policy="hybrid", kv_type="auto", context=1024)
        self.assertEqual(tiny_plan.arguments[tiny_plan.arguments.index("-ctk") + 1], "f16")

    def test_doctor_text_output_is_cp437_safe_with_gpus_and_windows_shell_command_quotes_spaces(self) -> None:
        buf = StringIO()
        gpu_hw = hardware(8, ram_available=16)
        with (
            mock.patch("tools.ese._resolve_binary", return_value=Path("/server")),
            mock.patch("tools.ese._server_supports_cuda", return_value=True),
            mock.patch("tools.ese.detect_hardware", return_value=gpu_hw),
            redirect_stdout(buf),
        ):
            rc = _doctor(as_json=False)
        self.assertEqual(rc, 0)
        output = buf.getvalue()
        self.assertIn("GPU 0", output)
        # Must encode cleanly in default Windows OEM console codepage cp437 and cp1252.
        output.encode("cp437")
        output.encode("cp1252")

        win_model = dense_model(size=1 * GIB)
        win_binary = Path(r"C:\Program Files\ESE Studio\llama-server.exe")
        win_hw = hardware(ram_available=16)
        with mock.patch("tools.ese.os.name", "nt"):
            plan = build_launch_plan(
                model=win_model,
                hardware=win_hw,
                binary=win_binary,
                context=2048,
            )
            cmd_line = plan.shell_command()
            self.assertIn('"C:\\Program Files\\ESE Studio\\llama-server.exe"', cmd_line)
            self.assertNotIn("'C:\\Program Files", cmd_line)

    def test_ese_cmd_prefers_bundled_ese_exe_before_python_lookup(self) -> None:
        cmd_script = (Path(__file__).resolve().parents[1] / "ese.cmd").read_text(encoding="utf-8")
        self.assertIn('if exist "%~dp0ese.exe"', cmd_script)
        self.assertLess(cmd_script.index("ese.exe"), cmd_script.index("py.exe"))

    def test_deduplicate_vulkan_visible_devices_excludes_cuda_nvidia_gpus(self) -> None:
        vk_devs = [
            {"index": 0, "name": "NVIDIA GeForce RTX 4060", "vendor": "nvidia", "device_type": "discrete"},
            {"index": 1, "name": "AMD Radeon 780M Graphics", "vendor": "amd", "device_type": "integrated"},
            {"index": 2, "name": "llvmpipe", "vendor": "other", "device_type": "cpu"},
        ]
        self.assertEqual(
            deduplicate_vulkan_visible_devices(vk_devs, cuda_active=True, cuda_gpu_names=("NVIDIA GeForce RTX 4060",)),
            "1",
        )
        self.assertIsNone(deduplicate_vulkan_visible_devices(vk_devs, cuda_active=False))
        self.assertEqual(
            deduplicate_vulkan_visible_devices([vk_devs[0]], cuda_active=True),
            "",
        )

    def test_packaged_vulkan_fallback_selected_before_cpu_on_non_cuda_vulkan_hosts(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "build"
            cuda = root / "bin" / "llama-server.exe"
            vulkan = root / "vulkan" / "bin" / "llama-server.exe"
            cpu = root / "cpu" / "bin" / "llama-server.exe"
            for path, payload in (
                (cuda, {"cuda": True, "min_driver_cuda_version": 12000, "min_compute_capability": [7, 5]}),
                (vulkan, {"cuda": False, "vulkan": True}),
                (cpu, {"cuda": False}),
            ):
                path.parent.mkdir(parents=True)
                path.touch()
                path.with_name("ese-runtime.json").write_text(json.dumps(payload))

            maxwell_vk = (
                GPUInfo(
                    index=0,
                    name="NVIDIA GeForce GPU",
                    total_bytes=1 * GIB,
                    free_bytes=900 * MIB,
                    backend="vulkan",
                    device_type="discrete",
                    vendor="nvidia",
                    bc5_tmu_capable=True,
                ),
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                with (
                    mock.patch("tools.ese.cuda_device_uuids", return_value=("GPU-maxwell",)),
                    mock.patch("tools.ese.cuda_driver_and_compute_capabilities", return_value=(11040, ((5, 0),))),
                    mock.patch("tools.ese.detect_vulkan_gpus", return_value=maxwell_vk),
                ):
                    self.assertEqual(_select_packaged_windows_binary(cuda, root), vulkan.resolve())

                with (
                    mock.patch("tools.ese.cuda_device_uuids", return_value=()),
                    mock.patch("tools.ese.detect_vulkan_gpus", return_value=()),
                ):
                    self.assertEqual(_select_packaged_windows_binary(cuda, root), cpu.resolve())

                with mock.patch.dict(os.environ, {"ESE_SERVER_BACKEND": "vulkan"}):
                    self.assertEqual(_select_packaged_windows_binary(cuda, root), vulkan.resolve())

                vulkan.with_name("ese-runtime.json").write_text(json.dumps({"cuda": True, "vulkan": True}))
                with self.assertRaisesRegex(ESEError, "Vulkan runtime marker"):
                    _select_packaged_windows_binary(cuda, root)

    def test_dual_gpu_planner_zero_split_guardrail_and_modern_igpu_proportional_split(self) -> None:
        model = dense_model(size=10 * GIB)
        legacy_dgpu = GPUInfo(
            index=0, name="NVIDIA GeForce GPU", total_bytes=1 * GIB, free_bytes=950 * MIB,
            backend="vulkan", device_type="discrete", vendor="nvidia",
            max_storage_buffer_range=2 * GIB, bc5_tmu_capable=True, estimated_bandwidth_gbps=28.0,
            vulkan_index=0,
        )
        legacy_igpu = GPUInfo(
            index=1, name="Intel(R) HD Graphics 520", total_bytes=7 * GIB, free_bytes=6 * GIB,
            backend="vulkan", device_type="integrated", vendor="intel",
            max_storage_buffer_range=128 * MIB, bc5_tmu_capable=True, estimated_bandwidth_gbps=12.0,
            vulkan_index=1,
        )
        legacy_plan = plan_dual_gpu_placement((legacy_dgpu, legacy_igpu), model, dual_gpu=True)
        self.assertFalse(legacy_plan["active"])
        self.assertEqual(legacy_plan["device_arg"], "Vulkan0")
        self.assertIsNone(legacy_plan["tensor_split"])
        self.assertIn("zero-split guardrail", legacy_plan["reason"])
        self.assertTrue(legacy_plan["prefer_bc5_tmu"])

        modern_dgpu = GPUInfo(
            index=0, name="NVIDIA GeForce RTX 4060 Laptop GPU", total_bytes=8 * GIB, free_bytes=7 * GIB,
            backend="cuda", device_type="discrete", vendor="nvidia",
            bc5_tmu_capable=True, estimated_bandwidth_gbps=256.0,
        )
        modern_igpu = GPUInfo(
            index=0, name="AMD Radeon 780M Graphics", total_bytes=12 * GIB, free_bytes=10 * GIB,
            backend="vulkan", device_type="integrated", vendor="amd",
            max_storage_buffer_range=2 * GIB, bc5_tmu_capable=True, estimated_bandwidth_gbps=64.0,
            vulkan_index=1,
        )
        hw_dual = HardwareInfo(
            host=HostMemory(32 * GIB, 24 * GIB),
            gpus=(modern_dgpu, modern_igpu),
            logical_cpus=16,
        )
        plan = build_launch_plan(
            model=model,
            hardware=hw_dual,
            binary=Path("/opt/ese/build/bin/llama-server"),
            policy="resident",
            context=8192,
            dual_gpu=True,
        )
        self.assertIn("-dev", plan.arguments)
        self.assertEqual(plan.arguments[plan.arguments.index("-dev") + 1], "CUDA0,Vulkan0")
        self.assertIn("--tensor-split", plan.arguments)
        split_parts = [int(x) for x in plan.arguments[plan.arguments.index("--tensor-split") + 1].split(",")]
        self.assertEqual(sum(split_parts), 100)
        self.assertGreater(split_parts[0], split_parts[1])
        self.assertIn("output\\.weight=CUDA0", plan.arguments)
        self.assertEqual(plan.environment.get("GGML_VK_VISIBLE_DEVICES"), "1")
        self.assertIn("hybrid dGPU+iGPU split", plan.dual_gpu_selection)


if __name__ == "__main__":
    unittest.main()
