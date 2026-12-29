from __future__ import annotations

import json
import os
import tempfile
import unittest
import argparse
import io
from pathlib import Path
from unittest import mock

from tools.hardware_profile import (
    HardwareProfileError,
    build_hardware_profile,
    collect_hardware_identity,
    hardware_fingerprint,
    load_hardware_profile,
    planner_profile_reasons,
    save_hardware_profile,
    stale_profile_reasons,
)
from tools.ese import _calibrate, _hardware_profile_status
from tools import hardware_profile as profile_module


def identity() -> dict[str, object]:
    return {
        "os": {"system": "Linux", "release": "test"},
        "cpu": {
            "architecture": "x86_64",
            "model": "Test CPU",
            "logical_cores": 16,
            "physical_cores": 8,
            "sockets": 1,
            "numa_nodes": 1,
        },
        "gpus": [
            {
                "index": 0,
                "uuid": "GPU-test",
                "name": "Test GPU",
                "pci_bus_id": "0000:01:00.0",
                "compute_capability": "8.6",
                "driver_version": "999.1",
                "total_memory_mib": 8192,
            }
        ],
        "nvidia_topology": "GPU0 CPU Affinity 0-7 NUMA 0",
    }


def complete_planner_profile() -> dict[str, object]:
    format_fields = {
        "ggml_type_id": 16,
        "input_width": 4096,
        "expert_width": 2048,
        "bytes_per_expert_component": 2162688,
    }
    return build_hardware_profile(
        identity(),
        {
            "cpu_moe": {
                "status": "measured",
                "model_profiles": [{
                    **format_fields,
                    "correctness": "single-thread-and-dequantized-scalar-reference",
                    "independent_reference_nrmse": 0.004,
                    "sample_count": 21,
                    "relative_standard_error": 0.02,
                    "confidence": 0.92,
                }],
            },
            "expert_cache_upload": {
                "status": "measured",
                "lease_upload_profiles": [{
                    "backend": "CUDA0",
                    "storage_backend": "pread",
                    "distribution": "warm-steady-state",
                    **format_fields,
                    "sample_count": 21,
                    "relative_standard_error": 0.02,
                    "confidence": 0.92,
                }],
            },
            "cpu_cache_contention": {
                "status": "measured",
                "upload_path": "pread_to_bounded_ram_lease_to_async_upload",
                "distribution": "warm-steady-state",
                "devices": [{
                    "backend": "CUDA0",
                    "profiles": [{
                        **format_fields,
                        "cpu_ns_per_expert_component": 120000.0,
                        "upload_ns_per_expert_component": 90000.0,
                        "cpu_sample_count": 21,
                        "cpu_relative_standard_error": 0.02,
                        "cpu_confidence": 0.92,
                        "upload_sample_count": 21,
                        "upload_relative_standard_error": 0.02,
                        "upload_confidence": 0.92,
                    }],
                }],
            },
        },
        benchmark_source={
            "planner_ready": True,
            "calibration_level": "planner",
            "model_usage": [
                "expert_payload_cpu_moe",
                "bounded_ram_lease_upload",
                "bounded_ram_lease_contention",
                "per_device_contention",
            ],
        },
    )


class HardwareProfileTests(unittest.TestCase):
    def test_cuda_visible_device_order_invalidates_calibration(self) -> None:
        original = {**identity(), "cuda_devices": ("GPU-a", "GPU-b")}
        profile = build_hardware_profile(original, {"host_memory": {"copy_gbps": 42}}, benchmark_source={})
        # Match identities before and after their JSON round trip.
        persisted = json.loads(json.dumps(profile))
        self.assertEqual(stale_profile_reasons(persisted, original), [])
        for visible in [("GPU-b", "GPU-a"), ("GPU-a",), (), None]:
            changed = {**original, "cuda_devices": visible}
            self.assertIn("CUDA-visible devices or device order changed", stale_profile_reasons(persisted, changed))

    def test_cuda_discovery_uses_driver_ordinals_and_uuid_v2(self) -> None:
        import ctypes
        import uuid
        driver = mock.Mock()
        driver.cuInit.return_value = 0
        driver.cuDeviceGetCount.side_effect = lambda count: (setattr(count._obj, "value", 2), 0)[1]
        driver.cuDeviceGet.side_effect = lambda device, ordinal: (setattr(device._obj, "value", ordinal + 10), 0)[1]
        expected = ["11111111-2222-3333-4444-555555555555", "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"]
        def get_uuid(raw, device):
            data = uuid.UUID(expected[device.value - 10]).bytes
            ctypes.memmove(raw, data, 16)
            return 0
        driver.cuDeviceGetUuid_v2.side_effect = get_uuid
        with mock.patch("tools.hardware_profile.ctypes.CDLL", return_value=driver):
            self.assertEqual(profile_module.cuda_device_uuids(), tuple("GPU-" + value for value in expected))
        driver.cuDeviceGetUuid.assert_not_called()
        self.assertEqual([call.args[1] for call in driver.cuDeviceGet.call_args_list], [0, 1])

    def test_cuda_discovery_distinguishes_no_devices_from_failure(self) -> None:
        for status, expected in [(100, ()), (3, None)]:
            driver = mock.Mock()
            driver.cuInit.return_value = status
            with self.subTest(status=status), mock.patch("tools.hardware_profile.ctypes.CDLL", return_value=driver):
                self.assertEqual(profile_module.cuda_device_uuids(), expected)
                driver.cuDeviceGetCount.assert_not_called()
        with mock.patch("tools.hardware_profile.ctypes.CDLL", side_effect=OSError("no driver")):
            self.assertIsNone(profile_module.cuda_device_uuids())

    def test_cuda_discovery_uses_windows_driver_loader(self) -> None:
        driver = mock.Mock()
        driver.cuInit.return_value = 100
        with (
            mock.patch("tools.hardware_profile.os.name", "nt"),
            mock.patch("tools.hardware_profile.ctypes.WinDLL", return_value=driver, create=True) as load,
            mock.patch("tools.hardware_profile.ctypes.CDLL") as linux_load,
        ):
            self.assertEqual(profile_module.cuda_device_uuids(), ())
            load.assert_called_once_with("nvcuda.dll")
            linux_load.assert_not_called()

    def test_cuda_discovery_rejects_partial_or_duplicate_results(self) -> None:
        for failed_phase in ["count", "device", "uuid", "duplicate"]:
            driver = mock.Mock()
            driver.cuInit.return_value = 0
            driver.cuDeviceGetCount.side_effect = lambda count: (setattr(count._obj, "value", 2), 0)[1]
            driver.cuDeviceGet.side_effect = lambda device, ordinal: (setattr(device._obj, "value", ordinal), 0)[1]
            driver.cuDeviceGetUuid_v2.return_value = 0
            if failed_phase == "count":
                driver.cuDeviceGetCount.side_effect = None
                driver.cuDeviceGetCount.return_value = 3
            elif failed_phase == "device":
                driver.cuDeviceGet.side_effect = None
                driver.cuDeviceGet.return_value = 3
            elif failed_phase == "uuid":
                driver.cuDeviceGetUuid_v2.return_value = 3
            with self.subTest(phase=failed_phase), mock.patch("tools.hardware_profile.ctypes.CDLL", return_value=driver):
                self.assertIsNone(profile_module.cuda_device_uuids())

    def test_cuda_driver_and_compute_capabilities_reads_version_and_sm_arch(self) -> None:
        driver = mock.Mock()
        driver.cuInit.return_value = 0
        driver.cuDriverGetVersion.side_effect = lambda ver: (setattr(ver._obj, "value", 11040), 0)[1]
        driver.cuDeviceGetCount.side_effect = lambda count: (setattr(count._obj, "value", 1), 0)[1]
        driver.cuDeviceGet.side_effect = lambda dev, idx: (setattr(dev._obj, "value", idx), 0)[1]

        def get_attr(out, attr, _dev):
            if attr == profile_module.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:
                out._obj.value = 5
            elif attr == profile_module.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR:
                out._obj.value = 0
            return 0

        driver.cuDeviceGetAttribute.side_effect = get_attr
        with (
            mock.patch("tools.hardware_profile.os.name", "nt"),
            mock.patch("tools.hardware_profile.ctypes.WinDLL", return_value=driver, create=True),
        ):
            self.assertEqual(
                profile_module.cuda_driver_and_compute_capabilities(),
                (11040, ((5, 0),)),
            )

    def test_identity_is_stable_and_ignores_volatile_free_memory(self) -> None:
        first = identity()
        second = json.loads(json.dumps(first))
        self.assertEqual(hardware_fingerprint(first), hardware_fingerprint(second))

    def test_profile_round_trip_is_atomic_and_private(self) -> None:
        profile = build_hardware_profile(
            identity(),
            {"host_memory": {"copy_gbps": 42.0}},
            benchmark_source={"binary": "ese-hardware-bench", "build": "test"},
        )
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "nested" / "hardware-profile.json"
            self.assertEqual(save_hardware_profile(profile, target), target)
            self.assertEqual(load_hardware_profile(target), profile)
            self.assertEqual(os.stat(target).st_mode & 0o777, 0o600)

    def test_tampering_is_rejected(self) -> None:
        profile = build_hardware_profile(
            identity(), {"host_memory": {"copy_gbps": 42.0}}, benchmark_source={}
        )
        profile["hardware"]["cpu"]["model"] = "Changed"
        with self.assertRaises(HardwareProfileError):
            save_hardware_profile(profile, Path("unused"))

    def test_stale_reasons_name_changed_components(self) -> None:
        profile = build_hardware_profile(
            identity(), {"host_memory": {"copy_gbps": 42.0}}, benchmark_source={}
        )
        changed = json.loads(json.dumps(identity()))
        changed["gpus"][0]["driver_version"] = "1000.0"
        changed["cpu"]["numa_nodes"] = 2
        reasons = stale_profile_reasons(profile, changed)
        self.assertIn("CPU or NUMA topology changed", reasons)
        self.assertIn("GPU, driver, PCIe identity, or device order changed", reasons)

    def test_collect_identity_normalizes_nvidia_output(self) -> None:
        def capture(command: tuple[str, ...]) -> str | None:
            if command[:2] == ("lscpu", "--json"):
                return json.dumps(
                    {
                        "lscpu": [
                            {"field": "Architecture:", "data": "x86_64"},
                            {"field": "CPU(s):", "data": "16"},
                            {"field": "Core(s) per socket:", "data": "8"},
                            {"field": "Socket(s):", "data": "1"},
                            {"field": "NUMA node(s):", "data": "1"},
                        ]
                    }
                )
            if command[0] == "nvidia-smi" and command[1].startswith("--query-gpu="):
                return "0, GPU-b, Card, 0000:02:00.0, 8.6, 999.1, 8192"
            if command == ("nvidia-smi", "topo", "-m"):
                return "GPU0    X    PHB\nGPU0 CPU Affinity 0-7 NUMA 0"
            return None

        with (
            mock.patch("tools.hardware_profile._linux_cpu_model", return_value="Test CPU"),
            mock.patch("tools.hardware_profile.cuda_device_uuids", return_value=("GPU-b",)),
        ):
            detected = collect_hardware_identity(capture)
        self.assertEqual(detected["cpu"]["physical_cores"], 8)
        self.assertEqual(detected["gpus"][0]["index"], 0)
        self.assertEqual(detected["gpus"][0]["uuid"], "GPU-b")
        self.assertEqual(detected["cuda_devices"], ("GPU-b",))
        self.assertEqual(detected["nvidia_topology"], "GPU0 X PHB\nGPU0 CPU Affinity 0-7 NUMA 0")

    def test_calibrate_wraps_native_measurements_with_current_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            benchmark = root / "ese-hardware-bench"
            benchmark.write_text("placeholder", encoding="utf-8")
            target = root / "profile.json"
            args = argparse.Namespace(
                benchmark=str(benchmark),
                iterations=7,
                bytes=256 * 1024**2,
                model=None,
                output=target,
                json=True,
            )
            completed = subprocess_result = mock.Mock(
                returncode=0,
                stdout=json.dumps(
                    {
                        "benchmark_source": {"build": "test"},
                        "measurements": {"host_memory": {"copy_gbps": 42.0}},
                    }
                ),
                stderr="",
            )
            with (
                mock.patch("tools.ese.subprocess.run", return_value=completed),
                mock.patch("tools.ese.collect_hardware_identity", return_value=identity()),
                mock.patch("sys.stdout", new_callable=io.StringIO),
            ):
                self.assertEqual(_calibrate(args), 0)
            saved = load_hardware_profile(target)
            self.assertEqual(saved["measurements"]["host_memory"]["copy_gbps"], 42.0)
            self.assertEqual(saved["benchmark_source"]["build"], "test")
            self.assertIn("--threads", saved["benchmark_source"]["command"])
            self.assertIn("8", saved["benchmark_source"]["command"])
            self.assertIs(subprocess_result, completed)

    def test_profile_status_returns_two_when_topology_is_stale(self) -> None:
        profile = build_hardware_profile(
            identity(), {"host_memory": {"copy_gbps": 42.0}}, benchmark_source={}
        )
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "profile.json"
            save_hardware_profile(profile, target)
            changed = json.loads(json.dumps(identity()))
            changed["gpus"][0]["uuid"] = "GPU-replaced"
            args = argparse.Namespace(profile=target, json=True)
            with (
                mock.patch("tools.ese.collect_hardware_identity", return_value=changed),
                mock.patch("sys.stdout", new_callable=io.StringIO),
            ):
                self.assertEqual(_hardware_profile_status(args), 2)

    def test_baseline_profile_is_rejected_by_planner_gate(self) -> None:
        profile = build_hardware_profile(
            identity(),
            {
                "cpu_moe": {"status": "measured"},
                "expert_cache_upload": {"status": "measured"},
                "cpu_cache_contention": {"status": "measured"},
            },
            benchmark_source={"planner_ready": False},
        )
        self.assertEqual(
            planner_profile_reasons(profile, identity()),
            ["calibration is baseline-only and not approved for planner decisions"],
        )

    def test_planner_ready_flag_cannot_bypass_completeness_gate(self) -> None:
        profile = build_hardware_profile(
            identity(),
            {
                "cpu_moe": {"status": "measured"},
                "expert_cache_upload": {"status": "measured"},
                "cpu_cache_contention": {"status": "measured"},
            },
            benchmark_source={"planner_ready": True},
        )
        reasons = planner_profile_reasons(profile, identity())
        self.assertIn("planner profile has no model-backed CPU expert measurements", reasons)
        self.assertIn("planner profile has no per-device contention measurements", reasons)

    def test_complete_production_matrix_passes_planner_gate(self) -> None:
        self.assertEqual(planner_profile_reasons(complete_planner_profile(), identity()), [])

    def test_planner_gate_rejects_missing_lease_matrix(self) -> None:
        profile = complete_planner_profile()
        profile["measurements"]["expert_cache_upload"]["lease_upload_profiles"] = []
        self.assertIn(
            "planner profile has no exact leased-upload measurements",
            planner_profile_reasons(profile, identity()),
        )

    def test_planner_gate_rejects_low_confidence_contention(self) -> None:
        profile = complete_planner_profile()
        profile["measurements"]["cpu_cache_contention"]["devices"][0]["profiles"][0]["cpu_confidence"] = 0.79
        self.assertIn(
            "planner confidence is below 0.80 for CUDA0",
            planner_profile_reasons(profile, identity()),
        )

    def test_gpu_identity_falls_back_when_legacy_driver_rejects_compute_cap(self) -> None:
        def fake_capture(command):
            cmd_str = " ".join(command)
            if "compute_cap" in cmd_str:
                # Simulates NVIDIA Driver 472.12 failing with exit != 0 on compute_cap field.
                return None
            if "driver_version,memory.total" in cmd_str:
                return "0, GPU-00000000-0000-0000-0000-000000000001, NVIDIA GeForce GPU, 00000000:01:00.0, 472.12, 1024"
            return None

        with (
            mock.patch("tools.hardware_profile.cuda_device_uuids", return_value=("GPU-00000000-0000-0000-0000-000000000001",)),
            mock.patch("tools.hardware_profile.cuda_driver_and_compute_capabilities", return_value=(11040, ((5, 0),))),
        ):
            ident = collect_hardware_identity(capture=fake_capture)
        self.assertEqual(len(ident["gpus"]), 1)
        gpu = ident["gpus"][0]
        self.assertEqual(gpu["name"], "NVIDIA GeForce GPU")
        self.assertEqual(gpu["driver_version"], "472.12")
        self.assertEqual(gpu["compute_capability"], "5.0")
        self.assertEqual(gpu["total_memory_mib"], 1024)


if __name__ == "__main__":
    unittest.main()
