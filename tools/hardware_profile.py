"""Versioned, topology-bound hardware calibration profiles for ESE."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

SCHEMA_VERSION = 1
PROFILE_FILENAME = "hardware-profile.json"


class HardwareProfileError(RuntimeError):
    """A profile is malformed, unsafe to reuse, or cannot be persisted."""


def default_profile_path() -> Path:
    cache = os.environ.get("XDG_CACHE_HOME")
    root = Path(cache) if cache else Path.home() / ".cache"
    return root / "ese" / PROFILE_FILENAME


def _resolve_windows_nvidia_smi() -> str | None:
    if os.name != "nt":
        return None
    system_root = Path(os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows")
    program_files = Path(os.environ.get("ProgramFiles") or r"C:\Program Files")
    for candidate in (
        system_root / "System32" / "nvidia-smi.exe",
        program_files / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def _capture(command: Sequence[str]) -> str | None:
    argv = list(command)
    if argv and argv[0] == "nvidia-smi" and not shutil.which("nvidia-smi"):
        resolved = _resolve_windows_nvidia_smi()
        if resolved:
            argv[0] = resolved
    kwargs: dict[str, Any] = {
        "check": False,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.DEVNULL,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": 10,
    }
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if creationflags:
            kwargs["creationflags"] = creationflags
    try:
        completed = subprocess.run(argv, **kwargs)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def _linux_cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _positive_int(value: object, default: int = 0) -> int:
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _nonnegative_int(value: object, default: int = -1) -> int:
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else default


def _cpu_topology(capture: Callable[[Sequence[str]], str | None]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "architecture": platform.machine(),
        "model": _linux_cpu_model(),
        "logical_cores": os.cpu_count() or 1,
        "physical_cores": 0,
        "sockets": 0,
        "numa_nodes": 0,
    }
    raw = capture(("lscpu", "--json"))
    if not raw:
        return result
    try:
        fields = {
            str(item.get("field", "")).rstrip(":").strip(): item.get("data")
            for item in json.loads(raw).get("lscpu", [])
        }
    except (AttributeError, json.JSONDecodeError, TypeError):
        return result
    result["architecture"] = str(fields.get("Architecture") or result["architecture"])
    result["model"] = str(fields.get("Model name") or result["model"])
    result["logical_cores"] = _positive_int(fields.get("CPU(s)"), result["logical_cores"])
    cores_per_socket = _positive_int(fields.get("Core(s) per socket"))
    sockets = _positive_int(fields.get("Socket(s)"))
    result["sockets"] = sockets
    result["physical_cores"] = cores_per_socket * sockets
    result["numa_nodes"] = _positive_int(fields.get("NUMA node(s)"))
    return result


def _gpu_identity(capture: Callable[[Sequence[str]], str | None]) -> list[dict[str, Any]]:
    query = "index,uuid,name,pci.bus_id,compute_cap,driver_version,memory.total"
    raw = capture(("nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"))
    if raw:
        devices: list[dict[str, Any]] = []
        for line in raw.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 7:
                continue
            devices.append(
                {
                    "index": _nonnegative_int(parts[0]),
                    "uuid": parts[1],
                    "name": parts[2],
                    "pci_bus_id": parts[3].lower(),
                    "compute_capability": parts[4],
                    "driver_version": parts[5],
                    "total_memory_mib": _positive_int(parts[6]),
                }
            )
        return sorted(devices, key=lambda device: (device["uuid"], device["pci_bus_id"]))

    # Pre-R495 NVIDIA drivers (e.g. R470/472 on Maxwell/Kepler) do not support
    # the `compute_cap` query field in nvidia-smi; fall back to the 6-field query
    # and enrich compute_capability from the CUDA Driver API when available.
    legacy_query = "index,uuid,name,pci.bus_id,driver_version,memory.total"
    raw_legacy = capture(("nvidia-smi", f"--query-gpu={legacy_query}", "--format=csv,noheader,nounits"))
    if not raw_legacy:
        return []
    driver_caps: tuple[tuple[int, int], ...] = ()
    driver_info = cuda_driver_and_compute_capabilities()
    if driver_info is not None:
        driver_caps = driver_info[1]
    devices = []
    for line in raw_legacy.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 6:
            continue
        idx = _nonnegative_int(parts[0])
        cc_str = ""
        if 0 <= idx < len(driver_caps):
            cc_str = f"{driver_caps[idx][0]}.{driver_caps[idx][1]}"
        devices.append(
            {
                "index": idx,
                "uuid": parts[1],
                "name": parts[2],
                "pci_bus_id": parts[3].lower(),
                "compute_capability": cc_str,
                "driver_version": parts[4],
                "total_memory_mib": _positive_int(parts[5]),
            }
        )
    return sorted(devices, key=lambda device: (device["uuid"], device["pci_bus_id"]))


def cuda_device_uuids() -> tuple[str, ...] | None:
    """Return UUIDs in CUDA-visible ordinal order, without creating contexts.

    None means discovery failed; an empty tuple means CUDA exposes no devices.
    Let the driver interpret CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER,
    including numeric indices, UUID prefixes, and invalid-index truncation.
    """
    try:
        driver = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        init = driver.cuInit
        init.argtypes = [ctypes.c_uint]
        init.restype = ctypes.c_int
        status = init(0)
        if status == 100:  # CUDA_ERROR_NO_DEVICE
            return ()
        if status != 0:
            return None
        get_count = driver.cuDeviceGetCount
        get_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
        get_count.restype = ctypes.c_int
        get_device = driver.cuDeviceGet
        get_device.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        get_device.restype = ctypes.c_int
        get_uuid = getattr(driver, "cuDeviceGetUuid_v2", None) or driver.cuDeviceGetUuid
        get_uuid.argtypes = [ctypes.c_void_p, ctypes.c_int]
        get_uuid.restype = ctypes.c_int
        count = ctypes.c_int()
        if get_count(ctypes.byref(count)) != 0 or count.value < 0:
            return None
        result: list[str] = []
        for ordinal in range(count.value):
            device = ctypes.c_int()
            raw = (ctypes.c_ubyte * 16)()
            if get_device(ctypes.byref(device), ordinal) != 0 or get_uuid(ctypes.byref(raw), device) != 0:
                return None
            result.append("GPU-" + str(uuid.UUID(bytes=bytes(raw))))
        if len(set(result)) != len(result):
            return None
        return tuple(result)
    except (OSError, AttributeError):
        return None


CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76


def cuda_driver_and_compute_capabilities() -> tuple[int, tuple[tuple[int, int], ...]] | None:
    """Return ``(driver_cuda_version, ((major, minor), ...))`` via the CUDA Driver API.

    Queries ``nvcuda.dll`` (Windows) or ``libcuda.so.1`` (Linux) without creating
    a CUDA context. Returns ``None`` if the driver library cannot be loaded or queried.
    """
    try:
        driver = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        init = driver.cuInit
        init.argtypes = [ctypes.c_uint]
        init.restype = ctypes.c_int
        status = init(0)
        if status == 100:  # CUDA_ERROR_NO_DEVICE
            return (0, ())
        if status != 0:
            return None

        get_version = driver.cuDriverGetVersion
        get_version.argtypes = [ctypes.POINTER(ctypes.c_int)]
        get_version.restype = ctypes.c_int
        driver_version = ctypes.c_int(0)
        if get_version(ctypes.byref(driver_version)) != 0:
            return None

        get_count = driver.cuDeviceGetCount
        get_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
        get_count.restype = ctypes.c_int
        get_device = driver.cuDeviceGet
        get_device.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        get_device.restype = ctypes.c_int
        get_attr = driver.cuDeviceGetAttribute
        get_attr.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        get_attr.restype = ctypes.c_int

        count = ctypes.c_int(0)
        if get_count(ctypes.byref(count)) != 0 or count.value < 0:
            return None
        capabilities: list[tuple[int, int]] = []
        for ordinal in range(count.value):
            device = ctypes.c_int()
            major = ctypes.c_int()
            minor = ctypes.c_int()
            if (
                get_device(ctypes.byref(device), ordinal) != 0
                or get_attr(
                    ctypes.byref(major),
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    device,
                )
                != 0
                or get_attr(
                    ctypes.byref(minor),
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    device,
                )
                != 0
            ):
                return None
            capabilities.append((int(major.value), int(minor.value)))
        return (int(driver_version.value), tuple(capabilities))
    except (OSError, AttributeError):
        return None


_VK_VENDOR_NAMES: dict[int, str] = {
    0x10DE: "nvidia",
    0x8086: "intel",
    0x1002: "amd",
    0x1022: "amd",
    0x5143: "qualcomm",
    0x106B: "apple",
    0x13B5: "arm",
    0x1414: "microsoft",
}

_VK_DEVICE_TYPES: dict[int, str] = {
    0: "other",
    1: "integrated",
    2: "discrete",
    3: "virtual",
    4: "cpu",
}


def _estimate_vulkan_bandwidth_gbps(
    *,
    name: str,
    device_type: str,
    vram_bytes: int,
    max_storage_buffer_range: int,
) -> float:
    lower = name.lower()
    if device_type == "discrete":
        if vram_bytes <= 2 * 1024**3:
            return 28.0
        if vram_bytes <= 4 * 1024**3:
            return 96.0
        return 220.0
    if device_type == "integrated":
        if 0 < max_storage_buffer_range < 256 * 1024**2:
            return 12.0
        if any(
            token in lower
            for token in (
                "hd graphics 4",
                "hd graphics 5",
                "hd graphics 6",
                "uhd graphics 6",
                "iris graphics 5",
                "iris plus graphics 6",
            )
        ):
            return 16.0
        if any(token in lower for token in ("780m", "890m", "8060s", "arc", "iris xe", "apple")):
            return 64.0
        return 36.0
    return 10.0


def vulkan_devices() -> tuple[dict[str, Any], ...]:
    """Enumerate Vulkan physical devices without creating logical devices or allocating VRAM.

    Respects ``GGML_VK_VISIBLE_DEVICES`` (empty string hides all Vulkan devices).
    Returns an empty tuple when no Vulkan loader or compatible physical device is present.
    """
    visible_env = os.environ.get("GGML_VK_VISIBLE_DEVICES")
    allowed_indices: list[int] | None = None
    if visible_env is not None:
        stripped = visible_env.strip()
        if not stripped:
            return ()
        parsed: list[int] = []
        for token in stripped.split(","):
            token = token.strip()
            if not token:
                continue
            try:
                parsed.append(int(token))
            except ValueError:
                return ()
        if not parsed:
            return ()
        allowed_indices = parsed

    if ctypes.sizeof(ctypes.c_void_p) != 8:
        return ()

    try:
        vk = ctypes.WinDLL("vulkan-1.dll") if os.name == "nt" else ctypes.CDLL("libvulkan.so.1")
    except OSError:
        return ()

    try:
        vk_create_instance = vk.vkCreateInstance
        vk_create_instance.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        vk_create_instance.restype = ctypes.c_int32

        vk_destroy_instance = vk.vkDestroyInstance
        vk_destroy_instance.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        vk_destroy_instance.restype = None

        vk_enum_phys = vk.vkEnumeratePhysicalDevices
        vk_enum_phys.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
        vk_enum_phys.restype = ctypes.c_int32

        vk_get_props = vk.vkGetPhysicalDeviceProperties
        vk_get_props.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        vk_get_props.restype = None

        vk_get_mem = vk.vkGetPhysicalDeviceMemoryProperties
        vk_get_mem.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        vk_get_mem.restype = None

        vk_get_feats = vk.vkGetPhysicalDeviceFeatures
        vk_get_feats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        vk_get_feats.restype = None
    except AttributeError:
        return ()

    class _VkApplicationInfo(ctypes.Structure):
        _fields_ = [
            ("sType", ctypes.c_uint32),
            ("_pad0", ctypes.c_uint32),
            ("pNext", ctypes.c_void_p),
            ("pApplicationName", ctypes.c_char_p),
            ("applicationVersion", ctypes.c_uint32),
            ("_pad1", ctypes.c_uint32),
            ("pEngineName", ctypes.c_char_p),
            ("engineVersion", ctypes.c_uint32),
            ("apiVersion", ctypes.c_uint32),
        ]

    class _VkInstanceCreateInfo(ctypes.Structure):
        _fields_ = [
            ("sType", ctypes.c_uint32),
            ("_pad0", ctypes.c_uint32),
            ("pNext", ctypes.c_void_p),
            ("flags", ctypes.c_uint32),
            ("_pad1", ctypes.c_uint32),
            ("pApplicationInfo", ctypes.c_void_p),
            ("enabledLayerCount", ctypes.c_uint32),
            ("_pad2", ctypes.c_uint32),
            ("ppEnabledLayerNames", ctypes.c_void_p),
            ("enabledExtensionCount", ctypes.c_uint32),
            ("_pad3", ctypes.c_uint32),
            ("ppEnabledExtensionNames", ctypes.c_void_p),
        ]

    app_info = _VkApplicationInfo()
    app_info.sType = 0  # VK_STRUCTURE_TYPE_APPLICATION_INFO
    app_info.pApplicationName = b"ese-probe"
    app_info.pEngineName = b"ese"
    app_info.apiVersion = (1 << 22) | (2 << 12)  # Vulkan 1.2

    ci = _VkInstanceCreateInfo()
    ci.sType = 1  # VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
    ci.pApplicationInfo = ctypes.addressof(app_info)

    instance = ctypes.c_void_p(0)
    res = vk_create_instance(ctypes.byref(ci), None, ctypes.byref(instance))
    if res != 0 or not instance.value:
        # Retry with Vulkan 1.0 instance version for older drivers.
        app_info.apiVersion = (1 << 22)
        res = vk_create_instance(ctypes.byref(ci), None, ctypes.byref(instance))
        if res != 0 or not instance.value:
            return ()

    try:
        count = ctypes.c_uint32(0)
        if vk_enum_phys(instance, ctypes.byref(count), None) != 0 or count.value == 0:
            return ()
        phys_array = (ctypes.c_void_p * count.value)()
        if vk_enum_phys(instance, ctypes.byref(count), phys_array) != 0:
            return ()

        all_devices: list[dict[str, Any]] = []
        props_buf = ctypes.create_string_buffer(1024)
        mem_buf = ctypes.create_string_buffer(1024)
        feats_buf = ctypes.create_string_buffer(512)
        for phys_idx in range(count.value):
            phys = phys_array[phys_idx]
            ctypes.memset(props_buf, 0, len(props_buf))
            ctypes.memset(mem_buf, 0, len(mem_buf))
            ctypes.memset(feats_buf, 0, len(feats_buf))
            vk_get_props(phys, props_buf)
            vk_get_mem(phys, mem_buf)
            vk_get_feats(phys, feats_buf)

            raw_props = props_buf.raw
            api_ver = int.from_bytes(raw_props[0:4], "little")
            driver_ver = int.from_bytes(raw_props[4:8], "little")
            vendor_id = int.from_bytes(raw_props[8:12], "little")
            device_id = int.from_bytes(raw_props[12:16], "little")
            dev_type_id = int.from_bytes(raw_props[16:20], "little")
            name = raw_props[20:276].split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
            max_storage_buf = int.from_bytes(raw_props[324:328], "little")

            raw_mem = mem_buf.raw
            heap_count = min(16, int.from_bytes(raw_mem[260:264], "little"))
            dev_local_bytes = 0
            max_heap_bytes = 0
            for h in range(heap_count):
                off = 264 + h * 16
                h_size = int.from_bytes(raw_mem[off : off + 8], "little")
                h_flags = int.from_bytes(raw_mem[off + 8 : off + 12], "little")
                if h_size > max_heap_bytes:
                    max_heap_bytes = h_size
                if h_flags & 1:  # VK_MEMORY_HEAP_DEVICE_LOCAL_BIT
                    dev_local_bytes += h_size
            vram_bytes = dev_local_bytes if dev_local_bytes > 0 else max_heap_bytes

            bc5_capable = int.from_bytes(feats_buf.raw[88:92], "little") != 0
            dev_type = _VK_DEVICE_TYPES.get(dev_type_id, "other")
            vendor = _VK_VENDOR_NAMES.get(vendor_id, "other")
            api_str = f"{(api_ver >> 22) & 0x7F}.{(api_ver >> 12) & 0x3FF}.{api_ver & 0xFFF}"

            all_devices.append(
                {
                    "index": phys_idx,
                    "name": name or f"Vulkan GPU {phys_idx}",
                    "vendor_id": vendor_id,
                    "vendor": vendor,
                    "device_id": device_id,
                    "device_type": dev_type,
                    "api_version": api_str,
                    "driver_version": driver_ver,
                    "vram_bytes": vram_bytes,
                    "max_storage_buffer_range": max_storage_buf,
                    "bc5_tmu_capable": bc5_capable,
                    "estimated_bandwidth_gbps": _estimate_vulkan_bandwidth_gbps(
                        name=name,
                        device_type=dev_type,
                        vram_bytes=vram_bytes,
                        max_storage_buffer_range=max_storage_buf,
                    ),
                }
            )

        if allowed_indices is not None:
            filtered: list[dict[str, Any]] = []
            for idx in allowed_indices:
                if 0 <= idx < len(all_devices):
                    filtered.append(all_devices[idx])
            return tuple(filtered)
        return tuple(all_devices)
    finally:
        vk_destroy_instance(instance, None)


def collect_hardware_identity(
    capture: Callable[[Sequence[str]], str | None] = _capture,
) -> dict[str, Any]:
    identity = {
        "os": {
            "system": platform.system(),
            "release": platform.release(),
        },
        "cpu": _cpu_topology(capture),
        "gpus": _gpu_identity(capture),
        "cuda_devices": cuda_device_uuids(),
    }
    topology = capture(("nvidia-smi", "topo", "-m"))
    if topology:
        # Normalize whitespace while preserving the topology matrix and NUMA affinity.
        identity["nvidia_topology"] = "\n".join(
            re.sub(r"\s+", " ", line.strip()) for line in topology.splitlines() if line.strip()
        )
    return identity


def hardware_fingerprint(identity: Mapping[str, Any]) -> str:
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_hardware_profile(
    identity: Mapping[str, Any],
    measurements: Mapping[str, Any],
    *,
    benchmark_source: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(measurements, Mapping) or not measurements:
        raise HardwareProfileError("calibration produced no measurements")
    profile = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "hardware_fingerprint": hardware_fingerprint(identity),
        "hardware": dict(identity),
        "benchmark_source": dict(benchmark_source),
        "measurements": dict(measurements),
    }
    validate_hardware_profile(profile)
    return profile


def validate_hardware_profile(profile: Mapping[str, Any]) -> None:
    if not isinstance(profile, Mapping):
        raise HardwareProfileError("hardware profile root must be an object")
    if type(profile.get("schema_version")) is not int or profile.get("schema_version") != SCHEMA_VERSION:
        raise HardwareProfileError(
            f"unsupported hardware profile schema {profile.get('schema_version')!r}; "
            f"expected {SCHEMA_VERSION}"
        )
    hardware = profile.get("hardware")
    if not isinstance(hardware, Mapping):
        raise HardwareProfileError("hardware profile is missing its hardware identity")
    expected = hardware_fingerprint(hardware)
    if profile.get("hardware_fingerprint") != expected:
        raise HardwareProfileError("hardware profile fingerprint does not match its identity")
    if not isinstance(profile.get("created_at"), str) or not profile["created_at"]:
        raise HardwareProfileError("hardware profile is missing its creation time")
    if not isinstance(profile.get("measurements"), Mapping) or not profile["measurements"]:
        raise HardwareProfileError("hardware profile contains no measurements")
    if not isinstance(profile.get("benchmark_source"), Mapping):
        raise HardwareProfileError("hardware profile is missing benchmark provenance")


def stale_profile_reasons(
    profile: Mapping[str, Any], current_identity: Mapping[str, Any]
) -> list[str]:
    reasons: list[str] = []
    try:
        validate_hardware_profile(profile)
    except HardwareProfileError as exc:
        return [str(exc)]
    if profile["hardware_fingerprint"] != hardware_fingerprint(current_identity):
        old_cpu = profile["hardware"].get("cpu", {})
        new_cpu = current_identity.get("cpu", {})
        if old_cpu != new_cpu:
            reasons.append("CPU or NUMA topology changed")
        old_gpus = profile["hardware"].get("gpus", [])
        new_gpus = current_identity.get("gpus", [])
        if old_gpus != new_gpus:
            reasons.append("GPU, driver, PCIe identity, or device order changed")
        # Profiles are serialized as JSON lists, while discovery returns a tuple.
        if tuple(profile["hardware"].get("cuda_devices") or ()) != tuple(
            current_identity.get("cuda_devices") or ()
        ):
            reasons.append("CUDA-visible devices or device order changed")
        if profile["hardware"].get("os") != current_identity.get("os"):
            reasons.append("operating system or kernel changed")
        if profile["hardware"].get("nvidia_topology") != current_identity.get("nvidia_topology"):
            reasons.append("GPU/NUMA interconnect topology changed")
        if not reasons:
            reasons.append("hardware identity changed")
    return reasons


def planner_profile_reasons(
    profile: Mapping[str, Any], current_identity: Mapping[str, Any]
) -> list[str]:
    reasons = stale_profile_reasons(profile, current_identity)
    if reasons:
        return reasons
    source = profile.get("benchmark_source", {})
    if not isinstance(source, Mapping) or source.get("planner_ready") is not True:
        reasons.append("calibration is baseline-only and not approved for planner decisions")
    measurements = profile.get("measurements", {})
    for name in ("cpu_moe", "expert_cache_upload", "cpu_cache_contention"):
        measurement = measurements.get(name, {}) if isinstance(measurements, Mapping) else {}
        if not isinstance(measurement, Mapping) or measurement.get("status") != "measured":
            reasons.append(f"required planner measurement is unavailable: {name}")
    if isinstance(source, Mapping) and source.get("planner_ready") is True:
        required_usage = {
            "expert_payload_cpu_moe",
            "bounded_ram_lease_upload",
            "bounded_ram_lease_contention",
            "per_device_contention",
        }
        usage = source.get("model_usage", [])
        if source.get("calibration_level") != "planner" or not isinstance(usage, list) or not required_usage.issubset(usage):
            reasons.append("planner provenance does not prove every production calibration path")

        def finite_number(value: object, *, minimum: float | None = None, maximum: float | None = None) -> bool:
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                return False
            return (minimum is None or value >= minimum) and (maximum is None or value <= maximum)

        def format_key(item: object) -> tuple[int, int, int, int] | None:
            if not isinstance(item, Mapping):
                return None
            values = tuple(item.get(name) for name in (
                "ggml_type_id", "input_width", "expert_width", "bytes_per_expert_component"
            ))
            if not all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in values):
                return None
            return values  # type: ignore[return-value]

        cpu_measurement = measurements.get("cpu_moe", {})
        cpu_profiles = cpu_measurement.get("model_profiles", []) if isinstance(cpu_measurement, Mapping) else []
        expected_formats: set[tuple[int, int, int, int]] = set()
        if not isinstance(cpu_profiles, list) or not cpu_profiles:
            reasons.append("planner profile has no model-backed CPU expert measurements")
        else:
            for item in cpu_profiles:
                key = format_key(item)
                if key is None or key in expected_formats:
                    reasons.append("planner CPU formats are invalid or duplicated")
                    continue
                expected_formats.add(key)
                if (
                    item.get("correctness") != "single-thread-and-dequantized-scalar-reference"
                    or not finite_number(item.get("independent_reference_nrmse"), minimum=0, maximum=0.08)
                    or not finite_number(item.get("confidence"), minimum=0.80)
                    or not finite_number(item.get("relative_standard_error"), minimum=0)
                    or not finite_number(item.get("sample_count"), minimum=7)
                ):
                    reasons.append(f"planner CPU correctness or confidence is incomplete for type {key[0]}")

        contention = measurements.get("cpu_cache_contention", {})
        contention_devices = contention.get("devices", []) if isinstance(contention, Mapping) else []
        if not isinstance(contention, Mapping) or (
            contention.get("upload_path") != "pread_to_bounded_ram_lease_to_async_upload"
            or contention.get("distribution") != "warm-steady-state"
        ):
            reasons.append("planner contention did not use the labeled bounded lease path")
        contention_backends: set[str] = set()
        if not isinstance(contention_devices, list) or not contention_devices:
            reasons.append("planner profile has no per-device contention measurements")
        else:
            for device in contention_devices:
                backend = device.get("backend", "unknown") if isinstance(device, Mapping) else "unknown"
                if not isinstance(backend, str) or not backend or backend in contention_backends:
                    reasons.append("planner contention devices are invalid or duplicated")
                    continue
                contention_backends.add(backend)
                profiles = device.get("profiles", []) if isinstance(device, Mapping) else []
                if not isinstance(profiles, list) or not profiles:
                    reasons.append(f"planner profile has no contention formats for {backend}")
                    continue
                actual_formats = {key for item in profiles if (key := format_key(item)) is not None}
                if len(actual_formats) != len(profiles) or actual_formats != expected_formats:
                    reasons.append(f"planner contention formats are incomplete for {backend}")
                for measurement in profiles:
                    valid_confidence = isinstance(measurement, Mapping) and all((
                        finite_number(measurement.get("cpu_ns_per_expert_component"), minimum=0),
                        finite_number(measurement.get("upload_ns_per_expert_component"), minimum=0),
                        finite_number(measurement.get("cpu_confidence"), minimum=0.80),
                        finite_number(measurement.get("upload_confidence"), minimum=0.80),
                        finite_number(measurement.get("cpu_relative_standard_error"), minimum=0),
                        finite_number(measurement.get("upload_relative_standard_error"), minimum=0),
                        finite_number(measurement.get("cpu_sample_count"), minimum=7),
                        finite_number(measurement.get("upload_sample_count"), minimum=7),
                    ))
                    valid_confidence = valid_confidence and (
                        measurement.get("cpu_ns_per_expert_component", 0) > 0
                        and measurement.get("upload_ns_per_expert_component", 0) > 0
                    )
                    if not valid_confidence:
                        reasons.append(f"planner confidence is below 0.80 for {backend}")
                        break

        upload_measurement = measurements.get("expert_cache_upload", {})
        lease_profiles = upload_measurement.get("lease_upload_profiles", []) if isinstance(upload_measurement, Mapping) else []
        if not isinstance(lease_profiles, list) or not lease_profiles:
            reasons.append("planner profile has no exact leased-upload measurements")
        else:
            lease_pairs: set[tuple[str, tuple[int, int, int, int]]] = set()
            for item in lease_profiles:
                key = format_key(item)
                backend = item.get("backend") if isinstance(item, Mapping) else None
                pair = (backend, key) if isinstance(backend, str) and key is not None else None
                if pair is None or pair in lease_pairs:
                    reasons.append("planner leased-upload formats are invalid or duplicated")
                    continue
                lease_pairs.add(pair)
                if (
                    item.get("storage_backend") != "pread"
                    or item.get("distribution") != "warm-steady-state"
                    or not finite_number(item.get("confidence"), minimum=0.80)
                    or not finite_number(item.get("relative_standard_error"), minimum=0)
                    or not finite_number(item.get("sample_count"), minimum=7)
                ):
                    reasons.append(f"planner leased-upload evidence is incomplete for {backend}")
            expected_pairs = {
                (backend, key) for backend in contention_backends for key in expected_formats
            }
            if lease_pairs != expected_pairs:
                reasons.append("planner leased-upload matrix does not match contention devices and formats")
    return reasons


def load_hardware_profile(path: Path | None = None) -> dict[str, Any]:
    target = path or default_profile_path()
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HardwareProfileError(f"hardware profile does not exist: {target}") from exc
    except UnicodeError as exc:
        raise HardwareProfileError(f"could not read hardware profile {target}: {exc}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise HardwareProfileError(f"could not read hardware profile {target}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise HardwareProfileError("hardware profile root must be an object")
    validate_hardware_profile(loaded)
    return loaded


def save_hardware_profile(profile: Mapping[str, Any], path: Path | None = None) -> Path:
    validate_hardware_profile(profile)
    target = path or default_profile_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(profile, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return target
