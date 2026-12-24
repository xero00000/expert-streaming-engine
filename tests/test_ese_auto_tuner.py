"""Unit tests for scripts/ese_auto_tuner.py (zero GPU required)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "ese_auto_tuner.py"
SPEC = importlib.util.spec_from_file_location("ese_auto_tuner", SCRIPT_PATH)
assert SPEC and SPEC.loader
tuner = importlib.util.module_from_spec(SPEC)
import sys
sys.modules["ese_auto_tuner"] = tuner
SPEC.loader.exec_module(tuner)


def _sample_system() -> tuner.SystemProbe:
    return tuner.SystemProbe(
        gpus=(
            tuner.GPUDevice(0, "RTX 3060 Ti", 8192, 7800),
            tuner.GPUDevice(1, "RTX 2080 SUPER", 8192, 7700),
            tuner.GPUDevice(2, "RTX 3080", 10240, 8800),
        ),
        ram_total_mib=48000,
        ram_avail_mib=38000,
        logical_cpus=32,
        recommended_threads=16,
    )


def _sample_model() -> tuner.ModelProbe:
    return tuner.ModelProbe(
        path=Path("/models/Qwen4-35B-A3B.gguf"),
        size_bytes=30 * tuner.GIB,
        architecture="qwen4exp",
        is_moe=True,
        is_qwen4=True,
        has_mtp=True,
        est_gpu_bytes=19 * tuner.GIB,
        trained_context=262144,
        name="Qwen4-35B-A3B",
    )


def test_candidate_matrix_generates_resident_swa_and_separates_native_args() -> None:
    cands = tuner.build_candidate_matrix(
        _sample_system(),
        _sample_model(),
        mode="standard",
        contexts=(65536, 131072),
        slots_list=(1, 2),
        include_swa_compress=True,
        include_dosa_pp_fast=True,
        include_sam=True,
    )
    assert len(cands) >= 16

    swa_cands = [c for c in cands if "--swa-compress" in c.native_args]
    assert swa_cands, "expected 1-slot --swa-compress candidates"
    assert all(c.slots == 1 for c in swa_cands), "--swa-compress must only appear for slots==1"

    for cand in cands:
        flags = cand.flags_for_profile()
        assert "--" in flags
        sep = flags.index("--")
        ese_part = flags[:sep]
        native_part = flags[sep + 1 :]
        assert "-ot" not in ese_part
        assert "--swa-compress" not in ese_part
        assert "--dosa-pp-fast" not in ese_part
        assert "--ese-ple-mode" in native_part


def test_scoring_and_launch_profile_formatting() -> None:
    m_fast = tuner.TrialMeasurement(
        candidate_id="resident-1",
        label="Resident+ExpsCPU+SWA",
        policy="resident",
        context=131072,
        slots=1,
        kv_type="f16",
        batch_size=512,
        ubatch_size=512,
        threads=8,
        flags=["--policy", "resident", "-c", "131072", "--", "-ot", "exps=CPU", "--swa-compress"],
        stable=True,
        tg_tps=41.5,
        pp_tps=850.0,
        peak_vram_mib=11800,
    )
    m_slow = tuner.TrialMeasurement(
        candidate_id="auto-1",
        label="ESE Auto",
        policy="auto",
        context=131072,
        slots=1,
        kv_type="q8_0",
        batch_size=512,
        ubatch_size=512,
        threads=8,
        flags=["--policy", "auto", "-c", "131072"],
        stable=True,
        tg_tps=18.2,
        pp_tps=520.0,
        peak_vram_mib=10200,
    )
    assert tuner.score_measurement(m_fast, "max-throughput") > tuner.score_measurement(m_slow, "max-throughput")
    doc = tuner.format_launch_profile_txt(m_fast, _sample_model(), _sample_system(), "max-throughput")
    assert "# ESE Launch Profile" in doc
    assert "tg=41.50 tok/s" in doc
    assert "--policy resident -c 131072 -- -ot exps=CPU --swa-compress" in doc
