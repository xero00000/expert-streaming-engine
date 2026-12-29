"""Tests for ASCII POST boot screen alignment at 100 cols, CLI flags, and `tools/ese.py` dispatch."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from rich.console import Console

from ese_agent.cli import build_parser, main
from ese_agent.config import AgentConfig
from ese_agent.ese.telemetry import TelemetrySnapshot
from ese_agent.ui.boot import LOGO_LINES, render_boot_panel
from ese_agent.ui.theme import THEMES, get_theme


def test_boot_logo_and_panel_align_cleanly_at_100_columns(tmp_path: Path) -> None:
    # Verify every raw ASCII art line has uniform width <= 90 chars
    widths = {len(ln) for ln in LOGO_LINES}
    assert len(widths) == 1
    assert next(iter(widths)) <= 90

    cfg = AgentConfig.load(
        cwd=tmp_path,
        env={
            "HOME": str(tmp_path),
            "ESE_ENDPOINT": "http://127.0.0.1:8080",
            "ESE_MODEL_ID": "qwen4-35b-q4",
            "ESE_MODEL_CONTEXT": "131072",
            "ESE_MODEL_ARCHITECTURE": "qwen4exp",
            "ESE_MODEL_QUANTIZATION": "Q4_K_M",
            "ESE_KV_TYPE": "q8_0",
            "ESE_CONCURRENT_SESSIONS": "8",
        },
    )
    snap = TelemetrySnapshot(
        online=True,
        is_ese=True,
        endpoint="http://127.0.0.1:8080",
        latency_ms=4.2,
        model_id="qwen4-35b-q4",
        architecture="qwen4exp",
        quantization="Q4_K_M",
        context_size=131072,
        kv_type="q8_0",
        active_slots=2,
        total_slots=8,
        experts_active=True,
        expert_l1_hit_pct=92.0,
        expert_l2_hit_pct=7.0,
        l3_dio_bytes=64 * 1024 * 1024,
        flash_kv_stream=True,
        flash_kv_hit_pct=95.0,
        spec_accept_pct=81.0,
        gpu_name="NVIDIA GeForce RTX 3090",
        gpu_vram_used_mib=18432,
        gpu_vram_total_mib=24576,
    )

    for theme_name in THEMES:
        console = Console(record=True, width=100)
        panel = render_boot_panel(
            cfg,
            snap,
            {"total_skills": 5, "reflexes": 3, "verified_trajectories": 2, "instruction_files": ["AGENTS.md"]},
            theme=get_theme(theme_name),
        )
        console.print(panel)
        rendered = console.export_text()
        assert "ESE // SYSTEM POST" in rendered
        assert "ESE ENDPOINT" in rendered
        assert "MODEL ENGINE" in rendered
        assert "SWARM FABRIC" in rendered
        assert "MEMORY CORE" in rendered
        assert "L1:92%" in rendered
        for line in rendered.splitlines():
            assert len(line) <= 100


def test_cli_demo_boot_and_parser_flags(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ESE_ENDPOINT", "http://127.0.0.1:1")  # offline fast path
    rc = main(["--demo-boot"])
    assert rc == 0

    parser = build_parser()
    ns = parser.parse_args(["--swarm", "--workers", "3", "--worktrees", "--yolo", "Fix all tests"])
    assert ns.swarm is True
    assert ns.workers == 3
    assert ns.worktrees is True
    assert ns.yolo is True
    assert ns.prompt == "Fix all tests"

    ns_ev = parser.parse_args(["--evolve", "2", "--evolve-mode", "parallel", "Optimize parser"])
    assert ns_ev.evolve == 2
    assert ns_ev.evolve_mode == "parallel"


def test_tools_ese_py_dispatch_logic() -> None:
    import sys

    ese_py = Path(__file__).resolve().parents[2] / "tools" / "ese.py"
    assert ese_py.is_file()
    spec = importlib.util.spec_from_file_location("_test_tools_ese", ese_py)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    # Bare `ese`, `ese agent ...`, and agent flags route to Agent
    assert mod._should_dispatch_agent([]) == (True, [])
    assert mod._should_dispatch_agent(["agent", "--demo-boot"]) == (True, ["--demo-boot"])
    assert mod._should_dispatch_agent(["--swarm", "fix tests"]) == (True, ["--swarm", "fix tests"])
    assert mod._should_dispatch_agent(["--think", "16", "hello"]) == (True, ["--think", "16", "hello"])
    assert mod._should_dispatch_agent(["--evolve", "2", "task"]) == (True, ["--evolve", "2", "task"])
    assert mod._should_dispatch_agent(["-p", "hi"]) == (True, ["-p", "hi"])

    # Engine commands and top-level help/version stay on engine CLI
    for engine_cmd in ("doctor", "build", "calibrate", "hardware-profile", "validate-hybrid", "plan", "serve", "--help", "--version"):
        dispatched, _ = mod._should_dispatch_agent([engine_cmd])
        assert dispatched is False, f"{engine_cmd} must stay on engine CLI"


def test_agent_cli_help_is_cp437_safe_and_windows_config_discovers_studio_toml(tmp_path: Path, monkeypatch) -> None:
    import os
    from types import SimpleNamespace

    help_text = build_parser().format_help()
    help_text.encode("cp437")
    help_text.encode("cp1252")

    appdata = tmp_path / "AppData" / "Roaming"
    studio_toml = appdata / "xero00000" / "ese" / "config" / "studio.toml"
    studio_toml.parent.mkdir(parents=True)
    studio_toml.write_text('[[models]]\nid = "win-qwen"\ncontext = 16384\n', encoding="utf-8")

    monkeypatch.setattr("ese_agent.config.os", SimpleNamespace(name="nt", environ=os.environ))
    cfg = AgentConfig.load(
        cwd=tmp_path,
        env={"HOME": "", "USERPROFILE": str(tmp_path), "APPDATA": str(appdata)},
    )
    assert cfg.studio_config_path == studio_toml
    assert cfg.model_id == "win-qwen"
    assert cfg.context_length == 16384
