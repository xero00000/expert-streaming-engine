"""Tests for local-teacher GPU handoff (KV/SSM save -> weight unload -> GPU job -> wake & restore)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

from ese_agent.config import AgentConfig
from ese_agent.core.agent import AgentLoop
from ese_agent.ese.client import ESEClient
from ese_agent.ese.hibernate import GPUHandoffManager
from ese_agent.tools.gpu_handoff import GPU_HANDOFF_SYSTEM_GUIDANCE


def _make_router_mock_transport(state: dict) -> httpx.MockTransport:
    """Simulates an ESE Model Router with /_router/hibernate, /_router/wake, /slots, /health."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/_router/hibernate/status":
            return httpx.Response(
                200,
                json={
                    "router": True,
                    "hibernated": state["hibernated"],
                    "active_slot": state["model_slot"],
                    "upstream_ready": not state["hibernated"],
                    "gpu_vram": [],
                },
            )
        if path == "/_router/hibernate":
            body = json.loads(request.content.decode("utf-8"))
            snap = body.get("snapshot_name") or "snap"
            slot_ids = body.get("slot_ids") or [0]
            state["hibernated"] = True
            state["calls"].append(("hibernate", snap, list(slot_ids)))
            state["saved_slots"] = [
                {"id_slot": int(sid), "filename": f"{snap}_slot{sid}.bin", "n_saved": 12345}
                for sid in slot_ids
            ]
            return httpx.Response(
                200,
                json={
                    "status": "hibernated",
                    "snapshot_name": snap,
                    "model_slot": state["model_slot"],
                    "saved_slots": state["saved_slots"],
                },
            )
        if path == "/_router/wake":
            body = json.loads(request.content.decode("utf-8"))
            state["hibernated"] = False
            restore_kv = bool(body.get("restore_kv", True))
            req_model = body.get("model_slot") or state["model_slot"]
            state["calls"].append(("wake", req_model, restore_kv))
            restored = (
                [
                    {"id_slot": s["id_slot"], "filename": s["filename"], "n_restored": s["n_saved"]}
                    for s in state["saved_slots"]
                ]
                if restore_kv
                else []
            )
            return httpx.Response(
                200,
                json={
                    "status": "awake",
                    "snapshot_name": body.get("snapshot_name") or "",
                    "model_slot": req_model,
                    "kv_restored": bool(restored),
                    "restored_slots": restored,
                },
            )
        if path == "/slots":
            return httpx.Response(200, json=[{"id": 0, "n_past": 12345, "n_ctx": 65536}])
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler)


def test_agent_exposes_self_teaching_gpu_handoff_tools_and_prompt(tmp_path: Path) -> None:
    cfg = AgentConfig.load(cwd=tmp_path, overrides={"mode": "yolo", "endpoint": "http://127.0.0.1:8009"})
    cfg.global_dir = tmp_path / "global"
    client = ESEClient("http://127.0.0.1:8009")
    agent = AgentLoop(cfg, client)
    try:
        names = set(agent.registry.names())
        assert "gpu_handoff_run" in names
        assert "gpu_handoff_status" in names
        assert "gpu_handoff_run" in agent.system_prompt
        assert "KV/SSM" in agent.system_prompt
        assert GPU_HANDOFF_SYSTEM_GUIDANCE in agent.system_prompt

        schema = agent.registry.get("gpu_handoff_run").openai_schema()
        props = schema["function"]["parameters"]["properties"]
        assert "command" in props
        assert "summary_files" in props
        assert "reload_model" in props
    finally:
        asyncio.run(client.aclose())


def test_router_gpu_handoff_run_saves_kv_runs_job_wakes_and_reads_summary_files(tmp_path: Path) -> None:
    async def _run() -> None:
        state = {
            "hibernated": False,
            "model_slot": "qwen4-alembic-v6-128k-ese",
            "saved_slots": [],
            "calls": [],
        }
        transport = _make_router_mock_transport(state)
        client = ESEClient("http://127.0.0.1:8009")
        client._client = httpx.AsyncClient(transport=transport)

        cfg = AgentConfig.load(cwd=tmp_path, overrides={"mode": "yolo", "endpoint": "http://127.0.0.1:8009"})
        cfg.global_dir = tmp_path / "global"
        agent = AgentLoop(cfg, client)

        metrics_file = tmp_path / "metrics.json"
        cmd = (
            f'"{sys.executable}" -c '
            f'"import json, pathlib; '
            f'pathlib.Path({str(metrics_file)!r}).write_text(json.dumps({{\'val_loss\': 0.412, \'pass_at_1\': 0.85}})); '
            f'print(\'TRAINING_COMPLETE\')"'
        )

        # Verify status tool detects router backend cleanly
        st_res = await agent.registry.execute("gpu_handoff_status", {})
        assert st_res.ok
        assert st_res.meta["handoff_backend"] == "router"
        assert st_res.meta["handoff_ready"] is True

        # Execute full hibernate -> train -> wake cycle via the agent tool
        res = await agent.registry.execute(
            "gpu_handoff_run",
            {
                "command": cmd,
                "description": "stage1_test",
                "summary_files": ["metrics.json"],
            },
        )
        assert res.ok, res.output
        assert res.exit_code == 0
        assert res.meta["hibernated"] is True
        assert res.meta["woke"] is True
        assert state["hibernated"] is False
        assert state["calls"][0][0] == "hibernate"
        assert state["calls"][1] == ("wake", "qwen4-alembic-v6-128k-ese", True)
        assert "TRAINING_COMPLETE" in res.output
        assert "0.412" in res.output
        assert "12345 tokens" in res.output
        await client.aclose()

    asyncio.run(_run())


def test_router_gpu_handoff_always_wakes_on_job_failure(tmp_path: Path) -> None:
    async def _run() -> None:
        state = {
            "hibernated": False,
            "model_slot": "qwen4-alembic-v6-128k-ese",
            "saved_slots": [],
            "calls": [],
        }
        client = ESEClient("http://127.0.0.1:8009")
        client._client = httpx.AsyncClient(transport=_make_router_mock_transport(state))

        cfg = AgentConfig.load(cwd=tmp_path, overrides={"mode": "yolo", "endpoint": "http://127.0.0.1:8009"})
        cfg.global_dir = tmp_path / "global"
        mgr = GPUHandoffManager(cfg, client)

        cmd = f'"{sys.executable}" -c "import sys; print(\'OOM_BOOM\'); sys.exit(2)"'
        res = await mgr.run_with_handoff(cmd, description="failing_train")
        assert res.ok is False
        assert res.job_exit_code == 2
        assert res.hibernated is True
        assert res.woke is True  # Teacher MUST wake even after failed training!
        assert state["hibernated"] is False
        assert "OOM_BOOM" in res.format_for_teacher()
        await client.aclose()

    asyncio.run(_run())


def test_reload_model_change_skips_binary_kv_restore(tmp_path: Path) -> None:
    async def _run() -> None:
        state = {
            "hibernated": False,
            "model_slot": "qwen4-alembic-v5-128k-ese",
            "saved_slots": [],
            "calls": [],
        }
        client = ESEClient("http://127.0.0.1:8009")
        client._client = httpx.AsyncClient(transport=_make_router_mock_transport(state))

        cfg = AgentConfig.load(cwd=tmp_path, overrides={"mode": "yolo", "endpoint": "http://127.0.0.1:8009"})
        cfg.global_dir = tmp_path / "global"
        mgr = GPUHandoffManager(cfg, client)

        cmd = f'"{sys.executable}" -c "print(\'exported v6\')"'
        res = await mgr.run_with_handoff(
            cmd,
            description="upgrade_to_v6",
            reload_model="qwen4-alembic-v6-128k-ese",
        )
        assert res.ok is True
        assert res.woke is True
        assert state["calls"][1] == ("wake", "qwen4-alembic-v6-128k-ese", False)
        assert res.kv_restored_slots == []
        await client.aclose()

    asyncio.run(_run())


def test_hooks_backend_saves_and_restores_slot_directly(tmp_path: Path) -> None:
    async def _run() -> None:
        calls: list[tuple] = []

        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/_router/hibernate/status":
                return httpx.Response(404)
            if path == "/slots":
                return httpx.Response(200, json=[{"id": 0, "n_past": 4096}])
            if path == "/slots/0":
                action = request.url.params.get("action")
                body = json.loads(request.content.decode("utf-8"))
                calls.append((action, body["filename"]))
                if action == "save":
                    return httpx.Response(200, json={"n_saved": 4096})
                if action == "restore":
                    return httpx.Response(200, json={"n_restored": 4096})
            if path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            return httpx.Response(404)

        client = ESEClient("http://127.0.0.1:8080")
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

        marker = tmp_path / "lifecycle.log"
        cfg = AgentConfig.load(cwd=tmp_path, overrides={"mode": "yolo", "endpoint": "http://127.0.0.1:8080"})
        cfg.global_dir = tmp_path / "global"
        cfg.stop_server_cmd = f'"{sys.executable}" -c "open({str(marker)!r}, \'a\').write(\'STOP\\n\')"'
        cfg.start_server_cmd = f'"{sys.executable}" -c "open({str(marker)!r}, \'a\').write(\'START\\n\')"'

        mgr = GPUHandoffManager(cfg, client)
        job_cmd = f'"{sys.executable}" -c "open({str(marker)!r}, \'a\').write(\'TRAIN\\n\')"'
        res = await mgr.run_with_handoff(job_cmd, description="hooks_cycle")
        assert res.ok is True
        assert res.backend == "hooks"
        assert marker.read_text(encoding="utf-8").splitlines() == ["STOP", "TRAIN", "START"]
        assert calls[0][0] == "save"
        assert calls[1][0] == "restore"
        assert calls[0][1] == calls[1][1]
        await client.aclose()

    asyncio.run(_run())


def test_gpu_handoff_blocks_hard_destructive_commands(tmp_path: Path) -> None:
    async def _run() -> None:
        cfg = AgentConfig.load(cwd=tmp_path, overrides={"mode": "yolo"})
        cfg.global_dir = tmp_path / "global"
        client = ESEClient("http://127.0.0.1:8080")
        agent = AgentLoop(cfg, client)
        res = await agent.registry.execute("gpu_handoff_run", {"command": "rm -rf /"})
        assert res.ok is False
        assert res.blocked is True
        await client.aclose()

    asyncio.run(_run())


def test_handoff_cli_parsers() -> None:
    from ese_agent.cli import _build_handoff_parser

    h = _build_handoff_parser("hibernate").parse_args(["--name", "exp1", "--slot", "0", "--json"])
    assert h.name == "exp1"
    assert h.slots == [0]
    assert h.json is True

    w = _build_handoff_parser("wake").parse_args(["exp1", "--no-restore-kv"])
    assert w.snapshot == "exp1"
    assert w.no_restore_kv is True

    g = _build_handoff_parser("gpu-handoff").parse_args(
        ["--name", "s1", "--summary", "metrics.json", "--", "python3", "train.py"]
    )
    assert g.name == "s1"
    assert g.summary == ["metrics.json"]
    assert g.command == ["--", "python3", "train.py"]
