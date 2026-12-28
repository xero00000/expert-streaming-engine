"""Tests for AgentLoop KV-prefix stability, dual tool-call parser, sessions, SwarmDashboard, and TUI slash commands."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
from rich.console import Console

from ese_agent.config import AgentConfig
from ese_agent.core.agent import AgentLoop
from ese_agent.core.parser import parse_fallback_tool_calls, split_reasoning_and_content
from ese_agent.ese.client import ESEClient
from ese_agent.ese.slot_pool import SlotPool
from ese_agent.ese.telemetry import TelemetryPoller
from ese_agent.swarm.blackboard import Blackboard
from ese_agent.ui.swarm_view import render_swarm_dashboard
from ese_agent.ui.tui import InteractiveTUI, expand_at_file_mentions


def test_dual_tool_call_and_think_parser() -> None:
    reasoning, content = split_reasoning_and_content(
        "<think>step 1\nstep 2</think>\nFinal answer here."
    )
    assert "step 1" in reasoning
    assert content == "Final answer here."

    # XML JSON tool_call
    calls1, rem1 = parse_fallback_tool_calls(
        'Checking file.\n<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call>',
        {"read_file", "edit_file"},
    )
    assert len(calls1) == 1
    assert calls1[0].name == "read_file"
    assert calls1[0].arguments == {"path": "a.py"}
    assert "Checking file." in rem1

    # Qwen XML function/parameter style
    calls2, _ = parse_fallback_tool_calls(
        "<tool_call><function=edit_file><parameter=path>a.py</parameter><parameter=old_string>x</parameter><parameter=new_string>y</parameter></function></tool_call>",
        {"read_file", "edit_file"},
    )
    assert len(calls2) == 1
    assert calls2[0].name == "edit_file"
    assert calls2[0].arguments["path"] == "a.py"
    assert calls2[0].arguments["new_string"] == "y"


def test_agent_loop_kv_prefix_stability_fallback_tools_and_sessions(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "hello.py").write_text("VALUE = 1\n", encoding="utf-8")

    seen_system_prompts: list[str] = []
    seen_slots: list[int | None] = []
    call_n = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_n
        body = json.loads(request.content.decode("utf-8"))
        seen_system_prompts.append(body["messages"][0]["content"])
        seen_slots.append(body.get("id_slot"))
        call_n += 1
        if call_n == 1:
            # Emit fallback XML tool call wrapped in <think> to verify local GGUF resilience
            txt = (
                "<think>Let me edit hello.py</think>"
                '<tool_call>{"name": "edit_file", "arguments": {"path": "hello.py", "old_string": "VALUE = 1", "new_string": "VALUE = 99"}}</tool_call>'
            )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": txt}, "finish_reason": "stop"}]},
                headers={"content-type": "application/json"},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Updated VALUE to 99."}, "finish_reason": "stop"}]},
            headers={"content-type": "application/json"},
        )

    async def _run() -> None:
        cfg = AgentConfig.load(
            cwd=repo,
            env={"HOME": str(tmp_path), "ESE_ENDPOINT": "http://mock.ese:8080", "ESE_CONCURRENT_SESSIONS": "4"},
            overrides={"mode": "yolo"},
        )
        pool = SlotPool(4)
        async with ESEClient(cfg.endpoint, transport=httpx.MockTransport(handler)) as client:
            telem = TelemetryPoller(cfg, client, slot_pool=pool, poll_vram=False)
            agent = AgentLoop(cfg, client, slot_pool=pool, telemetry=telem)
            res = await agent.run_turn("Set VALUE = 99 in hello.py")
            assert res.content == "Updated VALUE to 99."
            assert "VALUE = 99" in (repo / "hello.py").read_text(encoding="utf-8")
            assert len(seen_system_prompts) == 2
            # Immutable KV prefix never mutates between turns!
            assert seen_system_prompts[0] == seen_system_prompts[1]
            # Pinned to slot 0 across turns
            assert seen_slots == [0, 0]

            # Fork & resume session
            orig_id = agent.session.id
            forked = agent.fork_session("exp-branch")
            assert forked.parent_id == orig_id
            resumed = agent.resume_session(orig_id)
            assert resumed is not None and resumed.id == orig_id

            # Exercise TUI slash commands + @file mention expansion
            expanded = expand_at_file_mentions("Check @hello.py please", repo)
            assert "VALUE = 99" in expanded

            console = Console(record=True, width=100)
            tui = InteractiveTUI(cfg, client, agent, telem, pool, console=console)
            assert await tui.handle_slash_command("/help") is True
            assert await tui.handle_slash_command("/mode safe") is True
            assert cfg.mode == "safe"
            assert await tui.handle_slash_command("/theme cyber") is True
            assert tui.theme.name == "cyber"
            assert await tui.handle_slash_command("/harness show") is True
            assert await tui.handle_slash_command("/learn status") is True
            assert await tui.handle_slash_command("/undo") is True
            assert "VALUE = 1" in (repo / "hello.py").read_text(encoding="utf-8")
            rendered = console.export_text()
            assert "ESE AGENT COMMANDS" in rendered
            assert "HARNESS" in rendered

    asyncio.run(_run())


def test_swarm_dashboard_renders_cleanly_at_100_cols(tmp_path: Path) -> None:
    bb = Blackboard(tmp_path / "dash.db", goal="Implement lock-free cache")
    bb.add_task("t_scout", "Map files", "scout")
    bb.add_task("t_build_1", "Edit cache.py", "builder", deps=["t_scout"])
    bb.claim_lease("cache.py", "builder-1", task_id="t_build_1")
    bb.update_worker_state("builder-1", role="builder", slot_id=1, status="working", current_task="t_build_1", current_tool="edit_file", tok_s=84.2, last_output="editing cache.py")
    bb.post_message("verifier", "@builder-1", "Please fix boundary check")
    snap = bb.snapshot()

    console = Console(record=True, width=100)
    console.print(render_swarm_dashboard(snap, total_slots=4))
    out = console.export_text()
    assert "DAG TASK BOARD" in out
    assert "FILE LEASES" in out
    assert "builder-1" in out
    assert "@builder-1" in out
