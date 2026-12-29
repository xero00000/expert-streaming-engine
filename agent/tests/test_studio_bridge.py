"""Tests for the ESE Studio NDJSON stdio bridge (`ese agent --studio-json`)."""

from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

from ese_agent.studio_bridge import (
    StudioBridge,
    ThinkStreamSplitter,
    approval_to_registry_mode,
    strip_windows_verbatim_prefix,
    summarize_tool_call,
)


def _sse_response(chunks: list[dict[str, Any]]) -> httpx.Response:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    lines.append("data: [DONE]\n\n")
    return httpx.Response(
        200,
        content="".join(lines).encode("utf-8"),
        headers={"content-type": "text/event-stream"},
    )


def _parse_events(buf: io.StringIO) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in buf.getvalue().splitlines():
        text = line.strip()
        if text:
            events.append(json.loads(text))
    return events


def test_think_stream_splitter_and_helpers() -> None:
    splitter = ThinkStreamSplitter(suppress_tool_call_tags=True)
    thinks: list[str] = []
    contents: list[str] = []
    for piece in [
        "Hi <thi",
        "nk>plan step 1 ",
        "step 2</th",
        "ink>Answer!<tool_",
        'call>{"name":"read_file"}</tool_',
        "call> Done.",
    ]:
        t, c = splitter.feed(piece)
        thinks.append(t)
        contents.append(c)
    t_tail, c_tail = splitter.flush()
    thinks.append(t_tail)
    contents.append(c_tail)

    assert "".join(thinks) == "plan step 1 step 2"
    assert "".join(contents) == "Hi Answer! Done."

    assert approval_to_registry_mode("auto_read") == "safe"
    assert approval_to_registry_mode("ask_all") == "ask-all"
    assert approval_to_registry_mode("autonomous") == "yolo"
    assert strip_windows_verbatim_prefix(r"\\?\C:\Users\dev\My Repo") == r"C:\Users\dev\My Repo"
    assert strip_windows_verbatim_prefix(r"\\?\UNC\nas\share\repo") == r"\\nas\share\repo"
    assert "Edit src/app.py" == summarize_tool_call("edit_file", {"path": "src/app.py"})


def test_studio_bridge_chat_mode_streaming_and_clear(tmp_path: Path) -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        return _sse_response(
            [
                {"choices": [{"delta": {"reasoning_content": "Let me think. "}}]},
                {"choices": [{"delta": {"content": "Hello "}}]},
                {
                    "choices": [{"delta": {"content": "from LAN!"}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 12},
                    "timings": {"predicted_per_second": 48.5},
                },
            ]
        )

    async def _run() -> None:
        out = io.StringIO()
        bridge = StudioBridge(
            out_stream=out,
            initial_workspace=tmp_path,
            transport=httpx.MockTransport(handler),
            env={"HOME": str(tmp_path), "ESE_AGENT_HOME": str(tmp_path / ".ese-home")},
        )
        try:
            await bridge.dispatch_command(
                {
                    "type": "configure",
                    "endpoint": "http://192.168.1.119:8080/v1",
                    "model": "qwen3-lan",
                    "api_key": "lan-secret",
                    "workspace": str(tmp_path),
                    "mode": "chat",
                    "approval": "auto_read",
                }
            )
            await bridge.dispatch_command({"type": "send", "id": "turn-chat-1", "prompt": "Say hi"})
            assert bridge._active_turn_task is not None
            await bridge._active_turn_task

            assert len(bridge.chat_messages) == 2
            await bridge.dispatch_command({"type": "clear"})
            assert bridge.chat_messages == []
        finally:
            await bridge.client.aclose()

        events = _parse_events(out)
        types = [e["type"] for e in events]
        assert "ready" in types
        assert "turn_start" in types
        assert "thinking_delta" in types
        assert "content_delta" in types
        assert "turn_done" in types

        think_text = "".join(e["delta"] for e in events if e["type"] == "thinking_delta")
        content_text = "".join(e["delta"] for e in events if e["type"] == "content_delta")
        assert think_text == "Let me think. "
        assert content_text == "Hello from LAN!"

        done_ev = [e for e in events if e["type"] == "turn_done"][-1]
        assert done_ev["id"] == "turn-chat-1"
        assert done_ev["tokens"] == 12
        assert done_ev["tok_per_sec"] == 48.5
        assert done_ev["cancelled"] is False
        assert "tools" not in seen_payloads[0]

    asyncio.run(_run())


def test_studio_bridge_agent_mode_approvals_diffs_and_shell(tmp_path: Path) -> None:
    repo = tmp_path / "workspace with spaces"
    repo.mkdir()
    target = repo / "app.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")

    step = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal step
        step += 1
        if step == 1:
            # First step: read_file (auto-approved under auto_read) + edit_file (needs approval!)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call-read-1",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": json.dumps({"path": "app.py"}),
                                        },
                                    },
                                    {
                                        "id": "call-edit-1",
                                        "type": "function",
                                        "function": {
                                            "name": "edit_file",
                                            "arguments": json.dumps(
                                                {
                                                    "path": "app.py",
                                                    "old_string": "VALUE = 1",
                                                    "new_string": "VALUE = 42",
                                                }
                                            ),
                                        },
                                    },
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
                headers={"content-type": "application/json"},
            )
        if step == 2:
            # Second step: another edit that we will DENY
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call-edit-deny",
                                        "type": "function",
                                        "function": {
                                            "name": "edit_file",
                                            "arguments": json.dumps(
                                                {
                                                    "path": "app.py",
                                                    "old_string": "VALUE = 42",
                                                    "new_string": "VALUE = 999",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
                headers={"content-type": "application/json"},
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Finished with VALUE = 42."},
                        "finish_reason": "stop",
                    }
                ]
            },
            headers={"content-type": "application/json"},
        )

    async def _run() -> None:
        out = io.StringIO()
        bridge = StudioBridge(
            out_stream=out,
            initial_workspace=repo,
            transport=httpx.MockTransport(handler),
            env={"HOME": str(tmp_path), "ESE_AGENT_HOME": str(tmp_path / ".ese-home")},
        )
        try:
            await bridge.dispatch_command(
                {
                    "type": "configure",
                    "endpoint": "http://mock.ese:8080/v1",
                    "model": "qwen3-coder",
                    "workspace": str(repo),
                    "mode": "agent",
                    "approval": "auto_read",
                }
            )
            await bridge.dispatch_command({"type": "send", "id": "turn-agent-1", "prompt": "Update VALUE"})

            # Wait for edit_file approval request (read_file must NOT prompt!)
            for _ in range(100):
                if "call-edit-1" in bridge._pending_approvals:
                    break
                await asyncio.sleep(0.01)
            assert "call-edit-1" in bridge._pending_approvals
            assert "call-read-1" not in bridge._pending_approvals
            bridge.handle_approve({"id": "call-edit-1", "allow": True})

            # Wait for second edit_file approval and DENY it
            for _ in range(100):
                if "call-edit-deny" in bridge._pending_approvals:
                    break
                await asyncio.sleep(0.01)
            assert "call-edit-deny" in bridge._pending_approvals
            bridge.handle_approve({"id": "call-edit-deny", "allow": False})

            assert bridge._active_turn_task is not None
            await bridge._active_turn_task
        finally:
            await bridge.client.aclose()

        # First edit applied, second denied edit NOT applied
        assert target.read_text(encoding="utf-8") == "VALUE = 42\n"

        events = _parse_events(out)
        approval_reqs = [e for e in events if e["type"] == "tool_approval_request"]
        assert [r["id"] for r in approval_reqs] == ["call-edit-1", "call-edit-deny"]
        assert approval_reqs[0]["risk"] == "write"
        assert "app.py" in approval_reqs[0]["summary"]

        results_by_id = {e["id"]: e for e in events if e["type"] == "tool_result"}
        assert results_by_id["call-read-1"]["ok"] is True
        assert results_by_id["call-edit-1"]["ok"] is True
        assert "-VALUE = 1" in results_by_id["call-edit-1"]["diff"]
        assert "+VALUE = 42" in results_by_id["call-edit-1"]["diff"]
        assert results_by_id["call-edit-deny"]["ok"] is False
        assert "declined" in results_by_id["call-edit-deny"]["output"].lower()

        # Denied call must NOT emit tool_start
        started_ids = [e["id"] for e in events if e["type"] == "tool_start"]
        assert "call-read-1" in started_ids
        assert "call-edit-1" in started_ids
        assert "call-edit-deny" not in started_ids

    asyncio.run(_run())


def test_studio_bridge_ask_all_and_autonomous_shell(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "note.txt").write_text("hello\n", encoding="utf-8")

    # 1) ask_all prompts even on read_file
    step_a = 0

    def handler_ask_all(_request: httpx.Request) -> httpx.Response:
        nonlocal step_a
        step_a += 1
        if step_a == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call-ask-read",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": json.dumps({"path": "note.txt"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
                headers={"content-type": "application/json"},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Read complete."}}]},
            headers={"content-type": "application/json"},
        )

    # 2) autonomous auto-approves safe run_shell and emits exit_code, while blocking rm -rf /
    step_b = 0

    def handler_auto(_request: httpx.Request) -> httpx.Response:
        nonlocal step_b
        step_b += 1
        if step_b == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call-shell-ok",
                                        "type": "function",
                                        "function": {
                                            "name": "run_shell",
                                            "arguments": json.dumps({"command": "echo bridge-ok"}),
                                        },
                                    },
                                    {
                                        "id": "call-shell-bad",
                                        "type": "function",
                                        "function": {
                                            "name": "run_shell",
                                            "arguments": json.dumps({"command": "rm -rf /"}),
                                        },
                                    },
                                ],
                            }
                        }
                    ]
                },
                headers={"content-type": "application/json"},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Shell verified."}}]},
            headers={"content-type": "application/json"},
        )

    async def _run() -> None:
        out_a = io.StringIO()
        b_a = StudioBridge(
            out_stream=out_a,
            initial_workspace=repo,
            transport=httpx.MockTransport(handler_ask_all),
            env={"HOME": str(tmp_path), "ESE_AGENT_HOME": str(tmp_path / ".ese-home")},
        )
        try:
            await b_a.dispatch_command(
                {"type": "configure", "workspace": str(repo), "mode": "agent", "approval": "ask_all"}
            )
            await b_a.dispatch_command({"type": "send", "id": "t-ask", "prompt": "Read note"})
            for _ in range(100):
                if "call-ask-read" in b_a._pending_approvals:
                    break
                await asyncio.sleep(0.01)
            assert "call-ask-read" in b_a._pending_approvals
            b_a.handle_approve({"id": "call-ask-read", "allow": True})
            assert b_a._active_turn_task is not None
            await b_a._active_turn_task
        finally:
            await b_a.client.aclose()

        evs_a = _parse_events(out_a)
        req_a = [e for e in evs_a if e["type"] == "tool_approval_request"]
        assert len(req_a) == 1 and req_a[0]["risk"] == "read"

        out_b = io.StringIO()
        b_b = StudioBridge(
            out_stream=out_b,
            initial_workspace=repo,
            transport=httpx.MockTransport(handler_auto),
            env={"HOME": str(tmp_path), "ESE_AGENT_HOME": str(tmp_path / ".ese-home")},
        )
        try:
            await b_b.dispatch_command(
                {"type": "configure", "workspace": str(repo), "mode": "agent", "approval": "autonomous"}
            )
            await b_b.dispatch_command({"type": "send", "id": "t-auto", "prompt": "Run echo"})
            assert b_b._active_turn_task is not None
            await b_b._active_turn_task
        finally:
            await b_b.client.aclose()

        evs_b = _parse_events(out_b)
        assert not [e for e in evs_b if e["type"] == "tool_approval_request"]
        res_b = {e["id"]: e for e in evs_b if e["type"] == "tool_result"}
        assert res_b["call-shell-ok"]["ok"] is True
        assert res_b["call-shell-ok"]["exit_code"] == 0
        assert "bridge-ok" in res_b["call-shell-ok"]["output"]
        assert res_b["call-shell-bad"]["ok"] is False
        assert "Blocked catastrophic" in res_b["call-shell-bad"]["output"]

    asyncio.run(_run())


def test_studio_bridge_swarm_memory_and_cancellation(tmp_path: Path) -> None:
    repo = tmp_path / "swarm_repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    def swarm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sys_msg = body["messages"][0]["content"]
        if "strict compact JSON only" in sys_msg:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "builders": [
                                            {
                                                "id": "t_build_1",
                                                "title": "Document calc.py",
                                                "description": "Confirm calc.py works.",
                                                "target_files": ["calc.py"],
                                            }
                                        ]
                                    }
                                ),
                            }
                        }
                    ]
                },
                headers={"content-type": "application/json"},
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Completed role step cleanly."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"completion_tokens": 10},
            },
            headers={"content-type": "application/json"},
        )

    async def _run() -> None:
        out = io.StringIO()
        bridge = StudioBridge(
            out_stream=out,
            initial_workspace=repo,
            transport=httpx.MockTransport(swarm_handler),
            env={"HOME": str(tmp_path), "ESE_AGENT_HOME": str(tmp_path / ".ese-home")},
        )
        try:
            # Memory list & clear
            bridge.memory.upsert_skill("Use pytest", "Always run pytest -q before finishing.", scope="repo")
            await bridge.dispatch_command({"type": "list_memory"})
            evs_mem = _parse_events(out)
            mem_ev = [e for e in evs_mem if e["type"] == "memory_list"][-1]
            assert len(mem_ev["items"]) >= 1
            assert mem_ev["items"][0]["title"] == "Use pytest"

            await bridge.dispatch_command({"type": "clear_memory"})
            evs_after = _parse_events(out)
            mem_after = [e for e in evs_after if e["type"] == "memory_list"][-1]
            assert mem_after["items"] == []
            ready_after = [e for e in evs_after if e["type"] == "ready"][-1]
            assert ready_after["memory_count"] == 0

            # Swarm turn
            await bridge.dispatch_command(
                {
                    "type": "configure",
                    "workspace": str(repo),
                    "mode": "swarm",
                    "swarm_workers": 2,
                }
            )
            await bridge.dispatch_command({"type": "send", "id": "turn-swarm-1", "prompt": "Audit calc.py"})
            assert bridge._active_turn_task is not None
            await bridge._active_turn_task
        finally:
            await bridge.client.aclose()

        evs = _parse_events(out)
        swarm_evs = [e for e in evs if e["type"] == "swarm_status" and e["turn_id"] == "turn-swarm-1"]
        assert len(swarm_evs) >= 2
        assert swarm_evs[-1]["progress"] == 1.0
        assert swarm_evs[-1]["phase"] == "done"
        assert len(swarm_evs[-1]["workers"]) >= 1

        swarm_done = [e for e in evs if e["type"] == "turn_done" and e["id"] == "turn-swarm-1"][-1]
        assert swarm_done["cancelled"] is False
        swarm_text = "".join(e["delta"] for e in evs if e["type"] == "content_delta" and e["id"] == "turn-swarm-1")
        assert "Swarm" in swarm_text

    asyncio.run(_run())


def test_studio_bridge_cancellation_aborts_inflight_stream(tmp_path: Path) -> None:
    started = asyncio.Event()

    class SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            started.set()
            yield b'data: {"choices":[{"delta":{"content":"Part 1"}}]}\n\n'
            await asyncio.sleep(10.0)
            yield b"data: [DONE]\n\n"

    async def slow_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=SlowStream(),
            headers={"content-type": "text/event-stream"},
        )

    async def _run() -> None:
        out = io.StringIO()
        bridge = StudioBridge(
            out_stream=out,
            initial_workspace=tmp_path,
            transport=httpx.MockTransport(slow_handler),
            env={"HOME": str(tmp_path), "ESE_AGENT_HOME": str(tmp_path / ".ese-home")},
        )
        try:
            await bridge.dispatch_command({"type": "configure", "workspace": str(tmp_path), "mode": "chat"})
            await bridge.dispatch_command({"type": "send", "id": "turn-cancel-1", "prompt": "Stream forever"})
            await asyncio.wait_for(started.wait(), timeout=2.0)
            await asyncio.sleep(0.05)
            await bridge.dispatch_command({"type": "cancel"})
            assert bridge._active_turn_task is not None
            await asyncio.wait_for(bridge._active_turn_task, timeout=2.0)
        finally:
            await bridge.client.aclose()

        evs = _parse_events(out)
        done = [e for e in evs if e["type"] == "turn_done" and e["id"] == "turn-cancel-1"][-1]
        assert done["cancelled"] is True
        assert not [e for e in evs if e["type"] == "error" and e["id"] == "turn-cancel-1"]

    asyncio.run(_run())


def test_cli_studio_json_ndjson_subprocess_roundtrip(tmp_path: Path) -> None:
    import site

    agent_dir = Path(__file__).resolve().parents[1]
    ws = tmp_path / "proj dir"
    ws.mkdir()

    py_paths = [str(agent_dir)]
    user_site = site.getusersitepackages()
    if user_site:
        py_paths.append(user_site)
    if os.environ.get("PYTHONPATH"):
        py_paths.append(os.environ["PYTHONPATH"])

    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(py_paths),
        "HOME": str(tmp_path),
        "ESE_AGENT_HOME": str(tmp_path / ".ese-home"),
        "PYTHONUTF8": "1",
    }
    commands = "\n".join(
        [
            json.dumps(
                {
                    "type": "configure",
                    "endpoint": "http://127.0.0.1:8080/v1",
                    "workspace": str(ws),
                    "mode": "agent",
                    "approval": "auto_read",
                }
            ),
            json.dumps({"type": "list_memory"}),
            json.dumps({"type": "shutdown"}),
        ]
    ) + "\n"

    proc = subprocess.run(
        [sys.executable, "-m", "ese_agent", "agent", "--studio-json"],
        input=commands,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "\x1b[" not in proc.stdout  # Zero ANSI escape sequences
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    event_types = [e["type"] for e in events]
    assert event_types[0] == "ready"
    assert "memory_list" in event_types
    ready_events = [e for e in events if e["type"] == "ready"]
    assert Path(ready_events[-1]["workspace"]) == ws.resolve()
