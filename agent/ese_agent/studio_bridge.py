"""UTF-8 NDJSON stdio bridge between ESE Studio Desktop and the ESE Agent runtime.

Protocol (strictly 1 JSON object per line on stdin/stdout, UTF-8, zero ANSI):
- Commands (stdin):
    configure, send, approve, cancel, clear, list_memory, clear_memory, shutdown
- Events (stdout):
    ready, turn_start, thinking_delta, content_delta, tool_approval_request,
    tool_start, tool_result, swarm_status, memory_list, turn_done, error
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, TextIO

import httpx

from ese_agent import __version__
from ese_agent.config import AgentConfig, normalize_base_url
from ese_agent.core.agent import AgentLoop
from ese_agent.ese.client import ESEClient, StreamChunk
from ese_agent.ese.slot_pool import SlotPool
from ese_agent.memory.store import MemoryStore
from ese_agent.swarm.blackboard import BlackboardSnapshot
from ese_agent.swarm.coordinator import SwarmCoordinator
from ese_agent.tools.registry import ToolExecutionResult

VALID_MODES = frozenset({"agent", "swarm", "chat"})
VALID_APPROVALS = frozenset({"auto_read", "ask_all", "autonomous"})

_OPEN_THINK = "<think>"
_CLOSE_THINK = "</think>"
_OPEN_TOOL_CALL = "<tool_call>"
_CLOSE_TOOL_CALL = "</tool_call>"


def strip_windows_verbatim_prefix(raw: str) -> str:
    """Remove Windows extended-length prefixes (`\\\\?\\` / `\\\\?\\UNC\\`) cleanly."""
    text = (raw or "").strip()
    if len(text) >= 8 and text[:8].lower() == "\\\\?\\unc\\":
        return "\\\\" + text[8:]
    if text.startswith("\\\\?\\"):
        return text[4:]
    return text


def configure_utf8_stdio() -> None:
    """Force UTF-8 with replacement fallback on stdin/stdout/stderr across platforms."""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def approval_to_registry_mode(approval: str) -> str:
    """Map Studio approval policy to `ToolRegistry.mode`."""
    norm = (approval or "auto_read").strip().lower()
    if norm == "autonomous":
        return "yolo"
    if norm == "ask_all":
        return "ask-all"
    return "safe"


def permission_to_risk(permission: str) -> str:
    """Map `ToolDef.permission` to Studio risk badge (`read` | `write` | `exec`)."""
    if permission == "read":
        return "read"
    if permission == "write":
        return "write"
    return "exec"


def summarize_tool_call(tool_name: str, args: dict[str, Any]) -> str:
    """Produce a concise human-readable summary of a pending tool call."""
    if tool_name == "read_file":
        return f"Read {args.get('path', '')}".strip()
    if tool_name in ("edit_file", "multi_edit"):
        return f"Edit {args.get('path', '')}".strip()
    if tool_name == "write_file":
        return f"Write {args.get('path', '')}".strip()
    if tool_name == "run_shell":
        cmd = str(args.get("command") or "").strip().replace("\n", " ")
        return f"Run shell: {cmd[:140]}"
    if tool_name == "bg_job":
        return f"Background job {args.get('action', '')} {args.get('job_id', '')}".strip()
    if tool_name == "run_verifier":
        cmd = str(args.get("command") or "auto-detect").strip()
        return f"Run verifier: {cmd[:140]}"
    if tool_name == "grep_search":
        return f"Search '{args.get('pattern', '')}' in {args.get('path', '.')}"
    if tool_name == "find_files":
        return f"Find '{args.get('pattern', '*')}' in {args.get('path', '.')}"
    if tool_name == "repo_map":
        return f"Map repository symbols in {args.get('path', '.')}"
    if tool_name == "git_status":
        return "Inspect git status"
    if tool_name == "git_diff":
        target = str(args.get("path") or "").strip()
        return f"Inspect git diff {target}".strip()
    if tool_name == "git_checkpoint":
        action = str(args.get("action") or "create")
        label = str(args.get("label") or "")
        return f"Git checkpoint ({action}) {label}".strip()
    if tool_name == "web_fetch":
        return f"Fetch {args.get('url', '')}".strip()
    preview = ", ".join(f"{k}={str(v)[:40]}" for k, v in list(args.items())[:3])
    return f"{tool_name}({preview})" if preview else tool_name


def _partial_tag_suffix_len(text: str, tag: str) -> int:
    """Return length of the longest suffix of `text` that is a proper prefix of `tag`."""
    low = text.lower()
    max_len = min(len(low), len(tag) - 1)
    for size in range(max_len, 0, -1):
        if low.endswith(tag[:size]):
            return size
    return 0


class ThinkStreamSplitter:
    """Incremental parser routing `<think>...</think>` spans to thinking deltas.

    When `suppress_tool_call_tags=True` (agent mode), inline fallback
    `<tool_call>...</tool_call>` XML blocks are withheld from streamed prose
    so structured tool cards are rendered cleanly instead of raw JSON markup.
    """

    def __init__(self, *, suppress_tool_call_tags: bool = False) -> None:
        self._suppress_tool_calls = suppress_tool_call_tags
        self._state = "content"  # "content" | "think" | "tool_call"
        self._buf = ""

    def feed(self, content: str, explicit_reasoning: str = "") -> tuple[str, str]:
        """Consume a chunk and return `(thinking_delta, content_delta)`."""
        think_parts: list[str] = []
        content_parts: list[str] = []
        if explicit_reasoning:
            think_parts.append(explicit_reasoning)

        if content:
            self._buf += content
            while self._buf:
                low = self._buf.lower()
                if self._state == "think":
                    idx = low.find(_CLOSE_THINK)
                    if idx >= 0:
                        if idx > 0:
                            think_parts.append(self._buf[:idx])
                        self._buf = self._buf[idx + len(_CLOSE_THINK) :]
                        self._state = "content"
                        continue
                    keep = _partial_tag_suffix_len(self._buf, _CLOSE_THINK)
                    emit_len = len(self._buf) - keep
                    if emit_len > 0:
                        think_parts.append(self._buf[:emit_len])
                        self._buf = self._buf[emit_len:]
                    break
                if self._state == "tool_call":
                    idx = low.find(_CLOSE_TOOL_CALL)
                    if idx >= 0:
                        self._buf = self._buf[idx + len(_CLOSE_TOOL_CALL) :]
                        self._state = "content"
                        continue
                    keep = _partial_tag_suffix_len(self._buf, _CLOSE_TOOL_CALL)
                    if keep > 0:
                        self._buf = self._buf[-keep:]
                    else:
                        self._buf = ""
                    break

                think_idx = low.find(_OPEN_THINK)
                tc_idx = low.find(_OPEN_TOOL_CALL) if self._suppress_tool_calls else -1
                matches = [
                    (pos, state, tag_len)
                    for pos, state, tag_len in (
                        (think_idx, "think", len(_OPEN_THINK)),
                        (tc_idx, "tool_call", len(_OPEN_TOOL_CALL)),
                    )
                    if pos >= 0
                ]
                if matches:
                    pos, next_state, tag_len = min(matches, key=lambda item: item[0])
                    if pos > 0:
                        content_parts.append(self._buf[:pos])
                    self._buf = self._buf[pos + tag_len :]
                    self._state = next_state
                    continue

                keep = _partial_tag_suffix_len(self._buf, _OPEN_THINK)
                if self._suppress_tool_calls:
                    keep = max(keep, _partial_tag_suffix_len(self._buf, _OPEN_TOOL_CALL))
                emit_len = len(self._buf) - keep
                if emit_len > 0:
                    content_parts.append(self._buf[:emit_len])
                    self._buf = self._buf[emit_len:]
                break

        return "".join(think_parts), "".join(content_parts)

    def flush(self) -> tuple[str, str]:
        """Flush any buffered partial text at end of stream and reset state."""
        rem = self._buf
        state = self._state
        self._buf = ""
        self._state = "content"
        if not rem:
            return "", ""
        if state == "think":
            return rem, ""
        if state == "tool_call":
            return "", ""
        return "", rem


def serialize_swarm_snapshot(turn_id: str, snap: BlackboardSnapshot) -> dict[str, Any]:
    """Convert a `BlackboardSnapshot` into the Studio `swarm_status` event payload."""
    tasks_total = len(snap.tasks)
    tasks_done = sum(1 for t in snap.tasks if t.status == "done")
    if snap.status == "done":
        progress = 1.0
    elif tasks_total > 0:
        progress = round(tasks_done / tasks_total, 3)
    else:
        progress = 0.0

    if snap.status in ("done", "failed", "cancelled"):
        phase = snap.status
    else:
        active_roles = {t.role for t in snap.tasks if t.status == "in_progress"}
        if "reviewer" in active_roles:
            phase = "reviewing"
        elif "verifier" in active_roles:
            phase = "verifying"
        elif "builder" in active_roles:
            phase = "building"
        elif "scout" in active_roles:
            phase = "scouting"
        elif tasks_total > 0:
            phase = "running"
        else:
            phase = "planning"

    workers = [
        {
            "name": w.name,
            "role": w.role,
            "slot_id": w.slot_id,
            "status": w.status,
            "current_task": w.current_task,
            "current_tool": w.current_tool,
            "tok_s": round(float(w.tok_s), 1),
            "tokens": int(w.tokens),
            "last_output": w.last_output,
        }
        for w in snap.workers
    ]
    board = [
        {
            "id": m.id,
            "sender": m.sender,
            "recipient": m.recipient,
            "body": m.body,
            "task_id": m.task_id,
            "created_at": m.created_at,
        }
        for m in snap.messages[-30:]
    ]
    tasks = [
        {
            "id": t.id,
            "title": t.title,
            "role": t.role,
            "owner": t.owner,
            "status": t.status,
        }
        for t in snap.tasks
    ]
    return {
        "type": "swarm_status",
        "turn_id": turn_id,
        "workers": workers,
        "board": board,
        "tasks": tasks,
        "progress": progress,
        "phase": phase,
    }


class StudioBridge:
    """Stateful NDJSON stdio bridge for ESE Studio Desktop."""

    def __init__(
        self,
        *,
        in_stream: TextIO | None = None,
        out_stream: TextIO | None = None,
        err_stream: TextIO | None = None,
        initial_workspace: Path | str | None = None,
        initial_endpoint: str | None = None,
        initial_model: str | None = None,
        initial_api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        client_factory: Callable[[str, str, str], ESEClient] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self._in = in_stream if in_stream is not None else sys.stdin
        self._out = out_stream if out_stream is not None else sys.stdout
        self._err = err_stream if err_stream is not None else sys.stderr
        self._write_lock = threading.Lock()
        self._transport = transport
        self._client_factory = client_factory
        self._env = env

        ws = Path(strip_windows_verbatim_prefix(str(initial_workspace))).expanduser() if initial_workspace else Path.cwd()
        if not ws.is_dir():
            ws = Path.cwd()
        self.workspace: Path = ws.resolve()

        self.config: AgentConfig = AgentConfig.load(
            cwd=self.workspace,
            overrides={
                "endpoint": initial_endpoint,
                "model": initial_model,
                "api_key": initial_api_key,
                "mode": "safe",
            },
            env=self._env,
        )
        self.endpoint: str = self.config.endpoint
        self.model: str = self.config.model_id
        self.api_key: str = self.config.api_key
        self.mode: str = "agent"  # agent | swarm | chat
        self.approval: str = "auto_read"  # auto_read | ask_all | autonomous
        self.swarm_workers: int = 4

        self.client: ESEClient = self._make_client()
        self.slot_pool: SlotPool = SlotPool(max(4, self.config.concurrent_sessions))
        self.memory: MemoryStore = self._make_memory(self.workspace)
        self.agent_loop: AgentLoop | None = None
        self.chat_messages: list[dict[str, Any]] = []

        self._loop: asyncio.AbstractEventLoop | None = None
        self._cancel_event = threading.Event()
        self._shutdown_requested = threading.Event()
        self._active_turn_task: asyncio.Task[None] | None = None
        self._active_turn_id: str = ""
        self._active_coordinator: SwarmCoordinator | None = None
        self._pending_approvals: dict[str, asyncio.Future[bool]] = {}
        self._turn_seq: int = 0
        self._current_tool_call_id: str = ""

    # ------------------------------------------------------------------
    # Low-level IO helpers
    # ------------------------------------------------------------------

    def emit(self, payload: dict[str, Any]) -> None:
        """Write one UTF-8 JSON line to stdout with immediate flush."""
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self._write_lock:
            self._out.write(line + "\n")
            self._out.flush()

    def _log_debug(self, message: str) -> None:
        try:
            self._err.write(f"[ese-studio-bridge] {message}\n")
            self._err.flush()
        except Exception:
            pass

    def _make_client(self) -> ESEClient:
        if self._client_factory is not None:
            return self._client_factory(self.endpoint, self.api_key, self.model)
        return ESEClient(
            self.endpoint,
            api_key=self.api_key,
            default_model=self.model,
            transport=self._transport,
        )

    def _make_memory(self, workspace: Path) -> MemoryStore:
        return MemoryStore(
            workspace,
            global_db=self.config.global_memory_db,
            repo_db=workspace / ".ese-agent" / "memory.db",
        )

    def _serialize_memory_items(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for s in self.memory.list_skills(limit=60):
            items.append(
                {
                    "id": f"skill:{s.scope}:{s.id}",
                    "kind": "skill",
                    "scope": s.scope,
                    "title": s.title,
                    "detail": s.rule_text,
                    "confidence": round(float(s.confidence), 2),
                    "hits": int(s.hit_count),
                    "updated_at": float(s.updated_at),
                }
            )
        for rf in self.memory.list_reflexes(limit=30):
            detail = rf.fix_summary
            if rf.fix_command:
                detail = f"{detail} (cmd: {rf.fix_command})"
            items.append(
                {
                    "id": f"reflex:{rf.scope}:{rf.id}",
                    "kind": "reflex",
                    "scope": rf.scope,
                    "title": rf.command_pattern or "Error reflex",
                    "detail": detail,
                    "confidence": 1.0,
                    "hits": int(rf.verified_count),
                    "updated_at": float(rf.last_seen),
                }
            )
        for ep in self.memory.search_episodes("", limit=20):
            items.append(
                {
                    "id": f"episode:{ep.scope}:{ep.id}",
                    "kind": "episode",
                    "scope": ep.scope,
                    "title": ep.goal[:100],
                    "detail": ep.summary or f"Outcome: {ep.outcome}",
                    "confidence": 1.0 if ep.outcome == "done" else 0.5,
                    "hits": 1,
                    "updated_at": float(ep.created_at),
                }
            )
        return items

    def _memory_count(self) -> int:
        stats = self.memory.stats()
        return int(stats.get("total_skills", 0)) + int(stats.get("reflexes", 0)) + int(stats.get("episodes", 0))

    def _emit_ready(self) -> None:
        self.emit(
            {
                "type": "ready",
                "version": __version__,
                "workspace": str(self.workspace),
                "endpoint": f"{self.endpoint.rstrip('/')}/v1",
                "mode": self.mode,
                "memory_count": self._memory_count(),
            }
        )

    def _ensure_agent_loop(self) -> AgentLoop:
        if self.agent_loop is not None:
            return self.agent_loop
        self.config.endpoint = self.endpoint
        self.config.api_key = self.api_key
        self.config.model_id = self.model
        self.config.cwd = self.workspace
        self.config.repo_root = self.workspace
        self.config.mode = approval_to_registry_mode(self.approval)
        self.agent_loop = AgentLoop(
            self.config,
            self.client,
            slot_pool=self.slot_pool,
            memory_store=self.memory,
            confirm_fn=self._confirm_tool_call,
        )
        return self.agent_loop

    async def _confirm_tool_call(
        self,
        tool_name: str,
        args: dict[str, Any],
        permission: str,
    ) -> bool:
        if self._cancel_event.is_set():
            return False
        loop = asyncio.get_running_loop()
        call_id = self._current_tool_call_id or (
            self.agent_loop.current_tool_call_id if self.agent_loop is not None else ""
        )
        if not call_id:
            call_id = f"call-{int(time.time() * 1000)}"
        fut: asyncio.Future[bool] = loop.create_future()
        self._pending_approvals[call_id] = fut
        self.emit(
            {
                "type": "tool_approval_request",
                "id": call_id,
                "turn_id": self._active_turn_id,
                "tool": tool_name,
                "args": args,
                "summary": summarize_tool_call(tool_name, args),
                "risk": permission_to_risk(permission),
            }
        )
        try:
            decision = await fut
            return bool(decision)
        except asyncio.CancelledError:
            raise
        finally:
            self._pending_approvals.pop(call_id, None)

    # ------------------------------------------------------------------
    # Command Handlers
    # ------------------------------------------------------------------

    async def handle_configure(self, cmd: dict[str, Any]) -> None:
        raw_endpoint = cmd.get("endpoint")
        raw_model = cmd.get("model")
        raw_api_key = cmd.get("api_key")
        raw_workspace = cmd.get("workspace")
        raw_mode = cmd.get("mode")
        raw_approval = cmd.get("approval")
        raw_workers = cmd.get("swarm_workers")

        client_dirty = False
        workspace_dirty = False

        if isinstance(raw_endpoint, str) and raw_endpoint.strip():
            new_ep = normalize_base_url(raw_endpoint)
            if new_ep != self.endpoint:
                self.endpoint = new_ep
                client_dirty = True

        if isinstance(raw_model, str):
            new_model = raw_model.strip()
            if new_model != self.model:
                self.model = new_model
                client_dirty = True

        if isinstance(raw_api_key, str):
            new_key = raw_api_key.strip() or "ese-local"
            if new_key != self.api_key:
                self.api_key = new_key
                client_dirty = True

        if isinstance(raw_workspace, str) and raw_workspace.strip():
            cleaned = strip_windows_verbatim_prefix(raw_workspace)
            candidate = Path(cleaned).expanduser()
            if candidate.is_dir():
                resolved = candidate.resolve()
                if resolved != self.workspace:
                    self.workspace = resolved
                    workspace_dirty = True
            else:
                self.emit(
                    {
                        "type": "error",
                        "id": "",
                        "message": f"Workspace directory does not exist: {cleaned}",
                    }
                )

        if isinstance(raw_mode, str) and raw_mode.strip().lower() in VALID_MODES:
            self.mode = raw_mode.strip().lower()

        if isinstance(raw_approval, str) and raw_approval.strip().lower() in VALID_APPROVALS:
            self.approval = raw_approval.strip().lower()

        if raw_workers is not None:
            try:
                self.swarm_workers = max(1, min(8, int(raw_workers)))
            except (TypeError, ValueError):
                pass

        if workspace_dirty:
            self.config = AgentConfig.load(
                cwd=self.workspace,
                overrides={
                    "endpoint": self.endpoint,
                    "model": self.model,
                    "api_key": self.api_key,
                    "mode": approval_to_registry_mode(self.approval),
                    "swarm_max_workers": self.swarm_workers,
                },
                env=self._env,
            )
            self.config.cwd = self.workspace
            self.config.repo_root = self.workspace
            self.memory = self._make_memory(self.workspace)
            self.agent_loop = None

        if client_dirty:
            old_client = self.client
            self.client = self._make_client()
            if self.agent_loop is not None:
                self.agent_loop.client = self.client
                self.agent_loop.config.endpoint = self.endpoint
                self.agent_loop.config.model_id = self.model
                self.agent_loop.config.api_key = self.api_key
            try:
                await old_client.aclose()
            except Exception:
                pass

        reg_mode = approval_to_registry_mode(self.approval)
        self.config.mode = reg_mode
        self.config.swarm_max_workers = self.swarm_workers
        if self.agent_loop is not None:
            self.agent_loop.set_mode(reg_mode)

        self._emit_ready()

    def handle_approve(self, cmd: dict[str, Any]) -> None:
        call_id = str(cmd.get("id") or "").strip()
        allow = bool(cmd.get("allow", False))
        fut = self._pending_approvals.get(call_id)
        if fut is not None and not fut.done():
            fut.set_result(allow)

    def handle_cancel(self) -> None:
        self._cancel_event.set()
        if self._active_coordinator is not None:
            try:
                self._active_coordinator.cancel()
            except Exception:
                pass
        for fut in list(self._pending_approvals.values()):
            if not fut.done():
                fut.cancel()
        if self._active_turn_task is not None and not self._active_turn_task.done():
            self._active_turn_task.cancel()

    async def handle_clear(self) -> None:
        self.handle_cancel()
        if self._active_turn_task is not None and not self._active_turn_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(self._active_turn_task), timeout=1.0)
            except Exception:
                pass
        self.chat_messages.clear()
        if self.agent_loop is not None:
            self.agent_loop.reset_session()
        self._emit_ready()

    def handle_list_memory(self) -> None:
        self.emit({"type": "memory_list", "items": self._serialize_memory_items()})

    def handle_clear_memory(self) -> None:
        self.memory.clear_all()
        if self.agent_loop is not None:
            self.agent_loop.harness.sync_memory_md(self.memory)
        self.emit({"type": "memory_list", "items": []})
        self._emit_ready()

    # ------------------------------------------------------------------
    # Turn Execution (chat / agent / swarm)
    # ------------------------------------------------------------------

    def start_turn(self, cmd: dict[str, Any]) -> None:
        prompt = str(cmd.get("prompt") or "").strip()
        self._turn_seq += 1
        turn_id = str(cmd.get("id") or f"turn-{self._turn_seq}").strip()
        if not prompt:
            self.emit({"type": "error", "id": turn_id, "message": "Prompt cannot be empty."})
            return
        if self._active_turn_task is not None and not self._active_turn_task.done():
            self.emit(
                {
                    "type": "error",
                    "id": turn_id,
                    "message": "Another turn is already running. Cancel it before sending a new prompt.",
                }
            )
            return

        self._cancel_event.clear()
        self._active_turn_id = turn_id
        self._active_turn_task = asyncio.create_task(self._run_turn(turn_id, prompt))

    async def _run_turn(self, turn_id: str, prompt: str) -> None:
        mode = self.mode
        t0 = time.perf_counter()
        tokens = 0
        tok_per_sec = 0.0
        cancelled = False

        self.emit({"type": "turn_start", "id": turn_id, "mode": mode})
        try:
            if mode == "chat":
                tokens, tok_per_sec = await self._run_chat_turn(turn_id, prompt)
            elif mode == "swarm":
                tokens, tok_per_sec = await self._run_swarm_turn(turn_id, prompt)
            else:
                tokens, tok_per_sec = await self._run_agent_turn(turn_id, prompt)
        except asyncio.CancelledError:
            cancelled = True
        except Exception as exc:
            if self._cancel_event.is_set():
                cancelled = True
            else:
                self._log_debug(f"turn {turn_id} failed: {exc!r}")
                self.emit({"type": "error", "id": turn_id, "message": str(exc)})
        finally:
            self._active_coordinator = None
            elapsed_s = round(max(0.0, time.perf_counter() - t0), 3)
            if self._cancel_event.is_set():
                cancelled = True
            self.emit(
                {
                    "type": "turn_done",
                    "id": turn_id,
                    "tokens": int(tokens),
                    "tok_per_sec": round(float(tok_per_sec), 1),
                    "elapsed_s": elapsed_s,
                    "cancelled": cancelled,
                }
            )
            self._active_turn_id = ""
            self._current_tool_call_id = ""

    async def _run_chat_turn(self, turn_id: str, prompt: str) -> tuple[int, float]:
        self.chat_messages.append({"role": "user", "content": prompt})
        splitter = ThinkStreamSplitter()
        collected_content: list[str] = []
        usage: dict[str, Any] = {}
        timings: dict[str, Any] = {}
        t0 = time.perf_counter()

        try:
            async for chunk in self.client.chat_stream(
                self.chat_messages,
                model=self.model or self.client.default_model,
                tools=None,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                cache_prompt=True,
            ):
                if self._cancel_event.is_set():
                    raise asyncio.CancelledError("Chat turn cancelled")
                think_d, cont_d = splitter.feed(chunk.content, chunk.reasoning)
                if think_d:
                    self.emit({"type": "thinking_delta", "id": turn_id, "delta": think_d})
                if cont_d:
                    collected_content.append(cont_d)
                    self.emit({"type": "content_delta", "id": turn_id, "delta": cont_d})
                if chunk.usage:
                    usage.update(chunk.usage)
                if chunk.timings:
                    timings.update(chunk.timings)

            think_tail, cont_tail = splitter.flush()
            if think_tail:
                self.emit({"type": "thinking_delta", "id": turn_id, "delta": think_tail})
            if cont_tail:
                collected_content.append(cont_tail)
                self.emit({"type": "content_delta", "id": turn_id, "delta": cont_tail})
        except asyncio.CancelledError:
            partial = "".join(collected_content).strip()
            if partial:
                self.chat_messages.append({"role": "assistant", "content": partial})
            raise

        answer = "".join(collected_content)
        self.chat_messages.append({"role": "assistant", "content": answer})

        elapsed = max(1e-6, time.perf_counter() - t0)
        comp_tokens = int(
            usage.get("completion_tokens")
            or timings.get("predicted_n")
            or max(0, len(answer) // 4)
        )
        tps = float(
            timings.get("predicted_per_second")
            or (comp_tokens / elapsed if comp_tokens > 0 else 0.0)
        )
        return comp_tokens, tps

    async def _run_agent_turn(self, turn_id: str, prompt: str) -> tuple[int, float]:
        agent = self._ensure_agent_loop()
        splitter = ThinkStreamSplitter(suppress_tool_call_tags=True)
        emitted_any_content = False

        def _on_chunk(chunk: StreamChunk) -> None:
            nonlocal emitted_any_content
            if self._cancel_event.is_set():
                raise asyncio.CancelledError("Agent turn cancelled")
            think_d, cont_d = splitter.feed(chunk.content, chunk.reasoning)
            if think_d:
                self.emit({"type": "thinking_delta", "id": turn_id, "delta": think_d})
            if cont_d:
                emitted_any_content = True
                self.emit({"type": "content_delta", "id": turn_id, "delta": cont_d})
            if chunk.finish_reason:
                t_tail, c_tail = splitter.flush()
                if t_tail:
                    self.emit({"type": "thinking_delta", "id": turn_id, "delta": t_tail})
                if c_tail:
                    emitted_any_content = True
                    self.emit({"type": "content_delta", "id": turn_id, "delta": c_tail})

        def _on_tool_start(_name: str, _args: dict[str, Any]) -> None:
            self._current_tool_call_id = agent.current_tool_call_id

        def _on_tool_approved(call_id: str, name: str, args: dict[str, Any]) -> None:
            self._current_tool_call_id = call_id
            self.emit(
                {
                    "type": "tool_start",
                    "id": call_id,
                    "turn_id": turn_id,
                    "tool": name,
                    "args": args,
                }
            )

        def _on_tool_end(res: ToolExecutionResult) -> None:
            call_id = self._current_tool_call_id or agent.current_tool_call_id
            self.emit(
                {
                    "type": "tool_result",
                    "id": call_id,
                    "turn_id": turn_id,
                    "tool": res.tool_name,
                    "ok": bool(res.ok),
                    "output": res.output,
                    "diff": res.diff or "",
                    "exit_code": res.exit_code,
                }
            )

        prev_mem_count = self._memory_count()
        res = await agent.run_turn(
            prompt,
            on_chunk=_on_chunk,
            on_tool_start=_on_tool_start,
            on_tool_approved=_on_tool_approved,
            on_tool_end=_on_tool_end,
            cancel_check=self._cancel_event.is_set,
        )

        t_tail, c_tail = splitter.flush()
        if t_tail:
            self.emit({"type": "thinking_delta", "id": turn_id, "delta": t_tail})
        if c_tail:
            emitted_any_content = True
            self.emit({"type": "content_delta", "id": turn_id, "delta": c_tail})
        if not emitted_any_content and res.content:
            self.emit({"type": "content_delta", "id": turn_id, "delta": res.content})

        if self._memory_count() != prev_mem_count:
            self.emit({"type": "memory_list", "items": self._serialize_memory_items()})

        return res.completion_tokens, res.decode_tok_s

    async def _run_swarm_turn(self, turn_id: str, prompt: str) -> tuple[int, float]:
        swarm_slots = SlotPool(max(4, self.swarm_workers + 2))

        def _on_update(snap: BlackboardSnapshot) -> None:
            self.emit(serialize_swarm_snapshot(turn_id, snap))

        coord = SwarmCoordinator(
            self.workspace,
            self.client,
            swarm_slots,
            model=self.model or self.client.default_model,
            memory_store=self.memory,
            max_builders=self.swarm_workers,
            use_worktrees=False,
            on_update=_on_update,
        )
        self._active_coordinator = coord
        self.emit(
            {
                "type": "swarm_status",
                "turn_id": turn_id,
                "workers": [],
                "board": [],
                "tasks": [],
                "progress": 0.0,
                "phase": "planning",
            }
        )

        outcome = await coord.run_swarm(prompt)
        if self._cancel_event.is_set():
            raise asyncio.CancelledError("Swarm turn cancelled")

        self.emit(serialize_swarm_snapshot(turn_id, outcome.snapshot))

        summary_parts = [outcome.summary]
        if outcome.edited_files:
            summary_parts.append("\nEdited files:\n" + "\n".join(f"- {f}" for f in outcome.edited_files))
        final_text = "\n".join(summary_parts).strip()
        if final_text:
            self.emit({"type": "content_delta", "id": turn_id, "delta": final_text})

        total_tokens = sum(int(w.tokens) for w in outcome.snapshot.workers)
        agg_tps = sum(float(w.tok_s) for w in outcome.snapshot.workers if w.tok_s > 0)
        if agg_tps <= 0 and total_tokens > 0 and outcome.wall_s > 0:
            agg_tps = total_tokens / outcome.wall_s
        return total_tokens, agg_tps

    # ------------------------------------------------------------------
    # Main Concurrent Stdin / Async Event Loop
    # ------------------------------------------------------------------

    async def dispatch_command(self, cmd: dict[str, Any]) -> bool:
        """Process a single parsed JSON command. Returns False on shutdown."""
        ctype = str(cmd.get("type") or "").strip().lower()
        if ctype == "shutdown":
            self._shutdown_requested.set()
            self.handle_cancel()
            return False
        if ctype == "configure":
            await self.handle_configure(cmd)
        elif ctype == "send":
            self.start_turn(cmd)
        elif ctype == "approve":
            self.handle_approve(cmd)
        elif ctype == "cancel":
            self.handle_cancel()
        elif ctype == "clear":
            await self.handle_clear()
        elif ctype == "list_memory":
            self.handle_list_memory()
        elif ctype == "clear_memory":
            self.handle_clear_memory()
        else:
            self.emit(
                {
                    "type": "error",
                    "id": str(cmd.get("id") or ""),
                    "message": f"Unknown bridge command type: {ctype or '(empty)'}",
                }
            )
        return True

    async def run(self) -> int:
        """Run the NDJSON bridge loop until EOF or `shutdown`."""
        self._loop = asyncio.get_running_loop()
        cmd_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        parse_errors: queue.Queue[str] = queue.Queue()

        def _stdin_reader() -> None:
            loop = self._loop
            assert loop is not None
            try:
                while not self._shutdown_requested.is_set():
                    raw_line = self._in.readline()
                    if raw_line == "":
                        break
                    text = raw_line.strip()
                    if not text:
                        continue
                    try:
                        parsed = json.loads(text)
                    except json.JSONDecodeError as exc:
                        parse_errors.put(f"Invalid JSON command: {exc}")
                        loop.call_soon_threadsafe(cmd_queue.put_nowait, {"type": "__parse_error__"})
                        continue
                    if not isinstance(parsed, dict):
                        parse_errors.put("Command payload must be a JSON object.")
                        loop.call_soon_threadsafe(cmd_queue.put_nowait, {"type": "__parse_error__"})
                        continue

                    # Fast-path cancel & approve immediately so active turns unblock with zero lag
                    ctype = str(parsed.get("type") or "").strip().lower()
                    if ctype == "cancel":
                        self._cancel_event.set()
                        loop.call_soon_threadsafe(self.handle_cancel)
                        continue
                    if ctype == "approve":
                        loop.call_soon_threadsafe(self.handle_approve, parsed)
                        continue
                    if ctype == "shutdown":
                        self._shutdown_requested.set()
                        self._cancel_event.set()
                        loop.call_soon_threadsafe(self.handle_cancel)
                        loop.call_soon_threadsafe(cmd_queue.put_nowait, parsed)
                        break

                    loop.call_soon_threadsafe(cmd_queue.put_nowait, parsed)
            except Exception as exc:
                self._log_debug(f"stdin reader error: {exc!r}")
            finally:
                try:
                    loop.call_soon_threadsafe(cmd_queue.put_nowait, None)
                except Exception:
                    pass

        self._emit_ready()
        reader = threading.Thread(target=_stdin_reader, name="ese-studio-stdin", daemon=True)
        reader.start()

        try:
            while True:
                item = await cmd_queue.get()
                if item is None:
                    break
                if item.get("type") == "__parse_error__":
                    while not parse_errors.empty():
                        self.emit({"type": "error", "id": "", "message": parse_errors.get_nowait()})
                    continue
                keep_running = await self.dispatch_command(item)
                if not keep_running:
                    break
        finally:
            self._shutdown_requested.set()
            self.handle_cancel()
            if self._active_turn_task is not None and not self._active_turn_task.done():
                try:
                    await asyncio.wait_for(self._active_turn_task, timeout=2.0)
                except Exception:
                    pass
            try:
                await self.client.aclose()
            except Exception:
                pass
        return 0


def run_studio_bridge(
    *,
    endpoint: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    workspace: str | Path | None = None,
) -> int:
    """Entrypoint for `ese agent --studio-json`."""
    configure_utf8_stdio()
    # Prevent Rich / ANSI color env vars from ever interfering with child output formatting
    os.environ.setdefault("NO_COLOR", "1")
    bridge = StudioBridge(
        initial_workspace=workspace,
        initial_endpoint=endpoint,
        initial_model=model,
        initial_api_key=api_key,
    )
    try:
        return asyncio.run(bridge.run())
    except KeyboardInterrupt:
        return 0
