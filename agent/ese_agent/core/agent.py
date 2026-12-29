"""Main ESE-native autonomous agent loop with immutable KV-prefix, streaming, auto-compaction, and continuous learning."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ese_agent.config import AgentConfig
from ese_agent.core.parser import parse_fallback_tool_calls, split_reasoning_and_content
from ese_agent.core.session import SessionRecord, SessionStore
from ese_agent.ese.client import ChatResponse, ESEClient, StreamChunk
from ese_agent.ese.hibernate import GPUHandoffManager
from ese_agent.ese.slot_pool import SlotPool, hash_prefix
from ese_agent.ese.telemetry import TelemetryPoller
from ese_agent.harness.reflector import ExperienceReflector
from ese_agent.harness.surface import HarnessSurface
from ese_agent.memory.distiller import DistillReport, MemoryDistiller, TurnTrace
from ese_agent.memory.store import MemoryStore
from ese_agent.tools.files import register_file_tools
from ese_agent.tools.git_tools import CheckpointManager, register_git_tools
from ese_agent.tools.gpu_handoff import GPU_HANDOFF_SYSTEM_GUIDANCE, register_gpu_handoff_tools
from ese_agent.tools.registry import ConfirmFn, ToolExecutionResult, ToolRegistry
from ese_agent.tools.shell import ShellExecutor, register_shell_tools
from ese_agent.tools.verify import register_verify_tools
from ese_agent.tools.web import register_web_tools


BASE_SYSTEM_PROMPT = (
    "You are ESE Agent, a local-first systems coding agent running on Expert Streaming Engine (ESE). "
    "Use workspace tools directly to inspect code, apply minimal verified edits, and run tests before claiming success. "
    "Read files before modifying them, keep diffs tight, preserve existing conventions, and report exact commands and outcomes."
)


@dataclass
class AgentTurnResult:
    content: str
    reasoning: str
    tool_calls_executed: list[dict[str, Any]] = field(default_factory=list)
    edited_files: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    decode_tok_s: float = 0.0
    wall_s: float = 0.0
    distill_report: DistillReport | None = None
    verified_passed: bool | None = None


class AgentLoop:
    """Single-agent interactive & one-shot execution loop optimized for ESE KV-prefix reuse."""

    def __init__(
        self,
        config: AgentConfig,
        client: ESEClient,
        *,
        slot_pool: SlotPool | None = None,
        telemetry: TelemetryPoller | None = None,
        memory_store: MemoryStore | None = None,
        session_store: SessionStore | None = None,
        confirm_fn: ConfirmFn | None = None,
    ) -> None:
        self.config = config
        self.client = client
        self.slot_pool = slot_pool or SlotPool(config.concurrent_sessions)
        self.telemetry = telemetry
        self.memory = memory_store or MemoryStore(
            config.repo_root,
            global_db=config.global_memory_db,
            repo_db=config.repo_memory_db,
        )
        self.distiller = MemoryDistiller(self.memory)
        self.harness = HarnessSurface(config.repo_root, global_dir=config.global_dir)
        self.harness.sync_memory_md(self.memory)
        self.reflector = ExperienceReflector(global_dir=config.global_dir)
        self.sessions = session_store or SessionStore(config.sessions_db)
        self.checkpoints = CheckpointManager(config.repo_root)

        self._turn_edited_files: list[str] = []
        self._turn_commands: list[dict[str, Any]] = []
        self._last_verify_cmd: str = ""
        self._last_verify_passed: bool | None = None
        self.current_tool_call_id: str = ""
        self._tool_call_seq: int = 0
        self._seen_call_ids: set[str] = set()

        self.registry = ToolRegistry(
            config.repo_root,
            mode=config.mode,
            confirm_fn=confirm_fn,
        )
        register_file_tools(
            self.registry,
            before_write_hook=self.checkpoints.snapshot_before_write,
            after_write_hook=self._on_file_written,
        )
        self.shell_executor = ShellExecutor(
            config.repo_root,
            memory_store=self.memory,
            on_command_done=self._on_command_done,
        )
        register_shell_tools(self.registry, self.shell_executor)
        register_git_tools(self.registry, checkpoints=self.checkpoints)
        register_verify_tools(self.registry)
        register_web_tools(self.registry, offline=config.offline)
        self.gpu_handoff = GPUHandoffManager(config, client, sessions=self.sessions)
        register_gpu_handoff_tools(
            self.registry,
            self.gpu_handoff,
            get_session=lambda: getattr(self, "session", None),
            get_slot_id=lambda: getattr(self, "slot_id", 0),
        )

        # Immutable KV-prefix built ONCE per session from the 8 versioned Harness² components
        # so ESE prompt cache hits stay near 100% throughout the session
        self.system_prompt, self.harness_hash = self._build_immutable_system_prompt()
        self.prefix_hash = hash_prefix(self.system_prompt)
        self.slot_id = self.slot_pool.pin_sync("main", prefix_hash=self.prefix_hash)

        self.session: SessionRecord = self.sessions.create(
            config.repo_root,
            model_id=config.model_id,
            messages=[{"role": "system", "content": self.system_prompt}],
        )

    def _on_file_written(self, path: Path, _diff: str) -> None:
        rel = (
            str(path.relative_to(self.config.repo_root))
            if path.is_relative_to(self.config.repo_root)
            else str(path)
        )
        if rel not in self._turn_edited_files:
            self._turn_edited_files.append(rel)

    def _on_command_done(self, command: str, exit_code: int, output: str) -> None:
        self._turn_commands.append(
            {"command": command, "exit_code": exit_code, "output": output[-2000:]}
        )

    def _build_immutable_system_prompt(self) -> tuple[str, str]:
        harness_prefix, h_hash = self.harness.render_immutable_prefix()
        parts = [
            harness_prefix or BASE_SYSTEM_PROMPT,
            GPU_HANDOFF_SYSTEM_GUIDANCE,
            f"Workspace root: {self.config.repo_root}",
            f"Permission mode: {self.config.mode}",
            f"Harness version hash: {h_hash}",
        ]
        mem_prefix = self.memory.build_immutable_memory_prefix()
        if mem_prefix:
            parts.append(mem_prefix)
        return "\n\n".join(parts), h_hash

    def estimate_context_tokens(self) -> int:
        total_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in self.session.messages)
        return max(1, total_chars // 4)

    def set_mode(self, mode: str) -> None:
        self.config.mode = mode
        self.registry.mode = mode

    def reset_session(self) -> SessionRecord:
        self.harness.sync_memory_md(self.memory)
        self.system_prompt, self.harness_hash = self._build_immutable_system_prompt()
        self.prefix_hash = hash_prefix(self.system_prompt)
        self.session = self.sessions.create(
            self.config.repo_root,
            model_id=self.config.model_id,
            messages=[{"role": "system", "content": self.system_prompt}],
        )
        return self.session

    def resume_session(self, session_id: str | None = None) -> SessionRecord | None:
        rec = (
            self.sessions.get(session_id)
            if session_id
            else self.sessions.latest(self.config.repo_root)
        )
        if rec is None:
            return None
        self.session = rec
        if not self.session.messages or self.session.messages[0].get("role") != "system":
            self.session.messages.insert(0, {"role": "system", "content": self.system_prompt})
        return rec

    def fork_session(self, title: str = "") -> SessionRecord:
        self.sessions.save(self.session)
        self.session = self.sessions.fork(self.session, title=title)
        return self.session

    async def compact(self) -> str:
        """Compact older conversation messages while preserving the immutable system prefix and recent turns."""
        msgs = self.session.messages
        if len(msgs) <= 6:
            return "Conversation is already compact."

        sys_msg = msgs[0]
        keep_recent = msgs[-4:]
        middle = msgs[1:-4]

        transcript_lines: list[str] = []
        for m in middle:
            role = m.get("role", "")
            content = str(m.get("content") or "")[:500]
            if content:
                transcript_lines.append(f"{role}: {content}")
        transcript = "\n".join(transcript_lines)[-6000:]

        summary = ""
        try:
            resp = await self.client.chat_complete(
                [
                    {
                        "role": "system",
                        "content": "Summarize prior coding session state concisely: decisions, edited files, passing/failing tests, and open items.",
                    },
                    {"role": "user", "content": transcript},
                ],
                model=self.config.model_id or self.client.default_model,
                temperature=0.1,
                max_tokens=600,
                cache_prompt=False,
                timeout=30.0,
            )
            summary = resp.content.strip()
        except Exception:
            summary = f"Compacted {len(middle)} earlier messages covering recent workspace actions."

        self.session.messages = [
            sys_msg,
            {"role": "user", "content": f"[Compacted Session Context]\n{summary}"},
            *keep_recent,
        ]
        self.sessions.save(self.session)
        return summary

    async def run_turn(
        self,
        user_input: str,
        *,
        on_chunk: Callable[[StreamChunk], Any] | None = None,
        on_tool_start: Callable[[str, dict[str, Any]], Any] | None = None,
        on_tool_approved: Callable[[str, str, dict[str, Any]], Any] | None = None,
        on_tool_end: Callable[[ToolExecutionResult], Any] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> AgentTurnResult:
        """Execute one full user prompt including streaming, tool calls, checkpointing, and auto-learning."""
        t0 = time.perf_counter()
        self._turn_edited_files = []
        self._turn_commands = []
        self._last_verify_cmd = ""
        self._last_verify_passed = None
        self.checkpoints.begin(f"turn:{user_input[:40]}")

        # Auto-compact if approaching context budget
        if self.estimate_context_tokens() > int(
            self.config.context_length * self.config.compact_threshold
        ):
            await self.compact()

        if not self.session.title:
            self.session.title = user_input.strip()[:72]
        self.session.messages.append({"role": "user", "content": user_input})

        schemas = self.registry.openai_schemas()
        known_tools = set(self.registry.names())

        executed_tools: list[dict[str, Any]] = []
        final_content = ""
        all_reasoning: list[str] = []
        prompt_toks = 0
        comp_toks = 0
        last_tps = 0.0

        try:
            for _step in range(self.config.max_turns):
                if cancel_check is not None and cancel_check():
                    raise asyncio.CancelledError("Turn cancelled")
                async with self.slot_pool.acquire(
                    "main", prefix_hash=self.prefix_hash, pin=True
                ) as sid:
                    self.slot_id = sid
                    resp: ChatResponse = await self.client.chat_complete(
                        self.session.messages,
                        model=self.config.model_id or self.client.default_model,
                        tools=schemas,
                        temperature=self.config.temperature,
                        max_tokens=self.config.max_tokens,
                        id_slot=sid if sid >= 0 else None,
                        cache_prompt=True,
                        reasoning_effort=self.config.reasoning_effort,
                        on_chunk=on_chunk,
                    )
                if cancel_check is not None and cancel_check():
                    raise asyncio.CancelledError("Turn cancelled")

                prompt_toks += resp.prompt_tokens
                comp_toks += resp.completion_tokens
                if resp.decode_tok_s > 0:
                    last_tps = resp.decode_tok_s
                if self.telemetry is not None:
                    self.telemetry.observe_completion(
                        decode_tok_s=resp.decode_tok_s,
                        prompt_tok_s=resp.prompt_tok_s,
                        prompt_tokens=resp.prompt_tokens,
                        cached_tokens=resp.cached_tokens,
                    )

                reasoning, clean_content = split_reasoning_and_content(resp.content, resp.reasoning)
                if reasoning:
                    all_reasoning.append(reasoning)

                tool_calls = list(resp.tool_calls)
                if not tool_calls:
                    fb_calls, clean_content = parse_fallback_tool_calls(clean_content, known_tools)
                    tool_calls = fb_calls

                if not tool_calls:
                    final_content = clean_content
                    self.session.messages.append({"role": "assistant", "content": final_content})
                    break

                self.session.messages.append(
                    {
                        "role": "assistant",
                        "content": clean_content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.raw_arguments or json.dumps(tc.arguments),
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                )

                for tc in tool_calls:
                    if cancel_check is not None and cancel_check():
                        raise asyncio.CancelledError("Turn cancelled")
                    self._tool_call_seq += 1
                    if tc.id and tc.id not in self._seen_call_ids:
                        call_id = tc.id
                    else:
                        call_id = f"call-{self._tool_call_seq}"
                    self._seen_call_ids.add(call_id)
                    self.current_tool_call_id = call_id
                    if on_tool_start is not None:
                        cb = on_tool_start(tc.name, tc.arguments)
                        if asyncio.iscoroutine(cb):
                            await cb

                    async def _before_handler(
                        t_name: str, t_args: dict[str, Any], cid: str = call_id
                    ) -> None:
                        if on_tool_approved is not None:
                            cb_ok = on_tool_approved(cid, t_name, t_args)
                            if asyncio.iscoroutine(cb_ok):
                                await cb_ok

                    res = await self.registry.execute(
                        tc.name,
                        tc.arguments,
                        on_before_handler=_before_handler if on_tool_approved is not None else None,
                    )
                    executed_tools.append(
                        {
                            "name": tc.name,
                            "arguments": tc.arguments,
                            "ok": res.ok,
                            "exit_code": res.exit_code,
                            "edited_path": res.edited_path,
                        }
                    )
                    if tc.name == "run_verifier":
                        self._last_verify_cmd = str(res.meta.get("command") or "")
                        self._last_verify_passed = res.ok
                        self._turn_commands.append(
                            {
                                "command": self._last_verify_cmd or "run_verifier",
                                "exit_code": int(res.exit_code or (0 if res.ok else 1)),
                                "output": res.output[-2000:],
                            }
                        )

                    self.session.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": res.output[:12000],
                        }
                    )

                    if on_tool_end is not None:
                        cb2 = on_tool_end(res)
                        if asyncio.iscoroutine(cb2):
                            await cb2
            else:
                final_content = final_content or f"Reached max tool turns ({self.config.max_turns})."
        finally:
            self.checkpoints.commit()

        wall_s = round(time.perf_counter() - t0, 3)
        self.session.prompt_tokens += prompt_toks
        self.session.completion_tokens += comp_toks
        self.session.turns += 1
        self.sessions.save(self.session)

        distill_report: DistillReport | None = None
        if self.config.auto_learn:
            trace = TurnTrace(
                goal=user_input,
                user_messages=[user_input],
                edited_files=list(self._turn_edited_files),
                commands=list(self._turn_commands),
                outcome="done" if self._last_verify_passed is not False else "failed",
                summary=final_content[:600],
                duration_s=wall_s,
            )
            distill_report = self.distiller.distill_heuristic(trace)

            # Log verified RLVR trajectory when verifier or shell test command ran & succeeded
            passed_cmds = [c for c in self._turn_commands if int(c.get("exit_code", 1)) == 0]
            if self._last_verify_passed is True or (self._turn_edited_files and passed_cmds):
                v_cmd = self._last_verify_cmd or (passed_cmds[-1]["command"] if passed_cmds else "")
                self.memory.record_trajectory(
                    prompt=user_input,
                    messages=self.session.messages[-16:],
                    tool_calls=executed_tools,
                    verification_cmd=v_cmd,
                    verification_passed=True,
                    reward=1.0,
                    model_id=self.config.model_id,
                )

        return AgentTurnResult(
            content=final_content,
            reasoning="\n\n".join(all_reasoning),
            tool_calls_executed=executed_tools,
            edited_files=list(self._turn_edited_files),
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            decode_tok_s=round(last_tps, 1),
            wall_s=wall_s,
            distill_report=distill_report,
            verified_passed=self._last_verify_passed,
        )
