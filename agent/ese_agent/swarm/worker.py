"""Autonomous role-scoped Swarm Worker pinned to a dedicated ESE `id_slot`."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Callable

from ese_agent.core.parser import parse_fallback_tool_calls, split_reasoning_and_content
from ese_agent.ese.client import ESEClient
from ese_agent.ese.slot_pool import SlotPool, hash_prefix
from ese_agent.memory.store import MemoryStore
from ese_agent.swarm.blackboard import Blackboard, SwarmTask
from ese_agent.tools.files import register_file_tools
from ese_agent.tools.git_tools import register_git_tools
from ese_agent.tools.registry import ToolDef, ToolExecutionResult, ToolRegistry
from ese_agent.tools.shell import ShellExecutor, register_shell_tools
from ese_agent.tools.verify import register_verify_tools


ROLE_SYSTEM_PROMPTS: dict[str, str] = {
    "scout": (
        "You are a Swarm Scout agent. Map the relevant files, symbols, and verification command for the mission. "
        "Do NOT edit files. Post concise, deduplicated discoveries to the shared blackboard via `post_fact` so builders "
        "can act immediately without rediscovering the codebase."
    ),
    "builder": (
        "You are a Swarm Builder agent. Implement your assigned task cleanly and minimally. "
        "Before editing any shared workspace file, claim an atomic lease via `claim_file` (or edit directly if operating "
        "in an isolated worktree). Read shared facts and any `@mention` diagnostics first. Verify your changes before finishing."
    ),
    "verifier": (
        "You are a Swarm Verifier agent. Run the repository verifier (`run_verifier` or `run_shell`). "
        "If tests or builds fail, identify the failing file/root cause, call `reopen_task` on the owning builder task "
        "with exact diagnostics, and `@mention` the owning builder via `send_message` so they can fix it live."
    ),
    "reviewer": (
        "You are an adversarial Swarm Reviewer agent. Inspect `git_diff` and modified files for subtle bugs, "
        "edge cases, regressions, or missing tests. Post a crisp verdict via `post_fact` and `send_message`."
    ),
}

ROLE_ALLOWED_TOOLS: dict[str, set[str]] = {
    "scout": {
        "read_file",
        "grep_search",
        "find_files",
        "repo_map",
        "git_status",
        "post_fact",
        "send_message",
    },
    "builder": {
        "read_file",
        "edit_file",
        "multi_edit",
        "write_file",
        "grep_search",
        "find_files",
        "repo_map",
        "run_shell",
        "run_verifier",
        "git_status",
        "git_diff",
        "claim_file",
        "release_file",
        "post_fact",
        "send_message",
    },
    "verifier": {
        "read_file",
        "grep_search",
        "git_diff",
        "git_status",
        "run_verifier",
        "run_shell",
        "post_fact",
        "send_message",
        "reopen_task",
    },
    "reviewer": {
        "read_file",
        "grep_search",
        "git_diff",
        "git_status",
        "post_fact",
        "send_message",
    },
}


class SwarmWorker:
    """Concurrent autonomous worker pinned to an ESE `id_slot` and synchronized over `Blackboard`."""

    def __init__(
        self,
        name: str,
        role: str,
        *,
        workspace_root: Path,
        blackboard: Blackboard,
        client: ESEClient,
        slot_pool: SlotPool,
        model: str = "",
        memory_store: MemoryStore | None = None,
        use_leases: bool = True,
        strategy_hint: str = "",
        max_steps_per_task: int = 16,
        max_heal_rounds: int = 3,
        pause_event: asyncio.Event | None = None,
        on_update: Callable[[dict[str, Any]], Any] | None = None,
        temperature: float = 0.2,
        kv_scheduler: Any | None = None,
        ctx_budget: int | None = None,
    ) -> None:
        self.name = name
        self.role = role
        self.workspace_root = Path(workspace_root).resolve()
        self.blackboard = blackboard
        self.client = client
        self.slot_pool = slot_pool
        self.model = model or client.default_model
        self.memory_store = memory_store
        self.use_leases = use_leases
        self.strategy_hint = strategy_hint
        self.max_steps_per_task = max_steps_per_task
        self.max_heal_rounds = max_heal_rounds
        self.pause_event = pause_event
        self.on_update = on_update
        self.temperature = temperature
        self.kv_scheduler = kv_scheduler
        self.ctx_budget = ctx_budget

        self.slot_id: int = -1
        self._last_msg_id: int = 0
        self._current_task_id: str = ""
        self._total_tokens: int = 0
        self.edited_files: list[str] = []
        self._reopened_during_turn: bool = False
        self._registry = self._build_registry()

    def _build_registry(self) -> ToolRegistry:
        registry = ToolRegistry(self.workspace_root, mode="yolo")

        def _lease_guard(path: Path) -> str | None:
            if not self.use_leases:
                return None
            rel = str(path.relative_to(self.workspace_root)) if path.is_relative_to(self.workspace_root) else str(path)
            ok, holder = self.blackboard.claim_lease(rel, self.name, task_id=self._current_task_id)
            if not ok:
                return f"Lease conflict: `{rel}` is currently leased by `{holder}`."
            return None

        def _after_write(path: Path, _diff: str) -> None:
            rel = str(path.relative_to(self.workspace_root)) if path.is_relative_to(self.workspace_root) else str(path)
            if rel not in self.edited_files:
                self.edited_files.append(rel)

        register_file_tools(
            registry,
            after_write_hook=_after_write,
            lease_guard=_lease_guard if self.role == "builder" else None,
        )
        shell_exec = ShellExecutor(self.workspace_root, memory_store=self.memory_store)
        register_shell_tools(registry, shell_exec)
        register_git_tools(registry)
        register_verify_tools(registry)

        # Blackboard collaboration tools
        def post_fact(key: str, content: str, tags: str = "") -> ToolExecutionResult:
            fact = self.blackboard.add_fact(key, content, author=self.name, tags=tags)
            return ToolExecutionResult("post_fact", True, f"Recorded shared fact `{fact.key}`.")

        def send_message(recipient: str, message: str) -> ToolExecutionResult:
            msg = self.blackboard.post_message(
                self.name, recipient, message, task_id=self._current_task_id
            )
            return ToolExecutionResult("send_message", True, f"Sent message #{msg.id} to {msg.recipient}.")

        def claim_file(path: str) -> ToolExecutionResult:
            ok, holder = self.blackboard.claim_lease(path, self.name, task_id=self._current_task_id)
            if ok:
                return ToolExecutionResult("claim_file", True, f"Leased `{path}` to {self.name}.")
            return ToolExecutionResult(
                "claim_file",
                False,
                f"Cannot lease `{path}`: currently owned by `{holder}`.",
                blocked=True,
            )

        def release_file(path: str) -> ToolExecutionResult:
            released = self.blackboard.release_lease(path, self.name)
            return ToolExecutionResult(
                "release_file",
                True,
                f"Released lease on `{path}`." if released else f"No active lease held by {self.name} on `{path}`.",
            )

        def reopen_task(task_id: str, feedback: str, owner: str = "") -> ToolExecutionResult:
            ok = self.blackboard.reopen_task(
                task_id,
                actor=self.name,
                feedback=feedback,
                owner=owner or None,
                reset_dependents=True,
            )
            if ok:
                self._reopened_during_turn = True
                return ToolExecutionResult("reopen_task", True, f"Reopened `{task_id}` for fix.")
            return ToolExecutionResult("reopen_task", False, f"Task `{task_id}` not found.")

        registry.register(
            ToolDef(
                name="post_fact",
                description="Publish a concise, deduplicated discovery to the shared swarm blackboard.",
                parameters={
                    "type": "object",
                    "properties": {
                        "key": {"type": "string"},
                        "content": {"type": "string"},
                        "tags": {"type": "string", "default": ""},
                    },
                    "required": ["key", "content"],
                },
                handler=post_fact,
                permission="read",
            )
        )
        registry.register(
            ToolDef(
                name="send_message",
                description="Send an `@mention` message to another swarm agent (e.g. `@builder-1`, `@verifier`, `@all`).",
                parameters={
                    "type": "object",
                    "properties": {
                        "recipient": {"type": "string"},
                        "message": {"type": "string"},
                    },
                    "required": ["recipient", "message"],
                },
                handler=send_message,
                permission="read",
            )
        )
        registry.register(
            ToolDef(
                name="claim_file",
                description="Acquire an atomic write lease on a workspace file before editing.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
                handler=claim_file,
                permission="write",
            )
        )
        registry.register(
            ToolDef(
                name="release_file",
                description="Release an atomic write lease on a workspace file.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
                handler=release_file,
                permission="write",
            )
        )
        registry.register(
            ToolDef(
                name="reopen_task",
                description="Reopen a builder task with failure diagnostics so its owning builder fixes it.",
                parameters={
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "string"},
                        "feedback": {"type": "string"},
                        "owner": {"type": "string", "default": ""},
                    },
                    "required": ["task_id", "feedback"],
                },
                handler=reopen_task,
                permission="write",
            )
        )
        return registry

    def _emit_state(
        self,
        *,
        status: str | None = None,
        current_task: str | None = None,
        current_tool: str | None = None,
        tok_s: float | None = None,
        last_output: str | None = None,
    ) -> None:
        self.blackboard.update_worker_state(
            self.name,
            role=self.role,
            slot_id=self.slot_id,
            status=status,
            current_task=current_task,
            current_tool=current_tool,
            tok_s=tok_s,
            tokens=self._total_tokens,
            last_output=last_output,
            worktree_path=str(self.workspace_root),
        )
        if self.on_update is not None:
            self.on_update(
                {
                    "worker": self.name,
                    "role": self.role,
                    "slot_id": self.slot_id,
                    "status": status,
                    "task": current_task,
                    "tool": current_tool,
                }
            )

    def _build_system_prompt(self) -> str:
        base = ROLE_SYSTEM_PROMPTS.get(self.role, ROLE_SYSTEM_PROMPTS["builder"])
        hint = f"\nStrategy focus: {self.strategy_hint}" if self.strategy_hint else ""
        return (
            f"{base}{hint}\n"
            f"Worker identity: `{self.name}` (role=`{self.role}`, workspace=`{self.workspace_root}`).\n"
            "Be concise, use tools directly, and stop as soon as your task's acceptance criteria are satisfied."
        )

    def _format_task_context(self, task: SwarmTask) -> str:
        snap = self.blackboard.snapshot(message_limit=12)
        facts_txt = (
            "\n".join(f"- [{f.author}] {f.key}: {f.content}" for f in snap.facts)
            if snap.facts
            else "(none yet)"
        )
        inbox = self.blackboard.poll_messages(self.name, since_id=self._last_msg_id)
        if inbox:
            self._last_msg_id = inbox[-1].id
        inbox_txt = (
            "\n".join(f"- {m.sender} -> {m.recipient}: {m.body}" for m in inbox)
            if inbox
            else "(none)"
        )
        parts = [
            f"Mission Goal: {snap.goal}",
            f"Assigned Task [{task.id}] (attempt #{task.attempts}): {task.title}",
            f"Description: {task.description or task.title}",
        ]
        if task.target_files:
            parts.append(f"Target Files: {', '.join(task.target_files)}")
        if task.acceptance_criteria:
            parts.append(f"Acceptance Criteria: {task.acceptance_criteria}")
        if task.feedback:
            parts.append(f"FAILURE FEEDBACK TO FIX:\n{task.feedback}")
        parts.append(f"Shared Blackboard Facts:\n{facts_txt}")
        parts.append(f"Recent Messages for @{self.name}:\n{inbox_txt}")
        return "\n\n".join(parts)

    async def execute_task(self, task: SwarmTask) -> str:
        """Run one claimed task to completion (or reopen/fail) using pinned ESE slot."""
        self._current_task_id = task.id
        self._reopened_during_turn = False
        allowed = ROLE_ALLOWED_TOOLS.get(self.role, ROLE_ALLOWED_TOOLS["builder"])
        schemas = self._registry.openai_schemas(allowed)

        sys_prompt = self._build_system_prompt()
        prefix_hash = hash_prefix(sys_prompt)
        if self.slot_id < 0:
            self.slot_id = await self.slot_pool.pin(self.name, prefix_hash=prefix_hash)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": self._format_task_context(task)},
        ]

        self._emit_state(status="working", current_task=task.id, current_tool="thinking", last_output=task.title)
        final_text = ""
        last_verifier_failed_res: ToolExecutionResult | None = None

        try:
            for step in range(self.max_steps_per_task):
                if self.pause_event is not None:
                    await self.pause_event.wait()

                # Inject any live mid-flight @mention / user steering messages
                new_msgs = self.blackboard.poll_messages(self.name, since_id=self._last_msg_id)
                if new_msgs:
                    self._last_msg_id = new_msgs[-1].id
                    steer_text = "\n".join(f"[{m.sender} -> {m.recipient}] {m.body}" for m in new_msgs)
                    messages.append({"role": "user", "content": f"Live steering update:\n{steer_text}"})

                async with self.slot_pool.acquire(
                    self.name, prefix_hash=prefix_hash, pin=True
                ) as acquired_slot:
                    self.slot_id = acquired_slot
                    if self.kv_scheduler is not None:
                        await self.kv_scheduler.ensure_hot(self.name, acquired_slot)
                    self._emit_state(status="working", current_task=task.id, current_tool=f"llm:slot{acquired_slot}")
                    resp = await self.client.chat_complete(
                        messages,
                        model=self.model,
                        tools=schemas,
                        temperature=self.temperature,
                        max_tokens=2048,
                        id_slot=acquired_slot if acquired_slot >= 0 else None,
                        cache_prompt=True,
                    )

                self._total_tokens += resp.completion_tokens
                _reasoning, clean_content = split_reasoning_and_content(resp.content, resp.reasoning)

                tool_calls = list(resp.tool_calls)
                if not tool_calls:
                    fb_calls, clean_content = parse_fallback_tool_calls(clean_content, allowed)
                    tool_calls = fb_calls

                self._emit_state(
                    status="working",
                    current_task=task.id,
                    current_tool=tool_calls[0].name if tool_calls else "done",
                    tok_s=round(resp.decode_tok_s, 1),
                    last_output=(clean_content or (tool_calls[0].name if tool_calls else ""))[:180],
                )

                if not tool_calls:
                    final_text = clean_content or "Completed."
                    break

                # Record assistant message with tool calls
                assistant_msg: dict[str, Any] = {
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
                messages.append(assistant_msg)

                for tc in tool_calls:
                    self._emit_state(status="working", current_task=task.id, current_tool=tc.name)
                    res = await self._registry.execute(tc.name, tc.arguments, allowed_names=allowed)
                    if self.role == "verifier" and tc.name in ("run_verifier", "run_shell"):
                        if not res.ok:
                            last_verifier_failed_res = res
                        else:
                            last_verifier_failed_res = None
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": res.output[:8000],
                        }
                    )
                    self._emit_state(
                        status="working",
                        current_task=task.id,
                        current_tool=tc.name,
                        last_output=res.output.splitlines()[0][:160] if res.output else tc.name,
                    )
            else:
                final_text = final_text or f"Reached max steps ({self.max_steps_per_task})."

            # Verifier safety net: if verifier observed failing test/build and did not manually reopen, auto-route to owning builder!
            if self.role == "verifier" and last_verifier_failed_res is not None and not self._reopened_during_turn:
                if task.attempts < self.max_heal_rounds:
                    await self._auto_route_verifier_failure(task, last_verifier_failed_res)
                    self._emit_state(status="waiting", current_task="", current_tool="idle", last_output="Waiting for builder fix")
                    return "Reopened owning builder task after verification failure."
                self.blackboard.fail_task(task.id, self.name, last_verifier_failed_res.output[:2000])
                self._emit_state(status="failed", current_task="", current_tool="", last_output="Verification failed")
                return last_verifier_failed_res.output

            if self._reopened_during_turn:
                # Verifier explicitly reopened a builder task; keep verifier pending until builder finishes
                self._emit_state(status="waiting", current_task="", current_tool="idle", last_output="Sent @builder fix request")
                return final_text

            self.blackboard.complete_task(task.id, self.name, final_text)
            self._emit_state(status="idle", current_task="", current_tool="", last_output=final_text[:140])
            return final_text
        except Exception as exc:
            self.blackboard.fail_task(task.id, self.name, f"Worker exception: {exc}")
            self._emit_state(status="error", current_task="", current_tool="", last_output=str(exc)[:160])
            return f"Error: {exc}"
        finally:
            if self.use_leases and self.role == "builder":
                self.blackboard.release_all_leases(self.name)
            self._current_task_id = ""

    async def _auto_route_verifier_failure(
        self,
        verify_task: SwarmTask,
        fail_res: ToolExecutionResult,
    ) -> None:
        """Identify owning builder from failing paths/leases, reopen their task, and @mention them."""
        locs = list(fail_res.meta.get("error_locations") or [])
        if not locs:
            locs = re.findall(r"([A-Za-z0-9_./-]+\.(?:py|rs|ts|tsx|js|c|cpp|h|go))", fail_res.output)
        target_owner = ""
        target_tid = ""
        for loc in locs:
            file_part = loc.split(":", 1)[0]
            found = self.blackboard.find_owner_for_file(file_part, failure_output=fail_res.output)
            if found:
                target_owner, target_tid = found
                break
        if not target_tid:
            found = self.blackboard.find_owner_for_file("", failure_output=fail_res.output)
            if found:
                target_owner, target_tid = found
        if not target_tid:
            # Fallback to most recent builder task
            for t in reversed(self.blackboard.list_tasks()):
                if t.role == "builder":
                    target_owner = t.owner
                    target_tid = t.id
                    break
        if target_tid:
            self.blackboard.reopen_task(
                target_tid,
                actor=self.name,
                feedback=fail_res.output[:2500],
                owner=target_owner or None,
                reset_dependents=True,
            )
            self.blackboard.post_message(
                self.name,
                f"@{target_owner or 'all'}",
                f"Verification failed on `{verify_task.id}`. Reopened `{target_tid}`:\n{fail_res.output[:600]}",
                task_id=target_tid,
            )
            self._reopened_during_turn = True

    async def run_until_mission_done(
        self,
        stop_event: asyncio.Event,
        *,
        pre_verify_hook: Any | None = None,
        poll_interval: float = 0.08,
    ) -> None:
        """Continuously poll blackboard for DAG-ready tasks for this worker's role until mission completes."""
        self.slot_id = await self.slot_pool.pin(self.name)
        self._emit_state(status="waiting", current_task="", current_tool="idle")
        while not stop_event.is_set():
            if self.pause_event is not None:
                await self.pause_event.wait()

            # Check if mission is already terminal
            tasks = self.blackboard.list_tasks()
            if tasks and all(t.status in ("done", "failed", "blocked") for t in tasks):
                break
            if self.blackboard.get_mission_status() in ("done", "failed", "cancelled"):
                break

            task = self.blackboard.claim_next_task(self.name, self.role)
            if task is None:
                await asyncio.sleep(poll_interval)
                continue

            if self.role == "verifier" and pre_verify_hook is not None:
                res = pre_verify_hook()
                if asyncio.iscoroutine(res):
                    await res

            await self.execute_task(task)

        self._emit_state(status="done", current_task="", current_tool="")
