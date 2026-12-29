"""Async shell executor with timeouts, background jobs, and Error-to-Fix Reflex Hook."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ese_agent.memory.store import MemoryStore
from ese_agent.tools.registry import ToolDef, ToolExecutionResult, ToolRegistry


def _subprocess_group_kwargs() -> dict[str, Any]:
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        return {"creationflags": flags} if flags else {}
    return {"start_new_session": True}


def terminate_process_tree(proc: asyncio.subprocess.Process | subprocess.Popen[Any]) -> None:
    """Terminate a process and all of its descendants across POSIX and Windows."""
    pid = getattr(proc, "pid", None)
    if os.name == "nt" and pid:
        kwargs: dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "timeout": 5.0,
            "check": False,
        }
        no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if no_window:
            kwargs["creationflags"] = no_window
        try:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], **kwargs)
        except Exception:
            pass
    elif pid and hasattr(os, "killpg"):
        try:
            os.killpg(pid, signal.SIGTERM)
            return
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass


def _truncate_output(text: str, max_chars: int = 16000) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head - 80
    return f"{text[:head]}\n\n... [truncated {len(text) - max_chars} chars] ...\n\n{text[-tail:]}"


@dataclass
class BackgroundJob:
    job_id: str
    command: str
    process: asyncio.subprocess.Process
    started_at: float = field(default_factory=time.time)
    output_lines: list[str] = field(default_factory=list)
    reader_task: asyncio.Task[None] | None = None


class ShellExecutor:
    """Runs shell commands inside the workspace and automatically surfaces Error-to-Fix reflexes."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        memory_store: MemoryStore | None = None,
        on_command_done: Callable[[str, int, str], None] | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.memory_store = memory_store
        self.on_command_done = on_command_done
        self.jobs: dict[str, BackgroundJob] = {}
        self._job_counter = 0

    async def run(
        self,
        command: str,
        *,
        cwd: str | None = None,
        timeout: float = 120.0,
        background: bool = False,
    ) -> ToolExecutionResult:
        work_dir = (
            (self.workspace_root / cwd).resolve()
            if cwd
            else self.workspace_root
        )
        if not work_dir.is_dir():
            return ToolExecutionResult("run_shell", False, f"Directory not found: {work_dir}")

        if background:
            return await self._start_background(command, work_dir)

        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(work_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            **_subprocess_group_kwargs(),
        )
        timed_out = False
        try:
            raw_out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.CancelledError:
            terminate_process_tree(proc)
            raise
        except asyncio.TimeoutError:
            timed_out = True
            terminate_process_tree(proc)
            try:
                raw_out, _ = await asyncio.wait_for(proc.communicate(), timeout=3.0)
            except Exception:
                raw_out = b""

        rc = -1 if timed_out else int(proc.returncode or 0)
        text = raw_out.decode("utf-8", errors="replace").strip()
        text = _truncate_output(text)

        if self.on_command_done is not None:
            self.on_command_done(command, rc, text)

        reflex_block = ""
        if rc != 0 and self.memory_store is not None:
            reflexes = self.memory_store.lookup_error_reflex(text or command, command=command, limit=2)
            if reflexes:
                hints = []
                for rf in reflexes:
                    line = f"- [verified {rf.verified_count}x] {rf.fix_summary}"
                    if rf.fix_command:
                        line += f" (fix cmd: `{rf.fix_command}`)"
                    hints.append(line)
                reflex_block = "\n\n[ESE Memory Reflex - Known Fix for Similar Error]\n" + "\n".join(hints)

        status_header = (
            f"$ {command}\n[timed out after {timeout:.0f}s]"
            if timed_out
            else f"$ {command}\n[exit {rc}]"
        )
        combined = f"{status_header}\n{text}{reflex_block}".strip()
        return ToolExecutionResult(
            tool_name="run_shell",
            ok=(rc == 0 and not timed_out),
            output=combined,
            exit_code=rc,
            meta={"timed_out": timed_out, "reflex_hit": bool(reflex_block)},
        )

    async def _start_background(self, command: str, work_dir: Path) -> ToolExecutionResult:
        self._job_counter += 1
        jid = f"bg-{self._job_counter}"
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(work_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            **_subprocess_group_kwargs(),
        )
        job = BackgroundJob(job_id=jid, command=command, process=proc)

        async def _drain() -> None:
            assert proc.stdout is not None
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                job.output_lines.append(line.decode("utf-8", errors="replace").rstrip("\n"))
                if len(job.output_lines) > 400:
                    del job.output_lines[:200]

        job.reader_task = asyncio.create_task(_drain())
        self.jobs[jid] = job
        return ToolExecutionResult(
            "run_shell",
            True,
            f"Started background job `{jid}` (pid={proc.pid}): {command}",
            meta={"job_id": jid, "pid": proc.pid},
        )

    async def manage_job(self, action: str, job_id: str = "") -> ToolExecutionResult:
        if action == "list":
            if not self.jobs:
                return ToolExecutionResult("bg_job", True, "No background jobs.")
            lines = []
            for jid, j in self.jobs.items():
                st = "running" if j.process.returncode is None else f"exited({j.process.returncode})"
                lines.append(f"{jid} [{st}] pid={j.process.pid}: {j.command}")
            return ToolExecutionResult("bg_job", True, "\n".join(lines))

        job = self.jobs.get(job_id)
        if not job:
            return ToolExecutionResult("bg_job", False, f"Unknown job_id: {job_id}")

        if action == "status":
            st = "running" if job.process.returncode is None else f"exited({job.process.returncode})"
            tail = "\n".join(job.output_lines[-40:])
            return ToolExecutionResult("bg_job", True, f"{job_id} [{st}]\n{tail}".strip())

        if action == "stop":
            if job.process.returncode is None:
                terminate_process_tree(job.process)
                try:
                    await asyncio.wait_for(job.process.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    try:
                        job.process.kill()
                    except Exception:
                        pass
            if job.reader_task is not None:
                job.reader_task.cancel()
            return ToolExecutionResult("bg_job", True, f"Stopped background job `{job_id}`.")

        return ToolExecutionResult("bg_job", False, f"Unknown action: {action}")


def register_shell_tools(registry: ToolRegistry, executor: ShellExecutor) -> None:
    async def run_shell(
        command: str,
        cwd: str | None = None,
        timeout: float = 120.0,
        background: bool = False,
    ) -> ToolExecutionResult:
        return await executor.run(command, cwd=cwd, timeout=timeout, background=background)

    async def bg_job(action: str, job_id: str = "") -> ToolExecutionResult:
        return await executor.manage_job(action, job_id=job_id)

    registry.register(
        ToolDef(
            name="run_shell",
            description="Run a shell command in the workspace with timeout, output capture, and Error-to-Fix memory lookup.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "cwd": {"type": "string"},
                    "timeout": {"type": "number", "default": 120},
                    "background": {"type": "boolean", "default": False},
                },
                "required": ["command"],
            },
            handler=run_shell,
            permission="exec",
        )
    )
    registry.register(
        ToolDef(
            name="bg_job",
            description="Inspect or stop background shell jobs (`list`, `status`, `stop`).",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "status", "stop"]},
                    "job_id": {"type": "string", "default": ""},
                },
                "required": ["action"],
            },
            handler=bg_job,
            permission="exec",
        )
    )
