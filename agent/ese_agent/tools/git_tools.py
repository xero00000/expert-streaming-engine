"""Git status/diff/log tools and workspace file-checkpoint manager for `/undo` rollback."""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ese_agent.tools.registry import ToolDef, ToolExecutionResult, ToolRegistry


@dataclass
class FileSnapshot:
    path: Path
    existed: bool
    content_bytes: bytes


@dataclass
class Checkpoint:
    checkpoint_id: int
    label: str
    created_at: float = field(default_factory=time.time)
    snapshots: dict[str, FileSnapshot] = field(default_factory=dict)


class CheckpointManager:
    """In-session file snapshot stack enabling instant `/undo` in both git and non-git directories."""

    def __init__(self, workspace_root: Path, *, max_checkpoints: int = 40) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.max_checkpoints = max_checkpoints
        self._stack: list[Checkpoint] = []
        self._active: Checkpoint | None = None
        self._seq = 0

    def begin(self, label: str = "edit") -> Checkpoint:
        self._seq += 1
        cp = Checkpoint(checkpoint_id=self._seq, label=label)
        self._active = cp
        return cp

    def snapshot_before_write(self, path: Path) -> None:
        resolved = path.resolve()
        if self._active is None:
            self.begin(f"write:{resolved.name}")
        assert self._active is not None
        key = str(resolved)
        if key in self._active.snapshots:
            return
        if resolved.is_file():
            self._active.snapshots[key] = FileSnapshot(
                path=resolved, existed=True, content_bytes=resolved.read_bytes()
            )
        else:
            self._active.snapshots[key] = FileSnapshot(
                path=resolved, existed=False, content_bytes=b""
            )

    def commit(self) -> Checkpoint | None:
        if self._active is None or not self._active.snapshots:
            self._active = None
            return None
        cp = self._active
        self._stack.append(cp)
        if len(self._stack) > self.max_checkpoints:
            self._stack.pop(0)
        self._active = None
        return cp

    def undo(self, steps: int = 1) -> list[str]:
        """Restore the last `steps` checkpoints; returns list of restored relative paths."""
        # If there is an uncommitted active checkpoint with edits, commit it first so undo reverts it
        if self._active is not None and self._active.snapshots:
            self.commit()
        restored: list[str] = []
        for _ in range(max(1, steps)):
            if not self._stack:
                break
            cp = self._stack.pop()
            for snap in cp.snapshots.values():
                if snap.existed:
                    snap.path.parent.mkdir(parents=True, exist_ok=True)
                    snap.path.write_bytes(snap.content_bytes)
                elif snap.path.exists():
                    snap.path.unlink()
                rel = (
                    str(snap.path.relative_to(self.workspace_root))
                    if snap.path.is_relative_to(self.workspace_root)
                    else str(snap.path)
                )
                if rel not in restored:
                    restored.append(rel)
        return restored

    @property
    def depth(self) -> int:
        extra = 1 if (self._active is not None and self._active.snapshots) else 0
        return len(self._stack) + extra


def _run_git(cwd: Path, args: list[str], timeout: float = 15.0) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
        return proc.returncode == 0, out.strip()
    except Exception as exc:
        return False, str(exc)


def register_git_tools(
    registry: ToolRegistry,
    checkpoints: CheckpointManager | None = None,
) -> None:
    def git_status() -> ToolExecutionResult:
        ok, out = _run_git(registry.workspace_root, ["status", "--short", "--branch"])
        return ToolExecutionResult("git_status", ok, out or "(clean working tree)")

    def git_diff(path: str = "", staged: bool = False) -> ToolExecutionResult:
        args = ["diff"]
        if staged:
            args.append("--staged")
        if path:
            args.extend(["--", path])
        ok, out = _run_git(registry.workspace_root, args)
        if len(out) > 24000:
            out = out[:24000] + "\n... [diff truncated]"
        return ToolExecutionResult("git_diff", ok, out or "(no diff)", diff=out)

    def git_checkpoint(action: str = "create", label: str = "agent-checkpoint") -> ToolExecutionResult:
        if checkpoints is None:
            return ToolExecutionResult("git_checkpoint", False, "Checkpoint manager unavailable.")
        if action == "undo":
            restored = checkpoints.undo(1)
            if not restored:
                return ToolExecutionResult("git_checkpoint", False, "Nothing to undo.")
            return ToolExecutionResult("git_checkpoint", True, "Restored: " + ", ".join(restored))
        checkpoints.commit()
        checkpoints.begin(label)
        return ToolExecutionResult(
            "git_checkpoint",
            True,
            f"Checkpoint `{label}` active (undo stack depth: {checkpoints.depth}).",
        )

    registry.register(
        ToolDef(
            name="git_status",
            description="Show git branch and short working-tree status.",
            parameters={"type": "object", "properties": {}},
            handler=git_status,
            permission="read",
        )
    )
    registry.register(
        ToolDef(
            name="git_diff",
            description="Inspect unstaged or staged git diff for the workspace or a specific path.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": ""},
                    "staged": {"type": "boolean", "default": False},
                },
            },
            handler=git_diff,
            permission="read",
        )
    )
    registry.register(
        ToolDef(
            name="git_checkpoint",
            description="Create a safety edit checkpoint or undo the most recent edit batch.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["create", "undo"], "default": "create"},
                    "label": {"type": "string", "default": "agent-checkpoint"},
                },
            },
            handler=git_checkpoint,
            permission="write",
        )
    )
