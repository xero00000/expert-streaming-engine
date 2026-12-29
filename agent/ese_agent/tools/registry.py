"""OpenAI JSON-schema tool registry with permission tiers and safety guardrails."""

from __future__ import annotations

import asyncio
import inspect
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


_HARD_DESTRUCTIVE_RE = re.compile(
    r"(?:"
    r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+/(?:\s|$|\*)"
    r"|\brm\s+-[a-zA-Z]*f[a-zA-Z]*r[a-zA-Z]*\s+/(?:\s|$|\*)"
    r"|\bmkfs(?:\.[a-z0-9]+)?\b"
    r"|\bdd\s+[^\n]*\bof=/dev/(?:sd|nvme|hd|vd|mmcblk)"
    r"|:\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"
    r"|\bchmod\s+-R\s+777\s+/(?:\s|$)"
    r"|\b(?:rd|rmdir)\s+[^\n]*(?:/s\s+/q|/q\s+/s)\s+['\"]?[a-zA-Z]:\\(?:\s|$|\*|['\"])"
    r"|\bformat\s+[a-zA-Z]:(?:\s|$|/)"
    r"|\bRemove-Item\b[^\n]*-Recurse[^\n]*-Force[^\n]*['\"]?[a-zA-Z]:\\(?:\s|$|\*|['\"])"
    r")",
    re.IGNORECASE,
)

_SENSITIVE_PATH_RE = re.compile(
    r"(?:/\.ssh/(?:id_[a-z0-9_]+|authorized_keys)$|/etc/shadow$|/etc/gshadow$)",
    re.IGNORECASE,
)


def is_hard_destructive_command(cmd: str) -> str | None:
    """Return a block reason if `cmd` matches catastrophic OS-destructive patterns."""
    if _HARD_DESTRUCTIVE_RE.search(cmd or ""):
        return "Blocked catastrophic shell command by hard safety guardrail."
    return None


def is_sensitive_secret_path(path: Path) -> bool:
    return bool(_SENSITIVE_PATH_RE.search(str(path.resolve()).replace("\\", "/")))


@dataclass
class ToolDef:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    permission: str = "read"  # "read" | "write" | "exec" | "net"
    destructive: bool = False

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolExecutionResult:
    tool_name: str
    ok: bool
    output: str
    diff: str = ""
    edited_path: str = ""
    exit_code: int | None = None
    blocked: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


ConfirmFn = Callable[[str, dict[str, Any], str], Any]


class ToolRegistry:
    """Central registry dispatching OpenAI tool calls under `safe` / `auto-edit` / `yolo` policies."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        mode: str = "auto-edit",
        confirm_fn: ConfirmFn | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.mode = mode  # "safe" | "auto-edit" | "yolo"
        self.confirm_fn = confirm_fn
        self._tools: dict[str, ToolDef] = {}

    def register(self, tool: ToolDef) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDef | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools.keys())

    def openai_schemas(self, allowed_names: set[str] | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name, t in self._tools.items():
            if allowed_names is not None and name not in allowed_names:
                continue
            out.append(t.openai_schema())
        return out

    def resolve_workspace_path(self, raw_path: str, *, allow_outside: bool = False) -> Path:
        p = Path(raw_path).expanduser()
        resolved = p.resolve() if p.is_absolute() else (self.workspace_root / p).resolve()
        if is_sensitive_secret_path(resolved):
            raise PermissionError(f"Access to sensitive path blocked: {resolved}")
        if not allow_outside:
            try:
                resolved.relative_to(self.workspace_root)
            except ValueError as exc:
                raise PermissionError(
                    f"Path escapes workspace root ({self.workspace_root}): {raw_path}"
                ) from exc
        return resolved

    def _needs_confirmation(self, tool: ToolDef) -> bool:
        if self.mode == "ask-all":
            return True
        if tool.permission == "read":
            return False
        if self.mode == "yolo":
            return False
        if self.mode == "auto-edit":
            return tool.permission in ("exec", "net") or tool.destructive
        # safe mode confirms write, exec, net
        return True

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        allowed_names: set[str] | None = None,
        on_before_handler: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> ToolExecutionResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output=f"Unknown tool: {name}",
            )
        if allowed_names is not None and name not in allowed_names:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                blocked=True,
                output=f"Tool `{name}` is not permitted for this role.",
            )

        # Hard destructive command check regardless of mode
        if "command" in arguments and isinstance(arguments["command"], str):
            block_reason = is_hard_destructive_command(arguments["command"])
            if block_reason:
                return ToolExecutionResult(
                    tool_name=name,
                    ok=False,
                    blocked=True,
                    output=block_reason,
                )

        if self._needs_confirmation(tool) and self.confirm_fn is not None:
            decision = self.confirm_fn(name, arguments, tool.permission)
            if inspect.isawaitable(decision):
                decision = await decision
            if not decision:
                return ToolExecutionResult(
                    tool_name=name,
                    ok=False,
                    blocked=True,
                    output=f"User declined tool execution: {name}",
                )

        if on_before_handler is not None:
            pre = on_before_handler(name, arguments)
            if inspect.isawaitable(pre):
                await pre

        try:
            res = tool.handler(**arguments)
            if inspect.isawaitable(res):
                res = await res
            if isinstance(res, ToolExecutionResult):
                return res
            return ToolExecutionResult(tool_name=name, ok=True, output=str(res))
        except TypeError as exc:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output=f"Invalid arguments for `{name}`: {exc}",
            )
        except Exception as exc:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output=f"Tool `{name}` error: {exc}",
            )
