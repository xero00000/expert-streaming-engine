"""Workspace file reading, exact/multi editing with unified diffs, rg search, find, and AST/regex repo_map."""

from __future__ import annotations

import ast
import difflib
import fnmatch
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

from ese_agent.tools.registry import ToolDef, ToolExecutionResult, ToolRegistry


_DEFAULT_IGNORE_DIRS = {
    ".git",
    ".ese-agent",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "target",
    "build",
    "dist",
    ".venv",
    "venv",
}


def _unified_diff(path_label: str, before: str, after: str, max_lines: int = 120) -> str:
    lines = list(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{path_label}",
            tofile=f"b/{path_label}",
            n=3,
        )
    )
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... ({len(lines) - max_lines} more diff lines)\n"]
    return "".join(lines)


def _walk_workspace_files(root: Path, base: Path) -> list[Path]:
    files: list[Path] = []
    if base.is_file():
        return [base]
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(
            d for d in dirnames if d not in _DEFAULT_IGNORE_DIRS and not d.startswith(".git")
        )
        for fname in sorted(filenames):
            files.append(Path(dirpath) / fname)
    return files


# ---------------------------------------------------------------------------
# Symbol Extraction for `repo_map`
# ---------------------------------------------------------------------------

_SYMBOL_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    ".rs": [
        ("fn", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)")),
        ("struct", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)")),
        ("enum", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?enum\s+([A-Za-z_][A-Za-z0-9_]*)")),
        ("trait", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?trait\s+([A-Za-z_][A-Za-z0-9_]*)")),
        ("impl", re.compile(r"^\s*impl(?:<[^>]+>)?\s+([A-Za-z0-9_:<>]+)")),
    ],
    ".c": [
        ("fn", re.compile(r"^[A-Za-z_][A-Za-z0-9_\s\*]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*\)\s*\{?\s*$")),
        ("struct", re.compile(r"^\s*(?:typedef\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)")),
    ],
    ".h": [
        ("struct", re.compile(r"^\s*(?:typedef\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)")),
        ("fn", re.compile(r"^[A-Za-z_][A-Za-z0-9_\s\*]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")),
    ],
    ".cpp": [
        ("class", re.compile(r"^\s*(?:class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)")),
        ("fn", re.compile(r"^[A-Za-z_][A-Za-z0-9_:<>\s\*&]+\s+([A-Za-z_][A-Za-z0-9_:~]*)\s*\([^;]*\)\s*(?:const\s*)?\{?\s*$")),
    ],
    ".hpp": [
        ("class", re.compile(r"^\s*(?:class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)")),
    ],
    ".cu": [
        ("kernel", re.compile(r"^\s*(?:__global__|__device__)\s+[A-Za-z0-9_<>\s\*]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")),
    ],
    ".ts": [
        ("class", re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_][A-Za-z0-9_]*)")),
        ("iface", re.compile(r"^\s*(?:export\s+)?(?:interface|type)\s+([A-Za-z_][A-Za-z0-9_]*)")),
        ("fn", re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)")),
    ],
    ".tsx": [
        ("class", re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_][A-Za-z0-9_]*)")),
        ("fn", re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)")),
    ],
    ".js": [
        ("class", re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_][A-Za-z0-9_]*)")),
        ("fn", re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)")),
    ],
    ".jsx": [
        ("fn", re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)")),
    ],
    ".go": [
        ("fn", re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]*)")),
        ("type", re.compile(r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+(?:struct|interface)")),
    ],
}


def extract_symbols(path: Path) -> list[str]:
    """Extract compact symbol signatures for a source file."""
    ext = path.suffix.lower()
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []

    if ext == ".py":
        symbols: list[str] = []
        try:
            tree = ast.parse(text)
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    methods = [
                        n.name
                        for n in node.body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ][:8]
                    m_str = f"({', '.join(methods)})" if methods else ""
                    symbols.append(f"L{node.lineno} class {node.name}{m_str}")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                    symbols.append(f"L{node.lineno} {prefix} {node.name}")
        except SyntaxError:
            pass
        return symbols[:25]

    pats = _SYMBOL_PATTERNS.get(ext)
    if not pats:
        return []
    out: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for kind, rx in pats:
            m = rx.match(line)
            if m:
                out.append(f"L{lineno} {kind} {m.group(1)}")
                break
        if len(out) >= 25:
            break
    return out


# ---------------------------------------------------------------------------
# Tool Registration
# ---------------------------------------------------------------------------


def register_file_tools(
    registry: ToolRegistry,
    *,
    before_write_hook: Callable[[Path], None] | None = None,
    after_write_hook: Callable[[Path, str], None] | None = None,
    lease_guard: Callable[[Path], str | None] | None = None,
) -> None:
    """Register read_file, edit_file, multi_edit, write_file, grep_search, find_files, repo_map."""

    def read_file(path: str, start_line: int = 1, end_line: int = 250) -> ToolExecutionResult:
        resolved = registry.resolve_workspace_path(path, allow_outside=True)
        if not resolved.is_file():
            return ToolExecutionResult("read_file", False, f"File not found: {path}")
        raw = resolved.read_bytes()
        if b"\x00" in raw[:4096]:
            return ToolExecutionResult("read_file", False, f"Binary file cannot be read as text: {path}")
        lines = raw.decode("utf-8", errors="replace").splitlines()
        total = len(lines)
        start = max(1, int(start_line))
        end = min(total, max(start, int(end_line)))
        out_lines = [f"{i:>5}| {lines[i - 1]}" for i in range(start, end + 1)]
        rel = str(resolved.relative_to(registry.workspace_root)) if resolved.is_relative_to(registry.workspace_root) else str(resolved)
        header = f"{rel} (lines {start}-{end} of {total})"
        body = "\n".join(out_lines)
        if len(body) > 36000:
            body = body[:36000] + "\n... [truncated]"
        return ToolExecutionResult("read_file", True, f"{header}\n{body}")

    def edit_file(
        path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> ToolExecutionResult:
        resolved = registry.resolve_workspace_path(path, allow_outside=False)
        if lease_guard is not None:
            err = lease_guard(resolved)
            if err:
                return ToolExecutionResult("edit_file", False, err, blocked=True)
        if not resolved.is_file():
            return ToolExecutionResult("edit_file", False, f"File not found: {path}")
        before = resolved.read_text(encoding="utf-8", errors="replace")
        count = before.count(old_string)
        if count == 0:
            return ToolExecutionResult(
                "edit_file",
                False,
                f"Target snippet not found in {path}. Read the file first and match exact text.",
            )
        if count > 1 and not replace_all:
            return ToolExecutionResult(
                "edit_file",
                False,
                f"Target snippet appears {count} times in {path}. Include more context or pass replace_all=true.",
            )
        after = before.replace(old_string, new_string) if replace_all else before.replace(old_string, new_string, 1)
        if before_write_hook is not None:
            before_write_hook(resolved)
        tmp = resolved.with_name(f".{resolved.name}.ese-tmp")
        tmp.write_text(after, encoding="utf-8")
        tmp.replace(resolved)
        rel = str(resolved.relative_to(registry.workspace_root))
        diff = _unified_diff(rel, before, after)
        if after_write_hook is not None:
            after_write_hook(resolved, diff)
        return ToolExecutionResult(
            "edit_file",
            True,
            f"Updated {rel} ({count if replace_all else 1} replacement(s)).\n{diff}",
            diff=diff,
            edited_path=rel,
        )

    def multi_edit(path: str, edits: list[dict[str, Any]]) -> ToolExecutionResult:
        resolved = registry.resolve_workspace_path(path, allow_outside=False)
        if lease_guard is not None:
            err = lease_guard(resolved)
            if err:
                return ToolExecutionResult("multi_edit", False, err, blocked=True)
        if not resolved.is_file():
            return ToolExecutionResult("multi_edit", False, f"File not found: {path}")
        before = resolved.read_text(encoding="utf-8", errors="replace")
        after = before
        for idx, ed in enumerate(edits):
            old_s = str(ed.get("old_string", ""))
            new_s = str(ed.get("new_string", ""))
            rep_all = bool(ed.get("replace_all", False))
            cnt = after.count(old_s)
            if cnt == 0:
                return ToolExecutionResult("multi_edit", False, f"Edit #{idx + 1} target not found in {path}.")
            if cnt > 1 and not rep_all:
                return ToolExecutionResult("multi_edit", False, f"Edit #{idx + 1} matches {cnt} times in {path}.")
            after = after.replace(old_s, new_s) if rep_all else after.replace(old_s, new_s, 1)
        if before_write_hook is not None:
            before_write_hook(resolved)
        tmp = resolved.with_name(f".{resolved.name}.ese-tmp")
        tmp.write_text(after, encoding="utf-8")
        tmp.replace(resolved)
        rel = str(resolved.relative_to(registry.workspace_root))
        diff = _unified_diff(rel, before, after)
        if after_write_hook is not None:
            after_write_hook(resolved, diff)
        return ToolExecutionResult(
            "multi_edit",
            True,
            f"Applied {len(edits)} edits to {rel}.\n{diff}",
            diff=diff,
            edited_path=rel,
        )

    def write_file(path: str, content: str) -> ToolExecutionResult:
        resolved = registry.resolve_workspace_path(path, allow_outside=False)
        if lease_guard is not None:
            err = lease_guard(resolved)
            if err:
                return ToolExecutionResult("write_file", False, err, blocked=True)
        before = resolved.read_text(encoding="utf-8", errors="replace") if resolved.is_file() else ""
        if before_write_hook is not None:
            before_write_hook(resolved)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        tmp = resolved.with_name(f".{resolved.name}.ese-tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(resolved)
        rel = str(resolved.relative_to(registry.workspace_root))
        diff = _unified_diff(rel, before, content)
        if after_write_hook is not None:
            after_write_hook(resolved, diff)
        return ToolExecutionResult(
            "write_file",
            True,
            f"Wrote {rel} ({len(content.splitlines())} lines).\n{diff}",
            diff=diff,
            edited_path=rel,
        )

    def grep_search(
        pattern: str,
        path: str = ".",
        glob: str | None = None,
        max_results: int = 60,
    ) -> ToolExecutionResult:
        target = registry.resolve_workspace_path(path, allow_outside=False)
        if not target.exists():
            return ToolExecutionResult("grep_search", False, f"Path not found: {path}")

        rg = shutil.which("rg")
        if rg:
            cmd = [rg, "-n", "--no-heading", "--color", "never", "-m", str(max_results)]
            if glob:
                cmd.extend(["-g", glob])
            cmd.extend(["--", pattern, str(target)])
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=15,
                    check=False,
                )
                if proc.returncode in (0, 1):
                    lines = proc.stdout.splitlines()[:max_results]
                    if not lines:
                        return ToolExecutionResult("grep_search", True, f"No matches for `{pattern}`.")
                    root_str = str(registry.workspace_root)
                    cleaned = [
                        ln.replace(root_str + os.sep, "").replace(root_str + "/", "")
                        for ln in lines
                    ]
                    return ToolExecutionResult("grep_search", True, "\n".join(cleaned))
            except Exception:
                pass

        # Pure-Python fallback
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            return ToolExecutionResult("grep_search", False, f"Invalid regex: {exc}")

        hits: list[str] = []
        for fpath in _walk_workspace_files(registry.workspace_root, target):
            rel = str(fpath.relative_to(registry.workspace_root))
            if glob and not fnmatch.fnmatch(fpath.name, glob) and not fnmatch.fnmatch(rel, glob):
                continue
            try:
                raw = fpath.read_bytes()
                if b"\x00" in raw[:2048]:
                    continue
                for idx, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{rel}:{idx}:{line[:200]}")
                        if len(hits) >= max_results:
                            return ToolExecutionResult("grep_search", True, "\n".join(hits))
            except Exception:
                continue
        return ToolExecutionResult(
            "grep_search",
            True,
            "\n".join(hits) if hits else f"No matches for `{pattern}`.",
        )

    def find_files(
        pattern: str = "*",
        path: str = ".",
        max_results: int = 100,
    ) -> ToolExecutionResult:
        target = registry.resolve_workspace_path(path, allow_outside=False)
        if not target.exists():
            return ToolExecutionResult("find_files", False, f"Path not found: {path}")
        matches: list[str] = []
        pat_low = pattern.lower()
        for fpath in _walk_workspace_files(registry.workspace_root, target):
            rel = str(fpath.relative_to(registry.workspace_root))
            if (
                fnmatch.fnmatch(fpath.name.lower(), pat_low)
                or fnmatch.fnmatch(rel.lower(), pat_low)
                or (pat_low != "*" and pat_low in rel.lower())
            ):
                matches.append(rel)
                if len(matches) >= max_results:
                    break
        return ToolExecutionResult(
            "find_files",
            True,
            "\n".join(matches) if matches else f"No files matching `{pattern}`.",
        )

    def repo_map(path: str = ".", max_files: int = 50) -> ToolExecutionResult:
        target = registry.resolve_workspace_path(path, allow_outside=False)
        if not target.exists():
            return ToolExecutionResult("repo_map", False, f"Path not found: {path}")
        supported = {".py", ".rs", ".c", ".h", ".cpp", ".hpp", ".cu", ".ts", ".tsx", ".js", ".jsx", ".go"}
        out: list[str] = []
        count = 0
        for fpath in _walk_workspace_files(registry.workspace_root, target):
            if fpath.suffix.lower() not in supported:
                continue
            rel = str(fpath.relative_to(registry.workspace_root))
            syms = extract_symbols(fpath)
            if syms:
                out.append(f"{rel}:\n  " + "\n  ".join(syms))
            else:
                out.append(f"{rel}")
            count += 1
            if count >= max_files:
                break
        return ToolExecutionResult(
            "repo_map",
            True,
            "\n".join(out) if out else "No supported source files found.",
        )

    registry.register(
        ToolDef(
            name="read_file",
            description="Read a line range from a file with line numbers.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to workspace or absolute."},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 250},
                },
                "required": ["path"],
            },
            handler=read_file,
            permission="read",
        )
    )
    registry.register(
        ToolDef(
            name="edit_file",
            description="Replace an exact string in a workspace file and preview the unified diff.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean", "default": False},
                },
                "required": ["path", "old_string", "new_string"],
            },
            handler=edit_file,
            permission="write",
        )
    )
    registry.register(
        ToolDef(
            name="multi_edit",
            description="Apply multiple sequential exact-match edits to a single file atomically.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_string": {"type": "string"},
                                "new_string": {"type": "string"},
                                "replace_all": {"type": "boolean"},
                            },
                            "required": ["old_string", "new_string"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
            handler=multi_edit,
            permission="write",
        )
    )
    registry.register(
        ToolDef(
            name="write_file",
            description="Create or overwrite a workspace file with full content.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            handler=write_file,
            permission="write",
        )
    )
    registry.register(
        ToolDef(
            name="grep_search",
            description="Search file contents with regex (ripgrep-accelerated with Python fallback).",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                    "glob": {"type": "string"},
                    "max_results": {"type": "integer", "default": 60},
                },
                "required": ["pattern"],
            },
            handler=grep_search,
            permission="read",
        )
    )
    registry.register(
        ToolDef(
            name="find_files",
            description="Find files in the workspace matching a glob or substring.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "default": "*"},
                    "path": {"type": "string", "default": "."},
                    "max_results": {"type": "integer", "default": 100},
                },
            },
            handler=find_files,
            permission="read",
        )
    )
    registry.register(
        ToolDef(
            name="repo_map",
            description="Build a compact symbol outline (classes, functions, structs, kernels) across the repo.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                    "max_files": {"type": "integer", "default": 50},
                },
            },
            handler=repo_map,
            permission="read",
        )
    )
