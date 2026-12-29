"""Auto-detecting project verifiers (pytest, cargo, ctest, npm/pnpm, tsc, ruff, mypy, go test)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ese_agent.tools.registry import ToolDef, ToolExecutionResult, ToolRegistry
from ese_agent.tools.shell import _subprocess_group_kwargs, terminate_process_tree


def _quote_shell_executable(exe: str) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline([exe])
    return shlex.quote(exe)


def _resolve_pytest_command() -> str | None:
    if not getattr(sys, "frozen", False):
        return f"{_quote_shell_executable(sys.executable)} -B -m pytest -q"
    pytest_bin = shutil.which("pytest")
    if pytest_bin:
        return f"{_quote_shell_executable(pytest_bin)} -q"
    for name in ("python3", "python"):
        candidate = shutil.which(name)
        if not candidate:
            continue
        if os.name == "nt" and "windowsapps" in candidate.lower():
            continue
        return f"{_quote_shell_executable(candidate)} -B -m pytest -q"
    return None


@dataclass
class VerifierSpec:
    name: str
    command: str
    cwd: Path
    kind: str  # "test" | "typecheck" | "lint" | "build"


@dataclass
class VerificationReport:
    command: str
    passed: bool
    exit_code: int
    output: str
    failed_items: list[str] = field(default_factory=list)
    error_locations: list[str] = field(default_factory=list)


def detect_verifiers(repo_root: Path) -> list[VerifierSpec]:
    """Inspect repository markers and return ordered project verification commands."""
    root = Path(repo_root).resolve()
    specs: list[VerifierSpec] = []

    # Python (pytest, ruff, mypy)
    has_python = (
        (root / "pyproject.toml").is_file()
        or (root / "pytest.ini").is_file()
        or (root / "setup.py").is_file()
        or (root / "tests").is_dir()
    )
    if has_python:
        pytest_cmd = _resolve_pytest_command()
        if pytest_cmd:
            specs.append(
                VerifierSpec(
                    name="pytest",
                    command=pytest_cmd,
                    cwd=root,
                    kind="test",
                )
            )
        if shutil.which("ruff"):
            specs.append(VerifierSpec(name="ruff", command="ruff check .", cwd=root, kind="lint"))
        if shutil.which("mypy") and (root / "pyproject.toml").is_file():
            specs.append(VerifierSpec(name="mypy", command="mypy .", cwd=root, kind="typecheck"))

    # Rust (Cargo)
    if (root / "Cargo.toml").is_file() and shutil.which("cargo"):
        specs.append(VerifierSpec(name="cargo-test", command="cargo test", cwd=root, kind="test"))
        specs.append(VerifierSpec(name="cargo-check", command="cargo check", cwd=root, kind="build"))

    # C / C++ (CMake + ctest)
    if (root / "CMakeLists.txt").is_file() and (root / "build").is_dir() and shutil.which("ctest"):
        specs.append(
            VerifierSpec(
                name="ctest",
                command="ctest --test-dir build --output-on-failure",
                cwd=root,
                kind="test",
            )
        )

    # Node / TypeScript
    pkg_json = root / "package.json"
    if pkg_json.is_file():
        try:
            pkg = json.loads(pkg_json.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            pkg = {}
        scripts = pkg.get("scripts") if isinstance(pkg.get("scripts"), dict) else {}
        pm = "pnpm" if (root / "pnpm-lock.yaml").is_file() and shutil.which("pnpm") else "npm"
        if "test" in scripts and shutil.which(pm):
            specs.append(VerifierSpec(name=f"{pm}-test", command=f"{pm} test", cwd=root, kind="test"))
        if (root / "tsconfig.json").is_file() and shutil.which("npx"):
            specs.append(VerifierSpec(name="tsc", command="npx tsc --noEmit", cwd=root, kind="typecheck"))

    # Go
    if (root / "go.mod").is_file() and shutil.which("go"):
        specs.append(VerifierSpec(name="go-test", command="go test ./...", cwd=root, kind="test"))

    return specs


_FAILED_TEST_RE = re.compile(r"^(?:FAILED|FAIL)\s+([^\s]+)", re.MULTILINE)
_FILE_LINE_RE = re.compile(r"([A-Za-z0-9_./-]+\.(?:py|rs|ts|tsx|js|c|cpp|h|hpp|go):\d+)")


async def run_verifier(
    repo_root: Path,
    *,
    command: str | None = None,
    target: str | None = None,
    timeout: float = 120.0,
) -> VerificationReport:
    """Run explicit or auto-detected verifier command and extract structured diagnostics."""
    root = Path(repo_root).resolve()
    cmd = (command or "").strip()
    if not cmd:
        specs = detect_verifiers(root)
        if not specs:
            return VerificationReport(
                command="",
                passed=True,
                exit_code=0,
                output="No automatic test verifier detected in workspace.",
            )
        cmd = specs[0].command
    if target:
        cmd = f"{cmd} {target}"

    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = await asyncio.create_subprocess_shell(
        cmd,
        cwd=str(root),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=env,
        **_subprocess_group_kwargs(),
    )
    try:
        raw, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        rc = int(proc.returncode or 0)
    except asyncio.CancelledError:
        terminate_process_tree(proc)
        raise
    except asyncio.TimeoutError:
        terminate_process_tree(proc)
        try:
            await asyncio.wait_for(proc.communicate(), timeout=3.0)
        except Exception:
            pass
        raw = b"Verifier timed out."
        rc = -1

    text = raw.decode("utf-8", errors="replace").strip()
    if len(text) > 12000:
        text = text[:4000] + "\n... [truncated] ...\n" + text[-7500:]
    failed_items = list(dict.fromkeys(_FAILED_TEST_RE.findall(text)))[:20]
    error_locs = list(dict.fromkeys(_FILE_LINE_RE.findall(text)))[:20]

    return VerificationReport(
        command=cmd,
        passed=(rc == 0),
        exit_code=rc,
        output=text,
        failed_items=failed_items,
        error_locations=error_locs,
    )


def register_verify_tools(registry: ToolRegistry) -> None:
    async def verify_project(
        command: str = "",
        target: str = "",
        timeout: float = 120.0,
    ) -> ToolExecutionResult:
        rep = await run_verifier(
            registry.workspace_root,
            command=command or None,
            target=target or None,
            timeout=timeout,
        )
        status = "PASS" if rep.passed else f"FAIL (exit {rep.exit_code})"
        summary = f"Verifier [{status}]: {rep.command}\n{rep.output}"
        return ToolExecutionResult(
            "run_verifier",
            rep.passed,
            summary.strip(),
            exit_code=rep.exit_code,
            meta={
                "failed_items": rep.failed_items,
                "error_locations": rep.error_locations,
                "command": rep.command,
            },
        )

    registry.register(
        ToolDef(
            name="run_verifier",
            description="Auto-detect and run the repository test/build verifier (pytest, cargo, ctest, npm, tsc, ruff, go test) or a custom verify command.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "default": ""},
                    "target": {"type": "string", "default": ""},
                    "timeout": {"type": "number", "default": 120},
                },
            },
            handler=verify_project,
            permission="exec",
        )
    )
