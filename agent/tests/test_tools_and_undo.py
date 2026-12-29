"""Tests for file tools, repo_map, CheckpointManager /undo, guardrails, and project verifiers."""

from __future__ import annotations

import asyncio
from pathlib import Path

from ese_agent.tools.files import register_file_tools
from ese_agent.tools.git_tools import CheckpointManager, register_git_tools
from ese_agent.tools.registry import ToolRegistry
from ese_agent.tools.shell import ShellExecutor, register_shell_tools
from ese_agent.tools.verify import detect_verifiers, register_verify_tools, run_verifier
from ese_agent.tools.web import register_web_tools


def test_file_tools_repo_map_and_undo_checkpoints(tmp_path: Path) -> None:
    (tmp_path / "src.py").write_text(
        "class Engine:\n    def run(self):\n        return 1\n\ndef helper():\n    return 2\n",
        encoding="utf-8",
    )
    (tmp_path / "lib.rs").write_text(
        "pub struct SlotPool { n: usize }\npub fn allocate(x: usize) -> usize { x }\n",
        encoding="utf-8",
    )

    cp = CheckpointManager(tmp_path)
    reg = ToolRegistry(tmp_path, mode="yolo")
    register_file_tools(reg, before_write_hook=cp.snapshot_before_write)
    register_git_tools(reg, checkpoints=cp)

    async def _run() -> None:
        r_read = await reg.execute("read_file", {"path": "src.py", "start_line": 1, "end_line": 10})
        assert r_read.ok and "class Engine" in r_read.output

        r_map = await reg.execute("repo_map", {})
        assert r_map.ok and "class Engine(run)" in r_map.output and "fn allocate" in r_map.output

        r_grep = await reg.execute("grep_search", {"pattern": "helper"})
        assert r_grep.ok and "src.py:5" in r_grep.output

        r_find = await reg.execute("find_files", {"pattern": "*.rs"})
        assert r_find.ok and "lib.rs" in r_find.output

        # Checkpoint 1: edit src.py
        cp.begin("edit-1")
        r_edit = await reg.execute(
            "edit_file",
            {"path": "src.py", "old_string": "return 1", "new_string": "return 42"},
        )
        assert r_edit.ok and "-        return 1" in r_edit.diff and "+        return 42" in r_edit.diff
        cp.commit()

        # Checkpoint 2: create brand-new file
        cp.begin("write-2")
        r_new = await reg.execute("write_file", {"path": "extra.txt", "content": "hello\n"})
        assert r_new.ok and (tmp_path / "extra.txt").is_file()
        cp.commit()

        # Undo step 2 removes newly created file
        restored2 = cp.undo(1)
        assert "extra.txt" in restored2
        assert not (tmp_path / "extra.txt").exists()

        # Undo step 1 restores original src.py content
        restored1 = cp.undo(1)
        assert "src.py" in restored1
        assert "return 1" in (tmp_path / "src.py").read_text(encoding="utf-8")

        # Multi-edit test
        r_multi = await reg.execute(
            "multi_edit",
            {
                "path": "src.py",
                "edits": [
                    {"old_string": "return 1", "new_string": "return 10"},
                    {"old_string": "return 2", "new_string": "return 20"},
                ],
            },
        )
        assert r_multi.ok
        txt = (tmp_path / "src.py").read_text(encoding="utf-8")
        assert "return 10" in txt and "return 20" in txt

    asyncio.run(_run())


def test_permission_modes_guardrails_and_verifier(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_ok.py").write_text("def test_one():\n    assert 1 + 1 == 2\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")

    # Safe mode refuses write when confirm_fn returns False
    reg = ToolRegistry(tmp_path, mode="safe", confirm_fn=lambda _n, _a, _p: False)
    register_file_tools(reg)
    register_shell_tools(reg, ShellExecutor(tmp_path))
    register_verify_tools(reg)
    register_web_tools(reg, offline=True)

    async def _run() -> None:
        r_blocked = await reg.execute("write_file", {"path": "x.txt", "content": "nope"})
        assert r_blocked.ok is False and r_blocked.blocked is True

        # Even in yolo mode, hard catastrophic command guardrail blocks `rm -rf /`
        reg.mode = "yolo"
        r_cat = await reg.execute("run_shell", {"command": "rm -rf /"})
        assert r_cat.ok is False and r_cat.blocked is True

        # Offline mode blocks web_fetch
        r_web = await reg.execute("web_fetch", {"url": "https://example.com"})
        assert r_web.ok is False and r_web.blocked is True

        # Auto-detected pytest verifier runs and passes
        specs = detect_verifiers(tmp_path)
        assert any(s.name == "pytest" for s in specs)
        rep = await run_verifier(tmp_path)
        assert rep.passed is True and rep.exit_code == 0

    asyncio.run(_run())


def test_windows_shell_verifier_and_guardrail_compat(tmp_path: Path, monkeypatch) -> None:
    import os
    from types import SimpleNamespace
    from unittest import mock

    from ese_agent.ese.client import locate_ese_launcher
    from ese_agent.tools.registry import is_hard_destructive_command
    from ese_agent.tools.shell import terminate_process_tree

    # Windows catastrophic commands blocked in guardrail
    assert is_hard_destructive_command(r"rd /s /q C:\ ") is not None
    assert is_hard_destructive_command("format C: /q") is not None
    assert is_hard_destructive_command(r"Remove-Item -Recurse -Force C:\ ") is not None
    assert is_hard_destructive_command("echo hello") is None

    # Verifier quotes executable paths containing spaces on Windows
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    monkeypatch.setattr("ese_agent.tools.verify.os", SimpleNamespace(name="nt", environ=os.environ))
    monkeypatch.setattr("ese_agent.tools.verify.sys.executable", r"C:\Program Files\Python312\python.exe")
    specs = detect_verifiers(tmp_path)
    pytest_spec = next(s for s in specs if s.name == "pytest")
    assert pytest_spec.command.startswith('"C:\\Program Files\\Python312\\python.exe"')

    # Frozen exe returns itself from locate_ese_launcher instead of `[ese.exe, tools/ese.py]`
    monkeypatch.setattr("ese_agent.ese.client.sys.frozen", True, raising=False)
    monkeypatch.setattr("ese_agent.ese.client.sys.executable", r"C:\ESE Studio\ese\ese.exe")
    assert locate_ese_launcher(tmp_path) == [r"C:\ESE Studio\ese\ese.exe"]

    # Windows terminate_process_tree invokes taskkill /T /F
    fake_proc = mock.Mock(pid=4242)
    monkeypatch.setattr("ese_agent.tools.shell.os", SimpleNamespace(name="nt", environ=os.environ))
    with mock.patch("ese_agent.tools.shell.subprocess.run") as run_mock:
        terminate_process_tree(fake_proc)
    run_mock.assert_called_once()
    assert run_mock.call_args.args[0] == ["taskkill", "/PID", "4242", "/T", "/F"]
