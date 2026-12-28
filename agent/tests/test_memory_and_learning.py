"""Tests for 3-tier Continuous Learning Engine, Error-to-Fix Reflex Hook, Distiller, and RLVR Exporter."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from ese_agent.memory.distiller import MemoryDistiller, TurnTrace
from ese_agent.memory.rlvr_export import export_rlvr_jsonl, redact_secrets
from ese_agent.memory.store import MemoryStore, normalize_error_signature
from ese_agent.tools.shell import ShellExecutor


def test_memory_store_tiers_and_immutable_prefix(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "AGENTS.md").write_text("Always keep C++ headers warning-free.\n", encoding="utf-8")
    skills_dir = repo / ".ese-agent" / "skills"
    skills_dir.mkdir(parents=True)
    (skills_dir / "testing.md").write_text("Run pytest -q before finishing.\n", encoding="utf-8")

    store = MemoryStore(
        repo,
        global_db=tmp_path / "global_mem.db",
        repo_db=repo / ".ese-agent" / "memory.db",
    )

    # Tier 1: episodes
    ep_id = store.record_episode(
        "Fix tokenizer unicode edge case",
        files=["tokenizer.py"],
        commands=["pytest -q"],
        outcome="done",
        summary="Handled surrogate pairs safely.",
    )
    assert ep_id > 0
    eps = store.search_episodes("tokenizer unicode")
    assert len(eps) == 1 and "surrogate" in eps[0].summary

    # Tier 2: error-to-fix reflex (normalizes line numbers & paths)
    sig1 = normalize_error_signature("/a/b/foo.py:12: ModuleNotFoundError: No module named 'zstd'", "pytest")
    sig2 = normalize_error_signature("/x/y/bar.py:99: ModuleNotFoundError: No module named 'zstd'", "pytest")
    assert sig1 == sig2

    rf = store.record_error_reflex(
        "/a/b/foo.py:12: ModuleNotFoundError: No module named 'zstd'",
        command="pytest -q",
        fix_summary="Use stdlib zlib fallback when optional zstd package is absent.",
        fix_files=["compress.py"],
    )
    assert rf.verified_count == 1
    hits = store.lookup_error_reflex(
        "/other/path/baz.py:55: ModuleNotFoundError: No module named 'zstd'",
        command="pytest tests/",
    )
    assert len(hits) >= 1 and "zlib fallback" in hits[0].fix_summary

    # Tier 3: procedural skills with token budget & deterministic immutable prefix
    store.upsert_skill("no-shell-sleep", "Never use shell sleep in polling loops.", scope="global", confidence=0.9)
    store.upsert_skill("use-uv", "Prefer pytest -q for fast Python verification.", scope="repo", confidence=0.85)
    recalled = store.recall_skills("pytest verification", token_budget=200)
    assert len(recalled) >= 1

    prefix1 = store.build_immutable_memory_prefix()
    prefix2 = store.build_immutable_memory_prefix()
    assert prefix1 == prefix2
    assert "AGENTS.md" in prefix1
    assert "testing.md" in prefix1
    assert "no-shell-sleep" in prefix1

    assert store.forget_skill("no-shell-sleep") == 1


def test_shell_executor_surfaces_error_reflex_and_distiller_captures_fix(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    store = MemoryStore(
        repo,
        global_db=tmp_path / "g.db",
        repo_db=repo / ".ese-agent" / "memory.db",
    )
    distiller = MemoryDistiller(store)

    # Distiller observes failed command -> edit -> passing command + user correction
    trace = TurnTrace(
        goal="Fix missing import in app.py",
        user_messages=["Please fix this and never use wildcard imports in app.py."],
        edited_files=["app.py"],
        commands=[
            {"command": "python3 -c \"import nonexistent_xyz_mod\"", "exit_code": 1, "output": "ModuleNotFoundError: No module named 'nonexistent_xyz_mod'"},
            {"command": "python3 -c \"print('ok')\"", "exit_code": 0, "output": "ok"},
        ],
        outcome="done",
        summary="Replaced missing module with stdlib json.",
    )
    rep = distiller.distill_heuristic(trace)
    assert rep.reflexes_added == 1
    assert rep.skills_added >= 1
    assert any("never-use-wildcard" in t for t in rep.extracted_titles)

    # Now ShellExecutor runs a failing command with the same error signature -> auto-surfaces the reflex!
    async def _run() -> None:
        sh = ShellExecutor(repo, memory_store=store)
        res = await sh.run('python3 -c "import nonexistent_xyz_mod"')
        assert res.ok is False
        assert res.meta["reflex_hit"] is True
        assert "ESE Memory Reflex" in res.output
        assert "stdlib json" in res.output

    asyncio.run(_run())


def test_secret_redaction_and_rlvr_jsonl_export(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    store = MemoryStore(repo, global_db=tmp_path / "g.db", repo_db=repo / ".ese-agent" / "memory.db")

    leaked = (
        "OPENAI=sk-proj-abcdefghijklmnopqrstuvwxyz123456 "
        "GH=ghp_1234567890abcdefghijklmnop123456 "
        "HF=hf_abcdefghijklmnopqrstuvwxyz1234 "
        "AWS=AKIAIOSFODNN7EXAMPLE "
        "Authorization: Bearer supersecrettokenvalue123456789 "
        "password=my_super_secret_pw_99"
    )
    cleaned, count = redact_secrets(leaked)
    assert count >= 6
    assert "sk-proj-" not in cleaned
    assert "ghp_" not in cleaned
    assert "hf_abcd" not in cleaned
    assert "AKIAIOSFODNN7EXAMPLE" not in cleaned
    assert "supersecrettokenvalue" not in cleaned
    assert "my_super_secret_pw_99" not in cleaned

    store.record_trajectory(
        prompt="Fix auth check",
        messages=[
            {"role": "user", "content": f"Token was {leaked}"},
            {"role": "assistant", "content": "Fixed auth cleanly."},
        ],
        verification_cmd="pytest -q",
        verification_passed=True,
        reward=1.0,
        model_id="ese-test",
    )
    # Also record an unverified trajectory that should be skipped by default
    store.record_trajectory(
        prompt="Broken attempt",
        messages=[{"role": "user", "content": "x"}],
        verification_passed=False,
        reward=0.0,
    )

    out_file = tmp_path / "out.jsonl"
    stats = export_rlvr_jsonl(store, out_file)
    assert stats["exported_count"] == 1
    assert stats["redactions_applied"] >= 6
    raw_line = out_file.read_text(encoding="utf-8").strip()
    row = json.loads(raw_line)
    assert row["metadata"]["verification_passed"] is True
    assert "sk-proj-" not in raw_line
    assert "[REDACTED:" in raw_line
