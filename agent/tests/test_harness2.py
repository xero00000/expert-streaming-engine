"""Tests for Harness² recursive self-improvement: 8 editable components, KV hashing, rollback, Propose -> Parallel Probe -> Compose -> Experience Reflector."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import httpx

from ese_agent.config import AgentConfig
from ese_agent.ese.client import ESEClient
from ese_agent.ese.slot_pool import SlotPool
from ese_agent.harness.evolve import EvolveConfig, HarnessEvolver
from ese_agent.harness.reflector import ExperienceReflector
from ese_agent.harness.surface import HARNESS_COMPONENTS, HarnessEdit, HarnessSurface
from ese_agent.memory.store import MemoryStore


def _init_buggy_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "calc.py").write_text("def clamp(x: int, lo: int, hi: int) -> int:\n    return x\n", encoding="utf-8")
    tdir = repo / "tests"
    tdir.mkdir()
    (tdir / "test_calc.py").write_text(
        "from calc import clamp\n\n"
        "def test_clamp():\n"
        "    assert clamp(-5, 0, 10) == 0\n"
        "    assert clamp(15, 0, 10) == 10\n"
        "    assert clamp(5, 0, 10) == 5\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo, check=True)


def test_harness_surface_all_8_components_kv_hash_and_rollback(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    gdir = tmp_path / "global_agent"
    surf = HarnessSurface(repo, global_dir=gdir)

    # All 8 components exist and are readable
    assert len(HARNESS_COMPONENTS) == 8
    for fname in ("system_prompt.md", "guardrails.md", "memory.md", "tool_guidance.md", "subagents.toml"):
        assert (surf.harness_dir / fname).is_file()
    for dname in ("skills", "scripts", "plugins"):
        assert (surf.harness_dir / dname).is_dir()

    blueprints = surf.read_subagent_blueprints()
    assert {"scout", "builder", "verifier", "reviewer"}.issubset(blueprints.keys())

    # Deterministic KV-prefix hashing
    prefix_a, hash_a = surf.render_immutable_prefix()
    prefix_b, hash_b = surf.render_immutable_prefix()
    assert prefix_a == prefix_b
    assert hash_a == hash_b

    initial_snap = surf.history()[-1]

    # Sync memory.md from SQLite MemoryStore
    mem = MemoryStore(repo, global_db=tmp_path / "g.db", repo_db=repo / ".ese-agent" / "memory.db")
    mem.upsert_skill("strict-types", "Use explicit type annotations on public functions.", scope="repo")
    surf.sync_memory_md(mem)
    assert "strict-types" in surf.read_component("memory.md")

    # Apply edits across file AND directory components (guardrails, skills/, scripts/, plugins/)
    snap2, changed = surf.apply_edits(
        [
            HarnessEdit("guardrails.md", "append", "- Verify boundary clamps explicitly.", rationale="clamp guard"),
            HarnessEdit("skills", "write", "# Clamp Playbook\nAlways check lo <= x <= hi.\n", subpath="clamp.md"),
            HarnessEdit("scripts", "write", "#!/usr/bin/env bash\necho ok\n", subpath="check.sh"),
            HarnessEdit("plugins", "write", '{"name":"lint-hook","enabled":true}\n', subpath="lint.json"),
        ],
        label="v2-edits",
    )
    assert snap2 is not None
    assert len(changed) == 4
    assert surf.content_hash() != hash_a
    assert "clamp.md" in surf.list_dir_component("skills")
    assert "check.sh" in surf.list_dir_component("scripts")
    assert "lint.json" in surf.list_dir_component("plugins")

    prefix_v2, hash_v2 = surf.render_immutable_prefix()
    assert hash_v2 == snap2.content_hash
    assert "Clamp Playbook" in prefix_v2
    assert "check.sh" in prefix_v2
    assert "lint.json" in prefix_v2

    # Diff against initial snapshot shows the edits
    diff = surf.diff_snapshot(initial_snap.id)
    assert "Verify boundary clamps explicitly" in diff

    # Rollback cleanly restores original state & hash
    rb_snap = surf.rollback(initial_snap.id)
    assert rb_snap.content_hash == hash_a
    assert surf.list_dir_component("skills") == []
    assert "Verify boundary clamps explicitly" not in surf.read_component("guardrails.md")


def test_harness2_end_to_end_propose_parallel_probe_compose_and_reflect(tmp_path: Path) -> None:
    repo = tmp_path / "clamp_repo"
    _init_buggy_repo(repo)
    gdir = tmp_path / "global_agent"

    seen_probe_slots: set[int] = set()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body["messages"]
        sys_txt = msgs[0]["content"]
        user_txt = msgs[1]["content"]
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]

        # 1. Proposer call: propose K=1 invariant + K=1 domain edit
        if "Propose exactly" in user_txt:
            proposals = {
                "proposals": [
                    {
                        "id": "inv_1",
                        "kind": "invariant",
                        "component": "guardrails.md",
                        "action": "append",
                        "subpath": "",
                        "content": "- INVARIANT_FIX_CLAMP: Always enforce lower and upper bounds via max(lo, min(hi, x)).",
                        "rationale": "Explicitly enforce min/max clamping invariants before finishing.",
                    },
                    {
                        "id": "dom_1",
                        "kind": "domain",
                        "component": "skills",
                        "subpath": "bounds_check.md",
                        "action": "write",
                        "content": "# Bounds Check\nDOMAIN_CLAMP_OK: verify negative and overflow bounds with pytest.\n",
                        "rationale": "Add domain bounds-checking playbook for numerical helpers.",
                    },
                ]
            }
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": json.dumps(proposals)}, "finish_reason": "stop"}]},
                headers={"content-type": "application/json"},
            )

        # 2. Experience Reflector LLM reflection call
        if "Reflect on why these adopted harness edits outperformed" in user_txt:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "lesson": "Adding explicit boundary-invariant guardrails improves first-pass test verification.",
                                        "component": "guardrails.md",
                                    }
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ]
                },
                headers={"content-type": "application/json"},
            )

        # 3. Probe executions (baseline vs candidate harnesses on distinct ESE slots)
        if "id_slot" in body:
            seen_probe_slots.add(int(body["id_slot"]))

        if tool_msgs:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "Finished probe."}, "finish_reason": "stop"}]},
                headers={"content-type": "application/json"},
            )

        # Candidate harnesses that received either INVARIANT_FIX_CLAMP or DOMAIN_CLAMP_OK apply the real fix;
        # baseline omits the upper clamp so pytest fails on baseline and passes on the evolved candidates!
        if "INVARIANT_FIX_CLAMP" in sys_txt or "DOMAIN_CLAMP_OK" in sys_txt:
            tc = {
                "id": "c_fix",
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "arguments": json.dumps(
                        {
                            "path": "calc.py",
                            "old_string": "    return x",
                            "new_string": "    return max(lo, min(hi, x))",
                        }
                    ),
                },
            }
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [tc]}, "finish_reason": "tool_calls"}]},
                headers={"content-type": "application/json"},
            )

        # Baseline writes an incomplete fix (fails test_clamp)
        tc_base = {
            "id": "c_base",
            "type": "function",
            "function": {
                "name": "edit_file",
                "arguments": json.dumps(
                    {
                        "path": "calc.py",
                        "old_string": "    return x",
                        "new_string": "    return max(lo, x)",
                    }
                ),
            },
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [tc_base]}, "finish_reason": "tool_calls"}]},
            headers={"content-type": "application/json"},
        )

    async def _run() -> None:
        cfg = AgentConfig.load(
            cwd=repo,
            env={"HOME": str(tmp_path), "ESE_AGENT_HOME": str(gdir), "ESE_ENDPOINT": "http://mock.ese:8080"},
        )
        surface = HarnessSurface(repo, global_dir=gdir)
        reflector = ExperienceReflector(global_dir=gdir)
        pool = SlotPool(total_slots=4)

        async with ESEClient(cfg.endpoint, default_model="ese-test", transport=httpx.MockTransport(handler)) as client:
            evolver = HarnessEvolver(
                cfg,
                surface,
                reflector,
                client,
                pool,
                evolve_config=EvolveConfig(k_per_kind=1, mode="parallel", model="ese-test"),
            )
            outcome = await evolver.evolve("Implement clamp(x, lo, hi) cleanly in calc.py")

        # Main workspace MUST stay untouched by isolated probing sandboxes!
        assert "return x" in (repo / "calc.py").read_text(encoding="utf-8")

        # Baseline failed pytest while parallel candidate harnesses passed and were composed!
        assert outcome.baseline.verify_passed is False
        assert outcome.adopted is True
        assert len(outcome.candidates) == 2
        assert all(c.verify_passed is True for c in outcome.candidates)
        assert len(outcome.winning_proposals) == 2  # composed invariant + domain on disjoint components!
        assert len(seen_probe_slots) >= 2  # fanned out across distinct ESE slots
        assert outcome.snapshot is not None

        # Live harness surface now includes BOTH adopted edits
        assert "INVARIANT_FIX_CLAMP" in surface.read_component("guardrails.md")
        assert "bounds_check.md" in surface.list_dir_component("skills")

        # Persistent Improvement Harness updated on disk (JSON + MD) and guides next Propose!
        assert reflector.json_path.is_file()
        assert reflector.md_path.is_file()
        reloaded = ExperienceReflector(global_dir=gdir)
        assert len(reloaded.state.lessons) >= 2
        guidance = reloaded.render_proposer_guidance()
        assert "Proven Harness Patterns" in guidance
        assert "guardrails.md" in guidance

    asyncio.run(_run())
