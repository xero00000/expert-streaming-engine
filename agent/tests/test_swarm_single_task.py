"""End-to-end Single-Task Swarm (scout -> parallel builders -> verifier @builder heal -> reviewer) + Race Mode tests."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import httpx

from ese_agent.ese.client import ESEClient
from ese_agent.ese.slot_pool import SlotPool
from ese_agent.swarm.blackboard import Blackboard
from ese_agent.swarm.coordinator import SwarmCoordinator


def _init_temp_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "alpha.py").write_text("def add(a: int, b: int) -> int:\n    return 0\n", encoding="utf-8")
    (repo / "beta.py").write_text("def mul(a: int, b: int) -> int:\n    return 0\n", encoding="utf-8")
    tests_dir = repo / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_math.py").write_text(
        "from alpha import add\nfrom beta import mul\n\n"
        "def test_add():\n    assert add(2, 3) == 5\n\n"
        "def test_mul():\n    assert mul(3, 4) == 12\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo, check=True)


def _json_chat_resp(content: str = "", tool_calls: list[dict] | None = None) -> httpx.Response:
    msg: dict = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return httpx.Response(
        200,
        json={
            "choices": [{"message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 18},
            "timings": {"predicted_per_second": 75.0},
        },
        headers={"content-type": "application/json"},
    )


def _tc(cid: str, name: str, args: dict) -> dict:
    return {
        "id": cid,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def test_blackboard_atomic_file_leases_and_mentions(tmp_path: Path) -> None:
    bb = Blackboard(tmp_path / "bb.db", goal="Implement math ops")
    ok1, h1 = bb.claim_lease("alpha.py", "builder-1", task_id="t1")
    ok2, h2 = bb.claim_lease("alpha.py", "builder-2", task_id="t2")
    assert ok1 is True and h1 == "builder-1"
    assert ok2 is False and h2 == "builder-1"

    assert bb.release_lease("alpha.py", "builder-1") is True
    ok3, h3 = bb.claim_lease("alpha.py", "builder-2", task_id="t2")
    assert ok3 is True and h3 == "builder-2"

    # Deduplicated facts & @mention polling
    bb.add_fact("test_cmd", "pytest -q", author="scout")
    bb.add_fact("test_cmd", "python3 -m pytest -q", author="scout")
    facts = bb.list_facts()
    assert len(facts) == 1
    assert "pytest" in facts[0].content

    m = bb.post_message("verifier", "@builder-1", "alpha.py failed test_add")
    polled = bb.poll_messages("builder-1")
    assert len(polled) == 1 and polled[0].id == m.id


def test_end_to_end_single_task_swarm_with_self_healing_loop(tmp_path: Path) -> None:
    repo = tmp_path / "math_repo"
    _init_temp_git_repo(repo)

    slots_observed: set[int] = set()
    alpha_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal alpha_attempts
        body = json.loads(request.content.decode("utf-8"))
        if "id_slot" in body:
            slots_observed.add(int(body["id_slot"]))
        msgs = body["messages"]
        sys_txt = msgs[0]["content"]
        user_txt = msgs[1]["content"]
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]

        # 1. Planner call -> returns 2 parallel builder tasks
        if "Decompose this single engineering task" in user_txt:
            plan = {
                "builders": [
                    {
                        "id": "t_build_alpha",
                        "title": "Implement add() in alpha.py",
                        "description": "Implement add(a, b) returning a + b in alpha.py.",
                        "target_files": ["alpha.py"],
                        "acceptance_criteria": "test_add passes",
                    },
                    {
                        "id": "t_build_beta",
                        "title": "Implement mul() in beta.py",
                        "description": "Implement mul(a, b) returning a * b in beta.py.",
                        "target_files": ["beta.py"],
                        "acceptance_criteria": "test_mul passes",
                    },
                ]
            }
            return _json_chat_resp(json.dumps(plan))

        # 2. Scout -> posts shared fact about test command and files
        if "Swarm Scout" in sys_txt:
            if not tool_msgs:
                return _json_chat_resp(
                    tool_calls=[
                        _tc("s1", "find_files", {"pattern": "*.py"}),
                        _tc("s2", "post_fact", {"key": "repo_layout", "content": "alpha.py, beta.py, tests/test_math.py"}),
                    ]
                )
            return _json_chat_resp("Mapped repo and published shared facts.")

        # 3. Builder implementing alpha.py (intentionally buggy on attempt #1, fixed on heal attempt #2!)
        if "Swarm Builder" in sys_txt and "t_build_alpha" in user_txt:
            if not tool_msgs:
                alpha_attempts += 1
                if "FAILURE FEEDBACK TO FIX" not in user_txt:
                    # First attempt writes wrong formula `a - b` so verifier catches it!
                    return _json_chat_resp(
                        tool_calls=[
                            _tc("b1a", "claim_file", {"path": "alpha.py"}),
                            _tc("b1b", "edit_file", {"path": "alpha.py", "old_string": "return 0", "new_string": "return a - b"}),
                        ]
                    )
                # Self-healing attempt fixes `a - b` -> `a + b`!
                return _json_chat_resp(
                    tool_calls=[
                        _tc("b1c", "claim_file", {"path": "alpha.py"}),
                        _tc("b1d", "edit_file", {"path": "alpha.py", "old_string": "return a - b", "new_string": "return a + b"}),
                    ]
                )
            return _json_chat_resp("Updated alpha.py cleanly.")

        # 4. Builder implementing beta.py concurrently
        if "Swarm Builder" in sys_txt and "t_build_beta" in user_txt:
            if not tool_msgs:
                return _json_chat_resp(
                    tool_calls=[
                        _tc("b2a", "claim_file", {"path": "beta.py"}),
                        _tc("b2b", "edit_file", {"path": "beta.py", "old_string": "return 0", "new_string": "return a * b"}),
                    ]
                )
            return _json_chat_resp("Updated beta.py cleanly.")

        # 5. Verifier -> executes real pytest via run_verifier; auto-router handles failure -> @builder heal
        if "Swarm Verifier" in sys_txt:
            if not tool_msgs:
                return _json_chat_resp(tool_calls=[_tc("v1", "run_verifier", {})])
            return _json_chat_resp("Verification step completed.")

        # 6. Reviewer -> inspects git_diff and posts review verdict
        if "Swarm Reviewer" in sys_txt:
            if not tool_msgs:
                return _json_chat_resp(tool_calls=[_tc("r1", "git_diff", {})])
            return _json_chat_resp("LGTM: add() and mul() diffs are minimal and verified.")

        return _json_chat_resp("Done.")

    async def _run() -> None:
        pool = SlotPool(total_slots=6)
        snapshots_seen: list[int] = []
        async with ESEClient("http://mock.ese:8080", default_model="ese-test", transport=httpx.MockTransport(handler)) as client:
            coord = SwarmCoordinator(
                repo,
                client,
                pool,
                model="ese-test",
                max_builders=2,
                use_worktrees=False,
                enable_reviewer=True,
                max_heal_rounds=3,
                on_update=lambda snap: snapshots_seen.append(len(snap.tasks)),
            )
            outcome = await coord.run_swarm("Implement add() in alpha.py and mul() in beta.py")

        assert outcome.success is True
        assert outcome.tasks_done == outcome.tasks_total == 5
        assert alpha_attempts == 2  # failed first, healed after verifier @mention!
        assert len(slots_observed) >= 3  # concurrent workers pinned to distinct ESE slots
        assert "return a + b" in (repo / "alpha.py").read_text(encoding="utf-8")
        assert "return a * b" in (repo / "beta.py").read_text(encoding="utf-8")
        # Confirm @mention message bus recorded verifier -> builder healing message
        assert any(m.sender == "verifier" and "t_build_alpha" in m.body for m in outcome.snapshot.messages)
        assert snapshots_seen

    asyncio.run(_run())


def test_competitive_race_mode_merges_cleanest_passing_worktree(tmp_path: Path) -> None:
    repo = tmp_path / "race_repo"
    _init_temp_git_repo(repo)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sys_txt = body["messages"][0]["content"]
        tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
        if tool_msgs:
            return _json_chat_resp("Done.")
        if "racer-1" in sys_txt:
            # Racer 1 produces a broken patch
            return _json_chat_resp(
                tool_calls=[
                    _tc("r1a", "edit_file", {"path": "alpha.py", "old_string": "return 0", "new_string": "return -1"}),
                ]
            )
        # Racer 2 fixes both files cleanly
        return _json_chat_resp(
            tool_calls=[
                _tc("r2a", "edit_file", {"path": "alpha.py", "old_string": "return 0", "new_string": "return a + b"}),
                _tc("r2b", "edit_file", {"path": "beta.py", "old_string": "return 0", "new_string": "return a * b"}),
            ]
        )

    async def _run() -> None:
        pool = SlotPool(total_slots=4)
        async with ESEClient("http://mock.ese:8080", transport=httpx.MockTransport(handler)) as client:
            coord = SwarmCoordinator(repo, client, pool)
            outcome = await coord.run_race("Fix add() and mul()", n_racers=2)
        assert outcome.winner is not None
        assert outcome.winner.racer_name == "racer-2"
        assert outcome.winner.passed is True
        assert outcome.merged is True
        assert "return a + b" in (repo / "alpha.py").read_text(encoding="utf-8")
        assert "return a * b" in (repo / "beta.py").read_text(encoding="utf-8")

    asyncio.run(_run())
