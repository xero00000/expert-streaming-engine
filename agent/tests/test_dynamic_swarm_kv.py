"""Unit tests for ESE Dynamic Swarm Router, GGUF KV Prescan, and DAG-Priority Hot/Warm/Cold/Cartridge Scheduler."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from ese_agent.ese.client import ChatResponse
from ese_agent.ese.slot_pool import SlotPool
from ese_agent.swarm.blackboard import Blackboard
from ese_agent.swarm.coordinator import SwarmCoordinator
from ese_agent.swarm.router import (
    AgentKVTier,
    DynamicSwarmRouter,
    KVPrescanProfile,
    KVPriorityScheduler,
    prescan_from_telemetry,
)


class _FakeKVClient:
    """Offline stand-in for ESEClient recording save/restore GDN and slot actions."""

    def __init__(self, *, gdn_ok: bool = True, telemetry: dict[str, Any] | None = None) -> None:
        self.default_model = "qwen4-test"
        self.gdn_ok = gdn_ok
        self._telemetry = telemetry or {
            "ese": {
                "elastic_kv": {
                    "active": True,
                    "size": 4096,
                    "soft_limit": 65536,
                    "max_size": 131072,
                    "bytes_per_token": 10752,
                    "grow_count": 0,
                },
                "radix": {"occupied_cells": 2048},
            }
        }
        self._props = {
            "total_slots": 4,
            "model_alias": "Qwen4-35B-Alembic-v6",
            "default_generation_settings": {"n_ctx": 4096},
        }
        self.calls: list[tuple[str, int, str]] = []

    async def ese_telemetry(self) -> dict[str, Any]:
        return self._telemetry

    async def props(self) -> dict[str, Any]:
        return self._props

    async def save_gdn_cartridge(self, slot_id: int, filename: str) -> dict[str, Any]:
        if not self.gdn_ok:
            raise RuntimeError("GDN not supported on this model")
        self.calls.append(("save_gdn", slot_id, filename))
        return {"filename": filename, "n_written": 31_457_280}

    async def restore_gdn_cartridge(self, slot_id: int, filename: str) -> dict[str, Any]:
        self.calls.append(("restore_gdn", slot_id, filename))
        return {"filename": filename, "n_read": 31_457_280}

    async def save_slot(self, slot_id: int, filename: str) -> dict[str, Any]:
        self.calls.append(("save_slot", slot_id, filename))
        return {"filename": filename}

    async def restore_slot(self, slot_id: int, filename: str) -> dict[str, Any]:
        self.calls.append(("restore_slot", slot_id, filename))
        return {"filename": filename}

    async def erase_slot(self, slot_id: int) -> dict[str, Any]:
        self.calls.append(("erase_slot", slot_id, ""))
        return {"erased": True}

    async def chat_complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> ChatResponse:
        return ChatResponse(content="Done.", completion_tokens=8, decode_tok_s=120.0)


def test_prescan_from_telemetry_detects_elastic_and_gdn() -> None:
    tel = {
        "ese": {
            "elastic_kv": {
                "active": True,
                "size": 4096,
                "soft_limit": 98304,
                "max_size": 131072,
                "bytes_per_token": 10752,
            },
            "radix": {"occupied_cells": 49152},
        }
    }
    props = {"total_slots": 4, "model_alias": "Qwen4-35B-Alembic-v6"}
    prof = prescan_from_telemetry(tel, props=props)
    assert prof.elastic_active is True
    assert prof.gdn_capable is True
    assert prof.soft_kv_limit == 98304
    assert prof.max_ctx == 131072
    assert prof.bytes_per_token == 10752
    assert prof.total_slots == 4
    assert pytest.approx(prof.pressure_ratio, rel=1e-3) == 0.5


def test_dynamic_swarm_router_scales_agents_and_ctx_per_task() -> None:
    router = DynamicSwarmRouter()
    profile = KVPrescanProfile(
        bytes_per_token=10752,
        current_ctx=4096,
        soft_kv_limit=65536,
        max_ctx=131072,
        total_slots=4,
        elastic_active=True,
        gdn_capable=True,
    )

    simple = router.plan_swarm("Fix a typo in README.md", kv_profile=profile)
    broad = router.plan_swarm(
        "Refactor the CUDA kernel pipeline across mmq.cu, mmvq.cu, llama.cpp, server-context.cpp and benchmark all tests",
        kv_profile=profile,
    )

    assert simple.complexity == "simple"
    assert simple.max_builders == 1
    assert broad.complexity == "broad"
    assert broad.max_builders > simple.max_builders
    assert broad.n_agents > simple.n_agents
    assert broad.hot_slot_budget <= profile.total_slots
    assert broad.ctx_per_agent * broad.hot_slot_budget <= profile.soft_kv_limit
    assert broad.prefer_gdn_cartridge is True
    assert broad.topology == "peer_board"


def test_blackboard_dag_priority_favors_critical_path_blockers(tmp_path: Path) -> None:
    bb = Blackboard(tmp_path / "board.db", goal="Test DAG priority")
    # t_root blocks t_mid1, t_mid2, t_leaf -> highest downstream fan-out
    bb.add_task("t_root", "Root schema", "scout", owner="scout")
    bb.add_task("t_mid1", "Build A", "builder", deps=["t_root"], owner="builder-1")
    bb.add_task("t_mid2", "Build B", "builder", deps=["t_root"], owner="builder-2")
    bb.add_task("t_leaf", "Verify all", "verifier", deps=["t_mid1", "t_mid2"], owner="verifier")

    bb.claim_next_task("scout", "scout")
    bb.update_worker_state("scout", role="scout", slot_id=0, status="working", current_task="t_root")
    bb.update_worker_state("builder-1", role="builder", slot_id=1, status="waiting", current_task="")
    bb.update_worker_state("builder-2", role="builder", slot_id=2, status="waiting", current_task="")
    bb.update_worker_state("verifier", role="verifier", slot_id=3, status="waiting", current_task="")

    prio = bb.compute_dag_priorities()
    w = prio["workers"]
    assert w["scout"]["downstream_dependents"] == 3
    assert w["scout"]["priority_score"] > w["builder-1"]["priority_score"]
    assert w["scout"]["priority_score"] > w["verifier"]["priority_score"]
    assert w["verifier"]["is_blocked"] is True

    # Peer @mention should boost a waiting agent's priority
    before = w["builder-2"]["priority_score"]
    bb.post_message("scout", "@builder-2", "Start preparing your interface now")
    after = bb.compute_dag_priorities()["workers"]["builder-2"]["priority_score"]
    assert after > before


def test_kv_priority_scheduler_spills_blocked_peers_to_gdn_cartridge_and_restores(tmp_path: Path) -> None:
    async def _run() -> None:
        bb = Blackboard(tmp_path / "sched.db", goal="Test hot/cold/cartridge")
        pool = SlotPool(4)
        client = _FakeKVClient(gdn_ok=True)

        bb.add_task("t_scout", "Scout", "scout", owner="scout")
        bb.add_task("t_b1", "Build 1", "builder", deps=["t_scout"], owner="builder-1")
        bb.add_task("t_verify", "Verify", "verifier", deps=["t_b1"], owner="verifier")
        bb.claim_next_task("scout", "scout")

        for name, role, sid, status, tid in (
            ("scout", "scout", 0, "working", "t_scout"),
            ("builder-1", "builder", 1, "waiting", ""),
            ("verifier", "verifier", 2, "waiting", ""),
        ):
            await pool.pin(name)
            bb.update_worker_state(name, role=role, slot_id=sid, status=status, current_task=tid)

        sched = KVPriorityScheduler(
            bb,
            pool,
            client=client,
            hot_slot_budget=1,
            prefer_gdn_cartridge=True,
            snapshot_prefix="test_swarm",
        )
        actions = await sched.rebalance(kv_pressure=0.85, active_agents={"scout"})

        assert sched.records["scout"].tier == AgentKVTier.HOT
        assert sched.records["verifier"].tier == AgentKVTier.CARTRIDGE
        assert any(a.agent_name == "verifier" and a.action == "demote_cartridge" for a in actions)
        assert any(c[0] == "save_gdn" and c[1] == 2 for c in client.calls)
        assert any(c[0] == "erase_slot" and c[1] == 2 for c in client.calls)

        # Now verifier unblocks and runs inference -> automatic promotion restores 30 MiB GDN cartridge!
        promo = await sched.ensure_hot("verifier", 2)
        assert promo is not None
        assert promo.action == "promote_hot"
        assert promo.from_tier == "cartridge"
        assert promo.to_tier == "hot"
        assert sched.records["verifier"].tier == AgentKVTier.HOT
        assert any(c[0] == "restore_gdn" and c[1] == 2 for c in client.calls)

    asyncio.run(_run())


def test_kv_priority_scheduler_falls_back_to_cold_snapshot_when_gdn_unavailable(tmp_path: Path) -> None:
    async def _run() -> None:
        bb = Blackboard(tmp_path / "cold.db", goal="Test cold fallback")
        pool = SlotPool(2)
        client = _FakeKVClient(gdn_ok=False)

        bb.add_task("t1", "Active", "scout", owner="scout")
        bb.add_task("t2", "Blocked", "verifier", deps=["t1"], owner="verifier")
        bb.claim_next_task("scout", "scout")
        await pool.pin("scout")
        await pool.pin("verifier")
        bb.update_worker_state("scout", role="scout", slot_id=0, status="working", current_task="t1")
        bb.update_worker_state("verifier", role="verifier", slot_id=1, status="waiting", current_task="")

        sched = KVPriorityScheduler(
            bb,
            pool,
            client=client,
            hot_slot_budget=1,
            prefer_gdn_cartridge=True,
            snapshot_prefix="cold_test",
        )
        await sched.rebalance(kv_pressure=0.9, active_agents={"scout"})
        assert sched.records["verifier"].tier == AgentKVTier.COLD
        assert any(c[0] == "save_slot" and c[1] == 1 for c in client.calls)

        promo = await sched.ensure_hot("verifier", 1)
        assert promo is not None and promo.from_tier == "cold" and promo.to_tier == "hot"
        assert any(c[0] == "restore_slot" and c[1] == 1 for c in client.calls)

    asyncio.run(_run())


def test_coordinator_auto_route_populates_dynamic_plan_and_kv_summary(tmp_path: Path) -> None:
    async def _run() -> None:
        pool = SlotPool(4)
        client = _FakeKVClient(gdn_ok=True)
        coord = SwarmCoordinator(
            tmp_path,
            client,  # type: ignore[arg-type]
            pool,
            auto_route=True,
            hot_slots=2,
        )
        custom_dag = [
            {"id": "t_scout", "title": "Scout", "role": "scout", "deps": []},
            {"id": "t_build_1", "title": "Build", "role": "builder", "deps": ["t_scout"]},
            {"id": "t_verify", "title": "Verify", "role": "verifier", "deps": ["t_build_1"]},
        ]
        outcome = await coord.run_swarm("Fix small bug in parser.py", custom_dag=custom_dag)
        assert outcome.success is True
        assert outcome.dynamic_plan is not None
        assert outcome.dynamic_plan.hot_slot_budget == 2
        assert outcome.dynamic_plan.prefer_gdn_cartridge is True
        assert outcome.kv_scheduler_summary["hot_slot_budget"] == 2

    asyncio.run(_run())
