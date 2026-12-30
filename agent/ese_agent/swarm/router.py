"""Dynamic Swarm Auto-Router & DAG-Priority Hot/Warm/Cold/Cartridge KV Scheduler.

Implements two core pieces of ESE's "Don't Worry About KV" swarm architecture:

1. ``DynamicSwarmRouter``:
   Reads live ESE elastic-KV & slot telemetry (or GGUF prescan metadata) and inspects
   the task goal/workspace to automatically choose:
     - optimal number of concurrent peer agents (``n_agents``),
     - per-agent context budget (``ctx_per_agent``) respecting the model's soft KV limit,
     - ``hot_slot_budget`` (how many agents stay HOT in GPU VRAM before spilling),
     - ``peer_board`` topology (Letta-inspired flat peer-to-peer message board).

2. ``KVPriorityScheduler``:
   Continuously ranks swarm agents by live DAG dependency priority (active running
   tasks and high-fan-out critical-path blockers stay ``HOT`` in VRAM). When active
   peers exceed ``hot_slot_budget`` or KV utilization crosses ``soft_pressure_ratio``,
   lowest-priority idle/blocked ``WARM`` peers are demoted to:
     - ``CARTRIDGE`` (``30 MiB`` O(1) native GDN state via ``save-gdn``, 0 KV cells!)
       on hybrid GDN models when enabled, or
     - ``COLD`` (exact slot KV snapshot via ``POST /slots/{id}?action=save``),
   and automatically promoted back to ``HOT`` (``restore-gdn`` / ``restore``) the
   instant their DAG dependencies finish or a peer ``@mentions`` them.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from ese_agent.ese.slot_pool import SlotPool
from ese_agent.swarm.blackboard import Blackboard


class AgentKVTier(str, Enum):
    HOT = "hot"              # Active / critical-path blocker: pinned in GPU VRAM slot
    WARM = "warm"            # Idle/waiting with reusable KV in VRAM while headroom exists
    COLD = "cold"            # Evicted from VRAM to exact slot KV snapshot on disk/RAM
    CARTRIDGE = "cartridge"  # Compressed to 30 MiB O(1) native GDN state (0 KV cells)


@dataclass
class KVPrescanProfile:
    """Prescanned KV capacity envelope from live `/v1/ese/telemetry` or GGUF header."""

    bytes_per_token: int = 0
    current_ctx: int = 4096
    soft_kv_limit: int = 32768
    max_ctx: int = 65536
    total_slots: int = 1
    elastic_active: bool = False
    gdn_capable: bool = False
    occupied_cells: int = 0

    @property
    def pressure_ratio(self) -> float:
        denom = max(1, self.soft_kv_limit)
        return min(2.0, float(self.occupied_cells) / float(denom))


@dataclass
class DynamicSwarmPlan:
    """Auto-routed swarm sizing & KV budget plan for one mission."""

    goal: str
    complexity: str  # simple | standard | broad
    n_agents: int
    max_builders: int
    ctx_per_agent: int
    hot_slot_budget: int
    topology: str = "peer_board"
    prefer_gdn_cartridge: bool = False
    reason: str = ""
    kv_profile: KVPrescanProfile = field(default_factory=KVPrescanProfile)


@dataclass
class AgentKVRecord:
    agent_name: str
    tier: AgentKVTier = AgentKVTier.HOT
    slot_id: int = -1
    dag_priority: float = 0.0
    downstream_dependents: int = 0
    critical_depth: int = 0
    snapshot_filename: str = ""
    cartridge_filename: str = ""
    demotions: int = 0
    promotions: int = 0
    updated_at: float = field(default_factory=time.time)


@dataclass
class RebalanceAction:
    agent_name: str
    action: str  # promote_hot | demote_warm | demote_cold | demote_cartridge
    from_tier: str
    to_tier: str
    slot_id: int
    dag_priority: float
    artifact: str = ""
    ok: bool = True
    detail: str = ""


_BROAD_KEYWORDS = (
    "refactor", "migrate", "architecture", "multi", "all ", "across", "subsystem",
    "end-to-end", "full-stack", "benchmark", "audit", "rewrite", "pipeline", "swarm",
    "kernel", "vulkan", "cuda", "backend", "frontend", "server", "tests",
)
_SIMPLE_KEYWORDS = (
    "typo", "rename", "comment", "docstring", "bump", "one-line", "quick fix", "small fix",
)
_FILE_TOKEN_RE = re.compile(r"\b[\w./-]+\.(?:py|cpp|c|h|hpp|cu|cuh|rs|ts|tsx|js|md|toml|json|yml|yaml|comp)\b")


def prescan_from_telemetry(
    telemetry: dict[str, Any] | None,
    *,
    props: dict[str, Any] | None = None,
    total_slots: int = 1,
    gdn_capable: bool = False,
) -> KVPrescanProfile:
    """Build a ``KVPrescanProfile`` from live `/v1/ese/telemetry` and `/props` payloads."""
    ese = (telemetry or {}).get("ese") or telemetry or {}
    elastic = ese.get("elastic_kv") or {}
    radix = ese.get("radix") or {}
    p = props or {}

    n_slots = max(1, int(p.get("total_slots") or total_slots or 1))
    default_ctx = int((p.get("default_generation_settings") or {}).get("n_ctx") or 0)
    cur_ctx = int(elastic.get("size") or default_ctx or 4096)
    soft_limit = int(elastic.get("soft_limit") or cur_ctx or 32768)
    max_ctx = int(elastic.get("max_size") or soft_limit or cur_ctx)
    bpt = int(elastic.get("bytes_per_token") or 0)
    occupied = int(radix.get("occupied_cells") or 0)
    elastic_active = bool(elastic.get("active", False))

    model_alias = str(p.get("model_alias") or p.get("model_path") or "").lower()
    inferred_gdn = gdn_capable or any(
        tok in model_alias for tok in ("qwen4", "qwen3.5", "qwen35", "qwen3next", "alembic")
    )

    return KVPrescanProfile(
        bytes_per_token=bpt,
        current_ctx=max(256, cur_ctx),
        soft_kv_limit=max(256, soft_limit),
        max_ctx=max(cur_ctx, max_ctx),
        total_slots=n_slots,
        elastic_active=elastic_active,
        gdn_capable=inferred_gdn,
        occupied_cells=max(0, occupied),
    )


class DynamicSwarmRouter:
    """Automatically sizes agent count, per-agent context, and hot-slot budget for a goal."""

    def __init__(
        self,
        *,
        min_ctx_per_agent: int = 4096,
        max_ctx_per_agent: int = 65536,
        hard_max_agents: int = 12,
    ) -> None:
        self.min_ctx_per_agent = max(1024, int(min_ctx_per_agent))
        self.max_ctx_per_agent = max(self.min_ctx_per_agent, int(max_ctx_per_agent))
        self.hard_max_agents = max(1, int(hard_max_agents))

    def plan_swarm(
        self,
        goal: str,
        *,
        kv_profile: KVPrescanProfile,
        explicit_builders: int | None = None,
        explicit_hot_slots: int | None = None,
    ) -> DynamicSwarmPlan:
        g_low = (goal or "").lower()
        file_mentions = sorted(set(_FILE_TOKEN_RE.findall(goal or "")))
        broad_hits = sum(1 for kw in _BROAD_KEYWORDS if kw in g_low)
        simple_hits = sum(1 for kw in _SIMPLE_KEYWORDS if kw in g_low)
        word_count = len((goal or "").split())

        # Classify task fan-out & complexity
        if explicit_builders is not None and explicit_builders > 0:
            desired_builders = explicit_builders
            complexity = "broad" if desired_builders >= 3 else ("simple" if desired_builders == 1 else "standard")
        elif simple_hits > 0 and broad_hits == 0 and len(file_mentions) <= 1 and word_count <= 20:
            complexity = "simple"
            desired_builders = 1
        elif broad_hits >= 2 or len(file_mentions) >= 4 or word_count >= 55:
            complexity = "broad"
            desired_builders = min(6, max(3, len(file_mentions) or 4))
        elif broad_hits == 1 or len(file_mentions) >= 2 or word_count >= 25:
            complexity = "standard"
            desired_builders = min(4, max(2, len(file_mentions)))
        else:
            complexity = "simple"
            desired_builders = 1

        # Total peer agents = scout + builders + verifier (+ reviewer for standard/broad)
        fixed_roles = 2 if complexity == "simple" else 3  # scout + verifier (+ reviewer)
        desired_agents = desired_builders + fixed_roles

        # Respect soft KV limit & slot envelope
        kv_cap_agents = max(2, kv_profile.soft_kv_limit // self.min_ctx_per_agent)
        # Allow controlled oversubscription beyond total_slots when GDN cartridges or
        # slot snapshots are available (Hot/Warm/Cold/Cartridge tiering keeps critical path in VRAM).
        oversub_mult = 2 if (kv_profile.elastic_active or kv_profile.gdn_capable) else 1
        slot_cap_agents = max(2, kv_profile.total_slots * oversub_mult)

        n_agents = max(2, min(desired_agents, kv_cap_agents, slot_cap_agents, self.hard_max_agents))
        max_builders = max(1, min(desired_builders, n_agents - 1))

        # Per-agent context budget: divide soft KV limit across hot agents (not cold ones!),
        # keeping comfortable headroom for elastic growth.
        hot_budget_auto = max(1, min(kv_profile.total_slots, n_agents))
        hot_slot_budget = (
            max(1, min(kv_profile.total_slots, explicit_hot_slots))
            if explicit_hot_slots is not None
            else hot_budget_auto
        )
        raw_ctx = kv_profile.soft_kv_limit // max(1, hot_slot_budget)
        ctx_per_agent = max(
            self.min_ctx_per_agent,
            min(self.max_ctx_per_agent, (raw_ctx // 256) * 256),
        )

        reason = (
            f"complexity={complexity} (files={len(file_mentions)}, broad_signals={broad_hits}); "
            f"prescanned soft_kv={kv_profile.soft_kv_limit} tok across {kv_profile.total_slots} slot(s) "
            f"-> {n_agents} peer agents ({max_builders} builder(s)), {hot_slot_budget} HOT slot(s), "
            f"{ctx_per_agent} tok/agent"
        )
        return DynamicSwarmPlan(
            goal=goal,
            complexity=complexity,
            n_agents=n_agents,
            max_builders=max_builders,
            ctx_per_agent=ctx_per_agent,
            hot_slot_budget=hot_slot_budget,
            topology="peer_board",
            prefer_gdn_cartridge=kv_profile.gdn_capable,
            reason=reason,
            kv_profile=kv_profile,
        )


class KVPriorityScheduler:
    """DAG-dependency priority scheduler managing Hot / Warm / Cold / Cartridge agent KV tiers.

    Keeps active & high-fan-out critical-path agents HOT in GPU VRAM while cleanly
    spilling low-priority idle/blocked peers to either ``30 MiB`` GDN cartridges
    (``save-gdn``) or exact slot snapshots (``save``), then restoring them automatically
    when their dependencies unblock or a peer ``@mentions`` them.
    """

    def __init__(
        self,
        blackboard: Blackboard,
        slot_pool: SlotPool,
        *,
        client: Any | None = None,
        hot_slot_budget: int = 2,
        soft_pressure_ratio: float = 0.80,
        prefer_gdn_cartridge: bool = False,
        snapshot_prefix: str = "swarm_kv",
    ) -> None:
        self.blackboard = blackboard
        self.slot_pool = slot_pool
        self.client = client
        self.hot_slot_budget = max(1, int(hot_slot_budget))
        self.soft_pressure_ratio = float(soft_pressure_ratio)
        self.prefer_gdn_cartridge = bool(prefer_gdn_cartridge)
        self.snapshot_prefix = snapshot_prefix
        self.records: dict[str, AgentKVRecord] = {}
        self.history: list[RebalanceAction] = []

    def _ensure_record(self, agent_name: str, slot_id: int = -1) -> AgentKVRecord:
        rec = self.records.get(agent_name)
        if rec is None:
            rec = AgentKVRecord(agent_name=agent_name, slot_id=slot_id)
            self.records[agent_name] = rec
        elif slot_id >= 0:
            rec.slot_id = slot_id
        return rec

    def refresh_priorities(self) -> dict[str, dict[str, Any]]:
        """Recompute live DAG priority scores for every worker from the SQLite Blackboard."""
        priorities = self.blackboard.compute_dag_priorities()
        worker_scores: dict[str, dict[str, Any]] = priorities.get("workers", {})
        for wname, info in worker_scores.items():
            rec = self._ensure_record(wname, slot_id=int(info.get("slot_id", -1)))
            rec.dag_priority = float(info.get("priority_score", 0.0))
            rec.downstream_dependents = int(info.get("downstream_dependents", 0))
            rec.critical_depth = int(info.get("critical_depth", 0))
            rec.updated_at = time.time()
            self.slot_pool.set_owner_priority(wname, rec.dag_priority, kv_tier=rec.tier.value)
            self.blackboard.update_worker_state(
                wname,
                kv_tier=rec.tier.value,
                dag_priority=rec.dag_priority,
            )
        return worker_scores

    async def ensure_hot(self, agent_name: str, slot_id: int) -> RebalanceAction | None:
        """Promote a COLD or CARTRIDGE agent back to HOT before it runs inference."""
        rec = self._ensure_record(agent_name, slot_id=slot_id)
        if rec.tier == AgentKVTier.HOT:
            rec.slot_id = slot_id
            return None

        prev = rec.tier
        artifact = ""
        ok = True
        detail = "promoted to HOT VRAM"

        if prev == AgentKVTier.CARTRIDGE and rec.cartridge_filename and self.client is not None and slot_id >= 0:
            artifact = rec.cartridge_filename
            try:
                await self.client.restore_gdn_cartridge(slot_id, rec.cartridge_filename)
                detail = f"mounted 30 MiB GDN cartridge {rec.cartridge_filename}"
            except Exception as exc:
                ok = False
                detail = f"restore-gdn fallback: {exc}"
        elif prev == AgentKVTier.COLD and rec.snapshot_filename and self.client is not None and slot_id >= 0:
            artifact = rec.snapshot_filename
            try:
                if hasattr(self.client, "restore_slot"):
                    await self.client.restore_slot(slot_id, rec.snapshot_filename)
                else:
                    await self.client.restore_slot_cache(slot_id, rec.snapshot_filename)
                detail = f"restored KV snapshot {rec.snapshot_filename}"
            except Exception as exc:
                ok = False
                detail = f"slot restore fallback: {exc}"

        rec.tier = AgentKVTier.HOT
        rec.slot_id = slot_id
        rec.promotions += 1
        rec.updated_at = time.time()
        self.slot_pool.set_owner_priority(agent_name, rec.dag_priority, kv_tier=rec.tier.value)
        self.blackboard.update_worker_state(
            agent_name,
            slot_id=slot_id,
            kv_tier=rec.tier.value,
            dag_priority=rec.dag_priority,
        )
        act = RebalanceAction(
            agent_name=agent_name,
            action="promote_hot",
            from_tier=prev.value,
            to_tier=AgentKVTier.HOT.value,
            slot_id=slot_id,
            dag_priority=rec.dag_priority,
            artifact=artifact,
            ok=ok,
            detail=detail,
        )
        self.history.append(act)
        return act

    async def rebalance(
        self,
        *,
        kv_pressure: float = 0.0,
        active_agents: set[str] | None = None,
    ) -> list[RebalanceAction]:
        """Enforce Hot/Warm/Cold/Cartridge tiering by DAG dependency priority.

        1. Never demote currently generating ``active_agents``.
        2. Keep the top ``hot_slot_budget`` agents by ``dag_priority`` in ``HOT``.
        3. Excess idle/blocked agents move to ``WARM`` when under pressure threshold,
           or spill directly to ``CARTRIDGE`` (GDN) / ``COLD`` (slot snapshot) when
           oversubscribed or ``kv_pressure >= soft_pressure_ratio``.
        """
        active = active_agents or set()
        worker_scores = self.refresh_priorities()
        if not worker_scores:
            return []

        ranked = sorted(
            worker_scores.items(),
            key=lambda kv: (
                1 if kv[0] in active else 0,
                float(kv[1].get("priority_score", 0.0)),
                int(kv[1].get("downstream_dependents", 0)),
            ),
            reverse=True,
        )

        hot_names = {name for name, _ in ranked[: self.hot_slot_budget]} | active
        under_pressure = (kv_pressure >= self.soft_pressure_ratio) or (len(ranked) > self.hot_slot_budget)
        actions: list[RebalanceAction] = []

        for wname, info in ranked:
            rec = self._ensure_record(wname, slot_id=int(info.get("slot_id", -1)))
            if wname in hot_names:
                if rec.tier == AgentKVTier.WARM:
                    rec.tier = AgentKVTier.HOT
                    self.slot_pool.set_owner_priority(wname, rec.dag_priority, kv_tier="hot")
                    self.blackboard.update_worker_state(wname, kv_tier="hot", dag_priority=rec.dag_priority)
                continue

            # Candidate for demotion (not in hot set and not actively generating)
            is_blocked_or_done = bool(info.get("is_blocked") or info.get("status") in ("done", "idle"))
            if not is_blocked_or_done:
                continue

            if not under_pressure:
                if rec.tier == AgentKVTier.HOT:
                    rec.tier = AgentKVTier.WARM
                    self.slot_pool.set_owner_priority(wname, rec.dag_priority, kv_tier="warm")
                    self.blackboard.update_worker_state(wname, kv_tier="warm", dag_priority=rec.dag_priority)
                    act = RebalanceAction(
                        agent_name=wname,
                        action="demote_warm",
                        from_tier="hot",
                        to_tier="warm",
                        slot_id=rec.slot_id,
                        dag_priority=rec.dag_priority,
                        detail="kept WARM in VRAM (under pressure threshold)",
                    )
                    self.history.append(act)
                    actions.append(act)
                continue

            # Under pressure or oversubscribed -> spill to CARTRIDGE (GDN) or COLD (slot snapshot)
            if rec.tier in (AgentKVTier.COLD, AgentKVTier.CARTRIDGE):
                continue

            prev = rec.tier
            target = AgentKVTier.CARTRIDGE if self.prefer_gdn_cartridge else AgentKVTier.COLD
            safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", wname)
            artifact = ""
            ok = True
            detail = ""

            if target == AgentKVTier.CARTRIDGE:
                artifact = f"{self.snapshot_prefix}_{safe_name}.gdn"
                rec.cartridge_filename = artifact
                if self.client is not None and rec.slot_id >= 0:
                    try:
                        await self.client.save_gdn_cartridge(rec.slot_id, artifact)
                        if hasattr(self.client, "erase_slot"):
                            await self.client.erase_slot(rec.slot_id)
                        elif hasattr(self.client, "erase_slot_cache"):
                            await self.client.erase_slot_cache(rec.slot_id)
                        detail = f"spilled to 30 MiB GDN cartridge {artifact} and freed KV cells"
                    except Exception as exc:
                        # Fall back to COLD slot snapshot if server doesn't support GDN
                        target = AgentKVTier.COLD
                        artifact = f"{self.snapshot_prefix}_{safe_name}.bin"
                        rec.snapshot_filename = artifact
                        try:
                            if hasattr(self.client, "save_slot"):
                                await self.client.save_slot(rec.slot_id, artifact)
                            else:
                                await self.client.save_slot_cache(rec.slot_id, artifact)
                            if hasattr(self.client, "erase_slot"):
                                await self.client.erase_slot(rec.slot_id)
                            elif hasattr(self.client, "erase_slot_cache"):
                                await self.client.erase_slot_cache(rec.slot_id)
                            detail = f"GDN unavailable ({exc}); spilled to COLD snapshot {artifact}"
                        except Exception as exc2:
                            ok = False
                            detail = f"spill failed: {exc2}"
                else:
                    detail = f"scheduled 30 MiB GDN cartridge spill ({artifact})"
            else:
                artifact = f"{self.snapshot_prefix}_{safe_name}.bin"
                rec.snapshot_filename = artifact
                if self.client is not None and rec.slot_id >= 0:
                    try:
                        if hasattr(self.client, "save_slot"):
                            await self.client.save_slot(rec.slot_id, artifact)
                        else:
                            await self.client.save_slot_cache(rec.slot_id, artifact)
                        if hasattr(self.client, "erase_slot"):
                            await self.client.erase_slot(rec.slot_id)
                        elif hasattr(self.client, "erase_slot_cache"):
                            await self.client.erase_slot_cache(rec.slot_id)
                        detail = f"spilled to COLD KV snapshot {artifact} and freed slot {rec.slot_id}"
                    except Exception as exc:
                        ok = False
                        detail = f"slot save failed: {exc}"
                else:
                    detail = f"scheduled COLD snapshot spill ({artifact})"

            rec.tier = target
            rec.demotions += 1
            rec.updated_at = time.time()
            self.slot_pool.set_owner_priority(wname, rec.dag_priority, kv_tier=target.value)
            self.blackboard.update_worker_state(wname, kv_tier=target.value, dag_priority=rec.dag_priority)
            act = RebalanceAction(
                agent_name=wname,
                action="demote_cartridge" if target == AgentKVTier.CARTRIDGE else "demote_cold",
                from_tier=prev.value,
                to_tier=target.value,
                slot_id=rec.slot_id,
                dag_priority=rec.dag_priority,
                artifact=artifact,
                ok=ok,
                detail=detail,
            )
            self.history.append(act)
            actions.append(act)

        return actions

    def summary(self) -> dict[str, Any]:
        counts = {t.value: 0 for t in AgentKVTier}
        for rec in self.records.values():
            counts[rec.tier.value] = counts.get(rec.tier.value, 0) + 1
        return {
            "hot_slot_budget": self.hot_slot_budget,
            "prefer_gdn_cartridge": self.prefer_gdn_cartridge,
            "tier_counts": counts,
            "agents": {
                name: {
                    "tier": rec.tier.value,
                    "slot_id": rec.slot_id,
                    "dag_priority": round(rec.dag_priority, 2),
                    "downstream_dependents": rec.downstream_dependents,
                    "critical_depth": rec.critical_depth,
                    "demotions": rec.demotions,
                    "promotions": rec.promotions,
                    "artifact": rec.cartridge_filename or rec.snapshot_filename,
                }
                for name, rec in sorted(self.records.items())
            },
            "actions_count": len(self.history),
        }
