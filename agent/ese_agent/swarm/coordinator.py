"""Single-Task Swarm Coordinator & Competitive Race Engine.

Coordinates ONE unified task across concurrent ESE-slot-pinned workers:
  scout -> builder-1..N (parallel, atomic file leases or git worktrees) -> verifier (live @builder self-healing) -> reviewer

Also supports Competitive Race Mode (`--race N`):
  N independent solvers in isolated git worktrees competing on one hard bug,
  evaluated by a real test verifier, merging the cleanest passing diff.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ese_agent.ese.client import ESEClient
from ese_agent.ese.slot_pool import SlotPool
from ese_agent.memory.store import MemoryStore
from ese_agent.swarm.blackboard import Blackboard, BlackboardSnapshot
from ese_agent.swarm.router import (
    DynamicSwarmPlan,
    DynamicSwarmRouter,
    KVPrescanProfile,
    KVPriorityScheduler,
    prescan_from_telemetry,
)
from ese_agent.swarm.worker import SwarmWorker
from ese_agent.swarm.worktree import MergeResult, WorktreeManager
from ese_agent.tools.verify import run_verifier


@dataclass
class SwarmOutcome:
    run_id: str
    goal: str
    success: bool
    wall_s: float
    tasks_done: int
    tasks_total: int
    edited_files: list[str]
    blackboard_path: Path
    snapshot: BlackboardSnapshot
    merge_results: list[MergeResult] = field(default_factory=list)
    summary: str = ""
    dynamic_plan: DynamicSwarmPlan | None = None
    kv_scheduler_summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class RacerResult:
    racer_name: str
    strategy: str
    slot_id: int
    passed: bool
    exit_code: int
    changed_files: list[str]
    diff_lines: int
    wall_s: float
    verify_output: str


@dataclass
class RaceOutcome:
    run_id: str
    goal: str
    winner: RacerResult | None
    merged: bool
    merge_error: str
    racers: list[RacerResult]
    wall_s: float


_RACE_STRATEGIES = [
    ("minimal_surgical", "Make the smallest surgical fix directly addressing the root cause."),
    ("first_principles", "Re-derive core invariants from first principles and eliminate structural flaws."),
    ("edge_case_hardened", "Harden every boundary, empty input, off-by-one, and error path."),
    ("clean_refactor", "Clarify control flow and helper boundaries while fixing the bug cleanly."),
]


class SwarmCoordinator:
    """Orchestrates single-task multi-agent swarms and competitive worktree races."""

    def __init__(
        self,
        workspace_root: Path,
        client: ESEClient,
        slot_pool: SlotPool,
        *,
        model: str = "",
        memory_store: MemoryStore | None = None,
        max_builders: int = 2,
        use_worktrees: bool = False,
        enable_reviewer: bool = True,
        max_heal_rounds: int = 3,
        verify_cmd: str = "",
        on_update: Callable[[BlackboardSnapshot], Any] | None = None,
        auto_route: bool = False,
        hot_slots: int | None = None,
        prefer_gdn_cartridge: bool | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.client = client
        self.slot_pool = slot_pool
        self.model = model or client.default_model
        self.memory_store = memory_store
        self.max_builders = max(1, int(max_builders))
        self.use_worktrees = use_worktrees
        self.enable_reviewer = enable_reviewer
        self.max_heal_rounds = max(1, int(max_heal_rounds))
        self.verify_cmd = verify_cmd
        self.on_update = on_update
        self.auto_route = bool(auto_route)
        self.hot_slots = hot_slots
        self.prefer_gdn_cartridge = prefer_gdn_cartridge

        self.run_id = uuid.uuid4().hex[:8]
        self.blackboard: Blackboard | None = None
        self.worktree_mgr: WorktreeManager | None = None
        self.dynamic_plan: DynamicSwarmPlan | None = None
        self.kv_scheduler: KVPriorityScheduler | None = None
        self._pause_event = asyncio.Event()
        self._pause_event.set()
        self._stop_event = asyncio.Event()
        self._workers: list[SwarmWorker] = []
        self._dynamic_tasks: list[asyncio.Task[None]] = []
        self._merged_builders: set[str] = set()

    # ------------------------------------------------------------------
    # Mid-Flight Steering Controls
    # ------------------------------------------------------------------

    def steer(self, recipient: str, message: str) -> None:
        if self.blackboard is not None:
            self.blackboard.post_message("user", recipient, message)

    def pause(self) -> None:
        self._pause_event.clear()

    def resume(self) -> None:
        self._pause_event.set()

    def cancel(self) -> None:
        self._stop_event.set()
        self._pause_event.set()
        if self.blackboard is not None:
            self.blackboard.set_mission_status("cancelled")

    def board_snapshot(self) -> BlackboardSnapshot | None:
        return self.blackboard.snapshot() if self.blackboard is not None else None

    def spawn_worker(self, role: str, name: str | None = None) -> SwarmWorker:
        """Dynamically spawn an additional worker mid-flight."""
        assert self.blackboard is not None
        wname = name or f"{role}-{len(self._workers) + 1}"
        w_root = self.workspace_root
        use_leases = True
        if role == "builder" and self.use_worktrees and self.worktree_mgr and self.worktree_mgr.is_git_repo:
            w_root = self.worktree_mgr.create_worktree(wname)
            use_leases = False

        worker = SwarmWorker(
            wname,
            role,
            workspace_root=w_root,
            blackboard=self.blackboard,
            client=self.client,
            slot_pool=self.slot_pool,
            model=self.model,
            memory_store=self.memory_store,
            use_leases=use_leases,
            max_heal_rounds=self.max_heal_rounds,
            pause_event=self._pause_event,
            on_update=self._handle_worker_update,
            kv_scheduler=self.kv_scheduler,
            ctx_budget=self.dynamic_plan.ctx_per_agent if self.dynamic_plan else None,
        )
        self._workers.append(worker)
        if not self._stop_event.is_set():
            self._dynamic_tasks.append(
                asyncio.create_task(worker.run_until_mission_done(self._stop_event))
            )
        return worker

    def _handle_worker_update(self, _evt: dict[str, Any]) -> None:
        if self.on_update is not None and self.blackboard is not None:
            self.on_update(self.blackboard.snapshot())

    # ------------------------------------------------------------------
    # Single-Task DAG Planner
    # ------------------------------------------------------------------

    async def _plan_dag(self, goal: str) -> list[dict[str, Any]]:
        """Auto-decompose one unified goal into a minimal parallel DAG."""
        verify_hint = (
            f"Run `{self.verify_cmd}` to verify."
            if self.verify_cmd
            else "Run auto-detected project tests/build (`run_verifier`)."
        )
        planner_prompt = (
            "Decompose this single engineering task into a minimal parallel DAG of build subtasks.\n"
            f"Max parallel builder tasks: {self.max_builders}.\n"
            "Return ONLY valid JSON: "
            '{"builders": [{"id": "t_build_1", "title": "...", "description": "...", "target_files": ["..."], "acceptance_criteria": "..."}]}\n'
            f"Goal: {goal}"
        )
        builder_specs: list[dict[str, Any]] = []
        try:
            async with self.slot_pool.acquire("planner", allow_auto_overflow=True) as sid:
                resp = await self.client.chat_complete(
                    [
                        {"role": "system", "content": "Output strict compact JSON only. No markdown prose."},
                        {"role": "user", "content": planner_prompt},
                    ],
                    model=self.model,
                    temperature=0.1,
                    max_tokens=800,
                    id_slot=sid if sid >= 0 else None,
                    cache_prompt=True,
                    timeout=30.0,
                )
            m = re.search(r"\{.*\}", resp.content, re.DOTALL)
            if m:
                parsed = json.loads(m.group(0))
                raw_builders = parsed.get("builders") or []
                if isinstance(raw_builders, list):
                    for idx, item in enumerate(raw_builders[: self.max_builders], 1):
                        if not isinstance(item, dict):
                            continue
                        title = str(item.get("title") or "").strip()
                        if not title:
                            continue
                        builder_specs.append(
                            {
                                "id": str(item.get("id") or f"t_build_{idx}"),
                                "title": title,
                                "description": str(item.get("description") or title),
                                "target_files": [str(f) for f in (item.get("target_files") or [])],
                                "acceptance_criteria": str(item.get("acceptance_criteria") or "Edits apply cleanly and pass tests."),
                            }
                        )
        except Exception:
            pass

        if not builder_specs:
            builder_specs = [
                {
                    "id": "t_build_1",
                    "title": f"Implement: {goal[:72]}",
                    "description": goal,
                    "target_files": [],
                    "acceptance_criteria": "Implementation satisfies the goal and passes verification.",
                }
            ]

        dag: list[dict[str, Any]] = [
            {
                "id": "t_scout",
                "title": "Scout codebase & map relevant files",
                "description": f"Locate files, key symbols, and test command relevant to: {goal}. Post shared facts.",
                "role": "scout",
                "deps": [],
                "target_files": [],
                "acceptance_criteria": "Key files and test command posted to blackboard.",
            }
        ]
        build_ids: list[str] = []
        for idx, b in enumerate(builder_specs, 1):
            tid = b["id"]
            if tid in build_ids or tid == "t_scout":
                tid = f"t_build_{idx}"
            build_ids.append(tid)
            dag.append(
                {
                    "id": tid,
                    "title": b["title"],
                    "description": b["description"],
                    "role": "builder",
                    "deps": ["t_scout"],
                    "target_files": b["target_files"],
                    "acceptance_criteria": b["acceptance_criteria"],
                }
            )

        dag.append(
            {
                "id": "t_verify",
                "title": "Verify build and tests",
                "description": f"{verify_hint} If anything fails, reopen the owning builder task and @mention them with diagnostics.",
                "role": "verifier",
                "deps": build_ids,
                "target_files": [],
                "acceptance_criteria": "Verifier exits with code 0.",
            }
        )
        if self.enable_reviewer:
            dag.append(
                {
                    "id": "t_review",
                    "title": "Adversarial diff review",
                    "description": "Audit the unified git diff for bugs, edge cases, and regressions.",
                    "role": "reviewer",
                    "deps": ["t_verify"],
                    "target_files": [],
                    "acceptance_criteria": "Concise review posted to blackboard.",
                }
            )
        return dag

    # ------------------------------------------------------------------
    # Single-Task Swarm Execution
    # ------------------------------------------------------------------

    async def run_swarm(
        self,
        goal: str,
        *,
        custom_dag: list[dict[str, Any]] | None = None,
    ) -> SwarmOutcome:
        """Execute ONE unified goal with concurrent slot-pinned scout/builders/verifier/reviewer."""
        t0 = time.perf_counter()
        self._stop_event.clear()
        self._pause_event.set()
        self._workers.clear()
        self._dynamic_tasks.clear()
        self._merged_builders.clear()

        bb_path = self.workspace_root / ".ese-agent" / f"swarm_{self.run_id}.db"
        self.blackboard = Blackboard(bb_path, goal=goal)
        self.worktree_mgr = WorktreeManager(self.workspace_root, run_id=self.run_id)
        self.dynamic_plan = None
        self.kv_scheduler = None

        # Dynamic swarm sizing & DAG-priority Hot/Warm/Cold/Cartridge KV scheduler
        if self.auto_route or self.hot_slots is not None:
            kv_profile = await self._probe_kv_profile()
            router = DynamicSwarmRouter()
            self.dynamic_plan = router.plan_swarm(
                goal,
                kv_profile=kv_profile,
                explicit_builders=(None if self.auto_route else self.max_builders),
                explicit_hot_slots=self.hot_slots,
            )
            if self.auto_route:
                self.max_builders = self.dynamic_plan.max_builders
                if self.dynamic_plan.complexity == "simple" and custom_dag is None:
                    self.enable_reviewer = False
            use_gdn = (
                self.prefer_gdn_cartridge
                if self.prefer_gdn_cartridge is not None
                else self.dynamic_plan.prefer_gdn_cartridge
            )
            self.kv_scheduler = KVPriorityScheduler(
                self.blackboard,
                self.slot_pool,
                client=self.client,
                hot_slot_budget=self.dynamic_plan.hot_slot_budget,
                prefer_gdn_cartridge=use_gdn,
                snapshot_prefix=f"swarm_{self.run_id}",
            )
            self.blackboard.add_fact(
                "dynamic_swarm_plan",
                self.dynamic_plan.reason,
                author="coordinator",
                tags="kv,routing",
            )

        dag = custom_dag if custom_dag is not None else await self._plan_dag(goal)
        for item in dag:
            self.blackboard.add_task(
                task_id=str(item["id"]),
                title=str(item["title"]),
                role=str(item["role"]),
                description=str(item.get("description") or ""),
                deps=list(item.get("deps") or []),
                acceptance_criteria=str(item.get("acceptance_criteria") or ""),
                target_files=list(item.get("target_files") or []),
                owner=str(item.get("owner") or ""),
            )

        n_builder_tasks = sum(1 for item in dag if item["role"] == "builder")
        builder_count = max(1, min(self.max_builders, n_builder_tasks))
        use_wt = self.use_worktrees and self.worktree_mgr.is_git_repo

        ctx_budget = self.dynamic_plan.ctx_per_agent if self.dynamic_plan else None
        # Construct concurrent workers across roles
        scout = SwarmWorker(
            "scout",
            "scout",
            workspace_root=self.workspace_root,
            blackboard=self.blackboard,
            client=self.client,
            slot_pool=self.slot_pool,
            model=self.model,
            memory_store=self.memory_store,
            use_leases=False,
            pause_event=self._pause_event,
            on_update=self._handle_worker_update,
            kv_scheduler=self.kv_scheduler,
            ctx_budget=ctx_budget,
        )
        builders: list[SwarmWorker] = []
        for idx in range(1, builder_count + 1):
            bname = f"builder-{idx}"
            b_root = self.worktree_mgr.create_worktree(bname) if use_wt else self.workspace_root
            builders.append(
                SwarmWorker(
                    bname,
                    "builder",
                    workspace_root=b_root,
                    blackboard=self.blackboard,
                    client=self.client,
                    slot_pool=self.slot_pool,
                    model=self.model,
                    memory_store=self.memory_store,
                    use_leases=not use_wt,
                    max_heal_rounds=self.max_heal_rounds,
                    pause_event=self._pause_event,
                    on_update=self._handle_worker_update,
                    kv_scheduler=self.kv_scheduler,
                    ctx_budget=ctx_budget,
                )
            )
        verifier = SwarmWorker(
            "verifier",
            "verifier",
            workspace_root=self.workspace_root,
            blackboard=self.blackboard,
            client=self.client,
            slot_pool=self.slot_pool,
            model=self.model,
            memory_store=self.memory_store,
            use_leases=False,
            max_heal_rounds=self.max_heal_rounds,
            pause_event=self._pause_event,
            on_update=self._handle_worker_update,
            kv_scheduler=self.kv_scheduler,
            ctx_budget=ctx_budget,
        )
        self._workers = [scout, *builders, verifier]
        if any(item["role"] == "reviewer" for item in dag):
            reviewer = SwarmWorker(
                "reviewer",
                "reviewer",
                workspace_root=self.workspace_root,
                blackboard=self.blackboard,
                client=self.client,
                slot_pool=self.slot_pool,
                model=self.model,
                memory_store=self.memory_store,
                use_leases=False,
                pause_event=self._pause_event,
                on_update=self._handle_worker_update,
                kv_scheduler=self.kv_scheduler,
                ctx_budget=ctx_budget,
            )
            self._workers.append(reviewer)

        merge_results: list[MergeResult] = []

        async def _merge_builder_worktrees_before_verify() -> None:
            if not use_wt or self.worktree_mgr is None:
                return
            for b in builders:
                if b.name in self._merged_builders:
                    continue
                mres = self.worktree_mgr.merge_worktree(b.name)
                merge_results.append(mres)
                if mres.ok:
                    self._merged_builders.add(b.name)
                    # Switch builder onto main workspace with leases for any subsequent heal round
                    b.workspace_root = self.workspace_root
                    b.use_leases = True
                    b._registry = b._build_registry()
                else:
                    self.blackboard.post_message(
                        "coordinator",
                        f"@{b.name}",
                        f"Worktree merge conflict: {mres.error}",
                    )

        if self.on_update is not None:
            self.on_update(self.blackboard.snapshot())

        rebalance_task: asyncio.Task[None] | None = None
        if self.kv_scheduler is not None:
            rebalance_task = asyncio.create_task(self._rebalance_loop())

        try:
            coros = [
                w.run_until_mission_done(
                    self._stop_event,
                    pre_verify_hook=_merge_builder_worktrees_before_verify if w.role == "verifier" else None,
                )
                for w in self._workers
            ]
            await asyncio.gather(*coros)
            if self._dynamic_tasks:
                await asyncio.gather(*self._dynamic_tasks, return_exceptions=True)
        finally:
            self._stop_event.set()
            if rebalance_task is not None:
                rebalance_task.cancel()
                try:
                    await rebalance_task
                except asyncio.CancelledError:
                    pass
            if self.worktree_mgr is not None:
                self.worktree_mgr.cleanup_all()

        snap = self.blackboard.snapshot()
        tasks_done = sum(1 for t in snap.tasks if t.status == "done")
        tasks_total = len(snap.tasks)
        success = tasks_total > 0 and tasks_done == tasks_total
        self.blackboard.set_mission_status("done" if success else "failed")
        snap = self.blackboard.snapshot()
        if self.on_update is not None:
            self.on_update(snap)

        edited: list[str] = []
        for b in builders:
            for f in b.edited_files:
                if f not in edited:
                    edited.append(f)
        for mr in merge_results:
            for f in mr.changed_files:
                if f not in edited:
                    edited.append(f)

        wall_s = round(time.perf_counter() - t0, 3)
        summary_lines = [
            f"Swarm `{self.run_id}` {'PASSED' if success else 'FINISHED WITH ISSUES'} "
            f"({tasks_done}/{tasks_total} tasks in {wall_s:.2f}s)."
        ]
        for t in snap.tasks:
            summary_lines.append(f"- [{t.status}] {t.id} ({t.owner or t.role}): {t.title}")
        return SwarmOutcome(
            run_id=self.run_id,
            goal=goal,
            success=success,
            wall_s=wall_s,
            tasks_done=tasks_done,
            tasks_total=tasks_total,
            edited_files=edited,
            blackboard_path=bb_path,
            snapshot=snap,
            merge_results=merge_results,
            summary="\n".join(summary_lines),
            dynamic_plan=self.dynamic_plan,
            kv_scheduler_summary=self.kv_scheduler.summary() if self.kv_scheduler is not None else {},
        )

    async def _probe_kv_profile(self) -> KVPrescanProfile:
        telemetry: dict[str, Any] | None = None
        props: dict[str, Any] | None = None
        try:
            if hasattr(self.client, "ese_telemetry"):
                telemetry = await self.client.ese_telemetry()
            elif hasattr(self.client, "get_ese_telemetry"):
                telemetry = await self.client.get_ese_telemetry()
        except Exception:
            telemetry = None
        try:
            if hasattr(self.client, "props"):
                props = await self.client.props()
            elif hasattr(self.client, "get_props"):
                props = await self.client.get_props()
        except Exception:
            props = None
        return prescan_from_telemetry(
            telemetry,
            props=props,
            total_slots=self.slot_pool.total_slots,
            gdn_capable=bool(self.prefer_gdn_cartridge),
        )

    async def _rebalance_loop(self, interval_s: float = 0.25) -> None:
        assert self.kv_scheduler is not None
        while not self._stop_event.is_set():
            try:
                active = {s.owner for s in self.slot_pool.snapshot() if s.busy and s.owner}
                pressure = 0.0
                tel_fn = getattr(self.client, "ese_telemetry", None) or getattr(self.client, "get_ese_telemetry", None)
                if tel_fn is not None:
                    try:
                        tel = await tel_fn()
                        pressure = prescan_from_telemetry(
                            tel, total_slots=self.slot_pool.total_slots
                        ).pressure_ratio
                    except Exception:
                        pressure = 0.0
                await self.kv_scheduler.rebalance(kv_pressure=pressure, active_agents=active)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            await asyncio.sleep(interval_s)

    # ------------------------------------------------------------------
    # Competitive Race Mode (`--race N`)
    # ------------------------------------------------------------------

    async def run_race(
        self,
        goal: str,
        *,
        n_racers: int = 3,
        verify_cmd: str = "",
    ) -> RaceOutcome:
        """Spawn N independent solvers in isolated git worktrees, verify each, and merge the cleanest winner."""
        t0 = time.perf_counter()
        n = max(2, min(8, int(n_racers)))
        wt_mgr = WorktreeManager(self.workspace_root, run_id=f"race-{self.run_id}")
        if not wt_mgr.is_git_repo:
            raise RuntimeError("Competitive Race Mode requires a git repository with at least one commit.")

        bb_path = self.workspace_root / ".ese-agent" / f"race_{self.run_id}.db"
        bb = Blackboard(bb_path, goal=f"[RACE x{n}] {goal}")
        self.blackboard = bb
        v_cmd = verify_cmd or self.verify_cmd

        async def _run_racer(idx: int) -> RacerResult:
            rname = f"racer-{idx}"
            strat_name, strat_hint = _RACE_STRATEGIES[(idx - 1) % len(_RACE_STRATEGIES)]
            wt_path = wt_mgr.create_worktree(rname)
            tid = f"t_race_{idx}"
            task = bb.add_task(
                tid,
                f"Race solver #{idx} ({strat_name})",
                "builder",
                description=goal,
                owner=rname,
            )
            claimed = bb.claim_next_task(rname, "builder") or task
            worker = SwarmWorker(
                rname,
                "builder",
                workspace_root=wt_path,
                blackboard=bb,
                client=self.client,
                slot_pool=self.slot_pool,
                model=self.model,
                memory_store=self.memory_store,
                use_leases=False,
                strategy_hint=strat_hint,
                temperature=round(0.15 + 0.15 * (idx - 1), 2),
                on_update=self._handle_worker_update,
            )
            rt0 = time.perf_counter()
            await worker.execute_task(claimed)
            rep = await run_verifier(wt_path, command=v_cmd or None)
            files, _patch, diff_lines = wt_mgr.diff_summary(rname)
            return RacerResult(
                racer_name=rname,
                strategy=strat_name,
                slot_id=worker.slot_id,
                passed=rep.passed,
                exit_code=rep.exit_code,
                changed_files=files,
                diff_lines=diff_lines,
                wall_s=round(time.perf_counter() - rt0, 3),
                verify_output=rep.output[-1200:],
            )

        try:
            racers = list(await asyncio.gather(*(_run_racer(i) for i in range(1, n + 1))))
            passing = [r for r in racers if r.passed and r.diff_lines > 0]
            if not passing:
                passing = [r for r in racers if r.passed]
            passing.sort(key=lambda r: (r.diff_lines, r.wall_s))
            winner = passing[0] if passing else None
            merged = False
            merge_error = ""
            if winner is not None:
                mres = wt_mgr.merge_worktree(winner.racer_name)
                merged = mres.ok
                merge_error = mres.error
            bb.set_mission_status("done" if (winner and merged) else "failed")
            return RaceOutcome(
                run_id=self.run_id,
                goal=goal,
                winner=winner,
                merged=merged,
                merge_error=merge_error,
                racers=racers,
                wall_s=round(time.perf_counter() - t0, 3),
            )
        finally:
            wt_mgr.cleanup_all()
