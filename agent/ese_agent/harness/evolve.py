"""Harness² Task-Level Recursion: Contrastive Propose -> Parallel ESE Probe -> Compose."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from ese_agent.config import AgentConfig
from ese_agent.core.parser import parse_fallback_tool_calls, split_reasoning_and_content
from ese_agent.ese.client import ESEClient
from ese_agent.ese.slot_pool import SlotPool, hash_prefix
from ese_agent.harness.reflector import ExperienceReflector, ImprovementLesson
from ese_agent.harness.surface import (
    HARNESS_COMPONENTS,
    HarnessEdit,
    HarnessSnapshot,
    HarnessSurface,
)
from ese_agent.swarm.worktree import WorktreeManager
from ese_agent.tools.files import register_file_tools
from ese_agent.tools.git_tools import register_git_tools
from ese_agent.tools.registry import ToolRegistry
from ese_agent.tools.shell import ShellExecutor, register_shell_tools
from ese_agent.tools.verify import register_verify_tools, run_verifier


@dataclass
class EditProposal:
    id: str
    kind: str  # "invariant" | "domain"
    component: str
    action: str  # "append" | "replace" | "write"
    content: str
    subpath: str = ""
    old_text: str = ""
    rationale: str = ""

    def to_harness_edit(self) -> HarnessEdit:
        return HarnessEdit(
            component=self.component,
            action=self.action,
            content=self.content,
            old_text=self.old_text,
            subpath=self.subpath,
            rationale=self.rationale,
        )


@dataclass
class ProbeTrace:
    candidate_id: str
    kind: str  # "baseline" | "invariant" | "domain"
    slot_id: int
    harness_hash: str
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    edited_files: list[str] = field(default_factory=list)
    diff_lines: int = 0
    verify_passed: bool | None = None
    verify_exit_code: int = 0
    verify_output: str = ""
    tokens: int = 0
    wall_s: float = 0.0
    score: float = 0.0
    proposal: EditProposal | None = None


@dataclass
class EvolveConfig:
    k_per_kind: int = 2  # K invariant + K domain-specific proposals
    mode: str = "parallel"  # "parallel" | "sequential"
    max_rounds: int = 1
    max_probe_steps: int = 8
    verify_cmd: str = ""
    model: str = ""
    temperature: float = 0.2


@dataclass
class EvolveOutcome:
    run_id: str
    task: str
    adopted: bool
    baseline: ProbeTrace
    candidates: list[ProbeTrace]
    winning_proposals: list[EditProposal]
    rejected_proposals: list[EditProposal]
    snapshot: HarnessSnapshot | None
    lessons: list[ImprovementLesson]
    rationale: str
    wall_s: float


def _score_probe(trace: ProbeTrace) -> float:
    """Deterministic contrastive quality score combining verification, error rate, and compactness."""
    score = 0.0
    if trace.verify_passed is True:
        score += 100.0
    elif trace.verify_passed is False:
        score -= 20.0
    else:
        score += 15.0 if trace.content.strip() else 0.0

    # Reward clean tool usage & penalize failing/blocked tool calls
    total_tc = len(trace.tool_calls)
    ok_tc = sum(1 for tc in trace.tool_calls if tc.get("ok"))
    bad_tc = total_tc - ok_tc
    score += min(10.0, ok_tc * 2.0)
    score -= bad_tc * 8.0

    # Modest bonus for producing focused edits when verifier passes
    if trace.verify_passed is True and trace.edited_files:
        score += 5.0
        score -= min(10.0, trace.diff_lines * 0.05)

    # Slight efficiency tie-breaker
    score -= min(5.0, trace.tokens * 0.0005)
    return round(score, 3)


def _fallback_proposals(k: int, task: str) -> list[EditProposal]:
    """Structured invariant + domain fallback proposals if a small model omits valid JSON."""
    invariant_pool = [
        EditProposal(
            id="inv_1",
            kind="invariant",
            component="guardrails.md",
            action="append",
            content="- Before concluding, inspect all modified files with `git_diff` and confirm `run_verifier` exits 0.",
            rationale="Enforce end-of-turn diff audit and zero-exit verification gate.",
        ),
        EditProposal(
            id="inv_2",
            kind="invariant",
            component="tool_guidance.md",
            action="append",
            content="- Reproduce failures with a targeted verifier command first before proposing code edits.",
            rationale="Require reproduction before editing to eliminate speculative patches.",
        ),
        EditProposal(
            id="inv_3",
            kind="invariant",
            component="system_prompt.md",
            action="append",
            content="Check boundary conditions, off-by-one edges, and error paths on every edited function.",
            rationale="Explicit boundary-condition audit invariant.",
        ),
    ]
    short_task = re.sub(r"\s+", " ", task).strip()[:120]
    domain_pool = [
        EditProposal(
            id="dom_1",
            kind="domain",
            component="skills",
            subpath="task_playbook.md",
            action="write",
            content=f"# Task Playbook\nFocus on: {short_task}\n1. Locate failing code path via grep_search.\n2. Patch minimally.\n3. Re-run verifier.\n",
            rationale=f"Add targeted domain playbook for: {short_task[:60]}",
        ),
        EditProposal(
            id="dom_2",
            kind="domain",
            component="tool_guidance.md",
            action="append",
            content=f"- For tasks like `{short_task[:60]}`, inspect related test files alongside implementation modules.",
            rationale="Co-read test specs alongside implementation modules for this domain.",
        ),
        EditProposal(
            id="dom_3",
            kind="domain",
            component="guardrails.md",
            action="append",
            content="- Verify edge cases (empty inputs, error returns, and type invariants) matching the test suite.",
            rationale="Tighten domain edge-case checks before finishing.",
        ),
    ]
    return invariant_pool[:k] + domain_pool[:k]


class HarnessEvolver:
    """Executes Harness² two-level recursion natively across ESE parallel slots."""

    def __init__(
        self,
        config: AgentConfig,
        surface: HarnessSurface,
        reflector: ExperienceReflector,
        client: ESEClient,
        slot_pool: SlotPool,
        *,
        evolve_config: EvolveConfig | None = None,
    ) -> None:
        self.config = config
        self.surface = surface
        self.reflector = reflector
        self.client = client
        self.slot_pool = slot_pool
        self.ecfg = evolve_config or EvolveConfig(model=config.model_id or client.default_model)

    async def propose_edits(
        self,
        task: str,
        baseline: ProbeTrace | None,
        rejected_history: list[EditProposal],
    ) -> list[EditProposal]:
        """Propose K invariant + K domain-specific edits across the 8 harness components."""
        k = max(1, min(4, int(self.ecfg.k_per_kind)))
        guidance = self.reflector.render_proposer_guidance()
        current_prefix, _ = self.surface.render_immutable_prefix(char_budget=2600)

        rejected_txt = (
            "\n".join(
                f"- REJECTED ({r.kind}/{r.component}): {r.rationale}" for r in rejected_history
            )
            if rejected_history
            else "(none)"
        )
        baseline_txt = ""
        if baseline is not None:
            baseline_txt = (
                f"Baseline probe: score={baseline.score}, verify_passed={baseline.verify_passed}, "
                f"exit_code={baseline.verify_exit_code}, tools={len(baseline.tool_calls)}\n"
                f"Baseline output snippet: {(baseline.verify_output or baseline.content)[:500]}"
            )

        prompt = (
            f"Propose exactly {k} invariant (general-purpose) edits and {k} domain-specific edits "
            f"across the 8 editable harness components ({', '.join(HARNESS_COMPONENTS)}).\n"
            "Return ONLY valid JSON:\n"
            '{"proposals": [{"id": "inv_1", "kind": "invariant", "component": "guardrails.md", '
            '"action": "append", "subpath": "", "content": "...", "rationale": "..."}]}\n\n'
            f"Task: {task}\n"
            f"{baseline_txt}\n\n"
            f"Current Harness:\n{current_prefix[:1800]}\n\n"
            f"Persistent Improvement Harness Guidance:\n{guidance or '(none yet)'}\n\n"
            f"Previously Rejected Edits (DO NOT REPEAT):\n{rejected_txt}"
        )

        proposals: list[EditProposal] = []
        try:
            async with self.slot_pool.acquire("harness-proposer", allow_auto_overflow=True) as sid:
                resp = await self.client.chat_complete(
                    [
                        {"role": "system", "content": "Output strict compact JSON only."},
                        {"role": "user", "content": prompt},
                    ],
                    model=self.ecfg.model or self.client.default_model,
                    temperature=0.3,
                    max_tokens=1200,
                    id_slot=sid if sid >= 0 else None,
                    cache_prompt=False,
                    timeout=35.0,
                )
            m = re.search(r"\{.*\}", resp.content, re.DOTALL)
            if m:
                parsed = json.loads(m.group(0))
                raw_list = parsed.get("proposals") or []
                for idx, it in enumerate(raw_list, 1):
                    if not isinstance(it, dict):
                        continue
                    comp = str(it.get("component") or "").strip()
                    if comp not in HARNESS_COMPONENTS and not any(
                        comp.startswith(f"{d}/") for d in ("skills", "scripts", "plugins")
                    ):
                        continue
                    content = str(it.get("content") or "").strip()
                    if not content:
                        continue
                    kind = str(it.get("kind") or ("invariant" if idx <= k else "domain")).lower()
                    if kind not in ("invariant", "domain"):
                        kind = "invariant" if idx <= k else "domain"
                    subpath = str(it.get("subpath") or "").strip()
                    if comp in ("skills", "scripts", "plugins") and not subpath:
                        subpath = f"evolved_{idx}.md"
                    proposals.append(
                        EditProposal(
                            id=str(it.get("id") or f"{kind[:3]}_{idx}"),
                            kind=kind,
                            component=comp,
                            action=str(it.get("action") or "append"),
                            content=content,
                            subpath=subpath,
                            old_text=str(it.get("old_text") or ""),
                            rationale=str(it.get("rationale") or content[:100]),
                        )
                    )
        except Exception:
            pass

        if not proposals:
            proposals = _fallback_proposals(k, task)
        return proposals[: 2 * k]

    async def _run_probe(
        self,
        candidate_id: str,
        kind: str,
        task: str,
        sandbox_root: Path,
        candidate_surface: HarnessSurface,
        *,
        proposal: EditProposal | None = None,
    ) -> ProbeTrace:
        """Run one isolated candidate harness probe pinned to its own ESE `id_slot`."""
        t0 = time.perf_counter()
        prefix_text, h_hash = candidate_surface.render_immutable_prefix()
        p_hash = hash_prefix(prefix_text)
        slot_id = await self.slot_pool.pin(f"probe-{candidate_id}", prefix_hash=p_hash)

        edited_files: list[str] = []
        registry = ToolRegistry(sandbox_root, mode="yolo")

        def _after_write(path: Path, _diff: str) -> None:
            rel = str(path.relative_to(sandbox_root)) if path.is_relative_to(sandbox_root) else str(path)
            if rel not in edited_files:
                edited_files.append(rel)

        register_file_tools(registry, after_write_hook=_after_write)
        register_shell_tools(registry, ShellExecutor(sandbox_root))
        register_git_tools(registry)
        register_verify_tools(registry)
        schemas = registry.openai_schemas()
        known_tools = set(registry.names())

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": prefix_text},
            {"role": "user", "content": task},
        ]
        executed_tools: list[dict[str, Any]] = []
        total_tokens = 0
        final_content = ""

        for _step in range(self.ecfg.max_probe_steps):
            async with self.slot_pool.acquire(
                f"probe-{candidate_id}", prefix_hash=p_hash, pin=True, allow_auto_overflow=True
            ) as sid:
                if sid >= 0:
                    slot_id = sid
                resp = await self.client.chat_complete(
                    messages,
                    model=self.ecfg.model or self.client.default_model,
                    tools=schemas,
                    temperature=self.ecfg.temperature,
                    max_tokens=1536,
                    id_slot=sid if sid >= 0 else None,
                    cache_prompt=True,
                )
            total_tokens += resp.completion_tokens
            _r, clean = split_reasoning_and_content(resp.content, resp.reasoning)
            tool_calls = list(resp.tool_calls)
            if not tool_calls:
                fb_calls, clean = parse_fallback_tool_calls(clean, known_tools)
                tool_calls = fb_calls

            if not tool_calls:
                final_content = clean
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": clean or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.raw_arguments or json.dumps(tc.arguments),
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )
            for tc in tool_calls:
                res = await registry.execute(tc.name, tc.arguments)
                executed_tools.append(
                    {"name": tc.name, "ok": res.ok, "exit_code": res.exit_code, "edited": res.edited_path}
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": res.output[:6000],
                    }
                )

        # Evaluate sandbox with real verifier if configured or detected
        verify_passed: bool | None = None
        verify_exit = 0
        verify_out = ""
        if self.ecfg.verify_cmd or (sandbox_root / "tests").is_dir() or (sandbox_root / "pyproject.toml").is_file():
            rep = await run_verifier(sandbox_root, command=self.ecfg.verify_cmd or None, timeout=60.0)
            if rep.command:
                verify_passed = rep.passed
                verify_exit = rep.exit_code
                verify_out = rep.output[-1000:]

        trace = ProbeTrace(
            candidate_id=candidate_id,
            kind=kind,
            slot_id=slot_id,
            harness_hash=h_hash,
            content=final_content,
            tool_calls=executed_tools,
            edited_files=edited_files,
            diff_lines=len(edited_files) * 5,
            verify_passed=verify_passed,
            verify_exit_code=verify_exit,
            verify_output=verify_out,
            tokens=total_tokens,
            wall_s=round(time.perf_counter() - t0, 3),
            proposal=proposal,
        )
        trace.score = _score_probe(trace)
        return trace

    async def evolve(
        self,
        task: str,
        *,
        on_progress: Callable[[str], Any] | None = None,
    ) -> EvolveOutcome:
        """Run Propose -> Parallel Multi-Slot ESE Probe -> Contrastive Compose -> Experience Reflector."""
        t0 = time.perf_counter()
        run_id = f"ev-{uuid.uuid4().hex[:8]}"
        wt_mgr = WorktreeManager(self.config.repo_root, run_id=run_id)
        temp_dirs: list[Path] = []

        def _make_sandbox(tag: str) -> Path:
            if wt_mgr.is_git_repo:
                return wt_mgr.create_worktree(tag)
            td = Path(tempfile.mkdtemp(prefix=f"ese-probe-{tag}-"))
            temp_dirs.append(td)
            # Shallow copy workspace skipping heavy/hidden artifacts
            shutil.copytree(
                self.config.repo_root,
                td / "ws",
                ignore=shutil.ignore_patterns(".git", ".ese-agent", "__pycache__", "node_modules", "target", "build"),
            )
            return td / "ws"

        all_candidates: list[ProbeTrace] = []
        rejected_proposals: list[EditProposal] = []
        winning_proposals: list[EditProposal] = []
        adopted_snap: HarnessSnapshot | None = None
        lessons: list[ImprovementLesson] = []
        rationale = ""

        try:
            # 1. Baseline probe in isolated sandbox
            if on_progress:
                on_progress("Probing baseline harness...")
            base_sb = _make_sandbox("baseline")
            base_hdir = Path(tempfile.mkdtemp(prefix="ese-hsurf-base-"))
            temp_dirs.append(base_hdir)
            base_surface = self.surface.clone_to(base_hdir / "harness")
            baseline = await self._run_probe("baseline", "baseline", task, base_sb, base_surface)

            for round_idx in range(1, max(1, self.ecfg.max_rounds) + 1):
                if on_progress:
                    on_progress(f"Round {round_idx}: proposing K={self.ecfg.k_per_kind} invariant + K={self.ecfg.k_per_kind} domain edits...")
                proposals = await self.propose_edits(task, baseline, rejected_proposals)

                # Build isolated candidate harnesses + sandboxes
                jobs: list[tuple[EditProposal, Path, HarnessSurface]] = []
                for p in proposals:
                    tag = f"r{round_idx}-{p.id}"
                    sb = _make_sandbox(tag)
                    h_tmp = Path(tempfile.mkdtemp(prefix=f"ese-hsurf-{tag}-"))
                    temp_dirs.append(h_tmp)
                    csurf = self.surface.clone_to(h_tmp / "harness")
                    csurf.apply_edits([p.to_harness_edit()], label=tag, create_snapshot=False)
                    jobs.append((p, sb, csurf))

                if on_progress:
                    on_progress(f"Round {round_idx}: probing {len(jobs)} candidate harnesses ({self.ecfg.mode})...")

                if self.ecfg.mode == "sequential":
                    round_traces: list[ProbeTrace] = []
                    for p, sb, csurf in jobs:
                        round_traces.append(
                            await self._run_probe(p.id, p.kind, task, sb, csurf, proposal=p)
                        )
                else:
                    round_traces = list(
                        await asyncio.gather(
                            *(
                                self._run_probe(p.id, p.kind, task, sb, csurf, proposal=p)
                                for p, sb, csurf in jobs
                            )
                        )
                    )

                all_candidates.extend(round_traces)

                # Contrastive selection: rank candidates strictly beating baseline
                better = [tr for tr in round_traces if tr.score > baseline.score]
                better.sort(key=lambda tr: tr.score, reverse=True)

                if better:
                    # Compose top non-conflicting winners (at most 1 invariant + 1 domain on disjoint components or additive)
                    chosen_traces: list[ProbeTrace] = [better[0]]
                    for tr in better[1:]:
                        if tr.kind != better[0].kind and tr.proposal is not None and better[0].proposal is not None:
                            if tr.proposal.component != better[0].proposal.component or tr.proposal.action == "append":
                                chosen_traces.append(tr)
                                break
                    winning_proposals = [tr.proposal for tr in chosen_traces if tr.proposal is not None]
                    win_ids = {p.id for p in winning_proposals}
                    rejected_proposals.extend(
                        tr.proposal for tr in round_traces if tr.proposal is not None and tr.proposal.id not in win_ids
                    )

                    # Adopt composed edits onto live HarnessSurface with automatic rollback snapshot
                    adopted_snap, _changed = self.surface.apply_edits(
                        [p.to_harness_edit() for p in winning_proposals],
                        label=f"evolve:{run_id}",
                        metadata={
                            "task": task[:200],
                            "baseline_score": baseline.score,
                            "winner_score": better[0].score,
                            "adopted_ids": [p.id for p in winning_proposals],
                        },
                        create_snapshot=True,
                    )
                    rationale = (
                        f"Adopted {', '.join(p.id for p in winning_proposals)}: "
                        f"score improved {baseline.score:.1f} -> {better[0].score:.1f} "
                        f"(verify baseline={baseline.verify_passed} -> winner={better[0].verify_passed})."
                    )
                    lessons = await self.reflector.reflect(
                        run_id=run_id,
                        task=task,
                        baseline_score=baseline.score,
                        winner_score=better[0].score,
                        adopted_proposals=[asdict(p) for p in winning_proposals],
                        rejected_proposals=[asdict(p) for p in rejected_proposals],
                        evidence_summary=rationale,
                        client=self.client,
                        model=self.ecfg.model or self.client.default_model,
                    )
                    break

                # No candidate beat baseline this round -> record all as rejected for retry visibility
                rejected_proposals.extend(
                    tr.proposal for tr in round_traces if tr.proposal is not None
                )
                rationale = f"No candidate beat baseline ({baseline.score:.1f}); live harness unchanged."
        finally:
            wt_mgr.cleanup_all()
            for td in temp_dirs:
                shutil.rmtree(td, ignore_errors=True)

        return EvolveOutcome(
            run_id=run_id,
            task=task,
            adopted=bool(winning_proposals),
            baseline=baseline,
            candidates=all_candidates,
            winning_proposals=winning_proposals,
            rejected_proposals=rejected_proposals,
            snapshot=adopted_snap,
            lessons=lessons,
            rationale=rationale,
            wall_s=round(time.perf_counter() - t0, 3),
        )
