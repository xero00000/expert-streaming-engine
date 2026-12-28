"""Harnessing-Level Recursion: Persistent Experience Reflector and Improvement Harness."""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ImprovementLesson:
    id: str
    pattern: str
    evidence: str
    component: str
    edit_kind: str  # "invariant" | "domain" | "composed"
    win_count: int = 1
    adopted_at: float = field(default_factory=time.time)


@dataclass
class ImprovementHarness:
    version: int = 1
    lessons: list[ImprovementLesson] = field(default_factory=list)
    adopted_patterns: list[str] = field(default_factory=list)
    rejected_antipatterns: list[str] = field(default_factory=list)
    evolution_log: list[dict[str, Any]] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)


class ExperienceReflector:
    """Reflects on why winning harnesses beat baselines and evolves the persistent Improvement Harness.

    Persists both machine-readable JSON (`~/.ese-agent/harness/improvement_harness.json`)
    and human-readable Markdown (`~/.ese-agent/harness/improvement_harness.md`).
    """

    def __init__(self, global_dir: Path | None = None) -> None:
        base = (global_dir or (Path.home() / ".ese-agent")) / "harness"
        self.harness_root = Path(base).resolve()
        self.harness_root.mkdir(parents=True, exist_ok=True)
        self.json_path = self.harness_root / "improvement_harness.json"
        self.md_path = self.harness_root / "improvement_harness.md"
        self.state = self._load()

    def _load(self) -> ImprovementHarness:
        if not self.json_path.is_file():
            return ImprovementHarness()
        try:
            raw = json.loads(self.json_path.read_text(encoding="utf-8"))
            lessons = [
                ImprovementLesson(
                    id=str(it.get("id", uuid.uuid4().hex[:8])),
                    pattern=str(it.get("pattern", "")),
                    evidence=str(it.get("evidence", "")),
                    component=str(it.get("component", "system_prompt.md")),
                    edit_kind=str(it.get("edit_kind", "invariant")),
                    win_count=int(it.get("win_count", 1)),
                    adopted_at=float(it.get("adopted_at", time.time())),
                )
                for it in (raw.get("lessons") or [])
                if isinstance(it, dict)
            ]
            return ImprovementHarness(
                version=int(raw.get("version", 1)),
                lessons=lessons,
                adopted_patterns=[str(x) for x in (raw.get("adopted_patterns") or [])],
                rejected_antipatterns=[str(x) for x in (raw.get("rejected_antipatterns") or [])],
                evolution_log=[x for x in (raw.get("evolution_log") or []) if isinstance(x, dict)],
                updated_at=float(raw.get("updated_at", time.time())),
            )
        except Exception:
            return ImprovementHarness()

    def save(self) -> None:
        self.state.updated_at = time.time()
        payload = {
            "version": self.state.version,
            "lessons": [asdict(ls) for ls in self.state.lessons],
            "adopted_patterns": self.state.adopted_patterns[-40:],
            "rejected_antipatterns": self.state.rejected_antipatterns[-40:],
            "evolution_log": self.state.evolution_log[-50:],
            "updated_at": self.state.updated_at,
        }
        self.json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.md_path.write_text(self._render_markdown(), encoding="utf-8")

    def _render_markdown(self) -> str:
        lines = [
            "# ESE Improvement Harness (Harness² Level-2 Memory)",
            "",
            f"Evolution runs recorded: **{len(self.state.evolution_log)}**",
            "",
            "## Evidence-Supported Harnessing Lessons",
        ]
        if self.state.lessons:
            for ls in sorted(self.state.lessons, key=lambda x: (-x.win_count, -x.adopted_at))[:20]:
                lines.append(
                    f"- **[{ls.edit_kind} · {ls.component} · {ls.win_count}x]** {ls.pattern} "
                    f"— *evidence:* {ls.evidence}"
                )
        else:
            lines.append("- (no lessons recorded yet)")

        if self.state.rejected_antipatterns:
            lines.extend(["", "## Rejected Antipatterns (Avoid Repeating)"])
            for ap in self.state.rejected_antipatterns[-12:]:
                lines.append(f"- {ap}")

        if self.state.evolution_log:
            lines.extend(["", "## Recent Evolution Runs"])
            for run in self.state.evolution_log[-8:]:
                lines.append(
                    f"- `{run.get('run_id')}`: {run.get('task', '')[:70]} "
                    f"(baseline={run.get('baseline_score', 0):.2f} -> winner={run.get('winner_score', 0):.2f}, "
                    f"adopted={run.get('adopted_ids', [])})"
                )
        return "\n".join(lines).strip() + "\n"

    def render_proposer_guidance(self, max_lessons: int = 8) -> str:
        """Format persistent Improvement Harness lessons to guide the next `Propose` pass."""
        if not self.state.lessons and not self.state.rejected_antipatterns:
            return ""
        parts: list[str] = []
        if self.state.lessons:
            top = sorted(self.state.lessons, key=lambda x: (-x.win_count, -x.adopted_at))[:max_lessons]
            parts.append(
                "Proven Harness Patterns:\n"
                + "\n".join(
                    f"- [{ls.component}/{ls.edit_kind}, wins={ls.win_count}] {ls.pattern} ({ls.evidence})"
                    for ls in top
                )
            )
        if self.state.rejected_antipatterns:
            parts.append(
                "Avoid These Rejected Patterns:\n"
                + "\n".join(f"- {ap}" for ap in self.state.rejected_antipatterns[-6:])
            )
        return "\n\n".join(parts)

    def _upsert_lesson(
        self,
        *,
        pattern: str,
        evidence: str,
        component: str,
        edit_kind: str,
    ) -> ImprovementLesson:
        norm = pattern.strip()
        for existing in self.state.lessons:
            if existing.pattern.lower() == norm.lower() and existing.component == component:
                existing.win_count += 1
                existing.evidence = evidence[:240]
                existing.adopted_at = time.time()
                return existing
        lesson = ImprovementLesson(
            id=uuid.uuid4().hex[:8],
            pattern=norm[:220],
            evidence=evidence[:240],
            component=component,
            edit_kind=edit_kind,
        )
        self.state.lessons.append(lesson)
        if norm not in self.state.adopted_patterns:
            self.state.adopted_patterns.append(norm[:220])
        return lesson

    async def reflect(
        self,
        *,
        run_id: str,
        task: str,
        baseline_score: float,
        winner_score: float,
        adopted_proposals: list[dict[str, Any]],
        rejected_proposals: list[dict[str, Any]],
        evidence_summary: str,
        client: Any | None = None,
        model: str | None = None,
    ) -> list[ImprovementLesson]:
        """Distill why winning edits beat the baseline and update the persistent Improvement Harness."""
        new_lessons: list[ImprovementLesson] = []

        # 1. Deterministic evidence-backed lesson extraction (always executes)
        for prop in adopted_proposals:
            comp = str(prop.get("component") or "system_prompt.md")
            kind = str(prop.get("kind") or "invariant")
            rationale = str(prop.get("rationale") or prop.get("content") or "").strip()
            if rationale:
                lesson = self._upsert_lesson(
                    pattern=rationale[:200],
                    evidence=evidence_summary,
                    component=comp,
                    edit_kind=kind,
                )
                new_lessons.append(lesson)

        for rej in rejected_proposals:
            rat = str(rej.get("rationale") or rej.get("content") or "").strip()
            comp = str(rej.get("component") or "")
            if rat:
                tag = f"[{comp}] {rat[:140]}"
                if tag not in self.state.rejected_antipatterns:
                    self.state.rejected_antipatterns.append(tag)

        # 2. Optional LLM reflection pass for higher-order cross-task synthesis
        if client is not None and adopted_proposals:
            try:
                prompt = (
                    "Reflect on why these adopted harness edits outperformed the baseline. "
                    'Return ONLY JSON: {"lesson": "one concise generalizable harnessing rule", "component": "guardrails.md"}.\n'
                    f"Task: {task[:300]}\n"
                    f"Score delta: {baseline_score:.2f} -> {winner_score:.2f}\n"
                    f"Evidence: {evidence_summary}\n"
                    f"Adopted edits: {json.dumps(adopted_proposals)[:1200]}"
                )
                resp = await client.chat_complete(
                    [
                        {"role": "system", "content": "Emit compact JSON only."},
                        {"role": "user", "content": prompt},
                    ],
                    model=model,
                    temperature=0.1,
                    max_tokens=220,
                    cache_prompt=False,
                    timeout=20.0,
                )
                m = re.search(r"\{.*\}", resp.content, re.DOTALL)
                if m:
                    parsed = json.loads(m.group(0))
                    ltxt = str(parsed.get("lesson") or "").strip()
                    lcomp = str(parsed.get("component") or adopted_proposals[0].get("component") or "guardrails.md")
                    if len(ltxt) >= 14:
                        new_lessons.append(
                            self._upsert_lesson(
                                pattern=ltxt,
                                evidence=f"LLM reflection ({evidence_summary})",
                                component=lcomp,
                                edit_kind="composed",
                            )
                        )
            except Exception:
                pass

        self.state.evolution_log.append(
            {
                "run_id": run_id,
                "task": task[:200],
                "baseline_score": round(baseline_score, 3),
                "winner_score": round(winner_score, 3),
                "adopted_ids": [str(p.get("id", "")) for p in adopted_proposals],
                "evidence": evidence_summary,
                "ts": time.time(),
            }
        )
        self.save()
        return new_lessons
