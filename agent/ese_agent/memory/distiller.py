"""Automatic post-task reflection, user-correction extraction, and error-to-fix distillation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from ese_agent.memory.store import MemoryStore


_CORRECTION_PATTERNS = [
    re.compile(r"\b(?:never|do not|don't)\s+([^.!?\n]{8,140})", re.IGNORECASE),
    re.compile(r"\b(?:always|make sure to|remember to)\s+([^.!?\n]{8,140})", re.IGNORECASE),
    re.compile(r"\bprefer\s+([^.!?\n]{6,100}\s+over\s+[^.!?\n]{4,80})", re.IGNORECASE),
    re.compile(r"\bremember that\s+([^.!?\n]{8,160})", re.IGNORECASE),
]


@dataclass
class TurnTrace:
    goal: str
    user_messages: list[str] = field(default_factory=list)
    edited_files: list[str] = field(default_factory=list)
    commands: list[dict[str, Any]] = field(default_factory=list)  # {command, exit_code, output}
    outcome: str = "done"
    summary: str = ""
    duration_s: float = 0.0


@dataclass
class DistillReport:
    reflexes_added: int = 0
    skills_added: int = 0
    episode_id: int = 0
    extracted_titles: list[str] = field(default_factory=list)


class MemoryDistiller:
    """Extracts reusable error-to-fix reflexes and procedural skills from completed runs."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def extract_user_corrections(self, text: str, *, scope: str = "repo") -> list[str]:
        """Heuristically detect explicit user preferences or corrections and store them as skills."""
        titles: list[str] = []
        raw = (text or "").strip()
        if not raw or len(raw) < 12:
            return titles
        for pat in _CORRECTION_PATTERNS:
            for match in pat.finditer(raw):
                full_phrase = match.group(0).strip().rstrip(",;:")
                if len(full_phrase) < 12:
                    continue
                slug = re.sub(r"[^a-z0-9]+", "-", full_phrase.lower()).strip("-")[:48]
                title = f"user-rule:{slug}"
                self.store.upsert_skill(
                    title=title,
                    rule_text=full_phrase,
                    scope=scope,
                    confidence=0.88,
                    tags="user-correction",
                    source="user_correction",
                )
                titles.append(title)
        return titles

    def distill_heuristic(self, trace: TurnTrace) -> DistillReport:
        """Zero-latency deterministic distillation after every completed task."""
        report = DistillReport()

        # 1. Record episode
        cmd_strs = [str(c.get("command") or "") for c in trace.commands if c.get("command")]
        report.episode_id = self.store.record_episode(
            trace.goal,
            files=sorted(set(trace.edited_files)),
            commands=cmd_strs[-12:],
            outcome=trace.outcome,
            summary=trace.summary,
            duration_s=trace.duration_s,
        )

        # 2. Detect command failure -> edit -> same/similar command success => Error-to-Fix Reflex
        last_failure: dict[str, Any] | None = None
        for cmd in trace.commands:
            rc = int(cmd.get("exit_code", 0))
            cmd_text = str(cmd.get("command") or "")
            output = str(cmd.get("output") or "")
            if rc != 0:
                last_failure = cmd
            elif rc == 0 and last_failure is not None:
                prev_cmd = str(last_failure.get("command") or "")
                prev_head = prev_cmd.strip().split()[0] if prev_cmd.strip() else ""
                cur_head = cmd_text.strip().split()[0] if cmd_text.strip() else ""
                if prev_head and (prev_head == cur_head or trace.edited_files):
                    files_note = (
                        f"Edited {', '.join(sorted(set(trace.edited_files))[:5])}"
                        if trace.edited_files
                        else f"Resolved via `{cmd_text}`"
                    )
                    summary_txt = trace.summary.strip()[:260]
                    fix_desc = f"{files_note}. {summary_txt}".strip() if summary_txt else files_note
                    self.store.record_error_reflex(
                        str(last_failure.get("output") or prev_cmd),
                        command=prev_cmd,
                        fix_summary=fix_desc,
                        fix_command=cmd_text,
                        fix_files=sorted(set(trace.edited_files)),
                    )
                    report.reflexes_added += 1
                    last_failure = None

        # 3. Extract user corrections from prompt / steering text
        for msg in trace.user_messages:
            extracted = self.extract_user_corrections(msg)
            report.skills_added += len(extracted)
            report.extracted_titles.extend(extracted)

        # 4. Record verified test/build command convention as a lightweight repo skill
        for cmd in reversed(trace.commands):
            if int(cmd.get("exit_code", 1)) == 0:
                cstr = str(cmd.get("command") or "").strip()
                if any(
                    cstr.startswith(prefix)
                    for prefix in ("pytest", "python -m pytest", "python3 -m pytest", "cargo test", "cargo check", "ctest", "npm test", "pnpm test", "go test")
                ):
                    title = "repo-verifier-command"
                    self.store.upsert_skill(
                        title=title,
                        rule_text=f"Primary verified test command for this repository: `{cstr}`",
                        scope="repo",
                        confidence=0.80,
                        tags="verifier,testing",
                        source="distilled",
                    )
                    report.skills_added += 1
                    report.extracted_titles.append(title)
                    break

        return report

    async def distill_with_llm(
        self,
        client: Any,
        trace: TurnTrace,
        *,
        model: str | None = None,
    ) -> DistillReport:
        """Run heuristic distillation plus an optional concise LLM reflection pass."""
        report = self.distill_heuristic(trace)
        prompt = (
            "Extract at most 2 concise, reusable engineering rules from this completed coding task. "
            'Return ONLY valid JSON: {"skills": [{"title": "short-slug", "rule": "one sentence rule", "tags": "csv"}]}.\n'
            f"Goal: {trace.goal}\n"
            f"Outcome: {trace.outcome}\n"
            f"Files: {', '.join(trace.edited_files[:10])}\n"
            f"Summary: {trace.summary[:800]}"
        )
        try:
            resp = await client.chat_complete(
                [
                    {"role": "system", "content": "Emit compact JSON only."},
                    {"role": "user", "content": prompt},
                ],
                model=model,
                temperature=0.1,
                max_tokens=300,
                cache_prompt=False,
                timeout=20.0,
            )
            m = re.search(r"\{.*\}", resp.content, re.DOTALL)
            if not m:
                return report
            data = json.loads(m.group(0))
            for item in (data.get("skills") or [])[:2]:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title") or "").strip()
                rule = str(item.get("rule") or "").strip()
                tags = str(item.get("tags") or "distilled").strip()
                if title and rule and len(rule) >= 12:
                    self.store.upsert_skill(
                        title=title,
                        rule_text=rule,
                        scope="repo",
                        confidence=0.72,
                        tags=tags,
                        source="llm_reflection",
                    )
                    report.skills_added += 1
                    report.extracted_titles.append(title)
        except Exception:
            pass
        return report
