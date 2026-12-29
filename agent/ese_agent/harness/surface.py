"""8 editable, versioned Harness² components with deterministic KV-prefix hashing and rollback.

Components stored in `<repo>/.ese-agent/harness/` (inheriting defaults from
`~/.ese-agent/harness/`):
  1. `system_prompt.md`   — core agent persona and engineering discipline
  2. `guardrails.md`      — safety invariants, verification gates, edit rules
  3. `memory.md`          — curated memory summary synced with SQLite FTS5 store
  4. `tool_guidance.md`   — tool selection, search/edit/verify heuristics
  5. `subagents.toml`     — swarm role blueprints (scout, builder, verifier, reviewer)
  6. `skills/`            — reusable `.md` procedural playbooks
  7. `scripts/`           — reusable local helper scripts
  8. `plugins/`           — safe hook specs / middleware configs
"""

from __future__ import annotations

import difflib
import hashlib
import json
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


HARNESS_FILE_COMPONENTS = (
    "system_prompt.md",
    "guardrails.md",
    "memory.md",
    "tool_guidance.md",
    "subagents.toml",
)

HARNESS_DIR_COMPONENTS = (
    "skills",
    "scripts",
    "plugins",
)

HARNESS_COMPONENTS = (*HARNESS_FILE_COMPONENTS, *HARNESS_DIR_COMPONENTS)


DEFAULT_COMPONENTS: dict[str, str] = {
    "system_prompt.md": (
        "You are ESE Agent, a local-first systems coding agent running natively on Expert Streaming Engine (ESE). "
        "Inspect code directly with tools, make minimal surgical changes, and verify builds and tests before reporting completion."
    ),
    "guardrails.md": (
        "- Read every target file before editing.\n"
        "- Preserve existing public interfaces and tests unless explicitly asked to change them.\n"
        "- Never hardcode secrets or suppress failing assertions.\n"
        "- Run the repository verifier after edits and report exact exit codes."
    ),
    "memory.md": (
        "# Active Memory\n"
        "Auto-synced procedural skills and error reflexes from ESE MemoryStore.\n"
    ),
    "tool_guidance.md": (
        "- Use `repo_map` and `grep_search` before broad reads to keep context compact.\n"
        "- Prefer `edit_file` or `multi_edit` over full `write_file` rewrites on existing files.\n"
        "- Use `run_verifier` to execute targeted tests and inspect structured diagnostics.\n"
        "- Use `gpu_handoff_run` (NEVER `run_shell`) for local GPU training, fine-tuning, RL, or heavy CUDA benchmarks so your KV/SSM cache is saved and weights are safely unloaded before the job starts."
    ),
    "subagents.toml": (
        "[scout]\n"
        "prompt = \"Map relevant files, key symbols, and test commands. Post concise shared facts without editing files.\"\n\n"
        "[builder]\n"
        "prompt = \"Implement assigned subtask cleanly with atomic file leases or isolated worktree. Verify before finishing.\"\n\n"
        "[verifier]\n"
        "prompt = \"Run build/tests. On failure, reopen the owning builder task with exact tracebacks and @mention them.\"\n\n"
        "[reviewer]\n"
        "prompt = \"Audit unified diff adversarially for edge-case bugs, regressions, and missing tests.\"\n"
    ),
}


@dataclass
class HarnessEdit:
    """One atomic edit targeting any of the 8 harness components."""

    component: str  # e.g. "system_prompt.md", "guardrails.md", "skills", "scripts", "plugins"
    action: str = "append"  # "append" | "replace" | "write"
    content: str = ""
    old_text: str = ""
    subpath: str = ""  # filename inside skills/, scripts/, or plugins/
    rationale: str = ""


@dataclass
class HarnessSnapshot:
    id: str
    label: str
    content_hash: str
    created_at: float
    metadata: dict[str, Any] = field(default_factory=dict)


class HarnessSurface:
    """Manages the 8 editable, versioned Harness² components with snapshot & rollback."""

    def __init__(
        self,
        repo_root: Path,
        *,
        global_dir: Path | None = None,
        harness_dir: Path | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.global_harness_dir = (global_dir or (Path.home() / ".ese-agent")) / "harness"
        self.harness_dir = (
            Path(harness_dir).resolve()
            if harness_dir is not None
            else (self.repo_root / ".ese-agent" / "harness").resolve()
        )
        self.snapshots_dir = self.harness_dir / ".snapshots"
        self.index_path = self.snapshots_dir / "index.json"
        self.ensure_initialized()

    def ensure_initialized(self) -> None:
        """Materialize all 8 editable components (inheriting from global harness when present)."""
        self.harness_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        for fname in HARNESS_FILE_COMPONENTS:
            dest = self.harness_dir / fname
            if not dest.exists():
                global_src = self.global_harness_dir / fname
                if global_src.is_file():
                    shutil.copy2(global_src, dest)
                else:
                    dest.write_text(DEFAULT_COMPONENTS[fname], encoding="utf-8")

        for dname in HARNESS_DIR_COMPONENTS:
            dest_dir = self.harness_dir / dname
            dest_dir.mkdir(parents=True, exist_ok=True)
            global_dir = self.global_harness_dir / dname
            if global_dir.is_dir() and not any(dest_dir.iterdir()):
                for child in sorted(global_dir.iterdir()):
                    if child.is_file():
                        shutil.copy2(child, dest_dir / child.name)

        if not self.index_path.is_file():
            self._write_index([])
            self.snapshot("initial", metadata={"origin": "bootstrap"})

    # ------------------------------------------------------------------
    # Component Read / Write
    # ------------------------------------------------------------------

    def _resolve_target(self, component: str, subpath: str = "") -> Path:
        comp = component.strip().rstrip("/")
        if comp in HARNESS_FILE_COMPONENTS:
            return (self.harness_dir / comp).resolve()
        if comp in HARNESS_DIR_COMPONENTS:
            if not subpath:
                raise ValueError(f"Directory component `{comp}` requires a `subpath` filename.")
            clean_sub = Path(subpath).name
            if not clean_sub or clean_sub in (".", ".."):
                raise ValueError(f"Invalid subpath for `{comp}`: {subpath}")
            target = (self.harness_dir / comp / clean_sub).resolve()
            target.relative_to((self.harness_dir / comp).resolve())
            return target
        # Support "skills/foo.md" shorthand
        if "/" in comp:
            head, tail = comp.split("/", 1)
            if head in HARNESS_DIR_COMPONENTS:
                return self._resolve_target(head, tail)
        raise ValueError(
            f"Unknown harness component `{component}`. Valid: {', '.join(HARNESS_COMPONENTS)}"
        )

    def read_component(self, component: str, subpath: str = "") -> str:
        target = self._resolve_target(component, subpath)
        if not target.is_file():
            return ""
        return target.read_text(encoding="utf-8", errors="replace")

    def list_dir_component(self, component: str) -> list[str]:
        if component not in HARNESS_DIR_COMPONENTS:
            return []
        d = self.harness_dir / component
        if not d.is_dir():
            return []
        return sorted(p.name for p in d.iterdir() if p.is_file())

    def read_subagent_blueprints(self) -> dict[str, dict[str, Any]]:
        raw = self.read_component("subagents.toml")
        if not raw.strip():
            return {}
        try:
            parsed = tomllib.loads(raw)
            return {k: v for k, v in parsed.items() if isinstance(v, dict)}
        except Exception:
            return {}

    def sync_memory_md(self, memory_store: Any) -> None:
        """Refresh `memory.md` from top learned skills and error reflexes in SQLite MemoryStore."""
        if memory_store is None:
            return
        lines = ["# Active Memory", ""]
        skills = memory_store.list_skills(limit=12)
        if skills:
            lines.append("## Learned Skills")
            for s in skills:
                lines.append(f"- [{s.scope} · conf={s.confidence:.2f}] **{s.title}**: {s.rule_text}")
            lines.append("")
        reflexes = memory_store.list_reflexes(limit=6)
        if reflexes:
            lines.append("## Error-to-Fix Reflexes")
            for rf in reflexes:
                lines.append(f"- ({rf.verified_count}x) `{rf.command_pattern}` -> {rf.fix_summary}")
            lines.append("")
        (self.harness_dir / "memory.md").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    def apply_edits(
        self,
        edits: list[HarnessEdit],
        *,
        label: str = "edit",
        metadata: dict[str, Any] | None = None,
        create_snapshot: bool = True,
    ) -> tuple[HarnessSnapshot | None, list[str]]:
        """Apply one or more edits across the 8 harness components with automatic snapshotting."""
        changed: list[str] = []
        for ed in edits:
            target = self._resolve_target(ed.component, ed.subpath)
            target.parent.mkdir(parents=True, exist_ok=True)
            before = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
            if ed.action == "write":
                after = ed.content
            elif ed.action == "replace":
                if ed.old_text and ed.old_text in before:
                    after = before.replace(ed.old_text, ed.content, 1)
                else:
                    after = (before.rstrip() + "\n" + ed.content.strip() + "\n") if before.strip() else ed.content
            else:  # append
                addition = ed.content.strip()
                if addition and addition in before:
                    after = before
                elif before.strip():
                    after = before.rstrip() + "\n" + addition + "\n"
                else:
                    after = addition + "\n"

            if after != before or not target.exists():
                target.write_text(after, encoding="utf-8")
                rel = str(target.relative_to(self.harness_dir))
                if rel not in changed:
                    changed.append(rel)

        snap: HarnessSnapshot | None = None
        if create_snapshot and changed:
            snap = self.snapshot(label, metadata={**(metadata or {}), "changed": changed})
        return snap, changed

    # ------------------------------------------------------------------
    # Deterministic Hashing & Immutable ESE KV-Prefix Assembly
    # ------------------------------------------------------------------

    def all_files(self) -> list[Path]:
        files: list[Path] = []
        for fname in HARNESS_FILE_COMPONENTS:
            p = self.harness_dir / fname
            if p.is_file():
                files.append(p)
        for dname in HARNESS_DIR_COMPONENTS:
            d = self.harness_dir / dname
            if d.is_dir():
                files.extend(sorted(p for p in d.iterdir() if p.is_file()))
        return files

    def content_hash(self) -> str:
        """Stable SHA-256 prefix hash across all 8 harness components."""
        h = hashlib.sha256()
        for p in self.all_files():
            rel = str(p.relative_to(self.harness_dir)).replace("\\", "/")
            h.update(rel.encode("utf-8"))
            h.update(b"\x00")
            h.update(p.read_bytes())
            h.update(b"\x01")
        return h.hexdigest()[:16]

    def render_immutable_prefix(self, *, char_budget: int = 5200) -> tuple[str, str]:
        """Build a deterministic, token-bounded prompt prefix from all 8 harness components.

        Returns `(prefix_text, harness_hash)` so ESE KV-prefix caching stays 100% stable
        across turns in a session.
        """
        sections: list[str] = []
        used = 0

        def _add(title: str, body: str, cap: int) -> None:
            nonlocal used
            clean = body.strip()
            if not clean:
                return
            rem = min(cap, char_budget - used)
            if rem <= 40:
                return
            snippet = clean[:rem]
            sections.append(f"## {title}\n{snippet}" if title else snippet)
            used += len(snippet)

        _add("", self.read_component("system_prompt.md"), 1200)
        _add("Guardrails", self.read_component("guardrails.md"), 900)
        _add("Tool Guidance", self.read_component("tool_guidance.md"), 900)
        _add("Harness Memory", self.read_component("memory.md"), 900)

        # Skills playbooks
        skills_dir = self.harness_dir / "skills"
        if skills_dir.is_dir():
            skill_chunks = []
            for p in sorted(skills_dir.glob("*.md")):
                txt = p.read_text(encoding="utf-8", errors="replace").strip()
                if txt:
                    skill_chunks.append(f"### Skill: {p.stem}\n{txt[:450]}")
            if skill_chunks:
                _add("Harness Skills", "\n\n".join(skill_chunks), 800)

        # Scripts & Plugins catalog (names + brief summary so agent knows they exist)
        scripts = self.list_dir_component("scripts")
        if scripts:
            _add("Available Harness Scripts", ", ".join(scripts), 240)
        plugins = self.list_dir_component("plugins")
        if plugins:
            _add("Active Harness Plugins", ", ".join(plugins), 240)

        return "\n\n".join(sections).strip(), self.content_hash()

    def summary(self) -> dict[str, Any]:
        return {
            "harness_dir": str(self.harness_dir),
            "hash": self.content_hash(),
            "files": {
                f: len(self.read_component(f).splitlines()) for f in HARNESS_FILE_COMPONENTS
            },
            "dirs": {d: self.list_dir_component(d) for d in HARNESS_DIR_COMPONENTS},
            "snapshots": len(self.history()),
        }

    # ------------------------------------------------------------------
    # Snapshot Versioning, Diff & Rollback
    # ------------------------------------------------------------------

    def _read_index(self) -> list[dict[str, Any]]:
        if not self.index_path.is_file():
            return []
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _write_index(self, entries: list[dict[str, Any]]) -> None:
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")

    def snapshot(self, label: str = "manual", *, metadata: dict[str, Any] | None = None) -> HarnessSnapshot:
        sid = f"h-{int(time.time())}-{uuid.uuid4().hex[:6]}"
        snap_dir = self.snapshots_dir / sid
        snap_dir.mkdir(parents=True, exist_ok=True)
        for p in self.all_files():
            rel = p.relative_to(self.harness_dir)
            dest = snap_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)

        snap = HarnessSnapshot(
            id=sid,
            label=label,
            content_hash=self.content_hash(),
            created_at=time.time(),
            metadata=metadata or {},
        )
        idx = self._read_index()
        idx.append(asdict(snap))
        self._write_index(idx)
        return snap

    def history(self, limit: int = 25) -> list[HarnessSnapshot]:
        entries = self._read_index()
        out = [
            HarnessSnapshot(
                id=str(e["id"]),
                label=str(e.get("label", "")),
                content_hash=str(e.get("content_hash", "")),
                created_at=float(e.get("created_at", 0.0)),
                metadata=e.get("metadata") or {},
            )
            for e in entries
        ]
        out.reverse()
        return out[:limit]

    def _resolve_snapshot_dir(self, snap_id: str) -> Path:
        entries = self._read_index()
        for e in reversed(entries):
            eid = str(e["id"])
            if eid == snap_id or eid.startswith(snap_id):
                d = self.snapshots_dir / eid
                if d.is_dir():
                    return d
        raise FileNotFoundError(f"Harness snapshot `{snap_id}` not found.")

    def diff_snapshot(self, snap_id: str) -> str:
        """Compute unified diff between snapshot `snap_id` and current live harness surface."""
        snap_dir = self._resolve_snapshot_dir(snap_id)
        all_rels: set[str] = set()
        for base in (snap_dir, self.harness_dir):
            for p in base.rglob("*"):
                if ".snapshots" in p.parts or not p.is_file():
                    continue
                all_rels.add(str(p.relative_to(base)))

        diffs: list[str] = []
        for rel in sorted(all_rels):
            p_old = snap_dir / rel
            p_new = self.harness_dir / rel
            old_txt = p_old.read_text(encoding="utf-8", errors="replace") if p_old.is_file() else ""
            new_txt = p_new.read_text(encoding="utf-8", errors="replace") if p_new.is_file() else ""
            if old_txt != new_txt:
                diffs.extend(
                    difflib.unified_diff(
                        old_txt.splitlines(keepends=True),
                        new_txt.splitlines(keepends=True),
                        fromfile=f"{snap_id}/{rel}",
                        tofile=f"live/{rel}",
                    )
                )
        return "".join(diffs)

    def rollback(self, snap_id: str) -> HarnessSnapshot:
        """Atomically restore all 8 harness components from snapshot `snap_id`."""
        snap_dir = self._resolve_snapshot_dir(snap_id)
        # Clear current component files/dirs (never touching .snapshots)
        for fname in HARNESS_FILE_COMPONENTS:
            p = self.harness_dir / fname
            if p.exists():
                p.unlink()
        for dname in HARNESS_DIR_COMPONENTS:
            d = self.harness_dir / dname
            if d.is_dir():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

        # Copy snapshot contents back
        for src in snap_dir.rglob("*"):
            if not src.is_file():
                continue
            rel = src.relative_to(snap_dir)
            dest = self.harness_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)

        return self.snapshot(f"rollback:{snap_id}", metadata={"rolled_back_to": snap_id})

    def clone_to(self, dest_harness_dir: Path) -> "HarnessSurface":
        """Clone all 8 live harness components into an isolated candidate directory for probing."""
        dest = Path(dest_harness_dir).resolve()
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
        for p in self.all_files():
            rel = p.relative_to(self.harness_dir)
            out_p = dest / rel
            out_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out_p)
        for dname in HARNESS_DIR_COMPONENTS:
            (dest / dname).mkdir(parents=True, exist_ok=True)
        return HarnessSurface(
            self.repo_root,
            global_dir=self.global_harness_dir.parent,
            harness_dir=dest,
        )
