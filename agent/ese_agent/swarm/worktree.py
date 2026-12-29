"""Git worktree isolation manager for parallel swarm workers and competitive races."""

from __future__ import annotations

import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class WorktreeInfo:
    worker_name: str
    branch_name: str
    path: Path
    base_commit: str


@dataclass
class MergeResult:
    ok: bool
    worker_name: str
    changed_files: list[str] = field(default_factory=list)
    diff_lines: int = 0
    error: str = ""


class WorktreeManager:
    """Manages isolated git worktrees per worker with conflict-checked merge back and clean teardown."""

    def __init__(self, repo_root: Path, *, run_id: str | None = None) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self.worktrees_root = self.repo_root / ".ese-agent" / "worktrees" / self.run_id
        self.worktrees: dict[str, WorktreeInfo] = {}
        self.is_git_repo = self._detect_git_repo()
        self.base_commit = self._resolve_head() if self.is_git_repo else ""

    def _git(self, args: list[str], *, cwd: Path | None = None, strip: bool = True) -> tuple[bool, str]:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(cwd or self.repo_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30.0,
                check=False,
            )
            if not strip:
                return proc.returncode == 0, proc.stdout or ""
            out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
            return proc.returncode == 0, out.strip()
        except Exception as exc:
            return False, str(exc)

    def _detect_git_repo(self) -> bool:
        ok, out = self._git(["rev-parse", "--is-inside-work-tree"])
        if not ok or out.strip() != "true":
            return False
        ok_head, _ = self._git(["rev-parse", "--verify", "HEAD"])
        return ok_head

    def _resolve_head(self) -> str:
        ok, out = self._git(["rev-parse", "HEAD"])
        return out.strip() if ok else ""

    def create_worktree(self, worker_name: str) -> Path:
        """Create an isolated git worktree for `worker_name`, or return `repo_root` if non-git."""
        if not self.is_git_repo:
            return self.repo_root
        if worker_name in self.worktrees:
            return self.worktrees[worker_name].path

        safe_name = "".join(c if c.isalnum() or c in "-_" else "-" for c in worker_name)
        branch = f"ese-swarm/{self.run_id}/{safe_name}"
        wt_path = self.worktrees_root / safe_name
        wt_path.parent.mkdir(parents=True, exist_ok=True)

        ok, out = self._git(["worktree", "add", "-b", branch, str(wt_path), "HEAD"])
        if not ok:
            raise RuntimeError(f"Failed to create git worktree for {worker_name}: {out}")

        self.worktrees[worker_name] = WorktreeInfo(
            worker_name=worker_name,
            branch_name=branch,
            path=wt_path,
            base_commit=self.base_commit,
        )
        return wt_path

    def diff_summary(self, worker_name: str) -> tuple[list[str], str, int]:
        """Return `(changed_files, unified_diff, diff_line_count)` for `worker_name`'s worktree."""
        info = self.worktrees.get(worker_name)
        if not info or not info.path.exists():
            return [], "", 0

        ignore_parts = {"__pycache__", ".pytest_cache", ".ese-agent", ".mypy_cache", ".ruff_cache"}
        ok_st, st_out = self._git(["status", "--porcelain", "--untracked-files=all"], cwd=info.path)
        untracked: list[str] = []
        if ok_st and st_out:
            for line in st_out.splitlines():
                if line.startswith("?? "):
                    rel = line[3:].strip().strip('"')
                    p_parts = set(Path(rel).parts)
                    if not (p_parts & ignore_parts) and not rel.endswith((".pyc", ".pyo")):
                        untracked.append(rel)
        if untracked:
            self._git(["add", "-N", "--", *untracked], cwd=info.path)

        pathspecs = [
            "--",
            ".",
            ":(exclude)__pycache__",
            ":(exclude)**/__pycache__/**",
            ":(exclude)*.pyc",
            ":(exclude)*.pyo",
            ":(exclude).pytest_cache",
            ":(exclude).ese-agent",
        ]
        _, names_out = self._git(["diff", "--name-only", info.base_commit, *pathspecs], cwd=info.path)
        files = [ln.strip() for ln in names_out.splitlines() if ln.strip()]
        _, patch = self._git(["diff", info.base_commit, *pathspecs], cwd=info.path, strip=False)
        if patch and not patch.endswith("\n"):
            patch += "\n"
        diff_lines = sum(
            1
            for ln in patch.splitlines()
            if (ln.startswith("+") and not ln.startswith("+++"))
            or (ln.startswith("-") and not ln.startswith("---"))
        )
        return files, patch, diff_lines

    def commit_worktree(self, worker_name: str, message: str) -> bool:
        info = self.worktrees.get(worker_name)
        if not info or not info.path.exists():
            return False
        self._git(["add", "-A"], cwd=info.path)
        ok_status, status_out = self._git(["status", "--porcelain"], cwd=info.path)
        if not ok_status or not status_out.strip():
            return False
        ok, _ = self._git(
            [
                "-c",
                "user.name=ESE Agent",
                "-c",
                "user.email=ese-agent@local",
                "commit",
                "-m",
                message,
            ],
            cwd=info.path,
        )
        return ok

    def merge_worktree(self, worker_name: str) -> MergeResult:
        """Apply `worker_name`'s worktree patch cleanly onto `repo_root` with dry-run conflict check."""
        info = self.worktrees.get(worker_name)
        if not info:
            return MergeResult(ok=True, worker_name=worker_name)

        files, patch, diff_lines = self.diff_summary(worker_name)
        if not patch.strip():
            return MergeResult(ok=True, worker_name=worker_name, changed_files=[], diff_lines=0)

        # Dry-run apply check first so main workspace is never corrupted on conflict
        check = subprocess.run(
            ["git", "apply", "--check", "--3way", "-"],
            cwd=str(self.repo_root),
            input=patch,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=20.0,
            check=False,
        )
        if check.returncode != 0:
            return MergeResult(
                ok=False,
                worker_name=worker_name,
                changed_files=files,
                diff_lines=diff_lines,
                error=(check.stderr or check.stdout or "patch conflict").strip()[:500],
            )

        apply_proc = subprocess.run(
            ["git", "apply", "--3way", "-"],
            cwd=str(self.repo_root),
            input=patch,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=20.0,
            check=False,
        )
        if apply_proc.returncode != 0:
            return MergeResult(
                ok=False,
                worker_name=worker_name,
                changed_files=files,
                diff_lines=diff_lines,
                error=(apply_proc.stderr or apply_proc.stdout or "apply failed").strip()[:500],
            )
        return MergeResult(
            ok=True,
            worker_name=worker_name,
            changed_files=files,
            diff_lines=diff_lines,
        )

    def cleanup_worktree(self, worker_name: str) -> None:
        info = self.worktrees.pop(worker_name, None)
        if not info:
            return
        self._git(["worktree", "remove", "--force", str(info.path)])
        if info.path.exists():
            shutil.rmtree(info.path, ignore_errors=True)
        self._git(["branch", "-D", info.branch_name])

    def cleanup_all(self) -> None:
        for name in list(self.worktrees.keys()):
            self.cleanup_worktree(name)
        if self.worktrees_root.exists():
            shutil.rmtree(self.worktrees_root, ignore_errors=True)
        if self.is_git_repo:
            self._git(["worktree", "prune"])
