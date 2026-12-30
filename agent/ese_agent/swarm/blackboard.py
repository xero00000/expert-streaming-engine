"""Shared SQLite WAL single-task Swarm Blackboard.

Provides atomic multi-worker coordination for ONE unified engineering goal:
- Mission state & progress
- Deduplicated shared facts / codebase discoveries
- DAG tasks with dependency tracking, acceptance criteria, and reopen/heal cycles
- `@mention` inter-agent message bus (`@builder-1`, `@verifier`, `@all`, `@user`)
- Atomic `file_leases` (claim / release / conflict detection)
- Live worker state & append-only event stream for the TUI Swarm Dashboard
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


_BLACKBOARD_SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 10000;

CREATE TABLE IF NOT EXISTS mission (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    goal TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL UNIQUE,
    content TEXT NOT NULL,
    author TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL,
    owner TEXT NOT NULL DEFAULT '',
    deps_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'pending',
    acceptance_criteria TEXT NOT NULL DEFAULT '',
    target_files_json TEXT NOT NULL DEFAULT '[]',
    result TEXT NOT NULL DEFAULT '',
    feedback TEXT NOT NULL DEFAULT '',
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sender TEXT NOT NULL,
    recipient TEXT NOT NULL,
    body TEXT NOT NULL,
    task_id TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS file_leases (
    path TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    task_id TEXT NOT NULL DEFAULT '',
    acquired_at REAL NOT NULL,
    expires_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS workers (
    name TEXT PRIMARY KEY,
    role TEXT NOT NULL,
    slot_id INTEGER NOT NULL DEFAULT -1,
    status TEXT NOT NULL DEFAULT 'idle',
    current_task TEXT NOT NULL DEFAULT '',
    current_tool TEXT NOT NULL DEFAULT '',
    tok_s REAL NOT NULL DEFAULT 0.0,
    tokens INTEGER NOT NULL DEFAULT 0,
    last_output TEXT NOT NULL DEFAULT '',
    worktree_path TEXT NOT NULL DEFAULT '',
    kv_tier TEXT NOT NULL DEFAULT 'hot',
    dag_priority REAL NOT NULL DEFAULT 0.0,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    actor TEXT NOT NULL,
    detail_json TEXT NOT NULL DEFAULT '{}'
);
"""


@dataclass
class SharedFact:
    id: int
    key: str
    content: str
    author: str
    tags: str
    created_at: float


@dataclass
class SwarmTask:
    id: str
    title: str
    description: str
    role: str
    owner: str
    deps: list[str]
    status: str  # pending | in_progress | done | failed | blocked
    acceptance_criteria: str
    target_files: list[str]
    result: str
    feedback: str
    attempts: int
    created_at: float
    updated_at: float


@dataclass
class BoardMessage:
    id: int
    sender: str
    recipient: str
    body: str
    task_id: str
    created_at: float


@dataclass
class FileLease:
    path: str
    owner: str
    task_id: str
    acquired_at: float
    expires_at: float


@dataclass
class WorkerState:
    name: str
    role: str
    slot_id: int
    status: str
    current_task: str
    current_tool: str
    tok_s: float
    tokens: int
    last_output: str
    worktree_path: str
    updated_at: float
    kv_tier: str = "hot"
    dag_priority: float = 0.0


@dataclass
class BlackboardSnapshot:
    goal: str
    status: str
    started_at: float
    tasks: list[SwarmTask] = field(default_factory=list)
    facts: list[SharedFact] = field(default_factory=list)
    leases: list[FileLease] = field(default_factory=list)
    workers: list[WorkerState] = field(default_factory=list)
    messages: list[BoardMessage] = field(default_factory=list)
    recent_events: list[dict[str, Any]] = field(default_factory=list)


class Blackboard:
    """Atomic SQLite WAL shared blackboard for single-task multi-agent swarms."""

    def __init__(self, db_path: Path, goal: str = "") -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db(goal)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        return conn

    def _init_db(self, goal: str) -> None:
        conn = self._connect()
        try:
            conn.executescript(_BLACKBOARD_SCHEMA)
            # Backwards-compatible migration for existing swarm SQLite boards
            existing_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(workers)").fetchall()
            }
            if "kv_tier" not in existing_cols:
                conn.execute("ALTER TABLE workers ADD COLUMN kv_tier TEXT NOT NULL DEFAULT 'hot'")
            if "dag_priority" not in existing_cols:
                conn.execute("ALTER TABLE workers ADD COLUMN dag_priority REAL NOT NULL DEFAULT 0.0")
            now = time.time()
            if goal:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT INTO mission (id, goal, status, created_at, updated_at)
                    VALUES (1, ?, 'running', ?, ?)
                    ON CONFLICT(id) DO UPDATE SET goal=excluded.goal, status='running', updated_at=excluded.updated_at
                    """,
                    (goal, now, now),
                )
                conn.execute(
                    "INSERT INTO events (ts, kind, actor, detail_json) VALUES (?, 'mission_start', 'coordinator', ?)",
                    (now, json.dumps({"goal": goal})),
                )
                conn.execute("COMMIT")
        finally:
            conn.close()

    def set_mission_status(self, status: str) -> None:
        now = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("UPDATE mission SET status = ?, updated_at = ? WHERE id = 1", (status, now))
            conn.execute(
                "INSERT INTO events (ts, kind, actor, detail_json) VALUES (?, 'mission_status', 'coordinator', ?)",
                (now, json.dumps({"status": status})),
            )
            conn.execute("COMMIT")
        finally:
            conn.close()

    def get_mission_status(self) -> str:
        conn = self._connect()
        try:
            row = conn.execute("SELECT status FROM mission WHERE id = 1").fetchone()
            return str(row["status"]) if row else "running"
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Deduplicated Shared Facts
    # ------------------------------------------------------------------

    def add_fact(self, key: str, content: str, author: str, tags: str = "") -> SharedFact:
        now = time.time()
        norm_key = key.strip()[:120]
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO facts (key, content, author, tags, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    content = excluded.content,
                    author = excluded.author,
                    tags = excluded.tags,
                    created_at = excluded.created_at
                """,
                (norm_key, content.strip(), author, tags, now),
            )
            row = conn.execute("SELECT * FROM facts WHERE key = ?", (norm_key,)).fetchone()
            conn.execute(
                "INSERT INTO events (ts, kind, actor, detail_json) VALUES (?, 'fact', ?, ?)",
                (now, author, json.dumps({"key": norm_key})),
            )
            conn.execute("COMMIT")
            return SharedFact(
                id=int(row["id"]),
                key=str(row["key"]),
                content=str(row["content"]),
                author=str(row["author"]),
                tags=str(row["tags"]),
                created_at=float(row["created_at"]),
            )
        finally:
            conn.close()

    def list_facts(self, limit: int = 40) -> list[SharedFact]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM facts ORDER BY id ASC LIMIT ?", (limit,)).fetchall()
            return [
                SharedFact(
                    id=int(r["id"]),
                    key=str(r["key"]),
                    content=str(r["content"]),
                    author=str(r["author"]),
                    tags=str(r["tags"]),
                    created_at=float(r["created_at"]),
                )
                for r in rows
            ]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # DAG Tasks
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_task(r: sqlite3.Row) -> SwarmTask:
        return SwarmTask(
            id=str(r["id"]),
            title=str(r["title"]),
            description=str(r["description"]),
            role=str(r["role"]),
            owner=str(r["owner"]),
            deps=json.loads(r["deps_json"] or "[]"),
            status=str(r["status"]),
            acceptance_criteria=str(r["acceptance_criteria"]),
            target_files=json.loads(r["target_files_json"] or "[]"),
            result=str(r["result"]),
            feedback=str(r["feedback"]),
            attempts=int(r["attempts"]),
            created_at=float(r["created_at"]),
            updated_at=float(r["updated_at"]),
        )

    def add_task(
        self,
        task_id: str,
        title: str,
        role: str,
        *,
        description: str = "",
        deps: list[str] | None = None,
        acceptance_criteria: str = "",
        target_files: list[str] | None = None,
        owner: str = "",
    ) -> SwarmTask:
        now = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO tasks (id, title, description, role, owner, deps_json, status, acceptance_criteria, target_files_json, result, feedback, attempts, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, '', '', 0, ?, ?)
                """,
                (
                    task_id,
                    title,
                    description,
                    role,
                    owner,
                    json.dumps(deps or []),
                    acceptance_criteria,
                    json.dumps(target_files or []),
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            conn.execute("COMMIT")
            return self._row_to_task(row)
        finally:
            conn.close()

    def list_tasks(self) -> list[SwarmTask]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM tasks ORDER BY created_at ASC, id ASC").fetchall()
            return [self._row_to_task(r) for r in rows]
        finally:
            conn.close()

    def get_task(self, task_id: str) -> SwarmTask | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._row_to_task(row) if row else None
        finally:
            conn.close()

    def claim_next_task(self, worker_name: str, role: str) -> SwarmTask | None:
        """Atomically claim the next DAG-ready task for `role` (respecting pinned owner if reopened)."""
        now = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            all_rows = conn.execute("SELECT * FROM tasks ORDER BY created_at ASC, id ASC").fetchall()
            status_by_id = {str(r["id"]): str(r["status"]) for r in all_rows}

            # Prioritize tasks explicitly assigned to `worker_name`, then unassigned tasks for `role`
            candidates = [
                r
                for r in all_rows
                if str(r["role"]) == role
                and str(r["status"]) == "pending"
                and (not str(r["owner"]) or str(r["owner"]) == worker_name)
            ]
            candidates.sort(key=lambda r: (0 if str(r["owner"]) == worker_name else 1, str(r["id"])))

            chosen = None
            for r in candidates:
                deps = json.loads(r["deps_json"] or "[]")
                if all(status_by_id.get(d) == "done" for d in deps):
                    chosen = r
                    break

            if chosen is None:
                conn.execute("ROLLBACK")
                return None

            tid = str(chosen["id"])
            conn.execute(
                """
                UPDATE tasks
                SET status = 'in_progress', owner = ?, attempts = attempts + 1, updated_at = ?
                WHERE id = ?
                """,
                (worker_name, now, tid),
            )
            conn.execute(
                "INSERT INTO events (ts, kind, actor, detail_json) VALUES (?, 'task_claimed', ?, ?)",
                (now, worker_name, json.dumps({"task_id": tid, "title": str(chosen["title"])})),
            )
            updated = conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone()
            conn.execute("COMMIT")
            return self._row_to_task(updated)
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def complete_task(self, task_id: str, worker_name: str, result: str) -> None:
        now = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE tasks SET status = 'done', owner = ?, result = ?, updated_at = ? WHERE id = ?",
                (worker_name, result[:4000], now, task_id),
            )
            conn.execute(
                "INSERT INTO events (ts, kind, actor, detail_json) VALUES (?, 'task_done', ?, ?)",
                (now, worker_name, json.dumps({"task_id": task_id})),
            )
            conn.execute("COMMIT")
        finally:
            conn.close()

    def fail_task(self, task_id: str, worker_name: str, reason: str) -> None:
        now = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE tasks SET status = 'failed', owner = ?, result = ?, updated_at = ? WHERE id = ?",
                (worker_name, reason[:4000], now, task_id),
            )
            conn.execute(
                "INSERT INTO events (ts, kind, actor, detail_json) VALUES (?, 'task_failed', ?, ?)",
                (now, worker_name, json.dumps({"task_id": task_id, "reason": reason[:300]})),
            )
            # Cascade 'blocked' to downstream pending tasks whose dependency failed so workers never deadlock
            failed_or_blocked = {task_id}
            changed = True
            while changed:
                changed = False
                for other in conn.execute("SELECT id, deps_json, status FROM tasks WHERE status = 'pending'").fetchall():
                    deps = json.loads(other["deps_json"] or "[]")
                    if any(d in failed_or_blocked for d in deps):
                        oid = str(other["id"])
                        conn.execute(
                            "UPDATE tasks SET status = 'blocked', result = ?, updated_at = ? WHERE id = ?",
                            (f"Blocked by failed dependency {task_id}", now, oid),
                        )
                        failed_or_blocked.add(oid)
                        changed = True
            conn.execute("COMMIT")
        finally:
            conn.close()

    def reopen_task(
        self,
        task_id: str,
        actor: str,
        feedback: str,
        *,
        owner: str | None = None,
        reset_dependents: bool = True,
    ) -> bool:
        """Reopen a completed/failed task for self-healing and optionally reset downstream verifier tasks."""
        now = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if not row:
                conn.execute("ROLLBACK")
                return False
            target_owner = owner if owner is not None else str(row["owner"])
            conn.execute(
                """
                UPDATE tasks
                SET status = 'pending', owner = ?, feedback = ?, updated_at = ?
                WHERE id = ?
                """,
                (target_owner, feedback[:4000], now, task_id),
            )
            if reset_dependents:
                for other in conn.execute("SELECT id, deps_json, status FROM tasks").fetchall():
                    deps = json.loads(other["deps_json"] or "[]")
                    if task_id in deps and str(other["status"]) in ("done", "failed", "in_progress"):
                        conn.execute(
                            "UPDATE tasks SET status = 'pending', updated_at = ? WHERE id = ?",
                            (now, str(other["id"])),
                        )
            conn.execute(
                "INSERT INTO events (ts, kind, actor, detail_json) VALUES (?, 'task_reopened', ?, ?)",
                (now, actor, json.dumps({"task_id": task_id, "owner": target_owner})),
            )
            conn.execute("COMMIT")
            return True
        finally:
            conn.close()

    def find_owner_for_file(
        self,
        rel_path: str,
        *,
        failure_output: str = "",
    ) -> tuple[str, str] | None:
        """Find `(owner, task_id)` that owns `rel_path` or matches symbols in `failure_output`."""
        norm = rel_path.lstrip("./")
        conn = self._connect()
        try:
            if norm:
                lease = conn.execute(
                    "SELECT owner, task_id FROM file_leases WHERE path = ? OR path LIKE ?",
                    (norm, f"%{norm}"),
                ).fetchone()
                if lease:
                    return str(lease["owner"]), str(lease["task_id"])

            builders = conn.execute(
                "SELECT id, owner, title, description, target_files_json, result FROM tasks WHERE role = 'builder' ORDER BY updated_at DESC"
            ).fetchall()

            # 1. Exact file match in target_files
            if norm:
                for r in builders:
                    tfiles = [str(f).lstrip("./") for f in json.loads(r["target_files_json"] or "[]")]
                    if any(f == norm or norm.endswith(f) or f.endswith(norm) for f in tfiles):
                        if r["owner"]:
                            return str(r["owner"]), str(r["id"])

            # 2. Match target_file names/stems or task symbols mentioned in failure traceback
            if failure_output:
                out_low = failure_output.lower()
                scored: list[tuple[int, str, str]] = []
                for r in builders:
                    if not r["owner"]:
                        continue
                    score = 0
                    tfiles = [str(f).lstrip("./") for f in json.loads(r["target_files_json"] or "[]")]
                    for tf in tfiles:
                        stem = Path(tf).stem.lower()
                        if tf.lower() in out_low:
                            score += 5
                        elif len(stem) >= 3 and stem in out_low:
                            score += 3
                    for tok in (str(r["title"]) + " " + str(r["description"])).lower().replace("(", " ").replace(")", " ").split():
                        tok = tok.strip(".,:;`'")
                        if len(tok) >= 3 and tok not in ("the", "and", "for", "with", "implement", "return", "returning", "file"):
                            if tok in out_low:
                                score += 2
                    if score > 0:
                        scored.append((score, str(r["owner"]), str(r["id"])))
                if scored:
                    scored.sort(key=lambda x: x[0], reverse=True)
                    return scored[0][1], scored[0][2]

            # 3. Match norm in task result text
            if norm:
                for r in builders:
                    if norm in str(r["result"] or "") and r["owner"]:
                        return str(r["owner"]), str(r["id"])

            return None
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # @mention Inter-Agent Message Bus
    # ------------------------------------------------------------------

    def post_message(
        self,
        sender: str,
        recipient: str,
        body: str,
        *,
        task_id: str = "",
    ) -> BoardMessage:
        now = time.time()
        clean_recip = recipient.strip()
        if clean_recip and not clean_recip.startswith("@"):
            clean_recip = f"@{clean_recip}"
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                "INSERT INTO messages (sender, recipient, body, task_id, created_at) VALUES (?, ?, ?, ?, ?)",
                (sender, clean_recip or "@all", body.strip()[:3000], task_id, now),
            )
            mid = int(cur.lastrowid or 0)
            conn.execute(
                "INSERT INTO events (ts, kind, actor, detail_json) VALUES (?, 'message', ?, ?)",
                (now, sender, json.dumps({"recipient": clean_recip or "@all", "preview": body[:120]})),
            )
            conn.execute("COMMIT")
            return BoardMessage(
                id=mid,
                sender=sender,
                recipient=clean_recip or "@all",
                body=body.strip()[:3000],
                task_id=task_id,
                created_at=now,
            )
        finally:
            conn.close()

    def poll_messages(self, recipient: str, *, since_id: int = 0) -> list[BoardMessage]:
        tag = recipient if recipient.startswith("@") else f"@{recipient}"
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM messages
                WHERE id > ? AND (recipient = ? OR recipient = '@all')
                ORDER BY id ASC
                """,
                (since_id, tag),
            ).fetchall()
            return [
                BoardMessage(
                    id=int(r["id"]),
                    sender=str(r["sender"]),
                    recipient=str(r["recipient"]),
                    body=str(r["body"]),
                    task_id=str(r["task_id"]),
                    created_at=float(r["created_at"]),
                )
                for r in rows
            ]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Atomic File Leases
    # ------------------------------------------------------------------

    def claim_lease(
        self,
        path: str,
        owner: str,
        *,
        task_id: str = "",
        ttl_s: float = 300.0,
    ) -> tuple[bool, str]:
        """Atomically claim exclusive write lease on `path`; returns `(acquired, holder_or_owner)`."""
        norm = path.lstrip("./").replace("\\", "/")
        now = time.time()
        expires = now + ttl_s
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            # Prune expired leases first
            conn.execute("DELETE FROM file_leases WHERE expires_at < ?", (now,))
            existing = conn.execute("SELECT * FROM file_leases WHERE path = ?", (norm,)).fetchone()
            if existing and str(existing["owner"]) != owner:
                holder = str(existing["owner"])
                conn.execute("ROLLBACK")
                return False, holder
            conn.execute(
                """
                INSERT INTO file_leases (path, owner, task_id, acquired_at, expires_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    owner = excluded.owner,
                    task_id = excluded.task_id,
                    expires_at = excluded.expires_at
                """,
                (norm, owner, task_id, now, expires),
            )
            conn.execute(
                "INSERT INTO events (ts, kind, actor, detail_json) VALUES (?, 'lease_claimed', ?, ?)",
                (now, owner, json.dumps({"path": norm})),
            )
            conn.execute("COMMIT")
            return True, owner
        finally:
            conn.close()

    def release_lease(self, path: str, owner: str) -> bool:
        norm = path.lstrip("./").replace("\\", "/")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                "DELETE FROM file_leases WHERE path = ? AND owner = ?",
                (norm, owner),
            )
            conn.execute("COMMIT")
            return cur.rowcount > 0
        finally:
            conn.close()

    def release_all_leases(self, owner: str) -> int:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute("DELETE FROM file_leases WHERE owner = ?", (owner,))
            conn.execute("COMMIT")
            return cur.rowcount
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Live Worker State & Atomic Dashboard Snapshot
    # ------------------------------------------------------------------

    def update_worker_state(
        self,
        name: str,
        *,
        role: str = "",
        slot_id: int | None = None,
        status: str | None = None,
        current_task: str | None = None,
        current_tool: str | None = None,
        tok_s: float | None = None,
        tokens: int | None = None,
        last_output: str | None = None,
        worktree_path: str | None = None,
        kv_tier: str | None = None,
        dag_priority: float | None = None,
    ) -> None:
        now = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute("SELECT * FROM workers WHERE name = ?", (name,)).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO workers (name, role, slot_id, status, current_task, current_tool, tok_s, tokens, last_output, worktree_path, kv_tier, dag_priority, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        name,
                        role or "worker",
                        slot_id if slot_id is not None else -1,
                        status or "idle",
                        current_task or "",
                        current_tool or "",
                        float(tok_s or 0.0),
                        int(tokens or 0),
                        (last_output or "")[:300],
                        worktree_path or "",
                        kv_tier or "hot",
                        float(dag_priority or 0.0),
                        now,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE workers SET
                        role = ?, slot_id = ?, status = ?, current_task = ?,
                        current_tool = ?, tok_s = ?, tokens = ?, last_output = ?,
                        worktree_path = ?, kv_tier = ?, dag_priority = ?, updated_at = ?
                    WHERE name = ?
                    """,
                    (
                        role or str(existing["role"]),
                        slot_id if slot_id is not None else int(existing["slot_id"]),
                        status if status is not None else str(existing["status"]),
                        current_task if current_task is not None else str(existing["current_task"]),
                        current_tool if current_tool is not None else str(existing["current_tool"]),
                        float(tok_s) if tok_s is not None else float(existing["tok_s"]),
                        int(tokens) if tokens is not None else int(existing["tokens"]),
                        last_output[:300] if last_output is not None else str(existing["last_output"]),
                        worktree_path if worktree_path is not None else str(existing["worktree_path"]),
                        kv_tier if kv_tier is not None else str(existing["kv_tier"]),
                        float(dag_priority) if dag_priority is not None else float(existing["dag_priority"]),
                        now,
                        name,
                    ),
                )
            conn.execute("COMMIT")
        finally:
            conn.close()

    def compute_dag_priorities(self) -> dict[str, dict[str, Any]]:
        """Compute transitive downstream fan-out, critical-path depth, and KV priority per task & worker."""
        snap = self.snapshot(message_limit=50, event_limit=5)
        tasks_by_id = {t.id: t for t in snap.tasks}
        children: dict[str, list[str]] = {t.id: [] for t in snap.tasks}
        for t in snap.tasks:
            for dep in t.deps:
                if dep in children:
                    children[dep].append(t.id)

        def _transitive_descendants(tid: str, seen: set[str] | None = None) -> set[str]:
            if seen is None:
                seen = set()
            for ch in children.get(tid, []):
                if ch not in seen:
                    seen.add(ch)
                    _transitive_descendants(ch, seen)
            return seen

        depth_cache: dict[str, int] = {}

        def _critical_depth(tid: str, stack: set[str] | None = None) -> int:
            if tid in depth_cache:
                return depth_cache[tid]
            st = stack or set()
            if tid in st:
                return 0
            st = st | {tid}
            best = 0
            for ch in children.get(tid, []):
                t_ch = tasks_by_id.get(ch)
                if t_ch is not None and t_ch.status != "done":
                    best = max(best, 1 + _critical_depth(ch, st))
            depth_cache[tid] = best
            return best

        task_scores: dict[str, dict[str, Any]] = {}
        for t in snap.tasks:
            desc = [d for d in _transitive_descendants(t.id) if tasks_by_id[d].status != "done"]
            cdepth = _critical_depth(t.id)
            deps_done = all(
                (tasks_by_id[d].status == "done") for d in t.deps if d in tasks_by_id
            )
            is_blocked = (t.status == "pending" and not deps_done) or t.status == "blocked"
            score = (
                (1000.0 if t.status == "in_progress" else 0.0)
                + 250.0 * float(len(desc))
                + 100.0 * float(cdepth)
                - (200.0 if is_blocked else 0.0)
                - (500.0 if t.status == "done" else 0.0)
            )
            task_scores[t.id] = {
                "task_id": t.id,
                "owner": t.owner,
                "role": t.role,
                "status": t.status,
                "downstream_dependents": len(desc),
                "critical_depth": cdepth,
                "is_blocked": is_blocked,
                "priority_score": score,
            }

        # Count recent peer @mentions per worker
        mentions: dict[str, int] = {}
        for m in snap.messages:
            r = m.recipient.lstrip("@")
            if r and r != "all":
                mentions[r] = mentions.get(r, 0) + 1

        worker_scores: dict[str, dict[str, Any]] = {}
        for w in snap.workers:
            owned_tasks = [
                ts for ts in task_scores.values()
                if ts["owner"] == w.name or (w.current_task and ts["task_id"] == w.current_task)
            ]
            if not owned_tasks:
                # Match unassigned tasks for this worker's role
                owned_tasks = [
                    ts for ts in task_scores.values()
                    if not ts["owner"] and ts["role"] == w.role and ts["status"] != "done"
                ]
            if owned_tasks:
                best_t = max(owned_tasks, key=lambda x: float(x["priority_score"]))
                base_score = float(best_t["priority_score"])
                down = int(best_t["downstream_dependents"])
                cdepth = int(best_t["critical_depth"])
                is_blocked = bool(best_t["is_blocked"])
            else:
                base_score = -400.0 if w.status in ("done", "idle") else 100.0
                down = 0
                cdepth = 0
                is_blocked = w.status in ("idle", "waiting", "blocked", "done")

            mention_bonus = min(150.0, 50.0 * float(mentions.get(w.name, 0)))
            running_bonus = 200.0 if w.status in ("running", "working", "thinking") else 0.0
            worker_scores[w.name] = {
                "worker": w.name,
                "role": w.role,
                "slot_id": w.slot_id,
                "status": w.status,
                "kv_tier": w.kv_tier,
                "downstream_dependents": down,
                "critical_depth": cdepth,
                "is_blocked": is_blocked,
                "priority_score": base_score + mention_bonus + running_bonus,
            }

        return {"tasks": task_scores, "workers": worker_scores}

    def snapshot(self, *, message_limit: int = 20, event_limit: int = 20) -> BlackboardSnapshot:
        now = time.time()
        conn = self._connect()
        try:
            m = conn.execute("SELECT * FROM mission WHERE id = 1").fetchone()
            goal = str(m["goal"]) if m else ""
            status = str(m["status"]) if m else "running"
            started_at = float(m["created_at"]) if m else now

            tasks = [
                self._row_to_task(r)
                for r in conn.execute("SELECT * FROM tasks ORDER BY created_at ASC, id ASC").fetchall()
            ]
            facts = [
                SharedFact(
                    id=int(r["id"]),
                    key=str(r["key"]),
                    content=str(r["content"]),
                    author=str(r["author"]),
                    tags=str(r["tags"]),
                    created_at=float(r["created_at"]),
                )
                for r in conn.execute("SELECT * FROM facts ORDER BY id ASC").fetchall()
            ]
            leases = [
                FileLease(
                    path=str(r["path"]),
                    owner=str(r["owner"]),
                    task_id=str(r["task_id"]),
                    acquired_at=float(r["acquired_at"]),
                    expires_at=float(r["expires_at"]),
                )
                for r in conn.execute(
                    "SELECT * FROM file_leases WHERE expires_at >= ? ORDER BY path ASC", (now,)
                ).fetchall()
            ]
            workers = [
                WorkerState(
                    name=str(r["name"]),
                    role=str(r["role"]),
                    slot_id=int(r["slot_id"]),
                    status=str(r["status"]),
                    current_task=str(r["current_task"]),
                    current_tool=str(r["current_tool"]),
                    tok_s=float(r["tok_s"]),
                    tokens=int(r["tokens"]),
                    last_output=str(r["last_output"]),
                    worktree_path=str(r["worktree_path"]),
                    updated_at=float(r["updated_at"]),
                    kv_tier=str(r["kv_tier"]) if "kv_tier" in r.keys() else "hot",
                    dag_priority=float(r["dag_priority"]) if "dag_priority" in r.keys() else 0.0,
                )
                for r in conn.execute("SELECT * FROM workers ORDER BY name ASC").fetchall()
            ]
            msgs = [
                BoardMessage(
                    id=int(r["id"]),
                    sender=str(r["sender"]),
                    recipient=str(r["recipient"]),
                    body=str(r["body"]),
                    task_id=str(r["task_id"]),
                    created_at=float(r["created_at"]),
                )
                for r in conn.execute(
                    "SELECT * FROM (SELECT * FROM messages ORDER BY id DESC LIMIT ?) ORDER BY id ASC",
                    (message_limit,),
                ).fetchall()
            ]
            evts = [
                {
                    "id": int(r["id"]),
                    "ts": float(r["ts"]),
                    "kind": str(r["kind"]),
                    "actor": str(r["actor"]),
                    "detail": json.loads(r["detail_json"] or "{}"),
                }
                for r in conn.execute(
                    "SELECT * FROM (SELECT * FROM events ORDER BY id DESC LIMIT ?) ORDER BY id ASC",
                    (event_limit,),
                ).fetchall()
            ]
            return BlackboardSnapshot(
                goal=goal,
                status=status,
                started_at=started_at,
                tasks=tasks,
                facts=facts,
                leases=leases,
                workers=workers,
                messages=msgs,
                recent_events=evts,
            )
        finally:
            conn.close()
