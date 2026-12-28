"""SQLite session persistence for `/resume`, `/fork`, and token/tok/s stats."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


_SESSION_SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 8000;

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    parent_id TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    repo_root TEXT NOT NULL,
    model_id TEXT NOT NULL DEFAULT '',
    messages_json TEXT NOT NULL DEFAULT '[]',
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    turns INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""


@dataclass
class SessionRecord:
    id: str
    parent_id: str
    title: str
    repo_root: str
    model_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    turns: int = 0
    created_at: float = 0.0
    updated_at: float = 0.0


class SessionStore:
    """Persists conversation history, forks, and usage stats in SQLite WAL."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SESSION_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def create(
        self,
        repo_root: Path,
        model_id: str = "",
        *,
        title: str = "",
        parent_id: str = "",
        messages: list[dict[str, Any]] | None = None,
    ) -> SessionRecord:
        sid = uuid.uuid4().hex[:10]
        now = time.time()
        msgs = list(messages or [])
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (id, parent_id, title, repo_root, model_id, messages_json, prompt_tokens, completion_tokens, turns, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 0, 0, 0, ?, ?)
                """,
                (sid, parent_id, title, str(repo_root), model_id, json.dumps(msgs), now, now),
            )
        return SessionRecord(
            id=sid,
            parent_id=parent_id,
            title=title,
            repo_root=str(repo_root),
            model_id=model_id,
            messages=msgs,
            created_at=now,
            updated_at=now,
        )

    def save(self, rec: SessionRecord) -> None:
        rec.updated_at = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET title = ?, model_id = ?, messages_json = ?, prompt_tokens = ?,
                    completion_tokens = ?, turns = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    rec.title,
                    rec.model_id,
                    json.dumps(rec.messages),
                    rec.prompt_tokens,
                    rec.completion_tokens,
                    rec.turns,
                    rec.updated_at,
                    rec.id,
                ),
            )

    def get(self, session_id: str) -> SessionRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE id = ? OR id LIKE ? ORDER BY updated_at DESC LIMIT 1",
                (session_id, f"{session_id}%"),
            ).fetchone()
            return self._row_to_rec(row) if row else None

    def latest(self, repo_root: Path | None = None) -> SessionRecord | None:
        with self._connect() as conn:
            if repo_root is not None:
                row = conn.execute(
                    "SELECT * FROM sessions WHERE repo_root = ? ORDER BY updated_at DESC LIMIT 1",
                    (str(repo_root),),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT 1"
                ).fetchone()
            return self._row_to_rec(row) if row else None

    def list_recent(self, limit: int = 12) -> list[SessionRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_rec(r) for r in rows]

    def fork(self, rec: SessionRecord, *, title: str = "") -> SessionRecord:
        fork_title = title or f"fork:{rec.title or rec.id}"
        return self.create(
            Path(rec.repo_root),
            model_id=rec.model_id,
            title=fork_title,
            parent_id=rec.id,
            messages=list(rec.messages),
        )

    @staticmethod
    def _row_to_rec(r: sqlite3.Row) -> SessionRecord:
        return SessionRecord(
            id=str(r["id"]),
            parent_id=str(r["parent_id"]),
            title=str(r["title"]),
            repo_root=str(r["repo_root"]),
            model_id=str(r["model_id"]),
            messages=json.loads(r["messages_json"] or "[]"),
            prompt_tokens=int(r["prompt_tokens"]),
            completion_tokens=int(r["completion_tokens"]),
            turns=int(r["turns"]),
            created_at=float(r["created_at"]),
            updated_at=float(r["updated_at"]),
        )
