"""3-tier Continuous Learning Engine backed by SQLite WAL + FTS5 BM25.

Stores both global (`~/.ese-agent/memory.db`) and per-repository
(`<repo>/.ese-agent/memory.db`) memory across three tiers:
1. Episodic task trajectories (goal, files, commands, outcome)
2. Error-to-Fix Reflex Cache (normalized error signature -> verified fix)
3. Procedural Skills & Rules (confidence, hit_count, decay, token-budgeted recall)

Also loads `AGENTS.md`, `CLAUDE.md`, `.ese-agent/AGENTS.md`, and
`.ese-agent/skills/*.md` into an immutable system-prefix block so ESE KV-cache
prefixes remain stable across turns.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


_SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 8000;

CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo TEXT NOT NULL,
    goal TEXT NOT NULL,
    files_json TEXT NOT NULL DEFAULT '[]',
    commands_json TEXT NOT NULL DEFAULT '[]',
    outcome TEXT NOT NULL DEFAULT 'done',
    summary TEXT NOT NULL DEFAULT '',
    duration_s REAL NOT NULL DEFAULT 0.0,
    created_at REAL NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
    goal, summary, files_json, content='episodes', content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
    INSERT INTO episodes_fts(rowid, goal, summary, files_json)
    VALUES (new.id, new.goal, new.summary, new.files_json);
END;

CREATE TRIGGER IF NOT EXISTS episodes_ad AFTER DELETE ON episodes BEGIN
    INSERT INTO episodes_fts(episodes_fts, rowid, goal, summary, files_json)
    VALUES ('delete', old.id, old.goal, old.summary, old.files_json);
END;

CREATE TABLE IF NOT EXISTS error_reflexes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    error_sig TEXT NOT NULL UNIQUE,
    error_sample TEXT NOT NULL,
    command_pattern TEXT NOT NULL DEFAULT '',
    fix_summary TEXT NOT NULL,
    fix_command TEXT NOT NULL DEFAULT '',
    fix_files_json TEXT NOT NULL DEFAULT '[]',
    verified_count INTEGER NOT NULL DEFAULT 1,
    last_seen REAL NOT NULL,
    created_at REAL NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS error_reflexes_fts USING fts5(
    error_sample, command_pattern, fix_summary,
    content='error_reflexes', content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS reflexes_ai AFTER INSERT ON error_reflexes BEGIN
    INSERT INTO error_reflexes_fts(rowid, error_sample, command_pattern, fix_summary)
    VALUES (new.id, new.error_sample, new.command_pattern, new.fix_summary);
END;

CREATE TRIGGER IF NOT EXISTS reflexes_au AFTER UPDATE ON error_reflexes BEGIN
    INSERT INTO error_reflexes_fts(error_reflexes_fts, rowid, error_sample, command_pattern, fix_summary)
    VALUES ('delete', old.id, old.error_sample, old.command_pattern, old.fix_summary);
    INSERT INTO error_reflexes_fts(rowid, error_sample, command_pattern, fix_summary)
    VALUES (new.id, new.error_sample, new.command_pattern, new.fix_summary);
END;

CREATE TABLE IF NOT EXISTS skills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL DEFAULT 'repo',
    title TEXT NOT NULL UNIQUE,
    rule_text TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 0.75,
    hit_count INTEGER NOT NULL DEFAULT 0,
    miss_count INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'distilled',
    last_used REAL NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS skills_fts USING fts5(
    title, rule_text, tags, content='skills', content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS skills_ai AFTER INSERT ON skills BEGIN
    INSERT INTO skills_fts(rowid, title, rule_text, tags)
    VALUES (new.id, new.title, new.rule_text, new.tags);
END;

CREATE TRIGGER IF NOT EXISTS skills_ad AFTER DELETE ON skills BEGIN
    INSERT INTO skills_fts(skills_fts, rowid, title, rule_text, tags)
    VALUES ('delete', old.id, old.title, old.rule_text, old.tags);
END;

CREATE TRIGGER IF NOT EXISTS skills_au AFTER UPDATE ON skills BEGIN
    INSERT INTO skills_fts(skills_fts, rowid, title, rule_text, tags)
    VALUES ('delete', old.id, old.title, old.rule_text, old.tags);
    INSERT INTO skills_fts(rowid, title, rule_text, tags)
    VALUES (new.id, new.title, new.rule_text, new.tags);
END;

CREATE TABLE IF NOT EXISTS trajectories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo TEXT NOT NULL,
    prompt TEXT NOT NULL,
    messages_json TEXT NOT NULL,
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    verification_cmd TEXT NOT NULL DEFAULT '',
    verification_passed INTEGER NOT NULL DEFAULT 0,
    reward REAL NOT NULL DEFAULT 0.0,
    model_id TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);
"""


_HEX_RE = re.compile(r"0x[0-9a-fA-F]+")
_LINE_NUM_RE = re.compile(r"(?<=[:(])\d+(?::\d+)?")
_ABS_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._-]+){2,}")
_WS_RE = re.compile(r"\s+")
_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")


def normalize_error_signature(error_text: str, command: str = "") -> str:
    """Distill noisy stderr/stdout into a stable error signature hash."""
    lines = [ln.strip() for ln in (error_text or "").splitlines() if ln.strip()]
    key_lines = [
        ln
        for ln in lines
        if any(
            tok in ln.lower()
            for tok in (
                "error",
                "exception",
                "failed",
                "fatal",
                "panic",
                "traceback",
                "undefined",
                "cannot find",
                "no such file",
                "importerror",
                "modulenotfounderror",
                "syntaxerror",
                "typeerror",
                "assertionerror",
            )
        )
    ]
    focus = "\n".join(key_lines[-4:] if key_lines else lines[-4:])
    norm = _ABS_PATH_RE.sub("<PATH>", focus)
    norm = _HEX_RE.sub("<HEX>", norm)
    norm = _LINE_NUM_RE.sub("<N>", norm)
    norm = _WS_RE.sub(" ", norm).strip().lower()[:300]
    cmd_head = (command or "").strip().split()[0].lower() if (command or "").strip() else ""
    raw_key = f"{cmd_head}|{norm}"
    return hashlib.sha1(raw_key.encode("utf-8", errors="replace")).hexdigest()[:20]


def _fts_query(text: str, max_terms: int = 12) -> str:
    tokens = _FTS_TOKEN_RE.findall(text or "")
    seen: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in ("the", "and", "for", "with", "from", "that", "this", "line", "file"):
            continue
        if low not in seen:
            seen.append(low)
        if len(seen) >= max_terms:
            break
    if not seen:
        return ""
    return " OR ".join(f'"{t}"' for t in seen)


@dataclass
class EpisodeRecord:
    id: int
    repo: str
    goal: str
    files: list[str]
    commands: list[str]
    outcome: str
    summary: str
    duration_s: float
    created_at: float
    scope: str = "repo"


@dataclass
class ErrorReflex:
    id: int
    error_sig: str
    error_sample: str
    command_pattern: str
    fix_summary: str
    fix_command: str
    fix_files: list[str]
    verified_count: int
    last_seen: float
    scope: str = "repo"


@dataclass
class SkillRecord:
    id: int
    scope: str
    title: str
    rule_text: str
    tags: str
    confidence: float
    hit_count: int
    miss_count: int
    source: str
    last_used: float
    updated_at: float


@dataclass
class WorkspaceInstructions:
    files: list[str] = field(default_factory=list)
    content: str = ""


class _TierDB:
    def __init__(self, path: Path, scope: str) -> None:
        self.path = path
        self.scope = scope
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=8000;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)


class MemoryStore:
    """Dual-tier (Global + Repo) SQLite WAL + FTS5 learning store."""

    def __init__(
        self,
        repo_root: Path,
        *,
        global_db: Path | None = None,
        repo_db: Path | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.global_db_path = global_db or (Path.home() / ".ese-agent" / "memory.db")
        self.repo_db_path = repo_db or (self.repo_root / ".ese-agent" / "memory.db")
        self._global = _TierDB(self.global_db_path, "global")
        self._repo = _TierDB(self.repo_db_path, "repo")

    def _db(self, scope: str) -> _TierDB:
        return self._global if scope == "global" else self._repo

    # ------------------------------------------------------------------
    # Tier 1: Episodic Task Trajectories
    # ------------------------------------------------------------------

    def record_episode(
        self,
        goal: str,
        *,
        files: list[str] | None = None,
        commands: list[str] | None = None,
        outcome: str = "done",
        summary: str = "",
        duration_s: float = 0.0,
        scope: str = "repo",
    ) -> int:
        now = time.time()
        db = self._db(scope)
        with db._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO episodes (repo, goal, files_json, commands_json, outcome, summary, duration_s, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(self.repo_root),
                    goal.strip(),
                    json.dumps(files or []),
                    json.dumps(commands or []),
                    outcome,
                    summary.strip(),
                    float(duration_s),
                    now,
                ),
            )
            return int(cur.lastrowid or 0)

    def search_episodes(self, query: str = "", *, limit: int = 8) -> list[EpisodeRecord]:
        results: list[EpisodeRecord] = []
        fts_q = _fts_query(query)
        for db in (self._repo, self._global):
            with db._connect() as conn:
                if fts_q:
                    rows = conn.execute(
                        """
                        SELECT e.* FROM episodes e
                        JOIN episodes_fts f ON e.id = f.rowid
                        WHERE episodes_fts MATCH ?
                        ORDER BY bm25(episodes_fts), e.created_at DESC
                        LIMIT ?
                        """,
                        (fts_q, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM episodes ORDER BY created_at DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                for r in rows:
                    results.append(
                        EpisodeRecord(
                            id=int(r["id"]),
                            repo=str(r["repo"]),
                            goal=str(r["goal"]),
                            files=json.loads(r["files_json"] or "[]"),
                            commands=json.loads(r["commands_json"] or "[]"),
                            outcome=str(r["outcome"]),
                            summary=str(r["summary"]),
                            duration_s=float(r["duration_s"]),
                            created_at=float(r["created_at"]),
                            scope=db.scope,
                        )
                    )
        results.sort(key=lambda e: e.created_at, reverse=True)
        return results[:limit]

    # ------------------------------------------------------------------
    # Tier 2: Error-to-Fix Reflex Cache
    # ------------------------------------------------------------------

    def record_error_reflex(
        self,
        error_output: str,
        *,
        command: str = "",
        fix_summary: str,
        fix_command: str = "",
        fix_files: list[str] | None = None,
        scope: str = "repo",
    ) -> ErrorReflex:
        sig = normalize_error_signature(error_output, command)
        now = time.time()
        sample = (error_output or "").strip()[-800:]
        cmd_pat = " ".join((command or "").strip().split()[:4])
        db = self._db(scope)
        with db._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM error_reflexes WHERE error_sig = ?", (sig,)
            ).fetchone()
            if existing:
                new_count = int(existing["verified_count"]) + 1
                conn.execute(
                    """
                    UPDATE error_reflexes
                    SET error_sample = ?, fix_summary = ?, fix_command = ?,
                        fix_files_json = ?, verified_count = ?, last_seen = ?
                    WHERE error_sig = ?
                    """,
                    (
                        sample,
                        fix_summary.strip(),
                        fix_command.strip() or existing["fix_command"],
                        json.dumps(fix_files or json.loads(existing["fix_files_json"] or "[]")),
                        new_count,
                        now,
                        sig,
                    ),
                )
                row_id = int(existing["id"])
                return ErrorReflex(
                    id=row_id,
                    error_sig=sig,
                    error_sample=sample,
                    command_pattern=cmd_pat or str(existing["command_pattern"]),
                    fix_summary=fix_summary.strip(),
                    fix_command=fix_command.strip() or str(existing["fix_command"]),
                    fix_files=fix_files or json.loads(existing["fix_files_json"] or "[]"),
                    verified_count=new_count,
                    last_seen=now,
                    scope=scope,
                )
            cur = conn.execute(
                """
                INSERT INTO error_reflexes
                    (error_sig, error_sample, command_pattern, fix_summary, fix_command, fix_files_json, verified_count, last_seen, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    sig,
                    sample,
                    cmd_pat,
                    fix_summary.strip(),
                    fix_command.strip(),
                    json.dumps(fix_files or []),
                    now,
                    now,
                ),
            )
            return ErrorReflex(
                id=int(cur.lastrowid or 0),
                error_sig=sig,
                error_sample=sample,
                command_pattern=cmd_pat,
                fix_summary=fix_summary.strip(),
                fix_command=fix_command.strip(),
                fix_files=fix_files or [],
                verified_count=1,
                last_seen=now,
                scope=scope,
            )

    def lookup_error_reflex(
        self,
        error_output: str,
        *,
        command: str = "",
        limit: int = 3,
    ) -> list[ErrorReflex]:
        sig = normalize_error_signature(error_output, command)
        found: list[ErrorReflex] = []
        seen_sigs: set[str] = set()

        # 1. Exact signature hit (repo first, then global)
        for db in (self._repo, self._global):
            with db._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM error_reflexes WHERE error_sig = ?", (sig,)
                ).fetchone()
                if row and row["error_sig"] not in seen_sigs:
                    seen_sigs.add(str(row["error_sig"]))
                    found.append(
                        ErrorReflex(
                            id=int(row["id"]),
                            error_sig=str(row["error_sig"]),
                            error_sample=str(row["error_sample"]),
                            command_pattern=str(row["command_pattern"]),
                            fix_summary=str(row["fix_summary"]),
                            fix_command=str(row["fix_command"]),
                            fix_files=json.loads(row["fix_files_json"] or "[]"),
                            verified_count=int(row["verified_count"]),
                            last_seen=float(row["last_seen"]),
                            scope=db.scope,
                        )
                    )

        # 2. FTS5 BM25 similarity fallback
        if len(found) < limit:
            fts_q = _fts_query(f"{command} {error_output[-500:]}")
            if fts_q:
                for db in (self._repo, self._global):
                    with db._connect() as conn:
                        rows = conn.execute(
                            """
                            SELECT r.* FROM error_reflexes r
                            JOIN error_reflexes_fts f ON r.id = f.rowid
                            WHERE error_reflexes_fts MATCH ?
                            ORDER BY bm25(error_reflexes_fts), r.verified_count DESC
                            LIMIT ?
                            """,
                            (fts_q, limit),
                        ).fetchall()
                        for row in rows:
                            if row["error_sig"] in seen_sigs:
                                continue
                            seen_sigs.add(str(row["error_sig"]))
                            found.append(
                                ErrorReflex(
                                    id=int(row["id"]),
                                    error_sig=str(row["error_sig"]),
                                    error_sample=str(row["error_sample"]),
                                    command_pattern=str(row["command_pattern"]),
                                    fix_summary=str(row["fix_summary"]),
                                    fix_command=str(row["fix_command"]),
                                    fix_files=json.loads(row["fix_files_json"] or "[]"),
                                    verified_count=int(row["verified_count"]),
                                    last_seen=float(row["last_seen"]),
                                    scope=db.scope,
                                )
                            )
                            if len(found) >= limit:
                                break
        return found[:limit]

    def list_reflexes(self, limit: int = 20) -> list[ErrorReflex]:
        out: list[ErrorReflex] = []
        for db in (self._repo, self._global):
            with db._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM error_reflexes ORDER BY verified_count DESC, last_seen DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                for row in rows:
                    out.append(
                        ErrorReflex(
                            id=int(row["id"]),
                            error_sig=str(row["error_sig"]),
                            error_sample=str(row["error_sample"]),
                            command_pattern=str(row["command_pattern"]),
                            fix_summary=str(row["fix_summary"]),
                            fix_command=str(row["fix_command"]),
                            fix_files=json.loads(row["fix_files_json"] or "[]"),
                            verified_count=int(row["verified_count"]),
                            last_seen=float(row["last_seen"]),
                            scope=db.scope,
                        )
                    )
        return out[:limit]

    # ------------------------------------------------------------------
    # Tier 3: Procedural Skills & Rules
    # ------------------------------------------------------------------

    def upsert_skill(
        self,
        title: str,
        rule_text: str,
        *,
        scope: str = "repo",
        confidence: float = 0.75,
        tags: str = "",
        source: str = "distilled",
    ) -> SkillRecord:
        now = time.time()
        clean_title = title.strip()[:120]
        clean_rule = rule_text.strip()[:800]
        conf = max(0.05, min(1.0, float(confidence)))
        db = self._db(scope)
        with db._connect() as conn:
            row = conn.execute(
                "SELECT * FROM skills WHERE title = ?", (clean_title,)
            ).fetchone()
            if row:
                new_conf = min(1.0, max(float(row["confidence"]), conf) + 0.05)
                new_hits = int(row["hit_count"]) + 1
                conn.execute(
                    """
                    UPDATE skills
                    SET rule_text = ?, tags = ?, confidence = ?, hit_count = ?,
                        source = ?, last_used = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        clean_rule,
                        tags or str(row["tags"]),
                        new_conf,
                        new_hits,
                        source,
                        now,
                        now,
                        int(row["id"]),
                    ),
                )
                return SkillRecord(
                    id=int(row["id"]),
                    scope=scope,
                    title=clean_title,
                    rule_text=clean_rule,
                    tags=tags or str(row["tags"]),
                    confidence=new_conf,
                    hit_count=new_hits,
                    miss_count=int(row["miss_count"]),
                    source=source,
                    last_used=now,
                    updated_at=now,
                )
            cur = conn.execute(
                """
                INSERT INTO skills (scope, title, rule_text, tags, confidence, hit_count, miss_count, source, last_used, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 1, 0, ?, ?, ?, ?)
                """,
                (scope, clean_title, clean_rule, tags, conf, source, now, now, now),
            )
            return SkillRecord(
                id=int(cur.lastrowid or 0),
                scope=scope,
                title=clean_title,
                rule_text=clean_rule,
                tags=tags,
                confidence=conf,
                hit_count=1,
                miss_count=0,
                source=source,
                last_used=now,
                updated_at=now,
            )

    def _effective_score(self, rec: SkillRecord, now: float) -> float:
        age_days = max(0.0, (now - rec.last_used) / 86400.0)
        decay = math.exp(-age_days / 45.0)
        hit_bonus = min(0.25, 0.04 * math.log1p(rec.hit_count))
        scope_bonus = 0.12 if rec.scope == "repo" else 0.0
        return rec.confidence * decay + hit_bonus + scope_bonus

    def recall_skills(
        self,
        query: str = "",
        *,
        token_budget: int = 600,
        limit: int = 12,
    ) -> list[SkillRecord]:
        now = time.time()
        candidates: list[SkillRecord] = []
        seen_titles: set[str] = set()
        fts_q = _fts_query(query)

        for db in (self._repo, self._global):
            with db._connect() as conn:
                if fts_q:
                    rows = conn.execute(
                        """
                        SELECT s.* FROM skills s
                        JOIN skills_fts f ON s.id = f.rowid
                        WHERE skills_fts MATCH ?
                        ORDER BY bm25(skills_fts), s.confidence DESC
                        LIMIT ?
                        """,
                        (fts_q, limit),
                    ).fetchall()
                else:
                    rows = []
                # Always also blend top high-confidence skills so universal rules stay active
                top_rows = conn.execute(
                    "SELECT * FROM skills WHERE confidence >= 0.45 ORDER BY confidence DESC, hit_count DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                for r in (*rows, *top_rows):
                    t = str(r["title"])
                    if t in seen_titles:
                        continue
                    seen_titles.add(t)
                    candidates.append(
                        SkillRecord(
                            id=int(r["id"]),
                            scope=db.scope,
                            title=t,
                            rule_text=str(r["rule_text"]),
                            tags=str(r["tags"]),
                            confidence=float(r["confidence"]),
                            hit_count=int(r["hit_count"]),
                            miss_count=int(r["miss_count"]),
                            source=str(r["source"]),
                            last_used=float(r["last_used"]),
                            updated_at=float(r["updated_at"]),
                        )
                    )

        candidates.sort(key=lambda s: self._effective_score(s, now), reverse=True)
        chosen: list[SkillRecord] = []
        used_tokens = 0
        for s in candidates:
            est_toks = max(8, (len(s.title) + len(s.rule_text) + 12) // 4)
            if used_tokens + est_toks > token_budget and chosen:
                break
            chosen.append(s)
            used_tokens += est_toks
            if len(chosen) >= limit:
                break
        return chosen

    def list_skills(self, scope: str | None = None, limit: int = 50) -> list[SkillRecord]:
        dbs = (
            [self._db(scope)]
            if scope in ("repo", "global")
            else [self._repo, self._global]
        )
        out: list[SkillRecord] = []
        for db in dbs:
            with db._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM skills ORDER BY confidence DESC, hit_count DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                for r in rows:
                    out.append(
                        SkillRecord(
                            id=int(r["id"]),
                            scope=db.scope,
                            title=str(r["title"]),
                            rule_text=str(r["rule_text"]),
                            tags=str(r["tags"]),
                            confidence=float(r["confidence"]),
                            hit_count=int(r["hit_count"]),
                            miss_count=int(r["miss_count"]),
                            source=str(r["source"]),
                            last_used=float(r["last_used"]),
                            updated_at=float(r["updated_at"]),
                        )
                    )
        return out[:limit]

    def record_skill_hit(self, skill_id: int, scope: str = "repo") -> None:
        now = time.time()
        with self._db(scope)._connect() as conn:
            conn.execute(
                "UPDATE skills SET hit_count = hit_count + 1, confidence = MIN(1.0, confidence + 0.03), last_used = ? WHERE id = ?",
                (now, skill_id),
            )

    def decay_unused_skills(self, half_life_days: float = 45.0, prune_below: float = 0.15) -> int:
        now = time.time()
        pruned = 0
        for db in (self._repo, self._global):
            with db._connect() as conn:
                rows = conn.execute("SELECT id, confidence, last_used FROM skills").fetchall()
                for r in rows:
                    age_days = max(0.0, (now - float(r["last_used"])) / 86400.0)
                    if age_days < 7.0:
                        continue
                    decayed = float(r["confidence"]) * math.exp(-age_days / half_life_days)
                    if decayed < prune_below:
                        conn.execute("DELETE FROM skills WHERE id = ?", (int(r["id"]),))
                        pruned += 1
                    else:
                        conn.execute(
                            "UPDATE skills SET confidence = ? WHERE id = ?",
                            (round(decayed, 4), int(r["id"])),
                        )
        return pruned

    def forget_skill(self, target: str) -> int:
        deleted = 0
        for db in (self._repo, self._global):
            with db._connect() as conn:
                if target.isdigit():
                    cur = conn.execute("DELETE FROM skills WHERE id = ?", (int(target),))
                else:
                    cur = conn.execute(
                        "DELETE FROM skills WHERE lower(title) = lower(?) OR lower(title) LIKE lower(?)",
                        (target, f"%{target}%"),
                    )
                deleted += cur.rowcount
        return deleted

    # ------------------------------------------------------------------
    # Verified RLVR Trajectories
    # ------------------------------------------------------------------

    def record_trajectory(
        self,
        *,
        prompt: str,
        messages: list[dict[str, Any]],
        tool_calls: list[dict[str, Any]] | None = None,
        verification_cmd: str = "",
        verification_passed: bool = False,
        reward: float = 0.0,
        model_id: str = "",
        scope: str = "repo",
    ) -> int:
        now = time.time()
        with self._db(scope)._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO trajectories
                    (repo, prompt, messages_json, tool_calls_json, verification_cmd, verification_passed, reward, model_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(self.repo_root),
                    prompt,
                    json.dumps(messages),
                    json.dumps(tool_calls or []),
                    verification_cmd,
                    1 if verification_passed else 0,
                    float(reward),
                    model_id,
                    now,
                ),
            )
            return int(cur.lastrowid or 0)

    def iter_trajectories(
        self,
        *,
        only_verified: bool = True,
        min_reward: float = 0.0,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for db in (self._repo, self._global):
            with db._connect() as conn:
                sql = "SELECT * FROM trajectories WHERE reward >= ?"
                params: list[Any] = [min_reward]
                if only_verified:
                    sql += " AND verification_passed = 1"
                sql += " ORDER BY created_at ASC"
                for r in conn.execute(sql, params).fetchall():
                    out.append(
                        {
                            "id": int(r["id"]),
                            "scope": db.scope,
                            "repo": str(r["repo"]),
                            "prompt": str(r["prompt"]),
                            "messages": json.loads(r["messages_json"] or "[]"),
                            "tool_calls": json.loads(r["tool_calls_json"] or "[]"),
                            "verification_cmd": str(r["verification_cmd"]),
                            "verification_passed": bool(r["verification_passed"]),
                            "reward": float(r["reward"]),
                            "model_id": str(r["model_id"]),
                            "created_at": float(r["created_at"]),
                        }
                    )
        return out

    # ------------------------------------------------------------------
    # Workspace Instructions & Immutable KV-Prefix Builder
    # ------------------------------------------------------------------

    def load_workspace_instructions(self, max_chars: int = 3200) -> WorkspaceInstructions:
        """Auto-load AGENTS.md, CLAUDE.md, .ese-agent/AGENTS.md, and .ese-agent/skills/*.md."""
        candidates = [
            self.repo_root / "AGENTS.md",
            self.repo_root / "CLAUDE.md",
            self.repo_root / ".ese-agent" / "AGENTS.md",
        ]
        skills_dir = self.repo_root / ".ese-agent" / "skills"
        if skills_dir.is_dir():
            candidates.extend(sorted(skills_dir.glob("*.md")))

        loaded_files: list[str] = []
        chunks: list[str] = []
        used = 0
        for path in candidates:
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace").strip()
            except Exception:
                continue
            if not text:
                continue
            rel = str(path.relative_to(self.repo_root))
            remaining = max_chars - used
            if remaining <= 80:
                break
            snippet = text[:remaining]
            chunks.append(f"### {rel}\n{snippet}")
            loaded_files.append(rel)
            used += len(snippet)
        return WorkspaceInstructions(files=loaded_files, content="\n\n".join(chunks))

    def build_immutable_memory_prefix(
        self,
        task_hint: str = "",
        *,
        skill_token_budget: int = 500,
        instruction_char_budget: int = 2400,
    ) -> str:
        """Assemble a deterministic, token-bounded memory block for the immutable system prefix."""
        sections: list[str] = []
        inst = self.load_workspace_instructions(max_chars=instruction_char_budget)
        if inst.content:
            sections.append("## Repository Instructions\n" + inst.content)

        skills = self.recall_skills(task_hint, token_budget=skill_token_budget, limit=10)
        if skills:
            lines = [
                f"- [{s.scope}] {s.title}: {s.rule_text}"
                for s in skills
            ]
            sections.append("## Learned Skills & Rules\n" + "\n".join(lines))

        return "\n\n".join(sections).strip()

    def clear_all(self, scope: str | None = None) -> int:
        """Delete learned skills, error reflexes, episodes, and trajectories for the requested scope(s)."""
        dbs = (
            [self._db(scope)]
            if scope in ("repo", "global")
            else [self._repo, self._global]
        )
        deleted = 0
        for db in dbs:
            with db._connect() as conn:
                for table in ("skills", "error_reflexes", "episodes", "trajectories"):
                    cur = conn.execute(f"DELETE FROM {table}")
                    deleted += int(cur.rowcount or 0)
        return deleted

    def stats(self) -> dict[str, Any]:
        counts = {
            "repo_skills": 0,
            "global_skills": 0,
            "reflexes": 0,
            "episodes": 0,
            "trajectories": 0,
            "verified_trajectories": 0,
            "instruction_files": self.load_workspace_instructions().files,
        }
        for key_prefix, db in (("repo", self._repo), ("global", self._global)):
            with db._connect() as conn:
                counts[f"{key_prefix}_skills"] = int(
                    conn.execute("SELECT COUNT(*) FROM skills").fetchone()[0]
                )
                counts["reflexes"] += int(
                    conn.execute("SELECT COUNT(*) FROM error_reflexes").fetchone()[0]
                )
                counts["episodes"] += int(
                    conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
                )
                counts["trajectories"] += int(
                    conn.execute("SELECT COUNT(*) FROM trajectories").fetchone()[0]
                )
                counts["verified_trajectories"] += int(
                    conn.execute(
                        "SELECT COUNT(*) FROM trajectories WHERE verification_passed = 1"
                    ).fetchone()[0]
                )
        counts["total_skills"] = counts["repo_skills"] + counts["global_skills"]
        return counts
