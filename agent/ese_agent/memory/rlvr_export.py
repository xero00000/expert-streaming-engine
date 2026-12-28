"""Secret-redacted RLVR / LoRA / MOPD trajectory JSONL exporter."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ese_agent.memory.store import MemoryStore


_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z0-9 ]*PRIVATE KEY-----")),
    ("OPENAI_KEY", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b")),
    ("ANTHROPIC_KEY", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{24,}\b")),
    ("HF_TOKEN", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("BEARER_TOKEN", re.compile(r"(?i)(Authorization\s*:\s*Bearer\s+)[A-Za-z0-9._~+/=-]{16,}")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("SECRET_ASSIGN", re.compile(r"(?i)\b((?:api_key|secret_key|access_token|password|passwd|db_password|client_secret)\s*[:=]\s*['\"]?)([^'\"\s,;]{8,})(['\"]?)")),
]


def redact_secrets(text: str) -> tuple[str, int]:
    """Redact credentials, tokens, and private keys from text; returns `(cleaned, count)`."""
    if not text:
        return text, 0
    total = 0
    cleaned = text
    for label, pat in _SECRET_PATTERNS:
        if label == "BEARER_TOKEN":
            cleaned, n = pat.subn(r"\1[REDACTED:BEARER_TOKEN]", cleaned)
        elif label == "SECRET_ASSIGN":
            cleaned, n = pat.subn(r"\1[REDACTED:SECRET]\3", cleaned)
        else:
            cleaned, n = pat.subn(f"[REDACTED:{label}]", cleaned)
        total += n
    return cleaned, total


def _redact_obj(obj: Any) -> tuple[Any, int]:
    if isinstance(obj, str):
        return redact_secrets(obj)
    if isinstance(obj, list):
        total = 0
        out = []
        for item in obj:
            c, n = _redact_obj(item)
            out.append(c)
            total += n
        return out, total
    if isinstance(obj, dict):
        total = 0
        out_d: dict[str, Any] = {}
        for k, v in obj.items():
            c, n = _redact_obj(v)
            out_d[k] = c
            total += n
        return out_d, total
    return obj, 0


def export_rlvr_jsonl(
    store: MemoryStore,
    output_path: Path | str,
    *,
    only_verified: bool = True,
    min_reward: float = 0.5,
) -> dict[str, Any]:
    """Export secret-redacted verified agent trajectories to JSONL for ESE LoRA / RLVR training."""
    dest = Path(output_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = store.iter_trajectories(only_verified=only_verified, min_reward=min_reward)

    exported = 0
    redactions = 0
    with dest.open("w", encoding="utf-8") as fh:
        for row in rows:
            record = {
                "messages": row["messages"],
                "metadata": {
                    "prompt": row["prompt"],
                    "verification_cmd": row["verification_cmd"],
                    "verification_passed": row["verification_passed"],
                    "reward": row["reward"],
                    "model_id": row["model_id"],
                    "tool_call_count": len(row["tool_calls"]),
                    "created_at": row["created_at"],
                },
            }
            clean_rec, n_red = _redact_obj(record)
            redactions += n_red
            fh.write(json.dumps(clean_rec, ensure_ascii=False) + "\n")
            exported += 1

    return {
        "output_path": str(dest),
        "exported_count": exported,
        "redactions_applied": redactions,
    }
