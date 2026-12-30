"""Unit tests for ESE Native GDN-Only Continual Learning Cartridge client & CLI."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from ese_agent.cli import _build_cartridge_parser
from ese_agent.ese.cartridge import (
    GDNCartridgeManager,
    chunk_documents,
    collect_ingestion_documents,
    normalize_cartridge_filename,
)


class _FakeCartridgeClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.slot_cart: str = ""
        self.slot_tokens: int = 0
        self.slot_npast: int = 0

    async def slots(self) -> list[dict[str, Any]]:
        return [
            {
                "id": 0,
                "state": 0,
                "n_past": self.slot_npast,
                "gdn_cartridge": self.slot_cart,
                "gdn_cartridge_tokens": self.slot_tokens,
                "gdn_cartridge_bytes": 31_457_680 if self.slot_cart else 0,
            }
        ]

    async def clear_gdn_cartridge(self, slot_id: int) -> dict[str, Any]:
        self.calls.append(("clear", slot_id))
        self.slot_cart = ""
        self.slot_tokens = 0
        self.slot_npast = 0
        return {"ok": True, "id_slot": slot_id, "cleared": True, "n_past": 0}

    async def prefill_slot(
        self, prompt: str, *, slot_id: int = 0, cache_prompt: bool = True
    ) -> dict[str, Any]:
        self.calls.append(("prefill", (slot_id, len(prompt), cache_prompt)))
        self.slot_npast = max(1, len(prompt) // 4)
        return {"ok": True, "tokens_evaluated": self.slot_npast}

    async def save_gdn_cartridge(self, slot_id: int, filename: str) -> dict[str, Any]:
        self.calls.append(("save", (slot_id, filename)))
        total = self.slot_tokens + self.slot_npast
        return {
            "ok": True,
            "id_slot": slot_id,
            "filename": filename,
            "n_tokens_ingested": total,
            "n_written": 31_457_680,
        }

    async def restore_gdn_cartridge(self, slot_id: int, filename: str) -> dict[str, Any]:
        self.calls.append(("restore", (slot_id, filename)))
        self.slot_cart = filename
        self.slot_tokens += self.slot_npast
        self.slot_npast = 0
        return {
            "ok": True,
            "id_slot": slot_id,
            "filename": filename,
            "n_past": 0,
            "n_tokens_ingested": self.slot_tokens,
            "n_read": 31_457_680,
        }


def test_normalize_cartridge_filename() -> None:
    assert normalize_cartridge_filename("repo_mem") == "repo_mem.gdn"
    assert normalize_cartridge_filename("/tmp/nested/repo_mem.gdn") == "repo_mem.gdn"
    with pytest.raises(ValueError):
        normalize_cartridge_filename("   ")


def test_collect_and_chunk_skips_binaries_and_git(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("ignored", encoding="utf-8")
    (tmp_path / "weights.gguf").write_bytes(b"\x00\x01\x02\x03")
    (tmp_path / "raw.dat").write_bytes(b"hello\x00world")
    (tmp_path / "a.py").write_text("def alpha():\n    return 42\n" * 60, encoding="utf-8")
    sub = tmp_path / "pkg"
    sub.mkdir()
    (sub / "b.rs").write_text("pub fn beta() -> u32 { 7 }\n" * 60, encoding="utf-8")

    docs = collect_ingestion_documents([tmp_path])
    assert [d.rel_path for d in docs] == ["a.py", "pkg/b.rs"]

    chunks = chunk_documents(docs, max_chunk_chars=1200)
    assert len(chunks) >= 2
    assert any("### FILE: a.py" in c for c in chunks)
    assert any("### FILE: pkg/b.rs" in c for c in chunks)


def test_multichunk_ingest_chains_gdn_and_resets_kv(tmp_path: Path) -> None:
    (tmp_path / "doc1.py").write_text("x = 1\n" * 400, encoding="utf-8")
    (tmp_path / "doc2.py").write_text("y = 2\n" * 400, encoding="utf-8")

    fake = _FakeCartridgeClient()
    mgr = GDNCartridgeManager(fake)  # type: ignore[arg-type]
    res = asyncio.run(
        mgr.ingest_files([tmp_path], "my_repo", slot_id=0, max_chunk_chars=1500)
    )
    assert res.ok is True
    assert res.filename == "my_repo.gdn"
    assert res.files_ingested == 2
    assert res.chunks_processed >= 2
    assert res.bytes_written == 31_457_680
    assert res.mounted is True
    # Must clear first, then alternate prefill -> save -> restore per chunk so KV stays bounded!
    assert fake.calls[0] == ("clear", 0)
    assert fake.calls[-1] == ("restore", (0, "my_repo.gdn"))
    assert fake.slot_npast == 0
    assert fake.slot_cart == "my_repo.gdn"
    assert fake.slot_tokens == res.n_tokens_ingested

    status = asyncio.run(mgr.status())
    assert status[0]["gdn_cartridge"] == "my_repo.gdn"
    assert status[0]["n_past"] == 0


def test_cartridge_cli_parser_actions() -> None:
    p = _build_cartridge_parser()
    a1 = p.parse_args(["ingest", "src/", "-o", "codebase", "--slot", "1", "--chunk-chars", "16000"])
    assert a1.action == "ingest"
    assert a1.output == "codebase"
    assert a1.slot == 1
    assert a1.chunk_chars == 16000

    a2 = p.parse_args(["load", "codebase.gdn", "--json"])
    assert a2.action == "load"
    assert a2.filename == "codebase.gdn"
    assert a2.json is True

    a3 = p.parse_args(["status"])
    assert a3.action == "status"

    a4 = p.parse_args([
        "ingest-lora",
        "src/",
        "-m",
        "model.gguf",
        "-o",
        "repo.lora.gguf",
        "--rank",
        "6",
        "--kl-weight",
        "1.5",
        "--handoff",
    ])
    assert a4.action == "ingest-lora"
    assert a4.model == "model.gguf"
    assert a4.output == "repo.lora.gguf"
    assert a4.rank == 6
    assert a4.kl_weight == 1.5
    assert a4.handoff is True
