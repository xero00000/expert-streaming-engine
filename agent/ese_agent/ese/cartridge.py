"""ESE Native GDN-Only Continual Learning Cartridge manager.

Provides single-pass O(1) constant-size (~30 MiB BF16 on Qwen4-35B) recurrent
state ingestion, saving, mounting at n_past=0 (0 KV cache bytes used), and
ejection via `llama-server` `/slots/{id}?action=save-gdn|restore-gdn|clear-gdn`.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from ese_agent.ese.client import ESEClient

SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".venv",
        "venv",
        "node_modules",
        "build",
        "dist",
        "target",
    }
)

BINARY_SUFFIXES = frozenset(
    {
        ".gguf",
        ".gdn",
        ".bin",
        ".pt",
        ".pth",
        ".safetensors",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".o",
        ".a",
        ".pyc",
        ".whl",
        ".zip",
        ".tar",
        ".gz",
        ".xz",
        ".zst",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".pdf",
        ".mp4",
        ".mp3",
        ".wav",
        ".ico",
    }
)


@dataclass
class IngestDocument:
    rel_path: str
    content: str


@dataclass
class CartridgeIngestResult:
    ok: bool
    filename: str
    slot_id: int
    files_ingested: int
    chunks_processed: int
    chars_ingested: int
    n_tokens_ingested: int
    bytes_written: int
    mounted: bool
    elapsed_ms: float
    error: str = ""
    file_paths: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "filename": self.filename,
            "slot_id": self.slot_id,
            "files_ingested": self.files_ingested,
            "chunks_processed": self.chunks_processed,
            "chars_ingested": self.chars_ingested,
            "n_tokens_ingested": self.n_tokens_ingested,
            "bytes_written": self.bytes_written,
            "mounted": self.mounted,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "error": self.error,
            "file_paths": list(self.file_paths),
        }


def _looks_binary(raw: bytes) -> bool:
    if not raw:
        return False
    sample = raw[:4096]
    if b"\x00" in sample:
        return True
    try:
        sample.decode("utf-8")
        return False
    except UnicodeDecodeError:
        return True


def collect_ingestion_documents(
    paths: Sequence[str | os.PathLike[str]],
    *,
    max_file_bytes: int = 256_000,
    max_total_chars: int = 2_000_000,
) -> list[IngestDocument]:
    """Collect UTF-8 text/source documents from files or directories in deterministic order."""
    docs: list[IngestDocument] = []
    seen_real: set[Path] = set()
    total_chars = 0

    def _add_file(fp: Path, base: Path) -> None:
        nonlocal total_chars
        if total_chars >= max_total_chars:
            return
        if fp.suffix.lower() in BINARY_SUFFIXES:
            return
        try:
            real = fp.resolve()
        except OSError:
            return
        if real in seen_real or not real.is_file():
            return
        try:
            if real.stat().st_size > max_file_bytes:
                return
            raw = real.read_bytes()
        except OSError:
            return
        if not raw or _looks_binary(raw):
            return
        text = raw.decode("utf-8", errors="replace")
        remaining = max_total_chars - total_chars
        if len(text) > remaining:
            text = text[:remaining]
        if not text.strip():
            return
        try:
            rel = str(fp.resolve().relative_to(base.resolve())).replace("\\", "/")
        except ValueError:
            rel = fp.name
        seen_real.add(real)
        docs.append(IngestDocument(rel_path=rel, content=text))
        total_chars += len(text)

    for raw_p in paths:
        p = Path(raw_p)
        if not p.exists():
            raise FileNotFoundError(f"Path not found: {p}")
        if p.is_file():
            _add_file(p, p.parent)
            continue
        for root, dirs, files in os.walk(p):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIR_NAMES and not d.startswith("."))
            for name in sorted(files):
                if name.startswith("."):
                    continue
                _add_file(Path(root) / name, p)
                if total_chars >= max_total_chars:
                    break
            if total_chars >= max_total_chars:
                break

    return docs


def chunk_documents(
    docs: Iterable[IngestDocument],
    *,
    max_chunk_chars: int = 24_000,
) -> list[str]:
    """Format documents and split into KV-friendly chunks for single-pass GDN streaming."""
    if max_chunk_chars < 1024:
        max_chunk_chars = 1024
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    def _flush() -> None:
        nonlocal current_parts, current_len
        if current_parts:
            chunks.append("\n".join(current_parts))
            current_parts = []
            current_len = 0

    for doc in docs:
        header = f"### FILE: {doc.rel_path}\n"
        body = doc.content.rstrip() + "\n"
        full = header + body
        if len(full) <= max_chunk_chars:
            if current_len + len(full) + 1 > max_chunk_chars and current_parts:
                _flush()
            current_parts.append(full)
            current_len += len(full) + 1
            continue

        _flush()
        step = max_chunk_chars - len(header) - 32
        if step < 512:
            step = 512
        part_idx = 0
        for start in range(0, len(body), step):
            part_idx += 1
            seg = body[start : start + step]
            chunks.append(f"### FILE: {doc.rel_path} (part {part_idx})\n{seg}")

    _flush()
    return chunks


def normalize_cartridge_filename(name: str) -> str:
    clean = Path(name).name.strip()
    if not clean:
        raise ValueError("Cartridge filename cannot be empty")
    if not clean.endswith(".gdn"):
        clean += ".gdn"
    return clean


class GDNCartridgeManager:
    """High-level orchestration for native BF16 GDN cartridges on `llama-server`."""

    def __init__(self, client: ESEClient) -> None:
        self.client = client

    async def status(self) -> list[dict[str, Any]]:
        slots = await self.client.slots()
        out: list[dict[str, Any]] = []
        for s in slots:
            out.append(
                {
                    "id": s.get("id", 0),
                    "state": s.get("state", 0),
                    "n_past": s.get("n_past", 0),
                    "gdn_cartridge": s.get("gdn_cartridge", ""),
                    "gdn_cartridge_tokens": s.get("gdn_cartridge_tokens", 0),
                    "gdn_cartridge_bytes": s.get("gdn_cartridge_bytes", 0),
                }
            )
        return out

    async def save(self, filename: str, *, slot_id: int = 0) -> dict[str, Any]:
        fname = normalize_cartridge_filename(filename)
        return await self.client.save_gdn_cartridge(slot_id, fname)

    async def load(self, filename: str, *, slot_id: int = 0) -> dict[str, Any]:
        fname = normalize_cartridge_filename(filename)
        return await self.client.restore_gdn_cartridge(slot_id, fname)

    async def clear(self, *, slot_id: int = 0) -> dict[str, Any]:
        return await self.client.clear_gdn_cartridge(slot_id)

    async def ingest_files(
        self,
        paths: Sequence[str | os.PathLike[str]],
        filename: str,
        *,
        slot_id: int = 0,
        append: bool = False,
        mount: bool = True,
        max_chunk_chars: int = 24_000,
        max_file_bytes: int = 256_000,
        max_total_chars: int = 2_000_000,
    ) -> CartridgeIngestResult:
        """Stream files/directories in 1 pass into recurrent GDN state, save BF16 `.gdn`, and wipe KV to n_past=0."""
        t0 = time.perf_counter()
        fname = normalize_cartridge_filename(filename)
        docs = collect_ingestion_documents(
            paths,
            max_file_bytes=max_file_bytes,
            max_total_chars=max_total_chars,
        )
        if not docs:
            return CartridgeIngestResult(
                ok=False,
                filename=fname,
                slot_id=slot_id,
                files_ingested=0,
                chunks_processed=0,
                chars_ingested=0,
                n_tokens_ingested=0,
                bytes_written=0,
                mounted=False,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                error="No readable UTF-8 source/text files found in input paths.",
            )

        chunks = chunk_documents(docs, max_chunk_chars=max_chunk_chars)
        chars_total = sum(len(d.content) for d in docs)

        if not append:
            clr = await self.client.clear_gdn_cartridge(slot_id)
            if not clr.get("ok"):
                return CartridgeIngestResult(
                    ok=False,
                    filename=fname,
                    slot_id=slot_id,
                    files_ingested=len(docs),
                    chunks_processed=0,
                    chars_ingested=chars_total,
                    n_tokens_ingested=0,
                    bytes_written=0,
                    mounted=False,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    error=f"Failed to clear slot {slot_id}: {clr.get('error', 'unknown error')}",
                )

        last_save: dict[str, Any] = {}
        for idx, chunk in enumerate(chunks):
            pref = await self.client.prefill_slot(chunk, slot_id=slot_id, cache_prompt=True)
            if not pref.get("ok"):
                return CartridgeIngestResult(
                    ok=False,
                    filename=fname,
                    slot_id=slot_id,
                    files_ingested=len(docs),
                    chunks_processed=idx,
                    chars_ingested=chars_total,
                    n_tokens_ingested=0,
                    bytes_written=0,
                    mounted=False,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    error=f"Prefill failed on chunk {idx + 1}/{len(chunks)}: {pref.get('error', 'unknown error')}",
                )
            # Save the updated GDN state after every chunk; for multi-chunk streams,
            # re-mounting wipes full-attention KV back to n_past=0 while carrying the
            # accumulated O(1) recurrent state into the next chunk!
            last_save = await self.client.save_gdn_cartridge(slot_id, fname)
            if not last_save.get("ok"):
                return CartridgeIngestResult(
                    ok=False,
                    filename=fname,
                    slot_id=slot_id,
                    files_ingested=len(docs),
                    chunks_processed=idx + 1,
                    chars_ingested=chars_total,
                    n_tokens_ingested=0,
                    bytes_written=0,
                    mounted=False,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    error=f"Save failed on chunk {idx + 1}/{len(chunks)}: {last_save.get('error', 'unknown error')}",
                )
            if idx + 1 < len(chunks) or mount:
                rest = await self.client.restore_gdn_cartridge(slot_id, fname)
                if not rest.get("ok"):
                    return CartridgeIngestResult(
                        ok=False,
                        filename=fname,
                        slot_id=slot_id,
                        files_ingested=len(docs),
                        chunks_processed=idx + 1,
                        chars_ingested=chars_total,
                        n_tokens_ingested=int(last_save.get("n_tokens_ingested", 0)),
                        bytes_written=int(last_save.get("n_written", 0)),
                        mounted=False,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        error=f"Mount failed after chunk {idx + 1}/{len(chunks)}: {rest.get('error', 'unknown error')}",
                    )

        return CartridgeIngestResult(
            ok=True,
            filename=fname,
            slot_id=slot_id,
            files_ingested=len(docs),
            chunks_processed=len(chunks),
            chars_ingested=chars_total,
            n_tokens_ingested=int(last_save.get("n_tokens_ingested", 0)),
            bytes_written=int(last_save.get("n_written", 0)),
            mounted=mount,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            file_paths=[d.rel_path for d in docs],
        )
