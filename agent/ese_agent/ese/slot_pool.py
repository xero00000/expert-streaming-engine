"""Explicit ESE `id_slot` allocator and KV-prefix pinner.

Prevents the main agent and concurrent swarm workers from thrashing each
other's KV cache by assigning deterministic, sticky `id_slot` bindings per
owner whenever multiple ESE slots (`-np N`) are available. When only 1 slot
exists, requests serialize cleanly while preserving prefix affinity tracking.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator


def hash_prefix(text: str) -> str:
    """Stable short digest for an immutable system/memory KV prefix."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


@dataclass
class SlotAllocation:
    slot_id: int
    owner: str
    prefix_hash: str = ""
    pinned: bool = False
    in_use: bool = False
    acquired_at: float = 0.0
    hits: int = 0


class SlotPool:
    """Async ESE slot allocator with sticky KV-prefix affinity."""

    def __init__(self, total_slots: int = 1) -> None:
        self._total_slots = max(1, int(total_slots))
        self._slots: dict[int, SlotAllocation] = {
            i: SlotAllocation(slot_id=i, owner="") for i in range(self._total_slots)
        }
        self._owner_to_slot: dict[str, int] = {}
        self._rr_cursor: int = 0
        self._lock = asyncio.Lock()
        self._cond = asyncio.Condition(self._lock)

    @property
    def total_slots(self) -> int:
        return self._total_slots

    def sync_total_slots(self, count: int) -> None:
        """Expand or update slot pool size from live `/slots` or `/props` discovery."""
        n = max(1, int(count))
        if n == self._total_slots:
            return
        self._total_slots = n
        for i in range(n):
            if i not in self._slots:
                self._slots[i] = SlotAllocation(slot_id=i, owner="")
        # Remove out-of-range unpinned slots if server shrunk
        for sid in list(self._slots.keys()):
            if sid >= n:
                alloc = self._slots.pop(sid)
                if alloc.owner and self._owner_to_slot.get(alloc.owner) == sid:
                    self._owner_to_slot.pop(alloc.owner, None)

    def pin_sync(self, owner: str, prefix_hash: str = "") -> int:
        """Deterministically assign a sticky slot to `owner` (non-blocking)."""
        if owner in self._owner_to_slot:
            sid = self._owner_to_slot[owner]
            alloc = self._slots[sid]
            if prefix_hash:
                alloc.prefix_hash = prefix_hash
            alloc.pinned = True
            return sid

        # 1. Prefer an empty unpinned slot
        for sid in range(self._total_slots):
            alloc = self._slots[sid]
            if not alloc.owner and not alloc.pinned:
                alloc.owner = owner
                alloc.prefix_hash = prefix_hash
                alloc.pinned = True
                alloc.acquired_at = time.monotonic()
                self._owner_to_slot[owner] = sid
                return sid

        # 2. Prefer a slot with matching prefix hash if not currently busy
        if prefix_hash:
            for sid in range(self._total_slots):
                alloc = self._slots[sid]
                if alloc.prefix_hash == prefix_hash and not alloc.in_use:
                    self._owner_to_slot[owner] = sid
                    return sid

        # 3. Oversubscribed: pick least-recently-used slot (or round-robin hash)
        sid = len(self._owner_to_slot) % self._total_slots
        self._owner_to_slot[owner] = sid
        return sid

    async def pin(self, owner: str, prefix_hash: str = "") -> int:
        async with self._lock:
            return self.pin_sync(owner, prefix_hash=prefix_hash)

    def slot_for(self, owner: str) -> int | None:
        return self._owner_to_slot.get(owner)

    async def release_owner(self, owner: str) -> None:
        async with self._cond:
            sid = self._owner_to_slot.pop(owner, None)
            if sid is not None and sid in self._slots:
                alloc = self._slots[sid]
                if alloc.owner == owner:
                    alloc.owner = ""
                    alloc.pinned = False
                    alloc.in_use = False
            self._cond.notify_all()

    @asynccontextmanager
    async def acquire(
        self,
        owner: str,
        *,
        prefix_hash: str = "",
        pin: bool = False,
        allow_auto_overflow: bool = False,
        timeout: float | None = None,
    ) -> AsyncIterator[int]:
        """Acquire a concrete ESE `id_slot` for the duration of an inference request.

        If `allow_auto_overflow=True` and all slots are currently busy, yields `-1`
        so llama-server schedules onto the next free slot dynamically (ideal for
        high-fan-out thought collapse). Otherwise waits cleanly until a slot frees.
        """
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        chosen_slot: int = -1

        async with self._cond:
            while True:
                # 1. Check owner's pinned slot first
                pinned_sid = self._owner_to_slot.get(owner)
                if pinned_sid is not None and pinned_sid in self._slots:
                    alloc = self._slots[pinned_sid]
                    if not alloc.in_use:
                        alloc.in_use = True
                        if prefix_hash:
                            if alloc.prefix_hash == prefix_hash:
                                alloc.hits += 1
                            alloc.prefix_hash = prefix_hash
                        alloc.acquired_at = time.monotonic()
                        chosen_slot = pinned_sid
                        break

                # 2. Check for any idle unpinned slot (preferring prefix match)
                candidate_sid: int | None = None
                if prefix_hash:
                    for sid in range(self._total_slots):
                        a = self._slots[sid]
                        if not a.in_use and not a.pinned and a.prefix_hash == prefix_hash:
                            candidate_sid = sid
                            break
                if candidate_sid is None:
                    for offset in range(self._total_slots):
                        sid = (self._rr_cursor + offset) % self._total_slots
                        a = self._slots[sid]
                        if not a.in_use and not a.pinned:
                            candidate_sid = sid
                            self._rr_cursor = (sid + 1) % self._total_slots
                            break
                # 3. If still none, allow reusing an idle pinned slot of another owner if oversubscribed
                if candidate_sid is None and pinned_sid is None:
                    for sid in range(self._total_slots):
                        a = self._slots[sid]
                        if not a.in_use:
                            candidate_sid = sid
                            break

                if candidate_sid is not None:
                    alloc = self._slots[candidate_sid]
                    alloc.in_use = True
                    if not alloc.pinned or pin:
                        alloc.owner = owner
                        if pin:
                            alloc.pinned = True
                            self._owner_to_slot[owner] = candidate_sid
                    if prefix_hash:
                        if alloc.prefix_hash == prefix_hash:
                            alloc.hits += 1
                        alloc.prefix_hash = prefix_hash
                    alloc.acquired_at = time.monotonic()
                    chosen_slot = candidate_sid
                    break

                if allow_auto_overflow:
                    chosen_slot = -1
                    break

                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        chosen_slot = -1
                        break
                    try:
                        await asyncio.wait_for(self._cond.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        chosen_slot = -1
                        break
                else:
                    await self._cond.wait()

        try:
            yield chosen_slot
        finally:
            if chosen_slot >= 0:
                async with self._cond:
                    if chosen_slot in self._slots:
                        self._slots[chosen_slot].in_use = False
                    self._cond.notify_all()

    def status(self) -> list[dict[str, object]]:
        """Snapshot of all managed ESE slots."""
        out: list[dict[str, object]] = []
        for sid in sorted(self._slots):
            a = self._slots[sid]
            out.append(
                {
                    "slot_id": a.slot_id,
                    "owner": a.owner or "-",
                    "pinned": a.pinned,
                    "in_use": a.in_use,
                    "prefix_hash": a.prefix_hash,
                    "kv_hits": a.hits,
                }
            )
        return out
