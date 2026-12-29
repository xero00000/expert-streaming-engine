"""Safe local-teacher GPU handoff: save KV/SSM state, unload weights to 0 MiB VRAM, run GPU jobs, and resume.

Supports three runtime backends transparently:
1. **ESE Model Router** (`/_router/hibernate` + `/_router/wake`): keeps the HTTP router alive at
   0 MiB VRAM while saving active slot KV/SSM caches, stopping `llama-server`, blocking stray
   requests during training, and restoring exact weights + KV/SSM caches on wake.
2. **Managed subprocess server** (started by `/ese launch` or `auto_launch_ese_server`): saves
   active slots via `POST /slots/{id}?action=save`, terminates the child `llama-server` process
   tree, verifies VRAM release, runs the GPU job, relaunches the exact server command, and
   restores the saved slot KV/SSM caches via `POST /slots/{id}?action=restore`.
3. **Custom lifecycle hooks** (`ESE_STOP_SERVER_CMD` + `ESE_START_SERVER_CMD` or config): uses
   `POST /slots/{id}?action=save` / `restore` paired with user-provided stop/start shell commands.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from ese_agent.config import AgentConfig
from ese_agent.core.session import SessionRecord, SessionStore
from ese_agent.ese.client import ESEClient, auto_launch_ese_server
from ese_agent.tools.shell import terminate_process_tree


_SAFE_SNAPSHOT_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def sanitize_snapshot_name(raw: str) -> str:
    cleaned = _SAFE_SNAPSHOT_RE.sub("_", (raw or "").strip()).strip("._-")
    if not cleaned:
        cleaned = f"teacher_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    return cleaned[:72]


@dataclass
class GPUDeviceVram:
    index: int
    name: str
    used_mib: int
    total_mib: int


def query_gpu_vram() -> list[GPUDeviceVram]:
    """Query per-GPU VRAM usage via `nvidia-smi` (returns [] if unavailable)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3.0,
            text=True,
        )
    except Exception:
        return []
    devices: list[GPUDeviceVram] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            devices.append(
                GPUDeviceVram(
                    index=int(parts[0]),
                    name=parts[1],
                    used_mib=int(float(parts[2])),
                    total_mib=int(float(parts[3])),
                )
            )
        except ValueError:
            continue
    return devices


def format_vram_summary(devices: list[GPUDeviceVram]) -> str:
    if not devices:
        return "unavailable (no nvidia-smi)"
    total_used = sum(d.used_mib for d in devices)
    total_cap = sum(d.total_mib for d in devices)
    per = ", ".join(f"GPU{d.index}:{d.used_mib}/{d.total_mib}MiB" for d in devices)
    return f"{total_used}/{total_cap} MiB ({per})"


async def wait_for_vram_release(
    before_used_mib: int,
    *,
    timeout_s: float = 20.0,
    min_drop_mib: int = 256,
) -> tuple[bool, list[GPUDeviceVram]]:
    """Wait until GPU VRAM drops after stopping the local inference server."""
    if before_used_mib <= 0:
        return True, query_gpu_vram()
    deadline = time.monotonic() + max(1.0, timeout_s)
    latest = query_gpu_vram()
    while time.monotonic() < deadline:
        latest = query_gpu_vram()
        if not latest:
            return True, []
        cur_used = sum(d.used_mib for d in latest)
        # Consider released if total VRAM dropped substantially or is near desktop-idle floor.
        if (before_used_mib - cur_used) >= min_drop_mib or cur_used <= 2048:
            return True, latest
        await asyncio.sleep(0.5)
    return False, latest


@dataclass
class ManagedServerSpec:
    """Metadata needed to stop and relaunch a locally spawned `llama-server`."""

    proc: subprocess.Popen[Any] | None
    model_path: str
    host: str = "127.0.0.1"
    port: int = 8080
    slots: int = 4
    context: int | None = None
    slot_save_dir: str = ""
    repo_root: str = ""


@dataclass
class HibernateManifest:
    """Persistent crash-safe checkpoint for a hibernated local teacher session."""

    snapshot_id: str
    backend: str  # "router" | "managed" | "hooks"
    status: str = "hibernated"  # "hibernated" | "running_job" | "waking" | "awake" | "failed"
    endpoint: str = ""
    workspace_root: str = ""
    session_id: str = ""
    model_id: str = ""
    model_path: str = ""
    router_model_slot: str = ""
    saved_slots: list[dict[str, Any]] = field(default_factory=list)
    managed_spec: dict[str, Any] = field(default_factory=dict)
    vram_before_mib: int = 0
    vram_hibernated_mib: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    job_command: str = ""
    job_log_path: str = ""
    job_exit_code: int | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HibernateManifest":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


@dataclass
class GPUHandoffResult:
    ok: bool
    snapshot_id: str
    backend: str
    hibernated: bool
    woke: bool
    kv_saved_slots: list[dict[str, Any]] = field(default_factory=list)
    kv_restored_slots: list[dict[str, Any]] = field(default_factory=list)
    job_exit_code: int | None = None
    job_wall_s: float = 0.0
    job_log_path: str = ""
    job_output_tail: str = ""
    summary_file_contents: dict[str, str] = field(default_factory=dict)
    vram_before: str = ""
    vram_hibernated: str = ""
    vram_after: str = ""
    error: str = ""
    warnings: list[str] = field(default_factory=list)

    def format_for_teacher(self) -> str:
        """Render a crisp, high-signal report so the woken local model can continue seamlessly."""
        lines: list[str] = []
        status = "SUCCESS" if self.ok else "FAILED"
        lines.append(f"=== ESE GPU HANDOFF {status} (snapshot={self.snapshot_id}, backend={self.backend}) ===")
        if self.kv_saved_slots:
            saved_desc = ", ".join(
                f"slot {s.get('id_slot')} ({s.get('n_saved', '?')} tokens -> {s.get('filename', '?')})"
                for s in self.kv_saved_slots
            )
            lines.append(f"KV/SSM saved: {saved_desc}")
        if self.kv_restored_slots:
            restored_desc = ", ".join(
                f"slot {s.get('id_slot')} ({s.get('n_restored', '?')} tokens)"
                for s in self.kv_restored_slots
            )
            lines.append(f"KV/SSM restored: {restored_desc}")
        elif self.woke:
            lines.append("KV/SSM restored: none (woke cleanly from conversation transcript)")
        if self.vram_before or self.vram_hibernated or self.vram_after:
            lines.append(
                f"GPU VRAM: before={self.vram_before or 'n/a'} | "
                f"hibernated={self.vram_hibernated or 'n/a'} | "
                f"after={self.vram_after or 'n/a'}"
            )
        if self.job_exit_code is not None:
            lines.append(f"Job exit_code={self.job_exit_code} wall={self.job_wall_s:.1f}s")
        if self.job_log_path:
            lines.append(f"Full job log: {self.job_log_path}")
        if self.warnings:
            for w in self.warnings:
                lines.append(f"Warning: {w}")
        if self.error:
            lines.append(f"Error: {self.error}")
        if self.summary_file_contents:
            lines.append("\n--- Requested Summary Files ---")
            for fname, body in self.summary_file_contents.items():
                lines.append(f"\n[{fname}]\n{body}")
        if self.job_output_tail:
            lines.append("\n--- Job Output (tail) ---")
            lines.append(self.job_output_tail)
        return "\n".join(lines).strip()


class GPUHandoffManager:
    """Coordinates KV/SSM snapshot save, safe weight unload, GPU job execution, and teacher wake."""

    def __init__(
        self,
        config: AgentConfig,
        client: ESEClient,
        *,
        sessions: SessionStore | None = None,
    ) -> None:
        self.config = config
        self.client = client
        self.sessions = sessions
        self.state_dir = (config.global_dir / "hibernate").resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._managed: ManagedServerSpec | None = None

    def attach_managed_server(
        self,
        proc: subprocess.Popen[Any],
        *,
        model_path: str | Path,
        host: str = "127.0.0.1",
        port: int = 8080,
        slots: int = 4,
        context: int | None = None,
        slot_save_dir: str | Path = "",
    ) -> None:
        """Register an `ese`-spawned local `llama-server` so hibernate can stop & relaunch it."""
        self._managed = ManagedServerSpec(
            proc=proc,
            model_path=str(model_path),
            host=host,
            port=port,
            slots=max(1, int(slots)),
            context=context,
            slot_save_dir=str(slot_save_dir) if slot_save_dir else "",
            repo_root=str(self.config.repo_root),
        )

    def _manifest_path(self, snapshot_id: str) -> Path:
        return self.state_dir / f"{sanitize_snapshot_name(snapshot_id)}.json"

    def save_manifest(self, manifest: HibernateManifest) -> Path:
        manifest.updated_at = time.time()
        path = self._manifest_path(manifest.snapshot_id)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(path)
        return path

    def load_manifest(self, snapshot_id: str = "") -> HibernateManifest | None:
        if snapshot_id:
            p = self._manifest_path(snapshot_id)
            if p.is_file():
                try:
                    return HibernateManifest.from_dict(json.loads(p.read_text(encoding="utf-8")))
                except Exception:
                    return None
            return None
        manifests = self.list_manifests(limit=1)
        return manifests[0] if manifests else None

    def list_manifests(self, limit: int = 10) -> list[HibernateManifest]:
        out: list[HibernateManifest] = []
        for p in self.state_dir.glob("*.json"):
            try:
                out.append(HibernateManifest.from_dict(json.loads(p.read_text(encoding="utf-8"))))
            except Exception:
                continue
        out.sort(key=lambda m: m.updated_at, reverse=True)
        return out[:limit]

    async def detect_backend(self) -> tuple[str, dict[str, Any]]:
        """Detect the active lifecycle backend: `router`, `managed`, `hooks`, or `unavailable`."""
        router_st = await self.client.router_hibernate_status(timeout=2.5)
        if router_st:
            return "router", router_st
        if self._managed is not None:
            return "managed", {"model_path": self._managed.model_path, "port": self._managed.port}
        stop_cmd = (self.config.stop_server_cmd or os.environ.get("ESE_STOP_SERVER_CMD") or "").strip()
        start_cmd = (self.config.start_server_cmd or os.environ.get("ESE_START_SERVER_CMD") or "").strip()
        if stop_cmd and start_cmd:
            return "hooks", {"stop_cmd": stop_cmd, "start_cmd": start_cmd}
        return "unavailable", {}

    async def status(self) -> dict[str, Any]:
        backend, backend_info = await self.detect_backend()
        vram = query_gpu_vram()
        slots = await self.client.slots(timeout=2.5)
        health = await self.client.health(timeout=2.5)
        slot_summaries = [
            {
                "id": s.get("id", idx),
                "is_processing": bool(s.get("is_processing") or s.get("state")),
                "n_ctx": s.get("n_ctx"),
                "next_token": s.get("next_token"),
                "n_past": s.get("n_past"),
            }
            for idx, s in enumerate(slots)
        ]
        recent = [
            {
                "snapshot_id": m.snapshot_id,
                "status": m.status,
                "backend": m.backend,
                "model_id": m.router_model_slot or m.model_id,
                "saved_slots": len(m.saved_slots),
                "job_exit_code": m.job_exit_code,
            }
            for m in self.list_manifests(limit=5)
        ]
        return {
            "endpoint": self.client.base_url,
            "server_online": bool(health.get("ok")),
            "handoff_backend": backend,
            "handoff_ready": backend != "unavailable",
            "backend_info": backend_info,
            "gpu_vram": [asdict(d) for d in vram],
            "gpu_vram_summary": format_vram_summary(vram),
            "slots": slot_summaries,
            "recent_snapshots": recent,
        }

    async def _pick_slots_to_save(self, explicit_slot_ids: list[int] | None) -> list[int]:
        if explicit_slot_ids:
            return [int(s) for s in explicit_slot_ids]
        slots = await self.client.slots(timeout=3.0)
        if not slots:
            return [0]
        # Prefer slots that look populated; fall back to slot 0 so teacher context is always saved.
        populated: list[int] = []
        for idx, s in enumerate(slots):
            sid = int(s.get("id", idx))
            n_past = int(s.get("n_past") or 0)
            has_cache = bool(n_past > 0 or s.get("prompt") or s.get("cache_tokens"))
            if has_cache:
                populated.append(sid)
        return populated or [int(slots[0].get("id", 0))]

    async def _run_hook_command(self, cmd: str, *, timeout_s: float = 180.0) -> tuple[int, str]:
        proc = await asyncio.create_subprocess_shell(
            cmd,
            cwd=str(self.config.repo_root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=(os.name != "nt"),
        )
        try:
            out_b, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
            return int(proc.returncode or 0), out_b.decode("utf-8", errors="replace")[-1200:]
        except asyncio.TimeoutError:
            terminate_process_tree(proc)
            return 124, f"Lifecycle hook timed out after {timeout_s:.0f}s: {cmd}"

    async def hibernate(
        self,
        *,
        snapshot_name: str = "",
        slot_ids: list[int] | None = None,
        session: SessionRecord | None = None,
        drain_timeout: float = 10.0,
        reason: str = "gpu_handoff",
    ) -> HibernateManifest:
        """Save active KV/SSM cache(s) and cleanly unload model weights to free GPU VRAM."""
        snap_id = sanitize_snapshot_name(snapshot_name)
        backend, backend_info = await self.detect_backend()
        if backend == "unavailable":
            raise RuntimeError(
                "No GPU handoff lifecycle backend available for this endpoint. "
                "Start ESE via `ese_model_router.py` (with `/_router/hibernate`), launch via `/ese launch <gguf>`, "
                "or set `ESE_STOP_SERVER_CMD` and `ESE_START_SERVER_CMD`."
            )

        if session is not None and self.sessions is not None:
            self.sessions.save(session)

        vram_before_list = query_gpu_vram()
        vram_before_mib = sum(d.used_mib for d in vram_before_list)

        manifest = HibernateManifest(
            snapshot_id=snap_id,
            backend=backend,
            status="hibernating",
            endpoint=self.client.base_url,
            workspace_root=str(self.config.repo_root),
            session_id=session.id if session is not None else "",
            model_id=self.config.model_id or self.client.default_model,
            model_path=self.config.model_path,
            vram_before_mib=vram_before_mib,
        )
        self.save_manifest(manifest)

        if backend == "router":
            target_slots = await self._pick_slots_to_save(slot_ids)
            res = await self.client.router_hibernate(
                slot_ids=target_slots,
                snapshot_name=snap_id,
                drain_timeout=drain_timeout,
            )
            if not res or res.get("status") not in ("hibernated", "already_hibernated"):
                manifest.status = "failed"
                manifest.note = f"Router hibernate failed: {res}"
                self.save_manifest(manifest)
                raise RuntimeError(manifest.note)
            manifest.router_model_slot = str(res.get("model_slot") or backend_info.get("active_slot") or "")
            manifest.saved_slots = list(res.get("saved_slots") or [])
            ok_vram, after_vram = await wait_for_vram_release(vram_before_mib, timeout_s=15.0)
            manifest.vram_hibernated_mib = sum(d.used_mib for d in after_vram)
            manifest.status = "hibernated"
            if not ok_vram:
                manifest.note = "Router stopped server, but VRAM remained elevated (another process may be using GPU)."
            self.save_manifest(manifest)
            return manifest

        # Managed subprocess or custom hooks: save slots directly via llama-server API first.
        target_slots = await self._pick_slots_to_save(slot_ids)
        saved_slots: list[dict[str, Any]] = []
        for sid in target_slots:
            fname = f"{snap_id}_slot{sid}.bin"
            sres = await self.client.save_slot(sid, fname)
            if sres.get("ok"):
                saved_slots.append(
                    {
                        "id_slot": sid,
                        "filename": fname,
                        "n_saved": sres.get("n_saved"),
                        "timings": sres.get("timings"),
                    }
                )
            else:
                manifest.note = (
                    (manifest.note + "; " if manifest.note else "")
                    + f"slot {sid} save skipped/failed: {sres.get('error', 'unknown')}"
                )
        manifest.saved_slots = saved_slots

        if backend == "managed":
            assert self._managed is not None
            manifest.managed_spec = {
                "model_path": self._managed.model_path,
                "host": self._managed.host,
                "port": self._managed.port,
                "slots": self._managed.slots,
                "context": self._managed.context,
                "slot_save_dir": self._managed.slot_save_dir,
                "repo_root": self._managed.repo_root,
            }
            if self._managed.proc is not None and self._managed.proc.poll() is None:
                terminate_process_tree(self._managed.proc)
                try:
                    self._managed.proc.wait(timeout=10.0)
                except Exception:
                    pass
                self._managed.proc = None
        else:
            stop_cmd = (self.config.stop_server_cmd or os.environ.get("ESE_STOP_SERVER_CMD") or "").strip()
            rc, out = await self._run_hook_command(stop_cmd, timeout_s=60.0)
            if rc != 0:
                manifest.status = "failed"
                manifest.note = f"Stop hook failed (rc={rc}): {out}"
                self.save_manifest(manifest)
                raise RuntimeError(manifest.note)

        ok_vram, after_vram = await wait_for_vram_release(vram_before_mib, timeout_s=20.0)
        manifest.vram_hibernated_mib = sum(d.used_mib for d in after_vram)
        manifest.status = "hibernated"
        if not ok_vram:
            manifest.note = (
                (manifest.note + "; " if manifest.note else "")
                + "VRAM stayed above floor after stop (another GPU process may be active)."
            )
        self.save_manifest(manifest)
        return manifest

    async def wake(
        self,
        snapshot_id: str = "",
        *,
        model_override: str = "",
        restore_kv: bool = True,
        startup_timeout: float = 180.0,
    ) -> tuple[HibernateManifest, list[dict[str, Any]]]:
        """Reload model weights and restore the exact saved KV/SSM slot state."""
        manifest = self.load_manifest(snapshot_id)
        if manifest is None:
            # Allow waking router directly even if no local manifest exists.
            backend, _ = await self.detect_backend()
            if backend == "router":
                res = await self.client.router_wake(
                    snapshot_name=snapshot_id,
                    model_slot=model_override,
                    restore_kv=restore_kv,
                    timeout=startup_timeout,
                )
                if not res or res.get("status") != "awake":
                    raise RuntimeError(f"Router wake failed: {res}")
                synthetic = HibernateManifest(
                    snapshot_id=snapshot_id or str(res.get("snapshot_name") or "router"),
                    backend="router",
                    status="awake",
                    endpoint=self.client.base_url,
                    router_model_slot=str(res.get("model_slot") or model_override),
                    saved_slots=list(res.get("restored_slots") or []),
                )
                return synthetic, list(res.get("restored_slots") or [])
            raise RuntimeError(f"No hibernate snapshot found (snapshot_id={snapshot_id!r}).")

        manifest.status = "waking"
        self.save_manifest(manifest)

        # Binary KV state is only valid for the exact same model weights.
        model_changed = bool(
            model_override
            and model_override != (manifest.router_model_slot or manifest.model_path or manifest.model_id)
        )
        effective_restore_kv = bool(restore_kv and not model_changed)
        restored_slots: list[dict[str, Any]] = []

        if manifest.backend == "router":
            res = await self.client.router_wake(
                snapshot_name=manifest.snapshot_id,
                model_slot=model_override or manifest.router_model_slot,
                restore_kv=effective_restore_kv,
                timeout=startup_timeout,
            )
            if not res or res.get("status") != "awake":
                manifest.status = "failed"
                manifest.note = f"Router wake failed: {res}"
                self.save_manifest(manifest)
                raise RuntimeError(manifest.note)
            restored_slots = list(res.get("restored_slots") or [])
            manifest.status = "awake"
            self.save_manifest(manifest)
            return manifest, restored_slots

        if manifest.backend == "managed":
            spec = manifest.managed_spec or {}
            model_path = model_override or str(spec.get("model_path") or manifest.model_path)
            if not model_path:
                raise RuntimeError("Cannot wake managed server: missing model_path in manifest.")
            proc, _ = await auto_launch_ese_server(
                model_path,
                repo_root=Path(spec.get("repo_root") or self.config.repo_root),
                host=str(spec.get("host") or "127.0.0.1"),
                port=int(spec.get("port") or 8080),
                slots=int(spec.get("slots") or max(1, self.config.concurrent_sessions)),
                context=spec.get("context"),
                slot_save_dir=spec.get("slot_save_dir") or self.config.slot_save_dir,
                startup_timeout=startup_timeout,
            )
            self.attach_managed_server(
                proc,
                model_path=model_path,
                host=str(spec.get("host") or "127.0.0.1"),
                port=int(spec.get("port") or 8080),
                slots=int(spec.get("slots") or max(1, self.config.concurrent_sessions)),
                context=spec.get("context"),
                slot_save_dir=spec.get("slot_save_dir") or self.config.slot_save_dir,
            )
        elif manifest.backend == "hooks":
            start_cmd = (self.config.start_server_cmd or os.environ.get("ESE_START_SERVER_CMD") or "").strip()
            if not start_cmd:
                raise RuntimeError("Cannot wake hooks backend: ESE_START_SERVER_CMD is empty.")
            rc, out = await self._run_hook_command(start_cmd, timeout_s=startup_timeout)
            if rc != 0:
                manifest.status = "failed"
                manifest.note = f"Start hook failed (rc={rc}): {out}"
                self.save_manifest(manifest)
                raise RuntimeError(manifest.note)
            # Wait for /health
            deadline = time.monotonic() + min(120.0, startup_timeout)
            healthy = False
            while time.monotonic() < deadline:
                st = await self.client.health(timeout=2.0)
                if st.get("ok"):
                    healthy = True
                    break
                await asyncio.sleep(0.5)
            if not healthy:
                manifest.status = "failed"
                manifest.note = "Server did not become healthy after start hook."
                self.save_manifest(manifest)
                raise RuntimeError(manifest.note)

        if effective_restore_kv and manifest.saved_slots:
            for item in manifest.saved_slots:
                sid = int(item.get("id_slot", 0))
                fname = str(item.get("filename") or "")
                if not fname:
                    continue
                rres = await self.client.restore_slot(sid, fname)
                if rres.get("ok"):
                    restored_slots.append(
                        {
                            "id_slot": sid,
                            "filename": fname,
                            "n_restored": rres.get("n_restored"),
                            "timings": rres.get("timings"),
                        }
                    )

        manifest.status = "awake"
        self.save_manifest(manifest)
        return manifest, restored_slots

    def _read_summary_files(
        self,
        summary_files: list[str] | None,
        base_dir: Path,
        *,
        max_bytes_each: int = 12000,
    ) -> dict[str, str]:
        out: dict[str, str] = {}
        for raw in summary_files or []:
            raw_s = str(raw).strip()
            if not raw_s:
                continue
            p = Path(raw_s).expanduser()
            resolved = p.resolve() if p.is_absolute() else (base_dir / p).resolve()
            if not resolved.is_file():
                out[raw_s] = f"(file not found: {resolved})"
                continue
            try:
                text = resolved.read_text(encoding="utf-8", errors="replace")
                if len(text) > max_bytes_each:
                    text = text[:max_bytes_each] + f"\n... [truncated {len(text) - max_bytes_each} chars]"
                out[raw_s] = text
            except Exception as exc:
                out[raw_s] = f"(failed to read: {exc})"
        return out

    async def run_with_handoff(
        self,
        command: str,
        *,
        description: str = "",
        summary_files: list[str] | None = None,
        cwd: str | Path | None = None,
        timeout_s: float = 14400.0,
        slot_ids: list[int] | None = None,
        reload_model: str = "",
        session: SessionRecord | None = None,
        on_status: Callable[[str], Any] | None = None,
    ) -> GPUHandoffResult:
        """Atomically hibernate local model -> run GPU job -> always wake & restore KV/SSM."""
        def _emit(msg: str) -> None:
            if on_status is not None:
                try:
                    on_status(msg)
                except Exception:
                    pass

        work_dir = Path(cwd).expanduser().resolve() if cwd else self.config.repo_root
        snap_name = sanitize_snapshot_name(description or "train_handoff")
        vram_before_s = format_vram_summary(query_gpu_vram())

        _emit(f"Saving KV/SSM state & unloading weights ({snap_name})...")
        try:
            manifest = await self.hibernate(
                snapshot_name=snap_name,
                slot_ids=slot_ids,
                session=session,
                reason=description or "gpu_handoff_run",
            )
        except Exception as exc:
            return GPUHandoffResult(
                ok=False,
                snapshot_id=snap_name,
                backend="unavailable",
                hibernated=False,
                woke=False,
                vram_before=vram_before_s,
                error=f"Hibernate failed before job launch: {exc}",
            )

        vram_hibernated_s = format_vram_summary(query_gpu_vram())
        log_path = self.state_dir / f"{manifest.snapshot_id}.job.log"
        manifest.status = "running_job"
        manifest.job_command = command
        manifest.job_log_path = str(log_path)
        self.save_manifest(manifest)

        job_rc: int | None = None
        job_wall_s = 0.0
        job_error = ""
        warnings: list[str] = []
        if manifest.note:
            warnings.append(manifest.note)

        t0 = time.monotonic()
        _emit(f"GPU freed ({vram_hibernated_s}). Running job: {command}")
        try:
            with log_path.open("wb") as log_fh:
                proc = await asyncio.create_subprocess_shell(
                    command,
                    cwd=str(work_dir),
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=(os.name != "nt"),
                )
                try:
                    await asyncio.wait_for(proc.wait(), timeout=max(5.0, float(timeout_s)))
                    job_rc = int(proc.returncode or 0)
                except asyncio.TimeoutError:
                    terminate_process_tree(proc)
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=5.0)
                    except Exception:
                        pass
                    job_rc = 124
                    job_error = f"GPU job timed out after {timeout_s:.0f}s."
        except Exception as exc:
            job_rc = -1
            job_error = f"Failed to execute GPU job: {exc}"
        finally:
            job_wall_s = time.monotonic() - t0
            manifest.job_exit_code = job_rc
            self.save_manifest(manifest)

        # Read requested result files and job log tail BEFORE waking (pure CPU I/O)
        summary_contents = self._read_summary_files(summary_files, work_dir)
        tail_text = ""
        try:
            raw_log = log_path.read_text(encoding="utf-8", errors="replace")
            tail_lines = raw_log.splitlines()[-80:]
            tail_text = "\n".join(tail_lines)[-8000:]
        except Exception:
            pass

        # ALWAYS wake the local teacher back up so it can read results (including failures/OOMs!)
        woke = False
        restored_slots: list[dict[str, Any]] = []
        wake_error = ""
        _emit(f"Job finished (rc={job_rc}, {job_wall_s:.1f}s). Reloading model & restoring KV/SSM...")
        try:
            _, restored_slots = await self.wake(
                manifest.snapshot_id,
                model_override=reload_model,
                restore_kv=True,
            )
            woke = True
        except Exception as exc:
            wake_error = f"Wake failed after job finished (snapshot saved at {self._manifest_path(manifest.snapshot_id)}): {exc}"

        vram_after_s = format_vram_summary(query_gpu_vram())
        combined_err = "; ".join(e for e in (job_error, wake_error) if e)
        ok = bool(woke and job_rc == 0 and not combined_err)
        return GPUHandoffResult(
            ok=ok,
            snapshot_id=manifest.snapshot_id,
            backend=manifest.backend,
            hibernated=True,
            woke=woke,
            kv_saved_slots=list(manifest.saved_slots),
            kv_restored_slots=restored_slots,
            job_exit_code=job_rc,
            job_wall_s=job_wall_s,
            job_log_path=str(log_path),
            job_output_tail=tail_text,
            summary_file_contents=summary_contents,
            vram_before=vram_before_s,
            vram_hibernated=vram_hibernated_s,
            vram_after=vram_after_s,
            error=combined_err,
            warnings=warnings,
        )
