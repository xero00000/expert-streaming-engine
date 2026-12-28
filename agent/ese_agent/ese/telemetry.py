"""Live ESE telemetry poller tapping `/v1/ese/telemetry`, `/metrics`, `/slots`, `/props`, and GPU VRAM."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from ese_agent.config import AgentConfig
from ese_agent.ese.client import ESEClient, probe_gpu_vram
from ese_agent.ese.slot_pool import SlotPool


def format_bytes_short(num_bytes: int) -> str:
    if num_bytes <= 0:
        return "0B"
    val = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            if unit in ("B", "KiB"):
                return f"{int(round(val))}{unit}"
            return f"{val:.1f}{unit}" if val < 10.0 else f"{int(round(val))}{unit}"
        val /= 1024.0
    return f"{num_bytes}B"


def _to_pct(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if f < 0:
        return None
    return round(f * 100.0 if f <= 1.0 else f, 1)


@dataclass
class TelemetrySnapshot:
    online: bool = False
    is_ese: bool = False
    endpoint: str = ""
    telemetry_endpoint: str = ""
    latency_ms: float = 0.0
    model_id: str = ""
    model_label: str = ""
    architecture: str = ""
    quantization: str = ""
    context_size: int = 32768
    kv_type: str = ""
    active_slots: int = 0
    total_slots: int = 1
    requests_deferred: int = 0
    slot_states: list[dict[str, Any]] = field(default_factory=list)
    decode_tok_s: float = 0.0
    prompt_tok_s: float = 0.0
    prompt_cache_hit_pct: float | None = None
    # Native ESE expert streaming telemetry
    experts_active: bool = False
    l1_slots: int = 0
    l1_vram_bytes: int = 0
    expert_l1_hit_pct: float | None = None
    expert_l2_hit_pct: float | None = None
    expert_l3_hit_pct: float | None = None
    l3_dio_bytes: int = 0
    # Native ESE Flash-KV telemetry
    flash_kv_stream: bool = False
    flash_kv_sparse: bool = False
    flash_kv_hit_pct: float | None = None
    flash_kv_pcie_reduction: float | None = None
    flash_kv_host_bytes: int = 0
    # Speculative / MTP & KV stats
    spec_accept_pct: float | None = None
    kv_tokens: int = 0
    kv_usage_ratio: float | None = None
    dynamic_loop_depth: float | None = None
    total_prompt_tokens: int = 0
    total_predicted_tokens: int = 0
    lora_adapters: list[str] = field(default_factory=list)
    # Process / GPU VRAM telemetry
    rss_bytes: int = 0
    gpu_name: str = ""
    gpu_vram_used_mib: int | None = None
    gpu_vram_total_mib: int | None = None
    gpus: list[dict[str, Any]] = field(default_factory=list)
    last_updated: float = 0.0

    def short_vram(self) -> str:
        if self.gpu_vram_used_mib is None or self.gpu_vram_total_mib is None:
            return "CPU"
        used_gb = self.gpu_vram_used_mib / 1024.0
        total_gb = self.gpu_vram_total_mib / 1024.0
        return f"{used_gb:.1f}/{total_gb:.1f}GB"

    def short_ctx(self) -> str:
        if self.context_size >= 1_048_576:
            return f"{self.context_size / 1_048_576:.1f}M"
        if self.context_size >= 1024:
            return f"{self.context_size // 1024}K"
        return str(self.context_size)

    def ese_summary_badge(self) -> str:
        """Compact one-line ESE cache/KV/spec badge for status toolbar and boot POST."""
        parts: list[str] = []
        if self.experts_active or self.expert_l1_hit_pct is not None or self.expert_l2_hit_pct is not None:
            l1 = f"{self.expert_l1_hit_pct:.0f}%" if self.expert_l1_hit_pct is not None else "-"
            l2 = f"{self.expert_l2_hit_pct:.0f}%" if self.expert_l2_hit_pct is not None else "-"
            exp_s = f"L1:{l1} L2:{l2}"
            if self.l3_dio_bytes > 0:
                exp_s += f" DIO:{format_bytes_short(self.l3_dio_bytes)}"
            parts.append(exp_s)
        if self.flash_kv_stream or self.flash_kv_sparse:
            fkv_tag = "FlashKV"
            if self.flash_kv_hit_pct is not None:
                fkv_tag += f":{self.flash_kv_hit_pct:.0f}%"
            elif self.flash_kv_pcie_reduction is not None and self.flash_kv_pcie_reduction > 1.01:
                fkv_tag += f":{self.flash_kv_pcie_reduction:.1f}x"
            parts.append(fkv_tag)
        if self.spec_accept_pct is not None and self.spec_accept_pct > 0:
            parts.append(f"MTP:{self.spec_accept_pct:.0f}%")
        return " · ".join(parts)


class TelemetryPoller:
    """Non-blocking ESE telemetry poller combining `/metrics`, `/slots`, `/v1/ese/telemetry`, `/props`, and VRAM."""

    def __init__(
        self,
        config: AgentConfig,
        client: ESEClient,
        slot_pool: SlotPool | None = None,
        *,
        poll_vram: bool = True,
    ) -> None:
        self.config = config
        self.client = client
        self.slot_pool = slot_pool
        self.poll_vram = poll_vram
        self.snapshot = TelemetrySnapshot(
            endpoint=config.endpoint,
            telemetry_endpoint=config.effective_telemetry_endpoint,
            model_id=config.model_id,
            model_label=config.model_label,
            architecture=config.architecture,
            quantization=config.quantization,
            context_size=config.context_length,
            kv_type=config.kv_type,
            total_slots=config.concurrent_sessions,
        )
        self._last_vram_poll = 0.0
        self._rolling_decode_tok_s = 0.0
        self._rolling_prompt_tok_s = 0.0
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    def observe_completion(
        self,
        *,
        decode_tok_s: float,
        prompt_tok_s: float = 0.0,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
    ) -> None:
        """Update client-side rolling tok/s and prompt cache hit ratio."""
        if decode_tok_s > 0:
            self._rolling_decode_tok_s = (
                decode_tok_s
                if self._rolling_decode_tok_s <= 0
                else (0.65 * decode_tok_s + 0.35 * self._rolling_decode_tok_s)
            )
            self.snapshot.decode_tok_s = round(self._rolling_decode_tok_s, 1)
        if prompt_tok_s > 0:
            self._rolling_prompt_tok_s = prompt_tok_s
            self.snapshot.prompt_tok_s = round(prompt_tok_s, 1)
        if prompt_tokens > 0 and cached_tokens >= 0:
            ratio = min(100.0, max(0.0, 100.0 * cached_tokens / prompt_tokens))
            self.snapshot.prompt_cache_hit_pct = round(ratio, 1)

    async def poll_once(self) -> TelemetrySnapshot:
        """Poll fast non-blocking `/metrics` + `/slots` + `/v1/ese/telemetry` + `/props` + GPU VRAM."""
        snap = self.snapshot
        snap.endpoint = self.client.base_url
        snap.telemetry_endpoint = self.client.telemetry_base_url

        health = await self.client.health(timeout=1.5)
        snap.online = bool(health.get("ok"))
        snap.latency_ms = float(health.get("latency_ms") or 0.0)

        if snap.online:
            # Fast concurrent reads; /v1/ese/telemetry uses short timeout so prefills never stall UI
            metrics_res, slots_res, ese_res, props_res, loras_res, models_res = await asyncio.gather(
                self.client.metrics(timeout=1.0),
                self.client.slots(timeout=1.0),
                self.client.ese_telemetry(timeout=0.6),
                self.client.props(timeout=1.5),
                self.client.lora_adapters(timeout=1.2),
                self.client.models(timeout=1.5),
                return_exceptions=True,
            )

            # 1. Props & models metadata
            if isinstance(props_res, dict) and props_res:
                dgs = props_res.get("default_generation_settings") or {}
                if isinstance(dgs, dict) and dgs.get("n_ctx"):
                    snap.context_size = int(dgs["n_ctx"])
                if props_res.get("total_slots"):
                    snap.total_slots = max(1, int(props_res["total_slots"]))
                if props_res.get("model_alias") and not snap.model_id:
                    snap.model_id = str(props_res["model_alias"])
                elif props_res.get("model_path") and not snap.model_id:
                    snap.model_id = str(props_res["model_path"]).rsplit("/", 1)[-1]
                kv_t = props_res.get("kv_type") or (dgs.get("cache_type_k") if isinstance(dgs, dict) else None)
                if kv_t and not snap.kv_type:
                    snap.kv_type = str(kv_t)

            if isinstance(models_res, list) and models_res and not snap.model_id:
                first = models_res[0]
                if first.get("id"):
                    snap.model_id = str(first["id"])

            # 2. Fast Prometheus `/metrics` baseline (stays responsive mid-prefill!)
            if isinstance(metrics_res, dict) and metrics_res:
                if any(k.startswith("llamacpp:ese_") or k.startswith("ese_") for k in metrics_res):
                    snap.is_ese = True
                pred_tps = metrics_res.get("llamacpp:predicted_tokens_seconds")
                if pred_tps and pred_tps > 0:
                    snap.decode_tok_s = round(float(pred_tps), 1)
                prompt_tps = metrics_res.get("llamacpp:prompt_tokens_seconds")
                if prompt_tps and prompt_tps > 0:
                    snap.prompt_tok_s = round(float(prompt_tps), 1)
                if "llamacpp:requests_processing" in metrics_res:
                    snap.active_slots = int(metrics_res["llamacpp:requests_processing"])
                if "llamacpp:requests_deferred" in metrics_res:
                    snap.requests_deferred = int(metrics_res["llamacpp:requests_deferred"])
                if "llamacpp:prompt_tokens_total" in metrics_res:
                    snap.total_prompt_tokens = int(metrics_res["llamacpp:prompt_tokens_total"])
                if "llamacpp:tokens_predicted_total" in metrics_res:
                    snap.total_predicted_tokens = int(metrics_res["llamacpp:tokens_predicted_total"])
                if "llamacpp:kv_cache_tokens" in metrics_res:
                    snap.kv_tokens = int(metrics_res["llamacpp:kv_cache_tokens"])
                if "llamacpp:kv_cache_usage_ratio" in metrics_res:
                    snap.kv_usage_ratio = round(float(metrics_res["llamacpp:kv_cache_usage_ratio"]), 4)
                if "llamacpp:ese_rss_bytes" in metrics_res:
                    snap.rss_bytes = int(metrics_res["llamacpp:ese_rss_bytes"])
                if "llamacpp:ese_vram_used_bytes" in metrics_res and snap.gpu_vram_used_mib is None:
                    snap.gpu_vram_used_mib = int(metrics_res["llamacpp:ese_vram_used_bytes"] / (1024 * 1024))

                for attr, keys in (
                    ("expert_l1_hit_pct", ("llamacpp:ese_expert_l1_hit_ratio", "ese_expert_l1_hit_ratio")),
                    ("expert_l2_hit_pct", ("llamacpp:ese_expert_l2_hit_ratio", "ese_expert_l2_hit_ratio")),
                    ("expert_l3_hit_pct", ("llamacpp:ese_expert_l3_hit_ratio", "ese_expert_l3_hit_ratio")),
                    ("flash_kv_hit_pct", ("llamacpp:ese_flash_kv_sparse_hit_ratio", "ese_flash_kv_sparse_hit_ratio")),
                    ("prompt_cache_hit_pct", ("llamacpp:prompt_cache_hit_ratio", "ese_prompt_cache_hit_ratio")),
                ):
                    for k in keys:
                        if k in metrics_res:
                            pct = _to_pct(metrics_res[k])
                            if pct is not None:
                                setattr(snap, attr, pct)
                            break

                if "llamacpp:ese_expert_l3_dio_bytes" in metrics_res:
                    snap.l3_dio_bytes = int(metrics_res["llamacpp:ese_expert_l3_dio_bytes"])
                if (
                    (snap.expert_l1_hit_pct or 0.0) > 0
                    or (snap.expert_l2_hit_pct or 0.0) > 0
                    or snap.l3_dio_bytes > 0
                ):
                    snap.experts_active = True
                if (snap.flash_kv_hit_pct or 0.0) > 0:
                    snap.flash_kv_sparse = True
                for k in ("ese_dynamic_loop_depth", "ese_loop_depth", "llamacpp:ese_loop_depth"):
                    if k in metrics_res:
                        snap.dynamic_loop_depth = round(float(metrics_res[k]), 2)
                        break

            # 3. Live `/slots` state (active/total slots, draft/MTP acceptance, per-slot KV past)
            if isinstance(slots_res, list) and slots_res:
                snap.slot_states = slots_res
                snap.total_slots = max(1, len(slots_res))
                busy = [
                    s
                    for s in slots_res
                    if bool(s.get("is_processing")) or int(s.get("state", 0) or 0) != 0
                ]
                snap.active_slots = len(busy)
                active_s = busy[0] if busy else slots_res[0]
                if active_s.get("n_ctx") and snap.context_size <= 0:
                    snap.context_size = int(active_s["n_ctx"])
                n_past = int(active_s.get("n_past") or 0)
                if n_past > snap.kv_tokens:
                    snap.kv_tokens = n_past
                d_tot = int(active_s.get("n_draft_total") or 0)
                d_acc = int(active_s.get("n_draft_accepted") or 0)
                if d_tot > 0:
                    snap.spec_accept_pct = round(100.0 * d_acc / d_tot, 1)
                if self.slot_pool is not None:
                    self.slot_pool.sync_total_slots(snap.total_slots)

            # 4. Rich native `/v1/ese/telemetry` JSON (nested `ese.experts` / `ese.flash_kv` or flat)
            if isinstance(ese_res, dict) and ese_res:
                snap.is_ese = True
                root = ese_res.get("ese") if isinstance(ese_res.get("ese"), dict) else ese_res
                proc = root.get("process") if isinstance(root.get("process"), dict) else {}
                exps = root.get("experts") if isinstance(root.get("experts"), dict) else root
                fkv = root.get("flash_kv") if isinstance(root.get("flash_kv"), dict) else root
                counts = ese_res.get("counts") if isinstance(ese_res.get("counts"), dict) else {}

                if proc.get("rss_bytes"):
                    snap.rss_bytes = int(proc["rss_bytes"])
                if proc.get("vram_used_bytes") and snap.gpu_vram_used_mib is None:
                    snap.gpu_vram_used_mib = int(int(proc["vram_used_bytes"]) / (1024 * 1024))
                if proc.get("vram_total_bytes") and snap.gpu_vram_total_mib is None:
                    snap.gpu_vram_total_mib = int(int(proc["vram_total_bytes"]) / (1024 * 1024))

                if "active" in exps or "experts_active" in exps:
                    snap.experts_active = bool(exps.get("active", exps.get("experts_active", snap.experts_active)))
                if exps.get("l1_slots") is not None:
                    snap.l1_slots = int(exps["l1_slots"])
                if exps.get("l1_vram_bytes") is not None:
                    snap.l1_vram_bytes = int(exps["l1_vram_bytes"])
                if exps.get("l1_hit_ratio") is not None:
                    snap.expert_l1_hit_pct = _to_pct(exps["l1_hit_ratio"])
                    snap.experts_active = True
                if exps.get("l2_hit_ratio") is not None:
                    snap.expert_l2_hit_pct = _to_pct(exps["l2_hit_ratio"])
                    snap.experts_active = True
                if exps.get("l3_dio_bytes") is not None:
                    snap.l3_dio_bytes = int(exps["l3_dio_bytes"])
                    if snap.l3_dio_bytes > 0:
                        snap.experts_active = True

                if "stream_active" in fkv or "flash_kv_stream" in fkv:
                    snap.flash_kv_stream = bool(fkv.get("stream_active", fkv.get("flash_kv_stream", snap.flash_kv_stream)))
                if "sparse_active" in fkv or "flash_kv_sparse" in fkv:
                    snap.flash_kv_sparse = bool(fkv.get("sparse_active", fkv.get("flash_kv_sparse", snap.flash_kv_sparse)))
                fkv_hr = fkv.get("sparse_hit_ratio", fkv.get("flash_kv_hit_ratio"))
                if fkv_hr is not None:
                    snap.flash_kv_hit_pct = _to_pct(fkv_hr)
                fkv_pcie = fkv.get("pcie_reduction", fkv.get("flash_kv_pcie_reduction"))
                if fkv_pcie is not None:
                    snap.flash_kv_pcie_reduction = round(float(fkv_pcie), 2)
                if fkv.get("host_bytes") is not None:
                    snap.flash_kv_host_bytes = int(fkv["host_bytes"])

                if ese_res.get("spec_accept_ratio") is not None:
                    snap.spec_accept_pct = _to_pct(ese_res["spec_accept_ratio"])
                if ese_res.get("kv_tokens") is not None:
                    snap.kv_tokens = max(snap.kv_tokens, int(ese_res["kv_tokens"]))
                if ese_res.get("kv_usage_ratio") is not None:
                    snap.kv_usage_ratio = round(float(ese_res["kv_usage_ratio"]), 4)
                if counts:
                    proc_c = int(counts.get("processing", 0) or 0)
                    idle_c = int(counts.get("idle", 0) or 0)
                    snap.active_slots = max(snap.active_slots, proc_c)
                    if proc_c + idle_c > snap.total_slots:
                        snap.total_slots = proc_c + idle_c
                        if self.slot_pool is not None:
                            self.slot_pool.sync_total_slots(snap.total_slots)
                    snap.requests_deferred = max(snap.requests_deferred, int(counts.get("deferred", 0) or 0))

            # 5. Active LoRA adapters
            if isinstance(loras_res, list):
                snap.lora_adapters = [
                    str(item.get("path") or item.get("id") or f"lora-{idx}").rsplit("/", 1)[-1]
                    for idx, item in enumerate(loras_res)
                    if float(item.get("scale", 1.0)) > 0.0
                ]

        # 6. GPU VRAM telemetry (throttled to every 5s)
        now = time.monotonic()
        if self.poll_vram and (now - self._last_vram_poll >= 5.0 or not snap.gpus):
            self._last_vram_poll = now
            gpus = await asyncio.to_thread(probe_gpu_vram)
            snap.gpus = gpus
            if gpus:
                snap.gpu_name = str(gpus[0]["name"])
                snap.gpu_vram_used_mib = sum(int(g["used_mib"]) for g in gpus)
                snap.gpu_vram_total_mib = sum(int(g["total_mib"]) for g in gpus)

        snap.last_updated = time.time()
        return snap

    def start(self, interval_s: float = 3.0) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()

        async def _loop() -> None:
            while not self._stop_event.is_set():
                try:
                    await self.poll_once()
                except Exception:
                    pass
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=interval_s)
                except asyncio.TimeoutError:
                    continue

        self._task = asyncio.create_task(_loop())

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
