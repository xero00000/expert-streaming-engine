"""Async OpenAI-compatible and native ESE HTTP client.

Features:
- Streaming SSE `/v1/chat/completions` with OpenAI tool-call delta assembly
- Non-streaming JSON fallback when a server ignores `stream=True`
- Explicit ESE KV-cache stability (`cache_prompt=True` + `id_slot` pinning)
- Native ESE endpoints: `/health`, `/props`, `/slots`, `/metrics`, `/lora-adapters`, `/v1/models`
- Lightweight GPU VRAM telemetry via `nvidia-smi` / `rocm-smi` (non-compute read only)
- Optional local ESE server auto-launch via `tools/ese.py` / `ese serve`
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

from ese_agent.config import normalize_base_url


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass
class StreamChunk:
    content: str = ""
    reasoning: str = ""
    tool_call_deltas: list[dict[str, Any]] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    finish_reason: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatResponse:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    decode_tok_s: float = 0.0
    prompt_tok_s: float = 0.0
    wall_s: float = 0.0
    sum_logprob: float = 0.0
    mean_logprob: float | None = None
    min_token_logprob: float | None = None
    logprob_tokens: int = 0
    slot_id: int | None = None
    timings: dict[str, Any] = field(default_factory=dict)


def extract_event_logprobs(
    evt: dict[str, Any],
    choice0: dict[str, Any] | None = None,
) -> list[float]:
    """Extract sampled token logprobs from OpenAI / llama-server / ESE events."""
    out: list[float] = []
    ch = choice0 if choice0 is not None else ((evt.get("choices") or [None])[0] or {})

    def _push_lp(val: Any) -> None:
        if val is None:
            return
        try:
            f = float(val)
        except (TypeError, ValueError):
            return
        if math.isfinite(f):
            out.append(min(0.0, f))

    def _push_prob(val: Any) -> None:
        if val is None:
            return
        try:
            p = float(val)
        except (TypeError, ValueError):
            return
        if math.isfinite(p) and p > 0.0:
            out.append(min(0.0, math.log(max(p, 1e-12))))

    lp_obj = ch.get("logprobs") if isinstance(ch, dict) else None
    if isinstance(lp_obj, dict):
        for field_name in ("content", "reasoning_content"):
            items = lp_obj.get(field_name)
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict):
                        if it.get("logprob") is not None:
                            _push_lp(it.get("logprob"))
                        elif it.get("prob") is not None:
                            _push_prob(it.get("prob"))
        if not out:
            tok_lps = lp_obj.get("token_logprobs")
            if isinstance(tok_lps, list):
                for v in tok_lps:
                    _push_lp(v)

    if not out:
        raw_probs = (
            (ch.get("probs") if isinstance(ch, dict) else None)
            or evt.get("completion_probabilities")
            or evt.get("probs")
        )
        if isinstance(raw_probs, list):
            for it in raw_probs:
                if isinstance(it, dict):
                    if it.get("logprob") is not None:
                        _push_lp(it.get("logprob"))
                    elif it.get("prob") is not None:
                        _push_prob(it.get("prob"))
                    else:
                        sub = it.get("probs") or it.get("top_logprobs") or []
                        if isinstance(sub, list) and sub and isinstance(sub[0], dict):
                            if sub[0].get("logprob") is not None:
                                _push_lp(sub[0].get("logprob"))
                            elif sub[0].get("prob") is not None:
                                _push_prob(sub[0].get("prob"))
    return out


_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|NaN|[+-]?Inf)$"
)


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse Prometheus exposition format from ESE `/metrics`."""
    metrics: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        key, val_s = m.group(1), m.group(2)
        try:
            val = float(val_s)
        except ValueError:
            continue
        if math.isfinite(val):
            metrics[key] = val
    return metrics


def _find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if os.name == "nt":
        system_root = Path(os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows")
        program_files = Path(os.environ.get("ProgramFiles") or r"C:\Program Files")
        for candidate in (
            system_root / "System32" / "nvidia-smi.exe",
            program_files / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
        ):
            if candidate.is_file():
                return str(candidate)
    return None


def probe_gpu_vram() -> list[dict[str, Any]]:
    """Read GPU VRAM usage via `nvidia-smi` or `rocm-smi` without touching compute."""
    gpus: list[dict[str, Any]] = []
    nvidia_smi = _find_nvidia_smi()
    if nvidia_smi:
        try:
            run_kwargs: dict[str, Any] = {
                "capture_output": True,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "timeout": 1.5,
                "check": False,
            }
            if os.name == "nt":
                no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                if no_window:
                    run_kwargs["creationflags"] = no_window
            proc = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                **run_kwargs,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 3:
                        try:
                            used = int(float(parts[1]))
                            total = int(float(parts[2]))
                            util = int(float(parts[3])) if len(parts) >= 4 else 0
                            gpus.append(
                                {
                                    "name": parts[0],
                                    "used_mib": used,
                                    "total_mib": total,
                                    "util_pct": util,
                                    "vendor": "nvidia",
                                }
                            )
                        except ValueError:
                            continue
                if gpus:
                    return gpus
        except Exception:
            pass

    rocm_smi = shutil.which("rocm-smi")
    if rocm_smi:
        try:
            proc = subprocess.run(
                [rocm_smi, "--showmeminfo", "vram", "--json"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                if isinstance(data, dict):
                    for card_name, info in data.items():
                        if not isinstance(info, dict):
                            continue
                        used_b = info.get("VRAM Total Used Memory (B)")
                        total_b = info.get("VRAM Total Memory (B)")
                        if used_b is not None and total_b is not None:
                            gpus.append(
                                {
                                    "name": card_name,
                                    "used_mib": int(float(used_b) / (1024 * 1024)),
                                    "total_mib": int(float(total_b) / (1024 * 1024)),
                                    "util_pct": 0,
                                    "vendor": "amd",
                                }
                            )
        except Exception:
            pass

    return gpus


def _parse_json_arguments(raw: str) -> dict[str, Any]:
    s = (raw or "").strip()
    if not s:
        return {}
    try:
        parsed = json.loads(s)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        # Attempt recovery for trailing commas or partial outer wrapper
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        return {"_raw": s}


class ESEClient:
    """Async HTTP client for ESE / llama-server OpenAI & native endpoints."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "ese-local",
        default_model: str = "",
        *,
        telemetry_base_url: str | None = None,
        timeout: float = 180.0,
        max_connections: int = 128,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = normalize_base_url(base_url)
        self.telemetry_base_url = (
            normalize_base_url(telemetry_base_url) if telemetry_base_url else self.base_url
        )
        self.api_key = api_key
        self.default_model = default_model
        self.timeout = timeout
        self._limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=min(64, max_connections),
        )
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def _headers(self, *, stream: bool = False) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            kwargs: dict[str, Any] = {
                "limits": self._limits,
                "timeout": httpx.Timeout(self.timeout, connect=10.0),
            }
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._client = httpx.AsyncClient(**kwargs)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def __aenter__(self) -> "ESEClient":
        await self._ensure_client()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    # ------------------------------------------------------------------
    # Native ESE Inspection Endpoints
    # ------------------------------------------------------------------

    async def health(self, timeout: float = 3.0) -> dict[str, Any]:
        client = await self._ensure_client()
        t0 = time.perf_counter()
        last_err = ""
        for target in dict.fromkeys((self.telemetry_base_url, self.base_url)):
            try:
                resp = await client.get(
                    f"{target}/health",
                    headers=self._headers(),
                    timeout=timeout,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                body: Any
                try:
                    body = resp.json()
                except Exception:
                    body = {"raw": resp.text[:200]}
                ok = resp.status_code == 200 and (
                    not isinstance(body, dict)
                    or body.get("status", "ok") in ("ok", "ready", "healthy")
                )
                if ok or target == self.base_url:
                    return {
                        "ok": ok,
                        "status_code": resp.status_code,
                        "latency_ms": round(latency_ms, 2),
                        "body": body,
                    }
            except Exception as exc:
                last_err = str(exc)
        return {
            "ok": False,
            "status_code": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": last_err,
        }

    async def ese_telemetry(self, timeout: float = 1.0) -> dict[str, Any]:
        """Fetch native ESE telemetry from `GET /v1/ese/telemetry`."""
        client = await self._ensure_client()
        for target in dict.fromkeys((self.telemetry_base_url, self.base_url)):
            try:
                resp = await client.get(
                    f"{target}/v1/ese/telemetry",
                    headers=self._headers(),
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict):
                        return data
            except Exception:
                continue
        return {}

    async def props(self, timeout: float = 4.0) -> dict[str, Any]:
        client = await self._ensure_client()
        for target in dict.fromkeys((self.telemetry_base_url, self.base_url)):
            try:
                resp = await client.get(
                    f"{target}/props",
                    headers=self._headers(),
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict):
                        return data
            except Exception:
                continue
        return {}

    async def slots(self, timeout: float = 4.0) -> list[dict[str, Any]]:
        client = await self._ensure_client()
        for target in dict.fromkeys((self.telemetry_base_url, self.base_url)):
            try:
                resp = await client.get(
                    f"{target}/slots",
                    headers=self._headers(),
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, list):
                        return [item for item in data if isinstance(item, dict)]
            except Exception:
                continue
        return []

    async def save_slot(
        self,
        slot_id: int,
        filename: str,
        *,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        """Persist a slot's exact KV/SSM cache to `--slot-save-path/<filename>`."""
        client = await self._ensure_client()
        last_err = "endpoint unreachable"
        for target in dict.fromkeys((self.telemetry_base_url, self.base_url)):
            try:
                resp = await client.post(
                    f"{target}/slots/{int(slot_id)}",
                    params={"action": "save"},
                    json={"filename": filename},
                    headers=self._headers(),
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    data = resp.json() if resp.content else {}
                    if isinstance(data, dict):
                        return {"ok": True, **data}
                    return {"ok": True, "raw": data}
                last_err = f"HTTP {resp.status_code}: {resp.text[:240]}"
            except Exception as exc:
                last_err = str(exc)
        return {"ok": False, "error": last_err}

    async def restore_slot(
        self,
        slot_id: int,
        filename: str,
        *,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        """Restore a previously saved slot KV/SSM snapshot back into VRAM."""
        client = await self._ensure_client()
        last_err = "endpoint unreachable"
        for target in dict.fromkeys((self.telemetry_base_url, self.base_url)):
            try:
                resp = await client.post(
                    f"{target}/slots/{int(slot_id)}",
                    params={"action": "restore"},
                    json={"filename": filename},
                    headers=self._headers(),
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    data = resp.json() if resp.content else {}
                    if isinstance(data, dict):
                        return {"ok": True, **data}
                    return {"ok": True, "raw": data}
                last_err = f"HTTP {resp.status_code}: {resp.text[:240]}"
            except Exception as exc:
                last_err = str(exc)
        return {"ok": False, "error": last_err}

    async def erase_slot(self, slot_id: int, *, timeout: float = 15.0) -> dict[str, Any]:
        """Clear a slot's cached KV/SSM state."""
        client = await self._ensure_client()
        for target in dict.fromkeys((self.telemetry_base_url, self.base_url)):
            try:
                resp = await client.post(
                    f"{target}/slots/{int(slot_id)}",
                    params={"action": "erase"},
                    headers=self._headers(),
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    data = resp.json() if resp.content else {}
                    return {"ok": True, **(data if isinstance(data, dict) else {})}
            except Exception:
                continue
        return {"ok": False}

    async def save_gdn_cartridge(
        self,
        slot_id: int,
        filename: str,
        *,
        timeout: float = 60.0,
    ) -> dict[str, Any]:
        """Save only a slot's O(1) BF16 recurrent GDN fast-weight state to `--slot-save-path/<filename>`."""
        client = await self._ensure_client()
        last_err = "endpoint unreachable"
        for target in dict.fromkeys((self.telemetry_base_url, self.base_url)):
            try:
                resp = await client.post(
                    f"{target}/slots/{int(slot_id)}",
                    params={"action": "save-gdn"},
                    json={"filename": filename},
                    headers=self._headers(),
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    data = resp.json() if resp.content else {}
                    return {"ok": True, **(data if isinstance(data, dict) else {"raw": data})}
                last_err = f"HTTP {resp.status_code}: {resp.text[:240]}"
            except Exception as exc:
                last_err = str(exc)
        return {"ok": False, "error": last_err}

    async def restore_gdn_cartridge(
        self,
        slot_id: int,
        filename: str,
        *,
        timeout: float = 60.0,
    ) -> dict[str, Any]:
        """Mount a BF16 GDN-only cartridge onto a slot at n_past=0 (0 KV cache bytes used)."""
        client = await self._ensure_client()
        last_err = "endpoint unreachable"
        for target in dict.fromkeys((self.telemetry_base_url, self.base_url)):
            try:
                resp = await client.post(
                    f"{target}/slots/{int(slot_id)}",
                    params={"action": "restore-gdn"},
                    json={"filename": filename},
                    headers=self._headers(),
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    data = resp.json() if resp.content else {}
                    return {"ok": True, **(data if isinstance(data, dict) else {"raw": data})}
                last_err = f"HTTP {resp.status_code}: {resp.text[:240]}"
            except Exception as exc:
                last_err = str(exc)
        return {"ok": False, "error": last_err}

    async def clear_gdn_cartridge(
        self,
        slot_id: int,
        *,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """Eject any mounted GDN cartridge from a slot and reset its cache."""
        client = await self._ensure_client()
        last_err = "endpoint unreachable"
        for target in dict.fromkeys((self.telemetry_base_url, self.base_url)):
            try:
                resp = await client.post(
                    f"{target}/slots/{int(slot_id)}",
                    params={"action": "clear-gdn"},
                    headers=self._headers(),
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    data = resp.json() if resp.content else {}
                    return {"ok": True, **(data if isinstance(data, dict) else {"raw": data})}
                last_err = f"HTTP {resp.status_code}: {resp.text[:240]}"
            except Exception as exc:
                last_err = str(exc)
        return {"ok": False, "error": last_err}

    async def prefill_slot(
        self,
        prompt: str,
        *,
        slot_id: int = 0,
        cache_prompt: bool = True,
        timeout: float = 300.0,
    ) -> dict[str, Any]:
        """Run a 0-decode-token prefill pass on a specific slot to absorb content into GDN state."""
        client = await self._ensure_client()
        payload = {
            "prompt": prompt,
            "n_predict": 0,
            "cache_prompt": bool(cache_prompt),
            "id_slot": int(slot_id),
            "stream": False,
        }
        last_err = "endpoint unreachable"
        for target in dict.fromkeys((self.telemetry_base_url, self.base_url)):
            try:
                resp = await client.post(
                    f"{target}/completion",
                    json=payload,
                    headers=self._headers(),
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    data = resp.json() if resp.content else {}
                    return {"ok": True, **(data if isinstance(data, dict) else {"raw": data})}
                last_err = f"HTTP {resp.status_code}: {resp.text[:240]}"
            except Exception as exc:
                last_err = str(exc)
        return {"ok": False, "error": last_err}

    async def router_hibernate_status(self, *, timeout: float = 3.0) -> dict[str, Any]:
        """Query ESE Model Router hibernate status (returns {} if endpoint is not a router)."""
        client = await self._ensure_client()
        try:
            resp = await client.get(
                f"{self.base_url}/_router/hibernate/status",
                headers=self._headers(),
                timeout=timeout,
            )
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and data.get("router") is True:
                    return data
        except Exception:
            pass
        return {}

    async def router_hibernate(
        self,
        *,
        slot_ids: list[int] | None = None,
        snapshot_name: str = "",
        drain_timeout: float = 10.0,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        """Save active slot KV/SSM caches and stop upstream llama-server via ESE Model Router."""
        client = await self._ensure_client()
        payload: dict[str, Any] = {
            "drain_timeout": float(drain_timeout),
        }
        if slot_ids is not None:
            payload["slot_ids"] = [int(s) for s in slot_ids]
        if snapshot_name:
            payload["snapshot_name"] = snapshot_name
        try:
            resp = await client.post(
                f"{self.base_url}/_router/hibernate",
                json=payload,
                headers=self._headers(),
                timeout=timeout,
            )
            data = resp.json() if resp.content else {}
            if isinstance(data, dict):
                return data
            return {"status": "error", "http_status": resp.status_code}
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    async def router_wake(
        self,
        *,
        snapshot_name: str = "",
        model_slot: str = "",
        restore_kv: bool = True,
        timeout: float = 300.0,
    ) -> dict[str, Any]:
        """Reload the hibernated model slot and restore its saved KV/SSM caches via ESE Model Router."""
        client = await self._ensure_client()
        payload: dict[str, Any] = {"restore_kv": bool(restore_kv)}
        if snapshot_name:
            payload["snapshot_name"] = snapshot_name
        if model_slot:
            payload["model_slot"] = model_slot
        try:
            resp = await client.post(
                f"{self.base_url}/_router/wake",
                json=payload,
                headers=self._headers(),
                timeout=timeout,
            )
            data = resp.json() if resp.content else {}
            if isinstance(data, dict):
                return data
            return {"status": "error", "http_status": resp.status_code}
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    async def models(self, timeout: float = 4.0) -> list[dict[str, Any]]:
        client = await self._ensure_client()
        try:
            resp = await client.get(
                f"{self.base_url}/v1/models",
                headers=self._headers(),
                timeout=timeout,
            )
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and isinstance(data.get("data"), list):
                    return [m for m in data["data"] if isinstance(m, dict)]
        except Exception:
            pass
        return []

    async def metrics(self, timeout: float = 4.0) -> dict[str, float]:
        client = await self._ensure_client()
        for target in dict.fromkeys((self.telemetry_base_url, self.base_url)):
            try:
                resp = await client.get(
                    f"{target}/metrics",
                    headers={"Accept": "text/plain"},
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    parsed = parse_prometheus_metrics(resp.text)
                    if parsed:
                        return parsed
            except Exception:
                continue
        return {}

    async def lora_adapters(self, timeout: float = 4.0) -> list[dict[str, Any]]:
        client = await self._ensure_client()
        for target in dict.fromkeys((self.telemetry_base_url, self.base_url)):
            try:
                resp = await client.get(
                    f"{target}/lora-adapters",
                    headers=self._headers(),
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, list):
                        return [item for item in data if isinstance(item, dict)]
            except Exception:
                continue
        return []

    async def set_lora_adapters(
        self,
        adapters: list[dict[str, Any]],
        timeout: float = 10.0,
    ) -> bool:
        client = await self._ensure_client()
        try:
            resp = await client.post(
                f"{self.base_url}/lora-adapters",
                headers=self._headers(),
                json=adapters,
                timeout=timeout,
            )
            return resp.status_code == 200
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Streaming & Complete Chat Completions with ESE KV-Prefix Pinning
    # ------------------------------------------------------------------

    def build_chat_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int = 4096,
        seed: int | None = None,
        stream: bool = True,
        id_slot: int | None = None,
        cache_prompt: bool = True,
        reasoning_effort: str | None = None,
        logprobs: bool = False,
        n_probs: int = 1,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model or self.default_model or "local-model",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
            "cache_prompt": cache_prompt,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if top_p is not None:
            payload["top_p"] = top_p
        if top_k is not None:
            payload["top_k"] = top_k
        if seed is not None:
            payload["seed"] = seed
        if id_slot is not None and id_slot >= 0:
            payload["id_slot"] = int(id_slot)
        if reasoning_effort:
            payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
        if logprobs:
            n_p = max(1, int(n_probs))
            payload["logprobs"] = True
            payload["top_logprobs"] = n_p
            payload["n_probs"] = n_p
        if extra_body:
            payload.update(extra_body)
        return payload

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int = 4096,
        seed: int | None = None,
        id_slot: int | None = None,
        cache_prompt: bool = True,
        reasoning_effort: str | None = None,
        logprobs: bool = False,
        n_probs: int = 1,
        timeout: float | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream OpenAI/ESE SSE chunks with JSON non-streaming fallback."""
        client = await self._ensure_client()
        url = f"{self.base_url}/v1/chat/completions"
        payload = self.build_chat_payload(
            messages,
            model=model,
            tools=tools,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            seed=seed,
            stream=True,
            id_slot=id_slot,
            cache_prompt=cache_prompt,
            reasoning_effort=reasoning_effort,
            logprobs=logprobs,
            n_probs=n_probs,
            extra_body=extra_body,
        )
        req_timeout = httpx.Timeout(timeout or self.timeout, connect=10.0)

        async with client.stream(
            "POST",
            url,
            json=payload,
            headers=self._headers(stream=True),
            timeout=req_timeout,
        ) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"ESE server HTTP {resp.status_code}: {body}")

            ctype = (resp.headers.get("content-type") or "").lower()
            if "application/json" in ctype and "text/event-stream" not in ctype:
                raw = await resp.aread()
                data = json.loads(raw.decode("utf-8", errors="replace"))
                ch0 = (data.get("choices") or [{}])[0]
                msg = ch0.get("message") or {}
                tc_deltas = []
                for idx, tc in enumerate(msg.get("tool_calls") or []):
                    tc_deltas.append({"index": idx, **tc})
                yield StreamChunk(
                    content=str(msg.get("content") or ""),
                    reasoning=str(
                        msg.get("reasoning_content") or msg.get("reasoning") or ""
                    ),
                    tool_call_deltas=tc_deltas,
                    logprobs=extract_event_logprobs(data, ch0),
                    finish_reason=str(ch0.get("finish_reason") or "stop"),
                    usage=data.get("usage") or {},
                    timings=data.get("timings") or {},
                )
                return

            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    data_str = line[5:].strip()
                else:
                    continue
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                ch0 = (evt.get("choices") or [{}])[0] or {}
                delta = ch0.get("delta") or {}
                content = str(delta.get("content") or "")
                reasoning = str(
                    delta.get("reasoning_content") or delta.get("reasoning") or ""
                )
                tc_deltas = [
                    tc for tc in (delta.get("tool_calls") or []) if isinstance(tc, dict)
                ]
                lps = extract_event_logprobs(evt, ch0)
                finish_reason = str(ch0.get("finish_reason") or "")
                usage = evt.get("usage") or {}
                timings = evt.get("timings") or {}

                if (
                    content
                    or reasoning
                    or tc_deltas
                    or lps
                    or finish_reason
                    or usage
                    or timings
                ):
                    yield StreamChunk(
                        content=content,
                        reasoning=reasoning,
                        tool_call_deltas=tc_deltas,
                        logprobs=lps,
                        finish_reason=finish_reason,
                        usage=usage if isinstance(usage, dict) else {},
                        timings=timings if isinstance(timings, dict) else {},
                    )

    async def chat_complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int = 4096,
        seed: int | None = None,
        id_slot: int | None = None,
        cache_prompt: bool = True,
        reasoning_effort: str | None = None,
        logprobs: bool = False,
        n_probs: int = 1,
        timeout: float | None = None,
        on_chunk: Any | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatResponse:
        """Execute a streaming chat completion and assemble content, tool calls, and timings."""
        t0 = time.perf_counter()
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tc_acc: dict[int, dict[str, Any]] = {}
        finish_reason = ""
        usage: dict[str, Any] = {}
        timings: dict[str, Any] = {}
        sum_lp = 0.0
        lp_count = 0
        min_lp: float | None = None

        async for chunk in self.chat_stream(
            messages,
            model=model,
            tools=tools,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            seed=seed,
            id_slot=id_slot,
            cache_prompt=cache_prompt,
            reasoning_effort=reasoning_effort,
            logprobs=logprobs,
            n_probs=n_probs,
            timeout=timeout,
            extra_body=extra_body,
        ):
            if chunk.content:
                content_parts.append(chunk.content)
            if chunk.reasoning:
                reasoning_parts.append(chunk.reasoning)
            for td in chunk.tool_call_deltas:
                idx = int(td.get("index", len(tc_acc)))
                entry = tc_acc.setdefault(
                    idx, {"id": "", "name": "", "arguments": []}
                )
                if td.get("id"):
                    entry["id"] = str(td["id"])
                fn = td.get("function") or {}
                if isinstance(fn, dict):
                    if fn.get("name"):
                        entry["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        entry["arguments"].append(str(fn["arguments"]))
            for lp in chunk.logprobs:
                sum_lp += lp
                lp_count += 1
                if min_lp is None or lp < min_lp:
                    min_lp = lp
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
            if chunk.usage:
                usage.update(chunk.usage)
            if chunk.timings:
                timings.update(chunk.timings)
            if on_chunk is not None:
                res = on_chunk(chunk)
                if asyncio.iscoroutine(res):
                    await res

        wall_s = max(1e-6, time.perf_counter() - t0)
        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)

        tool_calls: list[ToolCall] = []
        for idx in sorted(tc_acc):
            entry = tc_acc[idx]
            raw_args = "".join(entry["arguments"])
            tool_calls.append(
                ToolCall(
                    id=entry["id"] or f"call_{idx}",
                    name=entry["name"],
                    arguments=_parse_json_arguments(raw_args),
                    raw_arguments=raw_args,
                )
            )

        prompt_tokens = int(
            usage.get("prompt_tokens")
            or timings.get("prompt_n")
            or 0
        )
        completion_tokens = int(
            usage.get("completion_tokens")
            or timings.get("predicted_n")
            or max(lp_count, (len(content) + len(reasoning)) // 4)
        )
        cached_tokens = int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or timings.get("cache_n")
            or 0
        )
        decode_tok_s = float(
            timings.get("predicted_per_second")
            or (completion_tokens / wall_s if completion_tokens > 0 else 0.0)
        )
        prompt_tok_s = float(timings.get("prompt_per_second") or 0.0)
        mean_lp = (sum_lp / lp_count) if lp_count > 0 else None

        return ChatResponse(
            content=content,
            reasoning=reasoning,
            tool_calls=tool_calls,
            finish_reason=finish_reason or ("tool_calls" if tool_calls else "stop"),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            decode_tok_s=decode_tok_s,
            prompt_tok_s=prompt_tok_s,
            wall_s=wall_s,
            sum_logprob=sum_lp,
            mean_logprob=mean_lp,
            min_token_logprob=min_lp,
            logprob_tokens=lp_count,
            slot_id=id_slot,
            timings=timings,
        )


def locate_ese_launcher(repo_root: Path | None = None) -> list[str] | None:
    """Find the local `tools/ese.py` script or `ese` executable for server auto-launch."""
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        return [sys.executable]
    if repo_root is not None:
        if os.name == "nt" and (repo_root / "ese.exe").is_file():
            return [str(repo_root / "ese.exe")]
        candidates.append(repo_root / "tools" / "ese.py")
    pkg_repo = Path(__file__).resolve().parents[3]
    if os.name == "nt" and (pkg_repo / "ese.exe").is_file():
        return [str(pkg_repo / "ese.exe")]
    candidates.append(pkg_repo / "tools" / "ese.py")
    for candidate in candidates:
        if candidate.is_file():
            return [sys.executable, str(candidate)]
    ese_bin = shutil.which("ese")
    if ese_bin:
        return [ese_bin]
    return None


async def auto_launch_ese_server(
    model_path: str | Path,
    *,
    repo_root: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    slots: int = 4,
    context: int | None = None,
    slot_save_dir: str | Path = "",
    startup_timeout: float = 60.0,
) -> tuple[subprocess.Popen[Any], ESEClient]:
    """Spawn a local ESE server via `tools/ese.py serve` and wait until `/health` is ready."""
    launcher = locate_ese_launcher(repo_root)
    if not launcher:
        raise RuntimeError("Could not locate `tools/ese.py` or `ese` binary to auto-launch server.")

    save_dir = Path(slot_save_dir).expanduser() if slot_save_dir else (Path.home() / ".cache" / "ese" / "slot_saves")
    try:
        save_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

    cmd = [
        *launcher,
        "serve",
        str(model_path),
        "--host",
        host,
        "--port",
        str(port),
        "--slots",
        str(max(1, slots)),
    ]
    if context is not None:
        cmd.extend(["--context", str(context)])
    cmd.extend(["--", "--slot-save-path", str(save_dir)])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env=dict(os.environ),
    )
    client = ESEClient(f"http://{host}:{port}")
    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = (proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else "")[:400]
            await client.aclose()
            raise RuntimeError(f"ESE server exited early (rc={proc.returncode}): {err}")
        status = await client.health(timeout=1.5)
        if status.get("ok"):
            return proc, client
        await asyncio.sleep(0.5)

    if os.name == "nt" and proc.pid:
        try:
            no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
                check=False,
                **({"creationflags": no_window} if no_window else {}),
            )
        except Exception:
            pass
    proc.terminate()
    await client.aclose()
    raise TimeoutError(f"ESE server did not become healthy within {startup_timeout:.0f}s")
