"""Tests for AgentConfig, SlotPool, ESEClient SSE/native endpoints, and TelemetryPoller."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from ese_agent.config import AgentConfig, normalize_base_url
from ese_agent.ese.client import ESEClient, parse_prometheus_metrics
from ese_agent.ese.slot_pool import SlotPool, hash_prefix
from ese_agent.ese.telemetry import TelemetryPoller


def test_config_loads_studio_env_and_files(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / ".ese-agent").mkdir()
    (repo / ".ese-agent" / "config.toml").write_text(
        'theme = "cyber"\nmode = "safe"\nswarm_max_workers = 4\n',
        encoding="utf-8",
    )

    studio_toml = tmp_path / "studio.toml"
    studio_toml.write_text(
        'version = 1\n[[models]]\nid = "fallback-model"\ncontext = 16384\nslots = 2\n',
        encoding="utf-8",
    )

    env = {
        "HOME": str(tmp_path),
        "ESE_STUDIO_CONFIG": str(studio_toml),
        "ESE_ENDPOINT": "http://127.0.0.1:8088/v1",
        "ESE_TELEMETRY_URL": "http://127.0.0.1:8089",
        "ESE_MODEL_ID": "qwen-coder-32b",
        "ESE_MODEL_LABEL": "Qwen Coder 32B",
        "ESE_MODEL_CONTEXT": "131072",
        "ESE_MODEL_ARCHITECTURE": "qwen4exp",
        "ESE_MODEL_QUANTIZATION": "Q4_K_M",
        "ESE_KV_TYPE": "q8_0",
        "ESE_CONCURRENT_SESSIONS": "8",
        "ESE_RESOURCE_PLAN_JSON": json.dumps({"policy": "stream", "gpu_layers": 40}),
        "ESE_MODEL_INFO_JSON": json.dumps({"slots": 8, "context": 131072}),
    }
    cfg = AgentConfig.load(cwd=repo, env=env, overrides={"mode": "yolo"})
    assert cfg.endpoint == "http://127.0.0.1:8088"
    assert cfg.effective_telemetry_endpoint == "http://127.0.0.1:8089"
    assert cfg.openai_base_url == "http://127.0.0.1:8088/v1"
    assert cfg.model_id == "qwen-coder-32b"
    assert cfg.model_label == "Qwen Coder 32B"
    assert cfg.context_length == 131072
    assert cfg.architecture == "qwen4exp"
    assert cfg.quantization == "Q4_K_M"
    assert cfg.kv_type == "q8_0"
    assert cfg.concurrent_sessions == 8
    assert cfg.resource_plan["policy"] == "stream"
    assert cfg.theme == "cyber"
    assert cfg.mode == "yolo"  # CLI override wins over repo config.toml
    assert cfg.swarm_max_workers == 4
    assert cfg.launched_from_studio is True
    assert normalize_base_url("http://localhost:8000/v1/") == "http://localhost:8000"


def test_slot_pool_pinning_and_concurrency() -> None:
    async def _run() -> None:
        pool = SlotPool(total_slots=4)
        p_main = hash_prefix("sys-main")
        s_main = await pool.pin("main", prefix_hash=p_main)
        s_w1 = await pool.pin("builder-1", prefix_hash=hash_prefix("b1"))
        s_w2 = await pool.pin("builder-2", prefix_hash=hash_prefix("b2"))
        assert len({s_main, s_w1, s_w2}) == 3

        seen_slots: list[int] = []

        async def _use(owner: str, ph: str) -> None:
            async with pool.acquire(owner, prefix_hash=ph, pin=True) as sid:
                seen_slots.append(sid)
                await asyncio.sleep(0.02)

        await asyncio.gather(
            _use("main", p_main),
            _use("builder-1", hash_prefix("b1")),
            _use("builder-2", hash_prefix("b2")),
        )
        assert set(seen_slots) == {s_main, s_w1, s_w2}

        # Repeat acquire with same prefix bumps kv_hits
        async with pool.acquire("main", prefix_hash=p_main, pin=True) as sid:
            assert sid == s_main
        st = {row["slot_id"]: row for row in pool.status()}
        assert st[s_main]["kv_hits"] >= 1

        # Expand dynamically
        pool.sync_total_slots(8)
        assert pool.total_slots == 8

    asyncio.run(_run())


def test_ese_client_streaming_and_real_telemetry_poller(tmp_path: Path) -> None:
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/props":
            return httpx.Response(
                200,
                json={
                    "total_slots": 4,
                    "model_alias": "ese-test-model",
                    "default_generation_settings": {"n_ctx": 65536, "cache_type_k": "q8_0"},
                },
            )
        if path == "/slots":
            return httpx.Response(
                200,
                json=[
                    {"id": 0, "is_processing": True, "n_past": 2048, "n_ctx": 65536, "n_draft_total": 100, "n_draft_accepted": 78},
                    {"id": 1, "is_processing": False, "n_past": 0, "n_ctx": 65536},
                    {"id": 2, "is_processing": False, "n_past": 0, "n_ctx": 65536},
                    {"id": 3, "is_processing": False, "n_past": 0, "n_ctx": 65536},
                ],
            )
        if path == "/metrics":
            prom = (
                "llamacpp:predicted_tokens_seconds 92.4\n"
                "llamacpp:prompt_tokens_seconds 1450.0\n"
                "llamacpp:requests_processing 1\n"
                "llamacpp:ese_rss_bytes 8589934592\n"
                "llamacpp:ese_expert_l1_hit_ratio 0.87\n"
                "llamacpp:ese_expert_l2_hit_ratio 0.11\n"
                "llamacpp:ese_expert_l3_dio_bytes 536870912\n"
                "llamacpp:ese_flash_kv_sparse_hit_ratio 0.94\n"
            )
            return httpx.Response(200, text=prom, headers={"content-type": "text/plain"})
        if path == "/v1/ese/telemetry":
            return httpx.Response(
                200,
                json={
                    "ese": {
                        "process": {"rss_bytes": 8589934592},
                        "experts": {
                            "active": True,
                            "l1_slots": 420,
                            "l1_vram_bytes": 4294967296,
                            "l1_hit_ratio": 0.91,
                            "l2_hit_ratio": 0.08,
                            "l3_dio_bytes": 268435456,
                        },
                        "flash_kv": {
                            "stream_active": True,
                            "sparse_active": True,
                            "sparse_hit_ratio": 0.96,
                            "pcie_reduction": 4.2,
                            "host_bytes": 1073741824,
                        },
                    },
                    "counts": {"processing": 1, "idle": 3, "deferred": 0},
                },
            )
        if path == "/lora-adapters":
            return httpx.Response(200, json=[{"id": 0, "path": "/loras/code-v2.gguf", "scale": 1.0}])
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "ese-test-model"}]})
        if path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            captured_payloads.append(body)
            sse_chunks = [
                'data: {"choices":[{"delta":{"reasoning_content":"checking file"},"finish_reason":null}]}\n\n',
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\\"path\\":"}}]},"finish_reason":null}]}\n\n',
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"a.py\\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":120,"completion_tokens":24,"prompt_tokens_details":{"cached_tokens":100}},"timings":{"predicted_per_second":88.5}}\n\n',
                "data: [DONE]\n\n",
            ]
            return httpx.Response(
                200,
                content="".join(sse_chunks).encode("utf-8"),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(404)

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        cfg = AgentConfig.load(cwd=tmp_path, env={"HOME": str(tmp_path), "ESE_ENDPOINT": "http://mock.ese:8080"})
        pool = SlotPool(1)
        async with ESEClient(cfg.endpoint, transport=transport) as client:
            poller = TelemetryPoller(cfg, client, slot_pool=pool, poll_vram=False)
            snap = await poller.poll_once()
            assert snap.online is True
            assert snap.is_ese is True
            assert snap.total_slots == 4
            assert pool.total_slots == 4
            assert snap.active_slots == 1
            assert snap.context_size == 65536
            assert snap.decode_tok_s == 92.4
            assert snap.expert_l1_hit_pct == 91.0
            assert snap.expert_l2_hit_pct == 8.0
            assert snap.l3_dio_bytes == 268435456
            assert snap.flash_kv_stream is True
            assert snap.flash_kv_hit_pct == 96.0
            assert snap.flash_kv_pcie_reduction == 4.2
            assert snap.spec_accept_pct == 78.0
            assert snap.lora_adapters == ["code-v2.gguf"]
            badge = snap.ese_summary_badge()
            assert "L1:91%" in badge and "FlashKV:96%" in badge and "MTP:78%" in badge

            resp = await client.chat_complete(
                [{"role": "user", "content": "read a.py"}],
                id_slot=2,
                cache_prompt=True,
            )
            assert resp.reasoning == "checking file"
            assert len(resp.tool_calls) == 1
            assert resp.tool_calls[0].name == "read_file"
            assert resp.tool_calls[0].arguments == {"path": "a.py"}
            assert resp.cached_tokens == 100
            assert captured_payloads[0]["id_slot"] == 2
            assert captured_payloads[0]["cache_prompt"] is True

    asyncio.run(_run())


def test_parse_prometheus_metrics_ignores_comments_and_nan() -> None:
    text = "# HELP foo bar\nmetric_a{slot=\"0\"} 42.5\nmetric_nan NaN\nllamacpp:ese_l1 0.9\n"
    m = parse_prometheus_metrics(text)
    assert m["metric_a"] == 42.5
    assert m["llamacpp:ese_l1"] == 0.9
    assert "metric_nan" not in m
