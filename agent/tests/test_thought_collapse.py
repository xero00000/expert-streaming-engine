"""Tests for 8-stream ESE Parallel Thought Collapse (early pruning, logprobs, clustering, verifier, synthesis)."""

from __future__ import annotations

import asyncio
import json

import httpx

from ese_agent.ese.client import ESEClient
from ese_agent.ese.slot_pool import SlotPool
from ese_agent.ese.thought_collapse import (
    CollapseConfig,
    ThoughtCollapseEngine,
    VerifyOutcome,
    has_repetition_loop,
)


def _sse_stream(chunks: list[dict]) -> bytes:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def test_repetition_detector() -> None:
    assert has_repetition_loop("abcd1234efgh " * 20) is True
    assert has_repetition_loop("def add(a, b):\n    return a + b\n") is False


def test_8_stream_parallel_thought_collapse_with_pruning_and_synthesis() -> None:
    seen_seeds: list[int] = []
    seen_slots: list[int] = []
    synth_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal synth_calls
        body = json.loads(request.content.decode("utf-8"))
        msgs = body["messages"]
        sys_txt = msgs[0]["content"]
        if "Chief Synthesizer" in sys_txt:
            synth_calls += 1
            sol = "```python\ndef fib(n: int) -> int:\n    if n <= 1:\n        return n\n    a, b = 0, 1\n    for _ in range(2, n + 1):\n        a, b = b, a + b\n    return b\n```"
            return httpx.Response(
                200,
                content=_sse_stream(
                    [
                        {"choices": [{"delta": {"content": sol}, "finish_reason": "stop"}], "usage": {"completion_tokens": 45}}
                    ]
                ),
                headers={"content-type": "text/event-stream"},
            )

        seed = int(body.get("seed", 0))
        seen_seeds.append(seed)
        if "id_slot" in body:
            seen_slots.append(int(body["id_slot"]))

        # Branch index derived from seed = 42 + i * 97
        idx = (seed - 42) // 97
        if idx == 1:
            # Degenerate repetition loop -> pruned mid-stream
            rep = "repeat this degenerate phrase forever! " * 20
            return httpx.Response(
                200,
                content=_sse_stream(
                    [
                        {"choices": [{"delta": {"content": rep[:200]}, "finish_reason": None}]},
                        {"choices": [{"delta": {"content": rep[200:400]}, "finish_reason": None}]},
                        {"choices": [{"delta": {"content": rep[400:]}, "finish_reason": "stop"}]},
                    ]
                ),
                headers={"content-type": "text/event-stream"},
            )
        if idx == 2:
            # Logprob collapse branch -> pruned mid-stream
            bad_lps = [{"token": "x", "logprob": -6.5} for _ in range(36)]
            return httpx.Response(
                200,
                content=_sse_stream(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {"content": "garbled low confidence tokens"},
                                    "logprobs": {"content": bad_lps},
                                    "finish_reason": None,
                                }
                            ]
                        },
                        {"choices": [{"delta": {"content": " more junk"}, "finish_reason": "stop"}]},
                    ]
                ),
                headers={"content-type": "text/event-stream"},
            )
        if idx == 3:
            # Buggy implementation (fails verifier)
            code = "```python\ndef fib(n: int) -> int:\n    return n + 1\n```"
            lps = [{"token": "a", "logprob": -0.4} for _ in range(12)]
        else:
            # Clean working implementations forming consensus cluster
            code = (
                "```python\n"
                "def fib(n: int) -> int:\n"
                "    if n <= 1:\n"
                "        return n\n"
                "    a, b = 0, 1\n"
                "    for _ in range(2, n + 1):\n"
                "        a, b = b, a + b\n"
                "    return b\n"
                "```"
            )
            lps = [{"token": "a", "logprob": -0.08 - 0.01 * idx} for _ in range(20)]

        return httpx.Response(
            200,
            content=_sse_stream(
                [
                    {
                        "choices": [
                            {
                                "delta": {"content": code},
                                "logprobs": {"content": lps},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 35},
                    }
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    def verify_fib(candidate: str) -> VerifyOutcome:
        # Execute candidate python block in isolated dict and test fib(0..10)
        import re

        m = re.search(r"```python\n(.*?)```", candidate, re.DOTALL)
        if not m:
            return VerifyOutcome(False, 0.0, "no_code_block")
        ns: dict = {}
        try:
            exec(m.group(1), ns, ns)
            fn = ns["fib"]
            expected = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55]
            got = [fn(i) for i in range(len(expected))]
            if got == expected:
                return VerifyOutcome(True, 1.0, "all_passed")
            return VerifyOutcome(False, 0.2, f"mismatch:{got}")
        except Exception as exc:
            return VerifyOutcome(False, 0.0, str(exc))

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        pool = SlotPool(total_slots=8)
        async with ESEClient("http://mock.ese:8080", default_model="ese-test", transport=transport) as client:
            engine = ThoughtCollapseEngine(
                client,
                CollapseConfig(
                    model="ese-test",
                    n_branches=8,
                    top_k=4,
                    prune_check_interval_chars=80,
                    logprob_collapse_min_tokens=32,
                ),
                slot_pool=pool,
            )
            progress_events: list[dict] = []
            res = await engine.collapse(
                "Implement iterative fib(n) in Python.",
                verifier=verify_fib,
                on_progress=progress_events.append,
            )

        assert res.n_branches == 8
        assert len(seen_seeds) == 8
        assert len(set(seen_slots)) >= 2  # fanned out across multiple ESE slots
        assert res.n_pruned == 2
        assert res.prune_reasons.get("repetition_loop") == 1
        assert res.prune_reasons.get("logprob_collapse") == 1
        assert res.n_completed == 6
        assert synth_calls == 1
        assert res.synthesizer_called is True
        assert res.synthesizer_passed is True
        assert res.selected_source == "synthesizer"
        assert res.final_verification is not None and res.final_verification.passed is True
        assert len(progress_events) == 8

    asyncio.run(_run())


def test_thought_collapse_falls_back_to_verified_winner_if_synthesizer_regresses() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sys_txt = body["messages"][0]["content"]
        if "Chief Synthesizer" in sys_txt:
            # Broken synthesis
            content = "```python\ndef double(x): return x + 999\n```"
        else:
            content = "```python\ndef double(x): return x * 2\n```"
        return httpx.Response(
            200,
            content=_sse_stream([{"choices": [{"delta": {"content": content}, "finish_reason": "stop"}]}]),
            headers={"content-type": "text/event-stream"},
        )

    def verify_double(txt: str) -> VerifyOutcome:
        ok = "x * 2" in txt
        return VerifyOutcome(ok, 1.0 if ok else 0.0, "ok" if ok else "wrong")

    async def _run() -> None:
        async with ESEClient("http://mock.ese:8080", transport=httpx.MockTransport(handler)) as client:
            engine = ThoughtCollapseEngine(client, CollapseConfig(n_branches=4, top_k=2))
            res = await engine.collapse("Write double(x)", verifier=verify_double)
        assert res.synthesizer_passed is False
        assert res.selected_source == "verified_branch_fallback"
        assert "x * 2" in res.final_solution

    asyncio.run(_run())
