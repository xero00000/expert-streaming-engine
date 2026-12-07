import copy
import hashlib
import math
from fractions import Fraction
from unittest.mock import patch

import pytest

from tools import ese


def call(response, tokens=8):
    with patch.object(ese, "_http_json", return_value=response) as request:
        result = ese._completion_result(18091, "hello", tokens, 3407, 12.0)
        request.assert_called_once_with(
            18091,
            "/completion",
            {
                "prompt": "hello",
                "n_predict": tokens,
                "temperature": 0,
                "seed": 3407,
                "cache_prompt": False,
                "ignore_eos": True,
            },
            12.0,
        )
        return result


def reply(speed=None, *, tokens=8, prompt_n=5, predicted_n=None, predicted_ms=20.0, **extra_timings):
    timings = {
        "prompt_n": prompt_n,
        "predicted_n": tokens if predicted_n is None else predicted_n,
        "predicted_ms": predicted_ms,
        **extra_timings,
    }
    if speed is not _MISSING:
        timings["predicted_per_second"] = speed
    return {
        "content": "héllo 世界",
        "tokens_predicted": tokens,
        "tokens_evaluated": prompt_n,
        "truncated": False,
        "timings": timings,
    }


_MISSING = object()


def test_direct_valid_speed_preferred_and_content_digest_exact():
    p = reply(400.0, predicted_ms=20.0)
    before = copy.deepcopy(p)
    assert call(p) == (hashlib.sha256("héllo 世界".encode()).hexdigest(), 400.0) and p == before


@pytest.mark.parametrize(
    "tokens,ms",
    [(1, 1000), (3, 2000), (1, 1e305), (1000, 1e-302)],
)
def test_valid_direct_speed_is_positive_finite_float(tokens, ms):
    expected = float(Fraction(tokens) * 1000 / Fraction(ms))
    value = call(reply(expected, tokens=tokens, predicted_ms=ms), tokens=tokens)[1]
    assert type(value) is float and value == expected


@pytest.mark.parametrize(
    "speed",
    [True, False, 0, -1, float("nan"), float("inf"), float("-inf"), "25", 10**400, 25.0],
)
def test_bad_or_contradictory_direct_speed_is_eseerror(speed):
    with pytest.raises(ese.ESEError):
        call(reply(speed, tokens=8, predicted_ms=20.0))


def test_absent_or_null_speed_falls_back_to_valid_counters():
    assert call(reply(None, tokens=8, predicted_ms=20.0), tokens=8)[1] == 400.0
    assert call(reply(_MISSING, tokens=8, predicted_ms=20.0), tokens=8)[1] == 400.0


@pytest.mark.parametrize(
    "n,ms",
    [
        (10**307, 10**310),
        (10**400, 10**400),
        (10**400, 10**399),
        (1, 1e305),
        (10**305, 10**305),
        (8, 20.0),
    ],
)
def test_fallback_scales_exact_values_before_final_float(n, ms):
    expected = float(Fraction(n) * 1000 / Fraction(ms))
    actual = call(reply(None, tokens=n, predicted_ms=ms), tokens=n)[1]
    assert math.isfinite(actual) and actual > 0 and actual == pytest.approx(expected, rel=1e-14, abs=0)


@pytest.mark.parametrize(
    "n,ms",
    [(1, 1e-308), (10**400, 1), (1, 10**400), (10**306, 1e-10)],
)
def test_nonrepresentable_or_zero_derived_rate_is_eseerror(n, ms):
    with pytest.raises(ese.ESEError):
        call(reply(None, tokens=n, predicted_ms=ms), tokens=n)


@pytest.mark.parametrize(
    "n,ms",
    [(True, 1), (1, False), ("2", 1), (1, None), (-1, 1), (1, -2), (0, 1), (1, 0), (float("inf"), 1), (1, float("nan")), (object(), 1)],
)
def test_invalid_fallback_fields_are_eseerror(n, ms):
    with pytest.raises(ese.ESEError):
        call(reply(None, tokens=8, predicted_n=n, predicted_ms=ms), tokens=8)


@pytest.mark.parametrize(
    "value",
    [None, [], True, 1, "bad", {}, {"content": 1, "timings": {}}, {"content": "ok", "timings": []}],
)
def test_bad_response_container_and_required_fields_are_eseerror(value):
    with pytest.raises(ese.ESEError):
        call(value)


def test_transport_error_propagates_without_retry():
    with patch.object(ese, "_http_json", side_effect=ese.ESEError("transport failed")) as request:
        with pytest.raises(ese.ESEError, match="transport failed"):
            ese._completion_result(1, "x", 1, 1, 2)
        assert request.call_count == 1
