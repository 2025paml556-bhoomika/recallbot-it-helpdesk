"""Task 5(a): the cost arithmetic, checked by hand on a small case."""

from __future__ import annotations

import pytest

from src import cost

PRICE = {"model": "test", "input_per_m": 2.0, "output_per_m": 10.0, "cached_input_per_m": 0.1}


def _tokens():
    # 10 turns. 20 nlu calls of 2,000 input tokens, 10 chat calls of 500 input and 50 output.
    return {
        "run_id": "x",
        "turns": 10,
        "by_type": {
            "nlu": {"calls": 20, "input": 40_000, "output": 0},
            "chat": {"calls": 10, "input": 5_000, "output": 500},
        },
    }


def test_cost_without_caching_is_input_times_price_plus_output_times_price():
    # per turn: 4,500 input and 50 output. 10 turns, 1 user, 1 day.
    result = cost.monthly(_tokens(), turns_per_conversation=10, prefixes={"nlu": 1500, "chat": 400}, price=PRICE, users=1, days=1)
    assert result["input_tokens"] == pytest.approx(45_000)
    assert result["no_cache_usd"] == pytest.approx(45_000 * 2.0 / 1e6 + 500 * 10.0 / 1e6)


def test_a_prefix_below_the_minimum_is_not_cached():
    result = cost.monthly(_tokens(), turns_per_conversation=10, prefixes={"nlu": 1000, "chat": 400}, price=PRICE, users=1, days=1)
    assert result["cacheable_tokens"] == 0
    assert result["cache_usd"] == pytest.approx(result["no_cache_usd"])


def test_a_cacheable_prefix_is_billed_at_the_cached_price_plus_one_write_per_window():
    result = cost.monthly(_tokens(), turns_per_conversation=10, prefixes={"nlu": 1500, "chat": 400}, price=PRICE, users=1, days=1)
    assert result["cacheable_tokens"] == 20 * 1500
    windows = 24 * 60 / cost.CACHE_LIFETIME_MINUTES
    writes = 1500 * windows
    expected = (
        (45_000 - 30_000 - writes) * 2.0 / 1e6
        + 30_000 * 0.1 / 1e6
        + writes * 2.0 * cost.WRITE_FACTOR / 1e6
        + 500 * 10.0 / 1e6
    )
    assert result["cache_usd"] == pytest.approx(expected)


def test_a_lower_hit_rate_costs_more():
    full = cost.monthly(_tokens(), turns_per_conversation=10, prefixes={"nlu": 1500}, price=PRICE, hit_rate=1.0, users=1000, days=30)
    half = cost.monthly(_tokens(), turns_per_conversation=10, prefixes={"nlu": 1500}, price=PRICE, hit_rate=0.5, users=1000, days=30)
    assert half["cache_usd"] > full["cache_usd"]
    assert half["no_cache_usd"] == full["no_cache_usd"]


def test_scaling_by_turns_uses_the_logged_turn_count():
    short = cost.monthly(_tokens(), turns_per_conversation=10, prefixes={}, price=PRICE, users=1, days=1)
    long = cost.monthly(_tokens(), turns_per_conversation=20, prefixes={}, price=PRICE, users=1, days=1)
    assert long["no_cache_usd"] == pytest.approx(2 * short["no_cache_usd"])
