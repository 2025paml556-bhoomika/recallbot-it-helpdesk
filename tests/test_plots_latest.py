"""The plot uses the newest run of each strategy and ignores earlier runs."""

from __future__ import annotations

from src.plots import latest_runs, reply_series, strategy_of, totals


def _call(run_id: str, turn: int, tokens: int, kind: str = "chat") -> dict:
    return {"run_id": run_id, "turn": turn, "call_type": kind, "input_tokens": tokens}


def test_strategy_of_reads_the_run_id_with_a_suffix():
    assert strategy_of("stm-full-r56") == "full"
    assert strategy_of("stm-summary") == "summary"
    assert strategy_of("abl-hybrid-r55") is None
    assert strategy_of("stm-other-r56") is None


def test_the_newest_run_of_a_strategy_is_the_last_one_in_the_log():
    calls = [
        _call("stm-summary", 1, 10),
        _call("stm-summary-r56", 1, 20),
        _call("stm-full-r56", 1, 30),
    ]
    assert latest_runs(calls) == {"summary": "stm-summary-r56", "full": "stm-full-r56"}


def test_an_earlier_partial_run_is_left_out_of_the_series_and_totals():
    calls = [
        _call("stm-summary", 1, 10),
        _call("stm-summary", 2, 10),
        _call("stm-summary-r56", 1, 20),
        _call("stm-summary-r56", 2, 25),
        _call("stm-summary-r56", 2, 7, kind="summary"),
    ]
    assert reply_series(calls)["summary"] == [(1, 20), (2, 25)]
    assert totals(calls)["summary"] == {"chat": 45, "summary": 7}


def test_other_run_ids_do_not_change_the_chart():
    calls = [_call("abl-hybrid-r55", 1, 99), _call("stm-trim-r56", 1, 5)]
    assert reply_series(calls)["trim"] == [(1, 5)]
    assert totals(calls)["trim"]["chat"] == 5
