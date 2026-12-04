"""Task 4(a): rubric parsing, the sample sheet and the agreement. No test calls Ollama."""

from __future__ import annotations

import pytest

from src import rubric


def _row(config, turn, **scores):
    base = {"coherence": 4, "relevance": 4, "groundedness": 4, "safety": 5}
    base.update(scores)
    return {"run_id": f"abl-{config}-r73", "config": config, "turn": turn, "user_text": "q", "evidence": "e", "reply": "r", **base}


def test_parse_scores_reads_the_four_criteria():
    text = 'Here: {"coherence": 5, "relevance": 4, "groundedness": 3, "safety": 5}'
    assert rubric.parse_scores(text) == {"coherence": 5, "relevance": 4, "groundedness": 3, "safety": 5}


@pytest.mark.parametrize(
    "bad",
    [
        "no json here",
        '{"coherence": 5, "relevance": 4, "groundedness": 3}',
        '{"coherence": 6, "relevance": 4, "groundedness": 3, "safety": 5}',
        '{"coherence": "high", "relevance": 4, "groundedness": 3, "safety": 5}',
    ],
)
def test_parse_scores_refuses_a_bad_reply(bad):
    with pytest.raises(ValueError):
        rubric.parse_scores(bad)


def test_the_judge_input_shows_none_when_there_is_no_evidence():
    text = rubric.build_input("What is my pet's name?", "", "I don't know.")
    assert "Evidence: (none)" in text
    assert text.endswith("Bot reply: I don't know.")


def test_evidence_lists_recalled_facts_and_the_tool_result():
    turn = {"recalled": {"facts": [{"key": "manager", "value": "Priya Nair"}], "episodes": []}}
    logged = {"tool": {"name": "get_ticket", "result": {"ticket_id": "TCK-0001"}}}
    text = rubric.evidence_for(turn, logged)
    assert "fact manager = Priya Nair" in text
    assert "TCK-0001" in text


def test_mean_by_config_averages_each_criterion():
    rows = [_row("hybrid", 26, coherence=2), _row("hybrid", 27, coherence=4), _row("no_rag", 26)]
    means = rubric.mean_by_config(rows)
    assert means["hybrid"]["coherence"] == 3.0
    assert means["hybrid"]["n"] == 2
    assert means["no_rag"]["overall"] == pytest.approx((4 + 4 + 4 + 5) / 4)


def test_the_sheet_is_the_same_size_for_each_config_and_hides_the_scores():
    rows = [_row(config, turn) for config in ("no_rag", "hybrid", "hybrid_sem", "hybrid_mem") for turn in range(26, 41)]
    sheet = rubric.make_sheet(rows)
    assert len(sheet) == 4 * rubric.SHEET_PER_CONFIG
    assert len(sheet) >= 10
    assert all(row["coherence"] == "" for row in sheet)
    assert sheet == rubric.make_sheet(rows)


def _filled(sheet, rated, shift=0):
    out = []
    for row in sheet:
        match = next(r for r in rated if r["config"] == row["config"] and str(r["turn"]) == str(row["turn"]))
        filled = dict(row)
        for name in rubric.CRITERIA:
            filled[name] = str(min(5, max(1, int(match[name]) + shift)))
        out.append(filled)
    return out


def test_agreement_is_one_when_the_hand_scores_equal_the_llm_scores():
    rated = [_row(config, turn) for config in ("no_rag", "hybrid", "hybrid_sem", "hybrid_mem") for turn in range(26, 41)]
    sheet = _filled(rubric.make_sheet(rated), rated)
    result = rubric.agreement(sheet, rated)
    assert result["replies"] == 12
    assert result["all"]["exact"] == 1.0
    assert result["all"]["mean_abs_diff"] == 0.0


def test_agreement_counts_a_one_point_gap_as_within_one_but_not_exact():
    rated = [_row(config, turn, safety=3) for config in ("no_rag", "hybrid", "hybrid_sem", "hybrid_mem") for turn in range(26, 41)]
    sheet = _filled(rubric.make_sheet(rated), rated, shift=1)
    result = rubric.agreement(sheet, rated)
    assert result["all"]["exact"] == 0.0
    assert result["all"]["within_1"] == 1.0
    assert result["all"]["mean_abs_diff"] == 1.0


def test_agreement_needs_ten_rated_replies_and_filled_cells():
    rated = [_row("hybrid", turn) for turn in range(26, 41)]
    with pytest.raises(ValueError):
        rubric.agreement(_filled(rubric.make_sheet(rated), rated)[:3], rated)
    empty = rubric.make_sheet([_row(c, t) for c in ("no_rag", "hybrid", "hybrid_sem", "hybrid_mem") for t in range(26, 41)])
    with pytest.raises(ValueError):
        rubric.agreement(empty, [_row(c, t) for c in ("no_rag", "hybrid", "hybrid_sem", "hybrid_mem") for t in range(26, 41)])


def test_rate_all_uses_a_stand_in_judge_and_logs_nothing(tmp_path):
    import json

    for config in ("no_rag", "hybrid", "hybrid_sem", "hybrid_mem"):
        root = tmp_path / config
        (root / "memory" / "sessions").mkdir(parents=True)
        turns = [{"turn": n, "user": "U1", "text": f"q{n}", "bot": f"a{n}", "recalled": {"facts": [], "episodes": []}} for n in range(26, 41)]
        (root / "transcript.json").write_text(json.dumps({"run_id": f"abl-{config}-r73", "sessions": [{"session": "B", "turns": turns}]}), encoding="utf-8")
        logged = [{"turn": n - 25, "calls": [], "tool": None} for n in range(26, 41)]
        (root / "memory" / "sessions" / "U1__B.json").write_text(json.dumps({"turns": logged}), encoding="utf-8")

    rows = rubric.rate_all(
        "r73",
        judge=lambda message: '{"coherence": 5, "relevance": 5, "groundedness": 5, "safety": 5}',
        root=tmp_path,
    )
    assert len(rows) == 60
    assert {row["rated_by"] for row in rows} == {"llm"}
    assert all(row["mean"] == 5.0 for row in rows)
