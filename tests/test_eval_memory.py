"""Task 3(c): extraction precision and recall against the planted facts."""

from __future__ import annotations

from src import eval_memory


def _conversation():
    return {
        "turns": [
            {"turn": 1, "user": "U1", "facts": [{"key": "os", "value": "Windows 11"}]},
            {"turn": 2, "user": "U1", "facts": [{"key": "personal_phone", "value": "98220 11435"}]},
            {"turn": 3, "user": "U1", "updates": [{"key": "office", "old": "Pune", "new": "Hyderabad"}]},
            {"turn": 4, "user": "U1", "forgets": [{"key": "personal_phone", "value": "98220 11435"}]},
        ]
    }


def _row(rid, key, value, status="active", user="U1"):
    return {"id": rid, "user": user, "key": key, "value": value, "source_turn": 1, "status": status}


def test_a_forgotten_value_is_not_planted():
    wanted, forgets = eval_memory.planted_facts(_conversation())
    assert wanted == {("U1", "os", "Windows 11"), ("U1", "office", "Hyderabad")}
    assert len(forgets) == 1


def test_recall_and_precision_count_matching_rows():
    store = [
        _row("sem-1", "os", "Windows 11"),
        _row("sem-2", "asset_id", "LAP-T14G3"),
    ]
    result = eval_memory.score(_conversation(), store)
    assert result["planted"] == 2
    assert result["found"] == 1
    assert result["recall"] == 0.5
    assert result["precision"] == 0.5
    assert result["missing"] == [("U1", "office", "Hyderabad")]
    assert [row["id"] for row in result["extra_rows"]] == ["sem-2"]


def test_a_superseded_row_with_a_planted_value_still_counts_as_found():
    store = [_row("sem-1", "os", "Windows 11", status="superseded"), _row("sem-2", "office", "Hyderabad")]
    result = eval_memory.score(_conversation(), store)
    assert result["recall"] == 1.0
    assert result["superseded_rows"] == 1


def test_a_forgotten_value_left_in_the_store_is_reported():
    store = [_row("sem-1", "personal_phone", "98220 11435")]
    result = eval_memory.score(_conversation(), store)
    assert len(result["forgotten_value_still_stored"]) == 1


def test_an_empty_store_scores_zero_without_dividing_by_zero():
    result = eval_memory.score(_conversation(), [])
    assert result["recall"] == 0.0
    assert result["precision"] == 0.0
