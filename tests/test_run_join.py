"""Session A and Session B run as two processes and share one transcript."""

from __future__ import annotations

import json

import pytest

from src import run as run_module
from src.run import _join_saved


def _transcript(run_id: str, names: list[str]) -> dict:
    return {
        "config": "no_rag",
        "run_id": run_id,
        "initial_state": {"marker": run_id},
        "sessions": [{"session": name, "turns": [], "probes": []} for name in names],
    }


def test_session_b_keeps_session_a_of_the_same_run(tmp_path):
    path = tmp_path / "transcript.json"
    path.write_text(json.dumps(_transcript("abl-no_rag-r1", ["A"])), encoding="utf-8")

    joined = _join_saved(path, _transcript("abl-no_rag-r1", ["B"]), ("B",))

    assert [row["session"] for row in joined["sessions"]] == ["A", "B"]
    assert joined["initial_state"] == {"marker": "abl-no_rag-r1"}


def test_a_run_with_another_id_does_not_join_the_old_file(tmp_path):
    path = tmp_path / "transcript.json"
    path.write_text(json.dumps(_transcript("abl-no_rag-r1", ["A"])), encoding="utf-8")

    fresh = _transcript("abl-no_rag-r2", ["B"])
    joined = _join_saved(path, fresh, ("B",))

    assert [row["session"] for row in joined["sessions"]] == ["B"]


def test_a_run_that_starts_at_session_a_starts_a_new_transcript(tmp_path):
    path = tmp_path / "transcript.json"
    path.write_text(json.dumps(_transcript("abl-no_rag-r1", ["A", "B"])), encoding="utf-8")

    fresh = _transcript("abl-no_rag-r1", ["A"])
    joined = _join_saved(path, fresh, ("A",))

    assert [row["session"] for row in joined["sessions"]] == ["A"]


def test_a_second_run_of_session_b_replaces_the_old_session_b(tmp_path):
    path = tmp_path / "transcript.json"
    path.write_text(json.dumps(_transcript("abl-no_rag-r1", ["A", "B"])), encoding="utf-8")

    joined = _join_saved(path, _transcript("abl-no_rag-r1", ["B"]), ("B",))

    assert [row["session"] for row in joined["sessions"]] == ["A", "B"]


def test_two_runs_in_two_calls_write_both_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(run_module, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(run_module, "RUN_ID", "r1")
    monkeypatch.setattr(run_module, "load_turns", lambda name: [])
    monkeypatch.setattr(run_module, "load_probes", lambda name: [])

    run_module.run_config("no_rag", sessions=("A",), ask_probes=False)
    run_module.run_config("no_rag", sessions=("B",), ask_probes=False)

    saved = json.loads((tmp_path / "no_rag" / "transcript.json").read_text(encoding="utf-8"))
    assert [row["session"] for row in saved["sessions"]] == ["A", "B"]


@pytest.mark.parametrize("names", [["A"], ["B"], ["A", "B"]])
def test_the_join_keeps_the_sessions_sorted(tmp_path, names):
    path = tmp_path / "missing.json"
    result = _join_saved(path, _transcript("x", names), tuple(names))
    assert [row["session"] for row in result["sessions"]] == names
