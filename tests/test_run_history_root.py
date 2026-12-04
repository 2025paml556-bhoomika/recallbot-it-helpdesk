"""Each history run keeps its state in its own folder.

An old run left working notes in results/history_runs/summary/. A later run
loaded them, so it made no summary call. These tests keep a run from reading
the folder of an older run. No test calls Ollama.
"""

from __future__ import annotations

import json

import pytest

from src import run_history


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    monkeypatch.setattr(
        "src.agent.understand",
        lambda text, **kwargs: {"intent": "out_of_scope", "source": "rule", "slots": {}},
    )
    monkeypatch.setattr("src.nlu.understand", lambda text, **kwargs: {"intent": "out_of_scope", "source": "rule", "slots": {}})
    monkeypatch.setattr("src.agent.chat", lambda prompt, **kwargs: "Stub reply.")
    monkeypatch.setattr("src.memory.chat", lambda prompt, **kwargs: "Stub reply.")


def _turns() -> list[dict]:
    return [{"turn": 1, "session": "A", "user": "U1", "text": "Hello there."}]


def test_a_run_writes_into_a_folder_named_by_its_run_id(tmp_path, monkeypatch):
    monkeypatch.setattr(run_history, "RUN_ROOT", tmp_path)
    monkeypatch.setattr(run_history, "RUN_ID", "r99")

    transcript = run_history.run_strategy("trim", _turns(), [])

    assert transcript["run_id"] == "stm-trim-r99"
    own = json.loads((tmp_path / "r99" / "trim" / "transcript.json").read_text(encoding="utf-8"))
    assert own["run_id"] == "stm-trim-r99"
    assert (tmp_path / "r99" / "trim" / "helpdesk.sqlite").exists() or (tmp_path / "r99" / "trim" / "memory").exists()


def test_the_newest_transcript_is_copied_to_the_strategy_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(run_history, "RUN_ROOT", tmp_path)
    monkeypatch.setattr(run_history, "RUN_ID", "r99")

    run_history.run_strategy("full", _turns(), [])

    latest = json.loads((tmp_path / "full" / "transcript.json").read_text(encoding="utf-8"))
    assert latest["run_id"] == "stm-full-r99"


def test_a_run_does_not_load_the_notes_of_an_older_run(tmp_path, monkeypatch):
    monkeypatch.setattr(run_history, "RUN_ROOT", tmp_path)
    # The old layout: notes in results/history_runs/summary/memory/U1/A.json.
    old = tmp_path / "summary" / "memory" / "U1" / "A.json"
    old.parent.mkdir(parents=True)
    old.write_text(json.dumps({"user": "U1", "session": "A", "summary": "OLD NOTES", "covered": 26}), encoding="utf-8")
    monkeypatch.setattr(run_history, "RUN_ID", "r99")

    run_history.run_strategy("summary", _turns(), [])

    saved = tmp_path / "r99" / "summary" / "memory" / "U1" / "A.json"
    assert not saved.exists() or "OLD NOTES" not in saved.read_text(encoding="utf-8")


def test_a_run_refuses_a_folder_that_already_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(run_history, "RUN_ROOT", tmp_path)
    monkeypatch.setattr(run_history, "RUN_ID", "r99")
    (tmp_path / "r99" / "trim").mkdir(parents=True)

    with pytest.raises(SystemExit):
        run_history.run_strategy("trim", _turns(), [])
