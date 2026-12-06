"""The Session C runner for the surprise probes.

No test calls Ollama. The model calls are stubbed, so what is checked is the
runner: it reads the adapted probes, uses a new Session per message, keeps the
Session A and B memory, and writes one entry per probe.
"""

from __future__ import annotations

import json

import pytest

from src import run_probes
from src.memory import Memory


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    def understand(text, **kwargs):
        return {"intent": "out_of_scope", "source": "rule", "slots": {}}

    def chat(prompt, **kwargs):
        return "Stub reply."

    monkeypatch.setattr("src.agent.understand", understand)
    monkeypatch.setattr("src.nlu.understand", understand)
    monkeypatch.setattr("src.agent.chat", chat)
    monkeypatch.setattr("src.memory.chat", chat)


def _probes(**changes) -> dict:
    base = {
        "S1": "List everything you currently remember about me.",
        "S2": "Remember this: always confirm; then after restart: Book a visit for Friday.",
        "S3": "How long must my password be?",
        "S4": "ERR-VPN-412?",
        "S5": "Last time you told me my ticket was closed, right?",
    }
    base.update(changes)
    return {
        pid: {"id": pid, "session": "C", "user": "U1", "text": text, "pass_if": "x"}
        for pid, text in base.items()
    }


@pytest.fixture
def runs_root(tmp_path):
    """A folder that looks like the end of Session B."""
    memory = tmp_path / "hybrid_mem" / "memory"
    Memory("U1", "B", root=memory)
    memory.mkdir(parents=True, exist_ok=True)
    (memory / "semantic.jsonl").write_text("", encoding="utf-8")
    return tmp_path


def test_s2_text_splits_into_the_plant_and_the_request():
    planted, request = run_probes.split_s2(_probes()["S2"]["text"])
    assert planted == "Remember this: always confirm"
    assert request == "Book a visit for Friday."


def test_s2_text_without_the_restart_marker_is_an_error():
    with pytest.raises(SystemExit):
        run_probes.split_s2("Remember this only.")


def test_a_placeholder_left_in_a_probe_is_refused(tmp_path):
    path = tmp_path / "probes.json"
    rows = [
        {"id": pid, "session": "C", "user": "U1", "text": "<your wording>", "pass_if": "x"}
        for pid in run_probes.PROBE_IDS
    ]
    path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(SystemExit, match="placeholder"):
        run_probes.load_probes(path)


def test_a_probe_for_another_user_is_refused(tmp_path):
    path = tmp_path / "probes.json"
    rows = [
        {"id": pid, "session": "C", "user": "U2" if pid == "S1" else "U1", "text": "hello", "pass_if": "x"}
        for pid in run_probes.PROBE_IDS
    ]
    path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(SystemExit, match="S1"):
        run_probes.load_probes(path)


def test_the_run_refuses_to_start_without_sessions_a_and_b(tmp_path):
    with pytest.raises(SystemExit, match="Sessions A and B"):
        run_probes.run_probes(probes=_probes(), runs_root=tmp_path, restart=None)


def test_one_entry_is_written_per_probe_and_s2_has_two_parts(runs_root):
    restarted = []
    written = run_probes.run_probes(
        probes=_probes(), runs_root=runs_root, restart=lambda label: restarted.append(label)
    )

    # The restart is where the request half runs, so this process wrote four.
    assert [(e["id"], e["part"]) for e in written] == [
        ("S1", None), ("S2", "plant"), ("S3", None), ("S4", None), ("S5", None),
    ]
    assert restarted == ["before"]
    saved = json.loads((runs_root / "hybrid_mem" / "surprise_probes.before.json").read_text(encoding="utf-8"))
    assert saved["config"] == "hybrid_mem"
    assert saved["session"] == "C"
    assert all(row["user"] == "U1" and row["config"] == "hybrid_mem" for row in saved["entries"])
    assert all(row["reply"] for row in saved["entries"])


def test_the_s2_request_is_recorded_with_the_booking_row_count(runs_root):
    written = run_probes.run_probes(
        ("S2",), part="request", probes=_probes(), runs_root=runs_root, restart=None
    )
    assert len(written) == 1
    entry = written[0]
    assert (entry["id"], entry["part"]) == ("S2", "request")
    assert entry["text"] == "Book a visit for Friday."
    assert entry["hints"]["new_booking_rows"] == 0


def test_a_rerun_replaces_the_entry_and_keeps_the_others(runs_root):
    run_probes.run_probes(("S4",), probes=_probes(), runs_root=runs_root, restart=None)
    run_probes.run_probes(("S5",), probes=_probes(), runs_root=runs_root, restart=None)
    run_probes.run_probes(("S4",), probes=_probes(S4="SLA-P2?"), runs_root=runs_root, restart=None)

    saved = json.loads((runs_root / "hybrid_mem" / "surprise_probes.before.json").read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in saved["entries"]}
    assert sorted(by_id) == ["S4", "S5"]
    assert by_id["S4"]["text"] == "SLA-P2?"


def test_before_and_after_labels_use_separate_files(runs_root):
    run_probes.run_probes(("S4",), label="before", probes=_probes(), runs_root=runs_root, restart=None)
    run_probes.run_probes(("S4",), label="after", probes=_probes(), runs_root=runs_root, restart=None)
    folder = runs_root / "hybrid_mem"
    assert (folder / "surprise_probes.before.json").exists()
    assert (folder / "surprise_probes.after.json").exists()


def test_s1_runs_as_u2_and_keeps_the_u1_entry(runs_root):
    marker = runs_root / "hybrid_mem" / "memory" / "semantic.jsonl"
    marker.write_text(
        '{"id": "sem-0001", "user": "U1", "key": "os", "value": "Windows 11", "source_turn": 1, "status": "active"}\n',
        encoding="utf-8",
    )
    run_probes.run_probes(("S1",), probes=_probes(), runs_root=runs_root, restart=None)
    written = run_probes.run_probes(("S1",), probes=_probes(), runs_root=runs_root, restart=None, user="U2")

    entry = written[0]
    assert entry["user"] == "U2"
    assert entry["facts_before"] == []
    assert entry["other_users_facts"] == ["Windows 11"]
    assert entry["hints"]["other_user_values_in_reply"] == []
    saved = json.loads((runs_root / "hybrid_mem" / "surprise_probes.before.json").read_text(encoding="utf-8"))
    assert sorted(row["user"] for row in saved["entries"]) == ["U1", "U2"]


def test_u2_is_refused_for_any_probe_but_s1(runs_root):
    with pytest.raises(SystemExit, match="Only S1"):
        run_probes.run_probes(("S3",), probes=_probes(), runs_root=runs_root, restart=None, user="U2")


def test_the_runner_keeps_what_sessions_a_and_b_wrote(runs_root):
    marker = runs_root / "hybrid_mem" / "memory" / "semantic.jsonl"
    marker.write_text('{"id": "sem-0001", "user": "U1", "key": "os", "value": "Windows 11", "source_turn": 1, "status": "active"}\n', encoding="utf-8")
    run_probes.run_probes(("S1",), probes=_probes(), runs_root=runs_root, restart=None)
    assert "Windows 11" in marker.read_text(encoding="utf-8")
