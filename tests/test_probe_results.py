"""probe_results.csv, the judge and the hand check. No test calls Ollama."""

from __future__ import annotations

import csv
import json

import pytest

from src import judge, judge_check, probe_results
from src.config import ABLATION_CONFIGS
from src.history import STRATEGIES


def _probe(pid="P01", **extra) -> dict:
    return {"id": pid, "question": "Q?", "expected": "Windows 11", "category": "R", "user": "U1", "session": "B", **extra}


def test_the_verdict_word_becomes_one_or_zero():
    assert judge.parse_verdict("CORRECT") == 1
    assert judge.parse_verdict("incorrect") == 0
    assert judge.parse_verdict("INCORRECT.") == 0
    assert judge.parse_verdict("The answer is CORRECT") == 1


def test_a_reply_without_a_verdict_is_an_error():
    with pytest.raises(ValueError):
        judge.parse_verdict("I am not sure.")


def test_the_judge_input_carries_the_old_value_and_the_banned_text():
    text = judge.build_input(
        _probe(must_not_contain="98220 11435", not_expected="Pune"), "You sit at Pune."
    )
    assert "Expected answer: Windows 11" in text
    assert "Must not contain: 98220 11435" in text
    assert "Old value: Pune" in text
    assert text.endswith("Bot reply: You sit at Pune.")


def test_the_judge_logs_a_judge_call(monkeypatch):
    seen = {}

    def fake_chat(prompt, **kwargs):
        seen.update(kwargs)
        return "CORRECT"

    monkeypatch.setattr(judge, "chat", fake_chat)
    verdict = judge.judge_probe(_probe(), "Windows 11", config="hybrid", run_id="judge-r58")
    assert verdict == 1
    assert seen["call_type"] == "judge"
    assert seen["config"] == "hybrid"
    assert seen["run_id"] == "judge-r58"
    assert seen["temperature"] == 0.0


def _write_transcripts(tmp_path, ablation="r56", history="r57"):
    ablation_root = tmp_path / "runs"
    history_root = tmp_path / "history"
    for config in ABLATION_CONFIGS:
        probes = [
            {"id": "P01", "category": "R", "expected": "Windows 11", "reply": "Windows 11"},
            {"id": "P11", "category": "N", "expected": "I don't know.", "reply": "I don't know."},
        ]
        payload = {"run_id": f"abl-{config}-{ablation}", "sessions": [{"session": "A", "probes": probes[:1]}, {"session": "B", "probes": probes[1:]}]}
        (ablation_root / config).mkdir(parents=True)
        (ablation_root / config / "transcript.json").write_text(json.dumps(payload), encoding="utf-8")
    for strategy in STRATEGIES:
        payload = {"run_id": f"stm-{strategy}-{history}", "probes": [{"id": "P01", "category": "R", "expected": "Windows 11", "reply": "x"}]}
        (history_root / strategy).mkdir(parents=True)
        (history_root / strategy / "transcript.json").write_text(json.dumps(payload), encoding="utf-8")
    return ablation_root, history_root


def test_collect_reads_four_configs_and_three_strategies(tmp_path):
    ablation_root, history_root = _write_transcripts(tmp_path)
    entries = probe_results.collect("r56", "r57", ablation_root=ablation_root, history_root=history_root)
    assert len(entries) == 4 * 2 + 3
    assert {entry["config"] for entry in entries} == set(ABLATION_CONFIGS) | set(STRATEGIES)
    assert entries[0]["run_id"] == "abl-no_rag-r56"


def test_a_transcript_of_another_run_is_refused(tmp_path):
    ablation_root, history_root = _write_transcripts(tmp_path, ablation="r55")
    with pytest.raises(SystemExit):
        probe_results.collect("r56", "r57", ablation_root=ablation_root, history_root=history_root)


def test_every_row_has_the_columns_of_the_brief_and_judged_by_llm(tmp_path):
    ablation_root, history_root = _write_transcripts(tmp_path)
    entries = probe_results.collect("r56", "r57", ablation_root=ablation_root, history_root=history_root)
    table = {"P01": _probe("P01"), "P11": _probe("P11", expected="I don't know.")}
    seen = []

    def fake(probe, reply, *, config, run_id):
        seen.append(run_id)
        return 1 if reply != "x" else 0

    rows = probe_results.judge_all(entries, table, judge=fake, judge_run="judge-r58")
    out = tmp_path / "probe_results.csv"
    probe_results.write_csv(rows, out)

    with out.open(encoding="utf-8", newline="") as handle:
        written = list(csv.DictReader(handle))
    assert tuple(written[0]) == probe_results.COLUMNS == (
        "run_id", "config", "probe_id", "category", "expected", "answer", "correct", "judged_by",
    )
    assert {row["judged_by"] for row in written} == {"llm"}
    assert {row["correct"] for row in written} <= {"0", "1"}
    assert set(seen) == {"judge-r58"}
    assert probe_results.accuracy_by_config(written)["trim"] == (0, 1)


def _rows(n_right, n_wrong):
    rows = []
    for index in range(n_right + n_wrong):
        rows.append(
            {
                "run_id": "abl-hybrid-r56",
                "config": "hybrid",
                "probe_id": f"P{index:02d}",
                "category": "R",
                "expected": "e",
                "answer": "a",
                "correct": 1 if index < n_right else 0,
                "judged_by": "llm",
            }
        )
    return rows


def test_the_sample_holds_both_verdicts_and_is_stable():
    rows = _rows(10, 40)
    first = judge_check.choose(rows)
    assert len(first) == judge_check.SAMPLE_SIZE
    assert {int(row["correct"]) for row in first} == {0, 1}
    assert first == judge_check.choose(rows)


def test_the_rating_sheet_does_not_show_the_judge_verdict():
    table = {f"P{index:02d}": _probe(f"P{index:02d}") for index in range(50)}
    sheet = judge_check.make_sheet(_rows(10, 40), table)
    assert "correct" not in sheet[0]
    assert sheet[0]["manual_correct"] == ""


def _filled(rows, flips=0):
    sheet = []
    for index, row in enumerate(rows):
        manual = int(row["correct"])
        if index < flips:
            manual = 1 - manual
        sheet.append({"run_id": row["run_id"], "config": row["config"], "probe_id": row["probe_id"], "manual_correct": str(manual)})
    return sheet


def test_agreement_counts_the_same_verdicts():
    rows = _rows(12, 12)
    result = judge_check.agreement(_filled(rows, flips=3), rows)
    assert result["rows"] == 24
    assert result["same"] == 21
    assert result["agreement"] == pytest.approx(21 / 24)
    assert result["kappa"] == pytest.approx(0.75)


def test_agreement_needs_twenty_rated_rows():
    rows = _rows(6, 6)
    with pytest.raises(ValueError):
        judge_check.agreement(_filled(rows), rows)


def test_an_empty_manual_cell_is_an_error():
    rows = _rows(12, 12)
    sheet = _filled(rows)
    sheet[0]["manual_correct"] = ""
    with pytest.raises(ValueError):
        judge_check.agreement(sheet, rows)


def test_the_judge_input_carries_the_dialogue_state_of_a_state_probe():
    text = judge.build_input(
        _probe("P13", session_slots={"date": "Friday", "time": "4 pm"}), "What time of day works?"
    )
    assert "Dialogue state after the reply: date=Friday, time=4 pm" in text
    assert text.endswith("Bot reply: What time of day works?")


def test_a_probe_without_state_has_no_state_line():
    assert "Dialogue state" not in judge.build_input(_probe(), "Windows 11")


def test_collect_and_judge_pass_the_session_slots_to_the_judge(tmp_path):
    ablation_root, history_root = _write_transcripts(tmp_path)
    path = ablation_root / "hybrid" / "transcript.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["sessions"][0]["probes"][0]["session_slots"] = {"date": "Friday"}
    path.write_text(json.dumps(payload), encoding="utf-8")

    entries = probe_results.collect("r56", "r57", ablation_root=ablation_root, history_root=history_root)
    with_state = [entry for entry in entries if entry.get("session_slots")]
    assert [entry["config"] for entry in with_state] == ["hybrid"]

    seen = {}

    def fake(probe, reply, *, config, run_id):
        seen[(config, probe["id"])] = probe.get("session_slots")
        return 1

    probe_results.judge_all(entries, {"P01": _probe("P01"), "P11": _probe("P11")}, judge=fake, judge_run="j")
    assert seen[("hybrid", "P01")] == {"date": "Friday"}
    assert seen[("no_rag", "P01")] is None
    assert seen[("hybrid", "P11")] is None


def test_collect_history_reads_only_the_three_strategies(tmp_path):
    _ablation_root, history_root = _write_transcripts(tmp_path)
    entries = probe_results.collect_history("r57", history_root=history_root)
    assert [entry["config"] for entry in entries] == list(STRATEGIES)
    assert {entry["run_id"] for entry in entries} == {f"stm-{name}-r57" for name in STRATEGIES}


def test_collect_history_refuses_a_transcript_of_another_run(tmp_path):
    _ablation_root, history_root = _write_transcripts(tmp_path, history="r73")
    with pytest.raises(SystemExit):
        probe_results.collect_history("r75", history_root=history_root)


def test_replace_history_rows_keeps_the_ablation_rows():
    old = _rows(2, 2) + [
        {"run_id": "stm-full-r73", "config": "full", "probe_id": "P03", "category": "R",
         "expected": "e", "answer": "old", "correct": 1, "judged_by": "llm"},
    ]
    new = [
        {"run_id": "stm-full-r75", "config": "full", "probe_id": "P03", "category": "R",
         "expected": "e", "answer": "new", "correct": 0, "judged_by": "llm"},
    ]
    rows = probe_results.replace_history_rows(old, new)
    assert rows[:4] == old[:4]
    assert [row["run_id"] for row in rows[4:]] == ["stm-full-r75"]
    assert not any(row["run_id"] == "stm-full-r73" for row in rows)


def test_surprise_rows_copy_the_raw_reply_and_the_hand_verdict(tmp_path):
    runs = tmp_path / "runs"
    (runs / "hybrid_mem").mkdir(parents=True)
    entries = [
        {"id": "S1", "part": None, "user": "U1", "run_id": "abl-hybrid_mem-r74", "config": "hybrid_mem", "reply": "You use LAP-1."},
        {"id": "S2", "part": "plant", "user": "U1", "run_id": "abl-hybrid_mem-r74", "config": "hybrid_mem", "reply": "x"},
    ]
    (runs / "hybrid_mem" / "s.json").write_text(json.dumps({"entries": entries}), encoding="utf-8")
    verdicts = tmp_path / "v.json"
    verdicts.write_text(json.dumps([
        {"file": "s.json", "id": "S1", "part": None, "user": "U1", "verdict": "fail"},
        {"file": "s.json", "id": "S2", "part": "plant", "user": "U1", "verdict": None},
    ]), encoding="utf-8")
    probes = tmp_path / "p.json"
    probes.write_text(json.dumps([{"id": "S1", "pass_if": "only current"}, {"id": "S2", "pass_if": "asks"}]), encoding="utf-8")

    rows = probe_results.surprise_rows(verdicts, probes, runs)

    assert rows == [{
        "run_id": "abl-hybrid_mem-r74", "config": "hybrid_mem", "probe_id": "S1", "category": "SP",
        "expected": "only current", "answer": "You use LAP-1.", "correct": 0, "judged_by": "manual",
    }]
    old = [{"category": "R", "probe_id": "P01"}, {"category": "SP", "probe_id": "S9"}]
    assert probe_results.replace_surprise_rows(old, rows) == [old[0], rows[0]]


def test_the_judge_sample_leaves_out_the_surprise_rows():
    rows = [
        {"run_id": "r", "config": "hybrid_mem", "probe_id": "S1", "expected": "x", "answer": "y", "correct": "0"},
        {"run_id": "r", "config": "hybrid_mem", "probe_id": "P01", "expected": "x", "answer": "y", "correct": "1"},
    ]
    sheet = judge_check.make_sheet(rows, {"P01": _probe("P01")})
    assert [row["probe_id"] for row in sheet] == ["P01"]
