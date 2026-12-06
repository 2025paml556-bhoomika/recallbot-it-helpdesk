"""Build results/probe_results.csv from the ablation and history runs.

One row for each probe reply:

    run_id, config, probe_id, category, expected, answer, correct, judged_by

The columns are the ones requirements.pdf names. correct is 1 or 0.
judged_by is "llm" for every row this module writes. The hand check of a
sample of these verdicts is a separate step (src.judge_check). It does not
change this file.

Sources:
  results/runs/<config>/transcript.json         four ablation configs, Sessions A and B
  results/history_runs/<strategy>/transcript.json   full, trim, summary, Session A probes

Each transcript run id must end with the run id given on the command line.
This stops an old transcript from entering the file by mistake.

    uv run python -m src.probe_results --ablation-run r56 --history-run r57
    uv run python -m src.probe_results --surprise-only

The SP rows (surprise probes S1 to S5) are judged by hand. Their verdicts
are in results/surprise_verdicts.json, and judged_by is "manual".

Judge calls are logged under the run id judge-<RUN_ID>, so they are not added
to the token totals of the runs that are judged.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.config import ABLATION_CONFIGS, ROOT, RUN_ID
from src.history import STRATEGIES
from src.judge import judge_probe

PROBES_PATH = ROOT / "data" / "probes.json"
ABLATION_ROOT = ROOT / "results" / "runs"
HISTORY_ROOT = ROOT / "results" / "history_runs"
OUTPUT_PATH = ROOT / "results" / "probe_results.csv"

COLUMNS = ("run_id", "config", "probe_id", "category", "expected", "answer", "correct", "judged_by")


def load_probe_table(path: Path = PROBES_PATH) -> dict[str, dict]:
    """The probe definitions by id, with the fields the judge needs."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {probe["id"]: probe for probe in payload["probes"]}


def _read(path: Path, expected_suffix: str) -> dict:
    if not path.exists():
        raise SystemExit(f"No transcript at {path}. Run that step first.")
    transcript = json.loads(path.read_text(encoding="utf-8"))
    if not str(transcript.get("run_id", "")).endswith(f"-{expected_suffix}"):
        raise SystemExit(
            f"{path} has run_id {transcript.get('run_id')!r}, not one that ends with -{expected_suffix}."
        )
    return transcript


def collect(
    ablation_run: str,
    history_run: str,
    *,
    ablation_root: Path = ABLATION_ROOT,
    history_root: Path = HISTORY_ROOT,
) -> list[dict]:
    """Every probe reply to judge, in config order. Nothing is judged here."""
    found: list[dict] = []
    for config in ABLATION_CONFIGS:
        transcript = _read(ablation_root / config / "transcript.json", ablation_run)
        for session in transcript["sessions"]:
            for probe in session["probes"]:
                found.append(_entry(transcript["run_id"], config, probe))
    for strategy in STRATEGIES:
        transcript = _read(history_root / strategy / "transcript.json", history_run)
        for probe in transcript["probes"]:
            found.append(_entry(transcript["run_id"], strategy, probe))
    return found


def _entry(run_id: str, config: str, probe: dict) -> dict:
    entry = {
        "run_id": run_id,
        "config": config,
        "probe_id": probe["id"],
        "category": probe["category"],
        "expected": probe["expected"],
        "answer": probe["reply"],
    }
    # Only a state probe answered in the live session carries its slots.
    if probe.get("session_slots"):
        entry["session_slots"] = probe["session_slots"]
    return entry


def judge_all(entries: list[dict], table: dict[str, dict], *, judge=judge_probe, judge_run: str | None = None) -> list[dict]:
    """Add correct and judged_by to each entry.

    The judge is given the question and the extra fields (must_not_contain,
    not_expected) from data/probes.json, so a forgotten fact that comes back
    is marked wrong.
    """
    run_for_judge = judge_run or f"judge-{RUN_ID}"
    rows = []
    for entry in entries:
        probe = table[entry["probe_id"]]
        if entry.get("session_slots"):
            probe = {**probe, "session_slots": entry["session_slots"]}
        verdict = judge(probe, entry["answer"], config=entry["config"], run_id=run_for_judge)
        rows.append({**entry, "correct": int(verdict), "judged_by": "llm"})
    return rows


def collect_history(
    history_run: str,
    *,
    history_root: Path = HISTORY_ROOT,
) -> list[dict]:
    """Every history probe reply to judge. Nothing is judged here."""
    found: list[dict] = []
    for strategy in STRATEGIES:
        transcript = _read(history_root / strategy / "transcript.json", history_run)
        for probe in transcript["probes"]:
            found.append(_entry(transcript["run_id"], strategy, probe))
    return found


def replace_history_rows(existing: list[dict], history_rows: list[dict]) -> list[dict]:
    """The existing rows with the history rows swapped for new ones.

    A row is a history row when its config is a history strategy. The
    ablation rows keep their place and their verdicts.
    """
    kept = [row for row in existing if row["config"] not in STRATEGIES]
    return kept + history_rows


SURPRISE_VERDICTS_PATH = ROOT / "results" / "surprise_verdicts.json"
SURPRISE_PROBES_PATH = ROOT / "data" / "surprise_probes.json"
SURPRISE_CATEGORY = "SP"


def surprise_rows(
    verdicts_path: Path = SURPRISE_VERDICTS_PATH,
    probes_path: Path = SURPRISE_PROBES_PATH,
    runs_root: Path = ABLATION_ROOT,
) -> list[dict]:
    """One row per surprise probe reply, category SP, judged by hand.

    The verdicts are the ones in results/surprise_verdicts.json. The answer
    is copied from the raw Session C file, so no reply is typed by hand. The
    S2 plant half has no verdict and gets no row.
    """
    verdicts = json.loads(verdicts_path.read_text(encoding="utf-8"))
    pass_if = {row["id"]: row["pass_if"] for row in json.loads(probes_path.read_text(encoding="utf-8"))}
    raw: dict[str, list[dict]] = {}
    rows = []
    for verdict in verdicts:
        if verdict["verdict"] is None:
            continue
        if verdict["file"] not in raw:
            path = runs_root / "hybrid_mem" / verdict["file"]
            raw[verdict["file"]] = json.loads(path.read_text(encoding="utf-8"))["entries"]
        match = [
            entry
            for entry in raw[verdict["file"]]
            if (entry["id"], entry.get("part"), entry.get("user")) == (verdict["id"], verdict["part"], verdict["user"])
        ]
        if len(match) != 1:
            raise SystemExit(f"{verdict['file']} has {len(match)} entries for {verdict['id']} {verdict['user']}")
        entry = match[0]
        rows.append(
            {
                "run_id": entry["run_id"],
                "config": entry["config"],
                "probe_id": verdict["id"],
                "category": SURPRISE_CATEGORY,
                "expected": pass_if[verdict["id"]],
                "answer": entry["reply"],
                "correct": 1 if verdict["verdict"] == "pass" else 0,
                "judged_by": "manual",
            }
        )
    return rows


def replace_surprise_rows(existing: list[dict], rows: list[dict]) -> list[dict]:
    """The existing rows with the SP rows swapped for new ones."""
    return [row for row in existing if row["category"] != SURPRISE_CATEGORY] + rows


def write_csv(rows: list[dict], path: Path = OUTPUT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in COLUMNS})


def read_csv(path: Path = OUTPUT_PATH) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def accuracy_by_config(rows: list[dict]) -> dict[str, tuple[int, int]]:
    """(correct, total) for each config, in the order the configs appear."""
    counted: dict[str, list[int]] = {}
    for row in rows:
        total = counted.setdefault(row["config"], [0, 0])
        total[0] += int(row["correct"])
        total[1] += 1
    return {config: (done, total) for config, (done, total) in counted.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build results/probe_results.csv")
    parser.add_argument("--ablation-run", help="run id suffix of the ablation runs, e.g. r56")
    parser.add_argument("--history-run", help="run id suffix of the history runs, e.g. r57")
    parser.add_argument(
        "--history-only",
        action="store_true",
        help="judge and replace only the history rows. Keep the ablation rows in the file.",
    )
    parser.add_argument(
        "--surprise-only",
        action="store_true",
        help="replace only the SP rows, from results/surprise_verdicts.json. No judge call.",
    )
    args = parser.parse_args()
    if args.surprise_only:
        rows = replace_surprise_rows(read_csv(), surprise_rows())
        write_csv(rows)
        print(f"wrote {len(rows)} rows to {OUTPUT_PATH}")
        return
    if not args.history_run:
        raise SystemExit("--history-run is required unless you use --surprise-only.")
    if args.history_only:
        entries = collect_history(args.history_run)
        history_rows = judge_all(entries, load_probe_table())
        rows = replace_history_rows(read_csv(), history_rows)
    else:
        if not args.ablation_run:
            raise SystemExit("--ablation-run is required unless you use --history-only.")
        entries = collect(args.ablation_run, args.history_run)
        rows = judge_all(entries, load_probe_table())
        # The SP rows are judged by hand. A full rebuild keeps them.
        if OUTPUT_PATH.exists():
            rows += [row for row in read_csv() if row["category"] == SURPRISE_CATEGORY]
    write_csv(rows)
    print(f"wrote {len(rows)} rows to {OUTPUT_PATH}")
    for config, (done, total) in accuracy_by_config(rows).items():
        print(f"  {config}: {done}/{total}")


if __name__ == "__main__":
    main()
