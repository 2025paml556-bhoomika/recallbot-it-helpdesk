"""Numbers for report.pdf, computed from logs/calls.jsonl and results/*.csv.

Every table in the report comes from this module. Nothing is typed by hand.
A grader can run the same command and get the same numbers.

    uv run python -m src.report_numbers ablation --run r73
    uv run python -m src.report_numbers history --run r75

Definitions, as the report states them:

  turn           one (user, session, turn) triple. A turn can make several calls.
  input tokens   the sum of input_tokens over all calls of the turn.
  total tokens   the sum of input_tokens and output_tokens over every call of the run.
  latency        the median of latency_ms over the chat calls of the run.
  accuracy       the share of probe rows with correct = 1 (results/probe_results.csv).

The judge calls of a run sit under the run id judge-<id>. They are not part
of the run they judge, so they are not in these totals.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from src.config import ABLATION_CONFIGS, LOG_PATH, ROOT

PROBES_PATH = ROOT / "data" / "probes.json"
PROBE_RESULTS_PATH = ROOT / "results" / "probe_results.csv"
CATEGORIES = ("R", "U", "F", "E", "K", "N", "S", "isolation")


def load_log(path: Path = LOG_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def lines_of(run_id: str, log: list[dict]) -> list[dict]:
    return [row for row in log if row.get("run_id") == run_id]


def per_turn_input(lines: list[dict]) -> dict[tuple, int]:
    """Input tokens of each (user, session, turn). Lines with no turn are left out."""
    totals: dict[tuple, int] = defaultdict(int)
    for row in lines:
        if row.get("turn") is None:
            continue
        totals[(row.get("user"), row.get("session"), row["turn"])] += row["input_tokens"]
    return dict(totals)


def accuracy_by_category(rows: list[dict], run_id: str, categories=CATEGORIES) -> dict[str, tuple[int, int]]:
    """(correct, total) per probe category for one run id."""
    counted: dict[str, list[int]] = {category: [0, 0] for category in categories}
    for row in rows:
        if row["run_id"] != run_id:
            continue
        cell = counted.setdefault(row["category"], [0, 0])
        cell[0] += int(row["correct"])
        cell[1] += 1
    return {category: (done, total) for category, (done, total) in counted.items() if total}


def ablation_row(config: str, run: str, log: list[dict], probe_rows: list[dict]) -> dict:
    run_id = f"abl-{config}-{run}"
    lines = lines_of(run_id, log)
    if not lines:
        raise SystemExit(f"No log lines for {run_id}.")
    turns = per_turn_input(lines)
    chats = [row for row in lines if row["call_type"] == "chat"]
    by_category = accuracy_by_category(probe_rows, run_id)
    done = sum(cell[0] for cell in by_category.values())
    total = sum(cell[1] for cell in by_category.values())
    return {
        "config": config,
        "run_id": run_id,
        "lines": len(lines),
        "turns": len(turns),
        "mean_input_per_turn": sum(turns.values()) / len(turns),
        "chat_calls": len(chats),
        "mean_input_per_chat": statistics.mean(row["input_tokens"] for row in chats),
        "median_chat_latency_ms": statistics.median(row["latency_ms"] for row in chats),
        "total_input": sum(row["input_tokens"] for row in lines),
        "total_output": sum(row["output_tokens"] for row in lines),
        "total_tokens": sum(row["input_tokens"] + row["output_tokens"] for row in lines),
        "retrieved_tokens_mean": statistics.mean(row["retrieved_tokens"] or 0 for row in chats),
        "by_category": by_category,
        "correct": done,
        "probes": total,
        "pids": sorted({(row["session"], row["pid"]) for row in lines if row.get("pid") is not None}),
    }


def ablation_table(run: str, log: list[dict] | None = None, probe_rows: list[dict] | None = None) -> list[dict]:
    log = load_log() if log is None else log
    probe_rows = read_probe_rows() if probe_rows is None else probe_rows
    return [ablation_row(config, run, log, probe_rows) for config in ABLATION_CONFIGS]


def read_probe_rows(path: Path = PROBE_RESULTS_PATH) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def history_row(strategy: str, run: str, log: list[dict]) -> dict:
    run_id = f"stm-{strategy}-{run}"
    lines = lines_of(run_id, log)
    if not lines:
        raise SystemExit(f"No log lines for {run_id}.")
    chats = [row for row in lines if row["call_type"] == "chat"]
    summaries = [row for row in lines if row["call_type"] == "summary"]
    return {
        "strategy": strategy,
        "run_id": run_id,
        "chat_calls": len(chats),
        "chat_input": sum(row["input_tokens"] for row in chats),
        "chat_output": sum(row["output_tokens"] for row in chats),
        "summary_calls": len(summaries),
        "summary_input": sum(row["input_tokens"] for row in summaries),
        "summary_output": sum(row["output_tokens"] for row in summaries),
        "total_input": sum(row["input_tokens"] for row in chats + summaries),
        "total_tokens": sum(row["input_tokens"] + row["output_tokens"] for row in chats + summaries),
        "chat_points": [(row["turn"], row["input_tokens"]) for row in chats],
    }


def _print_ablation(run: str) -> None:
    for row in ablation_table(run):
        print(json.dumps(row, default=str))


def _print_history(run: str) -> None:
    log = load_log()
    for strategy in ("full", "trim", "summary"):
        print(json.dumps(history_row(strategy, run, log), default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description="Report numbers from the log")
    parser.add_argument("table", choices=("ablation", "history"))
    parser.add_argument("--run", required=True, help="run id suffix, for example r73")
    args = parser.parse_args()
    (_print_ablation if args.table == "ablation" else _print_history)(args.run)


if __name__ == "__main__":
    main()
