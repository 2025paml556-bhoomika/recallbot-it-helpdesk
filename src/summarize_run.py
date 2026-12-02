"""Print finished runs as consolidated Markdown tables.

    python -m src.summarize_run                       # hybrid_mem
    python -m src.summarize_run --config no_rag
    python -m src.summarize_run --config no_rag hybrid hybrid_sem hybrid_mem
    python -m src.summarize_run --config all

Reads results/runs/<config>/transcript.json. It does not run the bot.
With one config it prints a summary, a turn table and a miss table.
With more than one config it prints a summary, a turn matrix and a miss table.
The miss table has one row for each distinct miss. Configs with the same miss
share one row.

A run made with --no-probes has no probe rows. The probe column and the probe
tables are then left out. An older run that has probes still shows them.
"""

from __future__ import annotations

import argparse
import json
import sys

from src.config import ABLATION_CONFIGS, ROOT

RUNS_ROOT = ROOT / "results" / "runs"
PASS, FAIL, NONE = "PASS", "FAIL", "-"


def _cell(value, limit: int = 60) -> str:
    """One table cell: no pipe, no line break, cut to `limit` characters."""
    text = " ".join(str(value if value is not None else "").split()).replace("|", "/")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _mark(row: dict) -> str:
    if "passed" not in row:
        return NONE
    return PASS if row["passed"] else FAIL


def _table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def load_run(config: str) -> dict:
    path = RUNS_ROOT / config / "transcript.json"
    if not path.exists():
        raise SystemExit(f"No transcript for {config}. Run: python -m src.run --config {config} --no-probes")
    return json.loads(path.read_text(encoding="utf-8"))


def _has_probes(runs: dict[str, dict]) -> bool:
    return any(s["probes"] for run in runs.values() for s in run["sessions"])


def _count(rows: list[dict]) -> str:
    graded = [r for r in rows if "passed" in r]
    if not graded:
        return NONE
    return f"{sum(1 for r in graded if r['passed'])}/{len(graded)}"


def summary_table(runs: dict[str, dict]) -> str:
    show_probes = _has_probes(runs)
    rows = []
    for config, run in runs.items():
        all_turns, all_probes = [], []
        for session in run["sessions"]:
            all_turns += session["turns"]
            all_probes += session["probes"]
            row = [config, session["session"], _count(session["turns"])]
            rows.append(row + [_count(session["probes"])] if show_probes else row)
        if len(run["sessions"]) > 1:
            row = [config, "A+B", _count(all_turns)]
            rows.append(row + [_count(all_probes)] if show_probes else row)
    headers = ["Config", "Session", "Turns passed"]
    return _table(headers + ["Probes passed"] if show_probes else headers, rows)


def _turns_by_number(run: dict) -> dict[int, dict]:
    return {t["turn"]: t for s in run["sessions"] for t in s["turns"]}


def _probes_by_id(run: dict) -> dict[str, dict]:
    return {p["id"]: p for s in run["sessions"] for p in s["probes"]}


def turn_table(config: str, run: dict) -> str:
    rows = []
    for session in run["sessions"]:
        for turn in session["turns"]:
            misses = "; ".join(m["field"] for m in turn.get("misses", []))
            rows.append(
                [turn["turn"], session["session"], turn["user"], turn.get("intent"), turn.get("action"), _mark(turn), misses]
            )
    return _table(["Turn", "Session", "User", "Intent", "Action", "Result", "Failed fields"], rows)


def turn_matrix(runs: dict[str, dict]) -> str:
    by_config = {c: _turns_by_number(r) for c, r in runs.items()}
    numbers = sorted({n for turns in by_config.values() for n in turns})
    rows = []
    for number in numbers:
        marks = [_mark(by_config[c][number]) if number in by_config[c] else NONE for c in runs]
        first = next(by_config[c][number] for c in runs if number in by_config[c])
        rows.append([number, first["user"], *marks])
    return _table(["Turn", "User", *runs], rows)


def probe_table(run: dict) -> str:
    rows = []
    for session in run["sessions"]:
        for probe in session["probes"]:
            rows.append(
                [probe["id"], probe["category"], probe["user"], _mark(probe), probe["expected"], _cell(probe["reply"], 70)]
            )
    rows.sort(key=lambda row: row[0])
    return _table(["Probe", "Category", "User", "Result", "Expected", "Reply"], rows)


def probe_matrix(runs: dict[str, dict]) -> str:
    by_config = {c: _probes_by_id(r) for c, r in runs.items()}
    ids = sorted({i for probes in by_config.values() for i in probes})
    rows = []
    for probe_id in ids:
        first = next(by_config[c][probe_id] for c in runs if probe_id in by_config[c])
        marks = [_mark(by_config[c][probe_id]) if probe_id in by_config[c] else NONE for c in runs]
        rows.append([probe_id, first["category"], first["user"], *marks])
    return _table(["Probe", "Category", "User", *runs], rows)


def miss_table(runs: dict[str, dict]) -> str:
    """One row for each distinct miss. Configs with the same miss share a row."""
    grouped: dict[tuple, list[str]] = {}
    for config, run in runs.items():
        for session in run["sessions"]:
            for turn in session["turns"]:
                for miss in turn.get("misses", []):
                    key = (turn["turn"], miss["field"], str(miss["expected"]), str(miss["actual"]))
                    grouped.setdefault(key, []).append(config)
    if not grouped:
        return "No turn misses."
    rows = []
    for (turn, field, expected, actual), configs in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        where = "all" if len(runs) > 1 and len(configs) == len(runs) else ", ".join(configs)
        rows.append([turn, field, where, expected, actual])
    return _table(["Turn", "Field", "Configs", "Expected", "Actual"], rows)


def build_report(configs: list[str]) -> str:
    runs = {config: load_run(config) for config in configs}
    ids = ", ".join(f"{c}={r.get('run_id')}" for c, r in runs.items())
    out = [f"## Run ids\n\n{ids}", f"## Summary\n\n{summary_table(runs)}"]
    if len(runs) == 1:
        config, run = next(iter(runs.items()))
        out.append(f"## Turns ({config})\n\n{turn_table(config, run)}")
        if _has_probes(runs):
            out.append(f"## Probes ({config})\n\n{probe_table(run)}")
    else:
        out.append(f"## Turns by config\n\n{turn_matrix(runs)}")
        if _has_probes(runs):
            out.append(f"## Probes by config\n\n{probe_matrix(runs)}")
    out.append(f"## Misses\n\n{miss_table(runs)}")
    return "\n\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Print finished runs as Markdown tables")
    parser.add_argument("--config", nargs="+", default=["hybrid_mem"], help="one or more configs, or 'all'")
    args = parser.parse_args()
    configs = list(ABLATION_CONFIGS) if args.config == ["all"] else args.config
    for config in configs:
        if config not in ABLATION_CONFIGS:
            raise SystemExit(f"config must be one of {ABLATION_CONFIGS} or 'all', got {config!r}")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(build_report(configs))


if __name__ == "__main__":
    main()
