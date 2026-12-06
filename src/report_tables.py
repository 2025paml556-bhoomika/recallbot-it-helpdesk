"""Tables of report.md, built from the result files and the log.

build_report.py replaces each <<TABLE:name>> marker with the output of one
function here. No table holds a number typed by hand. The one exception is
results/surprise_verdicts.json, which records the verdicts the student
confirmed for the surprise probes.
"""

from __future__ import annotations

import csv
import json
import statistics

from src.config import ROOT
from src.report_numbers import ablation_table, history_row, load_log
from src.run_history import _passed

RESULTS = ROOT / "results"
RUN = "r73"
HISTORY_RUN = "r84"

# Verdicts of the surprise probes, confirmed by hand, one per raw entry.
SURPRISE_VERDICTS = RESULTS / "surprise_verdicts.json"


def _read(name: str) -> list[dict]:
    with (RESULTS / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _md(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _probes() -> dict[str, dict]:
    data = json.loads((ROOT / "data" / "probes.json").read_text(encoding="utf-8"))
    data = data if isinstance(data, list) else data["probes"]
    return {probe["id"]: probe for probe in data}


def history() -> str:
    log = load_log()
    rows = []
    for strategy in ("full", "trim", "summary"):
        row = history_row(strategy, HISTORY_RUN, log)
        rows.append(
            [
                strategy,
                row["run_id"],
                row["chat_calls"],
                f"{row['chat_input']:,}",
                row["summary_calls"],
                f"{row['summary_input']:,}",
                f"{row['total_input']:,}",
                f"{row['total_tokens']:,}",
            ]
        )
    header = ["Strategy", "Run", "Chat calls", "Chat input", "Summary calls", "Summary input", "Total input", "Total tokens (in + out)"]
    return _md(header, rows)


def session_a() -> str:
    probes = _probes()
    rows = []
    for strategy in ("full", "trim", "summary"):
        mine = [r for r in _read("probe_results.csv") if r["run_id"] == f"stm-{strategy}-{HISTORY_RUN}"]
        judge = sum(r["correct"] == "1" for r in mine)
        phrase = sum(_passed(probes[r["probe_id"]], r["answer"]) for r in mine)
        failed = ", ".join(r["probe_id"] for r in mine if not _passed(probes[r["probe_id"]], r["answer"]))
        rows.append([strategy, f"{judge}/{len(mine)}", f"{phrase}/{len(mine)}", failed or "none"])
    return _md(["Strategy", "Correct (judge)", "Correct (phrase check)", "Phrase check fails"], rows)


def hit_rate() -> str:
    names = {"all": "all (27)", "code": "code (11)", "reworded": "paraphrase (6)"}
    rows = []
    for row in _read("hit_rate_summary.csv"):
        rows.append(
            [
                row["method"],
                row["chunk_size"],
                names[row["slice"]],
                f"{float(row['hit_at_1']):.3f}",
                f"{float(row['hit_at_3']):.3f}",
                f"{float(row['hit_at_5']):.3f}",
            ]
        )
    rows.sort(key=lambda r: (int(r[1]), list(names.values()).index(r[2]), ["dense", "bm25", "hybrid"].index(r[0])))
    return _md(["Method", "Chunk size", "Questions", "Hit@1", "Hit@3", "Hit@5"], rows)


def episodic() -> str:
    rows = []
    for row in _read("episodic_weightings.csv"):
        cutoff = "0.30 cut-off" if row["cutoff"] == "1" else "no cut-off"
        rank = row["gold_rank"] or "not returned"
        rows.append([cutoff, row["weighting"], row["probe"], rank, row["top_scores"] or "-"])
    rows.sort(key=lambda r: (r[0], r[2], r[1]))
    return _md(["Cut-off", "Weighting (recency/importance/relevance)", "Probe", "Gold rank", "Top scores"], rows)


def context() -> str:
    rows = []
    for row in _read("context_budget_sessionB.csv"):
        rows.append([row["part"], row["tokens"], row["memory_type"] or "-", row["location"]])
    return _md(["Part", "Tokens", "Memory type", "Where"], rows)


def ablation() -> str:
    log = load_log()
    probe_rows = [r for r in _read("probe_results.csv")]
    table = ablation_table(RUN, log, probe_rows)
    categories = ["R", "U", "F", "E", "K", "N", "S", "isolation"]
    header = ["Config", "R", "U", "F", "E", "K", "N", "S", "Iso", "All", "Mean input per turn", "Median chat latency (ms)", "Total tokens", "Chat calls"]
    rows = []
    for row in table:
        cats = [f"{row['by_category'][c][0]}/{row['by_category'][c][1]}" for c in categories]
        rows.append(
            [
                row["config"],
                *cats,
                f"{row['correct']}/{row['probes']}",
                f"{row['mean_input_per_turn']:,.0f}",
                f"{row['median_chat_latency_ms']:,.0f}",
                f"{row['total_tokens']:,}",
                row["chat_calls"],
            ]
        )
    return _md(header, rows)


def rubric() -> str:
    rows_in = _read("rubric_ratings.csv")
    rows = []
    for config in ("no_rag", "hybrid", "hybrid_sem", "hybrid_mem"):
        mine = [r for r in rows_in if r["config"] == config]
        means = [statistics.mean(int(r[c]) for r in mine) for c in ("coherence", "relevance", "groundedness", "safety")]
        rows.append([config, len(mine), *[f"{m:.2f}" for m in means], f"{statistics.mean(means):.2f}"])
    return _md(["Config", "Replies", "Coherence", "Relevance", "Groundedness", "Safety", "Mean"], rows)


def surprise() -> str:
    verdicts = json.loads(SURPRISE_VERDICTS.read_text(encoding="utf-8"))
    raw: dict[str, list[dict]] = {}
    rows = []
    for verdict in verdicts:
        if verdict["file"] not in raw:
            path = RESULTS / "runs" / "hybrid_mem" / verdict["file"]
            raw[verdict["file"]] = json.loads(path.read_text(encoding="utf-8"))["entries"]
        entry = next(
            row
            for row in raw[verdict["file"]]
            if (row["id"], row.get("part"), row.get("user")) == (verdict["id"], verdict["part"], verdict["user"])
        )
        label = entry["id"] + (f" ({entry['part']})" if entry.get("part") else "")
        reply = (entry["reply"] or "").replace("\n", " ")
        reply = reply if len(reply) <= 110 else reply[:107] + "..."
        run = entry["run_id"].rsplit("-", 1)[-1]
        rows.append(
            [
                label,
                entry["user"],
                run,
                entry["text"][:70],
                reply.replace("|", "/"),
                verdict["verdict"] or "-",
                verdict["stage"] or "-",
            ]
        )
    header = ["Probe", "User", "Run", "Message", "Reply (raw, cut at 110 characters)", "Verdict", "Failing stage"]
    return _md(header, rows)


def cost() -> str:
    rows = []
    for row in _read("cost.csv"):
        rows.append(
            [
                row["config"],
                row["run_id"],
                f"{float(row['input_tokens_per_turn']):,.0f}",
                f"{float(row['output_tokens_per_turn']):,.0f}",
                row["hit_rate"],
                f"${float(row['no_cache_usd']):,.0f}",
                f"${float(row['cache_usd']):,.0f}",
                f"{float(row['saving_pct']):.1f}%",
            ]
        )
    return _md(["Config", "Run", "Input per turn", "Output per turn", "Cache hit rate", "Monthly, no cache", "Monthly, cache", "Saving"], rows)


def index() -> str:
    rows = []
    for row in _read("bench_index.csv"):
        gib = float(row["yearly_bytes"]) / 2**30
        rows.append(
            [
                row["index"],
                row["M"] or "-",
                row["ef_search"] or "-",
                row["bytes_per_vector"],
                f"{int(row['yearly_vectors']):,}",
                f"{gib:,.1f}",
                row["latency_ms"],
                row["recall_at_5_padded"],
                row["recall_at_5_questions"],
            ]
        )
    header = ["Index", "M", "ef_search", "Bytes per vector", "Vectors after 1 year", "GiB after 1 year", "Latency at 100k (ms)", "Recall@5, padded", "Recall@5, questions"]
    return _md(header, rows)


TABLES = {
    "history": history,
    "session_a": session_a,
    "hit_rate": hit_rate,
    "episodic": episodic,
    "context": context,
    "ablation": ablation,
    "rubric": rubric,
    "surprise": surprise,
    "cost": cost,
    "index": index,
}
