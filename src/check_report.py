"""Check the numbers typed into report.md against their sources.

The tables of the report come from files. The prose holds typed numbers.
Each check below recomputes one number from a result file or the log, and
fails when report.md does not contain it.

    uv run python -m src.check_report
"""

from __future__ import annotations

import csv
import json
import sys

from src.config import ROOT
from src.report_numbers import ablation_table, history_row, load_log

REPORT = ROOT / "report.md"
RESULTS = ROOT / "results"


def _csv(name: str) -> list[dict]:
    with (RESULTS / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def checks() -> list[tuple[str, str]]:
    """(what is checked, the text that report.md must contain)."""
    log = load_log()
    out: list[tuple[str, str]] = []

    # 2(b) history tokens
    full, trim, summary = (history_row(s, "r75", log) for s in ("full", "trim", "summary"))
    diff = full["total_input"] - trim["total_input"]
    out.append(("trim saves tokens", f"{diff:,} fewer input tokens than `full` ({100 * diff / full['total_input']:.1f}%)"))
    diff = full["total_input"] - summary["total_input"]
    out.append(("summary saves tokens", f"{diff} tokens ({100 * diff / full['total_input']:.1f}%) below `full`"))
    out.append(("summary input", f"cost {summary['summary_input']:,} input tokens"))

    # 4(a)
    table = {row["config"]: row for row in ablation_table("r73", log, _csv("probe_results.csv"))}
    first, last = table["no_rag"], table["hybrid_mem"]
    growth = 100 * (last["total_tokens"] - first["total_tokens"]) / first["total_tokens"]
    out.append(("token growth", f"from {first['total_tokens']:,} to {last['total_tokens']:,} (+{growth:.1f}%)"))
    out.append(("latency growth", f"from {first['median_chat_latency_ms']:.0f} ms to {last['median_chat_latency_ms']:.0f} ms"))
    out.append(("chat input no_rag", f"{first['mean_input_per_chat']:,.0f} tokens in `no_rag`"))
    out.append(("chat input hybrid_mem", f"{last['mean_input_per_chat']:,.0f} in `hybrid_mem`"))
    out.append(("turn counts", f"`no_rag` and `hybrid` have {table['no_rag']['turns']} such turns"))

    ratings = _csv("rubric_ratings.csv")
    scores = [int(r[k]) for r in ratings for k in ("coherence", "relevance", "groundedness", "safety")]
    out.append(("rubric fives", f"{scores.count(5)} of {len(scores)} scores are 5"))

    # 3(b)
    summary_rows = {(r["method"], r["chunk_size"], r["slice"]): r for r in _csv("hit_rate_summary.csv")}
    out.append(("bm25 code 512", f"BM25 at size 512 is the only method with hit@1 = {float(summary_rows[('bm25', '512', 'code')]['hit_at_1']):.2f}"))
    out.append(("dense code", f"Dense gets {float(summary_rows[('dense', '128', 'code')]['hit_at_1']):.3f} at both sizes"))
    out.append(("bm25 reworded", f"BM25 gets {float(summary_rows[('bm25', '128', 'reworded')]['hit_at_1']):.2f} at hit@1 at both sizes"))
    out.append(("dense reworded", f"Dense gets {float(summary_rows[('dense', '128', 'reworded')]['hit_at_1']):.3f} at 128"))
    out.append(("hybrid sizes", f"hybrid gets {float(summary_rows[('hybrid', '128', 'all')]['hit_at_1']):.3f} at 128 and {float(summary_rows[('hybrid', '512', 'all')]['hit_at_1']):.3f} at 512"))

    cases = {c["id"]: c for c in json.loads((RESULTS / "hybrid_cases.json").read_text(encoding="utf-8"))["cases"]}
    q20 = cases["Q20"]["rankings"]
    out.append(("Q20 dense", f"({q20['dense'][0]['score']:.4f}) and `KB-PRINTERS@2026.1:128:1` second ({q20['dense'][1]['score']:.4f})"))
    out.append(("Q20 bm25", f"first ({q20['bm25'][0]['score']:.2f})"))
    out.append(("Q20 hybrid", f"first ({q20['hybrid'][0]['score']:.5f})"))
    q01 = cases["Q01"]["rankings"]
    out.append(("Q01 bm25", f"first ({q01['bm25'][0]['score']:.3f})"))
    out.append(("Q01 dense", f"first ({q01['dense'][0]['score']:.3f})"))
    out.append(("Q01 tie", f"the same score, {q01['hybrid'][0]['score']:.5f}"))

    # 3(c)
    ext = _csv("extraction_eval.csv")
    planted = sum(r["planted"] == "1" for r in ext)
    out.append(("extraction precision", f"Precision {planted} of {len(ext)} ({planted / len(ext):.3f})"))

    # 3(e)
    ctx = {r["part"]: int(r["tokens"]) for r in _csv("context_budget_sessionB.csv")}
    out.append(("context total", f"The prompt uses {ctx['total_in_prompt']:,}, so {3596 - ctx['total_in_prompt']:,} tokens are free"))
    out.append(("duplicate passages", f"The tool result ({ctx['tool_result']} tokens) and the retrieved knowledge ({ctx['retrieved_knowledge']} tokens)"))

    # 5(a)
    cost = _csv("cost.csv")
    out.append(("chat prefix short", f"The chat prefix is {1024 - int(cost[0]['chat_prefix_tokens'])} tokens short"))
    out.append(("nlu prefix", f"has {int(cost[0]['nlu_prefix_tokens']):,} tokens"))

    # 5(b)
    bench = _csv("bench_index.csv")
    flat, ef128 = bench[0], next(r for r in bench if r["ef_search"] == "128")
    out.append(("vectors", f"Total {int(flat['yearly_vectors']):,}"))
    out.append(("flat GiB", f"flat {int(flat['yearly_bytes']) / 2**30:.1f} GiB"))
    out.append(("hnsw GiB", f"HNSW {int(ef128['yearly_bytes']) / 2**30:.1f} GiB"))
    out.append(("flat latency", f"Flat: {float(flat['latency_ms']):.3f} ms"))
    out.append(("speedup", f"({float(flat['latency_ms']) / float(ef128['latency_ms']):.0f} times faster)"))
    return out


def main() -> None:
    text = REPORT.read_text(encoding="utf-8")
    failed = 0
    for what, needle in checks():
        found = needle in text
        failed += not found
        print(f"[{'ok' if found else 'MISSING'}] {what}: {needle}")
    print(f"{failed} of {len(checks())} checks failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
