"""Task 3(d): compare episodic weightings on the E probes (P07, P08).

The score is alpha * recency + beta * importance + gamma * cosine
(src.episodic_memory.score). Each weighting is one (alpha, beta, gamma).
The store is memory/episodic.jsonl, the file left after Session B of
hybrid_mem. The gold episodes are chosen by their text, so the check does
not depend on an id.

All episodes of a run are written within one minute. So the recency term is
almost the same for every episode. To test the recency term, the script also
scores with "now" moved forward by --shift hours. That table is a simulation.
The report must say so.

    uv run python -m src.eval_episodic
    uv run python -m src.eval_episodic --shift 0 48

The query embedding is a real call. It is logged under the run id of the shell.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta

from src import episodic_memory
from src.config import EPISODIC_DECAY, MEMORY_RELEVANCE, ROOT
from src.episodic_memory import EpisodicMemory

OUTPUT_PATH = ROOT / "results" / "episodic_weightings.csv"

# (name, alpha, beta, gamma)
WEIGHTINGS = (
    ("equal 1/1/1 (kept)", 1.0, 1.0, 1.0),
    ("relevance only 0/0/1", 0.0, 0.0, 1.0),
    ("recency only 1/0/0", 1.0, 0.0, 0.0),
    ("importance only 0/1/0", 0.0, 1.0, 0.0),
    ("recency + importance 1/1/0", 1.0, 1.0, 0.0),
)

# probe id -> (user, question, test that picks the gold episode)
PROBES = {
    "P07": (
        "U1",
        "What did I book last time, and what was it for?",
        lambda row: row["type"] == "booking" and "desk 14" in row["text"],
    ),
    "P08": (
        "U1",
        "What did I decide about the laptop, repair or refresh?",
        lambda row: "refresh rather than" in row["text"],
    ),
}


def rank_of_gold(ranked: list[dict], is_gold) -> int | None:
    """1-based rank of the first gold episode, or None when it is not returned."""
    for position, row in enumerate(ranked, start=1):
        if is_gold(row):
            return position
    return None


def compare(shift_hours: float = 0.0, cutoff: bool = True) -> list[dict]:
    """Rank the gold episode under each weighting.

    cutoff=False sets the relevance cut-off to 0 for this call only. Then every
    episode of the user is scored, so the weightings can be compared. The live
    system keeps the cut-off.
    """
    if not cutoff:
        episodic_memory.MEMORY_RELEVANCE = -1.0
    try:
        return _compare(shift_hours, cutoff)
    finally:
        episodic_memory.MEMORY_RELEVANCE = MEMORY_RELEVANCE


def _compare(shift_hours: float, cutoff: bool) -> list[dict]:
    store = EpisodicMemory()
    newest = max(datetime.fromisoformat(row["ts"]) for row in store._read())
    now = newest + timedelta(hours=shift_hours)
    results = []
    for name, alpha, beta, gamma in WEIGHTINGS:
        for probe_id, (user, question, is_gold) in PROBES.items():
            ranked = store.recall(user, question, top_k=20, now=now, alpha=alpha, beta=beta, gamma=gamma)
            position = rank_of_gold(ranked, is_gold)
            results.append(
                {
                    "cutoff": int(cutoff),
                    "shift_hours": shift_hours,
                    "weighting": name,
                    "alpha": alpha,
                    "beta": beta,
                    "gamma": gamma,
                    "probe": probe_id,
                    "gold_rank": position,
                    "hit_at_1": int(position == 1),
                    "hit_at_3": int(position is not None and position <= 3),
                    "top3": [row["id"] for row in ranked[:3]],
                    "top_scores": [round(row["score"], 3) for row in ranked[:3]],
                }
            )
    return results


def write_csv(rows: list[dict], path=OUTPUT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "cutoff", "shift_hours", "weighting", "alpha", "beta", "gamma", "probe",
        "gold_rank", "hit_at_1", "hit_at_3", "top3", "top_scores",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {**row, "top3": " ".join(row["top3"]), "top_scores": " ".join(map(str, row["top_scores"]))}
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Episodic weightings on the E probes")
    parser.add_argument(
        "--shift",
        type=float,
        nargs="*",
        default=[0.0],
        help="hours to move now forward. A uniform shift does not change the order, because all episodes are written within one minute.",
    )
    args = parser.parse_args()
    all_rows: list[dict] = []
    for cutoff in (True, False):
        for shift in args.shift:
            rows = compare(shift, cutoff)
            all_rows.extend(rows)
            label = "real ages" if shift == 0 else f"SIMULATED, now + {shift:g} h"
            label += ", with the 0.30 cut-off (live system)" if cutoff else ", NO cut-off (test setting)"
            print(f"\n== {label} (decay {EPISODIC_DECAY} per hour)")
            for name, *_ in WEIGHTINGS:
                cells = [row for row in rows if row["weighting"] == name]
                line = "  ".join(
                    f"{row['probe']} rank {row['gold_rank']} top3 {','.join(row['top3'])}" for row in cells
                )
                print(f"{name:30s} {line}")
    write_csv(all_rows)
    print(f"\nwrote {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
