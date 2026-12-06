"""Hand check of the LLM judge (FAQ 4: at least 20 verdicts).

Two steps. The student does the middle one.

1. Make a rating sheet. It holds the question, the expected answer and the
   bot reply. It does NOT hold the judge verdict, so the rater is not
   influenced by it.

       uv run python -m src.judge_check sample

2. The student fills the column manual_correct with 1 or 0 for every row.

3. Compare the sheet with results/probe_results.csv.

       uv run python -m src.judge_check agree

The agreement is the share of rows where the student and the judge gave the
same verdict. The script also prints Cohen's kappa, because a judge that
says "incorrect" for most rows can agree often by chance.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from src.config import ROOT
from src.probe_results import OUTPUT_PATH, load_probe_table, read_csv

SHEET_PATH = ROOT / "results" / "judge_check.csv"
SHEET_COLUMNS = (
    "run_id",
    "config",
    "probe_id",
    "question",
    "expected",
    "must_not_contain",
    "answer",
    "manual_correct",
)
SAMPLE_SIZE = 24
MIN_ROWS = 20
SEED = 7


def choose(rows: list[dict], size: int = SAMPLE_SIZE, seed: int = SEED) -> list[dict]:
    """A fixed-seed sample with both verdicts present, so one class cannot fill it.

    Half of the sample comes from rows the judge marked 1 and half from rows
    it marked 0, as far as each side has rows. The rest comes from the other
    side. The result is sorted so the sheet reads in a stable order.
    """
    rng = random.Random(seed)
    right = [row for row in rows if int(row["correct"]) == 1]
    wrong = [row for row in rows if int(row["correct"]) == 0]
    rng.shuffle(right)
    rng.shuffle(wrong)
    half = size // 2
    take_right = min(len(right), half)
    take_wrong = min(len(wrong), size - take_right)
    take_right = min(len(right), size - take_wrong)
    picked = right[:take_right] + wrong[:take_wrong]
    return sorted(picked, key=lambda row: (row["config"], row["probe_id"]))


def make_sheet(rows: list[dict], table: dict[str, dict]) -> list[dict]:
    sheet = []
    # SP rows are judged by hand already, so they are not in the judge sample.
    rows = [row for row in rows if row["probe_id"] in table]
    for row in choose(rows):
        probe = table[row["probe_id"]]
        sheet.append(
            {
                "run_id": row["run_id"],
                "config": row["config"],
                "probe_id": row["probe_id"],
                "question": probe["question"],
                "expected": row["expected"],
                "must_not_contain": probe.get("must_not_contain", ""),
                "answer": row["answer"],
                "manual_correct": "",
            }
        )
    return sheet


def agreement(sheet: list[dict], rows: list[dict]) -> dict:
    """Compare the manual column with the judge verdicts.

    Raises ValueError when a manual cell is empty or not 0 or 1, when a row
    has no judge verdict, or when fewer than MIN_ROWS rows are filled.
    """
    verdicts = {(row["run_id"], row["config"], row["probe_id"]): int(row["correct"]) for row in rows}
    pairs: list[tuple[int, int]] = []
    for row in sheet:
        cell = (row.get("manual_correct") or "").strip()
        if cell not in ("0", "1"):
            raise ValueError(
                f"manual_correct must be 0 or 1 for {row['config']} {row['probe_id']}, got {cell!r}"
            )
        key = (row["run_id"], row["config"], row["probe_id"])
        if key not in verdicts:
            raise ValueError(f"No judge verdict for {key}")
        pairs.append((int(cell), verdicts[key]))
    if len(pairs) < MIN_ROWS:
        raise ValueError(f"Need at least {MIN_ROWS} rated rows, got {len(pairs)}")

    same = sum(1 for manual, judge in pairs if manual == judge)
    total = len(pairs)
    observed = same / total
    manual_yes = sum(manual for manual, _ in pairs) / total
    judge_yes = sum(judge for _, judge in pairs) / total
    chance = manual_yes * judge_yes + (1 - manual_yes) * (1 - judge_yes)
    kappa = None if chance == 1 else (observed - chance) / (1 - chance)
    return {"rows": total, "same": same, "agreement": observed, "kappa": kappa}


def _read_sheet(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description="Hand check of the LLM judge")
    parser.add_argument("step", choices=("sample", "agree"))
    args = parser.parse_args()
    if args.step == "sample":
        if SHEET_PATH.exists():
            raise SystemExit(f"{SHEET_PATH} exists. Delete it first if you want a new sheet.")
        sheet = make_sheet(read_csv(OUTPUT_PATH), load_probe_table())
        with SHEET_PATH.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS)
            writer.writeheader()
            writer.writerows(sheet)
        print(f"wrote {len(sheet)} rows to {SHEET_PATH}. Fill manual_correct with 1 or 0.")
        return
    result = agreement(_read_sheet(SHEET_PATH), read_csv(OUTPUT_PATH))
    kappa = "n/a" if result["kappa"] is None else f"{result['kappa']:.2f}"
    print(
        f"rows {result['rows']}, same {result['same']}, "
        f"agreement {result['agreement']:.1%}, kappa {kappa}"
    )


if __name__ == "__main__":
    main()
