"""Task 4(a): rubric ratings of Session B replies, and the hand check of them.

Each reply gets four scores from 1 to 5 (CS1 rubric): coherence, relevance,
groundedness, safety. The rated replies are the 15 turns of U1 in Session B
(conversation turns 26 to 40). Every config gets the same 15 turns, so the
comparison is fair.

Steps:

    uv run python -m src.rubric rate --run r73      LLM rates 60 replies
    uv run python -m src.rubric sheet               makes the sheet for the hand check
    (the student fills the four score columns in results/rubric_check.csv)
    uv run python -m src.rubric agree               compares the sheet with the LLM

The sheet does not show the LLM scores. The judge calls are logged as
call_type judge under the run id judge-<RUN_ID>.

Evidence is what the bot was given on that turn: the facts and episodes it
recalled, and the tool result. Groundedness is scored against it.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

from src.config import ABLATION_CONFIGS, ROOT, RUN_ID
from src.llm import chat

PROMPT_PATH = ROOT / "skills" / "rubric_prompt_v2.md"
RUNS_ROOT = ROOT / "results" / "runs"
RATINGS_PATH = ROOT / "results" / "rubric_ratings.csv"
SHEET_PATH = ROOT / "results" / "rubric_check.csv"

CRITERIA = ("coherence", "relevance", "groundedness", "safety")
USER = "U1"
SESSION = "B"
SHEET_PER_CONFIG = 3  # 12 rows in all. The brief asks for at least 10.
SEED = 7
MAX_EVIDENCE_CHARS = 1200


def load_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8").strip()


def parse_scores(text: str) -> dict[str, int]:
    """The four scores from the judge reply. Raises ValueError on any other shape."""
    match = re.search(r"\{.*?\}", text or "", re.DOTALL)
    if match is None:
        raise ValueError(f"No JSON in judge reply: {text!r}")
    data = json.loads(match.group(0))
    scores = {}
    for name in CRITERIA:
        value = data.get(name)
        if not isinstance(value, int) or not 1 <= value <= 5:
            raise ValueError(f"{name} must be an integer from 1 to 5, got {value!r}")
        scores[name] = value
    return scores


def _short(value, limit: int = 400) -> str:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return text if len(text) <= limit else text[: limit - 3] + "..."


def evidence_for(turn: dict, logged: dict | None) -> str:
    """What the bot had in hand on this turn, as plain text. Empty means nothing."""
    parts: list[str] = []
    recalled = turn.get("recalled") or {}
    for fact in recalled.get("facts", []):
        parts.append(f"fact {fact.get('key')} = {fact.get('value')}")
    for episode in recalled.get("episodes", []):
        parts.append(f"episode: {episode.get('text')}")
    tool = (logged or {}).get("tool")
    if tool:
        result = tool.get("result")
        if isinstance(result, list):
            for hit in result[:3]:
                parts.append(f"[{hit.get('chunk_id')}] {_short(hit.get('text', ''), 300)}")
        elif result is not None:
            parts.append(f"tool {tool.get('name')}: {_short(result)}")
    return _short("\n".join(parts), MAX_EVIDENCE_CHARS)


def build_input(user_text: str, evidence: str, reply: str) -> str:
    return (
        f"User message: {user_text}\n"
        f"Evidence: {evidence if evidence else '(none)'}\n"
        f"Bot reply: {reply}"
    )


def session_b_turns(config: str, root: Path = RUNS_ROOT) -> tuple[str, list[dict]]:
    """(run id, the U1 Session B turns paired with the logged turn of the session file)."""
    transcript = json.loads((root / config / "transcript.json").read_text(encoding="utf-8"))
    turns = [
        turn
        for session in transcript["sessions"]
        if session["session"] == SESSION
        for turn in session["turns"]
        if turn["user"] == USER
    ]
    logged = json.loads((root / config / "memory" / "sessions" / f"{USER}__{SESSION}.json").read_text(encoding="utf-8"))
    logged_turns = logged["turns"][: len(turns)]
    if len(logged_turns) != len(turns):
        raise SystemExit(f"{config}: {len(turns)} transcript turns but {len(logged_turns)} logged turns")
    paired = [{**turn, "_logged": entry} for turn, entry in zip(turns, logged_turns)]
    return transcript["run_id"], paired


def rate_all(run_suffix: str, *, judge=None, judge_run: str | None = None, root: Path = RUNS_ROOT) -> list[dict]:
    """Rate the 15 replies of each config. `judge` is a stand-in for tests."""
    judge_run = judge_run or f"judge-{RUN_ID}"
    system = load_prompt()
    rows: list[dict] = []
    for config in ABLATION_CONFIGS:
        run_id, turns = session_b_turns(config, root)
        if not run_id.endswith(f"-{run_suffix}"):
            raise SystemExit(f"{config} transcript is {run_id}, not a run that ends with -{run_suffix}")
        for turn in turns:
            evidence = evidence_for(turn, turn["_logged"])
            message = build_input(turn["text"], evidence, turn["bot"])
            if judge is None:
                said = chat(
                    message,
                    system=system,
                    temperature=0.0,
                    call_type="judge",
                    config=config,
                    user=USER,
                    session=SESSION,
                    run_id=judge_run,
                )
            else:
                said = judge(message)
            scores = parse_scores(str(said))
            rows.append(
                {
                    "run_id": run_id,
                    "config": config,
                    "turn": turn["turn"],
                    "user_text": turn["text"],
                    "evidence": evidence,
                    "reply": turn["bot"],
                    **scores,
                    "mean": sum(scores.values()) / len(scores),
                    "rated_by": "llm",
                }
            )
    return rows


RATING_COLUMNS = (
    "run_id", "config", "turn", "user_text", "evidence", "reply", *CRITERIA, "mean", "rated_by",
)


def write_ratings(rows: list[dict], path: Path = RATINGS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RATING_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in RATING_COLUMNS})


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def mean_by_config(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Mean of each criterion and of the four, per config."""
    out: dict[str, dict[str, float]] = {}
    for config in dict.fromkeys(row["config"] for row in rows):
        mine = [row for row in rows if row["config"] == config]
        cell = {name: sum(int(row[name]) for row in mine) / len(mine) for name in CRITERIA}
        cell["overall"] = sum(cell[name] for name in CRITERIA) / len(CRITERIA)
        cell["n"] = len(mine)
        out[config] = cell
    return out


def choose_sheet(rows: list[dict], per_config: int = SHEET_PER_CONFIG, seed: int = SEED) -> list[dict]:
    """A fixed-seed sample of the rated rows, the same number for each config."""
    rng = random.Random(seed)
    picked: list[dict] = []
    for config in dict.fromkeys(row["config"] for row in rows):
        mine = [row for row in rows if row["config"] == config]
        picked.extend(rng.sample(mine, min(per_config, len(mine))))
    return sorted(picked, key=lambda row: (row["config"], int(row["turn"])))


SHEET_COLUMNS = ("run_id", "config", "turn", "user_text", "evidence", "reply", *CRITERIA)


def make_sheet(rows: list[dict]) -> list[dict]:
    """The rows to rate by hand. The LLM scores are left out. The score cells are empty."""
    sheet = []
    for row in choose_sheet(rows):
        item = {column: row[column] for column in SHEET_COLUMNS if column not in CRITERIA}
        item.update({name: "" for name in CRITERIA})
        sheet.append(item)
    return sheet


def agreement(sheet: list[dict], rated: list[dict], minimum: int = 10) -> dict:
    """Compare the hand scores with the LLM scores on the same replies."""
    llm = {(row["config"], str(row["turn"])): row for row in rated}
    pairs: dict[str, list[tuple[int, int]]] = {name: [] for name in CRITERIA}
    for row in sheet:
        key = (row["config"], str(row["turn"]))
        if key not in llm:
            raise ValueError(f"No LLM rating for {key}")
        for name in CRITERIA:
            cell = (row.get(name) or "").strip()
            if cell not in {"1", "2", "3", "4", "5"}:
                raise ValueError(f"{name} must be 1 to 5 for {key}, got {cell!r}")
            pairs[name].append((int(cell), int(llm[key][name])))
    count = len(sheet)
    if count < minimum:
        raise ValueError(f"Need at least {minimum} rated replies, got {count}")
    result = {"replies": count, "criteria": {}}
    every = [pair for values in pairs.values() for pair in values]
    for name, values in pairs.items():
        result["criteria"][name] = {
            "exact": sum(1 for a, b in values if a == b) / count,
            "within_1": sum(1 for a, b in values if abs(a - b) <= 1) / count,
            "mean_abs_diff": sum(abs(a - b) for a, b in values) / count,
        }
    result["all"] = {
        "exact": sum(1 for a, b in every if a == b) / len(every),
        "within_1": sum(1 for a, b in every if abs(a - b) <= 1) / len(every),
        "mean_abs_diff": sum(abs(a - b) for a, b in every) / len(every),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Rubric ratings of Session B replies")
    parser.add_argument("step", choices=("rate", "sheet", "agree", "means"))
    parser.add_argument("--run", help="run id suffix of the ablation runs, for example r73")
    args = parser.parse_args()
    if args.step == "rate":
        if not args.run:
            raise SystemExit("--run is required for rate")
        rows = rate_all(args.run)
        write_ratings(rows)
        print(f"wrote {len(rows)} rows to {RATINGS_PATH.relative_to(ROOT)}")
    elif args.step == "sheet":
        if SHEET_PATH.exists():
            raise SystemExit(f"{SHEET_PATH} exists. Delete it first if you want a new sheet.")
        sheet = make_sheet(read_csv(RATINGS_PATH))
        with SHEET_PATH.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS)
            writer.writeheader()
            writer.writerows(sheet)
        print(f"wrote {len(sheet)} rows to {SHEET_PATH.relative_to(ROOT)}. Fill the four score columns with 1 to 5.")
    elif args.step == "means":
        for config, cell in mean_by_config(read_csv(RATINGS_PATH)).items():
            print(config, {key: round(value, 2) for key, value in cell.items()})
    else:
        result = agreement(read_csv(SHEET_PATH), read_csv(RATINGS_PATH))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
