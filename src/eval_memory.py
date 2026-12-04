"""Task 3(c): extraction precision and recall against the planted facts.

The planted facts are in data/test_conversation.json (facts, updates, forgets).
The stored facts are in memory/semantic.jsonl, the file left after Session B
of hybrid_mem. A fact is matched on (user, key, value). The source turn is not
used, because the turn of a U2 fact counts inside its own session.

    recall     planted values found in the store, over planted values.
               A planted value is a fact value or the new value of an update.
               A forgotten value is not planted: it must be absent.
    precision  stored rows that hold a planted value, over all stored rows.
    extra rows the rows that hold no planted value. They are listed, so the
               report can say what they are. They are not all wrong:
               the agent also keeps the slots it read (location, asset_id).

    uv run python -m src.eval_memory
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.config import ROOT, SEMANTIC_PATH

CONVERSATION_PATH = ROOT / "data" / "test_conversation.json"
OUTPUT_PATH = ROOT / "results" / "extraction_eval.csv"


def planted_facts(conversation: dict) -> tuple[set[tuple[str, str, str]], list[dict]]:
    """(user, key, value) to find, and the forget requests."""
    wanted: set[tuple[str, str, str]] = set()
    forgets: list[dict] = []
    for turn in conversation["turns"]:
        for fact in turn.get("facts", []):
            wanted.add((turn["user"], fact["key"], fact["value"]))
        for update in turn.get("updates", []):
            wanted.add((turn["user"], update["key"], update["new"]))
        for forget in turn.get("forgets", []):
            forgets.append({"user": turn["user"], **forget})
    forgotten = {(item["user"], item["key"], item["value"]) for item in forgets}
    return wanted - forgotten, forgets


def read_store(path: Path = SEMANTIC_PATH) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            row.pop("embedding", None)
            rows.append(row)
    return rows


def score(conversation: dict, store: list[dict]) -> dict:
    wanted, forgets = planted_facts(conversation)
    stored = {(row["user"], row["key"], row["value"]) for row in store}
    found = wanted & stored
    matching_rows = [row for row in store if (row["user"], row["key"], row["value"]) in wanted]
    extra = [row for row in store if (row["user"], row["key"], row["value"]) not in wanted]
    leaked = [
        item for item in forgets if any(item["value"] in json.dumps(row, ensure_ascii=False) for row in store)
    ]
    return {
        "planted": len(wanted),
        "found": len(found),
        "missing": sorted(wanted - stored),
        "stored_rows": len(store),
        "matching_rows": len(matching_rows),
        "extra_rows": extra,
        "recall": len(found) / len(wanted) if wanted else 0.0,
        "precision": len(matching_rows) / len(store) if store else 0.0,
        "forget_requests": len(forgets),
        "forgotten_value_still_stored": leaked,
        "superseded_rows": sum(1 for row in store if row["status"] == "superseded"),
    }


def write_csv(result: dict, store: list[dict], path: Path = OUTPUT_PATH) -> None:
    extra_ids = {row["id"] for row in result["extra_rows"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "user", "key", "value", "source_turn", "status", "planted"])
        for row in store:
            planted = 0 if row["id"] in extra_ids else 1
            writer.writerow([row["id"], row["user"], row["key"], row["value"], row["source_turn"], row["status"], planted])


def main() -> None:
    conversation = json.loads(CONVERSATION_PATH.read_text(encoding="utf-8"))
    store = read_store()
    result = score(conversation, store)
    write_csv(result, store)
    print(f"planted values: {result['planted']}, found: {result['found']}, recall {result['recall']:.3f}")
    print(f"missing: {result['missing']}")
    print(
        f"stored rows: {result['stored_rows']}, rows with a planted value: {result['matching_rows']}, "
        f"precision {result['precision']:.3f}"
    )
    print(f"superseded rows: {result['superseded_rows']}")
    print("extra rows (no planted value):")
    for row in result["extra_rows"]:
        print(f"  {row['id']} {row['user']} {row['key']} = {row['value']} ({row['status']})")
    print(f"forget requests: {result['forget_requests']}, forgotten value still stored: {result['forgotten_value_still_stored']}")
    print(f"wrote {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
