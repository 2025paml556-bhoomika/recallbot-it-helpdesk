"""Task 5(a): monthly cost of trim and hybrid_mem, with and without prompt caching.

Tokens come from logs/calls.jsonl. Prices come from one named row (PRICE).
Nothing else is typed in by hand.

Method

  1. For one run, add input_tokens and output_tokens over every call that has
     a turn number. Divide by the number of distinct turns in the run.
  2. One conversation has as many turns as data/test_conversation.json.
  3. Monthly tokens = DAILY_USERS * DAYS * turns * tokens per turn.
     One conversation per user per day.
  4. Cost without caching = input * input price + output * output price.
  5. Cost with caching. A call has a fixed prefix when its system prompt is
     the same on every call. The prefix is cacheable only when it reaches
     MIN_CACHEABLE tokens. Cached prefix tokens are billed at the cached-input
     price. A cache write costs WRITE_FACTOR times the input price, and one
     write is made for each cache lifetime of 30 minutes.

The fixed prefixes in this system:

  nlu    SYSTEM_PROMPT of src/nlu.py. It is sent on every NLU call.
  chat   skills/system_prompt_v2.md. It is below the minimum, so it is not
         cached. The repo has no few-shot examples to make it longer.

Token counts are Qwen3 tokens (the chat model of the project). The price row
is for an OpenAI model, which counts tokens a little differently. The report
states this.

    uv run python -m src.cost
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.config import ROOT
from src.context_builder import count_tokens
from src.report_numbers import lines_of, load_log

# The price row. It is NOT from the CS3 table. Sources:
#   https://developers.openai.com/api/docs/pricing  (GPT-6.2 Sol, Standard)
#   https://developers.openai.com/api/docs/guides/prompt-caching
PRICE = {
    "model": "gpt-6.2-sol",
    "input_per_m": 2.00,
    "output_per_m": 10.00,
    "cached_input_per_m": 0.10,
}
MIN_CACHEABLE = 1024  # tokens, for GPT-5.6 and later
WRITE_FACTOR = 1.25  # a 30-minute cache write costs 1.25 times the input price
CACHE_LIFETIME_MINUTES = 30

DAILY_USERS = 100_000
DAYS = 30
OUT_PATH = ROOT / "results" / "cost.csv"

# label in the report -> run id in the log
RUNS = {
    "trim": "stm-trim-r84",
    "hybrid_mem": "abl-hybrid_mem-r73",
}


def conversation_turns(path: Path = ROOT / "data" / "test_conversation.json") -> int:
    """Number of user turns in the scripted conversation."""
    return len(json.loads(path.read_text(encoding="utf-8"))["turns"])


def fixed_prefixes() -> dict[str, int]:
    """Tokens of the fixed system prompt of each call type that has one."""
    from src.agent import reply_system
    from src.nlu import SYSTEM_PROMPT

    return {
        "nlu": count_tokens(SYSTEM_PROMPT),
        "chat": count_tokens(reply_system(booking=False)),
    }


def run_tokens(run_id: str, log: list[dict]) -> dict:
    """Call counts and token sums for one run, from the log."""
    lines = [row for row in lines_of(run_id, log) if row.get("turn") is not None]
    if not lines:
        raise SystemExit(f"No log lines with a turn for {run_id}.")
    turns = {(row["user"], row["session"], row["turn"]) for row in lines}
    by_type: dict[str, dict[str, int]] = {}
    for row in lines:
        cell = by_type.setdefault(row["call_type"], {"calls": 0, "input": 0, "output": 0})
        cell["calls"] += 1
        cell["input"] += row["input_tokens"]
        cell["output"] += row["output_tokens"]
    return {"run_id": run_id, "turns": len(turns), "by_type": by_type}


def monthly(
    tokens: dict,
    *,
    turns_per_conversation: int,
    prefixes: dict[str, int],
    hit_rate: float = 1.0,
    price: dict = PRICE,
    users: int = DAILY_USERS,
    days: int = DAYS,
) -> dict:
    """Monthly cost without and with caching, for one run's measured tokens."""
    scale = users * days * turns_per_conversation / tokens["turns"]
    calls = {kind: cell["calls"] * scale for kind, cell in tokens["by_type"].items()}
    input_total = sum(cell["input"] for cell in tokens["by_type"].values()) * scale
    output_total = sum(cell["output"] for cell in tokens["by_type"].values()) * scale

    plain = input_total * price["input_per_m"] / 1e6 + output_total * price["output_per_m"] / 1e6

    cacheable = {kind: prefix for kind, prefix in prefixes.items() if prefix >= MIN_CACHEABLE and kind in calls}
    cacheable_tokens = sum(calls[kind] * prefix for kind, prefix in cacheable.items())
    hit_tokens = cacheable_tokens * hit_rate
    windows = days * 24 * 60 / CACHE_LIFETIME_MINUTES
    write_tokens = sum(cacheable.values()) * windows

    cached = (
        (input_total - hit_tokens - write_tokens) * price["input_per_m"] / 1e6
        + hit_tokens * price["cached_input_per_m"] / 1e6
        + write_tokens * price["input_per_m"] * WRITE_FACTOR / 1e6
        + output_total * price["output_per_m"] / 1e6
    )
    return {
        "input_tokens": input_total,
        "output_tokens": output_total,
        "cacheable_tokens": cacheable_tokens,
        "write_tokens": write_tokens,
        "no_cache_usd": plain,
        "cache_usd": cached,
        "saving_usd": plain - cached,
        "saving_pct": 100 * (plain - cached) / plain if plain else 0.0,
    }


def build(log: list[dict] | None = None, hit_rates=(1.0, 0.5)) -> list[dict]:
    """One row per config and hit rate."""
    log = load_log() if log is None else log
    prefixes = fixed_prefixes()
    turns = conversation_turns()
    rows = []
    for label, run_id in RUNS.items():
        tokens = run_tokens(run_id, log)
        total_in = sum(cell["input"] for cell in tokens["by_type"].values())
        total_out = sum(cell["output"] for cell in tokens["by_type"].values())
        for hit_rate in hit_rates:
            result = monthly(tokens, turns_per_conversation=turns, prefixes=prefixes, hit_rate=hit_rate)
            rows.append(
                {
                    "config": label,
                    "run_id": run_id,
                    "logged_turns": tokens["turns"],
                    "turns_per_conversation": turns,
                    "hit_rate": hit_rate,
                    "input_tokens_per_turn": total_in / tokens["turns"],
                    "output_tokens_per_turn": total_out / tokens["turns"],
                    "nlu_prefix_tokens": prefixes["nlu"],
                    "chat_prefix_tokens": prefixes["chat"],
                    **result,
                }
            )
    return rows


def write_csv(rows: list[dict], path: Path = OUT_PATH) -> None:
    """Write the rows to results/cost.csv."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (round(value, 2) if isinstance(value, float) else value) for key, value in row.items()})


def main() -> None:
    argparse.ArgumentParser(description="Monthly cost, with and without caching").parse_args()
    rows = build()
    write_csv(rows)
    print(f"price row: {PRICE}  (not the CS3 table)")
    print(f"users/day {DAILY_USERS}, days {DAYS}, turns/conversation {rows[0]['turns_per_conversation']}")
    print(f"prefix tokens: nlu {rows[0]['nlu_prefix_tokens']}, chat {rows[0]['chat_prefix_tokens']}, minimum {MIN_CACHEABLE}")
    for row in rows:
        print(
            f"{row['config']:10s} hit {row['hit_rate']:.1f}  in/turn {row['input_tokens_per_turn']:.0f}"
            f"  out/turn {row['output_tokens_per_turn']:.0f}  no cache ${row['no_cache_usd']:,.0f}"
            f"  cache ${row['cache_usd']:,.0f}  saving {row['saving_pct']:.1f}%"
        )
    print(f"wrote {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
