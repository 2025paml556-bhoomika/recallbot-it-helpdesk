"""Run Session A once under each short-term memory strategy.

Each strategy gets its own run_id, stm-<strategy>-<RUN_ID>, so the runs can be
told apart in logs/calls.jsonl. The state tracker stays on: it is the same
Session either way. Memory is written to results/history_runs/<RUN_ID>/<strategy>/,
not to the shared memory/, so a measurement run does not change what the page
recalls. A run never reuses the folder of an older run. The newest transcript
is also copied to results/history_runs/<strategy>/transcript.json.

    python -m src.run_history
    python -m src.run_history --strategy trim
"""

from __future__ import annotations

import argparse
import json
import re

from src.agent import Session
from src.config import ROOT, RUN_ID
from src.history import STRATEGIES
from src.memory import Memory

CONVERSATION_PATH = ROOT / "data" / "test_conversation.json"
PROBES_PATH = ROOT / "data" / "probes.json"
RUN_ROOT = ROOT / "results" / "history_runs"

# A probe passes when the expected phrase appears. A forgotten fact passes
# when the reply says it is not known, and fails when the value comes back.
# "not have" alone is not enough: "You do not have to change it" is an answer.
# It matches only when the thing that is not held is named.
UNKNOWN = re.compile(
    r"don'?t know|don'?t have|no record|not know"
    r"|not have (?:that|a record|an answer|any record|any information|information)"
    r"|cannot find",
    re.IGNORECASE,
)

# The expected text of every probe whose right answer is "not known".
UNKNOWN_ANSWER = "I don't know."

# Session A probes the short-term window can actually answer. A fact asked
# in Session B is long-term memory, which is a later step.
SESSION = "A"

# The memory types a history run may read. Only the knowledge base is on.
# Semantic and episodic memory are off, so a fact from an early turn can come
# back only through the window the strategy shows. With them on, the fact
# store answers every probe and the three strategies cannot differ.
HISTORY_USES = {"kb": True, "semantic": False, "episodic": False}

# A state probe is answered in the live turn it repeats. See _state_probe.
STATE_CATEGORY = "S"


def load_turns(session: str = SESSION) -> list[dict]:
    payload = json.loads(CONVERSATION_PATH.read_text(encoding="utf-8"))
    return [turn for turn in payload["turns"] if turn["session"] == session]


def load_probes(session: str = SESSION) -> list[dict]:
    payload = json.loads(PROBES_PATH.read_text(encoding="utf-8"))
    return [probe for probe in payload["probes"] if probe["session"] == session]


def run_strategy(strategy: str, turns: list[dict], probes: list[dict]) -> dict:
    """Play Session A, then ask each probe against the state it left."""
    # RUN_ID changes per run (RECALLBOT_RUN_ID), so a rerun never shares an
    # id with lines already in the call log. A run that stopped early leaves
    # its lines under its own id.
    run_id = f"stm-{strategy}-{RUN_ID}"
    # The state of this run (memory, database, working notes) lives in its
    # own folder. An older run can then not leave notes that this run loads.
    root = RUN_ROOT / RUN_ID / strategy
    if root.exists():
        raise SystemExit(f"{root} already exists. Set a new RECALLBOT_RUN_ID.")
    replies = []
    session = Session(
        "U1",
        "A",
        db_path=root / "helpdesk.sqlite",
        memory=Memory("U1", "A", root=root / "memory"),
        strategy=strategy,
        uses=HISTORY_USES,
    )
    session.run_id = run_id
    for turn in turns:
        text = turn["text"]
        session.ingest(text)
        decision = session.decide(text)
        said = session.reply(text, decision)
        replies.append(
            {
                "turn": turn["turn"],
                "user": text,
                "bot": said,
                "action": decision.get("action"),
                "session_slots": {k: v for k, v in session.slots.items() if v},
            }
        )

    asked = []
    for probe in probes:
        live = _state_probe(probe, replies)
        if live is not None:
            asked.append(live)
            continue
        text = probe["question"]
        session.ingest(text)
        decision = session.decide(text)
        said = session.reply(text, decision)
        asked.append(
            {
                "id": probe["id"],
                "category": probe["category"],
                "question": text,
                "expected": probe["expected"],
                "evidence_turn": probe.get("evidence_turn"),
                "reply": said,
                "passed": _passed(probe, said),
            }
        )
    transcript = {"strategy": strategy, "run_id": run_id, "turns": replies, "probes": asked}
    root.mkdir(parents=True, exist_ok=True)
    body = json.dumps(transcript, ensure_ascii=False, indent=2) + "\n"
    (root / "transcript.json").write_text(body, encoding="utf-8")
    # src.probe_results reads the newest transcript of each strategy here.
    latest = RUN_ROOT / strategy
    latest.mkdir(parents=True, exist_ok=True)
    (latest / "transcript.json").write_text(body, encoding="utf-8")
    return transcript


def _state_probe(probe: dict, replies: list[dict]) -> dict | None:
    """The probe entry for a state probe, read from its evidence turn.

    A state probe ("And for Friday?") repeats the user message of its
    evidence turn. The slots of the live dialogue answer it. Asked after
    the last turn, the slots hold a later booking. So the reply of the
    evidence turn is the answer. Returns None for any other probe.
    """
    if probe.get("category") != STATE_CATEGORY:
        return None
    for row in replies:
        if row["turn"] != probe.get("evidence_turn"):
            continue
        if row["user"].strip() != probe["question"].strip():
            return None
        return {
            "id": probe["id"],
            "category": probe["category"],
            "question": probe["question"],
            "expected": probe["expected"],
            "evidence_turn": probe.get("evidence_turn"),
            "reply": row["bot"],
            "passed": _passed(probe, row["bot"]),
            # The judge reads the slots held after this turn.
            "session_slots": row["session_slots"],
            "answered_in": "live",
        }
    return None


def _passed(probe: dict, reply: str) -> bool:
    """True when the reply contains the expected phrase.

    A probe that expects "I don't know." passes when the reply says it is not
    known and does not hold the banned text (must_not_contain).
    """
    expected = str(probe.get("expected") or "")
    text = reply or ""
    if expected == UNKNOWN_ANSWER or probe.get("category") == "F":
        banned = str(probe.get("must_not_contain") or "")
        return UNKNOWN.search(text) is not None and not (banned and banned.lower() in text.lower())
    return expected.lower() in text.lower()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Session A under one or all history strategies")
    parser.add_argument("--strategy", choices=STRATEGIES)
    args = parser.parse_args()
    turns = load_turns()
    probes = load_probes()
    chosen = (args.strategy,) if args.strategy else STRATEGIES
    for strategy in chosen:
        transcript = run_strategy(strategy, turns, probes)
        passed = sum(1 for probe in transcript["probes"] if probe["passed"])
        print(f"{strategy}: {len(transcript['turns'])} turns, probes {passed}/{len(transcript['probes'])}")


if __name__ == "__main__":
    main()
