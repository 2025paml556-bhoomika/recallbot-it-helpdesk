"""Task 4(b): trace three failed hybrid_mem probes to a stage.

The three probes are P07, P08 and P10. The phrase check marks all three as
failed in the stored r73 run. Each one is replayed on a COPY of the stored
hybrid_mem state, so results/runs/hybrid_mem is never changed.

For each probe the trace keeps the evidence the rubric asks for:

    ranked list     every episode of the user with cosine, age, importance
                    and score (P07, P08), or the KB hits with scores (P10)
    prompt excerpt  the memory, tool result and retrieved blocks of the
                    prompt that the model received, and the token table
    state           the NLU label and the dialogue-state fields of the turn

    RECALLBOT_RUN_ID=r86 uv run python -m src.error_trace --label before
    RECALLBOT_RUN_ID=r86 uv run python -m src.error_trace --label after

"before" runs the stored state with the code as it was at r73. "after" runs
the same questions with the fixes. For P08 the write turn is played again on
the copy, because the fix is at the write stage. Model calls are logged under
the run id err-<label>-<RUN_ID>. Output: results/error_trace.<label>.json.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from src.agent import Session, _jsonable
from src.config import MEMORY_RELEVANCE, ROOT, RUN_ID
from src.embedder import embed
from src.episodic_memory import _age_hours, _cosine, score
from src.context_builder import _render_episodes
from src.judge import judge_probe
from src.memory import Memory
from src.run_history import _passed
from src.run_probes import _hits

SOURCE = ROOT / "results" / "runs" / "hybrid_mem"
CONFIG = "hybrid_mem"
USER = "U1"
SESSION = "B"
PROBES = ("P07", "P08", "P10")

# The sentence of turn 24 that the P08 fix is about.
DECISION_TEXT = "Given that, I'd like to go ahead with the refresh rather than another repair."

_FIRST_PERSON = re.compile(r"\b(?:I|I'd|I'll|I'm|my|me)\b")


def _probes() -> dict[str, dict]:
    path = ROOT / "data" / "probes.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["probes"]
    return {row["id"]: row for row in rows}


def _new_session(user: str, name: str, memory_root: Path, db_path: Path, run_id: str) -> Session:
    session = Session(
        user,
        name,
        db_path=db_path,
        memory=Memory(user, name, root=memory_root),
        strategy="trim",
        config=CONFIG,
    )
    session.run_id = run_id
    return session


def ranked_episodes(memory_root: Path, user: str, question: str, run_id: str) -> list[dict]:
    """Every episode of this user, scored like EpisodicMemory.recall, with no cut-off.

    recall() drops an episode whose cosine is under MEMORY_RELEVANCE. This list
    keeps them and marks them, so the trace shows why one was not returned.
    """
    rows = []
    path = memory_root / "episodic.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    mine = [row for row in rows if row["user"] == user and not row.get("redacted")]
    query = embed([question], config=CONFIG, user=user, session=SESSION, turn=1, run_id=run_id)[0]
    now = datetime.now(timezone.utc)
    out = []
    for row in mine:
        cosine = _cosine(query, row["embedding"])
        age = _age_hours(row["ts"], now)
        out.append(
            {
                "id": row["id"],
                "type": row["type"],
                "importance": row["importance"],
                "cosine": round(cosine, 4),
                "age_hours": round(age, 2),
                "score": round(score(age, row["importance"], cosine), 4),
                "returned": cosine >= MEMORY_RELEVANCE,
                "text": row["text"][:110],
            }
        )
    out.sort(key=lambda item: item["score"], reverse=True)
    return out


def _state(session: Session, labelled: dict) -> dict:
    return {
        "intent": labelled.get("intent"),
        "target": session.history[-1].get("target") if session.history else None,
        "slots": {key: value for key, value in session.slots.items() if value},
        "pending_booking": session.pending_booking,
        "awaiting_confirmation": session.awaiting_confirmation,
        "last_booked": session.last_booked,
    }


def _prompt_excerpt(session: Session) -> dict:
    """The blocks of the prompt that was sent, and what each part cost."""
    built = session.context
    if built is None:
        return {"model_called": False}
    return {
        "model_called": True,
        "prompt": built.prompt,
        "table": built.table(),
        "total_tokens": built.total,
    }


def _reply_input(decision: dict, said: str) -> dict:
    """What a no-model reply is made from, for a probe that has no prompt."""
    result = decision.get("result")
    block = ""
    if decision.get("name") == "recall_episode" and isinstance(result, dict):
        block = "\n".join(_render_episodes([result]))
    return {
        "tool": decision.get("name"),
        "memory_block_a_prompt_would_hold": block,
        "returned_text": said,
    }


def _chat_calls(session: Session) -> int:
    return sum(1 for call in session.calls if call.get("call_type") == "chat")


def trace_probe(probe_id: str, memory_root: Path, db_path: Path, run_id: str) -> dict:
    probe = _probes()[probe_id]
    question = probe["question"]
    entry: dict = {"probe": probe_id, "category": probe["category"], "question": question, "expected": probe["expected"]}

    if probe_id in ("P07", "P08"):
        entry["ranked_episodes"] = ranked_episodes(memory_root, USER, question, run_id)

    session = _new_session(USER, SESSION, memory_root, db_path, run_id)
    labelled = session.ingest(question)
    decision = session.decide(question)
    said = session.reply(question, decision)

    entry["reply"] = said
    entry["state"] = _state(session, labelled)
    entry["decision"] = {"action": decision.get("action"), "tool": decision.get("name")}
    entry["tool_result"] = _jsonable(decision.get("result")) if probe_id != "P10" else None
    entry["prompt"] = _prompt_excerpt(session)
    entry["chat_calls_for_answer"] = _chat_calls(session)
    # A reply with no model call has no prompt. The text it is built from is
    # the evidence instead: the memory block a prompt would carry, and the
    # string the reply code returns.
    entry["reply_input"] = None if entry["prompt"]["model_called"] else _reply_input(decision, said)
    entry["phrase_check"] = bool(_passed(probe, said))
    entry["judge"] = int(judge_probe(probe, said, config=CONFIG, run_id=f"judge-{run_id}"))

    if probe_id == "P10":
        entry["ranked_chunks"] = [
            {
                "chunk_id": hit.get("chunk_id"),
                "score": hit.get("score"),
                "dense_score": hit.get("dense_score"),
                "mode": hit.get("mode"),
                "holds_answer": "within 15 minutes" in (hit.get("text") or ""),
            }
            for hit in (decision.get("result") or [])
            if isinstance(hit, dict)
        ]
        prompt = entry["prompt"].get("prompt", "")
        first = entry["ranked_chunks"][0]["chunk_id"] if entry["ranked_chunks"] else ""
        table = {row["part"]: row["tokens"] for row in entry["prompt"].get("table", []) if row["location"] == "prompt"}
        entry["checks"] = {
            "first_chunk_copies_in_prompt": prompt.count(first) if first else 0,
            "tool_result_tokens": table.get("tool_result", 0),
            "retrieved_knowledge_tokens": table.get("retrieved_knowledge", 0),
            "prompt_total_tokens": entry["prompt"].get("total_tokens"),
            "reply_has_15_minutes": "15 minutes" in said,
            "reply_cites_chunk": bool(first) and first in said,
            "cited_chunk_holds_answer": bool(
                entry["ranked_chunks"] and entry["ranked_chunks"][0]["holds_answer"]
            ),
            "answer_chunk_rank": next(
                (i for i, row in enumerate(entry["ranked_chunks"], 1) if row["holds_answer"]), None
            ),
        }
    elif probe_id == "P07":
        wanted = ("Thursday", "4 pm", "Pune", "desk 14", "ERR-VPN-809")
        entry["checks"] = {
            "key_facts_missing": [fact for fact in wanted if fact.lower() not in said.lower()],
            "model_called_for_answer": entry["chat_calls_for_answer"] > 0,
            "words_not_in_tool_result": _extra_words(said, entry["tool_result"]),
        }
    else:
        stored = [row for row in entry["ranked_episodes"] if row["id"] == _top_id(entry)]
        text = stored[0]["text"] if stored else ""
        entry["checks"] = {
            "top_episode": _top_id(entry),
            "top_episode_text": text,
            "top_episode_first_person": bool(_FIRST_PERSON.search(text)),
            "reply_has_refresh_rather": "refresh rather than another repair" in said,
            "reply_starts_with_discourse_marker": "Given that" in said,
        }
    return entry


def _top_id(entry: dict) -> str | None:
    ranked = entry.get("ranked_episodes") or []
    returned = [row for row in ranked if row["returned"]]
    return returned[0]["id"] if returned else None


def _extra_words(said: str, tool_result) -> list[str]:
    """Content words in the reply that the tool result does not hold.

    This is how P07 shows the model added text. Short function words are ignored.
    """
    source = json.dumps(tool_result, ensure_ascii=False).lower()
    skip = {"you", "your", "the", "a", "an", "at", "on", "for", "was", "is", "and", "booked", "visit", "it", "to", "of"}
    words = re.findall(r"[a-z0-9-]+", said.lower())
    return sorted({w for w in words if w not in skip and w not in source and len(w) > 2})


def replay_decision_write(memory_root: Path, db_path: Path, run_id: str) -> dict:
    """Play the turn-24 decision sentence again on the copy, after the old episode is gone.

    The old episode is removed first, so the copy holds exactly one decision
    episode, the one the current write code produces.
    """
    memory = Memory(USER, "A", root=memory_root)
    removed = memory.episodic.forget(USER, "refresh rather than")
    session = _new_session(USER, "A", memory_root, db_path, run_id)
    labelled = session.ingest(DECISION_TEXT)
    decision = session.decide(DECISION_TEXT)
    said = session.reply(DECISION_TEXT, decision)
    return {
        "old_episodes_removed": removed,
        "intent": labelled.get("intent"),
        "decision_noted": session.decision_noted,
        "reply": said,
    }


def run(label: str) -> dict:
    run_id = f"err-{label}-{RUN_ID}"
    result: dict = {"label": label, "run_id": run_id, "config": CONFIG, "source": str(SOURCE.relative_to(ROOT)), "probes": []}
    with tempfile.TemporaryDirectory() as tmp:
        memory_root = Path(tmp) / "memory"
        db_path = Path(tmp) / "helpdesk.sqlite"
        shutil.copytree(SOURCE / "memory", memory_root)
        shutil.copy(SOURCE / "helpdesk.sqlite", db_path)
        if label == "after":
            result["write_replay"] = replay_decision_write(memory_root, db_path, run_id)
        for probe_id in PROBES:
            result["probes"].append(trace_probe(probe_id, memory_root, db_path, run_id))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Trace P07, P08 and P10 on a copy of the stored hybrid_mem state")
    parser.add_argument("--label", choices=("before", "after"), required=True)
    args = parser.parse_args()
    result = run(args.label)
    out = ROOT / "results" / f"error_trace.{args.label}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for entry in result["probes"]:
        print(f"{entry['probe']} reply: {entry['reply']}")
        print(f"    phrase_check={entry['phrase_check']} judge={entry['judge']}")
        print(f"    checks: {json.dumps(entry['checks'], ensure_ascii=False)}")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

