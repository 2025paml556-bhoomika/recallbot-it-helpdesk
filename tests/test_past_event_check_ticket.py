"""A "what did I book" question reads the newest visit.

Turn 26 of the scripted conversation: "Hi, it's Meera again. What did I book
last time, and what was it for?" names no ticket id and no booking word. The
model labels it check_ticket. It must not be answered with "Which ticket
should I look up?". The episode cosine for this sentence is 0.29, below the
0.30 cut-off, so the visit table is the source.

No test here calls Ollama. understand() and chat() are stubbed.
"""

from __future__ import annotations

from src.agent import ACTION_ASK, ACTION_TOOL, Session
from src.config import ABLATION_USES
from src.memory import Memory
from tests.test_agent import _fake_embed, _scripted

PAST = "Hi, it's Meera again. What did I book last time, and what was it for?"


def _session(monkeypatch, tmp_path, config="hybrid_mem") -> Session:
    monkeypatch.setattr(
        "src.agent.understand",
        _scripted({PAST: {"intent": "check_ticket"}}),
    )
    monkeypatch.setattr("src.semantic_memory.embed", _fake_embed)
    monkeypatch.setattr("src.episodic_memory.embed", _fake_embed)
    return Session(
        "U1",
        "B",
        config=config,
        db_path=tmp_path / "helpdesk.sqlite",
        memory=Memory("U1", "B", root=tmp_path),
    )


def test_a_what_did_i_book_question_reads_the_newest_visit(monkeypatch, tmp_path):
    assert ABLATION_USES["hybrid_mem"]["episodic"]
    session = _session(monkeypatch, tmp_path)
    session.ingest(PAST)
    decision = session.decide(PAST)
    assert decision["action"] != ACTION_ASK
    assert decision["action"] == ACTION_TOOL
    assert decision["name"] == "get_booking"


def test_without_episodic_memory_the_question_is_not_a_visit_lookup(monkeypatch, tmp_path):
    session = _session(monkeypatch, tmp_path, config="hybrid_sem")
    session.ingest(PAST)
    assert session._asks_past_booking(PAST) is False
