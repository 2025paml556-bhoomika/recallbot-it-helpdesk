"""A question about another person is not answered from the asker's own facts.

Turn 34 of the scripted conversation: U2 (Arjun) asks "Which office is
Meera Iyer based at?". The fact store holds only U2's own office. The bot
must say "I don't know." and must not read U2's office back as Meera's.

No test here calls Ollama. understand() and chat() are stubbed.
"""

from __future__ import annotations

import pytest

from src.agent import ACTION_NONE, ACTION_TOOL, FALLBACK, Session
from src.memory import Memory
from tests.test_agent import _fake_embed, _scripted

OTHER = "Which office is Meera Iyer based at?"
OWN = "Which office am I based at?"


def _session(monkeypatch, tmp_path) -> Session:
    monkeypatch.setattr(
        "src.agent.understand",
        _scripted(
            {
                "I work from the Bengaluru office.": {
                    "intent": "provide_info",
                    "slots": {"location": "Bengaluru office"},
                },
                OTHER: {"intent": "recall", "target": "fact"},
                OWN: {"intent": "recall", "target": "fact"},
            }
        ),
    )
    monkeypatch.setattr("src.semantic_memory.embed", _fake_embed)
    monkeypatch.setattr("src.episodic_memory.embed", _fake_embed)
    session = Session("U2", "B", memory=Memory("U2", "B", root=tmp_path))
    session.ingest("I work from the Bengaluru office.")
    return session


def test_a_question_about_another_person_gets_the_fallback(monkeypatch, tmp_path):
    session = _session(monkeypatch, tmp_path)

    def fail_chat(*args, **kwargs):
        raise AssertionError("a miss must not call the chat model")

    monkeypatch.setattr("src.agent.chat", fail_chat)
    session.ingest(OTHER)
    decision = session.decide(OTHER)
    assert decision["action"] == ACTION_NONE
    assert session.reply(OTHER, decision) == FALLBACK


def test_a_question_about_oneself_still_reads_the_own_fact(monkeypatch, tmp_path):
    session = _session(monkeypatch, tmp_path)
    session.ingest(OWN)
    decision = session.decide(OWN)
    assert decision["action"] == ACTION_TOOL
    assert decision["name"] == "recall_fact"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Which office is Meera Iyer based at?", True),
        ("Where does she sit?", True),
        ("Which office am I based at?", False),
        ("Where do I sit?", False),
        ("What is my manager called?", False),
        ("Which laptop do I use?", False),
    ],
)
def test_asks_about_other_reads_the_person(tmp_path, text, expected):
    session = Session("U2", "B", memory=Memory("U2", "B", root=tmp_path))
    assert session._asks_about_other(text) is expected
