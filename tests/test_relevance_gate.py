"""The relevance gate for knowledge base hits (turn 60, the cafeteria question)."""

from __future__ import annotations

from src.agent import FALLBACK, Session
from src.memory import Memory
from src.nlu import SLOT_NAMES
from src.search_kb import RELEVANCE_THRESHOLD, search_hybrid


def _hybrid_hit(dense_score: float) -> dict:
    return {
        "rank": 1,
        "score": 0.031,
        "mode": "hybrid",
        "dense_score": dense_score,
        "chunk_id": "KB-ACCEPTABLE-USE@2026.1:128:2",
        "doc_id": "KB-ACCEPTABLE-USE",
        "text": "Use company devices for work.",
    }


def _session(tmp_path) -> Session:
    return Session("U1", "B", memory=Memory("U1", "B", root=tmp_path))


def test_a_hybrid_hit_with_a_low_cosine_is_dropped(tmp_path):
    session = _session(tmp_path)
    assert session._kept_hits([_hybrid_hit(RELEVANCE_THRESHOLD - 0.05)]) == []


def test_a_hybrid_hit_with_a_high_cosine_is_kept(tmp_path):
    session = _session(tmp_path)
    hit = _hybrid_hit(RELEVANCE_THRESHOLD + 0.2)
    assert session._kept_hits([hit]) == [hit]


def test_one_relevant_hybrid_hit_keeps_the_whole_set(tmp_path):
    """A chunk found only by BM25 has cosine 0. A strong hit beside it saves both."""
    session = _session(tmp_path)
    strong = _hybrid_hit(0.7)
    bm25_only = _hybrid_hit(0.0)
    assert session._kept_hits([strong, bm25_only]) == [strong, bm25_only]


def test_a_hybrid_hit_without_a_cosine_is_not_judged(tmp_path):
    session = _session(tmp_path)
    hit = {"doc_id": "vpn.md", "text": "x", "mode": "hybrid", "score": 1.0}
    assert session._kept_hits([hit]) == [hit]


def test_the_cafeteria_question_gets_the_fallback_reply(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "src.agent.search_kb", lambda *args, **kwargs: [_hybrid_hit(0.25)]
    )

    def never(prompt, **kwargs):
        raise AssertionError("the model must not run when no passage is relevant")

    monkeypatch.setattr("src.agent.chat", never)
    monkeypatch.setattr(
        "src.agent.understand",
        lambda *args, **kwargs: {
            "intent": "ask_kb",
            "slots": {name: None for name in SLOT_NAMES},
            "source": "llm",
        },
    )
    session = _session(tmp_path)
    text = "What are the opening hours of the staff cafeteria?"
    session.ingest(text)
    said = session.reply(text, session.decide(text))
    assert said == FALLBACK


def test_hybrid_hits_carry_the_dense_cosine():
    hits = search_hybrid("What does ERR-VPN-809 mean?", top_k=3, size=128)
    assert hits
    assert all("dense_score" in hit for hit in hits)
    assert max(hit["dense_score"] for hit in hits) >= RELEVANCE_THRESHOLD


def test_the_cafeteria_question_has_no_relevant_cosine():
    hits = search_hybrid(
        "What are the opening hours of the staff cafeteria?", top_k=5, size=128
    )
    assert max(hit["dense_score"] for hit in hits) < RELEVANCE_THRESHOLD
