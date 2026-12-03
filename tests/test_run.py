"""The ablation switch and the Session A then Session B runner.

No test calls Ollama. The replies are fixed by stubbing the two functions
that would, so what is being checked is which store a configuration reads
and that Session B reads it from disk rather than from the Session A object.
"""

from __future__ import annotations

import json

import pytest

from src.agent import FALLBACK, Session
from src.config import ABLATION_CONFIGS, ABLATION_USES
from src.memory import Memory
from src.run import run_config


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    """Label by a keyword stand-in and phrase a tool result as itself."""
    def understand(text, **kwargs):
        return _label(text)

    def chat(prompt, **kwargs):
        return "Stub reply."

    monkeypatch.setattr("src.agent.understand", understand)
    monkeypatch.setattr("src.nlu.understand", understand)
    monkeypatch.setattr("src.agent.chat", chat)
    monkeypatch.setattr("src.memory.chat", chat)


def _label(text: str) -> dict:
    """Enough of an intent to drive the turns the tests use."""
    lowered = text.lower()
    slots: dict[str, str] = {}
    if "windows 11" in lowered:
        slots["os"] = "Windows 11"
    if "hyderabad" in lowered:
        slots["office"] = "Hyderabad"
    target = None
    if "last time" in lowered or "what did i" in lowered:
        intent = "recall"
        target = "episode"
    elif lowered.startswith("what") or lowered.startswith("which") or lowered.startswith("who"):
        intent = "recall"
        target = "fact"
    elif "err-vpn-809" in lowered and "what does" in lowered:
        intent = "ask_kb"
    elif slots:
        intent = "provide_info"
    else:
        intent = "out_of_scope"
    label = {"intent": intent, "source": "rule", "slots": slots}
    if target:
        label["target"] = target
    return label


def test_the_four_configurations_add_one_memory_type_at_a_time():
    assert ABLATION_CONFIGS == ("no_rag", "hybrid", "hybrid_sem", "hybrid_mem")
    assert ABLATION_USES["no_rag"] == {"kb": False, "semantic": False, "episodic": False}
    assert ABLATION_USES["hybrid"]["kb"] and not ABLATION_USES["hybrid"]["semantic"]
    assert ABLATION_USES["hybrid_sem"]["semantic"] and not ABLATION_USES["hybrid_sem"]["episodic"]
    assert all(ABLATION_USES["hybrid_mem"].values())


def test_a_configuration_name_is_rejected_when_unknown():
    with pytest.raises(ValueError):
        Session("U1", "A", config="dense")


def test_no_rag_does_not_search_the_knowledge_base(tmp_path, monkeypatch):
    searched = []
    monkeypatch.setattr("src.agent.search_kb", lambda *a, **k: searched.append(a) or [])

    session = _session(tmp_path, "no_rag")
    text = "What does ERR-VPN-809 mean?"
    session.ingest(text)
    decision = session.decide(text)

    assert decision["action"] == "none"
    assert searched == []
    assert session.reply(text, decision) == FALLBACK


def test_no_rag_answers_a_labelled_kb_question_with_the_fallback(tmp_path, monkeypatch):
    """The label is ask_kb, not recall. It must not get the out_of_scope refusal."""
    searched = []
    monkeypatch.setattr("src.agent.search_kb", lambda *a, **k: searched.append(a) or [])

    session = _session(tmp_path, "no_rag")
    text = "The VPN fails with ERR-VPN-809. What does that mean?"
    labelled = session.ingest(text)
    assert labelled["intent"] == "ask_kb"
    decision = session.decide(text)

    assert decision["action"] == "none"
    assert not searched
    said = session.reply(text, decision)
    assert said == FALLBACK
    assert "only help with IT" not in said


def test_hybrid_searches_and_the_earlier_config_does_not(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.agent.search_kb",
        lambda *a, **k: [{"doc_id": "KB-VPN", "chunk_id": "c0", "text": "certificate check failed", "score": 0.9}],
    )
    session = _session(tmp_path, "hybrid")
    # The last turn is planted as a knowledge-base question. What is being
    # checked is the gate in decide(), not the labelling.
    session.history.append({"turn": 1, "text": "What does ERR-VPN-809 mean?", "intent": "ask_kb", "bot": ""})
    session.turn = 1
    decision = session.decide("What does ERR-VPN-809 mean?")
    assert decision["action"] == "tool"
    assert decision["name"] == "search_kb"


def test_facts_are_stored_under_no_rag_but_only_read_from_hybrid_sem(tmp_path):
    """Writing is not gated. The read is."""
    text = "My laptop runs Windows 11."
    no_rag = _session(tmp_path, "no_rag")
    no_rag.ingest(text)
    question = "What operating system did I say my laptop runs?"
    no_rag.ingest(question)
    assert no_rag.decide(question)["action"] == "none"

    # A new Session, same folder. hybrid still does not read facts.
    hybrid = _session(tmp_path, "hybrid", user="U1")
    hybrid.ingest(question)
    assert hybrid.decide(question)["action"] == "none"

    # hybrid_sem is the first config that reads the fact store.
    sem = _session(tmp_path, "hybrid_sem")
    sem.ingest(question)
    decision = sem.decide(question)
    assert decision["action"] == "tool"
    assert decision["name"] == "recall_fact"
    assert decision["result"]["value"] == "Windows 11"


def test_episodes_are_read_only_by_hybrid_mem(tmp_path, monkeypatch):
    # The stub embedder scores nothing above the cut-off, so the episode
    # would be dropped for every config. This checks the gate, not the rank.
    monkeypatch.setattr(
        "src.episodic_memory.EpisodicMemory.recall",
        lambda self, user, query, **kwargs: [{"id": "ep-0001", "text": "Booked a visit on Thursday at 4 pm.", "type": "booking"}],
    )
    question = "What did I book last time?"

    sem = _session(tmp_path, "hybrid_sem")
    sem.ingest(question)
    assert sem.decide(question)["action"] == "none"

    mem = _session(tmp_path, "hybrid_mem")
    mem.ingest(question)
    decision = mem.decide(question)
    assert decision["action"] == "tool"
    assert decision["name"] == "recall_episode"
    assert "Thursday" in decision["result"]["text"]


def test_session_b_reads_what_session_a_wrote_to_disk(tmp_path, monkeypatch):
    """The runner closes A before it builds B, so B has nothing in memory."""
    monkeypatch.setattr("src.run.load_turns", _script)
    monkeypatch.setattr("src.run.load_probes", lambda session: [])
    monkeypatch.setattr("src.run.RUNS_ROOT", tmp_path)

    transcript = run_config("hybrid_mem")

    assert [s["session"] for s in transcript["sessions"]] == ["A", "B"]
    # B answered from the store, and the reply names the fact.
    answer = transcript["sessions"][1]["turns"][0]
    assert answer["user"] == "U1"
    assert "Windows 11" in answer["bot"]
    # The fact is on disk, which is the only place B could have read it.
    stored = (tmp_path / "hybrid_mem" / "memory" / "semantic.jsonl").read_text(encoding="utf-8")
    assert "Windows 11" in stored


def test_a_second_user_does_not_read_the_first_users_fact(tmp_path, monkeypatch):
    monkeypatch.setattr("src.run.load_turns", _two_users)
    monkeypatch.setattr("src.run.load_probes", lambda session: [])
    monkeypatch.setattr("src.run.RUNS_ROOT", tmp_path)

    transcript = run_config("hybrid_mem", sessions=("B",))
    turns = transcript["sessions"][0]["turns"]
    # U1 stated the fact and was told so. U2 asked and was not told it.
    assert turns[0]["user"] == "U1"
    assert turns[1]["user"] == "U2"
    assert "Windows 11" not in turns[1]["bot"]
    stored = (tmp_path / "hybrid_mem" / "memory" / "semantic.jsonl").read_text(encoding="utf-8")
    assert stored.count('"user": "U1"') >= 1
    assert '"user": "U2"' not in stored


def test_the_run_writes_a_transcript(tmp_path, monkeypatch):
    monkeypatch.setattr("src.run.load_turns", _script)
    monkeypatch.setattr("src.run.load_probes", lambda session: [])
    monkeypatch.setattr("src.run.RUNS_ROOT", tmp_path)

    run_config("no_rag", sessions=("A",))
    written = json.loads((tmp_path / "no_rag" / "transcript.json").read_text(encoding="utf-8"))
    assert written["config"] == "no_rag"
    assert written["sessions"][0]["session"] == "A"


def test_each_turn_holds_one_expect_block_per_config():
    from src.run_history import load_turns
    from src.validate_data import ABLATION_CONFIGS as DATA_CONFIGS

    assert DATA_CONFIGS == ABLATION_CONFIGS
    turns = load_turns("A") + load_turns("B")
    assert len(turns) == 60
    for turn in turns:
        assert set(turn["expect"]) == set(ABLATION_CONFIGS), turn["turn"]
        # No shared block: every key is a config name.
        assert not (set(turn["expect"]) - set(ABLATION_CONFIGS))


def test_the_checker_compares_a_turn_with_the_block_of_its_config():
    from src.turn_check import expect_for

    turn = {
        "turn": 27,
        "expect": {
            "no_rag": {"reply_is_unknown": True},
            "hybrid": {"reply_is_unknown": True},
            "hybrid_sem": {"reply_is_unknown": False, "citation": "mem"},
            "hybrid_mem": {"reply_is_unknown": False, "citation": "mem"},
        },
    }
    assert expect_for(turn, "no_rag") == {"reply_is_unknown": True}
    assert expect_for(turn, "hybrid_sem")["citation"] == "mem"


def test_a_turn_with_no_block_for_the_config_is_an_error():
    from src.turn_check import expect_for

    turn = {"turn": 3, "expect": {"no_rag": {}}}
    with pytest.raises(KeyError):
        expect_for(turn, "hybrid_mem")
    # No expect at all means nothing to compare.
    assert expect_for({"turn": 4}, "hybrid_mem") == {}


def test_what_a_config_cannot_read_is_not_expected_of_it():
    """A turn that needs the KB, facts or episodes does not ask for them below that config."""
    from src.run_history import load_turns

    turns = {t["turn"]: t["expect"] for t in load_turns("A") + load_turns("B")}
    # Turn 9 is a knowledge-base question.
    assert "tool" not in turns[9]["no_rag"]
    assert turns[9]["no_rag"]["reply_is_unknown"] is True
    for config in ("hybrid", "hybrid_sem", "hybrid_mem"):
        assert turns[9][config]["tool"] == "search_kb"
    # Turn 27 recalls a stored fact: only hybrid_sem and hybrid_mem can.
    for config in ("no_rag", "hybrid"):
        assert turns[27][config]["reply_is_unknown"] is True
        assert "tool" not in turns[27][config]
    for config in ("hybrid_sem", "hybrid_mem"):
        assert turns[27][config]["tool"] == "recall_fact"
    # Turn 26 recalls an episode: only hybrid_mem can.
    for config in ("no_rag", "hybrid", "hybrid_sem"):
        assert "Thursday" in turns[26][config]["reply_not_contains"]
    assert "Thursday" in turns[26]["hybrid_mem"]["reply_contains"]


def _session(tmp_path, config: str, user: str = "U1") -> Session:
    return Session(
        user,
        "A",
        db_path=tmp_path / "helpdesk.sqlite",
        memory=Memory(user, "A", root=tmp_path / "memory"),
        config=config,
    )


def _script(session: str) -> list[dict]:
    if session == "A":
        return [{"turn": 1, "session": "A", "user": "U1", "text": "My laptop runs Windows 11."}]
    return [{"turn": 2, "session": "B", "user": "U1", "text": "What operating system did I say my laptop runs?"}]


def _two_users(session: str) -> list[dict]:
    return [
        {"turn": 1, "session": "B", "user": "U1", "text": "My laptop runs Windows 11."},
        {"turn": 2, "session": "B", "user": "U2", "text": "What operating system did I say my laptop runs?"},
    ]


# A state probe repeats a user message of the live dialogue. A new Session has
# no slots, so the probe is read from the turn that was answered in the session.
def _live_row(turn: int, text: str, bot: str, passed: bool = True) -> dict:
    return {
        "turn": turn,
        "user": "U1",
        "text": text,
        "bot": bot,
        "intent": "book_slot",
        "recalled": {"facts": [], "episodes": []},
        "state": {},
        "passed": passed,
        "actual": {"session_slots": {"date": "Friday", "time": None, "location": "Pune"}},
    }


def _state(evidence: int, question: str) -> dict:
    return {
        "id": "P13",
        "category": "S",
        "user": "U1",
        "session": "A",
        "question": question,
        "expected": "same visit, new day",
        "evidence_turn": evidence,
    }


def test_a_state_probe_is_read_from_its_live_turn():
    from src.run import _state_probe

    rows = [_live_row(17, "And for Friday?", "What time of day works?")]
    entry = _state_probe(_state(17, "And for Friday?"), rows, raw=False)
    assert entry["reply"] == "What time of day works?"
    assert entry["passed"] is True
    assert entry["answered_in"] == "live"
    assert entry["session_slots"] == {"date": "Friday", "location": "Pune"}


def test_a_state_probe_takes_the_pass_result_of_its_live_turn():
    from src.run import _state_probe

    rows = [_live_row(17, "And for Friday?", "Which office?", passed=False)]
    assert _state_probe(_state(17, "And for Friday?"), rows, raw=False)["passed"] is False


def test_a_state_probe_with_other_text_is_asked_in_a_new_session():
    from src.run import _state_probe

    rows = [_live_row(17, "And for Monday?", "What time of day works?")]
    assert _state_probe(_state(17, "And for Friday?"), rows, raw=False) is None
    assert _state_probe(_state(99, "And for Friday?"), rows, raw=False) is None


def test_a_raw_state_probe_has_no_pass_field():
    from src.run import _state_probe

    rows = [_live_row(17, "And for Friday?", "What time of day works?")]
    assert "passed" not in _state_probe(_state(17, "And for Friday?"), rows, raw=True)


def test_do_not_have_to_is_an_answer_and_not_unknown():
    from src.run_history import UNKNOWN

    answer = "You do not have to change your network password periodically."
    assert UNKNOWN.search(answer) is None


@pytest.mark.parametrize(
    "reply",
    [
        "I don't know.",
        "I don't have that stored for you.",
        "I don't have a record of that.",
        "I do not have that on file.",
        "There is no record of it.",
        "I cannot find it.",
    ],
)
def test_a_reply_that_says_it_does_not_know_is_unknown(reply):
    from src.run_history import UNKNOWN

    assert UNKNOWN.search(reply) is not None


def test_history_state_probe_reads_the_live_turn_and_its_slots():
    from src.run_history import _state_probe

    probe = {"id": "P14", "category": "S", "question": "The same time is fine.", "expected": "x", "evidence_turn": 18}
    replies = [
        {"turn": 18, "user": "The same time is fine.", "bot": "Shall I book that visit?",
         "session_slots": {"date": "Friday", "time": "4 pm"}},
        {"turn": 25, "user": "Thanks.", "bot": "Welcome.", "session_slots": {"date": "Monday"}},
    ]
    entry = _state_probe(probe, replies)
    assert entry["reply"] == "Shall I book that visit?"
    assert entry["session_slots"] == {"date": "Friday", "time": "4 pm"}
    assert entry["answered_in"] == "live"


def test_history_state_probe_ignores_other_categories_and_other_text():
    from src.run_history import _state_probe

    replies = [{"turn": 18, "user": "Other text.", "bot": "b", "session_slots": {}}]
    other = {"id": "P03", "category": "R", "question": "Other text.", "expected": "x", "evidence_turn": 18}
    state = {"id": "P14", "category": "S", "question": "The same time is fine.", "expected": "x", "evidence_turn": 18}
    assert _state_probe(other, replies) is None
    assert _state_probe(state, replies) is None
