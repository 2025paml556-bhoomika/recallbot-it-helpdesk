"""NLU checks: rules fire without a model call, the LLM path returns JSON.

The live tests talk to the local Ollama model and are marked `live`.
The accuracy figure over all 20+ labels is `python -m src.eval_nlu`, which
is too slow to run on every pytest invocation.
"""

from __future__ import annotations

import json

import pytest

from src.config import LOG_PATH
from src.eval_nlu import load_labels, slots_match
from src.nlu import INTENTS, SLOT_NAMES, NLUError, understand


def _log_len() -> int:
    if not LOG_PATH.exists():
        return 0
    return len(LOG_PATH.read_text(encoding="utf-8").splitlines())


def test_labelled_file_has_20_plus_messages_covering_every_intent():
    labels = load_labels()
    assert len(labels) >= 20
    seen = {item["intent"] for item in labels}
    assert seen == set(INTENTS)
    for item in labels:
        assert item["text"].strip()
        assert set(item["slots"]) <= set(SLOT_NAMES)


def test_a_bare_yes_goes_to_the_model(monkeypatch):
    """No rule labels a short reply. Every sentence is a model call."""
    seen = []

    def fake_chat(prompt, **kwargs):
        seen.append(prompt)
        return '{"intent": "confirm", "slots": {}}'

    monkeypatch.setattr("src.nlu.chat", fake_chat)
    result = understand("yes")
    assert result["intent"] == "confirm"
    assert result["source"] == "llm"
    assert seen == ["yes"]


def test_slots_match_ignores_slots_the_label_does_not_mention():
    expected = {"error_code": "ERR-VPN-809"}
    assert slots_match({"error_code": "ERR-VPN-809", "issue_type": "VPN"}, expected)
    assert not slots_match({"error_code": "ERR-VPN-104"}, expected)
    assert not slots_match({}, expected)


def test_understand_rejects_an_unknown_intent(monkeypatch):
    monkeypatch.setattr("src.nlu.chat", lambda *args, **kwargs: '{"intent": "chat", "slots": {}}')
    with pytest.raises(NLUError, match="unknown intent"):
        understand("What does ERR-VPN-809 mean?")


def test_understand_rejects_a_reply_that_is_not_json(monkeypatch):
    monkeypatch.setattr("src.nlu.chat", lambda *args, **kwargs: "I think this is a VPN question.")
    with pytest.raises(NLUError):
        understand("What does ERR-VPN-809 mean?")


def test_a_code_the_model_leaves_null_stays_null(monkeypatch):
    """No code copies the error code from the text. The slot is the model's."""
    payload = json.dumps({"intent": "ask_kb", "slots": {"error_code": None}})
    monkeypatch.setattr("src.nlu.chat", lambda *args, **kwargs: payload)
    result = understand("What does ERR-VPN-809 mean?")
    assert result["intent"] == "ask_kb"
    assert result["slots"]["error_code"] is None
    assert set(result["slots"]) == set(SLOT_NAMES)


@pytest.mark.live
def test_live_vpn_question_is_ask_kb_with_the_code():
    result = understand(
        "The VPN keeps failing with ERR-VPN-809. What does that code mean?",
        user="U1",
        turn=9,
    )
    assert result["intent"] == "ask_kb"
    assert result["source"] == "llm"
    assert result["slots"]["error_code"] == "ERR-VPN-809"
    assert result["slots"]["date"] is None
    assert result["slots"]["time"] is None


@pytest.mark.live
def test_live_same_sentence_twice_gives_the_same_intent():
    text = "How long does a guest Wi-Fi pass last?"
    first = understand(text)
    second = understand(text)
    assert first["intent"] == second["intent"] == "ask_kb"
    assert first["slots"] == second["slots"]

def test_a_pending_question_is_sent_with_the_reply(monkeypatch):
    seen = {}

    def fake_chat(prompt, **kwargs):
        seen["prompt"] = prompt
        return '{"intent": "book_slot", "slots": {"location": "Pune office, floor 2, desk 1"}}'

    monkeypatch.setattr("src.nlu.chat", fake_chat)
    result = understand(
        "Pune office, floor 2 and desk 1.",
        pending_question="Which office, floor, and desk should the engineer come to?",
    )
    assert result["intent"] == "book_slot"
    assert result["slots"]["location"] == "Pune office, floor 2, desk 1"
    assert seen["prompt"] == (
        "The assistant just asked: Which office, floor, and desk should the engineer come to?\n"
        "The user replied: Pune office, floor 2 and desk 1."
    )


def test_no_pending_question_sends_the_sentence_alone(monkeypatch):
    seen = {}

    def fake_chat(prompt, **kwargs):
        seen["prompt"] = prompt
        return '{"intent": "provide_info", "slots": {"location": "Pune office"}}'

    monkeypatch.setattr("src.nlu.chat", fake_chat)
    understand("I sit at the Pune office.")
    assert seen["prompt"] == "I sit at the Pune office."


def test_the_model_label_is_kept_for_a_reschedule(monkeypatch):
    """No code turns out_of_scope into book_slot."""
    payload = json.dumps({"intent": "out_of_scope", "slots": {}})
    monkeypatch.setattr("src.nlu.chat", lambda *args, **kwargs: payload)
    result = understand("Can I change the timing of my booking?")
    assert result["intent"] == "out_of_scope"


def test_the_model_label_is_kept_for_an_office_move(monkeypatch):
    """No code reads the new office out of the sentence."""
    payload = json.dumps({"intent": "out_of_scope", "slots": {}})
    monkeypatch.setattr("src.nlu.chat", lambda *args, **kwargs: payload)
    result = understand("Update my location from Pune to Gurugram")
    assert result["intent"] == "out_of_scope"
    assert result["slots"]["location"] is None


def test_a_recall_keeps_the_target_the_model_named(monkeypatch):
    """No code turns one target into another."""
    for target in ("fact", "ticket", "booking", "episode"):
        payload = json.dumps({"intent": "recall", "target": target, "slots": {}})
        monkeypatch.setattr("src.nlu.chat", lambda *args, payload=payload, **kwargs: payload)
        result = understand("Whats the last issue I raised?")
        assert result["intent"] == "recall"
        assert result["target"] == target


def test_a_recall_without_a_known_target_is_refused(monkeypatch):
    for payload in (
        json.dumps({"intent": "recall", "slots": {}}),
        json.dumps({"intent": "recall", "target": "weather", "slots": {}}),
    ):
        monkeypatch.setattr("src.nlu.chat", lambda *args, payload=payload, **kwargs: payload)
        with pytest.raises(NLUError):
            understand("Where do I sit?")


def test_only_a_recall_carries_a_target(monkeypatch):
    payload = json.dumps({"intent": "provide_info", "target": "fact", "slots": {}})
    monkeypatch.setattr("src.nlu.chat", lambda *args, **kwargs: payload)
    assert "target" not in understand("I sit in Pune.")


def test_the_old_recall_intents_are_gone():
    assert "check_ticket" not in INTENTS
    assert "recall_fact" not in INTENTS
    assert "recall" in INTENTS


def test_the_model_label_and_slots_are_kept_for_booking_details(monkeypatch):
    """No code turns book_slot into check_ticket or clears the slots."""
    payload = json.dumps({
        "intent": "book_slot",
        "slots": {"location": None, "date": "tuesday", "time": None},
    })
    monkeypatch.setattr("src.nlu.chat", lambda *args, **kwargs: payload)
    result = understand("Share the details of booking")
    assert result["intent"] == "book_slot"
    assert result["slots"]["date"] == "tuesday"


def test_changing_the_timing_is_not_treated_as_a_details_request(monkeypatch):
    payload = json.dumps({"intent": "book_slot", "slots": {}})
    monkeypatch.setattr("src.nlu.chat", lambda *args, **kwargs: payload)
    result = understand("change the timing of my last booking")
    assert result["intent"] == "book_slot"


def test_the_slot_rules_forbid_copying_an_example(monkeypatch):
    seen = {}

    def fake_chat(prompt, **kwargs):
        seen["system"] = kwargs.get("system")
        return '{"intent": "book_slot", "slots": {}}'

    monkeypatch.setattr("src.nlu.chat", fake_chat)
    understand("Can you come to my desk?")
    assert "Do not copy a place" in seen["system"]
    assert "Can you come to my desk?" in seen["system"]
    assert "location is null" in seen["system"]



def test_a_place_answer_is_the_model_slot_as_it_stands(monkeypatch):
    """No code restores the floor and the desk. The model slot is kept."""
    payload = json.dumps({
        "intent": "book_slot",
        "slots": {"location": "Pune office"},
    })
    monkeypatch.setattr("src.nlu.chat", lambda *args, **kwargs: payload)
    result = understand(
        "Pune office , 3rd floor, 212 desk",
        pending_question="Which office, floor, and desk should the engineer come to?",
    )
    assert result["intent"] == "book_slot"
    assert result["slots"]["location"] == "Pune office"


def test_a_place_rule_does_not_rewrite_a_standing_office(monkeypatch):
    payload = json.dumps({
        "intent": "provide_info",
        "slots": {"location": "Pune office"},
    })
    monkeypatch.setattr("src.nlu.chat", lambda *args, **kwargs: payload)
    result = understand("I sit at the Pune office.")
    assert result["intent"] == "provide_info"
    assert result["slots"]["location"] == "Pune office"


def test_a_day_answer_is_not_stored_as_the_place(monkeypatch):
    payload = json.dumps({"intent": "book_slot", "slots": {"date": "Monday"}})
    monkeypatch.setattr("src.nlu.chat", lambda *args, **kwargs: payload)
    result = understand(
        "Monday",
        pending_question="Which office, floor, and desk should the engineer come to?",
    )
    assert result["slots"]["location"] is None
    assert result["slots"]["date"] == "Monday"


def test_the_same_time_goes_to_the_model_with_or_without_a_question(monkeypatch):
    """No rule labels "same time". The model is called in both cases."""
    seen = []

    def fake(prompt, **kwargs):
        seen.append(prompt)
        return '{"intent": "confirm", "slots": {}}'

    monkeypatch.setattr("src.nlu.chat", fake)
    open_question = understand(
        "The same time is fine.",
        pending_question="What time of day works?",
    )
    assert open_question["intent"] == "confirm"
    assert open_question["source"] == "llm"

    alone = understand("The same time is fine.")
    assert alone["source"] == "llm"
    assert len(seen) == 2


def test_a_long_go_ahead_keeps_the_model_label(monkeypatch):
    """No code demotes confirm to provide_info. The model label is kept."""
    monkeypatch.setattr(
        "src.nlu.chat",
        lambda *args, **kwargs: '{"intent": "confirm", "slots": {}}',
    )
    result = understand(
        "Given that, I'd like to go ahead with the refresh rather than another repair."
    )
    assert result["intent"] == "confirm"
    assert result["source"] == "llm"
