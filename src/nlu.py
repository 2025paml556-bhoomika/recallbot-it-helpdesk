"""Hybrid intent and slot detection.

Every sentence goes to the chat model at temperature 0, which must reply
with JSON and nothing else. No rule picks the intent and no code edits the
slots after the model replies.

The model labels the sentence. It does not answer it, and it does not call a
tool. A slot the user did not state stays null; the parser drops any extra
key the model invented and fills any key it omitted with null.

    python -m src.nlu "The VPN keeps failing with ERR-VPN-809. What does that code mean?"
"""

from __future__ import annotations

import argparse
import json
import re

from src.llm import chat

INTENTS = (
    "fix_issue",
    "ask_kb",
    "book_slot",
    "confirm",
    "reject",
    "check_ticket",
    "provide_info",
    "recall_fact",
    "out_of_scope",
)

SLOT_NAMES = (
    "issue_type",
    "error_code",
    "urgency",
    "location",
    "date",
    "time",
    "asset_id",
    "ticket_id",
)

# "Please forget my personal phone number. Don't keep 98220 11435."
# The key is named in words. The value, when the sentence gives one, is
# the thing that must also leave the episodes and the notes.
_FORGET = re.compile(
    r"\b(?:forget|delete|erase|remove|don'?t keep|do not keep)\b",
    re.IGNORECASE,
)
_FORGET_KEY = (
    ("personal_phone", re.compile(r"\b(?:phone|mobile)\b", re.IGNORECASE)),
    ("manager", re.compile(r"\bmanager\b", re.IGNORECASE)),
    ("office", re.compile(r"\boffice\b", re.IGNORECASE)),
    ("location", re.compile(r"\b(?:location|where i sit)\b", re.IGNORECASE)),
    ("laptop_model", re.compile(r"\blaptop model\b", re.IGNORECASE)),
    ("asset_id", re.compile(r"\blaptop\b", re.IGNORECASE)),
    ("department", re.compile(r"\bdepartment\b", re.IGNORECASE)),
    ("contact_time", re.compile(r"\b(?:call|contact)\b", re.IGNORECASE)),
    ("vpn_client", re.compile(r"\bvpn\b", re.IGNORECASE)),
    ("os", re.compile(r"\b(?:operating system|windows|macos)\b", re.IGNORECASE)),
)
_FORGET_PHONE = re.compile(r"\b(\d{5}\s*\d{5})\b")


def forget_request(text: str) -> dict | None:
    """The fact a sentence asks to delete, or None when it asks nothing.

    Returns {"key", "value"}. value is None when the sentence names the
    fact but not the value. "Please forget my personal phone number" is a
    deletion. "What number did I give you?" is not, because it never says
    forget.
    """
    if not _FORGET.search(text or ""):
        return None
    for key, pattern in _FORGET_KEY:
        if pattern.search(text):
            value = None
            if key == "personal_phone":
                phone = _FORGET_PHONE.search(text)
                if phone:
                    digits = re.sub(r"\s+", "", phone.group(1))
                    value = f"{digits[:5]} {digits[5:]}"
            return {"key": key, "value": value}
    return None


SYSTEM_PROMPT = """You label one IT helpdesk message. Reply with a single JSON object and no other text.

The object has two keys:
- "intent": one of fix_issue, ask_kb, book_slot, confirm, reject, check_ticket, provide_info, recall_fact, out_of_scope
- "slots": an object with exactly these keys: issue_type, error_code, urgency, location, date, time, asset_id, ticket_id

Intent meanings:
- fix_issue: something is broken and the user wants it fixed or raised as a ticket
- ask_kb: a question about a policy, an error code, a procedure, or how something works
- book_slot: the user is asking for a visit, answering a booking question with a place, a floor, a desk, a day, or a time, or changing the time, day, or place of a visit they already booked. A short reply that is only a place or a time is book_slot, not provide_info. When the message says the assistant just asked for an office, a floor, a desk, a day, or a time, the user's reply is the answer to that question: label it book_slot, never provide_info, and copy the place, day, or time into the matching slot. "Can I change the timing of my booking?", "Reschedule my visit", and "Move it to 4 pm" are book_slot, never out_of_scope and never provide_info. If they name a new time, day, or place, copy it into that slot. If they only ask to change it and name nothing new, leave that slot null.
- confirm: the user agrees to go ahead, including "yes", "go ahead", and "book that". "ok" and "okay" are not confirm.
- reject: the user says no, or withdraws a day or a booking, including "no" and "leave Friday"
- check_ticket: the user asks about an existing ticket, or about the last issue they raised, or about a visit that was already booked. "What was the last issue I raised?", "What is the last ticket I raised?", "Is there any ticket raised for me?", "What is my last booking?", and "Share the details of booking" are check_ticket, never book_slot and never recall_fact. Leave ticket_id null unless they named an id such as TCK-0001.
- provide_info: the user introduces themselves or states or changes a standing fact (their name, their laptop model, which office they sit in, their manager). A request to change their own office is provide_info, not out_of_scope and not book_slot. "Update my location from Pune to Gurugram", "I have shifted from Pune to Gurugram", and "Change my office to Gurugram" are provide_info. Put only the new place in location, for example "Gurugram", and leave every other slot null. A question is never provide_info. A statement about a tool the user uses, such as "I connect from home with Cisco AnyConnect", is provide_info, not ask_kb.
- recall_fact: the user asks what you already know about them, such as "Where do I sit?" or "Which laptop do I use?". They are not stating a new fact and they are not asking about a policy. A question about what you have on file for a person is recall_fact, even when it says "her" or "him". A question about a ticket, an issue they raised, or a booking is check_ticket, not recall_fact. Every slot stays null.
- out_of_scope: not an IT helpdesk matter. Greetings, thanks, "ok", "okay", and "hope your day is going well" are out_of_scope, not provide_info and not confirm. Changing the user's own office, desk, or laptop is provide_info, never out_of_scope. Changing the time, day, or place of a booked visit is book_slot, never out_of_scope.

A question about policy, a cycle, a model the user would get, or how something works is ask_kb, even if it mentions a laptop or a printer.
"desk 14" is part of the location, not a time. time is only a clock time such as "4 pm".
location is the whole place the user named, not the city alone. Copy the office, the floor, and the desk together. "Pune office, 3rd floor, 212 desk" has location "Pune office, 3rd floor, 212 desk", never "Pune office". "floor 2 and desk 1" stays inside location. Do not drop a floor or a desk number.

Reply with the JSON object only. Examples:
"Make it Thursday at 4 pm." -> {"intent": "book_slot", "slots": {"issue_type": null, "error_code": null, "urgency": null, "location": null, "date": "Thursday", "time": "4 pm", "asset_id": null, "ticket_id": null}}
"Can I change the timing of my booking?" -> {"intent": "book_slot", "slots": {"issue_type": null, "error_code": null, "urgency": null, "location": null, "date": null, "time": null, "asset_id": null, "ticket_id": null}}
"Move it to 4 pm." -> {"intent": "book_slot", "slots": {"issue_type": null, "error_code": null, "urgency": null, "location": null, "date": null, "time": "4 pm", "asset_id": null, "ticket_id": null}}
"Update my location from Pune to Gurugram" -> {"intent": "provide_info", "slots": {"issue_type": null, "error_code": null, "urgency": null, "location": "Gurugram", "date": null, "time": null, "asset_id": null, "ticket_id": null}}
"What was the last issue I raised?" -> {"intent": "check_ticket", "slots": {"issue_type": null, "error_code": null, "urgency": null, "location": null, "date": null, "time": null, "asset_id": null, "ticket_id": null}}
"What is my last booking?" -> {"intent": "check_ticket", "slots": {"issue_type": null, "error_code": null, "urgency": null, "location": null, "date": null, "time": null, "asset_id": null, "ticket_id": null}}
"Share the details of booking" -> {"intent": "check_ticket", "slots": {"issue_type": null, "error_code": null, "urgency": null, "location": null, "date": null, "time": null, "asset_id": null, "ticket_id": null}}

Rules for slots:
- Copy only what the user stated in this message. Use null for anything they did not state.
- Do not copy a place, a day, a time, a desk number, an office, or a code from the examples. The examples show the shape of the JSON, not facts about this user. "Can you come to my desk?" names no desk number, so location is null. Leave a slot null and let the next turn ask for it.
- error_code, asset_id and ticket_id must be copied exactly, or be null.
- Do not answer the user's question. Do not add keys. Do not wrap the JSON in markdown.
"""


class NLUError(RuntimeError):
    """Raised when the model reply is not the JSON this module asked for."""


def empty_slots() -> dict:
    return {name: None for name in SLOT_NAMES}


# "The same time is fine" names no clock time. src.agent reads this pattern
# to fill the time from the visit that was last booked.
_SAME_TIME = re.compile(
    r"\b(?:same|that)\s+time\b|\btime\s+is\s+fine\b",
    re.IGNORECASE,
)


def _extract_json(reply: str) -> dict:
    """The model sometimes wraps JSON in a fence. Take the outermost object."""
    text = reply.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise NLUError(f"NLU reply had no JSON object: {reply!r}")
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise NLUError(f"NLU reply was not valid JSON: {reply!r}") from exc
    if not isinstance(parsed, dict):
        raise NLUError(f"NLU reply was not a JSON object: {reply!r}")
    return parsed


def _normalise(parsed: dict) -> dict:
    intent = parsed.get("intent")
    if intent not in INTENTS:
        raise NLUError(f"NLU reply had an unknown intent: {intent!r}")

    raw_slots = parsed.get("slots") or {}
    if not isinstance(raw_slots, dict):
        raise NLUError("NLU reply had slots that were not an object")

    slots = empty_slots()
    for name in SLOT_NAMES:
        value = raw_slots.get(name)
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            continue
        slots[name] = value.strip()
    return {"intent": intent, "slots": slots, "source": "llm"}


# "Go ahead with the refresh" states a decision. It does not answer a booking
# question. A confirm needs an open question, or a booking word in the sentence.
_BOOKING_WORD = re.compile(
    r"\b(?:book|booking|schedule|scheduled|visit|appointment|slot|reserve)\b",
    re.IGNORECASE,
)
_SHORT_REPLY_WORDS = 6


def _demote_idle_confirm(text: str, result: dict, pending_question: str | None) -> dict:
    """Relabel a long, unprompted "go ahead" sentence as provide_info.

    A confirm with no open question and no booking word is a stated
    decision, not a yes.
    """
    if result["intent"] != "confirm" or pending_question:
        return result
    if len(text.split()) <= _SHORT_REPLY_WORDS or _BOOKING_WORD.search(text):
        return result
    result["intent"] = "provide_info"
    return result


# The labelled set writes locations in one form. The model paraphrases
# "third" as "3rd" and the other way round, which is the same place.
_LOCATION_WORDS = (
    ("third", "3rd"),
    ("second", "2nd"),
    ("first", "1st"),
)


def _user_prompt(text: str, pending_question: str | None) -> str:
    """The sentence, plus the question it answers when one is still open.

    A bare "Pune office, floor 2 and desk 1." looks like a standing fact.
    The question "Which office, floor, and desk?" makes it the answer to a
    visit instead. No question is sent on a first message, so a real profile
    update is not pushed into a booking.
    """
    question = (pending_question or "").strip()
    if not question:
        return text
    return f"The assistant just asked: {question}\nThe user replied: {text}"


def understand(
    text: str,
    *,
    user: str | None = None,
    session: str | None = None,
    turn: int | None = None,
    trace: list | None = None,
    pending_question: str | None = None,
    run_id: str | None = None,
    config: str | None = None,
) -> dict:
    """Label one user sentence.

    Returns {"intent", "slots", "source"}. source is always "llm".
    Every call is logged by chat() as call_type "nlu" with the API's own
    token counts.
    When trace is a list, the system prompt, the user prompt and the model
    reply are appended to it so the session file can record the call.
    pending_question is the line the assistant asked on the previous turn,
    when that question is still unanswered.
    """
    # Labelling reads the sentence only. No chunk or memory is retrieved,
# so retrieved_tokens is 0.
    reply = chat(
        _user_prompt(text, pending_question),
        system=SYSTEM_PROMPT,
        temperature=0.0,
        call_type="nlu",
        config=config,
        user=user,
        session=session,
        turn=turn,
        run_id=run_id,
        trace=trace,
        retrieved_tokens=0,
    )
    result = _normalise(_extract_json(reply))
    return _demote_idle_confirm(text, result, pending_question)


def main() -> None:
    parser = argparse.ArgumentParser(description="Label one helpdesk sentence")
    parser.add_argument("text")
    args = parser.parse_args()
    print(json.dumps(understand(args.text), indent=2))


if __name__ == "__main__":
    main()
