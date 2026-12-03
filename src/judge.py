"""LLM judge for one probe reply.

The judge reads the question, the expected answer and the bot reply. It
returns 1 (correct) or 0 (incorrect). Every call is logged as call_type
"judge", under the run id and config of the run being judged, so the
judge's tokens can be recounted from logs/calls.jsonl.

The judge uses the same chat model as the bot, because the brief fixes one
model. A judge that shares the bot's model can share its blind spots. This
is why a sample of verdicts is checked by hand (src.judge_check).

The prompt is read from skills/judge_prompt_v2.md on each call.
"""

from __future__ import annotations

import re

from src.config import ROOT
from src.llm import chat

JUDGE_PROMPT_PATH = ROOT / "skills" / "judge_prompt_v2.md"

# INCORRECT comes first, so it is not read as CORRECT inside the longer word.
_VERDICT_LINE = re.compile(r"verdict\s*:\s*(INCORRECT|CORRECT)\b", re.IGNORECASE)
_VERDICT = re.compile(r"\b(INCORRECT|CORRECT)\b", re.IGNORECASE)
_VALUE_LINE = re.compile(r"reply states a value\s*:\s*(YES|NO)\b", re.IGNORECASE)

# The expected text of a probe whose right answer is "not known".
UNKNOWN_ANSWER = "I don't know."


def load_prompt() -> str:
    return JUDGE_PROMPT_PATH.read_text(encoding="utf-8").strip()


def parse_verdict(text: str) -> int:
    """1 for CORRECT, 0 for INCORRECT. Any other text is an error.

    A reply with no verdict word must not become a silent 0 or 1.
    """
    found = _VERDICT_LINE.search(text or "") or _VERDICT.search(text or "")
    if found is None:
        raise ValueError(f"The judge gave no verdict: {text!r}")
    return 0 if found.group(1).upper() == "INCORRECT" else 1


def build_input(probe: dict, reply: str) -> str:
    """The user message for one judgement."""
    lines = [
        f"Question: {probe['question']}",
        f"Expected answer: {probe['expected']}",
    ]
    if probe.get("must_not_contain"):
        lines.append(f"Must not contain: {probe['must_not_contain']}")
    if probe.get("not_expected"):
        lines.append(f"Old value: {probe['not_expected']}")
    if probe.get("session_slots"):
        held = ", ".join(f"{key}={value}" for key, value in probe["session_slots"].items())
        lines.append(f"Dialogue state after the reply: {held}")
    lines.append(f"Bot reply: {reply}")
    return "\n".join(lines)


def states_value(text: str) -> bool | None:
    """The answer on line 1 ("Reply states a value"). None when the line is missing."""
    found = _VALUE_LINE.search(text or "")
    if found is None:
        return None
    return found.group(1).upper() == "YES"


def apply_rules(probe: dict, text: str) -> int:
    """The verdict of the judge, with the two clear line 1 rules kept in code.

    The model reads line 1 well but sometimes breaks the rule on line 2. For
    example, it can write NO and then CORRECT for a real expected answer.
    A reply that gives no value never matches a real expected answer.
    A reply that gives a value never matches "I don't know."
    """
    verdict = parse_verdict(text)
    stated = states_value(text)
    if stated is None:
        return verdict
    expects_unknown = str(probe.get("expected") or "").strip() == UNKNOWN_ANSWER
    if expects_unknown and stated:
        return 0
    if not expects_unknown and not stated:
        return 0
    return verdict


def judge_probe(probe: dict, reply: str, *, config: str, run_id: str) -> int:
    """Judge one reply. The call is logged under the judged run and config."""
    said = chat(
        build_input(probe, reply),
        system=load_prompt(),
        temperature=0.0,
        call_type="judge",
        config=config,
        user=probe.get("user"),
        session=probe.get("session"),
        run_id=run_id,
    )
    return apply_rules(probe, str(said))
