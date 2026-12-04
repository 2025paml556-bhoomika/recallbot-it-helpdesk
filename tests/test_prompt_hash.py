"""T5.20: the log carries a hash of the system prompt.

No test here calls Ollama. requests.post is stubbed and the log is a
temporary file, so the real logs/calls.jsonl does not change.
"""

from __future__ import annotations

import hashlib
import json

import pytest

import src.agent as agent
import src.llm as llm
import src.logger as logger


class _FakeResponse:
    status_code = 200
    text = ""
    reason = "OK"

    def json(self):
        return {
            "message": {"content": "Hello."},
            "prompt_eval_count": 7,
            "eval_count": 3,
        }


@pytest.fixture
def temp_log(tmp_path, monkeypatch):
    path = tmp_path / "calls.jsonl"
    monkeypatch.setattr(logger, "LOG_PATH", path)
    monkeypatch.setattr(llm.requests, "post", lambda *args, **kwargs: _FakeResponse())
    return path


def _lines(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_prompt_hash_is_sha256_of_the_text():
    expected = hashlib.sha256("You are a helpdesk bot.".encode("utf-8")).hexdigest()
    assert llm.prompt_hash("You are a helpdesk bot.") == expected


@pytest.mark.parametrize("empty", [None, ""])
def test_no_system_prompt_gives_no_hash(empty):
    assert llm.prompt_hash(empty) is None


def test_a_chat_line_carries_the_hash(temp_log):
    llm.chat("Say hello", system="Be brief.")
    record = _lines(temp_log)[-1]
    assert record["system_sha256"] == hashlib.sha256(b"Be brief.").hexdigest()


def test_a_chat_line_with_no_system_prompt_logs_null(temp_log):
    llm.chat("Say hello")
    record = _lines(temp_log)[-1]
    assert "system_sha256" in record
    assert record["system_sha256"] is None


def test_editing_the_skill_file_changes_the_logged_hash(temp_log, tmp_path, monkeypatch):
    skill = tmp_path / "system_prompt_test.md"
    skill.write_text("You are a helpdesk bot.\n", encoding="utf-8")
    monkeypatch.setattr(agent, "SYSTEM_PROMPT_PATH", skill)

    llm.chat("Say hello", system=agent.reply_system(booking=False))
    skill.write_text("You are a helpdesk bot. Be brief.\n", encoding="utf-8")
    llm.chat("Say hello", system=agent.reply_system(booking=False))
    llm.chat("Say hello", system=agent.reply_system(booking=False))

    first, second, third = (row["system_sha256"] for row in _lines(temp_log))
    assert first != second
    # The same text gives the same hash.
    assert second == third


def test_a_booking_reply_has_a_different_hash_from_a_plain_reply(temp_log):
    llm.chat("Say hello", system=agent.reply_system(booking=False))
    llm.chat("Say hello", system=agent.reply_system(booking=True))
    plain, booking = (row["system_sha256"] for row in _lines(temp_log))
    assert plain != booking


def test_the_hash_matches_the_v2_file_on_disk(temp_log):
    text = agent.reply_system(booking=False)
    llm.chat("Say hello", system=text)
    record = _lines(temp_log)[-1]
    assert record["system_sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert text == agent.load_skill(agent.SYSTEM_PROMPT_PATH)
