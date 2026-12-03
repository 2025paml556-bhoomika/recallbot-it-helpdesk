"""Gaps 11, 13 and 14: the model window, the process ID and the run ID.

None of these tests call Ollama. A fake response stands in for the model.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import src.llm as llm
import src.logger as logger
from src.config import CONTEXT_WINDOW, ROOT


class _FakeResponse:
    status_code = 200
    reason = "OK"
    text = "{}"

    def json(self):
        return {
            "message": {"content": "Hello."},
            "prompt_eval_count": 12,
            "eval_count": 3,
        }


def test_every_chat_call_sends_the_variant_window(tmp_path, monkeypatch):
    """Gap 14: num_ctx is 4,096 on the request, not the Ollama default."""
    monkeypatch.setattr(logger, "LOG_PATH", tmp_path / "calls.jsonl")
    seen = {}

    def fake_post(url, json=None, timeout=None):
        seen["payload"] = json
        return _FakeResponse()

    monkeypatch.setattr(llm.requests, "post", fake_post)
    llm.chat("Say hello", temperature=0.7, top_p=0.9)

    options = seen["payload"]["options"]
    assert options["num_ctx"] == CONTEXT_WINDOW == 4096
    assert options["temperature"] == 0.7
    assert options["top_p"] == 0.9


def test_every_log_line_carries_the_process_id(tmp_path, monkeypatch):
    """Gap 13: the pid shows that Session A and Session B are separate processes."""
    path = tmp_path / "calls.jsonl"
    monkeypatch.setattr(logger, "LOG_PATH", path)

    written = logger.log_call("chat", model="m", input_tokens=1, output_tokens=1, start=0.0)

    assert written["pid"] == os.getpid()
    assert json.loads(path.read_text(encoding="utf-8"))["pid"] == os.getpid()


def test_a_pid_in_extra_cannot_replace_the_real_one(tmp_path, monkeypatch):
    monkeypatch.setattr(logger, "LOG_PATH", tmp_path / "calls.jsonl")
    written = logger.log_call(
        "chat", model="m", input_tokens=1, output_tokens=1, start=0.0, extra={"pid": 1}
    )
    assert written["pid"] == os.getpid()


def _run_id_in_new_process(env_value: str | None) -> str:
    env = {key: value for key, value in os.environ.items() if key != "RECALLBOT_RUN_ID"}
    if env_value is not None:
        env["RECALLBOT_RUN_ID"] = env_value
    done = subprocess.run(
        [sys.executable, "-c", "from src.config import RUN_ID; print(RUN_ID)"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
        check=True,
    )
    return done.stdout.strip()


def test_run_id_comes_from_the_environment_when_set():
    """Gap 11: a reported run sets one id, so Session A and Session B share it."""
    assert _run_id_in_new_process("run-2026-11-26") == "run-2026-11-26"


def test_run_id_is_never_the_old_fixed_value():
    """Gap 11: a process with no id must not reuse r01."""
    value = _run_id_in_new_process(None)
    assert value.startswith("dev-")
    assert value != "r01"
