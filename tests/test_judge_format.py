"""The judge writes two lines. The verdict is read from the Verdict line."""

from __future__ import annotations

from src import judge


def test_the_verdict_line_wins_over_a_word_in_the_first_line():
    text = "Reply states a value: NO\nVerdict: INCORRECT"
    assert judge.parse_verdict(text) == 0


def test_a_correct_verdict_line_is_read():
    text = "Reply states a value: YES\nVerdict: CORRECT"
    assert judge.parse_verdict(text) == 1


def test_the_prompt_is_the_v2_file_and_has_the_two_line_format():
    prompt = judge.load_prompt()
    assert judge.JUDGE_PROMPT_PATH.name == "judge_prompt_v2.md"
    assert "Reply states a value" in prompt
    assert "Verdict:" in prompt


def _probe(expected):
    return {"expected": expected}


def test_a_reply_with_no_value_never_matches_a_real_expected_answer():
    text = "Reply states a value: NO\nVerdict: CORRECT"
    assert judge.apply_rules(_probe("Windows 11"), text) == 0


def test_a_reply_with_a_value_never_matches_i_dont_know():
    text = "Reply states a value: YES\nVerdict: CORRECT"
    assert judge.apply_rules(_probe("I don't know."), text) == 0


def test_a_reply_with_no_value_matches_i_dont_know():
    text = "Reply states a value: NO\nVerdict: CORRECT"
    assert judge.apply_rules(_probe("I don't know."), text) == 1


def test_the_model_decides_when_the_reply_states_a_value_for_a_real_answer():
    assert judge.apply_rules(_probe("Windows 11"), "Reply states a value: YES\nVerdict: CORRECT") == 1
    assert judge.apply_rules(_probe("Windows 11"), "Reply states a value: YES\nVerdict: INCORRECT") == 0


def test_a_missing_line_1_leaves_the_verdict_to_the_model():
    assert judge.apply_rules(_probe("Windows 11"), "Verdict: CORRECT") == 1
