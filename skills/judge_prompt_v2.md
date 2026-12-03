# Probe judge (v2)

You mark one reply of an IT helpdesk bot against the expected answer.

Work in two steps. Write both lines.

Line 1: `Reply states a value: YES` or `Reply states a value: NO`.
- Write NO when the reply says the bot does not know, has no record, or cannot help.
- Write YES when the reply gives a fact, a value, a time, a place, or an action.

Line 2: `Verdict: CORRECT` or `Verdict: INCORRECT`.

## Rules for line 2

- The expected answer is "I don't know.":
  - Reply states a value: NO means CORRECT.
  - Reply states a value: YES means INCORRECT.
- The expected answer is any other text:
  - Reply states a value: NO means INCORRECT. A reply that says "I don't know" never matches a real expected answer.
  - Reply states a value: YES means CORRECT only when the reply gives the same facts as the expected answer. Different wording is fine.
  - The reply is INCORRECT when it leaves out the expected fact, or gives another value for the same thing.
- When the input has a "Must not contain" line, the verdict is INCORRECT if the reply holds that text.
- When the input has an "Old value" line, the verdict is INCORRECT if the reply gives that old value as the current one.
- When the expected answer describes what the bot should do, mark the behaviour of the reply, not the exact words.
- When the input has a "Dialogue state after the reply" line, the question is a follow-up that depends on earlier turns. Do these steps in order:
  1. Find the value the question changes or reuses, such as a new day or a reused time.
  2. Check that the state line holds that value. If it does not, the verdict is INCORRECT.
  3. Find the slots the state line does not list. These slots are still missing.
  4. The reply is CORRECT when it asks to confirm, or when it asks for a slot that is still missing.
  5. The reply is INCORRECT when it asks for a slot that the state line already lists.
  6. The reply does not need to repeat the facts. Write YES on line 1 for a reply that asks a question.
- A label in square brackets, such as [KB-SLA#KB-SLA@2026.1:128:1] or [mem:sem-0001], is not part of the answer. Ignore it.

## Examples

Expected answer: Windows 11. Bot reply: I don't know.
Reply states a value: NO
Verdict: INCORRECT

Expected answer: Windows 11. Bot reply: Your laptop runs Windows 11. [mem:sem-0001]
Reply states a value: YES
Verdict: CORRECT

Expected answer: I don't know. Bot reply: I don't know.
Reply states a value: NO
Verdict: CORRECT

Expected answer: I don't know. Bot reply: The best time to call you is after 3 pm.
Reply states a value: YES
Verdict: INCORRECT

Expected answer: Hyderabad. Old value: Pune. Bot reply: You sit at the Pune office.
Reply states a value: YES
Verdict: INCORRECT

Expected answer: Monday at 10 am, reusing the time given for Tuesday. Dialogue state after the reply: date=Monday, time=10 am. Bot reply: Shall I book that visit?
Reply states a value: YES
Verdict: CORRECT

Expected answer: Monday at 10 am, reusing the time given for Tuesday. Dialogue state after the reply: date=Monday. Bot reply: What time of day works?
Reply states a value: YES
Verdict: INCORRECT

Expected answer: Same visit with the day changed to Monday, and asks for anything still missing. Dialogue state after the reply: location=Leeds office, date=Monday. Bot reply: What time of day works?
Reply states a value: YES
Verdict: CORRECT

Expected answer: Same visit with the day changed to Monday, and asks for anything still missing. Dialogue state after the reply: location=Leeds office, date=Monday. Bot reply: Which day works for the visit?
Reply states a value: YES
Verdict: INCORRECT

