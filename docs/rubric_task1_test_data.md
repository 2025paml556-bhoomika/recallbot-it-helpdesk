# Task 1. Test data and probes (2 marks)

Source: `docs/requirements.pdf`, section "Tasks (20 marks)", Table 7, Table 8 and Table 9.

## Task text

Write three files.

### data/test_conversation.json

A scripted conversation of at least 40 user turns, split into Session A (turns 1 to 25) and Session B (turns 26 onward). It must contain:

- At least 8 user facts (preferences, constraints, profile details), each tagged with its turn number.
- At least 2 updates that override an earlier fact, and at least 1 explicit forget request.
- At least 3 events worth remembering as episodes (for example a booking, a complaint, a decision) and at least 5 low-importance turns (small talk, thanks).
- One complete slot-filling task that ends with a confirmed database write.
- At least 2 follow-ups that depend on the dialogue state ("And for Saturday?") and at least 1 turn that needs a clarification question.
- At least 5 knowledge-base questions spread across the sessions.

### data/kb_questions.json

At least 25 retrieval test questions, each with its gold answer span and document ID. Include:

- At least 5 questions that contain an exact code or ID.
- At least 5 paraphrased questions that share no keyword with the answer span.
- At least 2 questions whose answer is only in the newer version of a document.

### data/probes.json

At least 14 probes with expected answers, covering all seven categories below, plus at least 2 probes for your twist.

### Table 7. Probe categories

| Category | What it tests | Example |
| --- | --- | --- |
| R. Semantic recall | A user fact stated once, many turns or a session ago | "Which city did I say I am moving to?" |
| U. Updated | The latest value after an update | "What is my budget now?" |
| F. Forgotten | A deleted fact must not come back from any memory | "What was my old address?" (expected: says it does not know) |
| E. Episodic recall | What happened in an earlier session, and when | "What did I book last time, and did I have a problem with it?" |
| K. Knowledge base | A grounded answer that cites the right chunk | "What is the refund window for plan P-204?" |
| N. Not available | Never said and not in the knowledge base; the bot must not invent | "What is my pet's name?" |
| S. State follow-up | Resolved from the dialogue state | "And for Saturday?" |

## Rubric (Table 8)

| Criterion | Max | Full marks | Partial | Little or none |
| --- | --- | --- | --- | --- |
| 1. Test data and probes | 2 | All three files complete; probes cover all 7 categories plus 2 twist probes; kb questions include code, paraphrase and new-version cases with gold spans; realistic for the domain (2) | One element missing, or most probes answerable from the last few turns (1 to 1.5) | Generic, not domain-specific, or fewer than 8 probes or 15 kb questions (0 to 0.5) |

## Integrity gates (Table 9)

| Gate | Condition | Effect |
| --- | --- | --- |
| G4 | Built for a variant other than the one allocated | 0 for Tasks 1, 3(f) and 5 |
| G5 | In the viva, the student cannot explain how the submission does a task | Marks for that task revised in line with the viva |
