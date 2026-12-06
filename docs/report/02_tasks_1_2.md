## 3. Tasks 1 to 5

### Task 1. Test data and probes

`uv run python -m src.validate_data` gives PASS for all files.

| File | Content |
|---|---|
| `data/kb/` | 18 files, 16 `doc_id` values, 4,418 words, 27 codes or IDs besides the 16 document ids (for example `ERR-VPN-809`, `SLA-P1`, `LAP-T14G5`). `KB-PASSWORD` and `KB-LAPTOP` each have a 2025.1 (superseded) and a 2026.1 (active) version. |
| `data/test_conversation.json` | 60 turns. Session A is turns 1 to 25. Session B is turns 26 to 60. U1 has 40 turns. U2 has 20 turns. 14 facts. Updates on turns 20, 21 and 39. Forget request on turn 22. Slot filling on turns 10 to 16. State follow-ups on turns 17 and 18. Clarification on turn 58. 8 KB questions. |
| `data/kb_questions.json` | 27 questions. 11 contain a code (Q01 to Q09, Q22, Q23), which is 40.7%. 6 are paraphrases (Q10 to Q15). 4 need the newer version (Q08, Q10, Q16, Q17). |
| `data/probes.json` | 18 probes. R 5, U 2, F 1, E 2, K 2, N 2, S 2. Twist probes P15 and P16. Session A has P03, P09, P13, P14, P17, P18. P17 and P18 ask for facts from turns 5 and 4. |
| `data/surprise_probes.json` | S1 to S5, adapted in 4(c). |

### Task 2. Pipeline and short-term memory

**2(a) Pipeline, prompts, procedural memory.**

- **NLU** is the chat model with a JSON-output prompt, at temperature 0 (`nlu.understand`). No rule picks the intent. Run `rep-r76` has 28 NLU lines for 28 labelled utterances (`data/nlu_labelled.json`). Result: 25 of 28 correct (0.893). Intent alone: 0.929. Misses: N04 "The Pune office." and N05 "Third floor, desk 14." (expected `book_slot`, got `provide_info`), and N16 (intent right, slots wrong). Seven utterances (N07, N18, N21, N22, N25, N26, N28) also appear in the prompt as examples, when end punctuation is ignored. On the other 21, the result is 18 of 21 (0.857). Use 0.857 as the fair figure.
- **State tracker fields.** `Session.slots` holds 8 slots: `issue_type`, `error_code`, `urgency`, `location`, `date`, `time`, `asset_id`, `ticket_id`. The flags are `pending_booking`, `awaiting_confirmation`, `pending_ticket`, `reschedule_slot_id` and `last_booked`. `Session._merge` copies a new slot value in and keeps the old ones. `reject` clears the unfinished booking.
- **Procedural memory.** `skills/system_prompt_v3.md` and `skills/book_slot_steps_v1.md` are read at run time by `agent.load_skill`. The booking steps join the prompt only during a booking. `llm.chat` writes `system_sha256` on each chat line. The v3 plain prompt hash starts `674eada9b5` and ends `de5c`. The v3 booking hash starts `3e71859795` and ends `551d`. Runs r73 and r74 used v2. Its plain hash starts `011001add2` and ends `35d9`, and its booking hash starts `3e2bea6586` and ends `99a1`. Lines of r73 do not have the hash, because r73 ran before that change. Lines of `abl-hybrid_mem-r74` do.
- **What the prompt covers.** Persona: the corporate IT helpdesk. Scope: IT only, never another user's data. Output format: one or two sentences, citation label copied exactly, no JSON. Error handling: `I don't know.` when nothing relevant is found, and a refusal when out of scope. Gap: the prompt does not cover a failed tool call. Code handles it.
- **Decoding.** Task turns (a tool result is phrased) use temperature 0, because a ticket id or a booked time must be the same on every run. Open turns (greeting, thanks, refusal, a fact just noted) use temperature 0.7 and top-p 0.9, because there is no fact to protect and a little variety reads better. NLU, summary, reflection and judge calls use temperature 0.
- **Few-shot.** The chat prompt has no few-shot examples. This matters for 5(a).

**2(b) Short-term memory strategies.** Run ids `stm-full-r84`, `stm-trim-r84`, `stm-summary-r84`. Same prompt, model and decoding. The state tracker is on in all three. Semantic and episodic memory are off in all three, and the knowledge base is on. So a fact from an early turn can come back only through the window the strategy shows. Plot: `results/plots/history_tokens.png`, drawn from the log by `src.plots`.

![Input tokens per turn](results/plots/history_tokens.png)

<<TABLE:history>>

Only 9 turns make a chat call (turns 8, 9, 16, 19, 23, 25, 27, 28, 29). Other turns use a fixed reply or a tool, so the line has gaps. The NLU call is the same for all three strategies: 28 calls, 60,082 input tokens. It is not in this table. `trim` uses 3,318 fewer input tokens than `full` (20.2%). `summary` is only 519 tokens (3.2%) below `full`, because its 6 summary calls (turns 9, 16, 23, 27, 28, 29) cost 2,167 input tokens. In a 29-turn session, summarising does not pay for itself.

**2(c) Context-handling analysis.** Session A probes: P03 (R, turn 5, asked at turn 26), P09 (K, turn 9), P13 and P14 (S, turns 17 and 18), P17 (R, turn 5, asked at turn 28) and P18 (R, turn 4, asked at turn 29). The strategy runs read no semantic or episodic memory. P17 and P18 are the probes that need the window. The reply path of P03 does not read the window (see below).

<<TABLE:session_a>>

- **Failed probes, one for each strategy.**
  - `trim` fails P17 and P18. At turn 28 and turn 29 the window holds turns 24 to 27 and turns 25 to 28. Turn 5 and turn 4 are not in it. The reply is "I don't know.". The information was lost when the fact left the window: turn 4 at turn 9, turn 5 at turn 10.
  - `full` fails P17. The failure is at turn 28, where P17 is asked. The window holds turn 5 ("Please only call me after 3 pm."), and the model still answers "I don't know.". No turn lost the information. The model did not use it. This is a model error, not a window loss. `full` passes P18, which asks for turn 4 in the same way.
  - `summary` fails P03. The failure is at turn 26, where P03 is asked. The notes hold "Calls only after 3 PM", so the summary did not lose turn 5. The question "When did I ask you to call me?" is a recall. With semantic memory off, `decide()` returns no action, and `_open_reply()` returns "I don't know." without the window. P03 fails in all three strategies for this reason.
  - The final notes of `summary` hold the code `ERR-VPN-800`. The real code in turn 9 of the conversation and in the knowledge base is `ERR-VPN-809`. The run keeps only the final notes, which the summary call at turn 29 wrote. So the report does not name the turn of the first change. No probe fails because of this change.
- **First turn trim cannot recall.** The window at turn n holds turns n-4 to n-1 (`K_TURNS` = 4). Turn 1 is in the window at turns 2 to 5 and is out of it from turn 6. So turn 6 is the first turn at which `trim` can no longer recall the facts of turn 1. Turn 4 ("finance") is out of the window from turn 9. Turn 5 (the call time) is out of the window from turn 10. I checked turns 1, 4 and 5 with `window_text` on the run transcript. In the run, P17 asks for turn 5 at turn 28 and P18 asks for turn 4 at turn 29. `trim` answers "I don't know." to both.
- **State follow-up, turn 17 "And for Friday?"** (P13). The slots before the turn hold no `date` and no `time`. The state after the turn holds `date` Friday, `location` Pune office, third floor, desk 14, `error_code` ERR-VPN-809 and `ticket_id` TCK-0001. It holds no `time`. The bot asks "What time of day works?". The three strategies give the same slots.
- **State follow-up, turn 18 "The same time is fine."** (P14). Two steps give the answer. First, `Session.note_booked()` runs at turn 16. It stores `last_booked` with `time` 4 pm, and it clears `slots["date"]` and `slots["time"]`. Second, `Session.decide()` reads the intent `book_slot` at turn 18. The pattern `_SAME_TIME` matches, and `slots["time"]` is empty, so it copies `last_booked["time"]` into `slots["time"]`. The slots before turn 18 hold `date` Friday and no `time`. After turn 18 they hold `date` Friday and `time` 4 pm. The bot asks "Shall I book that visit?". The copied value is the time of the visit booked at turn 16, not a time from the window. So this follow-up works in all three strategies.
- **Clarification, Session B turn 58 "What is the status of my ticket?".** The message names no ticket. The bot asks "Which ticket should I look up?".
- **Write only after confirmation** (`abl-hybrid_mem-r73`, U1, Session A). Turn 15 "Make it Thursday at 4 pm." gets "Shall I book that visit?" and calls no tool. Turn 16 "Yes, go ahead and book that." logs `raise_ticket` and `book_it_slot`. In turns 10 to 19, these are the only tool lines of U1 in Session A. Turn 19 "No, leave Friday." gets "Okay, I won't book that." and writes nothing. Tests: `test_book_it_slot_writes_nothing_until_confirmed` and `test_no_drops_the_booking_and_writes_nothing`.
