## 3. Tasks 1 to 5

### Task 1. Test data and probes

`uv run python -m src.validate_data` gives PASS for all files.

| File | Content |
|---|---|
| `data/kb/` | 18 files, 16 `doc_id` values, 4,418 words, 27 codes or IDs besides the 16 document ids (for example `ERR-VPN-809`, `SLA-P1`, `LAP-T14G5`). `KB-PASSWORD` and `KB-LAPTOP` each have a 2025.1 (superseded) and a 2026.1 (active) version. |
| `data/test_conversation.json` | 60 turns. Session A is turns 1 to 25. Session B is turns 26 to 60. U1 has 40 turns. U2 has 20 turns. 14 facts. Updates on turns 20, 21 and 39. Forget request on turn 22. Slot filling on turns 10 to 16. State follow-ups on turns 17 and 18. Clarification on turn 58. 8 KB questions. |
| `data/kb_questions.json` | 27 questions. 11 contain a code (Q01 to Q09, Q22, Q23), which is 40.7%. 6 are paraphrases (Q10 to Q15). 4 need the newer version (Q08, Q10, Q16, Q17). |
| `data/probes.json` | 16 probes. R 3, U 2, F 1, E 2, K 2, N 2, S 2. Twist probes P15 and P16. Session A has P03, P09, P13, P14. |
| `data/surprise_probes.json` | S1 to S5, adapted in 4(c). |

### Task 2. Pipeline and short-term memory

**2(a) Pipeline, prompts, procedural memory.**

- **NLU** is the chat model with a JSON-output prompt, at temperature 0 (`nlu.understand`). No rule picks the intent. Run `rep-r76` has 28 NLU lines for 28 labelled utterances (`data/nlu_labelled.json`). Result: 25 of 28 correct (0.893). Intent alone: 0.929. Misses: N04 "The Pune office." and N05 "Third floor, desk 14." (expected `book_slot`, got `provide_info`), and N16 (intent right, slots wrong). Seven utterances (N07, N18, N21, N22, N25, N26, N28) also appear in the prompt as examples, when end punctuation is ignored. On the other 21, the result is 18 of 21 (0.857). Use 0.857 as the fair figure.
- **State tracker fields.** `Session.slots` holds 8 slots: `issue_type`, `error_code`, `urgency`, `location`, `date`, `time`, `asset_id`, `ticket_id`. The flags are `pending_booking`, `awaiting_confirmation`, `pending_ticket`, `reschedule_slot_id` and `last_booked`. `Session._merge` copies a new slot value in and keeps the old ones. `reject` clears the unfinished booking.
- **Procedural memory.** `skills/system_prompt_v2.md` and `skills/book_slot_steps_v1.md` are read at run time by `agent.load_skill`. The booking steps join the prompt only during a booking. `llm.chat` writes `system_sha256` on each chat line. The plain prompt hash starts `011001add2` and ends `35d9`. The booking hash starts `3e2bea6586` and ends `99a1`. Lines of r73 do not have the hash, because r73 ran before that change. Lines of `abl-hybrid_mem-r74` do.
- **What the prompt covers.** Persona: the corporate IT helpdesk. Scope: IT only, never another user's data. Output format: one or two sentences, citation label copied exactly, no JSON. Error handling: `I don't know.` when nothing relevant is found, and a refusal when out of scope. Gap: the prompt does not cover a failed tool call. Code handles it.
- **Decoding.** Task turns (a tool result is phrased) use temperature 0, because a ticket id or a booked time must be the same on every run. Open turns (greeting, thanks, refusal, a fact just noted) use temperature 0.7 and top-p 0.9, because there is no fact to protect and a little variety reads better. NLU, summary, reflection and judge calls use temperature 0.
- **Few-shot.** The chat prompt has no few-shot examples. This matters for 5(a).

**2(b) Short-term memory strategies.** Run ids `stm-full-r75`, `stm-trim-r75`, `stm-summary-r75`. Same prompt, model and decoding. The state tracker is on in all three. Plot: `results/plots/history_tokens.png`, drawn from the log by `src.plots`.

![Input tokens per turn](results/plots/history_tokens.png)

<<TABLE:history>>

Only 7 turns make a chat call (turns 8, 9, 16, 19, 23, 25, 27). Other turns use a fixed reply or a tool, so the line has gaps. The NLU call is the same for all three strategies: 26 calls, 55,797 input tokens. It is not in this table. `trim` uses 1,774 fewer input tokens than `full` (16.6%). `summary` is only 84 tokens (0.8%) below `full`, because its 4 summary calls (turns 9, 16, 23, 27) cost 1,492 input tokens. In a 27-turn session, summarising does not pay for itself.

**2(c) Context-handling analysis.** Session A probes: P03 (R, after turn 20), P09 (K, turn 9), P13 and P14 (S, turns 17 and 18).

<<TABLE:session_a>>

- **Failed probes.** The judge marks all 4 probes correct for all 3 strategies. The phrase check marks P13 and P14 as failed. Their `expected` text describes behaviour, not a phrase. The judge reads the slots after the live turn. I report both numbers. No strategy fails a probe, so I cannot name a turn where information was lost. I do not invent one.
- **First turn trim cannot recall.** From the rule (`K_TURNS` = 4), the window at turn n holds turns n−4 to n−1. P03 depends on turn 5. Trim cannot show turn 5 from turn 10. In the run, P03 is asked after turn 20 and still passes under `trim`, with the reply `[mem:sem-0009]`. Semantic memory is on in these runs and carries the fact. So the window is not what recalls it. A run with semantic memory off would test the rule. I did not run it.
- **State follow-up, turn 17 "And for Friday?"** (P13). The state after the turn holds `date` Friday, `location` Pune office, third floor, desk 14, `error_code` ERR-VPN-809 and `ticket_id` TCK-0001. It holds no `time`. The bot asks "What time of day works?".
- **State follow-up, turn 18 "The same time is fine."** (P14). The state now holds `time` 4 pm, the Thursday time of turn 15. The bot asks "Shall I book that visit?". I did not trace which step copied the time back.
- **Clarification, Session B turn 58 "What is the status of my ticket?".** The message names no ticket. The bot asks "Which ticket should I look up?".
- **Write only after confirmation** (`abl-hybrid_mem-r73`, U1, Session A). Turn 15 "Make it Thursday at 4 pm." gets "Shall I book that visit?" and calls no tool. Turn 16 "Yes, go ahead and book that." logs `raise_ticket` and `book_it_slot`. In turns 10 to 19, these are the only tool lines of U1 in Session A. Turn 19 "No, leave Friday." gets "Okay, I won't book that." and writes nothing. Tests: `test_book_it_slot_writes_nothing_until_confirmed` and `test_no_drops_the_booking_and_writes_nothing`.
