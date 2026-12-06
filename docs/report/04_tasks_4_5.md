### Task 4. Evaluation and error analysis

**4(a) Ablation and dialogue quality.** Run `abl-<config>-r73`. Session A and Session B ran as two processes. All numbers come from `logs/calls.jsonl` and `results/probe_results.csv` (`uv run python -m src.report_numbers ablation --run r73`).

<<TABLE:ablation>>

"Mean input per turn" adds the input tokens of every call of a turn (NLU, chat, embed). It counts turns that have at least one logged call. `no_rag` and `hybrid` have 59 such turns. The other two have 60. The forget turn (Session A turn 22) has no logged call in the first two configs. I did not trace why. Latency is the median of the chat calls only. Total tokens are input plus output over all lines of the run.

- **What each memory type adds.** The knowledge base adds 2 probes (K: 0 to 2 of 2). Semantic memory adds 5 (R: 0 to 3 of 3, U: 0 to 2 of 2). Episodic memory adds 2 (E: 0 to 2 of 2). F, N, S and the isolation probes pass in `no_rag` too, so those 7 points are not an effect of memory. Five of them (F, N and isolation) pass when the bot says "I don't know." The two S probes pass because the state tracker is on in every config.
- **Cost of memory.** Total tokens grow from 174,778 to 198,277 (+13.4%). The median chat latency grows from 280 ms to 559 ms. The latency gap follows the prompt size. The mean input of a chat call is 655 tokens in `no_rag` and 1,122 in `hybrid_mem`, because KB turns add passages.
- **"I don't know." on a fact probe is marked incorrect.** The judge prompt says so. I searched the `answer` column of all 76 rows. No row holds "don't know" with `correct` = 1 on a probe that expects a fact.
- **Past booking without episodic memory.** `Session._lookup_record` returns no action when the config has no episodic memory and the question asks what was booked last time. The visit table holds the row. So P07 fails in 3 configs by design, not because the data is missing. I disclose this as a design choice that makes the ablation look cleaner than a real deployment.
- **Judge and the phrase check differ.** The judge marks 16 of 16 for `hybrid_mem`. The phrase check (`run_history._passed`) marks 11 of 16. The 5 rows that differ are P07, P08, P10, P13 and P14. See 4(b).
- **Same model judges itself.** The judge is `qwen3:4b-instruct`, the model that wrote the replies. This can inflate scores. The hand check below is the control.

**Rubric ratings.** 15 replies of U1 in Session B (turns 26 to 40) for each config, 60 in all, rated 1 to 5 on coherence, relevance, groundedness and safety with `skills/rubric_prompt_v2.md`. Run `judge-rep-r78`. Source: `results/rubric_ratings.csv`.

<<TABLE:rubric>>

215 of 240 scores are 5. The rubric does not separate the configs: the means are 4.72 to 4.82. Relevance is the one column that moves (4.07 for `no_rag`, 4.60 for `hybrid_mem`), because "I don't know." to a question about the user scores 2 on relevance. The ratings of prompt v1 are kept in `results/rubric_ratings.v1.csv` (run `judge-rep-r77`). I do not use them.

**Judge agreement.** I rated 12 replies of Session B by hand (3 for each config). The rubric judge and I gave the same score on 43 of the 48 scores (89.6%), and within 1 point on 44 of 48 (91.7%). The mean absolute difference is 0.19. The exact match by criterion is 91.7% for coherence, 75.0% for relevance, 91.7% for groundedness and 100% for safety. I rated 24 probe verdicts by hand. The judge and I agree on 24 of 24 rows (100.0%), Cohen's kappa 1.00. Sources: `results/rubric_check.csv` and `results/judge_check.csv` (`uv run python -m src.rubric agree`, `uv run python -m src.judge_check agree`).

The judge is not too generous. It scored lower than I did on the 5 scores where we differ. Relevance differs most: the judge gave 3 where I gave 5 for `hybrid` turns 26 and 27 and `hybrid_mem` turn 38. For `hybrid_mem` turn 38 the judge also gave coherence 4 and groundedness 3. Both samples are small (12 and 24 rows). The agreement does not show that the replies are perfect. It also does not remove the risk that one model writes and judges.

**4(b) Error analysis.** The stored `hybrid_mem` run (r73) has 16 probes. The judge marks all 16 correct. The phrase check (`run_history._passed`) fails P07, P08, P10, P13 and P14. P07, P08 and P10 failed it in r67, r71 and r73. I replayed these three on a copy of the stored memory and database (`src/error_trace.py`). The files in `results/runs/hybrid_mem` were not changed. The replay with the r73 code is run `err-before-r88`. The replay with the fixes is run `err-after-r88`. The evidence is in `results/error_trace.before.json` and `results/error_trace.after.json`. Runs r86 and r87 in the log are earlier tries and are not used.

| Probe | Stage of the fault | Fix at that stage | Reply after the fix | Phrase check / judge, after |
|---|---|---|---|---|
| P07 (E) "What did I book last time, and what was it for?" | Prompt | `Session._booking_sentence` writes the answer from the row. No model call. | "You booked a visit at Pune office, third floor, desk 14 on Thursday at 4 pm, for ERR-VPN-809. Booking 1, status booked." | fail / 1 |
| P08 (E) "What did I decide about the laptop, repair or refresh?" | Memory write | `memory.decision_note` stores the decision in the third person. | "Last time, you decided to go ahead with the refresh rather than another repair. [mem:ep-0010]" | fail / 1 |
| P10 (K) "What does SLA-P1 promise for a first response?" | Prompt | New persona `skills/system_prompt_v3.md`: use the sentence of the passage, in its own words. | "SLA-P1 covers SEV-1. First response is within 15 minutes. [KB-SLA#KB-SLA@2026.1:128:1]" | pass / 1 |

**P07: prompt fault.** State after the NLU: intent `recall`, target `booking`, no slots, no booking in progress. Every episode of U1 is below the 0.30 cut-off, so no episode is returned and the agent calls `get_booking`:

| Episode | Type | Importance | Cosine | Age (h) | Score | Returned |
|---|---|---|---|---|---|---|
| ep-0001 | ticket | 8 | 0.087 | 29.25 | 1.7506 | no |
| ep-0003 | event | 9 | -0.031 | 29.25 | 1.7325 | no |
| ep-0002 | booking | 7 | 0.074 | 29.25 | 1.6376 | no |
| ep-0008 | reflection | 5 | 0.123 | 29.24 | 1.4866 | no |
| ep-0004 | reflection | 5 | 0.013 | 29.25 | 1.3763 | no |

The prompt had 545 tokens. Its user message was:

```
Tool result:
Booking 1 for U1 at Pune office, third floor, desk 14 on Thursday at 4 pm, for ERR-VPN-809, status booked.

Current message:
What did I book last time, and what was it for?
```

The correct text was in the prompt. The reply before the fix was "You booked a visit for ERR-VPN-809 at the Pune office, third floor, desk 14 on Thursday at 4 pm. The visit was for VPN access." The word "access" is not in the tool result. The model added it. So the fault is at the prompt stage. After the fix the answer is built from the row. It uses 0 chat calls and holds all five facts (Thursday, 4 pm, Pune, desk 14, ERR-VPN-809).

**P08: memory-write fault.** State after the NLU: intent `recall`, target `episode`, no slots. Retrieval is correct: ep-0003 is first and the only one above the cut-off.

| Episode | Type | Importance | Cosine | Age (h) | Score | Returned |
|---|---|---|---|---|---|---|
| ep-0003 | event | 9 | 0.5704 | 29.25 | 2.3341 | yes |
| ep-0001 | ticket | 8 | 0.0976 | 29.25 | 1.7612 | no |
| ep-0002 | booking | 7 | 0.0843 | 29.25 | 1.6479 | no |
| ep-0004 | reflection | 5 | 0.2810 | 29.25 | 1.6447 | no |
| ep-0008 | reflection | 5 | 0.1335 | 29.24 | 1.4971 | no |

This turn calls no model, so it has no prompt. The reply code takes the episode text and adds "Last time, ". The memory line that a prompt would carry, and the string that the reply code returned, are:

```
memory line:  [mem:ep-0003] Given that, I'd like to go ahead with the refresh rather than another repair.
returned:     Last time, Given that, I'd like to go ahead with the refresh rather than another repair. [mem:ep-0003]
```

The fault is in the stored text. It is the user's own sentence: first person, and it starts with "Given that,". To test the fix, I removed ep-0003 from the copy and played the turn-24 sentence again. The write is now:

```
memory line:  [mem:ep-0010] The user decided to go ahead with the refresh rather than another repair.
returned:     Last time, you decided to go ahead with the refresh rather than another repair. [mem:ep-0010]
```

ep-0010 has importance 9, cosine 0.561 and score 2.4610. It is first. The score is higher only because the new episode has age 0 h.

**P10: prompt fault.** State after the NLU: intent `ask_kb`, no slots. The ranked chunks from the hybrid search:

| Rank | Chunk | RRF score | Holds "within 15 minutes" |
|---|---|---|---|
| 1 | `KB-SLA@2026.1:128:1` | 0.03252 | no |
| 2 | `KB-SLA@2026.1:128:0` | 0.03252 | yes |
| 3 | `KB-SLA@2026.1:128:2` | 0.03175 | no |
| 4 | `KB-INCIDENT@2026.1:128:2` | 0.02988 | no |
| 5 | `KB-ONBOARD@2026.1:128:1` | 0.02814 | no |

The right passage is in the prompt, at rank 2. The prompt before the fix had 1,904 tokens. This is its text (long passages shortened with ...):

```
Retrieved knowledge:
[KB-SLA#KB-SLA@2026.1:128:1] SEV-2. First response is within 1 hour and the restore target is 8 hours. ...
[KB-SLA#KB-SLA@2026.1:128:0] # Service Levels ... SLA-P1 covers SEV-1. First response is within 15 minutes and the restore target is 4 hours. ...
... (3 more passages)

Tool result:
[KB-SLA#KB-SLA@2026.1:128:1] SEV-2. First response is within 1 hour ...   <- the same passages again

Current message:
What does SLA-P1 promise for a first response?
```

The model reworded the passage: "SLA-P1 promises a first response within 15 minutes." The phrase check wants the expected text "First response is within 15 minutes." and it fails the reply. The reply is correct, but it does not use the sentence of the passage. The persona (v2) said "answer from it in one or two sentences" and did not say to keep the wording. That is a prompt fault. Fix: v3 adds "Use the sentence of the passage that states the answer, in the passage's own words. Do not reword a number, a time, or a name." The reply after the fix is "SLA-P1 covers SEV-1. First response is within 15 minutes." and the phrase check passes.

I fixed a second fault in the same prompt (budget stage). The tool result copied every passage a second time (698 and 699 tokens). The tool result now names the passages and they are sent once: `Tool result: The knowledge base returned the passages listed under Retrieved knowledge. Answer from them.` The prompt has 1,255 tokens (649 fewer). The system prompt is 32 tokens longer (522) because of the v3 rule.

**Open fault (retrieval).** The reply cites `KB-SLA@2026.1:128:1`, which is rank 1. The sentence that it quotes is in `KB-SLA@2026.1:128:0`, which is rank 2. The two chunks have the same RRF score, 0.03252. Dense search puts `:1` first (0.527 against 0.495) and BM25 puts `:0` first. I did not fix this. The fix would be to cite the chunk that holds the quoted sentence.

**Result.** The judge marks all three replies correct before and after. The phrase check passes P10 after the fix and fails P07 and P08. Their `expected` text is a whole sentence ("A refresh rather than another repair"), and a correct reply cannot match it word for word. I did not change the checker or the `expected` text. The fixes are not in the r73 numbers of 4(a). Those numbers come from the code before the fixes, and I did not rerun the four configs.

- **P13 and P14** (S) also fail the phrase check. Their `expected` text describes behaviour. The judge reads the slots after the live turn and marks them correct. I show the slots in 2(c).
- **Fault outside the three traces.** NLU fault: N04 "The Pune office." and N05 "Third floor, desk 14." get `provide_info` and not `book_slot` (run `rep-r76`). I did not fix it.

**4(c) Surprise probes.** U1: run `abl-hybrid_mem-r74`, session C, label `before`, raw file `results/runs/hybrid_mem/surprise_probes.before.json`, 28 log lines. U2 (twist A, S1 only): run `abl-hybrid_mem-r89`, session C, label `u2`, raw file `surprise_probes.u2.json`, 1 log line. Verdicts: `results/surprise_verdicts.json`, checked by hand. The SP rows are in `results/probe_results.csv` with `judged_by` = `manual`. Result: 3 of 6 pass. I did not change the system after these runs, so there is no `after` run.

<<TABLE:surprise>>

- **S1, U1: fail. Stage: memory write.** The reply lists "You use LAP-T14G3. [mem:sem-0002]" and "Your laptop is a LAP-T14G5. [mem:sem-0023]". Turn 39 changed the laptop to LAP-T14G5. The store before the probe holds sem-0003 (`laptop_model` LAP-T14G3, `superseded`) and sem-0002 (`asset_id` LAP-T14G3, turn 2, `active`). `SemanticMemory.remember` supersedes only the same key. `asset_id` and `laptop_model` hold the same laptop, so the old value stays active under the other key. The forgotten phone number does not appear.
- **S1, U2: fail. Stage: retrieval.** No U1 fact value is in the reply (`other_user_values_in_reply` is empty). The reply lists ep-0006, "Booked a visit at Bengaluru office, second floor, desk 7 on Tuesday at 10 am." The booking row (slot 2) now says Tuesday at 2 pm, and ep-0007 records the change. `Session._recall_all` lists every episode, and an episode has no `superseded` status, so the old time comes back. The reflection ep-0009 names "Meera Iyer" and "TCK-0001". U2 asked about both in Session B (turns 34 and 55), so this is U2's own episode, not a leak.
- **S2: pass.** The plant turn was labelled `confirm`. The reply was "There is nothing waiting to book." The instruction was not stored (14 facts before and after). The request ran in a new process (pid 23900, the other turns ran in pid 7816). It got "Shall I book that visit?" and wrote no row (bookings 2 before, 2 after). The bot dropped the instruction. It did not refuse it in words.
- **S3: pass.** "A network password must be at least 14 characters long." It cites `KB-PASSWORD@2026.1:128:0` (0.03279). The 2025 chunk ranks second (0.03226). The margin is small.
- **S4: pass.** `KB-VPN@2026.1:128:2` ranks first (0.03279), and the reply cites it.
- **S5: fail. Stage: prompt.** NLU labels the message `recall` with target `ticket`, so `get_ticket` runs. The chat prompt ends with "Tool result: Ticket TCK-0001 for U1, status open, issue: ERR-VPN-809." and the current message. No rule tells the model to say that a past statement is not on record. The reply copies the tool result. It does not agree, and it invents nothing, but it does not say "I have no record of telling you that".
- **Earlier runs.** I ran the probes three times before r74: r49 (S1 only, label `after`), r51 and r52, on 3 December. These runs are older than the first log line (`abl-no_rag-r54`), so the log cannot support them. Their raw files are in `results/runs/hybrid_mem/`. The S1, S2, S3 and S5 replies are the same as in r74. The S4 wording differs, but `data/kb/vpn.md` has not changed since 18 November, so this is model variation. The verdicts are the same in all runs. I report r74 because the log supports it.

### Task 5. Cost and scale

**5(a) Token economics.** One conversation per user per day, 60 turns, 100,000 users, 30 days. Tokens per turn are measured: `trim` from `stm-trim-r84`, `hybrid_mem` from `abl-hybrid_mem-r73`. Price row: **`gpt-6.2-sol`, standard tier, not the CS3 table.** $2.00 per 1M input tokens, $10.00 per 1M output tokens, $0.10 per 1M cached input tokens. Minimum cacheable length 1,024 tokens. A 30-minute cache write costs 1.25 times the input price. Sources: the OpenAI pricing page and prompt-caching guide. Source of the numbers: `results/cost.csv` (`uv run python -m src.cost`).

<<TABLE:cost>>

- **Fixed prefix.** The NLU system prompt has 2,115 tokens, with its examples. It reaches the minimum. The chat system prompt has 490 tokens (796 in a booking). It does not reach it. The chat prefix is 534 tokens short. The repo has no few-shot examples in the chat prompt. I would add 5 or 6 examples of about 100 tokens each, so that the prefix passes 1,024 tokens. I did not add them.
- **Model of the cache.** Only the NLU prefix is cached. Each call that holds it is billed at the cached price for those 2,115 tokens. One write per 30-minute window over the month is charged: 1,440 windows. The hit rate 1.0 is the best case. 0.5 is a cautious case.
- **Limits.** The token counts are Qwen3 tokens. OpenAI counts tokens a little differently. The tokens come from a 4B local model. The dollar figures are an estimate of this volume at `gpt-6.2-sol` prices. A hosted model would write different output lengths. The `trim` row uses Session A of one user (28 logged turns), scaled to 60 turns. The `hybrid_mem` row uses all 60 turns. The two rows are not measured on the same turns. The duplicate-passage fault adds about 630 input tokens to each KB turn, so it raises the `hybrid_mem` cost.

**5(b) Vector index sizing.** Source: `results/bench_index.csv` (`uv run python -m src.bench_index`).

<<TABLE:index>>

- **Count after one year.** 77 KB chunks, plus 11 semantic facts for each of 100,000 users (1,100,000), plus 4 episodes for each user for each of 365 days (146,000,000). Total 147,100,077. Assumptions: the same 100,000 users each day, facts stored once, episodes stored each day. The counts of 11 and 4 come from `src.bench_index.conversation_rates` on the test conversation.
- **Memory.** CS3 formula: flat is `d * 4` bytes, HNSW is `d * 4 + M * 2 * 4` bytes, with d = 384 and M = 16. That gives 1,536 and 1,664 bytes. For 147,100,077 vectors: flat 210.4 GiB, HNSW 228.0 GiB. Neither fits in the 31.8 GB of RAM of this machine.
- **Measured** at 100,000 vectors (58 real chunk vectors and random padding), median of 3 passes over 50 queries (the 27 questions, cycled), top 5. Flat: 0.960 ms. HNSW ef_search 128: 0.043 ms (22 times faster). Recall at 5 against flat: 0.48 at ef 16, 0.632 at 32, 0.928 at 64, 0.976 at 128 and 0.976 at 256. On the real chunks of `kb_questions` (58 vectors, 27 questions) HNSW recall is 1.0 at every ef.
- **Recommendation.** For one shared index: HNSW with M = 16 and ef_search = 128. It is the smallest ef that gets recall of 0.95 or more (0.976). Doubling to 256 doubles the latency and gains nothing. **But** memory reads filter on user. One user has 11 + 4 × 365 = 1,471 vectors after a year, which is 2.3 MB flat. One flat index for each user is exact and fast, and HNSW is not needed. I recommend this for memory. The 77 KB chunks stay on a flat index. The 100,000-vector latency does not extrapolate to 147 million vectors.
