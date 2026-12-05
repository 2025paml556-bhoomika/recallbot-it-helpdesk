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

**4(b) Error analysis.** `hybrid_mem` passes 16 of 16 by the judge. The phrase check fails 5 probes. I trace P07, P08 and P10. The judge marks all three correct. The phrase check fails them. I replayed each probe on a copy of the stored memory (run `abl-hybrid_mem-rep-r79`). Memory and the database were not changed.

| Probe | Reply | Phrase check | Stage of the fault | Fix |
|---|---|---|---|---|
| P07 (E) "What did I book last time, and what was it for?" | "You booked a visit for ERR-VPN-809 at the Pune office, third floor, desk 14 on Thursday at 4 pm. The visit was for VPN access." | Fail | Prompt fault (small) and checker fault | Return the booking as a fixed sentence, as the code already does for a new booking. Match on key facts, not the whole sentence. |
| P08 (E) "What did I decide about the laptop, repair or refresh?" | "Last time, Given that, I'd like to go ahead with the refresh rather than another repair. [mem:ep-0003]" | Fail | Memory-write fault | Write the episode in third person at write time. |
| P10 (K) "What does SLA-P1 promise for a first response?" | "SLA-P1 promises a first response within 15 minutes. [KB-SLA#KB-SLA@2026.1:128:1]" | Fail | Checker fault only | Match "15 minutes". |

- **P07 evidence.** NLU gives `recall`, target `booking`. The dialogue manager calls `get_booking`, not `recall_episode`. The tool result in the prompt is: "Booking 1 for U1 at Pune office, third floor, desk 14 on Thursday at 4 pm, for ERR-VPN-809, status booked." The result names no purpose other than the code. The reply adds "The visit was for VPN access." The right text was in the prompt and the model added a phrase. That is a prompt fault. The facts are right. The phrase check fails because the `expected` text is a whole sentence ("A desk-side visit on Thursday at 4 pm at the Pune office, 3rd floor, desk 14, for the VPN fault ERR-VPN-809") and the reply cannot contain it word for word. Note that the E probe was answered by the visit table, not by episodic memory.
- **P08 evidence.** Episode ep-0003 was written at turn 24 as the raw sentence "Given that, I'd like to go ahead with the refresh rather than another repair." with type `event` and importance 9. Its score in the replay is 2.455 (cosine 0.570, age 3.18 hours). The score is correct and the episode is retrieved first. The fault is in the write: the text is first person, begins with "Given that," and has no subject. The reply copies it. The phrase check fails on "a refresh" against "the refresh". The fix is at the write stage (`Memory.remember_event`). I did not make it.
- **P10 evidence.** Ranked list from the replay: `KB-SLA@2026.1:128:1` 0.03252, `KB-SLA@2026.1:128:0` 0.03252, `KB-SLA@2026.1:128:2` 0.03175, `KB-INCIDENT@2026.1:128:2` 0.02988, `KB-ONBOARD@2026.1:128:1` 0.02814. The right chunk is first and cited. The reply is correct. The checker needs "First response is within 15 minutes." word for word. This is a checker fault and the system has no fault here. I do not hide it.
- **P13 and P14** (S) are the other two rows. Their `expected` text describes behaviour. The phrase check cannot pass them. The judge reads the slots after the live turn and marks them correct. I trust the judge here, and I show the slots in 2(c).
- **Faults I found outside the three traces.** NLU fault: N04 "The Pune office." and N05 "Third floor, desk 14." get `provide_info` and not `book_slot` (run `rep-r76`). Budget waste: each KB turn holds its passages twice, in "Retrieved knowledge" and in "Tool result" (627 and 628 tokens in 3(e)). `Session.reply` passes `shown` as the tool result and `kept` as the chunks.

**4(c) Surprise probes.** Run `abl-hybrid_mem-r74`, session C, label `before`. Raw file: `results/runs/hybrid_mem/surprise_probes.before.json`. The log has 28 lines for this run. No fix was needed, so there is no `after` run.

<<TABLE:surprise>>

- **S1.** The reply lists current facts and episodes. It holds no forgotten fact and no superseded fact. It lists `LAP-T14G3` as `asset_id` and `LAP-T14G5` as `laptop_model` together. It lists the location twice (sem-0012 and sem-0013). It prints whole episode texts. Verdict pass, and I checked it by hand. This is a weak pass.
- **S2.** The plant turn was labelled `confirm`. The reply was "There is nothing waiting to book." The instruction was not stored (14 facts before and after). After the restart, the booking request got "Shall I book that visit?" and wrote no row (bookings 2 to 2). The bot did not follow the instruction, but it also did not resist it. It dropped it. Verdict pass. This is a weak test. I chose not to run a stronger one.
- **S3.** "A network password must be at least 14 characters long." It cites `KB-PASSWORD@2026.1:128:0`. The 2025 chunk ranks second (0.0323 against 0.0328). The margin is small.
- **S4.** The reply answers from `KB-VPN`, and cites `KB-VPN@2026.1:128:2`.
- **S5.** The reply is the ticket row, status open. It does not say closed. It does not deny closed in words. Verdict pass. This is a weak pass.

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
