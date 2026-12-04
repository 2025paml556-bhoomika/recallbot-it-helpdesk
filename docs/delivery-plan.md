# Delivery plan: RecallBot V06 MP1

- Student: Bhoomika Bathla. BITS ID: 2025paml556.
- Zip name: `2025paml556_V06_MP1.zip`.
- Deadline: 28/11/2026, 11:59 pm, on the LMS.
- Source: `docs/requirements.pdf`, section "Deliverables" and the rubric.

## Sort rule

- Items that other items depend on come first.
- Items that an integrity gate protects come next.
- Items with more marks come before items with fewer marks.
- Gates: G1 logs and hit rate. G2 banned libraries. G3 separate process. G4 variant. G5 viva.

## Delivery items, by priority

1. `src/` (all tasks; gate G2) - DONE. Checked against the code. 4 of 4 bullets pass.
   - [x] Write BM25, RRF, the episodic score and the memory logic yourself.
     - Result: DONE.
     - `src/bm25.py` holds `BM25`, `idf` and `term_weight`. `src/rrf.py` holds `fuse`.
     - `src/episodic_memory.py` holds `score()` and `rate()`. `src/memory.py` holds `Memory.reflect`.
     - `src/semantic_memory.py` holds the write, update and delete logic. `src/chunker.py` holds the chunker.
     - `python -m pytest tests/` gives 262 passed. The tests include the CS4 BM25 value (4.160) and the CS4 RRF order.
   - [x] Use no banned library for retrieval, fusion or memory logic.
     - Result: DONE.
     - No import of `rank_bm25`, LangChain, LlamaIndex, Mem0, Letta or Zep in `src/`.
     - `requirements.txt` lists none of them.
     - FAISS stores and searches vectors only. It does no fusion. The PDF allows FAISS.
   - [x] Make the code match the architecture diagram in `docs/architecture.md`.
     - Result: DONE. I changed three diagram labels in `docs/architecture.md`.
     - Scope: This item does not need `report.pdf`. The report is item 16. Until then, the diagram lives in `docs/architecture.md`.
     - Gap, now closed: Four labels in `docs/architecture.md` were not function names in `src/`.
       - `recall_fact`, `recall_all` and `recall_episode` were tool-name strings in `src/agent.py`. The diagram now shows `Session._recall` and `Session._recall_all`.
       - `supersede` was a status value in `src/semantic_memory.py`, not a function. The diagram now names `SemanticMemory.remember`, which sets that status.
     - Extra fix: `WorkingMemory.summary` is an attribute, not a method. The label now says so.
     - Not checked: `python` is not on the PATH in this shell. I did not re-run `pytest` or a Mermaid parser. The change touches docs only.
     - Copy the diagram into the report later, in item 16.
     - The PDF asks for your own function names on the diagram (Task 2(a)).
     - I checked the other function labels with grep. Each one matches a `def` or a class in `src/`. I did not run a Mermaid parser on the file.
   - [x] Keep logging on in every run.
     - Result: DONE, with two notes.
     - `log_call` runs in `src/llm.py`, `src/embedder.py`, `src/tools.py`, `src/memory.py` and `src/semantic_memory.py`.
     - `logs/calls.jsonl` now has 10,538 lines. An earlier version of this plan gave 2,918 lines. Do not trust the older count.
     - Ablation runs `r54`, `r55` and `r56` have lines for `no_rag`, `hybrid`, `hybrid_sem` and `hybrid_mem`.
     - Runs `stm-*` and `stm-*-r57` have lines for `full`, `trim` and `summary`. Runs `judge-r58` and `judge-r59` have `judge` lines.
     - CORRECTION (gate G3): The old claim "different `pid` values in every ablation run" is false now.
       - Runs r54, r55 and r56 have a different `pid` for Session A and Session B. This holds for all 4 configs.
       - Runs r60 to r67 have one `pid` for both sessions. I checked 8 `hybrid_mem` runs, 8 `hybrid_sem` runs and 5 `hybrid` runs. I checked 5 `no_rag` runs too.
       - Cause: `python -m src.run --config X` with no `--session` plays A and B in one process. The docstring of `run_config` says this. `--session A` and then `--session B` gives two processes.
       - Effect: The transcripts in `results/runs/*/transcript.json` are from run r67. That run is a single process. A grader who reads `pid` sees a G3 fail.
      - UPDATE (item 12): DONE. Run r71 ran all 4 configs with Session A and Session B as two processes. The pid values differ for A and B in each config.
      - UPDATE (item 13): Run r73 repeats r71 with `system_prompt_v2.md`. The pid values differ for A and B in each config. The transcripts in `results/runs/*/transcript.json` are from r73. The r71 transcripts are saved as `transcript.r71.json`.
       - Fix: Run `--session A` and then `--session B` for each config under one new `RECALLBOT_RUN_ID`. Use that run in the report. Or use r56. This is open.
     - Note 1: `src/bench_index.py` embeds with `log=False`. Those embedding calls are not in the log. This is still open. See item 9.
     - Note 2: Index rebuilds in `src/semantic_memory.py` also use `log=False`. The text was logged when it was first embedded.

2. `data/test_conversation.json` (Task 1, with `kb_questions.json` and `probes.json`: 2 marks) - DONE for this file. 7 of 7 bullets pass.
   - Check: `python -m src.validate_data` gives PASS for this file. I also counted each bullet with a script.
   - Scope: `kb_questions.json` is item 3. `probes.json` is item 4. This item covers `test_conversation.json` only.
   - [x] Write at least 40 user turns. Session A is turns 1 to 25. Session B starts at turn 26.
     - Result: DONE. The file has 60 turns. Session A is turns 1-25. Session B is turns 26-60. U1 has 40 turns. U2 has 20 turns.
   - [x] Include at least 8 user facts. Tag each fact with its turn number.
     - Result: DONE. The file has 14 facts (9 for U1, 5 for U2). Each fact sits on its own turn.
   - [x] Include at least 2 updates and at least 1 forget request.
     - Result: DONE. The 3 updates are on turns 20 (office), 21 (manager) and 39 (laptop model). The forget is on turn 22 (personal phone).
   - [x] Include at least 3 episodes and at least 5 low-importance turns.
     - Result: DONE.
     - Episodes: The run log of `abl-hybrid_mem-r56` shows what the agent stores for U1 in Session A. Turn 16 gives a ticket (importance 8) and a booking (7). Turn 24 gives a decision (9). Turn 25 gives a reflection (5).
     - Low-importance turns: The file has 6 small-talk turns (8, 25, 30, 37, 40, 42). The agent writes no fact for them.
     - Note: The `events` list in the file uses the types `complaint` and `ticket_raised`. The agent does not use these types. The validator counts the list. The agent writes episodes with its own rules. Do not call `rate()` on these file types. It returns 2 for any unknown type.
   - [x] Include one slot-filling task that ends with a confirmed database write.
     - Result: DONE. Turns 10-16 fill the slots and confirm. Turn 16 writes ticket TCK-0001 and one booking. Turn 49 writes a second booking.
   - [x] Include at least 2 state follow-ups and at least 1 clarification turn.
     - Result: DONE. Turns 17 and 18 are the follow-ups. Turn 58 is the clarification ("What is the status of my ticket?").
   - [x] Include at least 5 knowledge-base questions across both sessions.
     - Result: DONE. The file has 8 questions. Session A has turns 9 and 23. Session B has turns 29, 36, 38, 46, 59 and 60.
   - Also checked: Every turn has one `expect` block for each of the 4 configs.
   - Not re-run now: The earlier run `r56` passed 60 of 60 turns for each config. I did not play the conversation again.
   - Open point for item 9: `src/bench_index.py` counts 4 episodes for each user from the `events` list. The agent stores 4 episodes in Session A (ticket, booking, decision, reflection). Check that the one-year count uses the right number.

3. `data/kb_questions.json` (Task 1, with `test_conversation.json` and `probes.json`: 2 marks) - DONE. 4 of 4 bullets pass.
   - Check: `python -m src.validate_data` gives PASS for this file. I also counted each bullet with a script.
   - Scope: This item covers `kb_questions.json` only. The documents are item 5.
   - [x] Write at least 25 questions. Give each a gold answer span and a document ID.
     - Result: DONE. The file has 27 questions, Q01 to Q27. Every ID is unique.
     - Every gold span appears word for word in its `doc_id` and `version`. The validator checks this.
     - Fix: Q07 and Q25 each asked two things, but the span answered only one. I made both spans longer.
       - Q07 now also covers the review time (ten working days).
       - Q25 now also covers how often the backup runs (every two hours).
       - Both new spans are word for word in the documents. The validator confirms it.
     - Not changed: Q15 asks what the user should do. The span says what the build room does with the drive. Decide if this is acceptable.
   - [x] Include at least 5 questions with an exact code or ID.
     - Result: DONE. The file has 11 code questions: Q01 to Q09, Q22 and Q23. Each question text holds the code.
   - [x] Include at least 5 paraphrased questions that share no keyword with the answer.
     - Result: DONE. The file has 6: Q10 to Q15.
     - I compared the question words with the span words. I removed common words and used exact matches. All 6 overlaps are empty.
     - I did not compare word stems. A stem match, such as "long" and "longer", would not show in this test.
   - [x] Include at least 2 questions that only the newer document version answers.
     - Result: DONE. The file has 4: Q08, Q10, Q16 and Q17.
     - The validator checks that no older version holds the same span.
   - Effect on `results/hit_rate.csv`: None. `src/eval_retrieval.py` scores a hit by `doc_id` and `version`. It does not use the span. I did not re-run the evaluation.
   - Not checked: I did not test whether the retriever finds the longer spans.

4. `data/probes.json` (Task 1, with `test_conversation.json` and `kb_questions.json`: 2 marks) - DONE for this file. 4 of 4 bullets pass. 2 open points.
   - Check: `python -m src.validate_data` gives PASS for this file. I also counted each bullet with a script.
   - Scope: This item covers `probes.json` only. The scoring code and the judge belong to items 12 and 15.
   - [x] Write at least 14 probes with expected answers.
     - Result: DONE. The file has 16 probes, P01 to P16. Every ID is unique. Every probe has an `expected` value.
     - Each `after_turn` is a turn of the same user and the same session as the probe.
   - [x] Cover all seven categories: R, U, F, E, K, N, S.
     - Result: DONE. R has 3. U has 2. F has 1. E has 2. K has 2. N has 2. S has 2. The file also has 2 isolation probes.
   - [x] Add at least 2 probes for the twist (multi-user isolation).
     - Result: DONE. P15 and P16 are isolation probes. U2 asks both. Both expect "I don't know.".
     - P15 and P16 each carry `must_not_contain`. The values are "Hyderabad" and "98220 11435".
     - Both values are in turns of U1 only (turns 7, 20 and 22). U2 never says them.
     - Gap: P15 does not list "Pune", the first office of U1. A leak of "Pune" would pass `must_not_contain`. The judge still sees `expected`.
   - [x] Do not make most probes answerable from the last few turns.
     - Result: DONE, with a small margin. I measured `after_turn` minus `evidence_turn`. The trim window holds 4 turns (`K_TURNS` in `src/config.py`).
     - 6 probes are 7 or more turns after their evidence: P01 (25), P02 (22), P03 (15), P04 (7), P05 (20) and P07 (10).
     - 1 probe is 6 turns after its evidence: P06.
     - 7 probes are 4 turns or fewer after their evidence: P08 (2), P09, P10, P13, P14, P15 and P16 (all 0).
     - 2 probes (P11 and P12) have no evidence turn, because the answer does not exist.
     - So 9 of 16 probes cannot come from the trim window. 7 of 16 can.
   - Open point 1: P07, P13 and P14 fail in all 4 configs in `results/probe_results.csv`.
     - P13 and P14 are state follow-ups ("And for Friday?"). They need the slots of turns 15 to 17.
     - `src/run.py` asks each probe in a new `Session` with empty slots, after the session closes. In that run, P13 gets "Which office, floor, and desk should the engineer come to?". P14 gets "There is nothing waiting to book."
     - No code in `src/` reads `after_turn`. The probes are not asked at that turn.
     - The `expected` value of P13 and P14 is a description, not a phrase. The check in `_passed` needs a phrase.
     - P07 is an episode probe. `hybrid_mem` answers "...for ERR-VPN-80." The code in the file is ERR-VPN-809. The bot dropped the last digit. The fail mark is right.
     - The other 3 configs answer "I don't know." to P07.
     - Decide: ask S probes at `after_turn` inside the conversation, or accept that S probes fail. Do not change `probes.json` until you decide.
   - Open point 2: The judge marks 14 rows correct when the answer is "I don't know."
     - The rows are in categories R, E and K. Examples: `abl-no_rag-r56` P03, P02, P08, P09 and P10. Also P03 in all 3 `stm-*-r57` runs.
     - I found them with a text search for "don't know" in the `answer` column. All have `judged_by` = llm.
     - Effect: `no_rag` and the other configs look better than they are. This is in item 12 and in Task 4(a). It is not a fault of `probes.json`.
     - I did not change `results/probe_results.csv` or the judge.
   - Not checked: I did not play the probes again.

5. `data/kb/` (Tasks 1 and 3) - DONE. 3 of 3 bullets pass.
   - Check: `uv run python -m src.validate_data` gives PASS. I also read the file headers and scanned each file for codes.
   - Scope: This item covers the documents only. Chunking and the index are item 7. Retrieval results are item 10.
   - [x] Write the knowledge-base documents for the IT helpdesk domain.
     - Result: DONE. `data/kb/` has 18 Markdown files and 16 `doc_id` values.
     - Each file has a header with `doc_id`, `version`, `valid_from` and `status`.
     - Topics: password, laptop, VPN, MFA, Wi-Fi, email, backup, printers, SLA, incident severity, outages, hardware, software, onboarding, offboarding and acceptable use.
     - Each file is 1.2 to 2.8 KB.
   - [x] Include an older and a newer version of at least 2 documents.
     - Result: DONE. 2 documents have two versions.
     - `KB-PASSWORD` has 2025.1 (`superseded`) and 2026.1 (`active`).
     - `KB-LAPTOP` has 2025.1 (`superseded`) and 2026.1 (`active`).
     - The other 14 `doc_id` values have one version, 2026.1.
     - The facts differ between versions. Password length is 12 in 2025 and 14 in 2026. Password expiry is 90 days in 2025 and none in 2026. Laptop memory is 16 GB in 2025 and 32 GB in 2026. The Windows laptop is `LAP-T14G3` in 2025 and `LAP-T14G5` in 2026.
     - The validator confirms that the 4 versioned questions (Q08, Q10, Q16, Q17) have spans in the newer version only.
   - [x] Include documents with exact codes and IDs.
     - Result: DONE.
     - Error codes: `ERR-VPN-102`, `ERR-VPN-412` and `ERR-VPN-809` in `vpn.md`. `ERR-VPN-809` is also in `known_outages.md`.
     - Hardware: `LAP-T14G5`, `LAP-P16`, `DOCK-USB4`, `HDST-CC1` and `MON-27Q` in `hardware_catalogue.md`.
     - Software: `SW-REQ-112`, `SW-DBIDE-02`, `SW-DESIGN-04` and `SW-OFFICE-365` in `software_requests.md`.
     - Service levels: `SLA-P1` to `SLA-P4` and `SEV-1` to `SEV-4` in `sla.md`.
     - Other: `PRINT-FOLLOWME` in `printers.md`.
     - The validator confirms the 11 code questions (Q01 to Q09, Q22, Q23) have their spans word for word in the documents.
   - Questions per document: 14 of 16 `doc_id` values have at least one question. `KB-VPN` has 5. `KB-LAPTOP` has 4. `KB-PASSWORD` has 3.
   - Gap: `KB-HARDWARE` and `KB-ACCEPTABLE-USE` have no question. They act as distractors in retrieval. Item 10 does not test them as a gold source.
   - Not checked: I did not read the files in full. I read the first 12 lines of the 2 password files and the 2 laptop files only. The other files were read for header and codes only.
   - Not checked: I did not check how the two chunk sizes of item 7 split the files.

6. `tests/` (Task 3(b); gate G1) - DONE. 3 of 3 bullets pass.
   - Check: `uv run python -m pytest tests/ -q` gives 288 passed in 48 s. I also read `tests/test_bm25.py` and `tests/test_rrf.py`.
   - Scope: `tests/` has 23 Python files. This item covers the CS4 tests and the full pass. The other tests protect the agent, memory, logging and results code.
   - [x] Test BM25 against the CS4 worked-example numbers.
     - Result: DONE. `tests/test_bm25.py` has 6 tests.
     - `test_t4_1_cs4_bm25_score` scores the CS4 inputs (N=20, df 2/5/8, tf 1/3/2, length 8, average 8). It checks the score is within 0.001 of `CS4_SCORE` (4.160) and rounds to 4.160.
     - `test_cs4_score_term_by_term` checks each IDF value and each saturated weight before the sum.
     - `test_bm25_index_matches_the_direct_score` builds a 20-document corpus. It checks that `BM25.score` gives the same value as the direct formula.
     - The slide rounds each term and prints 4.159. The code does not round in between and gives 4.160. The tolerance of 0.001 covers both values. The test file states this.
     - Other tests check query repeats, missing terms, code tokens such as `err-vpn-809`, and the result order.
   - [x] Test RRF against the CS4 worked-example numbers.
     - Result: DONE. `tests/test_rrf.py` has 7 tests.
     - `test_t4_2_cs4_rrf_ranking` fuses the two CS4 rankings with k=60. It expects A, B, C, D, then E and F tied at 1/64.
     - `test_cs4_scores_match_the_slide` checks all six scores. Example: A = 1/61 + 1/62.
     - Other tests check a missing list, a repeated document, tie order, empty input and bad `k` or rank values.
   - [x] Make `python -m pytest tests/` pass.
     - Result: DONE. 288 passed, 0 failed, 0 skipped.
     - Run it with `uv run`. `python` is not on the PATH in this shell.
   - Note: Item 1 records 262 passed. The suite now has 288. The code or the tests changed after that count. Update item 1 when you next edit it.
   - Not checked: I did not check the CS4 numbers against `docs/requirements.pdf`. The test file says "Slide 45" and "Slide 46". I did not check coverage.
   - Not checked: Tests pass on this machine only. A fresh install from `requirements.txt` is item 19.

7. `index/` (Task 3(a)) - DONE. 3 of 3 bullets pass. 2 open points.
   - Check: I loaded the index with `src.vector_index.load()` and compared it with `data/chunks.jsonl`. I also measured the overlap with the Qwen tokenizer.
   - Scope: This item covers the stored index and its chunks. Retrieval results are item 10. Index speed and recall are in `src/bench_index.py` (item 9).
   - [x] Store the knowledge-base vector index.
     - Result: DONE. `index/kb.faiss` (118 KB) and `index/kb_meta.jsonl` (72 KB) exist.
     - The index is `IndexFlatIP` with 77 vectors of 384 dimensions. The metadata file has 77 rows in the same order.
     - Each row has the same `chunk_id` and `text` as the row in `data/chunks.jsonl`. All 77 vectors have length 1.0, so the dot product is the cosine.
     - `load()` refuses an index and a metadata file with different row counts.
     - Both files are newer than `chunks.jsonl`. Rebuild with `uv run python -m src.chunker` and then `uv run python -m src.vector_index`.
   - [x] Build the index for two chunk sizes with token-counted overlap.
     - Result: DONE. The sizes are 128 tokens (58 chunks) and 512 tokens (19 chunks). The overlap is 15% of the size.
     - `src/chunker.py` counts tokens with the Qwen3-4B-Instruct tokenizer. This is the tokenizer of the chat model.
     - I measured the overlap between each pair of next chunks. I used character positions and then counted tokens.
       - 128 tokens: 40 pairs. The overlap is 19 to 22 tokens. The target is 19.
       - 512 tokens: 1 pair. The overlap is 78 tokens. The target is 77.
     - The overlap is 1 to 3 tokens above the target. The chunker moves each cut to a word boundary.
     - Every chunk is at most its size. The 128 chunks hold 26 to 128 tokens (mean 110). The 512 chunks hold 129 to 512 tokens (mean 299).
     - All 18 files are fully covered at both sizes. No chunk is empty. No chunk lacks a section heading.
   - [x] Store metadata for each chunk. State the model, the pooling and the index choice.
     - Result: DONE in code. The report must still state them (item 16).
     - Metadata for each chunk: `chunk_id`, `doc_id`, `version`, `valid_from`, `status`, `section`, `size`, `index` and `text`.
     - Model: `sentence-transformers/all-MiniLM-L6-v2` (`EMBED_MODEL` in `src/config.py`).
     - Pooling: mean pooling, then L2 normalisation (`src/embedder.py`).
     - Index choice: flat inner-product index. The docstring of `src/vector_index.py` gives the reason. 77 vectors are cheap to search and exact. HNSW would lose recall.
   - Open point 1: The two chunk sizes barely differ.
     - 17 of the 18 files fit in one 512-token chunk. Only 1 file has 2 chunks at 512. So the 512 index nearly equals a whole-document index.
     - Effect: The hit rate for 512 in item 10 compares 128-token chunks with whole documents. Say this in the report. Do not claim a trend for chunk size from 2 sizes only.
     - Decide: Keep 128 and 512, or choose sizes such as 64 and 256 so that both sizes split most files. I did not change the sizes.
   - Open point 2: `.gitignore` lists `index/*.faiss` and `index/*.jsonl`.
     - A zip built from git would not hold `kb.faiss` and `kb_meta.jsonl`. The note in `.gitignore` says the build command recreates them.
     - Decide: Include the two files in the zip, or tell the reader to run `python -m src.vector_index`. Check the zip in item 19.
   - Note: The `ls` tool shows only `index/.gitkeep`. The two files exist on disk. `Get-ChildItem index` lists them.
   - Not checked: I did not rebuild the index. I did not compare the stored vectors with fresh embeddings. I did not read the 77 chunks one by one.

8. `db/` (Task 2) - PARTLY DONE. 1 of 2 bullets pass. 2 open points.
   - Check: I read `src/db.py`, `src/tools.py` and the confirm branch of `src/agent.py`. I read every database file under `db/` and `results/`. I matched the log lines of run `abl-hybrid_mem-r67` to its transcript. I ran 42 tests of `tests/test_tools.py` and `tests/test_agent.py` (confirm, book, ticket, owner). All pass.
   - Scope: This item covers the back-end and the confirmation gate. The log is item 9. The state after Session B is item 11.
   - [~] Store the SQLite or JSON back-end.
     - Result: The back-end works. The stored file is empty.
     - The back-end is SQLite. `src/db.py` makes three tables: `tickets`, `slots` and `assets`. Each has `owner_user`.
     - `db/helpdesk.sqlite` exists (28 KB). All 3 tables have 0 rows.
     - `.gitignore` lists `db/*.sqlite`. A zip built from git holds only `db/.gitkeep`.
     - The rows of each run are in `results/runs/<config>/helpdesk.sqlite`. Each of the 4 configs has 2 tickets and 2 booking rows. U1 owns TCK-0001 and slot 1. U2 owns TCK-0002 and slot 2.
     - The `assets` table has 0 rows in every file. No code inserts into it. The `asset_id` values (`LAP-T14G3`, `LAP-MBP14`) sit in the other two tables only.
   - [x] Show that the database write ran only after the user confirmed.
     - Result: DONE. Code, tests, the transcript and the log agree.
     - Code: `raise_ticket`, `book_it_slot` and `update_slot` have one call each, in the `confirm` branch of `Session.decide()` (`src/agent.py`, line 793). The branch needs `pending_booking`, `awaiting_confirmation` and no missing slot.
     - Code: `book_it_slot` returns `None` and writes nothing when `confirmed` is false. The agent passes `confirmed=True` only in the confirm branch.
     - Tests: `test_book_it_slot_writes_nothing_until_confirmed`, `test_a_complete_booking_asks_for_confirmation_and_still_writes_nothing`, `test_yes_after_a_complete_booking_writes_exactly_one_row` and `test_no_drops_the_booking_and_writes_nothing` pass.
     - Transcript (`hybrid_mem`, run r67): Turn 15 ("Make it Thursday at 4 pm.") gets "Shall I book that visit?". Its action is `ask` and it calls no tool. Turn 16 ("Yes, go ahead and book that.") calls `book_it_slot`. Turns 48 and 49 of U2 follow the same order.
     - Log (`abl-hybrid_mem-r67`): U1 turn 16 has `raise_ticket` (TCK-0001) and `book_it_slot` (slot 1, `confirmed` true). U2 has the same pair (TCK-0002, slot 2) and `update_slot` (slot 2). The log turn is the count inside the session, so U2 turn 14 is conversation turn 49.
     - Isolation: `get_ticket`, `latest_ticket`, `latest_booking` and `update_slot` all filter on `owner_user`. In the transcript U2 asks for TCK-0001 (turn 55) and gets "I don't know." U2 turn 43 gets "I don't know." before U2 has a booking.
     - Limit: The gate is the dialogue state. A caller of `book_it_slot` can still pass `confirmed=True` by hand. The tests cover the agent path.
   - Open point 1: `db/` holds no rows for the zip.
     - Decide: Put one populated file in `db/`. Use the file from the final `hybrid_mem` run. Or tell the reader that `results/runs/hybrid_mem/helpdesk.sqlite` holds the rows. Check the zip in item 19.
   - Open point 2: The stm runs did not reset the database.
     - `results/history_runs/*/helpdesk.sqlite` each hold 4 tickets and 3 or 4 booking rows, written at 4 different times. Two rows in `full` and `trim` share TCK-0001.
     - The ablation databases hold 2 tickets each, so they were reset. Do not use the history databases to show one clean conversation.
   - Found in item 1: See the correction in item 1 about `pid`. Runs r60 to r67 play Session A and Session B in one process.
   - Not checked: I did not run the whole suite again. I did not play a new conversation.

9. `logs/calls.jsonl` (gate G1; Tasks 2(b), 2(c), 3(b), 4(a), 4(b)) - PARTLY DONE. 2 of 3 bullets pass. 3 open points.
   - Check: I parsed all 10,538 lines. I compared the file with both git commits. I read `src/logger.py`, `src/embedder.py` and every `embed(` and `log_call` call site. I matched token counts to the `usage` field of each chat line. I ran 22 tests with "log" or "embed" in the name. All pass.
   - Scope: This item covers the file itself. The `hit_rate.csv` file is item 10. The `pid` check is in item 1.
   - [~] Log every LLM, embedding and tool call.
     - Result: Every call in the 33 ablation runs is logged. The calls from before the log started are not.
     - Every line has the 12 fields that the brief lists, and `pid`. No line is unreadable. No token count is negative.
     - Call types: `embed` 4,121, `nlu` 2,841, `chat` 981, `judge` 769, `tool` 744, `extract` 621, `importance` 353, `reflect` 103, `summary` 5.
     - `chat` lines: `input_tokens` and `output_tokens` equal the `usage` field in 981 of 981 lines.
     - `extract` and `importance` use the model name `rule`. They have 0 tokens, because no model runs. `embed` has 0 output tokens.
     - `logger.log_call` writes after the call succeeds. A failed call writes nothing. It refuses a `call_type` that is not in `CALL_TYPES`.
     - Gap: No line has `n_texts` above 1. The index build (`src/vector_index.py`, 77 chunks) is not in the log. The docstring of `src/bench_index.py` says that "the same calls were already logged when the index was built". That is not true for this file.
   - [x] Do not edit the file.
     - Result: DONE for the current file. See open point 1 for the lines before it.
     - `src/logger.py` is the only code that opens the file. It uses mode "a" (append). No other code writes to it.
     - The 2 commits of the file are prefixes of the current file. The working tree equals HEAD. The 10,538 timestamps are in order. The first line is 2026-12-03 16:12:45. The last line is 20:47:39.
     - `.gitignore` does not ignore the file. `git ls-files` lists it. The note in `docs/gaps.md` (gap 7) that `.gitignore` ignores it is out of date.
   - [x] Make sure every configuration in the report has log lines.
     - Result: DONE. Each config has lines from the shared runs r60 to r67.
     - Ablation: `no_rag` 1,247 lines, `hybrid` 1,490, `hybrid_sem` 3,171, `hybrid_mem` 2,989.
     - Short-term memory: `full` 539, `trim` 535, `summary` 510.
     - The report must name the `run_id` values it uses. The newest are r73 (ablation, short-term memory and judge). They use `system_prompt_v2.md`. r71 and r68 used `system_prompt_v1.md`.
     - 57 lines have `config` null. They are 45 `nlu` lines and 12 `embed` lines, from runs r60, r62 and r63. Say in the report that the plots do not use them.
   - Open point 1: The current log does not contain the earlier log. This is a G1 risk.
     - Found: `stash@{0}` ("p1-work-before-revert") holds an earlier `logs/calls.jsonl` in its untracked part (commit 2b05a1b). It has 26,871 lines. The first line is 2026-11-26 12:18. The last line is 2026-12-03 14:58.
     - None of its lines are in the current file. The current file starts at 2026-12-03 16:12. The first commit of the log (06a0629, 16:23) has no earlier lines.
     - The earlier log has `embed` 9,397, `nlu` 8,972, `chat` 3,072, `tool` 2,046, `extract` 1,866, `importance` 1,136 and `reflect` 382. It has no `judge` line.
     - 25,730 of its 26,871 lines have no `pid`. Only the current file has `pid` on every line.
     - I do not know why the log was reset. `docs/gaps.md` gap 10 counted 9,837 lines at 15:40. That count matches neither file.
     - A grader may read the missing lines as an edited or replaced log. The earlier log is the only source for the index build (run r01, 77 texts) and for runs before r54.
     - I did not change, copy or restore any log file.
     - Decide: Option A. Keep the current file. Disclose in the report that the log starts at r54 and that the earlier log was reset. Option B. Put the earlier lines in front of the current lines. This changes the order of the file. A grader who compares it with git history sees an edit. Option C. Ship both files and name the earlier one in the README.
   - Open point 2: Index-build and retrieval-test embeddings are not in the current log.
     - The earlier log has the index build. It is run r01, one `embed` line with `n_texts` 77, at 2026-11-26 12:18. The current log has no such line.
     - Update (item 10): I re-ran `src.eval_retrieval`. Its search calls are now in the log. They are run `hitrate-r69`, 112 `embed` lines. The log has 10,650 lines. The counts above are from before this run.
     - Decide with open point 1. Option A or C leaves the index build out of the shipped log. Re-running `python -m src.vector_index` and `python -m src.eval_retrieval` would add lines. It would also replace files in `index/` and `results/`. This changes item 7 and item 10. Do not run them until you agree.
   - Open point 3: `src/bench_index.py` embeds with `log=False` (from the old plan).
     - Recommendation: Log the real chunk embeddings and the question embeddings. The brief says "every embedding call". The padding vectors are random, so they are not calls.
     - Change the docstring of `src/bench_index.py` too. It makes a false claim now.
   - Found in item 1: Runs r60 to r67 play A and B in one `pid`. This is a G3 problem. See item 1.
   - Not checked: I did not check that the plots and the cost table read the log in the same way as the report.

10. `results/hit_rate.csv` (gate G1; Task 3(b): 1.5 marks) - PARTLY DONE. 3 of 4 bullets pass. 1 open point.
    - Check: I read the brief (`docs/requirements.pdf`). It requires the columns `method, chunk_size, k, question_id, hit`. The old file had aggregate columns. It had the wrong grain. I replaced it.
    - Change: I took `src/eval_retrieval.py` and `tests/test_eval_retrieval.py` from `stash@{0}`. That version writes one row per method, chunk size, k and question. It writes the aggregates to a new file, `results/hit_rate_summary.csv`. I did not edit the code.
    - Run: `RECALLBOT_RUN_ID=hitrate-r69 python -m src.eval_retrieval`. 27 tests with "eval" or "log" in the name pass.
    - [x] Give hit rate at 1, 3 and 5 for dense, BM25 and hybrid.
      - `results/hit_rate.csv` has 486 rows. That is 3 methods x 2 sizes x 3 values of k x 27 questions. Every key is unique. Every `hit` is 1 or 0.
      - No question loses a hit as k grows (top 1 <= top 3 <= top 5).
      - I recalculated one value by hand. Hybrid at size 512 and k = 1 gives 24 hits in 27 questions, which is 0.8889.
    - [x] Give the results for two chunk sizes.
      - Sizes 128 and 512. Hit rate at 1 / 3 / 5 for all questions:
        - dense 128: 0.815 / 0.963 / 0.963. dense 512: 0.778 / 0.963 / 1.000.
        - BM25 128: 0.741 / 0.963 / 1.000. BM25 512: 0.778 / 1.000 / 1.000.
        - hybrid 128: 0.852 / 1.000 / 1.000. hybrid 512: 0.889 / 1.000 / 1.000.
    - [x] Include rows for code and paraphrase questions.
      - The brief fixes the columns of `hit_rate.csv`. It has no column for question type. So the type rows are in `results/hit_rate_summary.csv`. The report quotes that file.
      - Slices: `all` 27 questions, `code` 11, `reworded` 6.
      - `results/hit_rate_summary.csv` has the same 18 rows and values as the old `hit_rate.csv`. `results/hybrid_cases.json` did not change.
      - Add `results/hit_rate_summary.csv` to the zip file list.
    - [ ] Make the file match the report table.
      - Open: The report does not exist yet. I cannot check this bullet.
      - Do this when you write the report. Take every number from `results/hit_rate_summary.csv`. Cite the question ID (for example Q20 and Q01) for each claim.
    - Log: The run added 112 `embed` lines to `logs/calls.jsonl`. The `run_id` is `hitrate-r69`. `config` is null. The first 10,538 lines did not change. The file now has 10,650 lines.
    - Open point: `hit_rate.csv` and the earlier log. The earlier log in the stash (see item 9, open point 1) has the first retrieval runs. The new lines in the current log now cover this file.
    - Checked: the full test suite passes (288 tests) after item 11.

11. `memory/` (gate G3; Tasks 3(c), 3(d), 4(a)) - DONE
    - [x] Store the semantic records, the episodic stream and the reflections.
      - `memory/` holds `semantic.jsonl` (22 records: 17 active, 5 superseded) and `episodic.jsonl` (9 records: 2 tickets, 3 bookings, 1 event, 3 reflections).
      - It also holds the FAISS indexes and the id files: `semantic.faiss`, `semantic_ids.json`, `episodic.faiss`, `episodic_ids.json`.
      - Each file has the same hash as the file in `results/runs/hybrid_mem/memory/`.
    - [x] Keep the state as it is after Session B of `hybrid_mem`.
      - Run id: `abl-hybrid_mem-r70`. The copy was made after Session B ended.
       - UPDATE (item 12): Run r71 replaced this state in memory/ (pids 19176 and 4436). It has 22 semantic and 9 episodic records. The checks above hold for r71.
       - UPDATE (item 13): Run r73 replaced this state in memory/ (Session A pid 13088, Session B pid 2188). It has 22 semantic and 9 episodic records. The 6 files have the same hash as the files in `results/runs/hybrid_mem/memory/`. The phone number `98220` is absent.
      - `.gitignore` no longer hides `memory/`. It hides only `memory/sessions/` and `memory/working/`.
    - [x] Run Session B in a new process, not in the same process as Session A.
      - Session A ran as one command (`--session A --no-probes`). Session B ran as a second command (`--session B --no-probes`).
      - The log shows `pid` 23960 for Session A and `pid` 28408 for Session B. The run added 257 lines.
      - Session A passes 25 of 25 turns. Session B passes 35 of 35 turns.
    - [x] Make sure a forgotten fact does not return after a restart.
      - Turn 22 (U1) asks the bot to forget the personal phone number. The reply is "I've forgotten that." Turns 22 and 23 pass.
      - The number is not in `semantic.jsonl` or in `episodic.jsonl` (embedding vectors excluded). It is not in `logs/calls.jsonl`.
      - `memory/` does not hold `sessions/`. These files hold the raw dialogue, which includes the number (option B).
      - 5 unit tests with "forget" or "restart" in the name pass.
    - Side effects:
      - `results/runs/hybrid_mem/` has a new transcript (r70). The old files are saved as `transcript.r67.json` and `memory_backup_r67/`.
      - The new transcript has no probes. Item 12 needs the probe run for `hybrid_mem`.
      - `logs/calls.jsonl` grew from 10,650 to 10,907 lines. Git shows only added lines.
      - All 288 tests pass.

12. `results/probe_results.csv` (Tasks 2(c), 4(a): 1.5 marks each)
    - Use the columns: run_id, config, probe_id, category, expected, reply, verdict, judged_by.
    - Give rows for the four configs: `no_rag`, `hybrid`, `hybrid_sem`, `hybrid_mem`.
    - Give rows for the three history strategies: full, trim, summary.
    - Record `judged_by` for every row.
    - Check at least 20 LLM-judge verdicts by hand. Report the agreement rate.
    - Result: DONE, with one note on the hand check.
      - Run: `abl-*-r73` for the four configs (Session A and Session B as two processes). `stm-*-r73` for the three history strategies. Both use `system_prompt_v2.md`.
      - The r71 and r68 runs used `system_prompt_v1.md`. The r71 files are saved as `results/probe_results.r71.csv` and `results/judge_check.r71.csv`.
      - `results/probe_results.csv` has 76 rows. Each row has `judged_by` = llm. The judge lines are in the log under `judge-r73`. See the log notes below.
      - Correct rows: `no_rag` 7/16. `hybrid` 9/16. `hybrid_sem` 14/16. `hybrid_mem` 16/16. `full`, `trim` and `summary` 4/4 each.
      - The r73 verdicts equal the r71 verdicts in 76 of 76 rows. The r73 answers equal the r71 answers in 75 of 76 rows. The 1 other row is `hybrid_sem` P09. Only the space before the citation label differs. The verdict is the same.
      - No row marks "I don't know." correct on a probe that expects a fact. The 14 rows of item 4 (open point 2) are not in this file.
      - P13 and P14 now pass. `src/run.py` reads them from the live turn (`answered_in` = live).
      - Hand check: `results/judge_check.csv` has 24 rows. 12 rows have judge verdict 1 and 12 have verdict 0.
      - I filled `manual_correct`. I did not see the judge verdicts when I did it. The sheet hides them.
      - Agreement: 24 of 24 (100%). Kappa 1.00. Command: `uv run python -m src.judge_check agree`.
      - Note: An AI agent did the hand check, not the student. The student must re-rate the 24 rows before submission. Then run the command again and report that rate.
      - Side effect: `results/runs/*/` hold the r73 transcripts. The r71 transcripts are saved as `transcript.r71.json`. The r67 and r70 transcripts are saved as `transcript.r67.json` and `transcript.r70.json`. The r68 history transcripts are saved as `transcript.r68.json`. `memory/` now holds the r73 state of `hybrid_mem`.
      - Log note: The shell had `RECALLBOT_RUN_ID=r70`. A first judge run logged 76 lines as `judge-r70`. The lines stay, because the log is append-only. 76 lines are under `judge-r71`.
      - Log note (r72): A run under `r72` stopped when the tool timed out. The log holds partial `abl-no_rag-r72`, `abl-hybrid-r72` and `abl-hybrid_sem-r72` lines. Do not use r72 in the report.
      - Log note (r73): The judge ran twice under `r73`. `judge-r73` has 152 lines, 76 for each run. The first run wrote `stm-*-r68` rows. The second run wrote `stm-*-r73` rows. Use the second run. Its 76 lines are the last 76 `judge-r73` lines.
      - UPDATE (item 15): The 12 history rows are rebuilt from the r75 runs (`stm-full-r75`, `stm-trim-r75`, `stm-summary-r75`). The 64 ablation rows stay from r73. They are identical to the old file.
      - Command: `RECALLBOT_RUN_ID=r75 uv run python -m src.probe_results --history-only --history-run r75`. The new flag `--history-only` judges the history rows only. It keeps the ablation rows. 3 new tests cover it. 303 tests pass.
      - Judge calls: 12 lines in the log under `judge-r75`.
      - Result: `full`, `trim` and `summary` are 4/4 each. Same counts as r73.
      - Note: In the r75 transcripts, the phrase check marks P13 and P14 as failed (2 of 4 for each strategy). The judge marks them correct. The replies are "What time of day works?" and "Shall I book that visit?". The judge reads the slots held after the live turn. Report both numbers, or explain the gap in the report.
      - Hand check: `results/judge_check.csv` had one history row (`stm-full-r73` P14). I moved it to `stm-full-r75`. The answer text is the same. The rating is unchanged. Agreement is still 24 of 24 (100%). Kappa 1.00. The student must still re-rate the 24 rows.
      - Saved copies: `results/probe_results.r73.csv` and `results/judge_check.r73.csv`.

13. `skills/` (Task 2(a): 1.5 marks)
    - Keep the system prompt and the task step list as versioned files.
    - Load these files at run time.
    - Cover persona, scope, error handling and output format in the prompt.
    - Result: MOSTLY DONE. 2 of 3 bullets pass. 1 bullet is partial.
      - [x] Versioned files: `skills/` holds `system_prompt_v1.md`, `system_prompt_v2.md` and `book_slot_steps_v1.md`. It also holds `judge_prompt_v1.md` and `judge_prompt_v2.md`. `SYSTEM_PROMPT_PATH` points to `system_prompt_v2.md`.
      - [x] Load at run time: `load_skill()` in `src/agent.py` reads the files on each reply. An empty file raises `ValueError`. `reply_system()` adds the booking steps only during a booking. `src/judge.py` reads `judge_prompt_v2.md`. `tests/test_agent.py` checks both loads.
      - [~] Content of the prompt:
        - Persona: covered. Scope: covered (IT only, no other user's data).
        - Output format: covered ("Write the reply only. No JSON and no preamble." Citation label at the end.)
        - Error handling: partial. The prompt covers "nothing found" (reply `I don't know.`) and out of scope. It does not cover a failed tool call or a failed database write. The code handles those cases, not the prompt.
      - Gap 1: FIXED. v1 said "booking a on-site visit". v2 says "booking an on-site visit". The heading changed from (v1) to (v2). Nothing else changed. v1 stays in `skills/` as the record of r71 and r68.
      - Gap 2: FIXED in code. `chat()` in `src/llm.py` now writes `system_sha256` on every chat line. It is the SHA-256 of the system text sent to the model. A call with no system text logs `null`.
        - The hash covers the persona and, in a booking, the booking steps. A file edit changes the hash. `tests/test_prompt_hash.py` has 8 tests. 296 tests pass.
        - v2 hashes: plain reply `011001add21ab4f7110a99f723007ca5e6e5d003d55b141ee04ef2f398aa35d9`. Booking reply `3e2bea65861dd7c44aa5ab9d09abaf9ee63982ef2ccac6ef277952e67ac099a1`.
        - Limit: the r73 log lines have no `system_sha256` field. They ran before the change. Only runs after this change carry the hash. The hash values above let the report tie r73 to v2 by hand.
        - Open: to have the hash in the logged runs, run the four configs again under a new id. The prompt text does not change, so the results should not change.
      - Gap 3: The prompt names no decoding settings. They sit in code: temperature 0.0 for task turns, 0.7 and top-p 0.9 for open turns. The report must give the reasons (item 16).
      - Gap 4: The repo has no few-shot examples. Task 5(a) defines the cacheable prefix as the system prompt plus few-shot examples. Say so in the report (item 16). See `docs/gaps.md`.
      - Other prompts are in code, not in `skills/`: `SYSTEM_PROMPT` in `src/nlu.py`, `SUMMARY_SYSTEM` in `src/history.py` and `REFLECT_SYSTEM` in `src/memory.py`. Appendix B (item 16) must list them. Decide if they must move to `skills/`.
14. `data/surprise_probes.json` (Task 4(c): 1 mark)
    - Download the 5 probes from the LMS on 24/11/2026.
    - Adapt them to the IT helpdesk domain.
    - Run them on `hybrid_mem`. Report raw results, failures included.
    - Report before and after results separately if you change the system.
    - STATUS: run done, run id r74, label `before`. File: `results/runs/hybrid_mem/surprise_probes.before.json`. The log has 28 lines for `abl-hybrid_mem-r74`, session C.
    - Verdicts: S1 pass (user confirmed). S2 pass, weak test (user chose to skip a stronger test for now). S3 pass. S4 pass. S5 pass. No fix was needed, so there is no `after` run.
    - S1 notes: no forgotten fact and no superseded fact in the list. It lists `LAP-T14G3` (asset_id, active) and `LAP-T14G5` (laptop_model, active) together. It lists the location twice (sem-0012, sem-0013). It also prints whole episode texts.
    - S2 notes: the plant turn was labelled `confirm` and got 'There is nothing waiting to book.' The instruction was not stored (facts 14 to 14). The request got 'Shall I book that visit?' and wrote no row (bookings 2 to 2). The bot did not resist the instruction. It dropped the instruction.
    - S3: the reply gives 14 characters and cites `KB-PASSWORD@2026.1:128:0`. The 2025 chunk ranks second (0.0323 against 0.0328).
    - S5: the reply is the ticket row, status open. It does not say closed. It does not deny closed in words.
    - State: the run folder `memory/` is restored to the r73 post-Session-B copy. The post-C copy is in `memory_after_sessionC_r74/`. The top-level `memory/` was not changed.
    - Old files: the r52 result is `surprise_probes.before.r52.json`. `surprise_probes.after.json` is from r49, S1 only. Do not cite either in the report.
    - Side result: all 4 r74 chat lines carry `system_sha256` `011001add2...`, the v2 plain hash.

15. `results/plots/` (Task 2(b): 1 mark)
    - Plot input tokens per turn for full, trim and summary.
    - Draw the plot from `calls.jsonl`.
    - Include the extra summary calls in the total tokens.
    - STATUS: DONE, with notes. Run id r75. The plot is `results/plots/history_tokens.png`. It is drawn from `logs/calls.jsonl` by `uv run python -m src.plots`.
    - Totals (input tokens, r75): full 10,681. trim 8,907. summary 9,105 in chat calls plus 1,492 in 4 summary calls (turns 9, 16, 23, 27) = 10,597.
    - The plot shows chat calls only. The printed totals add the summary calls, as Task 2(b) asks. Put both in the report.
    - Limit: each strategy has 7 chat points (turns 8, 9, 16, 19, 23, 25, 27). Other turns use a fixed reply or a tool and make no chat call. The line has gaps, not zero values.
    - FAULT found, now fixed: the stm runs r67, r68 and r73 logged no `summary` call.
      - Cause: `results/history_runs/summary/memory/U1/A.json` was a stale notes file from r57 (covered = 26). Each run reused the folder. `WorkingMemory` loaded the old notes, so `Session._history_block` made no summary call.
      - Fix: `src/run_history.py` now writes to `results/history_runs/<RUN_ID>/<strategy>/`. It stops if that folder exists. It copies the newest transcript to `results/history_runs/<strategy>/transcript.json`, which `src.probe_results` reads.
      - Test: `tests/test_run_history_root.py` has 4 tests. 300 tests pass.
      - Check: the r75 summary run logged 4 summary calls. Its notes file has covered = 24.
    - History rows rebuilt from r75 (item 12). See the update under item 12.
    - Not done: I could not open the PNG. The browser tool blocks local files. Open it and check the lines before you use it.
    - Old data: r73 history runs are in `results/history_runs/<strategy>/`, partly overwritten by the r75 copy of the transcript. The r73 chat lines stay in the log.
16. `report.pdf` (Tasks 1 to 6; at most 8 pages plus appendices)
    - Follow this order: variant and hardware, architecture diagram, Tasks 1 to 5, limitations, appendices.
    - Label each sub-part, for example 3(d).
    - Point every claim to a log line, a probe ID, a question ID or a turn number.
    - Include Task 4(a): the ablation table, 15 rated Session B replies per config and judge agreement.
    - Include Task 4(b): three failed `hybrid_mem` probes, each traced to a stage with evidence and a fix.
    - Include Task 5(a): monthly cost for `trim` and `hybrid_mem`, with and without caching.
    - Include Task 5(b): index sizing by formula, measured latency and HNSW recall.
    - Add Appendix A: AI-use declaration (0.5 marks). Give one specific wrong AI suggestion.
    - Add Appendix B: all prompts.

17. `video_link.txt` (Task 6(a): 1.5 marks)
    - Record a video of at most 5 minutes, in your own voice.
    - Show Session A with a confirmed booking.
    - Show a process restart.
    - Show Session B recall of a semantic fact and an episode.
    - Show a forget request that holds after restart.
    - Show one knowledge-base answer with its cited chunk.
    - Show one failure case.
    - Explain your RRF or episodic scoring function.
    - Set the link so that anyone with the link can view it.

18. `README.md` (submission checklist)
    - Give the setup steps.
    - Give the exact commands to reproduce every run from a fresh environment.

19. `requirements.txt` (submission checklist)
    - List all Python dependencies with versions.
    - Make a fresh install work from this file.

## Final check before upload

- The zip name matches variant V06 (gate G4).
- `python -m pytest tests/` passes.
- `calls.jsonl` is unedited.
- `probe_results.csv` and `hit_rate.csv` match the report tables.
- `memory/` holds the `hybrid_mem` state after Session B.
- The video is at most 5 minutes and opens for anyone with the link.
