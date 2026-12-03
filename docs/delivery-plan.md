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

9. `logs/calls.jsonl` (gate G1; Tasks 2(b), 2(c), 3(b), 4(a), 4(b))
   - Log every LLM, embedding and tool call.
   - Do not edit the file.
   - Make sure every configuration in the report has log lines.
   - Open: `src/bench_index.py` embeds with `log=False`. Decide if Task 5(b) needs those calls in the log.

10. `results/hit_rate.csv` (gate G1; Task 3(b): 1.5 marks)
    - Give hit rate at 1, 3 and 5 for dense, BM25 and hybrid.
    - Give the results for two chunk sizes.
    - Include rows for code and paraphrase questions.
    - Make the file match the report table.

11. `memory/` (gate G3; Tasks 3(c), 3(d), 4(a))
    - Store the semantic records, the episodic stream and the reflections.
    - Keep the state as it is after Session B of `hybrid_mem`.
    - Run Session B in a new process, not in the same process as Session A.
    - Make sure a forgotten fact does not return after a restart.

12. `results/probe_results.csv` (Tasks 2(c), 4(a): 1.5 marks each)
    - Use the columns: run_id, config, probe_id, category, expected, reply, verdict, judged_by.
    - Give rows for the four configs: `no_rag`, `hybrid`, `hybrid_sem`, `hybrid_mem`.
    - Give rows for the three history strategies: full, trim, summary.
    - Record `judged_by` for every row.
    - Check at least 20 LLM-judge verdicts by hand. Report the agreement rate.

13. `skills/` (Task 2(a): 1.5 marks)
    - Keep the system prompt and the task step list as versioned files.
    - Load these files at run time.
    - Cover persona, scope, error handling and output format in the prompt.

14. `data/surprise_probes.json` (Task 4(c): 1 mark)
    - Download the 5 probes from the LMS on 24/11/2026.
    - Adapt them to the IT helpdesk domain.
    - Run them on `hybrid_mem`. Report raw results, failures included.
    - Report before and after results separately if you change the system.

15. `results/plots/` (Task 2(b): 1 mark)
    - Plot input tokens per turn for full, trim and summary.
    - Draw the plot from `calls.jsonl`.
    - Include the extra summary calls in the total tokens.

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
