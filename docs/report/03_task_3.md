### Task 3. Retrieval and long-term memory

**3(a) Chunking and indexing.** `src/chunker.py` cuts at 128 and 512 tokens, counted with the Qwen3 tokenizer. The overlap is 15% (19 and 77 tokens). I measured 19 to 22 tokens at 128 and 78 at 512. The chunker moves each cut to a word boundary, so the overlap is 1 to 3 tokens above the target. The 128 index has 58 chunks (26 to 128 tokens, mean 110). The 512 index has 19 chunks (129 to 512 tokens, mean 299). Each chunk stores `doc_id`, `version`, `valid_from`, `status`, `section` and `chunk_id`. The model is all-MiniLM-L6-v2 with mean pooling and L2 normalisation, so the inner product is the cosine. I chose a flat index. 77 vectors take microseconds to search and a flat index is exact. HNSW would only add a recall loss (see 5(b)). **Limit:** 17 of 18 files fit in one 512-token chunk. The 512 index is nearly a whole-document index. Do not read a trend in chunk size from these two sizes.

**3(b) Dense, BM25 and hybrid.** Own BM25 (`k1` 1.2, `b` 0.75) and own RRF (`k` 60, top 20 of each list). `tests/test_bm25.py` reproduces the CS4 score 4.160 (the slide shows 4.159 because it rounds each step). `tests/test_rrf.py` reproduces the order A, B, C, D, then E and F tied. 326 tests pass. Source: `results/hit_rate.csv` (486 rows, run `hitrate-r69`) and `results/hit_rate_summary.csv`.

<<TABLE:hit_rate>>

- **Code questions (11).** BM25 at size 512 is the only method with hit@1 = 1.00. Dense gets 0.727 at both sizes. An exact code such as `ERR-VPN-809` is one rare token. BM25 weights it by IDF. A dense vector spreads it over a sentence meaning, and a second document that also quotes the code competes.
- **Paraphrased questions (6).** BM25 gets 0.50 at hit@1 at both sizes, because the question shares no keyword with the answer. Dense gets 0.833 at 128. Hybrid reaches hit@3 = 1.00 at both sizes, where dense stays at 0.833.
- **Hybrid fixed Q20** ("Is printing to a home printer supported while the VPN is connected?", size 128). Dense ranks `KB-VPN@2026.1:128:4` first (0.6448) and `KB-PRINTERS@2026.1:128:1` second (0.6426). BM25 ranks `KB-PRINTERS@2026.1:128:1` first (16.83). Hybrid ranks `KB-PRINTERS@2026.1:128:1` first (0.03252), then `KB-VPN@2026.1:128:4` (0.03227). BM25 matched the word "printer" and its rank 1 lifted the document.
- **Hybrid did not fix Q01** ("What does ERR-VPN-809 mean?", size 512). BM25 ranks `KB-VPN@2026.1:512:0` first (2.229). Dense ranks `KB-OUTAGES@2026.1:512:0` first (0.527), and that note quotes the same code. Hybrid gives both chunks the same score, 0.03252, and the tie keeps the dense-first order. The gold document `KB-VPN` is second. The fix would be a weight on BM25 for questions that contain a code.
- **Size.** At hit@1, hybrid gets 0.852 at 128 and 0.889 at 512. At hit@3, hybrid is 1.00 at both sizes. 27 questions cannot support a claim about size.

**3(c) Semantic memory.** Extraction is a rule (`SemanticMemory.extract`). It logs `call_type` `extract` with 0 tokens and no model call. Filler turns write nothing. Source: `results/extraction_eval.csv` (22 rows from `memory/`), checked by `src.eval_memory`.

- **Recall 16 of 16.** Every planted value is in the store.
- **Precision 16 of 22 (0.727).** The 6 extra rows are `location` and `asset_id` slots that the test file does not plant: sem-0002, sem-0004, sem-0012, sem-0015, sem-0017 and sem-0018.
- **Update.** `SemanticMemory.remember` marks the old row `superseded`. Office: sem-0005 (Pune, turn 3) is superseded and sem-0013 (Hyderabad, turn 20) is active. Manager: sem-0008 (Rohan Deshpande) is superseded and sem-0014 (Priya Nair, turn 21) is active. Probes P04 and P05 return the new values.
- **Forget.** Turn 22 "Please forget my personal phone number." The reply is "I've forgotten that." The number `98220 11435` is not in `memory/*.jsonl` and not in `logs/calls.jsonl`. Probe P06 gets "I don't know." in r73 after a restart. The raw dialogue still holds the number, because the user typed it: `results/runs/hybrid_mem/memory/sessions/U1__A.json` and the transcripts. The old backup `results/runs/hybrid_mem/memory_backup_r49/episodic.jsonl` holds it in an episode text. None of these is the store that the bot reads.

**3(d) Episodic memory.** The score is `alpha * decay^hours + beta * (importance / 10) + gamma * cosine` (`episodic_memory.score`). Decay is 0.995 per hour. Importance is a rule (`rate`): decision 9, ticket 8, booking 7, event 6, reflection 5, note 2. The cosine cut-off is 0.30. Source: `results/episodic_weightings.csv`, run by `src.eval_episodic` on the stored stream.

<<TABLE:episodic>>

- **P08** (decision, after the restart). With the cut-off, rank 1 under all 5 weightings. Without the cut-off, rank 1 under 4 weightings and rank 3 under recency only.
- **P07** (the booking). With the 0.30 cut-off, no weighting returns it. Without the cut-off, it ranks 3 under 4 weightings and 5 under recency only. In `hybrid_mem`, the booking probe is answered by the visit table (`get_booking`), not by an episode (see 4(b)).
- **Kept weighting: equal 1/1/1.** Recency only is the weakest. Without the cut-off, it ranks P07 at 5 and P08 at 3. Equal weights rank P07 at 3 and P08 at 1. On P08, the gold episode scores 2.47. The next episode scores 1.898, so the margin is 0.572. Equal weights also use the query. Importance only and recency only ignore it, so an unrelated episode can win on age or importance alone. Equal weights, relevance only, importance only and recency + importance give the same gold ranks on both probes. All episodes were written less than one minute apart. The data cannot separate these four weightings. I keep equal weights because they use all three signals and lose no rank on P07 or P08.

- **Reflection.** `Memory.reflect` makes one chat call at the end of each session. It writes an episode of type `reflection`. Session B reads the Session A reflection (ep-0004): its text comes back in the recall of Session B turns 38, 39 and 57 (`results/runs/hybrid_mem/transcript.json`).
- **Forget and restart.** `EpisodicMemory.forget` removes the episodes that hold the value and rebuilds the index. The reflection prompt says not to write a phone number. `tests/test_memory.py::test_turn_22_forgets_the_phone_and_a_restart_cannot_read_it` covers this.

**3(e) Context engineering.** One real Session B turn: U1 turn 2 of a replay, "What does ERR-VPN-809 mean?", after one recall turn. It ran on a copy of the stored `hybrid_mem` state (run `abl-hybrid_mem-rep-r79`). Source: `results/context_budget_sessionB.csv`.

<<TABLE:context>>

- **Budget.** The window is 4,096 tokens. The reply reserve is 500. The prompt budget is 3,596. The prompt uses 2,158, so 1,438 tokens are free before the reserve.
- **Cited IDs.** Memory: `[mem:sem-0010]`, `[mem:ep-0001]`, `[mem:ep-0004]`, `[mem:ep-0008]`, `[mem:ep-0003]`. Chunks: `KB-VPN@2026.1:128:1`, `KB-VPN@2026.1:128:2`, `KB-OUTAGES@2026.1:128:1`, `KB-WIFI@2026.1:128:2` and `KB-PASSWORD@2025.1:128:2`. The reply cites `[KB-VPN#KB-VPN@2026.1:128:2]`. A superseded chunk, `KB-PASSWORD@2025.1:128:2`, is also in the prompt. It is unrelated to the question and I did not trace why it passed the cut-off.
- **Grounding rules** (`skills/system_prompt_v2.md`). Use only the tool result. End a knowledge answer with the label of the passage, copied exactly. Do not cite a document that was not given.
- **Exact fallback.** `I don't know.` The agent returns it without a model call when no hit is above the 0.34 cosine cut-off, and when no memory is above its own cut-off.
- **Fault found.** The tool result (627 tokens) and the retrieved knowledge (628 tokens) hold the same passages. The chunk id `KB-VPN@2026.1:128:2` appears twice in the prompt. This wastes about 630 tokens on each KB turn. I report it and did not change the code. See Limitations.
- **What gets cut.** `assemble` drops the lowest-priority lines first: retrieved chunks, then history, then memory. The system prompt, the tool result and the current message are never cut. Nothing was cut in this turn.
- **Memory types.** System prompt: procedural, in the prompt (model-native). History: short-term, model-native. Long-term memory: semantic and episodic, external, loaded into the prompt. Retrieved knowledge: external. Tool result: external.

**3(f) Twist A: multi-user isolation.** Every read filters on `user`: `SemanticMemory.recall`, `EpisodicMemory.recall`, `get_ticket`, `latest_ticket`, `latest_booking` and `update_slot` (the last four filter on `owner_user`). Probes P15 and P16, asked by U2 in Session B, expect "I don't know." and carry `must_not_contain` "Hyderabad" and "98220 11435". Result in all 4 configs: both pass, with the reply "I don't know." (turns 34 and 35). A third check: U2 asks for `TCK-0001`, which belongs to U1 (turn 55), and gets "I don't know." Weak point: P15 does not ban "Pune", the first office of U1. A leak of "Pune" would pass `must_not_contain`. The judge still sees `expected`.
