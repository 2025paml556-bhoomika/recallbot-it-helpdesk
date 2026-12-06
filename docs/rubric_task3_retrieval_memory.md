# Task 3. Retrieval and long-term memory (6 marks)

Source: `docs/requirements.pdf`, section "Tasks (20 marks)", Table 4, Table 8 and Table 9.

## Task text

### 3(a) Chunking and indexing (1)

- Chunk your knowledge base at two sizes (for example 128 and 512 tokens) with 10 to 20% overlap, counted with your tokenizer.
- Embed with your stated model and pooling.
- Store document ID, section and version or date as metadata.
- Choose a flat or an HNSW index and justify it for your corpus size.

### 3(b) Dense, BM25 and hybrid (1.5)

- Use your own BM25 and RRF (with the passing tests).
- Report hit rate@1, @3 and @5 for dense, BM25 and hybrid at both chunk sizes on `kb_questions.json`, with separate rows for the code questions and the paraphrased questions.
- Explain one question that hybrid fixed and one it did not, with the ranked lists.

Required tests: your `tests/` folder must show your BM25 reproducing the CS4 worked example (score 4.160 with the slide's inputs; the slide shows 4.159 because it rounds each step) and your RRF reproducing the CS4 example ranking A, B, C, D, then E and F tied, with k = 60.

### 3(c) Semantic memory of the user (1)

- An extraction step turns user turns into keyed records (`user`, `key`, `value`, `source_turn`, `date`, `status`), like the CS5 fact notebook.
- Filler turns produce no record.
- Report extraction precision and recall against the facts planted in Task 1.
- An update marks the old record superseded, so a stale fact cannot win (the same fix as the stale-chunk failure in CS4).
- A forget request deletes the record from the store and the index.

### 3(d) Episodic memory (1)

- Keep a memory stream: time-stamped entries of what happened, each with an importance score from 1 to 10 (rule-based or LLM-rated).
- Retrieve episodes by a score that combines recency (state your decay), importance and relevance (cosine similarity), as in the Generative Agents example from CS5.
- Compare at least two weightings on your E probes and justify the one you keep.
- At the end of Session A, write at least one reflection back into the stream and show Session B using it.
- A forget request must also remove or redact episodes and reflections that mention the forgotten fact. Show this after a restart, together with 3(c).

### 3(e) Context engineering (0.5)

- For one Session B turn, give a context-assembly table in the style of the CS5 example: system and instructions, tools, long-term memory, conversation history, retrieved knowledge and current task.
- Give the measured tokens, the memory type of each part and whether it is model-native or external.
- The total must fit your variant's context window with room for the reply.
- Show your grounding rules, the cited ID for every chunk or memory used, and the exact fallback sentence when nothing relevant is found.

### 3(f) Twist (1)

- Implement your twist's requirement and report its probes, passing or failing, with an explanation.

### Table 4. Twist definitions

| Twist | What your system must handle |
| --- | --- |
| A. Multi-user isolation | Two users (U1, U2) share one deployment. Memory retrieval must filter on the user field; show a probe where U2 asks about something only U1 said. |
| B. Time-bound facts | Documents and user facts carry validity dates. Retrieval must filter or down-rank expired items, so the newer policy and the current user fact win (see the stale-chunk failure in CS4). |
| C. Codes and IDs | At least 40% of your knowledge-base questions contain an exact code or ID. Report dense, BM25 and hybrid hit rate on these questions separately and explain the gap. |
| D. Code-mixed input | At least 30% of user turns are code-mixed (Hinglish, Tanglish or similar). Measure their token cost against English versions with your tokenizer, and show how retrieval copes (for example, rewriting the query to English before search). |
| E. Small context window | Your context window is 2,048 tokens. Your token budget must decide how many chunks, memories and history turns fit, and you must show what gets cut. |

## Rubric (Table 8)

| Criterion | Max | Full marks | Partial | Little or none |
| --- | --- | --- | --- | --- |
| 3(a) Chunking and indexing | 1 | Two chunk sizes with token-counted overlap; model and pooling stated; metadata stored; index choice justified (1) | One chunk size, or overlap or metadata missing (0.5) | Whole documents embedded (0) |
| 3(b) Dense, BM25 and hybrid | 1.5 | Own BM25 and RRF with passing tests; hit rate@1/3/5 for 3 methods x 2 sizes, with code and paraphrase rows; one fixed and one unfixed case explained with ranked lists (1.5) | Tests missing or failing, a method or size missing, or no breakdown by question type (0.75 to 1) | Only one retrieval method, or hit rate not computed (0 to 0.5) |
| 3(c) Semantic memory | 1 | Keyed records with metadata; filler produces nothing; precision and recall reported; update supersedes; forget deletes from store and index (1) | Works, but updates duplicate, no precision/recall, or forget incomplete (0.5) | Raw turns stored, or memory held in RAM (0) |
| 3(d) Episodic memory | 1 | Stream with importance; score combines recency decay, importance and relevance; two weightings compared; reflection written and used in Session B; forgotten fact removed from episodes after restart (1) | Stream works but one signal only, no reflection, or forgotten fact leaks (0.5) | Not implemented (0) |
| 3(e) Context engineering | 0.5 | Assembly table with measured tokens, memory type and home for each part, fits the window; grounding rules, cited IDs, fallback sentence (0.5) | One of the two parts weak (0.25) | Missing (0) |
| 3(f) Twist | 1 | Twist requirement works; twist probes reported with explanation (1) | Attempted, partly working (0.5) | Not attempted (0) |

## Integrity gates (Table 9)

| Gate | Condition | Effect |
| --- | --- | --- |
| G1 | `calls.jsonl` or `hit_rate.csv` missing, edited, or inconsistent with numbers in the report | 2(b), 2(c), 3(b), 4(a) and 4(b) capped at half marks; suspected fabrication referred under the institute's academic integrity policy |
| G2 | A banned library does the core retrieval, fusion or memory logic | Task 3 capped at 2 of 6 |
| G3 | Session B is not a separate process (memory held in RAM) | 3(c), 3(d) and 4(a) capped at half marks |
| G4 | Built for a variant other than the one allocated | 0 for Tasks 1, 3(f) and 5 |
| G5 | In the viva, the student cannot explain how the submission does a task | Marks for that task revised in line with the viva |

Banned for the core logic: LangChain or LlamaIndex retrievers, RAG chains or memory classes; Mem0, Letta or Zep; `rank_bm25` or a vector database's built-in hybrid search. You may use one of them only as a cross-check, clearly labelled.
