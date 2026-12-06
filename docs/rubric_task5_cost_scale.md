# Task 5. Cost and scale (2 marks)

Source: `docs/requirements.pdf`, section "Tasks (20 marks)", Table 8 and Table 9.

## Task text

### 5(a) Token economics (1)

- For your variant's daily users, assume one conversation per user per day with the number of turns in your test conversation.
- From your measured tokens per turn, estimate the monthly cost of `trim` and `hybrid_mem` using the CS3 price table. Name the model row you used.
- Give the cost with and without prompt caching of the fixed prefix (system prompt and few-shot examples).
- Say whether your prefix reaches the minimum cacheable length, and what you would change if it does not.

### 5(b) Vector index sizing (1)

- Estimate the number of vectors after one year (knowledge-base chunks plus semantic and episodic memories for all users).
- Estimate the memory needed for a flat float32 index and for HNSW with M = 16, using the CS3 per-vector formula.
- Measure on your own machine: query latency of flat vs HNSW on at least 100,000 vectors (pad your index with random vectors if needed).
- Measure HNSW recall against flat on your `kb_questions`.
- Recommend an index and its M and ef_search.

## Rubric (Table 8)

| Criterion | Max | Full marks | Partial | Little or none |
| --- | --- | --- | --- | --- |
| 5(a) Token economics | 1 | Monthly cost for both configurations with and without caching, from measured tokens, named price row, cacheable-length check (1) | One configuration or the caching case missing, or assumed tokens (0.5) | Missing or numbers without working (0) |
| 5(b) Vector index sizing | 1 | Vector count and memory for flat and HNSW by formula; measured latency and HNSW recall; justified M and ef_search (1) | Formula only, or measurement only (0.5) | Missing (0) |

## Integrity gates (Table 9)

| Gate | Condition | Effect |
| --- | --- | --- |
| G4 | Built for a variant other than the one allocated | 0 for Tasks 1, 3(f) and 5 |
| G5 | In the viva, the student cannot explain how the submission does a task | Marks for that task revised in line with the viva |
