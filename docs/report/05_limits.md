## 4. Limitations and one more week

- **Hand ratings are small.** I rated 24 probe verdicts and 12 rubric replies by hand. Agreement is 24 of 24 on the probes and 43 of 48 on the rubric scores. The samples are small, so the figures are weak evidence.
- **The judge is the answering model.** `qwen3:4b-instruct` writes the replies and judges them. Rubric scores are 5 in 215 of 240 cases. The rubric does not separate the configs.
- **Checker and judge disagree on 5 probes** (P07, P08, P10, P13, P14). The fixes in 4(b) do not change this: the `expected` text is a whole sentence. I would write phrase lists for each probe, so that both checks can pass.
- **Persona v3 is not in r73.** The four-config ablation, the judge ratings and the cost table used `system_prompt_v2.md`. v3 and the single-copy passages are measured only in the 4(b) replay (`err-after-r88`).
- **Duplicate passages.** The 3(e) table and the r73 ablation numbers were measured before the fix. Each KB turn put the same passages in the prompt twice (627 and 628 tokens in 3(e)). The code now sends them once. I measured one turn after the fix (P10: 1,904 to 1,223 tokens). I did not rerun the four configs, so 4(a) and 5(a) still hold the old, higher input tokens.
- **Chunk sizes.** 17 of 18 files fit in one 512-token chunk. I would use 64 and 256 so that both sizes split most files.
- **Recency is not tested.** All episodes were written within one minute, so the five weightings of 3(d) give almost the same ranks. I would write episodes with timestamps over several days.
- **Trim limit not shown.** Semantic memory carries the early facts in the `trim` run, so I cannot name the first turn that trim forgets. I would run `trim` with semantic memory off.
- **Cost.** The price row is public, not the CS3 row. The chat prefix is 490 tokens (v2, as measured in `results/cost.csv`; v3 has 522), below the 1,024 minimum. The `trim` and `hybrid_mem` rows use different turns.
- **Forget.** The raw dialogue files and one old backup still hold the forgotten phone number. The bot cannot read them. I would delete them before I submit.
- **NLU.** 21 held-out utterances give 0.857. N04 and N05 (a bare place) are labelled `provide_info`. I would add the pending question to the prompt for short answers.
- **Prompts outside `skills/`.** The NLU, summary and reflection prompts live in code (`src/nlu.py`, `src/history.py`, `src/memory.py`). I would move them to versioned files.
- **Index.** The shared HNSW result is from 100,000 vectors. It does not extrapolate to 147 million.
