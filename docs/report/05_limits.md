## 4. Limitations and one more week

- **Small samples and one model.** I rated 24 probe verdicts and 12 rubric replies by hand. Agreement is 24 of 24 and 43 of 48, but the samples are small, so these figures are weak evidence. `qwen3:4b-instruct` writes and judges the replies. Rubric scores are 5 in 215 of 240 cases, so the rubric does not separate the configs.
- **Checker and judge disagree on 5 probes** (P07, P08, P10, P13, P14). I would write phrase lists for each probe.
- **The fixes are not in r73.** The ablation, the ratings, the cost table and the 3(e) table used `system_prompt_v2.md` and sent each KB passage twice (see 3(e)). Persona v3 and single-copy passages are measured only in the 4(b) replay (`err-after-r88`; P10: 1,904 to 1,255 tokens). So 4(a) and 5(a) hold the old, higher input tokens.
- **Tests I did not run.** Chunk sizes: I would use 64 and 256, so that most files split. Recency: all episodes are less than one minute apart, so I would add timestamps over several days. Trim: I would run `trim` with semantic memory off to name the first turn it forgets.
- **Forget.** `results/runs/hybrid_mem/memory/sessions/U1__A.json` and `results/runs/hybrid_mem/memory_backup_r49/episodic.jsonl` still hold the phone number. I would delete them before I submit.
- **NLU and prompts.** N04 and N05 (a bare place) are labelled `provide_info` (0.857 on 21 held-out utterances). I would add the pending question to the NLU prompt.
