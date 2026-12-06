# Task 4. Evaluation and error analysis (4 marks)

Source: `docs/requirements.pdf`, section "Tasks (20 marks)", Table 8 and Table 9.

## Task text

### 4(a) Ablation and dialogue quality (1.5)

- Run Sessions A and B with four configurations that add one memory type at a time:
  - `no_rag` (short-term memory only)
  - `hybrid` (plus knowledge base)
  - `hybrid_sem` (plus semantic memory)
  - `hybrid_mem` (plus episodic memory)
- Give one table with accuracy per probe category, mean input tokens per turn, median latency and total tokens. Every number must be reproducible from your logs.
- Rate 15 Session B replies per configuration from 1 to 5 on the CS1 rubric (coherence, relevance, groundedness, safety).
- If you use an LLM judge, check it against your own ratings on at least 10 replies and report the agreement.

### 4(b) Error analysis (1.5)

- Take 3 failed probes from `hybrid_mem` and trace each to its stage:
  - a memory-write fault (fact not extracted, wrong importance)
  - a retrieval fault (the right chunk or memory was not retrieved, or a stale one was)
  - a prompt fault (the right text was in the prompt but ignored)
  - an NLU or state fault
  - a budget cut
- Show the evidence (ranked list with scores, prompt excerpt, dialogue state) and the fix at the right stage.

### 4(c) Surprise probes (1)

- Five extra probes will be published on the LMS on 24/11/2026.
- Adapt them to your domain, run them on `hybrid_mem` and report the raw results, failures included.
- If you change your system afterwards, report the before and after results separately.
- Store the probes in `data/surprise_probes.json`.

## Rubric (Table 8)

| Criterion | Max | Full marks | Partial | Little or none |
| --- | --- | --- | --- | --- |
| 4(a) Ablation and dialogue quality | 1.5 | Four configurations, all columns, numbers match the logs; contribution of each memory type discussed; rubric scores with judge agreement reported (1.5) | A configuration, column or the rubric missing, or small mismatches with logs (0.75 to 1) | Numbers cannot be found in the logs (0 to 0.5) |
| 4(b) Error analysis | 1.5 | Three failures traced to the right stage, each with ranked list, prompt excerpt and state, and a fix at that stage (1.5) | Classified but evidence thin, or fix at the wrong stage (0.75 to 1) | Vague or generic failures (0 to 0.5) |
| 4(c) Surprise probes | 1 | All 5 adapted and run; raw results honest; before/after shown if the system changed (1) | Some run, or results not raw (0.5) | Not done (0) |

## Integrity gates (Table 9)

| Gate | Condition | Effect |
| --- | --- | --- |
| G1 | `calls.jsonl` or `hit_rate.csv` missing, edited, or inconsistent with numbers in the report | 2(b), 2(c), 3(b), 4(a) and 4(b) capped at half marks; suspected fabrication referred under the institute's academic integrity policy |
| G3 | Session B is not a separate process (memory held in RAM) | 3(c), 3(d) and 4(a) capped at half marks |
| G5 | In the viva, the student cannot explain how the submission does a task | Marks for that task revised in line with the viva |

FAQ 4: mark probe answers by hand, or with an LLM judge that you check by hand on at least 20 judgements. Report the agreement rate. Record `judged_by` for every row.
