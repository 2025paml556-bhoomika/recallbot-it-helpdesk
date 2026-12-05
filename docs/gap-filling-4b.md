# Gap filling for item 4(b): Error analysis

Rubric item 4(b) is worth 1.5 marks. The full-marks band needs three failures. Each failure must be traced to the right stage. Each trace needs a ranked list, a prompt excerpt and the dialogue state. Each trace needs a fix at that stage.

Status: **It does not pass.** This file lists each gap and how to close it.

## Gap summary

| Gap | Where | What is wrong | Fix section |
|---|---|---|---|
| G1 | `results/probe_results.csv` | `hybrid_mem` has 16 of 16 probes with `correct` = 1. No probe failed. | Step 1 |
| G2 | `report.md` 4(b), P10 | P10 is a "checker fault only". It is not a stage of the system. | Step 2 |
| G3 | `report.md` 4(b), P07 | No ranked list. The answer came from `get_booking`, not from retrieval. | Step 3 |
| G4 | `report.md` 4(b), P08 | No prompt excerpt. No ranked list. One score only (2.455). | Step 3 |
| G5 | `report.md` 4(b), P07, P08, P10 | No dialogue state is shown. | Step 4 |
| G6 | `report.md` 4(b), P07, P10 | The fixes change the checker or the phrase match. They do not change a system stage. | Step 5 |
| G7 | `report.md` 4(a) | The judge agreement figure is not reported. The 4(b) failure list depends on it. | Step 1 |

## Rule for all steps

- Do not edit `logs/calls.jsonl`. The log is append-only.
- Give every new run a new run id. Do not reuse an old id.
- Do not hide a fault. State each fault as it is.
- Report the numbers from the log. Do not write a number from memory.

## Step 1. Get three real failures (closes G1 and G7)

The judge marks 16 of 16 correct. The same model writes the replies and judges them. The task asks for "failed probes". You must find three real ones.

1. Rate the 16 `hybrid_mem` replies by hand. Use `results/probe_results.csv`, run `abl-hybrid_mem-r73`.
2. Mark each reply right or wrong. Use the `expected` column and the real facts in `memory/` and `db/`.
3. Write your marks in `results/judge_check.csv`, column `manual_correct`. Do not use the values that an AI agent filled in.
4. Run `uv run python -m src.judge_check agree`.
5. Write the agreement figure in `report.md` 4(a). Delete the `[[STUDENT: ...]]` note.
6. Record each reply that you mark wrong. These are your failed probes.

Candidates that the files already show:

| Probe | Defect in the reply | Why it is a real failure |
|---|---|---|
| P08 | "Last time, Given that, I'd like to go ahead with the refresh..." | The reply copies a first-person fragment. It is not a clean answer. |
| P07 | "The visit was for VPN access." | The tool result holds only the code `ERR-VPN-809`. The reply adds a purpose that the result does not hold. |

If you mark fewer than three replies wrong, use one of these sources for the third failure:

- A probe of another session. Run `hybrid_mem` again with a new run id and a changed seed or order. Use a probe that fails in that run.
- A surprise probe from 4(c). S1, S2 and S5 are "weak pass" results. Mark one wrong if it does not meet its rule.
- A probe that fails in `trim` or `summary` in 2(c). The task asks for `hybrid_mem` failures. Use this source only as the last choice, and say so in the report.

If no source gives a third failure, write this in the report: "Only two real failures exist in `hybrid_mem`." Then show the near failure with its evidence. Do not invent a failure.

## Step 2. Remove checker faults from the list (closes G2)

A checker fault is a fault in the test, not in the bot. It is not one of the five stages in the task.

1. Remove P10 from the three traced failures.
2. Move P10 to a short note: "The phrase check fails P10 because it needs the whole sentence. The bot is correct."
3. Fix the checker in `src/run_history.py`, function `_passed`. Match key facts, not the whole `expected` sentence. This is a separate change. Name it as a test fix.
4. Run `uv run pytest`. Make sure all tests pass.

## Step 3. Collect the evidence for each failure (closes G3 and G4)

Each failed probe needs three items of evidence. Use this table as a checklist.

| Evidence | What to show | Where to find it |
|---|---|---|
| Ranked list | The ranked ids and scores that the stage returned, with the gold item marked | `src.search_kb` for a KB probe. `EpisodicMemory.recall` and `score` for an episode. `SemanticMemory.recall` for a fact. |
| Prompt excerpt | The exact lines of the assembled prompt that hold the evidence, and the line that the model ignored or copied | `context_builder.assemble`. The `system_sha256` and the prompt text of the chat call. |
| Dialogue state | The slots and flags before and after the turn | `Session.slots`, `pending_booking`, `awaiting_confirmation`, `last_booked` |

Do this for each probe:

1. Replay the probe on a copy of the stored memory. Do not change `memory/` or `db/`.
2. Use a new run id, for example `abl-hybrid_mem-rep-r90`.
3. Print the ranked list with scores. Mark the gold item.
4. Print the prompt that the chat call received. Cut out the lines that matter. Keep the tokens count.
5. Print `Session.slots` and the flags before and after the turn.
6. Save the three items in `results/`, for example `results/error_analysis_4b.json`.

### P07 (booking question)

The answer came from the visit table. The ranked list of episodes is not the right evidence.

1. Show the NLU output: intent `recall`, target `booking`.
2. Show the dialogue manager choice: `get_booking`.
3. Show the ranked list of `EpisodicMemory.recall` for the same query. The report says the gold episode ranks 3 with no cut-off and is not returned with the 0.30 cut-off. Show the real scores.
4. State the stage. If the model added "for VPN access", the stage is the **prompt fault**. If the episode is not returned, the stage is the **retrieval fault**. Pick one. Do not mix them.

### P08 (laptop decision)

1. Show the ranked list of episodes for the query. Show the gold `ep-0003` first and the next three scores.
2. Show the prompt excerpt that holds the line "Given that, I'd like to go ahead with the refresh rather than another repair."
3. Show the reply that copies this line.
4. State the stage: **memory-write fault**. The text was stored in first person with no subject.

## Step 4. Add the dialogue state (closes G5)

For every traced failure, add one small table. Use this form.

| Field | Before the turn | After the turn |
|---|---|---|
| `issue_type` | value | value |
| `error_code` | value | value |
| `location` | value | value |
| `date` and `time` | value | value |
| `last_booked` | value | value |
| flags | value | value |

Take the values from the run transcript. Do not write them from memory. If a field does not change, say so.

## Step 5. Put each fix at the right stage (closes G6)

Make the fix at the stage that has the fault. Then run the probe again with a new run id. Report the result before and after.

| Failure | Stage | Fix | Where |
|---|---|---|---|
| P08 | Memory write | Write the episode in third person at write time. Remove "Given that," and the first-person subject. | `Memory.remember_event` in `src/memory.py` |
| P07 (if prompt fault) | Prompt | Return the booking as a fixed sentence from the tool result. Do not let the model add a purpose. | `Session.reply` in `src/agent.py` |
| P07 (if retrieval fault) | Retrieval | Lower the cut-off or add the booking to the episode text. Test the new cut-off on P07 and P08. | `src/episodic_memory.py` |
| Third failure | The stage that you find in Step 3 | Change only that stage. | The module of that stage |

After each fix:

1. Run `uv run pytest`. Make sure all tests pass.
2. Run the probe again with a new run id.
3. Add the before and after answer to the report.
4. Run the other probes of `hybrid_mem` again. Make sure no probe that passed now fails.
5. If the change moves a number in 4(a), update 4(a) from the new run. Do not mix runs in one table.

## Step 6. Write the section in the report

Edit `docs/report/04_tasks_4_5.md`. Then rebuild `report.md` and `report.pdf`.

Use this layout for the 4(b) section:

1. One short paragraph. State how many probes failed and how you found them. Include the judge agreement figure.
2. One table with these columns: probe, reply, stage, evidence, fix, after-fix result.
3. One block for each failure with three parts: the ranked list, the prompt excerpt and the dialogue state.
4. One short list of faults outside the three traces. Keep the NLU fault (N04, N05) and the duplicate passages fault here.

Keep each sentence to 25 words or fewer.

## Final check

Mark each line when it is true.

- [ ] Three failures come from `hybrid_mem` replies that you marked wrong by hand.
- [ ] No failure is a checker fault.
- [ ] Each failure names one stage from the task list.
- [ ] Each failure has a ranked list with scores and the gold item marked.
- [ ] Each failure has a prompt excerpt.
- [ ] Each failure has the dialogue state before and after.
- [ ] Each fix is at the stage that has the fault.
- [ ] A new run shows the result before and after each fix.
- [ ] Every number in the report matches `logs/calls.jsonl` and `results/`.
- [ ] The judge agreement figure is in `report.md` 4(a).
- [ ] `uv run pytest` passes.
- [ ] `report.md` and `report.pdf` show the same text.
- [ ] Run the check again: `validate item 4(b)`.
