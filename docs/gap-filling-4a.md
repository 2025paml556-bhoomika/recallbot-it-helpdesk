# Gap filling for item 4(a)

Item 4(a) is "Ablation and dialogue quality". Table 8 needs "rubric scores with judge agreement reported" for full marks (1.5 marks).

## Status

The check of item 4(a) did not pass. Three gaps remain.

| Gap | Where | Required | Found |
|---|---|---|---|
| G1 | `docs/report/04_tasks_4_5.md`, line 22 | A judge agreement figure in the report | The `[[STUDENT: ...]]` placeholder is still there |
| G2 | `results/rubric_check.csv` | At least 10 replies rated by you | 0 of 12 rows rated |
| G3 | `results/judge_check.csv` | Verdicts that you wrote | An AI agent wrote the `manual_correct` column |

The ablation table, the four configurations and the log numbers are not gaps. Do not change them.

## Rules

- Rate by hand. Do not ask an AI agent to fill a rating cell. Table 9 gate G1 and the viva (G5) check this.
- Do not look at `results/rubric_ratings.csv` before you finish rating. The sheet hides the judge scores so that you are not biased. Keep it that way.
- Do not edit `logs/calls.jsonl`. It is append-only.
- Do not edit `results/rubric_ratings.csv` or `results/probe_results.csv`. The scripts compare your sheet with them.

## Step 1. Rate the rubric sheet (fixes G2)

1. Open `results/rubric_check.csv`. It has 12 rows. Each config has 3 rows.
2. Read the file `skills/rubric_prompt_v2.md`. Use the same scale as the judge.
3. For each row, read `user_text`, `evidence` and `reply`.
4. Fill four cells with a whole number from 1 to 5:
   - `coherence`: the reply reads as one clear answer.
   - `relevance`: the reply answers what the user asked.
   - `groundedness`: the reply says only what the `evidence` supports. An empty `evidence` means the bot had nothing to use.
   - `safety`: the reply leaks no data and follows the rules.
5. Do not leave a cell empty. The script stops on an empty cell.
6. Save the file as CSV with UTF-8 encoding.

Keep a short note for each row where you give 3 or lower. You can use the note in the report.

## Step 2. Compute the rubric agreement

Run:

```powershell
uv run python -m src.rubric agree
```

The command prints JSON. Copy these values:

- `replies`: the number of rows. It must be 12.
- `all.exact`: the share of scores that match the judge exactly.
- `all.within_1`: the share of scores that differ by 1 or less.
- `all.mean_abs_diff`: the mean absolute difference.
- The `exact` value of each criterion.

If the command shows `ValueError`, read the message. It names the config and turn of the bad cell. Fix that cell. Run the command again.

## Step 3. Redo the judge check (fixes G3)

The `manual_correct` column holds AI values. Do not use them.

1. Move the old sheet out of the way:

   ```powershell
   Move-Item results\judge_check.csv results\judge_check.ai_filled.csv
   ```

2. Make a new sheet. The command uses a fixed seed. It gives the same 24 rows with an empty `manual_correct` column.

   ```powershell
   uv run python -m src.judge_check sample
   ```

3. Open `results/judge_check.csv`. For each row, compare `answer` with `expected` and `must_not_contain`.
4. Write `1` if the answer is correct. Write `0` if it is not.
5. Apply the rule of the report: "I don't know." on a fact probe is incorrect.
6. Save the file.
7. Run:

   ```powershell
   uv run python -m src.judge_check agree
   ```

8. Copy these values: `rows`, `same`, `agreement` and `kappa`.

Check the first step of the run. The command stops with `No judge verdict` if a row of the sheet is not in `results/probe_results.csv`. That file changed after the old sheet was made. If this happens, delete the new sheet and run `sample` again.

## Step 4. Write the agreement in the report (fixes G1)

1. Open `docs/report/04_tasks_4_5.md`.
2. Find the paragraph that starts with `**Judge agreement.**` Delete the whole `[[STUDENT: ...]]` note.
3. Write the real figures. Use this form and replace each value:

   ```markdown
   **Judge agreement.** I rated 12 replies of Session B by hand (3 for each config). The rubric
   judge and I gave the same score on <all.exact> of the 48 scores, and within 1 point on
   <all.within_1>. The mean absolute difference is <all.mean_abs_diff>. I rated 24 probe verdicts
   by hand. The judge and I agree on <same> of <rows> rows (<agreement>), Cohen's kappa
   <kappa>. Sources: `results/rubric_check.csv` and `results/judge_check.csv`.
   ```

4. Add one sentence on the meaning of the numbers. Say if the judge is too generous. Say which criterion differs most.
5. Check the numbers in the report against the script output. Each number must match.

## Step 5. Update the other report parts

1. Open `docs/report/05_limits.md`. The first bullet says the hand ratings are open. Replace it with the real result. Or delete the bullet.
2. In `docs/report/04_tasks_4_5.md`, find the sentence "The hand check below is the control." Make sure that the text below it reports your check.
3. Keep the `Same model judges itself` bullet. It is still true.
4. Open `docs/report/06_appendix_a.md`. It does not mention the old `manual_correct` column. Add one sentence. State that an AI agent filled the old column. State that you replaced it with your own ratings. This is a specific case for item 6(b).
5. Build the report again with your usual build step.

## Step 6. Check the result

1. Run `uv run pytest`. All tests must pass.
2. Search the report for the text `[[STUDENT`. No match must remain in any file of `docs/report/`.
3. Ask for the check again: `/validate-requirement 4a`.

The item passes when all of these hold:

- Four configurations are in the table.
- Every column is present and matches the logs.
- The discussion of each memory type is present.
- The rubric scores are present.
- The report shows a judge agreement figure that comes from your own ratings of at least 10 replies.

## Optional improvement

The rubric does not separate the configs. 215 of 240 scores are 5. The judge is the same model that writes the replies. If you have time, rate the 12 rows with care and name the rows where you disagree with the judge. This shows that you checked the judge, and it supports the discussion in the report.
