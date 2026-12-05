---
name: validate-requirement
description: Validate one item of the Table 8 marking rubric in docs/requirements.pdf against the project. The user gives the item number, for example "1", "2(a)" or "3(b)". Answer "It passes." or "It does not pass." If it passes, list the conditions checked and the score in one bullet list. If it fails, give the reason. Makes no changes. Use for "validate item 3(c)", "check requirement 4(b)", "does item 2(b) pass".
---

# Validate one requirement

This skill checks one item of Table 8 (Marking rubric). The user gives the item number. You check the project against the full-marks band of that item. You report a pass or a fail.

This skill only reads. It never edits, creates or deletes a project file. The only exception is a temporary check script that it deletes after use. It never runs the bot, a test run or a script that writes to `logs/` or `results/`.

## Inputs

| Input | Values | Default |
| --- | --- | --- |
| item | A Table 8 criterion number: `1`, `2(a)`, `2(b)`, `2(c)`, `3(a)` to `3(f)`, `4(a)` to `4(c)`, `5(a)`, `5(b)`, `6(a)`, `6(b)` | Ask the user. Do not guess. |

- If the user gives a number that is not in the list, say so. Show the valid numbers. Stop.
- If the user gives more than one item, validate each item in turn. Give one answer for each item.
- If the user says "table 8 item 3(a)", the item is `3(a)`.
- Table 8 is the only table this skill uses. Do not validate Table 9 gates or the submission checklist, unless the user asks.

## Find the requirement text

1. Read `docs/_req.txt`. It is the text extract of `docs/requirements.pdf`.
2. The `read_file` tool cannot read the PDF. Do not try again with the PDF.
3. Find the row of the item in Table 8. Search for `Table 8. Marking rubric`.
4. Read the three bands of the row: Full marks, Partial, Little or none.
5. Read the task text of the item. It sits in the section "Tasks (20 marks)". It lists the exact numbers and names that the item needs.
6. If `docs/_req.txt` is missing, tell the user. Ask the user to supply a text copy of the PDF. Stop.

## Find the project facts

Read the variant from `README.md`. The variant sets the twist, the window k, the context window and the scale.

Do not assume file names. Find the files for the item in this order:

1. Read the task text of the item. It names the files, folders and result files that the item needs.
2. Read the "Deliverables" or "Submission" section of the requirement text. It shows the expected folder layout.
3. Run `ls` on the workspace root. Compare the real layout with the expected layout.
4. Read `README.md`. It shows the run commands and the file locations of the project.
5. Search the code with `grep` for the names that the item uses, for example a function, a log field or a file name.
6. If the item needs a written explanation, read the report file. Use the Markdown and the PDF copy if both exist.

Use the code and data files to check each claim. Use the report only to find what the student claims.

## How to check

1. List every condition in the Full marks band of the item. Add the numbers from the task text.
2. Check each condition against the real files. Count with a script when the count matters.
3. Verify a claim by its source. A number in the report must match the log or the result file.
4. Do not trust a file description or a comment. Check the content.
5. Use a short temporary Python file for counts and checks. Write it in the workspace root. Run it with `.\.venv\Scripts\python.exe`. Do not use inline `python -c` with quotes. PowerShell breaks the quotes. Delete the file after use. This is the only file you may create.
6. For a read-only check, you can run `uv run pytest` for tests items. Do not run the bot.

## Judgment conditions

Some conditions need a judgment. Examples are "realistic for the domain" and "most probes answerable from the last few turns".

1. Make the condition measurable. Define a test before you check, for example "a probe is answerable from the last few turns when its evidence turn is within 3 turns of the probe".
2. Count the cases that match the test. Compare the count with the word of the rubric, for example "most" means more than half.
3. Fail the item only when the files show a clear case of the problem. Name the case in the reason, for example the probe ID.
4. If the files show no clear case, the condition holds.
5. Do not fail an item for a style or taste issue.

## Decide

- **Pass**: every condition of the Full marks band holds.
- **Not pass**: at least one condition of the Full marks band fails. This includes the Partial and the Little or none bands.
- Do not give partial credit. Give a score only when the item passes. The score is the Max value of the item.
- Do not pass an item because "most" conditions hold.

## Answer format

Keep the answer short. Follow the language rules of the project: short sentences, active voice, no filler.

**If the item passes**, write one bullet list. Write nothing outside the list. Use no paragraph and no table.

- The first bullet is `It passes.`
- Write one bullet for each condition of the Full marks band that you checked.
- In each bullet, name the condition, the required value, the actual value and the result.
- Write the last bullet as the score: `Score: <Max> of <Max> (Full marks band)`. Take the Max value from the Max column of the item.

Example:

```
- It passes.
- Condition A: required 40 or more, found 60. Met.
- Condition B: required 8 or more, found 14. Met.
- Score: 2 of 2 (Full marks band).
```

**If the item does not pass**, write:

```
It does not pass.
Reason: <the failed condition, with the expected value and the actual value>.
```

- Give one reason for each failed condition. Use at most one short sentence for each reason.
- Point to the file, turn, probe ID or question ID where the failure is.
- Do not list the conditions that pass.
- If you cannot check a condition because a file is missing, answer "It does not pass." and name the missing file as the reason.
- If the user asks the same question again, give the same answer.

**For both answers**, do not add a summary, a table, advice or a fix, unless the user asks.

## Rules

- Make no changes. Do not edit, create or delete a project file, unless the user asks. The only exception is the temporary check script. Delete it before you answer.
- Do not run the bot or a run that writes to `logs/calls.jsonl`. The log is append-only.
- Do not guess a number. Count it.
- Do not claim a pass that the files do not show.
