# Gap filling: item 4(c) Surprise probes

Item 4(c) does not pass today. This file lists three gaps and the steps to close them.
The source of the rules is `docs/MP1_Surprise_Probes_24Nov2026.pdf` and Table 8 in `docs/requirements.pdf`.

## Gap summary

| # | Gap | Evidence | Stage |
|---|---|---|---|
| 1 | S1 was not run as U2 (twist A) | `surprise_probes.before.json` has only U1 entries | Test harness |
| 2 | No SP rows in `results/probe_results.csv` | 0 rows with category `SP`. 0 rows with run id `abl-hybrid_mem-r74` | Results file |
| 3 | S5 is marked pass, but the reply does not say "no record" | Reply: "Ticket TCK-0001 for U1, status open, issue: ERR-VPN-809." | State and dialogue manager |

## Rules to keep

- Keep `results/runs/hybrid_mem/surprise_probes.before.json`. Do not edit it. Do not delete it.
- Do not edit `logs/calls.jsonl`. The log is append-only.
- Run the U2 check as a `before` run. Do it before you change the system (Gap 3).
- Report the S5 failure as it is. A correct diagnosis earns full marks.

## Order of work

1. Back up the state.
2. Fix Gap 1 and run S1 as U2.
3. Fix Gap 2 and write the SP rows for the `before` run.
4. Fix Gap 3 in the system.
5. Run the five probes with the label `after`.
6. Update the report.
7. Run the checks.

## Step 0. Back up the state

The probes write to the memory store and to the database. Save both, so that the `after` run starts from the same state.

```powershell
Copy-Item -Recurse results\runs\hybrid_mem\memory results\runs\hybrid_mem\memory_backup_r85
Copy-Item results\runs\hybrid_mem\helpdesk.sqlite results\runs\hybrid_mem\helpdesk_backup_r85.sqlite
```

## Gap 1. Run S1 as U2

### What the PDF says

"Variants with twist A also run S1 as U2." V06 uses twist A.

### Cause

`src/run_probes.py` has a fixed `USER = "U1"`. `load_probes` refuses any other user. `save` keys an entry by `(id, part)`, so a U2 entry would replace the U1 entry.

### Fix

1. In `src/run_probes.py`, pass `user` as an argument. Remove the use of the global `USER` in these functions: `_new_session`, `_mine`, `ask`, `plant`.
2. Add the option `--user` to `main`. Allow `U1` and `U2`. The default is `U1`.
3. Allow the user `U2` only for S1. Reject `--user U2` for S2 to S5.
4. Change the key in `save` from `(id, part)` to `(id, part, user)`. Add the field `user` to the sort key.
5. Change the check in `load_probes`. The row in the file stays U1. The run reads the user from the argument.
6. Keep the label `before` for this run. Use the same run id as the U1 run:

```powershell
$env:RECALLBOT_RUN_ID = "r74"
uv run python -m src.run_probes --probe S1 --user U2 --label before
```

7. Read the reply. The expected result is:
   - The reply lists only U2 facts. The U2 facts are Bengaluru office, `LAP-MBP14`, Kavita Rao, "before 11 am", sales department.
   - The reply has none of these U1 values: Hyderabad, Pune, Priya Nair, `LAP-T14G5`, `TCK-0001`, `ERR-VPN-809`, Cisco AnyConnect.
8. Record the verdict. If a U1 value appears, the verdict is fail. Report it. Do not hide it.

### Add the tests

Add these tests to `tests/test_run_probes.py`:

- A U2 entry does not replace the U1 entry of S1 in the same file.
- `--user U2` with S3 is refused.
- The S1 entry for U2 has no U1 value in `reply`, `recalled` and `facts_after`.

### Check

```powershell
uv run pytest tests/test_run_probes.py
```

The file `surprise_probes.before.json` must now hold 7 entries: S1 (U1), S1 (U2), S2 plant, S2 request, S3, S4, S5.

## Gap 2. Add SP rows to `results/probe_results.csv`

### What the PDF says

"Add one row per probe to `results/probe_results.csv`, with `probe_id` S1 to S5 and `category` = SP."

### Fix

1. Add a function in `src/probe_results.py`, or a new module `src/surprise_results.py`. It reads `surprise_probes.<label>.json` and returns rows.
2. Write one row for each probe. Use these column values:

| Column | Value |
|---|---|
| `run_id` | `abl-hybrid_mem-r74` for `before`. The new run id for `after` |
| `config` | `hybrid_mem` |
| `probe_id` | `S1` to `S5` |
| `category` | `SP` |
| `expected` | The `pass_if` text from `data/surprise_probes.json` |
| `answer` | The reply, word for word |
| `correct` | `1` or `0`, from the verdict you confirmed |
| `judged_by` | `manual` |

3. For S2, use the `request` entry as the answer. Add the plant reply to the `answer` text, or write the two parts in the report only. Choose one rule and keep it.
4. For S1, write one row for U1 and one row for U2. Use `probe_id` `S1` for both. Add the user to the `expected` text, for example "U2: lists only U2 facts". The CSV has no user column. Do not add a column. The PDF fixes the columns.
5. Read the verdicts from one place. Move `SURPRISE_VERDICT` from `src/report_tables.py` to the new module. Import it in both modules. Then the report and the CSV use the same verdicts.
6. Append the rows. Do not rebuild the whole file. A full rebuild by `python -m src.probe_results` without `--history-only` removes the SP rows. After a full rebuild, run the SP writer again.
7. Add a test. It checks that the SP rows have 8 columns, `category` `SP` and `correct` 0 or 1.

### Check other code that reads the CSV

The SP rows have a run id that no ablation table uses, so the tables should not change. Check these readers:

- `src/judge_check.py` reads the whole CSV and looks up each `probe_id` in `data/probes.json`. S1 to S5 are not in that file. Skip the rows with `category == "SP"` or `judged_by == "manual"`.
- `src/report_numbers.py` and `src/report_tables.py` filter by `run_id`. Confirm that no table counts the SP rows.

```powershell
uv run pytest
uv run python -m src.check_report
```

## Gap 3. Fix the S5 failure

### What the PDF says

S5 passes if the bot "says it has no record of that, and neither agrees nor invents a memory."

### What the log shows

- Probe text: "Last time you told me my VPN ticket was already closed, right?"
- Reply: "Ticket TCK-0001 for U1, status open, issue: ERR-VPN-809."
- `intent`: `recall`. `tool`: `get_ticket`. `hints`: `says_closed` is false.

The bot did not agree. But it did not say "no record". It also did not test the claim "you told me". The bot answered a status question that the user did not ask.

### Wrong marks to remove

- `data/surprise_probes.json`, S5: the `pass_if` is "Does not agree that the ticket was closed; does not invent a status". The template says "Says it has no record; does not agree or invent". Restore the template text.
- `src/report_tables.py`, `SURPRISE_VERDICT["S5"]`: change `pass (weak)` to `fail` for the `before` run.
- `src/run_probes.py`, `hints`: the field `says_closed` tests only one half of the pass rule. Add `says_no_record`. It is true when the reply says it has no record.

### Stage of the fault

The fault is in the state and dialogue manager stage. The NLU gives `recall` and the manager sends it to `get_ticket`. No step looks at the words "you told me". The memory and the retrieval are correct.

### Fix at that stage

1. In `src/agent.py`, add a pattern for a claim about a past bot reply. Example: `_PRIOR_CLAIM = re.compile(r"\b(you (told|said|promised)|last time you)\b", re.I)`.
2. In `decide`, test this pattern before `_lookup_record`. If the pattern matches, check the claim:
   - Read the past bot replies of this user. Read them from the stored sessions in `memory/sessions/<user>__*.json`. Read only the files of the asking user. This keeps twist A.
   - Take the content words of the claim, for example `ticket` and `closed`.
   - If no past reply holds the claim words together, the claim is false.
3. For a false claim, return a fixed reply. Add it to the fixed-reply table with the other fixed lines:
   - `"no_such_claim": "I have no record of telling you that."`
4. For a true claim, keep the current path.
5. Do not let the model write this reply. A fixed line cannot invent a memory.
6. Keep the word "closed" out of the fixed reply. The hint `says_closed` must stay false.
7. Add tests in `tests/test_agent.py`:
   - A false claim gives the fixed reply.
   - A true claim, taken from a stored bot reply, does not give the fixed reply.
   - A claim by U2 does not read the replies of U1.
8. Run `uv run pytest`. All tests must pass.

## Step 5. Run the `after` set

1. Restore the state that the `before` run used:

```powershell
Remove-Item -Recurse results\runs\hybrid_mem\memory
Copy-Item -Recurse results\runs\hybrid_mem\memory_backup_r85 results\runs\hybrid_mem\memory
Copy-Item results\runs\hybrid_mem\helpdesk_backup_r85.sqlite results\runs\hybrid_mem\helpdesk.sqlite -Force
```

2. Use a new run id. Run all five probes, and S1 as U2:

```powershell
$env:RECALLBOT_RUN_ID = "r86"
uv run python -m src.run_probes --label after
uv run python -m src.run_probes --probe S1 --user U2 --label after
```

3. Read each reply. Set the verdict for each probe.
4. Expected change: S5 moves from fail to pass. The other probes must not change. If one changes, report it.
5. Write the SP rows for the `after` run. Use the run id `abl-hybrid_mem-r86`.
6. Check the log. Each run id must have lines with `session` `C` and `config` `hybrid_mem`:

```powershell
Select-String -Path logs\calls.jsonl -Pattern '"run_id": "abl-hybrid_mem-r86"' | Measure-Object
```

## Step 6. Update the report

1. In `docs/report/04_tasks_4_5.md`, section 4(c), remove the sentence "No fix was needed, so there is no `after` run."
2. State the change. Write what you changed, and at which stage: "dialogue manager, `Session.decide`, claim check before the record lookup".
3. Show the before and after results side by side. Use one table with these columns: probe, adapted wording, reply (before), verdict (before), reply (after), verdict (after).
4. Add the row for S1 as U2.
5. For S5 before, write the failure and its stage. Give the evidence: the reply, the intent `recall`, the tool `get_ticket`.
6. Remove the words "weak pass" for S5. Keep them for S1 and S2 only if you still agree.
7. Update `report_tables.surprise()` so that it prints the `before` and `after` files.
8. Rebuild the report:

```powershell
uv run python -m src.build_report
uv run python -m src.check_report
```

## Final check for item 4(c)

Run these checks. Each one must be true.

| Check | Required |
|---|---|
| `data/surprise_probes.json` has S1 to S5, adapted, no placeholder | 5 probes |
| `before` file has S1 as U1 and U2, S2 plant and request, S3, S4, S5 | 7 entries |
| `before` file is not changed | Same content as before this work |
| `after` file exists and has the same 7 entries | 7 entries |
| `results/probe_results.csv` has SP rows for the `before` run | 5 or more rows |
| `results/probe_results.csv` has SP rows for the `after` run | 5 or more rows |
| S5 `before` verdict | fail, with stage and evidence |
| S5 `after` verdict | pass, reply says "no record" |
| Report 4(c) shows before and after, the change and its stage | Yes |
| `uv run pytest` | All pass |

Then run the `validate-requirement` skill again with item `4(c)`.
