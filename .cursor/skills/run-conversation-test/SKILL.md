---
name: run-conversation-test
description: Run the scripted test conversation (data/test_conversation.json) under one ablation config - no_rag, hybrid, hybrid_sem or hybrid_mem - and report which turns pass in consolidated tables. It plays the turns only. It does not ask the probe questions. Use for "run the test", "run the conversation", "run with config X", "run the ablation", "which turns fail".
---

# Run the test conversation under one config

This skill runs the turns of `data/test_conversation.json` through `src/run.py`. It uses the config the user names. Then it reports the result in tables.

The skill plays the turns only. It never asks the probe questions. Every run uses the `--no-probes` flag.

## Inputs

Get these values from the user request:

| Input | Values | Default |
| --- | --- | --- |
| config | `no_rag`, `hybrid`, `hybrid_sem`, `hybrid_mem` | Ask the user. Do not guess. |
| session | `A`, `B`, or both | Both |
| raw | yes or no | No |

- If the user names a config that is not in the list, say so. Show the four valid names. Stop.
- If the user says "all configs", run the four configs one after the other.
- Use `--raw` only when the user asks to record the conversation without the expect comparison.
- If the user asks for probes, tell the user that this skill does not run probes. Do not add probes.

## Before you run

1. Check that Ollama runs. Run `ollama list`. The model `qwen3:4b-instruct` must be in the list.
2. If Ollama does not run, tell the user to run `ollama serve`. Stop.
3. If the model is missing, tell the user to run `ollama pull qwen3:4b-instruct`. Stop.
4. Check that the knowledge base index exists. The files are `index/kb.faiss` and `index/kb_meta.jsonl`.
5. If the index is missing, run `uv run python -m src.vector_index`. The configs `hybrid`, `hybrid_sem` and `hybrid_mem` need it. The config `no_rag` does not need it.

## Choose a run id

`logs/calls.jsonl` is append-only. Never edit it. Never reuse a run id.

1. Find the run ids already used for the config. They look like `abl-<config>-r09`.
2. Write a short Python file to count them. Do not use inline `python -c` with quotes. PowerShell breaks the quotes. Delete the file after use.
3. Choose the next free id above the highest one. For example, if `r09` is the highest, use `r10`.
4. Set `RECALLBOT_RUN_ID` to that id for the run.

## Run

Use `uv run`. Do not activate the environment. The terminal is PowerShell. Set the variable with `$env:`.

Both sessions in one process:

```
$env:RECALLBOT_RUN_ID="r10"; uv run python -m src.run --config hybrid_mem --no-probes
```

One session:

```
$env:RECALLBOT_RUN_ID="r10"; uv run python -m src.run --config hybrid_mem --session A --no-probes
$env:RECALLBOT_RUN_ID="r10"; uv run python -m src.run --config hybrid_mem --session B --no-probes
```

If the shell is `cmd.exe`, use `set "RECALLBOT_RUN_ID=r10" && uv run python -m src.run --config hybrid_mem --no-probes`.

Replace `hybrid_mem` with the config the user named. Replace `r10` with the free id.

### Rules

- A run that includes Session A deletes `results/runs/<config>/memory/` and the database. This is normal.
- A run of Session B alone keeps what Session A stored. Run Session A first.
- For a real restart test, run Session A and Session B as two separate commands.
- The run is slow. The model answers on a local CPU or GPU. Wait for the command to end.
- Do not edit `data/test_conversation.json` to make a turn pass.
- The run writes `results/runs/<config>/transcript.json`. A new run replaces the old file.

## Build the tables

Do not copy numbers by hand from the run output. Run the table script after the run ends:

```
uv run python -m src.summarize_run --config hybrid_mem
```

The script reads `results/runs/<config>/transcript.json`. It does not run the bot again.

| Request | Command |
| --- | --- |
| One config | `uv run python -m src.summarize_run --config no_rag` |
| Some configs | `uv run python -m src.summarize_run --config no_rag hybrid` |
| All four configs | `uv run python -m src.summarize_run --config all` |

If the script fails because a transcript is missing, run that config first.

The script leaves out the probe column and the probe tables when a transcript has no probes. If the tables show probes, the transcript is from an older run. Run the config again with `--no-probes`.

## Report to the user

Paste the script tables into the answer. Keep the section order. Keep the cell values.

**One config.** Show these sections:

1. **Run ids**: the run id of the config.
2. **Summary**: one row for each session, and one `A+B` row for the total. The columns are Config, Session and Turns passed.
3. **Turns**: one row for each turn. The columns are Turn, Session, User, Intent, Action, Result and Failed fields.
4. **Misses**: one row for each distinct failed field. The columns are Turn, Field, Configs, Expected and Actual.

**More than one config.** Show these sections:

1. **Run ids**.
2. **Summary**: one row for each config and session.
3. **Turns by config**: one row for each turn, and one result column for each config.
4. **Misses**: one row for each distinct failed field. Configs with the same miss share one row. The Configs column shows `all` when every config has the miss.

The Result column holds `PASS`, `FAIL` or `-`. A `-` means the run was `--raw` or the turn is absent.

After the tables, add at most five short sentences:

- Name the config with the most passed turns.
- Name the turns that fail in every config. They point to a bug in the code or in the data.
- Name the turns that fail in one config only. They point to a memory or retrieval cause.
- Do not claim a pass that the tables do not show.
- If a command fails, show the error text. Do not hide it.

## See one turn in full

To see the bot reply and the full `actual` record of one turn:

```
uv run python -m src.show_run --config hybrid_mem --turn 24
```

To see the bot replies of all failed turns:

```
uv run python -m src.show_run --config hybrid_mem --failed
```

## Related commands

| Task | Command |
| --- | --- |
| Run the unit tests | `uv run pytest` |
| Check the data files | `uv run python -m src.validate_data` |
| Run Session A for each history strategy | `uv run python -m src.run_history` |
| Run the turns and the probes together (not part of this skill) | `uv run python -m src.run --config hybrid_mem` |
