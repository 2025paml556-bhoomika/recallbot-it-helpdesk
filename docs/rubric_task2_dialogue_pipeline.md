# Task 2. Dialogue pipeline and short-term memory (4 marks)

Source: `docs/requirements.pdf`, section "Tasks (20 marks)", Table 8 and Table 9.

## Task text

Build the pipeline from the problem statement, then run Session A with three short-term memory strategies, using the same system prompt, model and decoding settings:

1. `full`: the whole history in every prompt.
2. `trim`: only the last k turns (k from your variant).
3. `summary`: a rolling summary written by a second LLM call, plus the last 2 turns.

The state tracker stays on in all three, so differences come from the history strategy.

### 2(a) Pipeline, prompts and procedural memory (1.5)

- A diagram of NLU, state tracker, dialogue manager, tools, memory stores and NLG, labelled with your own function names.
- Report your NLU approach (rules, zero-shot, LLM or hybrid) and its accuracy on at least 20 labelled utterances.
- List your state-tracker fields.
- Keep your system prompt and your task's step list as versioned files in `skills/` (procedural memory).
- Explain how the prompt covers persona, scope, error handling and output format.
- State your decoding settings for task turns and for open turns, and why.

### 2(b) Short-term memory strategies (1)

- One plot of input tokens per turn for all three strategies, drawn from `calls.jsonl`.
- The total tokens including the extra summary calls.

### 2(c) Context-handling analysis (1.5)

- Probe accuracy for each strategy on the Session A probes.
- For each strategy, name one failed probe and the turn where the information was lost or distorted.
- State the first turn whose facts `trim` can no longer recall.
- For each state follow-up and clarification case, show the state that resolved it or the clarification question asked.
- Show that the database write ran only after confirmation.

## Rubric (Table 8)

| Criterion | Max | Full marks | Partial | Little or none |
| --- | --- | --- | --- | --- |
| 2(a) Pipeline, prompts and procedural memory | 1.5 | Diagram matches the code; NLU accuracy measured; state fields listed; `skills/` files loaded at run time; prompt covers persona, scope, error handling and format; decoding choices justified (1.5) | Diagram generic, NLU not measured, or prompt or decoding not justified (0.75 to 1) | Single prompt with no state tracker or tools (0 to 0.5) |
| 2(b) Short-term memory strategies | 1 | All three strategies work; plot drawn from `calls.jsonl` with summary-call overhead in the totals (1) | One strategy flawed, or plot not traceable to logs (0.5) | Missing (0) |
| 2(c) Context-handling analysis | 1.5 | Accuracy per strategy; each failure tied to a turn; trim cut-off turn stated; follow-ups and clarification traced to the state; write confirmed first (1.5) | Accuracies given, explanations generic, or state handling not traced (0.75 to 1) | No accuracies or no failure analysis (0 to 0.5) |

## Integrity gates (Table 9)

| Gate | Condition | Effect |
| --- | --- | --- |
| G1 | `calls.jsonl` or `hit_rate.csv` missing, edited, or inconsistent with numbers in the report | 2(b), 2(c), 3(b), 4(a) and 4(b) capped at half marks; suspected fabrication referred under the institute's academic integrity policy |
| G5 | In the viva, the student cannot explain how the submission does a task | Marks for that task revised in line with the viva |
