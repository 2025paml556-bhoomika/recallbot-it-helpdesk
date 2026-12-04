## Appendix A. AI-use declaration

[[STUDENT: check every line of this page. Change it to match what you did. The draft comes from the project record. It does not know which tools you opened.]]

**Tools.** An AI coding agent inside the Cursor editor wrote and debugged most of the code in `src/` and `tests/`, drafted the knowledge-base documents, and drafted this report. The chat model `qwen3:4b-instruct` (through Ollama) runs the bot, the NLU, the summary, the reflection and the judge. All numbers in this report come from my own runs: `logs/calls.jsonl` is written by `src/logger.py` and was never edited. Tables are built from the log and the result files by `src/report_tables.py`.

**What I did myself.** [[STUDENT: write what you did. Examples: chose the domain data, ran each command, read each result, decided what to report, rated the judge-check rows.]]

**One case where the AI was wrong.**

- **Suggestion.** The first judge prompt (`skills/judge_prompt_v1.md`) and its result file marked a reply correct when the probe expected a fact and the bot said "I don't know."
- **How I found it.** A text search for "don't know" in the `answer` column of `results/probe_results.csv` found 14 rows with `correct` = 1. They sat in categories R, E and K (for example `abl-no_rag-r56`, P03, P02, P08, P09 and P10). This made `no_rag` look better than it was.
- **What I changed.** `skills/judge_prompt_v2.md` makes the judge write first whether the reply states a value. A reply that states no value cannot match a real expected answer. I re-ran the judge. The same search now finds 0 rows in the 76 rows of the file.
- **Limit.** The same 4B model still judges. The hand check is the control.

[[STUDENT: you may replace this case with one from your own work, if you have a better one. A second candidate: the first version of the history run reused a stale summary file, so 3 runs logged no `summary` call. The log showed it. The fix is in `src/run_history.py`.]]
