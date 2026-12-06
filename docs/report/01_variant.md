# RecallBot V06: corporate IT helpdesk

Bhoomika Bathla, BITS ID 2025paml556. Variant V06. Twist A: multi-user isolation. Window k = 4 turns. Context window 4,096 tokens. Scale 100,000 daily users.

## 1. Variant, models and hardware

| Item | Value |
|---|---|
| Chat model | `qwen3:4b-instruct`, served by Ollama. One model for every configuration. `num_ctx` is 4,096 on every call (`src/llm.py`). |
| Tokenizer | `Qwen/Qwen3-4B-Instruct-2507`. It counts chunks, prompts and the budget. |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2`. 384 dimensions. Mean pooling, then L2 normalisation (`src/embedder.py`). |
| Index | FAISS `IndexFlatIP`. 77 vectors: 58 chunks of 128 tokens and 19 chunks of 512 tokens. |
| Hardware | Intel Core i9-13900K (24 cores), 31.8 GB RAM, NVIDIA RTX 3060. Python 3.12. |
| Judge | The same `qwen3:4b-instruct` model, at temperature 0. Probe verdicts: the last 76 lines of `judge-r73` and 18 lines of `judge-r85`. Rubric ratings: 60 lines of `judge-rep-r78`. |

**Runs used in this report.** The log has <<LOG_LINES>> lines when this report was built. The first line is `abl-no_rag-r54`. Lines with a null `config` are build and test lines. The report does not use them.

| Use | Run ids |
|---|---|
| 4(a) ablation, 4(b), 3(f) | `abl-<config>-r73` (Session A and Session B in two processes) |
| 2(b), 2(c) | `stm-full-r84`, `stm-trim-r84`, `stm-summary-r84` |
| 3(b) | `hitrate-r69` |
| 4(c) | `abl-hybrid_mem-r74` (session C, U1), `abl-hybrid_mem-r89` (session C, U2, S1 only) |
| 4(a) rubric | `judge-rep-r78` (prompt v2). `judge-rep-r77` used prompt v1. It is superseded. |
| 2(a) NLU, 3(c), 3(d), 3(e), 5(b) | `rep-r76`, `rep-r77`, `rep-r79`, `abl-hybrid_mem-rep-r79` |

Runs `r72` stopped when a tool timed out. The report does not use them. The log was never edited. Evidence for gate G3: in each `abl-*-r73` run, Session A and Session B have different `pid` values (for example `hybrid_mem`: 13088 and 2188).

## 2. Architecture

<<DIAGRAM>>

Figure 1. One turn, the four memory types and retrieval. Every label is a function or class in `src/`.

| Part | Function |
|---|---|
| NLU | `nlu.understand` |
| State tracker | `Session._merge`, slots in `Session.slots` |
| Dialogue manager | `Session.decide` |
| Tools | `tools.search_kb`, `get_ticket`, `latest_booking`, `raise_ticket`, `book_it_slot`, `update_slot` |
| Retrieval | `search_kb.search_hybrid`, `bm25.BM25.search`, `vector_index.search`, `rrf.fuse` |
| Working memory | `history.WorkingMemory`, `history.window_text` |
| Semantic memory | `SemanticMemory.extract`, `remember`, `recall`, `forget` |
| Episodic memory | `EpisodicMemory.add`, `recall`, `score`, `rate`, `Memory.reflect` |
| Procedural memory | `skills/system_prompt_v3.md` (v2 in r73), `skills/book_slot_steps_v1.md`, read by `agent.load_skill` |
| NLG | `Session.reply`, then `llm.chat` |
| Context budget | `context_builder.assemble`, `assert_budget` |
