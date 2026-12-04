## Appendix B. Prompts

Every prompt below is copied from its source file when the report is built. The source path is in each heading.

**RAG prompt (user message of a reply call).** `context_builder.assemble` builds it from these parts, in this order: `Long-term memory:` (facts and episodes, each with its `[mem:id]`), `Earlier conversation:`, `Retrieved knowledge:` (each passage with its `[doc_id#chunk_id]`), `Tool result:` and `Current message:`. A part with no lines is left out. The system message is the system prompt below.

**Extraction and importance.** These two steps are rules, not prompts (`SemanticMemory.extract` and `episodic_memory.rate`). The log shows them as `extract` and `importance` lines with the model name `rule` and 0 tokens.

### System prompt (`skills/system_prompt_v2.md`)

<<PROMPT:skills/system_prompt_v2.md>>

### Booking steps (`skills/book_slot_steps_v1.md`)

<<PROMPT:skills/book_slot_steps_v1.md>>

### NLU prompt (`SYSTEM_PROMPT` in `src/nlu.py`)

<<PROMPT:py:src.nlu:SYSTEM_PROMPT>>

### Summary prompt (`SUMMARY_SYSTEM` in `src/history.py`)

<<PROMPT:py:src.history:SUMMARY_SYSTEM>>

### Reflection prompt (`REFLECT_SYSTEM` in `src/memory.py`)

<<PROMPT:py:src.memory:REFLECT_SYSTEM>>

### Probe judge prompt (`skills/judge_prompt_v2.md`)

<<PROMPT:skills/judge_prompt_v2.md>>

### Rubric judge prompt (`skills/rubric_prompt_v2.md`)

<<PROMPT:skills/rubric_prompt_v2.md>>
