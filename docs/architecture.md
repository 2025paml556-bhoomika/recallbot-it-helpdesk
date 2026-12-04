# Architecture

Three diagrams show the system. The first shows one turn. The second shows the memory paths. The third shows the retrieval path.

## 1. Dialogue pipeline

```mermaid
flowchart TD
    userMsg[User message] --> ingest[Session.ingest]
    ingest --> forgetCheck{forget_request matches?}
    forgetCheck -->|yes| forgetPath[Memory.forget_request]
    forgetPath --> decide
    forgetCheck -->|no| understand[understand - NLU]
    understand --> merge[Session._merge - state tracker]
    merge --> load[Session._load_memory]
    load --> memLoad[Memory.load]
    memLoad --> record[Memory.record_turn]
    record --> noteDecision[Session._note_decision]
    noteDecision --> decide[Session.decide - dialogue manager]
    decide -->|slot missing| ask[Session._ask]
    decide -->|knowledge question| search[search_kb]
    decide -->|own ticket| ticket[get_ticket]
    decide -->|yes, slots full| book[book_it_slot]
    decide -->|question about the user| recallTool[Session._recall, Session._recall_all]
    decide -->|nothing to do| none[ACTION_NONE]
    ask --> reply[Session.reply - NLG]
    search --> reply
    ticket --> reply
    book --> reply
    recallTool --> reply
    none --> reply
    reply -->|ask or recall tool| fixed[return the sentence, no model call]
    reply -->|tool result| task[chat at temperature 0]
    reply -->|open turn| open[chat at temperature 0.7, top-p 0.9]
    task --> skills[load_skill reads skills/]
    open --> skills
    book --> db[(helpdesk.sqlite)]
    ticket --> db
```

`Session.ingest` checks for a forget request first. A forget request skips the NLU, so the model cannot store the value a second time. `Session.decide` returns `ACTION_NONE` for this turn. `Session.reply` returns the fixed line "I've forgotten that." and makes no model call.

`understand` labels the turn. `Session._merge` keeps the slots from earlier turns.

`Session.decide` either asks for the next missing slot or calls one tool. `book_it_slot` runs only after the user confirms.

`Session.reply` reads `skills/system_prompt_v2.md` from disk. It adds `skills/book_slot_steps_v1.md` only when the turn is about a visit.

A recalled fact or episode is already a sentence. `Session.reply` returns it with a citation and makes no model call.

## 2. Memory paths

```mermaid
flowchart LR
    subgraph read[Read - before the turn is handled]
        direction TB
        mload[Memory.load]
        mload -->|semantic on| srecall[SemanticMemory.recall]
        mload -->|episodic on| erecall[EpisodicMemory.recall]
        mload -->|target is all| everything[all_facts and newest episodes]
        mload --> wsum[WorkingMemory.summary - attribute, no method]
    end

    subgraph write[Write - after the turn is labelled]
        direction TB
        rturn[Memory.record_turn] --> extract[SemanticMemory.extract]
        extract --> remember[SemanticMemory.remember]
        remember -->|same key| supersede[SemanticMemory.remember sets the old row status to superseded]
        remember -->|new key| append[append active row]
        revent[Memory.remember_event] --> rate[rate - importance 1 to 10]
        rate --> eadd[EpisodicMemory.add]
    end

    subgraph forgetBox[Delete - on a forget request]
        direction TB
        freq[Memory.forget_request] --> sforget[SemanticMemory.forget]
        freq --> svalue[SemanticMemory.forget_value]
        freq --> eforget[EpisodicMemory.forget]
        sforget --> rebuildS[rewrite file and rebuild FAISS index]
        svalue --> rebuildS
        eforget --> rebuildE[rewrite file and rebuild FAISS index]
    end

    subgraph close[Close - when the session ends]
        direction TB
        send[Session.end] --> mend[Memory.end_session]
        mend --> wend[WorkingMemory.end]
        wend -->|summary exists| revent2[Memory.remember_event as note]
        mend --> mreflect[Memory.reflect - one chat call]
        mreflect --> ereflect[EpisodicMemory.reflect]
        ereflect --> eadd2[EpisodicMemory.add as reflection]
    end

    semFile[(memory/semantic.jsonl and FAISS index)]
    epiFile[(memory/episodic.jsonl and FAISS index)]
    workFile[(working summary file)]

    srecall --- semFile
    remember --- semFile
    sforget --- semFile
    erecall --- epiFile
    eadd --- epiFile
    eforget --- epiFile
    eadd2 --- epiFile
    wsum --- workFile
    wend --- workFile
```

Every read filters on `user`. One user cannot read the files of another user.

The ablation turns a read on or off. It does not change what is written. `ABLATION_USES` in `src/config.py` sets the switches.

| Config | Semantic read | Episodic read | KB read |
|---|---|---|---|
| `no_rag` | off | off | off |
| `hybrid` | off | off | on |
| `hybrid_sem` | on | off | on |
| `hybrid_mem` | on | on | on |

Memory types and their lifetime:

| Type | Class | File | Lifetime |
|---|---|---|---|
| Working | `WorkingMemory` in `src/history.py` | working summary file | Deleted when the session ends. |
| Semantic | `SemanticMemory` in `src/semantic_memory.py` | `memory/semantic.jsonl` | Kept until the user changes or forgets it. |
| Episodic | `EpisodicMemory` in `src/episodic_memory.py` | `memory/episodic.jsonl` | Kept. A forget removes it. |

The episodic score is `alpha * recency + beta * importance + gamma * cosine`. The function is `score()` in `src/episodic_memory.py`.

## 3. Retrieval path

```mermaid
flowchart TD
    q[Query] --> mode{mode}
    mode -->|dense| dense[vector_index.search - FAISS IndexFlatIP]
    mode -->|bm25| bm25[BM25.search - src/bm25.py]
    mode -->|hybrid| both[search_hybrid]
    both --> dense
    both --> bm25
    dense --> denseRank[dense ranking, top 20]
    bm25 --> bm25Rank[BM25 ranking, top 20]
    denseRank --> fuse[rrf.fuse, k = 60]
    bm25Rank --> fuse
    fuse --> hits[top-k hits]
    hits --> kept[Session._kept_hits]
    kept --> gate{any hit left above the 0.34 cosine cut-off?}
    gate -->|hits found, none kept| fallback[I don't know. No model call]
    gate -->|yes| assemble[context_builder.assemble]
    assemble --> prompt[prompt under the token budget]
```

BM25 and RRF are written in this project. `src/bm25.py` and `src/rrf.py` import no retrieval library.

The relevance cut-off is `RELEVANCE_THRESHOLD` in `src/search_kb.py`.

## Component map

| Brief component | Module | Main function or class |
|---|---|---|
| NLU | `src/nlu.py` | `understand` |
| State tracker | `src/agent.py` | `Session._merge`, `Session.slots_so_far` |
| Dialogue manager | `src/agent.py` | `Session.decide` |
| Tools | `src/tools.py` | `search_kb`, `get_ticket`, `raise_ticket`, `book_it_slot`, `update_slot` |
| Chunker | `src/chunker.py` | `chunk_document` |
| BM25 | `src/bm25.py` | `BM25`, `idf`, `term_weight` |
| RRF | `src/rrf.py` | `fuse` |
| Dense index | `src/vector_index.py` | `build`, `search` |
| Context budget | `src/context_builder.py` | `assemble`, `assert_budget` |
| Working memory | `src/history.py` | `WorkingMemory`, `window_text` |
| Semantic memory | `src/semantic_memory.py` | `SemanticMemory` |
| Episodic memory | `src/episodic_memory.py` | `EpisodicMemory`, `score`, `rate` |
| Reflection | `src/memory.py` | `Memory.reflect`, `Memory.end_session` |
| NLG | `src/agent.py` | `Session.reply` |
| Grounding | `src/grounding.py` | `chunk_cite`, `memory_cite` |
| Logging | `src/logger.py` | `log_call` |
