"""Task 3(e): the context table of one real Session B turn.

The turn runs on a copy of the hybrid_mem state saved after Session B of r73.
The copy keeps memory/ and the database of the run unchanged. The model calls
are logged under the run id of this process.

    uv run python -m src.context_example

It writes results/context_budget_sessionB.csv and prints the parts.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from src.agent import Session
from src.config import CONTEXT_WINDOW, PROMPT_BUDGET, REPLY_RESERVE_TOKENS, ROOT
from src.context_builder import write_table
from src.memory import Memory

SOURCE = ROOT / "results" / "runs" / "hybrid_mem"
OUT_PATH = ROOT / "results" / "context_budget_sessionB.csv"
USER = "U1"
SESSION = "B"
CONFIG = "hybrid_mem"
# A recall turn first, so the window holds one earlier turn. Then a KB question.
EARLIER = "What did I decide about the laptop, repair or refresh?"
CURRENT = "What does ERR-VPN-809 mean?"


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        memory_root = Path(tmp) / "memory"
        db_path = Path(tmp) / "helpdesk.sqlite"
        shutil.copytree(SOURCE / "memory", memory_root)
        shutil.copy(SOURCE / "helpdesk.sqlite", db_path)
        session = Session(
            USER,
            SESSION,
            db_path=db_path,
            memory=Memory(USER, SESSION, root=memory_root),
            strategy="trim",
            config=CONFIG,
        )
        for text in (EARLIER, CURRENT):
            session.ingest(text)
            decision = session.decide(text)
            reply = session.reply(text, decision)
            print(f"user : {text}\nbot  : {reply}\n")
        built = session.context
        write_table(built, OUT_PATH)
        print(f"window {CONTEXT_WINDOW}, reply reserve {REPLY_RESERVE_TOKENS}, prompt budget {PROMPT_BUDGET}")
        for row in built.table():
            print(f"  {row['part']:22} {row['tokens']:5}  {row['memory_type']:20} {row['location']}")
        print(f"wrote {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
