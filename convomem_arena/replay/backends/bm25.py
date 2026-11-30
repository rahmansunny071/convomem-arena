"""The offline baseline: every user turn is stored as an item and retrieved by BM25.

No model and no dependency beyond the package's own `servers.memory.BM25`. Items are appended
to `<workdir>/items.jsonl`; a resumed run reloads that file, and an item id is derived from the
turn id, so a turn sent twice (a crash between the write and the trace) overwrites its own item.
"""

from __future__ import annotations

import json
from pathlib import Path

from convomem_arena.replay.backends.base import MemoryHit, MemoryItem
from convomem_arena.replay.driver import RunContext
from convomem_arena.replay.stream import Turn
from convomem_arena.replay.trace import WriteEvent
from convomem_arena.servers.memory import BM25

ITEMS_FILE = "items.jsonl"


class Bm25Backend:
    name = "bm25"
    version = "1"

    def __init__(self) -> None:
        self.items: dict[str, MemoryItem] = {}
        self.path: Path | None = None
        self._index: BM25 | None = None

    def reset(self, run: RunContext) -> None:
        run.workdir.mkdir(parents=True, exist_ok=True)
        self.path = run.workdir / ITEMS_FILE
        self.items = {}
        self._index = None
        if run.resumed and self.path.exists():
            for line in self.path.read_text("utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.items[row["id"]] = MemoryItem(row["id"], row["text"], row["metadata"])
        else:
            self.path.write_text("", "utf-8")

    def update(self, turn: Turn, reply: str | None) -> list[WriteEvent]:
        assert self.path is not None, "reset() was not called"
        item = MemoryItem(f"m-{turn.id}", turn.text, {"turn_id": turn.id})
        op = "update" if item.id in self.items else "add"
        self.items[item.id] = item
        self._index = None
        row = {"id": item.id, "text": item.text, "metadata": item.metadata}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return [WriteEvent(op=op, item_id=item.id, text=item.text)]

    def search(self, query: str, k: int) -> list[MemoryHit]:
        items = list(self.items.values())
        if self._index is None:
            self._index = BM25([i.text for i in items])
        return [MemoryHit(items[i], score) for i, score in self._index.top(query, k)]

    def snapshot(self) -> list[MemoryItem]:
        return list(self.items.values())
