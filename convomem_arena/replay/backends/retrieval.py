"""How stored memory reaches the chat model: everything, or the top k hits for the turn.

Both modes return the text to inject and the trace pieces for the turn. One `Injection` is
recorded every turn (empty when nothing is injected) so later metrics have a fixed denominator.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from convomem_arena.replay.backends.base import MemoryBackend, MemoryItem
from convomem_arena.replay.stream import Turn
from convomem_arena.replay.trace import Injection, MemoryCall

MODES = ("topk", "inject_all")


@dataclass
class Retrieved:
    text: str
    injection: Injection
    calls: list[MemoryCall] = field(default_factory=list)


def render(items: list[MemoryItem]) -> str:
    return "\n".join(f"- {i.text}" for i in items)


def _retrieved(items: list[MemoryItem], calls: list[MemoryCall]) -> Retrieved:
    text = render(items)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None
    return Retrieved(
        text, Injection(item_ids=[i.id for i in items], chars=len(text), text_hash=digest), calls
    )


def inject_all(backend: MemoryBackend, char_budget: int | None = None) -> Retrieved:
    """Everything stored; with a budget, the newest whole items that fit, in snapshot order."""
    items = backend.snapshot()
    if char_budget is not None:
        kept: list[MemoryItem] = []
        used = 0
        for item in reversed(items):
            cost = len(item.text) + 2 + (1 if kept else 0)  # "- " prefix, newline
            if used + cost > char_budget:
                break
            kept.append(item)
            used += cost
        items = kept[::-1]
    return _retrieved(items, [])


def topk(backend: MemoryBackend, turn: Turn, k: int) -> Retrieved:
    """The `k` best hits for the turn's text, best first; recorded as a `search` call."""
    hits = backend.search(turn.text, k)
    call = MemoryCall(
        kind="search",
        tool="backend.search",
        query_or_content=turn.text,
        result_ids=[h.item.id for h in hits],
    )
    return _retrieved([h.item for h in hits], [call])
