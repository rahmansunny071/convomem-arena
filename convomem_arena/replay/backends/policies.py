"""When a backend may write.

- `every_turn`: after every turn. Realistic, and the only policy whose scores may be ranked.
- `labelled_turns`: only after evidence turns (the stream's labels). An oracle: it writes exactly
  where a fact is, so its call and write scores are trivially high. Runs using it are flagged
  `oracle` and left out of rankings.
"""

from __future__ import annotations

from typing import Protocol

from convomem_arena.replay.stream import Turn

ORACLE_POLICIES = {"labelled_turns"}


class WritePolicy(Protocol):
    name: str

    def should_update(self, turn: Turn) -> bool: ...


class EveryTurn:
    name = "every_turn"

    def should_update(self, turn: Turn) -> bool:
        return True


class LabelledTurns:
    name = "labelled_turns"

    def should_update(self, turn: Turn) -> bool:
        return turn.is_evidence


POLICIES: dict[str, type] = {"every_turn": EveryTurn, "labelled_turns": LabelledTurns}


def get_policy(name: str) -> WritePolicy:
    if name not in POLICIES:
        raise KeyError(f"unknown write policy {name!r} (known: {', '.join(sorted(POLICIES))})")
    return POLICIES[name]()
