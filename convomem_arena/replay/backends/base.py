"""The memory backend contract: what a memory system must offer to be compared in replay.

A backend stores what it is told (`update`), returns what it finds (`search`) and can list
everything it holds (`snapshot`). The same two operations serve a wrapper that calls them
around a plain chat model and, later, a wrapper that exposes them to the model as tools.

State rule: a backend keeps all of its state in memory or under `run.workdir`, and takes every
path from `run.workdir` only. `reset` gives the rollout a fresh store; when `run.resumed` it
reloads whatever the backend persisted there instead, so a resumed run continues its own store.

Endpoints: a backend that talks to a model or embedding endpoint lists every URL it is configured
with in an optional `endpoints` attribute (not part of the Protocol), and its factory sets each
one explicitly rather than leaving a library to default to a hosted API. `--harness memory`
checks them with `guards.assert_allowed_endpoint` before the run starts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from convomem_arena.replay.driver import RunContext
from convomem_arena.replay.stream import Turn
from convomem_arena.replay.trace import WriteEvent


@dataclass(frozen=True)
class MemoryItem:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class MemoryHit:
    item: MemoryItem
    score: float


class MemoryBackend(Protocol):
    name: str
    version: str | None

    def reset(self, run: RunContext) -> None: ...  # fresh store for this rollout (or reload)

    def update(self, turn: Turn, reply: str | None) -> list[WriteEvent]: ...  # write path

    def search(self, query: str, k: int) -> list[MemoryHit]: ...  # retrieval path, best first

    def snapshot(self) -> list[MemoryItem]: ...  # everything currently stored, oldest first
