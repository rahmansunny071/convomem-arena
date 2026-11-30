"""Memory backends for replay (see `base.py` for the contract)."""

from convomem_arena.replay.backends.base import MemoryBackend, MemoryHit, MemoryItem
from convomem_arena.replay.backends.registry import (
    get_backend,
    list_backends,
    register_backend,
)


def _bm25(**options: str) -> MemoryBackend:
    from convomem_arena.replay.backends.bm25 import Bm25Backend

    return Bm25Backend(**options)


register_backend("bm25", _bm25)

__all__ = [
    "MemoryBackend",
    "MemoryHit",
    "MemoryItem",
    "get_backend",
    "list_backends",
    "register_backend",
]
