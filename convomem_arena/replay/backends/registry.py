"""Backends by name. A factory is called only when the backend is built, so an optional library
is imported on first use and listing backends never imports one."""

from __future__ import annotations

from collections.abc import Callable

from convomem_arena.replay.backends.base import MemoryBackend

BackendFactory = Callable[..., MemoryBackend]

_FACTORIES: dict[str, BackendFactory] = {}


def register_backend(name: str, factory: BackendFactory) -> None:
    if name in _FACTORIES:
        raise ValueError(f"backend {name!r} is already registered")
    _FACTORIES[name] = factory


def list_backends() -> list[str]:
    return sorted(_FACTORIES)


def get_backend(name: str, **options: str) -> MemoryBackend:
    if name not in _FACTORIES:
        raise KeyError(f"unknown backend {name!r} (known: {', '.join(list_backends())})")
    return _FACTORIES[name](**options)
