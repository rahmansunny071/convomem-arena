"""A plain chat model with a memory backend wrapped around it.

Per turn: retrieve from the backend (`topk` or `inject_all`) and put the memory in the prompt,
ask the chat model, then let the write policy decide whether the backend gets `update(turn,
reply)`. The model sees the memory block and the current user message only, never the earlier
thread, otherwise memory would not be what is measured.

Trace content: `WriteEvent.text` is the stored item text and the topk `search` call carries the
query (as the vellum harness does); an `Injection` holds ids, size and a hash only. All of it
stays in the run directory.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import urllib.error
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from typing import Protocol

from convomem_arena.judge_client import JudgeEndpoint, chat
from convomem_arena.replay.backends.base import MemoryBackend
from convomem_arena.replay.backends.policies import WritePolicy
from convomem_arena.replay.backends.retrieval import inject_all, topk
from convomem_arena.replay.driver import RunContext, TransportError, TurnError, TurnResult
from convomem_arena.replay.guards import (
    assert_allowed_endpoint,
    assert_telemetry_off,
    force_telemetry_off,
    redirect_home,
)
from convomem_arena.replay.stream import Turn
from convomem_arena.replay.trace import MemoryCall

PREAMBLE = (
    "You are a helpful assistant with a memory of earlier conversations with this user. "
    "The memory below may help you answer; use it when it is relevant."
)
PREAMBLE_HASH = hashlib.sha256(PREAMBLE.encode("utf-8")).hexdigest()[:12]


class ChatModel(Protocol):
    async def reply(self, prompt: str) -> str: ...


class EndpointChat:
    """An OpenAI-compatible chat endpoint (the transport of `judge_client.chat`).

    Connection problems and timeouts raise `TransportError` (the turn was not delivered, so
    it may be retried); a malformed response raises `TurnError`."""

    def __init__(
        self,
        endpoint: JudgeEndpoint,
        chat_fn: Callable[[JudgeEndpoint, str], str] = chat,
        allow_hosts: Iterable[str] = (),
    ) -> None:
        self.allow_hosts = tuple(allow_hosts)
        assert_allowed_endpoint(endpoint.base_url, self.allow_hosts)
        self.endpoint = endpoint
        self.chat_fn = chat_fn

    async def reply(self, prompt: str) -> str:
        # outside the try below: a refusal is a GuardError, never a retried TransportError
        assert_allowed_endpoint(self.endpoint.base_url, self.allow_hosts)
        try:
            return await asyncio.to_thread(self.chat_fn, self.endpoint, prompt)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as err:
            raise TransportError(f"chat endpoint failed: {type(err).__name__}") from None
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as err:
            raise TurnError(f"malformed chat response: {type(err).__name__}") from None


def build_prompt(memory: str, user_text: str) -> str:
    return f"{PREAMBLE}\n\nMemory:\n{memory or '(empty)'}\n\nUser message:\n{user_text}"


class MemoryAugmentedHarness:
    name = "memory"
    version = "1"

    def __init__(
        self,
        chat_model: ChatModel,
        backend: MemoryBackend,
        policy: WritePolicy,
        retrieval: str = "topk",
        *,
        k: int = 5,
        char_budget: int | None = None,
    ) -> None:
        if retrieval not in ("topk", "inject_all"):
            raise ValueError(f"unknown retrieval mode {retrieval!r}")
        self.chat_model = chat_model
        self.backend = backend
        self.policy = policy
        self.retrieval = retrieval
        self.k = k
        self.char_budget = char_budget
        self._home = ExitStack()

    def describe(self) -> dict:
        """What `config.json` records about this harness (no secrets, no text)."""
        return {
            "preamble_hash": PREAMBLE_HASH,
            "top_k": self.k if self.retrieval == "topk" else None,
            "char_budget": self.char_budget if self.retrieval == "inject_all" else None,
        }

    def memory_backend(self) -> MemoryBackend:
        """The backend the driver probes after the last turn."""
        return self.backend

    async def start(self, run: RunContext) -> None:
        force_telemetry_off()
        try:
            self._home.enter_context(redirect_home(run.workdir))
            self.backend.reset(run)
            assert_telemetry_off()
        except BaseException:
            self._home.close()
            raise

    async def send(self, turn: Turn) -> TurnResult:
        if self.retrieval == "topk":
            got = topk(self.backend, turn, self.k)
        else:
            got = inject_all(self.backend, self.char_budget)
        result = TurnResult(memory_calls=list(got.calls), injections=[got.injection])
        try:
            result.reply = await self.chat_model.reply(build_prompt(got.text, turn.text))
        except TurnError as err:
            err.partial = result
            raise
        if self.policy.should_update(turn):
            try:
                events = self.backend.update(turn, result.reply)
            except Exception as err:  # noqa: BLE001 - the turn may have written: never retried
                raise TurnError(f"backend update failed: {type(err).__name__}", result) from None
            result.writes = events
            result.memory_calls.append(
                MemoryCall(
                    kind="write",
                    tool="backend.update",
                    query_or_content=turn.text,
                    result_ids=[e.item_id for e in events if e.item_id],
                )
            )
        return result

    async def close(self) -> None:
        self._home.close()
