"""Send a persona's user turns, in order, to a harness under test and record each turn.

The driver is assistant-agnostic: a `Harness` is anything that can start one thread, take one
user turn at a time and report what happened (reply, memory calls, writes, injections). The
driver records what the harness reports and never interprets it; the metrics do that.

Replay has no simulated user. When a harness pauses to ask the user something, the turn is
recorded as `suspended` and the next recorded user turn is sent without an answer.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from convomem_arena.replay.guards import check_fresh_workdir, rollout_workdir
from convomem_arena.replay.stream import Stream, Turn
from convomem_arena.replay.trace import (
    Injection,
    MemoryCall,
    RunConfig,
    RunDir,
    RunDirError,
    TextRef,
    TurnRecord,
    WriteEvent,
)

_OK_STATUSES = ("completed", "suspended")  # what a harness may report


@dataclass
class TurnResult:
    reply: str | None = None
    status: Literal["completed", "suspended"] = "completed"
    suspended_reason: str | None = None  # the harness paused to ask the user
    memory_calls: list[MemoryCall] = field(default_factory=list)
    writes: list[WriteEvent] = field(default_factory=list)
    injections: list[Injection] = field(default_factory=list)
    notes: dict = field(default_factory=dict)  # harness-specific observations, no text


class TurnError(Exception):
    """A turn failed. `partial` holds what the harness observed before it failed."""

    def __init__(self, message: str, partial: TurnResult | None = None) -> None:
        super().__init__(message)
        self.partial = partial


class TransportError(TurnError):
    """The harness could not reach the assistant; the turn may be retried if nothing was
    written."""


@dataclass
class RunContext:
    run_id: str
    run_dir: Path
    workdir: Path  # fresh, per run
    stream: Stream
    config: RunConfig
    # True when this call continues an existing run: `start()` should reattach to the thread
    # it opened for `run_id` (keep what it needs under `workdir`) instead of opening a new one.
    resumed: bool = False
    already_recorded: int = 0


class Harness(Protocol):
    name: str
    version: str | None

    async def start(self, run: RunContext) -> None: ...  # new thread, or reattach if resumed

    async def send(self, turn: Turn) -> TurnResult: ...  # one user turn, until it ends

    async def close(self) -> None: ...


@dataclass
class ReplaySummary:
    run_dir: Path
    sent: int = 0
    completed: int = 0
    suspended: int = 0
    errors: int = 0
    already_recorded: int = 0
    stopped_early: bool = False

    def as_dict(self) -> dict:
        return {
            "run_dir": str(self.run_dir),
            "sent": self.sent,
            "completed": self.completed,
            "suspended": self.suspended,
            "errors": self.errors,
            "already_recorded": self.already_recorded,
            "stopped_early": self.stopped_early,
        }


def select_turns(stream: Stream, max_turns: int | None, smoke: bool) -> list[Turn]:
    """All turns, or the first `max_turns`; a smoke run adds the first evidence turn if the
    limit would leave it out, so one memory-relevant turn is always exercised."""
    if max_turns is None:
        return list(stream.turns)
    chosen = list(stream.turns[:max_turns])
    if smoke and not any(t.is_evidence for t in chosen):
        first = next((t for t in stream.turns if t.is_evidence), None)
        if first is not None:
            chosen.append(first)
    return chosen


# Fields that must match for a resumed run to continue an existing run directory.
_RESUME_KEYS = (
    "harness",
    "backend",
    "write_policy",
    "retrieval_mode",
    "stream",
    "stream_hash",
    "smoke",
    "max_turns",
)


def _check_resumable(existing: RunConfig, wanted: RunConfig) -> None:
    old, new = existing.model_dump(), wanted.model_dump()
    differ = [k for k in _RESUME_KEYS if old[k] != new[k]]
    if differ:
        raise RunDirError(f"cannot resume: the run was made with different {', '.join(differ)}")


def _record(turn: Turn, result: TurnResult | None, status: str, **kw) -> TurnRecord:
    result = result or TurnResult()
    return TurnRecord(
        turn_id=turn.id,
        position=turn.position,
        user_text_ref=TextRef.of(turn),
        reply=result.reply,
        status=status,
        suspended_reason=result.suspended_reason if status == "suspended" else None,
        memory_calls=result.memory_calls,
        writes=result.writes,
        injections=result.injections,
        notes=result.notes,
        **kw,
    )


_URL_PASSWORD = re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]+@")
_QUERY_VALUE = re.compile(r"([?&][^=&\s#]+)=[^&\s#]*")
_AUTH_TOKEN = re.compile(r"\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)


def scrub_error(text: str) -> str:
    """Remove what could be a credential from an error message before it is recorded:
    `user:password@` in a URL, query-string values and `Bearer`/`Basic` tokens."""
    text = _URL_PASSWORD.sub("[redacted]@", text)
    text = _QUERY_VALUE.sub(r"\1=[redacted]", text)
    return _AUTH_TOKEN.sub(r"\1 [redacted]", text)


async def _send_one(
    harness: Harness,
    turn: Turn,
    timeout: float | None,
    retries: int,
    sleep: Callable[[float], object],
) -> tuple[TurnRecord, bool]:
    """Send one turn; return its record and whether the run must stop (the driver's own
    timeout: the assistant may still be working, so the next turn would break the order)."""
    started = time.time()
    clock = time.monotonic()
    attempt = 0

    def fail(partial: TurnResult | None, message: str) -> TurnRecord:
        return _record(
            turn,
            partial,
            "error",
            error=scrub_error(message),
            started_at=started,
            duration_s=time.monotonic() - clock,
        )

    while True:
        try:
            async with asyncio.timeout(timeout) as scope:
                result = await harness.send(turn)
            if result.status not in _OK_STATUSES:
                return fail(result, f"harness returned invalid status {result.status!r}"), False
            return (
                _record(
                    turn,
                    result,
                    result.status,
                    started_at=started,
                    duration_s=time.monotonic() - clock,
                ),
                False,
            )
        except TransportError as err:
            wrote = bool(
                err.partial
                and (
                    err.partial.writes
                    or any(
                        c.kind in {"write", "update", "delete"} for c in err.partial.memory_calls
                    )
                )
            )
            if wrote or attempt >= retries:
                message = f"{err} (not retried: it wrote memory)" if wrote else str(err)
                return fail(err.partial, message), False
            attempt += 1
            await sleep(min(2.0**attempt, 30.0))
        except TimeoutError as err:
            if scope.expired():
                # The assistant may still be working on the turn: never retried, run stops.
                return fail(None, f"timed out after {timeout}s"), True
            return fail(None, f"harness raised TimeoutError: {err}"), False
        except TurnError as err:
            return fail(err.partial, str(err)), False


async def replay(
    harness: Harness,
    stream: Stream,
    run_dir: str | Path,
    config: RunConfig,
    *,
    resume: bool = False,
    timeout: float | None = 600.0,
    retries: int = 2,
    fail_fast: bool = False,
    sleep: Callable[[float], object] = asyncio.sleep,
    probes: bool | None = None,
    probe_k: int = 5,
) -> ReplaySummary:
    """Replay `stream` through `harness` into `run_dir`, one turn at a time, in one thread.

    A new run refuses a directory that already holds one. With `resume`, turns already in
    `traces.jsonl` are skipped, but only when the config and the stream match the recorded run.

    After the last turn, a harness with a `memory_backend()` is probed: `probes.jsonl` and
    `snapshot.json` are written (see `replay.probes`). `probes=None` probes when the harness has
    one, `True` requires one, `False` never probes; a run that stopped early is not probed.
    A turn that exceeds `timeout` stops the run too: the assistant may still be working on it.
    """
    backend_of = getattr(harness, "memory_backend", None)
    if probes and backend_of is None:
        raise ValueError("probes need a harness with a memory_backend() method")
    path = Path(run_dir)
    if resume:
        if not (path / "config.json").exists():
            raise RunDirError(f"cannot resume: no run in {path}")
        run = RunDir(path)
        _check_resumable(run.config(), config)
        run.check_stream(stream)
    else:
        if not (path / "config.json").exists():
            check_fresh_workdir(path)
        run = RunDir.create(path, config, stream)
    done = run.recorded_ids()
    summary = ReplaySummary(run_dir=path)
    workdir = rollout_workdir(path, resume)
    context = RunContext(
        config.run_id, path, workdir, stream, config, resumed=resume, already_recorded=len(done)
    )

    try:
        await harness.start(context)
        for turn in select_turns(stream, config.max_turns, config.smoke):
            if turn.id in done:
                summary.already_recorded += 1
                continue
            record, stop = await _send_one(harness, turn, timeout, retries, sleep)
            run.append(record)
            summary.sent += 1
            if record.status == "completed":
                summary.completed += 1
            elif record.status == "suspended":
                summary.suspended += 1
            else:
                summary.errors += 1
                if fail_fast or stop:
                    summary.stopped_early = True
                    break
        if probes is not False and backend_of is not None and not summary.stopped_early:
            from convomem_arena.replay.probes import write_probes

            write_probes(run, stream, backend_of(), probe_k)
    finally:
        await harness.close()
    return summary


Step = TurnResult | Exception | Callable[[Turn], TurnResult]


class ScriptedHarness:
    """A test double: replies from a script keyed by turn id (a `TurnResult`, an exception to
    raise, or a list of those for successive attempts); unscripted turns complete with "ok".

    Records the thread it was started with and every turn it saw, in order."""

    name = "scripted"
    version = "1"

    def __init__(self, script: dict[str, Step | list[Step]] | None = None) -> None:
        self.script = {
            k: list(v) if isinstance(v, list) else [v] for k, v in (script or {}).items()
        }
        self.threads: list[str] = []
        self.seen: list[str] = []
        self.closed = False
        self.resumed = False

    async def start(self, run: RunContext) -> None:
        self.threads.append(f"thread-{run.run_id}")
        self.resumed = run.resumed

    async def send(self, turn: Turn) -> TurnResult:
        self.seen.append(turn.id)
        steps = self.script.get(turn.id)
        step: Step = (steps.pop(0) if len(steps) > 1 else steps[0]) if steps else TurnResult("ok")
        if isinstance(step, Exception):
            raise step
        if callable(step):
            return step(turn)
        return step

    async def close(self) -> None:
        self.closed = True


class EchoHarness(ScriptedHarness):
    """Replies "ok" to every turn and never calls memory: checks the plumbing of a live run
    (stream, run directory, resume) without any assistant."""

    name = "echo"

    def __init__(self) -> None:
        super().__init__()
