"""Replay a persona through a dedicated Vellum test instance, one turn at a time.

Only ever point this at a freshly hatched test instance (`vellum hatch --disable-platform`),
never at an everyday assistant: with a baseline it restores a snapshot over the instance's
workspace, and every replayed turn writes to its memory.

Per turn it sends the user text with `vellum message` on the run's conversation key, reads the
finished turn's MLflow trace, then waits until the memory worker is idle (capped by `settle_s`) and
diffs the instance's memory against the state before the turn:

- memory calls: the trace's `tool.remember` / `tool.recall` / `tool.delete_memory_page` spans
  (other tools are not memory and are skipped);
- writes: new buffer entries and new or changed concept pages, attributed to the turn in which
  they first appear (so a write that lands after the turn's own trace counts for that turn, and one
  that lands later counts for a later turn, which windowed metrics match);
- injections: the concept pages memory v3 chose for the turn (`memory.v3.retrieve` span), each
  once; the capability pages it also chooses (skills, CLI docs) are not memory and only counted;
- suspended: the trace has an `ask_question` tool call (Vellum asked the user something).

All Vellum access goes through `vellum_eval.instance.VellumInstance`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from convomem_arena.replay.driver import RunContext, TransportError, TurnError, TurnResult
from convomem_arena.replay.stream import Turn
from convomem_arena.replay.trace import Injection, MemoryCall, WriteEvent
from convomem_arena.vellum_eval.instance import VellumInstance, reply_text

KINDS = {"remember": "write", "recall": "search", "delete_memory_page": "delete"}
ASK_TOOLS = {"ask_question"}
STATE_FILE = "vellum_state.json"  # memory state after the last turn, under the run's workdir


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json(value):
    while isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return value
    return value


def _span_io(span: dict, key: str) -> object:
    return _json((span.get("attributes") or {}).get(key))


def memory_calls(trace: dict) -> list[MemoryCall]:
    calls = []
    for span in trace.get("spans", []):
        name = span.get("name") or ""
        if not name.startswith("tool."):
            continue
        tool = name.removeprefix("tool.")
        if tool not in KINDS:
            continue
        inputs = _span_io(span, "mlflow.spanInputs")
        raw = _json(inputs.get("input")) if isinstance(inputs, dict) else inputs
        args = raw if isinstance(raw, dict) else {}
        text = args.get("content") if tool == "remember" else args.get("query")
        if text is None and isinstance(raw, str):
            text = raw  # clipped tool input is not valid JSON: keep what was captured
        status = span.get("status") or {}
        code = (
            (status.get("status_code") or status.get("code")) if isinstance(status, dict) else None
        )
        failed = code in {"ERROR", "STATUS_CODE_ERROR"}
        calls.append(
            MemoryCall(
                kind=KINDS[tool],
                tool=tool,
                query_or_content=text if isinstance(text, str) else None,
                error="tool returned an error" if failed else None,
            )
        )
    return calls


def chosen_pages(trace: dict) -> list[str]:
    for span in trace.get("spans", []):
        if span.get("name") == "memory.v3.retrieve":
            outputs = _span_io(span, "mlflow.spanOutputs")
            chosen = outputs.get("chosen") if isinstance(outputs, dict) else None
            return [c["slug"] for c in chosen or [] if isinstance(c, dict) and c.get("slug")]
    return []


def asked_the_user(trace: dict) -> bool:
    return any((s.get("name") or "").removeprefix("tool.") in ASK_TOOLS for s in trace["spans"])


class MemoryState:
    """Buffer entries (as a multiset) and concept pages at one moment."""

    def __init__(self, buffer: list[str], pages: dict[str, str]) -> None:
        self.buffer = buffer
        self.pages = pages

    def writes_since(self, before: MemoryState) -> list[WriteEvent]:
        remaining = list(before.buffer)
        out = []
        for entry in self.buffer:
            if entry in remaining:
                remaining.remove(entry)
            else:
                out.append(WriteEvent(op="add", item_id=f"buffer:{_sha(entry)[:12]}", text=entry))
        for slug, text in sorted(self.pages.items()):
            old = before.pages.get(slug)
            if old != text:
                op = "add" if old is None else "update"
                out.append(WriteEvent(op=op, item_id=f"page:{slug}", text=text))
        for slug in sorted(set(before.pages) - set(self.pages)):
            out.append(WriteEvent(op="delete", item_id=f"page:{slug}"))
        return out


class VellumHarness:
    name = "vellum"
    version = "1"

    def __init__(
        self,
        instance: VellumInstance,
        *,
        baseline: str | Path | None = None,
        settle_s: float = 60.0,
        poll_s: float = 2.0,
        trace_timeout_s: float = 480.0,  # with settling, under the driver's 600 s timeout
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.instance = instance
        self.baseline = Path(baseline).expanduser() if baseline else None
        self.settle_s = settle_s
        self.poll_s = poll_s
        self.trace_timeout_s = trace_timeout_s
        self.clock = clock
        self.sleep = sleep
        self.key: str | None = None
        self.state: MemoryState | None = None
        self.state_file: Path | None = None

    def describe(self) -> dict:
        """What `config.json` records about this harness (no secrets, no text)."""
        return {
            "instance": self.instance.name,
            "vellum_source_commit": self.instance.source_commit(),
            "baseline": self.baseline.name if self.baseline else None,
            "settle_s": self.settle_s,
            "retrospective_every": None,
        }

    def _state(self) -> MemoryState:
        return MemoryState(self.instance.buffer_lines(), self.instance.concept_pages())

    def _start(self, run: RunContext) -> None:
        # On resume the memory built so far is part of the run: never restore over it.
        if self.baseline and not run.resumed:
            self.instance.restore(self.baseline)
        else:
            self.instance.wait_healthy()
        self.key = f"convomem-replay:{run.run_id}"  # the same key reattaches on resume
        self.state_file = Path(run.workdir) / STATE_FILE if run.workdir else None
        # On resume, diff against the state after the last turn, so writes made since a crash
        # land on the next turn instead of being absorbed into the starting snapshot.
        saved = self._load_state() if run.resumed else None
        self.state = saved or self._state()

    def _load_state(self) -> MemoryState | None:
        if not self.state_file or not self.state_file.exists():
            return None
        try:
            data = json.loads(self.state_file.read_text())
            buffer, pages = data["buffer"], data["pages"]
            if isinstance(buffer, list) and isinstance(pages, dict):
                return MemoryState(
                    [str(b) for b in buffer], {str(k): str(v) for k, v in pages.items()}
                )
        except (OSError, ValueError, KeyError):
            pass
        return None

    def _save_state(self) -> None:
        if self.state_file and self.state:
            body = json.dumps({"buffer": self.state.buffer, "pages": self.state.pages})
            self.state_file.write_text(body)

    async def start(self, run: RunContext) -> None:
        await asyncio.to_thread(self._start, run)

    def _settle(self) -> tuple[bool, float]:
        """Wait until no memory job is pending or running and the buffer stopped changing;
        returns (hit the cap, seconds waited)."""
        start = self.clock()
        last = None
        while True:
            busy = self.instance.pending_memory_jobs() > 0
            size = len(self.instance.buffer_lines())
            if not busy and size == last:
                return False, self.clock() - start
            last = size
            if self.clock() - start >= self.settle_s:
                return True, self.clock() - start
            self.sleep(self.poll_s)

    def _send(self, turn: Turn) -> TurnResult:
        assert self.key is not None and self.state is not None, "start() was not called"
        try:
            message_id = self.instance.ask(self.key, turn.text)
        except (RuntimeError, OSError) as err:
            raise TransportError(f"message not delivered: {str(err)[-200:]}") from None
        except subprocess.TimeoutExpired:
            # The message may have been delivered: a retry would send it twice.
            raise TurnError("`vellum message` timed out; the message may have been sent") from None
        try:
            trace = self.instance.wait_turn_trace(message_id, timeout_s=self.trace_timeout_s)
        except TimeoutError as err:
            raise TurnError(f"no turn trace: {err}") from None
        except (OSError, KeyError, ValueError) as err:
            raise TurnError(f"turn trace not readable: {type(err).__name__}: {err}") from None
        capped, waited = self._settle()
        after = self._state()
        before = self.state
        writes = after.writes_since(before)
        self.state = after
        self._save_state()
        # v3 also chooses capability pages (skills/, cli-commands/), which are not memory, and
        # may choose one page for several sections: keep each concept page once.
        chosen = chosen_pages(trace)
        slugs = list(dict.fromkeys(s for s in chosen if s in after.pages or s in before.pages))
        # The text the turn read is the state before it (a page changed while settling was not
        # what retrieval saw); a page first seen after the turn falls back to its new text.
        injected = "\n".join(before.pages.get(s, after.pages.get(s, "")) for s in slugs)
        suspended = asked_the_user(trace)
        return TurnResult(
            reply=reply_text(trace),
            status="suspended" if suspended else "completed",
            suspended_reason="asked the user a question" if suspended else None,
            memory_calls=memory_calls(trace),
            writes=writes,
            injections=[
                Injection(
                    item_ids=[f"page:{s}" for s in slugs],
                    chars=len(injected),
                    text_hash=_sha(injected),
                )
            ]
            if slugs
            else [],
            notes={
                "trace_id": trace.get("trace_id"),
                "settle_timed_out": capped,
                "settle_s": round(waited, 1),
                "non_memory_pages_chosen": len(set(chosen) - set(slugs)),
            },
        )

    async def send(self, turn: Turn) -> TurnResult:
        return await asyncio.to_thread(self._send, turn)

    async def close(self) -> None:
        return None
