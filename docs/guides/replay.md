---
title: "Replay a persona"
description: "Run a replay of one ConvoMem persona through a harness, smoke-test it, resume it, and write your own harness."
---

# Replay a persona

[Replay](../concepts/replay.md) sends a persona's recorded user turns, one at a time, to an
assistant under test (a **harness**) and records what happened on every turn in a run directory.

## Run a replay

```bash
python -m convomem_arena.replay run --persona Financial_Advisor --split dev \
    --harness <name or package.module:Class> [--harness-opt KEY=VALUE ...] \
    [--local-root PATH] [--categories user_facts,changing_facts] [--history-size 24] \
    [--out outputs/replay | --run-dir DIR] [--smoke] [--max-turns N] [--resume] \
    [--timeout 600] [--retries 2] [--fail-fast]
```

- Turns are sent **strictly in order**, each only after the previous one ended, into **one
  continuous thread**: the harness is started once per call and never opens a new thread
  mid-persona. (A timed-out turn is the exception: the next turn is sent although the assistant
  may still be busy, so a harness should wait until its assistant is idle before returning.)
- A new run goes to `--out/<timestamp>-<persona>/` (default `outputs/replay/`, which git ignores;
  a folder outside the checkout is better for real runs) or exactly to `--run-dir`. A directory that
  already holds a run is refused unless you resume it.
- The harness gets a fresh working directory, `<run dir>/work/`.
- It prints a summary (turns sent, completed, suspended, errors) as JSON, never conversation text.

The built-in `echo` harness replies "ok" and never calls memory. It checks the plumbing (stream,
run directory, resume) without an assistant.

### Smoke-test first

Before a full live run, check one persona with `--smoke`: it sends the first `--max-turns` turns
(default 3) plus the first evidence turn, so one memory-relevant turn is always exercised.
`config.json` records `smoke: true` and the limit, so a smoke run is never mistaken for a full one.
`--max-turns N` without `--smoke` sends exactly the first N turns.

### Suspended turns

An assistant may stop mid-turn and ask the user something ("shall I save this?"). Replay has no
simulated user, so the turn is recorded as `suspended` with everything observed up to that point,
and the next **recorded** user turn is sent without an answer. Suspended turns are counted on their
own: they are neither errors nor "no memory call".

### Errors and retries

| What happens | Recorded as | Retried? |
|---|---|---|
| The harness raises `TransportError` (could not reach the assistant) | `error` after the last retry | up to `--retries` times, with a growing pause |
| A `TransportError` whose partial result already wrote memory (a write event, or a write, update or delete call) | `error` ("not retried: it wrote memory") | never: a retry could store the fact twice |
| The turn takes longer than `--timeout` seconds | `error` ("timed out") | never: the assistant may still be working on it |
| The harness raises `TurnError` | `error` | no |
| Any other exception | nothing; the run stops | resume it |

After an `error` turn the run goes on, unless `--fail-fast` is set.

### Resume

`--resume --run-dir DIR` skips the turns already in `traces.jsonl` (including `error` turns) and
continues with the rest. It refuses a directory without a run, and a run whose harness, backend,
policies, stream parameters, `stream_hash`, `smoke` or `max_turns` differ, so the records always
come from one configuration. The harness's `start()` gets `run.resumed = True` and the same
`run.run_id`: a harness should reattach to the thread it opened for that run (for example by
keeping the thread id under `run.workdir`). One that can't opens a new thread, and the turns after
the resume then see no earlier context.

## Write a harness

A harness is any class with a `name`, a `version` and three async methods
(`convomem_arena.replay.driver.Harness`):

```python
from convomem_arena.replay.driver import RunContext, TransportError, TurnResult
from convomem_arena.replay.stream import Turn
from convomem_arena.replay.trace import MemoryCall, WriteEvent


class MyHarness:
    name = "my-assistant"
    version = "0.1"

    def __init__(self, base_url: str = "http://127.0.0.1:8080") -> None:
        self.base_url = base_url

    async def start(
        self, run: RunContext
    ) -> None: ...  # open one new thread; run.workdir is a fresh folder for this run

    async def send(self, turn: Turn) -> TurnResult:
        ...  # send turn.text, wait until the turn ends, then report what you observed
        return TurnResult(
            reply="...",
            memory_calls=[MemoryCall(kind="write", tool="remember", query_or_content="...")],
            writes=[WriteEvent(item_id="m1", text="...")],
        )

    async def close(self) -> None: ...
```

Run it with `--harness mypackage.module:MyHarness --harness-opt base_url=http://127.0.0.1:9000`.
Options are passed to the constructor as strings; `config.json` records their names, never their
values. Report what the assistant did, without judging it: set `declined=True` on a call where the
assistant chose not to save, return `status="suspended"` when it paused for the user, and raise
`TransportError(message, partial)` only when the turn was **not delivered** (with `partial`
holding anything already observed): a retry sends the user turn again. The driver never decides what a memory call means; the metrics do.

`convomem_arena.replay.driver.ScriptedHarness` replays a script of results keyed by turn id; use
it in tests.
