# Issue #37: replay harness protocol and driver

Built in yolo mode (maintainer's standing OK for lane #34, 2026-11-30).

## Approach
- `convomem_arena/replay/driver.py`: `Harness` protocol (async `start` / `send` / `close`),
  `TurnResult`, `TurnError` / `TransportError` (with `partial`), `RunContext`, `replay()`,
  `select_turns()`, `ScriptedHarness`, `EchoHarness`.
- CLI `run`: built-in `echo`, or `package.module:Class` with `--harness-opt KEY=VALUE` kwargs.

## Decisions
- Retry only `TransportError` without writes; timeouts are never retried (the assistant may
  still be working). Other exceptions propagate and the run is resumed later.
- Smoke = first `--max-turns` (default 3) + the first evidence turn when the limit misses it.
- Resume compares harness, backend, policies, stream params, `stream_hash`, `smoke`, `max_turns`.
- `config.json` records harness option names, never values.
- `--backend` is left for #40 (MemoryBackend), which defines what a backend is.
