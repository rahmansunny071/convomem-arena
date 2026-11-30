# Issue #61: Vellum harness for replay

Built in yolo mode (maintainer's standing OK for lane #34, 2026-11-30).

## Approach
- `convomem_arena/replay/harnesses/vellum.py`: `VellumHarness(instance, baseline, settle_s, ...)`.
  Blocking `VellumInstance` calls run in `asyncio.to_thread`.
- Calls from `tool.<name>` spans (inputs in `mlflow.spanInputs` as `{"input": "<json>"}`);
  injections from the `memory.v3.retrieve` span's `chosen`; suspended = an `ask_question` span.
- Writes = diff of buffer entries (multiset) and concept pages against the previous turn's
  state, taken after settling.
- `VellumInstance` additions only: `pending_memory_jobs`, `buffer_lines`, `source_commit`.
- `TurnRecord.notes` / `TurnResult.notes` (optional, schema stays 1).

## Decisions
- Settle rule (maintainer, 2026-11-30: wait until memory is idle, 60 s cap, flag cap hits):
  idle = no pending/running memory job of any type and the buffer size unchanged across two
  polls. Waiting for an empty buffer would hit the cap every turn, since only consolidation
  drains it.
- A resumed run never restores the baseline and reuses the conversation key
  `convomem-replay:<run id>`.
- An undelivered message is a `TransportError` (retried); a missing trace is a `TurnError`.
- No declined signal exists in Vellum traces; `declined` stays false.
- Memory config keys are not recorded yet (no stable read-only CLI for them); follow-up.

## Implementation notes
- Review: one blocker, fixed. `pending_memory_jobs` counted jobs deferred hours ahead (Vellum's
  orphaned-graph sweep is re-queued with `run_after = now + 6h` off v1), so every turn would hit
  the settle cap. It now counts running jobs and pending jobs that are due (`run_after <= now`);
  a test covers it. Also: span error status accepts the MLflow 3 shape, and the trace timeout
  defaults to 480 s so trace plus settle stays under the driver's 600 s turn timeout.
- Follow-ups filed as one improvement issue (uncaught transport errors, injection hash/page
  version, item-id prefixes, truncated tool inputs, resume gap, memory config keys).
