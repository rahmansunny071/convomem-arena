# Design: Replay trace format: hardening follow-ups from #36 (#67)

## Problem
Five review follow-ups on the run directory format remain open on main (checked after #40, #44,
#45, #41): the manifest has no `schema_version` and `RunDir.stream()` trusts the recorded
`stream_hash`; `model_endpoint_host` is not enforced as host-only; `endpoint_host` drops IPv6
brackets; `append()` re-reads the trace each call and accepts a turn id outside the stream;
`create()` is not atomic and its crash behaviour is undocumented.

## Proposed approach
- `trace.py`: the manifest `stream` line gets `"schema_version": TRACE_SCHEMA`. `RunDir.stream()`
  calls `_check_schema` on it (a missing value reads as `TRACE_SCHEMA`, so existing run
  directories still load) and recomputes `stream_hash(turns)`; a mismatch raises `RunDirError`.
- `RunConfig.model_endpoint_host`: a pydantic `field_validator` rejecting `://`, `@`, `/`, `?`,
  `#` and whitespace. `endpoint_host` re-adds brackets around a host that contains `:`.
- `RunDir.append()`: a lazily built `self._recorded: set[str]` (from `records()` on first use,
  updated after each append) replaces `recorded_ids()` per call; a lazily read set of manifest
  turn ids rejects a `turn_id` not in the stream with `RunDirError`. `recorded_ids()` stays
  public and uncached.
- `RunDir.create()`: manifest then config, each through `_replace` (atomic). `config.json` is
  written last and is what marks a run as existing, so a crash between leaves only a manifest,
  which a retry overwrites. Stated in the module docstring and in the concepts doc.
- `options` secrets guard: not added (see Open questions).

## Alternatives rejected
- A key-name filter on `options` (`key`, `token`...): a heuristic with false positives, and every
  current writer builds `options` from known non-secret fields.
- Rewriting `append()` to seek the file tail: only the cache is needed for persona size.

## Files & interfaces touched
- `convomem_arena/replay/trace.py`: CHANGED.
- `tests/test_replay_trace.py`: CHANGED.
- `docs/concepts/replay.md`, `CHANGELOG.md`: CHANGED.

## Test plan
Offline, synthetic `FakeSource` stream: manifest with unknown version raises, without version
loads, edited turn text raises on `stream()`; endpoint validator cases and `[::1]:8080`;
`append` of a foreign turn id raises, repeat raises, trace file read once across many appends
(count `records` calls); `create` after a manifest-only directory succeeds, no `.tmp` left.

## Risks
No new dependencies, no data. A manifest written before this change (no `schema_version`) must
still load: covered by a test. Docs impact: concepts page.

## Open questions
None for the maintainer. Decision taken: no guard on `options` (see Alternatives rejected).

## Size estimate
S

## Outcome (PR #89)

- Manifest `stream` line carries `schema_version` (missing reads as 1); `RunDir.stream()` recomputes `stream_hash` and is the single place that checks it (the duplicate in `rescore.load_run` was removed in review).
- `model_endpoint_host` is validated as `host[:port]` with IPv6 brackets kept; main-written configs (including `::1:8080`) still load, and it is not a resume key.
- `append()` rejects turn ids outside the stream; `create()` writes manifest then config atomically with an fsync before the rename. Run dirs written by main resume and rescore on this head (checked in review).
