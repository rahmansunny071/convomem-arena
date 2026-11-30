# Issue #36: replay TurnRecord and the run-directory format

Built in yolo mode (maintainer's standing OK for lane #34, 2026-11-30).

## Approach
- `convomem_arena/replay/trace.py`: `TextRef`, `MemoryCall`, `WriteEvent`, `Injection`,
  `TurnRecord`, `Component`, `RunConfig`, `RunDir`, `endpoint_host`; `TRACE_SCHEMA = 1`.
- `manifest.jsonl` carries the whole `Stream` (a `stream` line, `turn` lines with text, `question`
  lines), so `RunDir.stream()` rebuilds it and rescore needs no dataset access.
- `RunDir.append` flushes and fsyncs each line and cuts an unterminated tail first (crash recovery).

## Decisions
- The user text lives in the manifest (as the lane says), not in `traces.jsonl`.
- `RunConfig` has `model_endpoint_host` and `api_key_env` fields only; `endpoint_host()` strips
  scheme, user info, path and query.
- `WriteEvent` = `op` (`add`/`update`/`delete`), `item_id`, `text`.

## Implementation notes
- Review: two blockers, both in `records()`: a crash cut inside a multibyte character raised
  `UnicodeDecodeError`, and a complete record missing only its newline was counted, then cut by
  the next append. `records()` now reads bytes and skips any unterminated last line, matching
  `append`; two tests cover both cases. A non-object JSON line raises `RunDirError`.
- Follow-ups filed as one improvement issue (manifest schema version, host-only validation,
  IPv6 hosts, append cost).
