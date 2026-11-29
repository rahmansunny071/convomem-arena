# Issue #49: candidate overlay for vellum_eval

## Decisions
- New module `convomem_arena/vellum_eval/overlay.py` (`Overlay`, `parse_overlay`); `run.py` only parses
  the flags and calls `apply` at three points: after a reused-snapshot restore, after the baseline
  restore (before import), and before ask.
- Files are copied before config is set, so a key that points at a file never names a missing one.
- Destinations are relative POSIX paths without `..` or `~`; Vellum's own prompt-override loader
  enforces workspace containment again on its side.
- `summary.json` gets `overlay` with keys, values, destinations and SHA-256 hashes; no contents, so
  the summary stays aggregates-only.
- Scoring is unchanged; the snapshot cache key is unchanged (rebuilding for write-path candidates is
  the caller's job; vellum-assistant-rsi-mem#7 makes the key explicit).
