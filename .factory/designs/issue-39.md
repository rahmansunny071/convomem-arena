# Issue #39: replay offline rescore, summary.json and the verdict cache

Built in yolo mode (maintainer's standing OK for lane #34, 2026-11-30).

## Approach
- `convomem_arena/replay/rescore.py`: `register_metric` / `REGISTRY` (`memory` = #38's
  `persona_metrics` with a pooling function), `find_runs` (one run dir or a folder of them),
  `load_run` (recomputes `stream_hash` from the manifest turns), `macro`, `rescore`.
- `convomem_arena/replay/cache.py`: `cache_key`, `VerdictCache` (sharded files, atomic writes,
  errors never stored, corrupt = miss).
- CLI `rescore`.

## Decisions
- Several run dirs must share harness, backend, write policy and retrieval mode.
- Macro covers ratios only (keys that are float or null in every persona); integer counts are
  summed into `counts` or left to `metrics.json`.
- Headline uses macro. `oracle` = `write_policy == "labelled_turns"`.
- `metrics.json` records `run_ids`; a different set refuses to overwrite.
- Judges run only with `--judge-model` and without `--no-judges`.

## Implementation notes
- Review: READY, no blockers. Follow-ups filed as one improvement issue (cache error-key
  consistency, stronger pooled and coverage tests, docs table rows, negative windows).
