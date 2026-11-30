# Issue #73: replay rescore follow-ups from #39

Standard tier. Issue refined first (it lacked the three sections); every item checked against main and still open.

## Approach
- `cache.py`: one helper `_is_error(verdict)` (`bool(verdict.get("error"))`) used by `VerdictCache.get` and `put`, so `{"error": null}` is cached and read.
- `rescore.py`: `rescore` raises `ValueError` when `window < 0` (the CLI already catches it).
- `rescore.py`: the overwrite guard becomes `_check_owner(path, run_ids)` applied to `metrics.json` and `summary.json`, both carry `run_ids`; a `summary.json` alone is checked too. Old run dirs written by main rescore unchanged. The message ends "delete <file> to start over".
- Duplicate personas in a folder are not rejected here: filed as a new improvement issue (a rule the maintainer sets).

## Tests (`tests/test_replay_rescore.py`)
Coverage test also asserts a metric differs; pooled test with a declined save against hand-computed sums (`make_run` with a script that declines); cache null-error case; negative window raises and the CLI exits; stray `summary.json` for other runs refuses and stays unchanged; a main-style run dir (both files, same run ids) rescores.

## Docs
`docs/guides/replay.md` (summary table rows for `schema`, `run_ids`, `macro_skipped_personas`; rescore refusal text), CHANGELOG, this file.

## Decisions
- Null-error verdicts are cacheable: `{"error": null}` means no error.
- Duplicate-persona refusal deferred to #97: repeat runs of one persona may be legitimate.

## Open questions
None.

## Outcome
Built as planned. The duplicate-persona item is #97. Test count 403.

## Outcome
Merged via PR #96. Review (Opus): one blocker, fixed. The coverage test passed only because the two
runs used different windows; it now keeps window 2 fixed and asserts `write_recall_w2` drops from
`min_coverage=0.5` to `1.0` (the fixture's facts have two terms, so 0.5 rather than 0.6), and fails
if coverage is ignored. Main-path check: run dirs and a two-persona folder written by main rescore
twice through the API and CLI with byte-identical output. Two guard-error improvements filed as
#98; duplicate personas are #97.
