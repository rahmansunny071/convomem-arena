# Issue #71: replay metrics follow-ups from #38

Standard tier. Taken without the maintainer: the open questions below use their defaults.

## Approach
Checked each review item against main: none were done by #40, #44 or #45. In `metrics.py`:
- `excused(targets, declined_at, window)`: maximum one-to-one matching (`match_one_to_one`, always
  fits) of unmatched evidence turns (or facts) to declined turns inside their window. Returns the
  matched target indices. `call_declined_*` and `write_declined_*` use it, so one declined turn
  excuses at most one miss.
- `records_unknown_turns`: count of records whose `turn_id` is not in `stream.turns`, a new key in
  `persona_metrics(...)["metrics"]`.

## Tests (`tests/test_replay_metrics.py`)
Windowed decline on a later turn; one decline next to two misses excuses one (calls and writes);
a decline outside every window excuses nothing; fallback fact terms (earlier value of a changing
fact is matched by its own words); unknown turn ids are counted.

## Docs
Replay guide "Reading results" (declined rows, new `records_unknown_turns`), CHANGELOG (recall can
be lower than before where one decline excused several misses), this file.

## Decisions
- Excusing is one-to-one, earliest first. Same-turn-only was rejected: a harness declines on the
  turn after the statement as often as on it.
- Items 2, 3, 4 (fallback cap, advice terms, one write for two facts; now #94) change what a write match
  means: split into a new improvement issue, unchanged here.

## Open questions
- Should unknown turn ids fail rescore instead of being counted? Default: count only.

## Outcome
Merged via PR #93. Review (Opus): no blockers. Confirmed `excused()` is a deterministic maximum
matching and that calls and writes are excused separately, so nothing is counted twice; a run dir
written by main rescores on this branch through the API and CLI. Two improvements filed as #95
(one excuse per declined call rather than per declined turn; `records_unknown_turns` in
`summary.json`). Items 2-4 of #71 are in #94. Open question kept at its default: unknown turn ids
are counted, not fatal.
