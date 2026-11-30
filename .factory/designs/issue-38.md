# Issue #38: replay deterministic call and write metrics

Built in yolo mode (maintainer's standing OK for lane #34, 2026-11-30).

## Approach
- `convomem_arena/replay/metrics.py`: `persona_metrics(stream, records, window, min_coverage)`
  returns `{persona_file, metrics, turns}`. Only replayed turns count.
- `match_one_to_one`: targets sorted by position, each takes the earliest unused candidate in
  `[e, e + w]` that fits; optimal for equal-length windows.
- Facts = (evidence turn, question) pairs. Terms = answer key terms the turn states, else the
  turn's content words (earlier values of a changing fact). `text.coverage` >= `min_coverage`.

## Decisions
- Declined saves: an unmatched evidence turn or fact with a declined call inside its window
  leaves the recall denominator (`*_declined_*` counts them); declined calls are never call turns.
- Numerators (`*_matched_*`) are reported so #39 can pool across personas.
- Key names carry the window (`call_f1_w2`), so a different `--window` gives different keys.
