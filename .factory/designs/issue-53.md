# Issue #53: sampled, judged replies in score_export

## Decisions
- `--samples N` (default 1) and `--temperature T` (default 0) on `score_export`. Each sample is
  its own result line with a `sample` index, judged on its own. The summary counts every sample.
  Defaults keep the greedy single-reply behaviour.
- `--samples` above 1 at temperature 0 is refused: greedy replies repeat, so the pairs would be
  empty.
- Pair building lives in the consumer (Vellum `rsi`), not here: this stays a scorer.
- Docs fix: adapter scoring on `mlx_lm.server` names `default_model`, since the server applies
  `--adapter-path` only to that name.
