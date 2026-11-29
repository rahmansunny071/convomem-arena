# Issue #51: score_export

## Decisions
- Reuses `judge_client.chat` for the model under test (it is any OpenAI-compatible endpoint) and
  `judge_client.judge_answer` for grading, so the prompts and the RIGHT/WRONG parser are the
  environment's own; the rows' `prompt` is the `context`-mode prompt from `train_export`.
- Errors (model call or judge verdict) are kept per row and counted as wrong in `accuracy`; `n`
  counts every row. (`vellum_eval`'s summary leaves errors out of `n`; this tool is new, so it uses
  the stricter form.)
- Both URLs must be loopback: the tool can't reach a paid API by mistake.
- `--out` outside the checkout, like `train_export`.
