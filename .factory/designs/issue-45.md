# Design: Replay: judge infrastructure (tolerant parser, verdict schema, robustness check) (#45)

## Problem
Replay judge prompts (#46) will return JSON that local models wrap in prose or fences, and nothing parses, validates, caches or vets such verdicts. A fragile judge would give metrics that look as trustworthy as any other, so the trust signal (`provisional`) must come from a measured robustness check.

## Proposed approach
NEW package `convomem_arena/replay/judging/`:
- `parse.py`: `extract_json_object(text) -> dict` scans for the first `{`, walks to its balanced `}` tracking string literals and escapes, `json.loads` it; `ValueError` when no object or an unbalanced one. `validate(model_cls, obj)` uses `model_cls.model_validate(obj, strict=True)` on a model with `extra="forbid"`; a failure becomes `ValueError("<field>: <msg>")`.
- `base.py`: `ReplayJudge` dataclass (`prompt_id`, `prompt_version`, `render(item) -> str`, `schema`) and `run_judge(endpoint, judge, item, cache, chat_fn=chat) -> dict`. Wraps the call in `cache.judge(cache_key(prompt_version, endpoint.model, item_id, prompt), call)`. Verdict record: `{item_id, prompt_id, prompt_version, judge_model, verdict, raw}`; failures return `{..., error, raw}` and are never cached (VerdictCache already drops `error`). Item ids come from `item["id"]`.
- `robustness.py`: `RobustCase` (pydantic: `id`, `prompt_id`, `item`, `expected`, `paraphrases`, `changes`), `load_cases(path)`, `check_prompt(endpoint, judge, cases, repeats, chat_fn) -> PromptReport` with rates `agreement`, `paraphrase_invariance`, `change_sensitivity`, `stability`; passes when all four are `>= bar`. Each case/variant is judged `repeats` times and reduced with `majority` (the verdict dump compared as JSON). `write_provisional(path, reports, judge_model, bar)` writes `provisional.json` (`{schema, judge_model, bar, prompts: [{prompt_id, prompt_version, rates}]}`, only failing prompts). Empty denominators are `None` and count as not passed.
- `judge_check/run.py`: `_majority` renamed `majority` (one caller). No other change.
- `replay/cli.py`: subcommand `judge-check --judge-model NAME [--repeats 3] [--bar 0.9] [--cases FILE] [--out DIR] [--judge-base-url] [--judge-api-key-var]`. Judges come from a module-level `JUDGES: dict[str, ReplayJudge]` registry (`register_judge`); empty until #46, so with none registered the command exits with a clear message.
- `replay/rescore.py`: `RegisteredMetric.judge_prompts: list[str]` and `register_metric(..., judge_prompts=...)`. New `rescore(..., provisional_file=None)` and CLI `--provisional-file` (default `<run-dir>/provisional.json` when present). A metric is provisional when its static flag is set or any of its `judge_prompts` is listed for `ctx.judge_model`; `summary.json` `provisional` stays the sorted name list.

## Alternatives rejected
- Parsing with a regex for `{.*}`: breaks on braces in strings and on a second object.
- A separate JSON schema library: pydantic is already used (`Case`, trace models).

## Files & interfaces touched
- NEW `replay/judging/{__init__,parse,base,robustness}.py`, `tests/test_replay_judging.py`, `tests/fixtures/replay_judging/cases.json` (synthetic)
- CHANGED `judge_check/run.py` (rename), `replay/cli.py`, `replay/rescore.py`
- Docs: `docs/quality/judge-robustness.md`, `docs/guides/replay.md` (Rescore, summary.json, Verdict cache, `judge-check`), `docs/concepts/replay.md` if it lists files, `CHANGELOG.md`, this file.

## Test plan
`tests/test_replay_judging.py`, fake `ChatFn` only: parser table (prose + JSON, fenced, two objects -> first, brace in string, escaped quote, truncated, none); strict validation (extra key, wrong type, missing field); `run_judge` caching (error not cached and returned, success cached, second call makes no chat call), model override in record and key; robustness with a fake judge that flips on paraphrase (fails bar, in `provisional.json`), a stable one (passes, no file entry), `--repeats` instability, `--bar`; rescore marks a metric with `judge_prompts` provisional, byte-identical rerun; CLI with no registered judge. Existing `tests/test_judge_check.py` still passes.

## Risks
- Privacy: fixtures are hand-written; `raw` replies stay in the gitignored run dir.
- Contract: the verdict record and `provisional.json` schema are what #46 builds on; both carry a `schema` or version field.
- No new dependencies; Hub taskset untouched (no change to `convomem_arena/__init__.py`, `pyproject.toml`).
- Docs impact as listed.

## Open questions
- "The leaderboard shows it": none exists in this repo. Default: `summary.json` `provisional` is the surface; a leaderboard is a later issue.
- Should one failing rate fail the prompt? Default: yes, all four must reach the bar.
- Cache key includes the rendered-prompt hash (existing #39 behaviour, stricter than the issue text); default: keep it.

## Size estimate
M
