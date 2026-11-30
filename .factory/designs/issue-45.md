# Design: Replay: judge infrastructure (tolerant parser, verdict schema, robustness check) (#45)

## Problem
Replay judge prompts (#46) will return JSON that local models wrap in prose or fences, and nothing parses, validates, caches or vets such verdicts. A fragile judge would give metrics that look as trustworthy as any other, so the trust signal (`provisional`) must come from a measured robustness check.

## Proposed approach
NEW package `convomem_arena/replay/judging/`:
- `parse.py`: `extract_json_object(text) -> dict` scans each `{`, walks to its balanced `}` tracking string literals and escapes, and `json.loads` the span. A balanced span that is not valid JSON (for example prose like "the {verdict} format") is skipped and scanning continues from the next `{`; the first span that parses wins. `ValueError` only when none parses (truncation message when the last span is unbalanced, otherwise "no JSON object"). `validate(model_cls, obj)` uses `model_validate(obj, strict=True)` on a model with `extra="forbid"`; failures become `ValueError("<field>: <msg>")`.
- `base.py`: `ReplayJudge` dataclass (`prompt_id`, `prompt_version`, `render(item) -> str`, `schema`, `key: Callable[[BaseModel], Hashable]` defaulting to the whole dump as sorted JSON, `cases: Path | None` the committed case file). `register_judge` and a module-level `JUDGES` registry (empty until #46).
  - `judge_once(endpoint, judge, item, chat_fn=chat) -> dict`: uncached. Inside one guard it reads `item["id"]`, renders, calls, extracts, validates, and returns the full record `{item_id, prompt_id, prompt_version, judge_model, verdict, raw}` (no `error` key), or on any failure `{item_id, prompt_id, prompt_version, judge_model, error, raw}`; never raises.
  - `run_judge(endpoint, judge, item, cache, chat_fn=chat)`: `cache.judge(cache_key(prompt_version, endpoint.model, item_id, prompt), lambda: judge_once(...))`. A record with `error` is not cached (VerdictCache rule).
- `robustness.py`: `RobustCase` (pydantic: `id`, `item`, `expected` (the schema's key value), `paraphrases: list[item]`, `changes: list[{item, expected}]`). `load_cases(path)` rejects a prompt's file with no paraphrase variants or no change variants, with a clear message. `check_prompt(endpoint, judge, cases, repeats, chat_fn) -> PromptReport` calls `judge_once` directly (repeats bypass the cache, so stability is real) and reduces each group's keys with `majority` (called on keys, not bools; a comment says why; hint unchanged).
  - `agreement`: baseline majority key equals `expected`. `paraphrase_invariance`: paraphrase majority equals baseline majority. `change_sensitivity`: change majority equals that variant's own `expected`. `stability`: share of groups whose repeats all gave one key; an error repeat counts against it. A `None` majority (tie, all errors) is left out of the invariance and sensitivity denominators, as judge_check does; an empty denominator is `None` and fails the bar.
  - `write_provisional(path, reports, judge_model, bar)`: written on every run, atomically (temp file, rename), replacing any earlier file: `{schema_version: 1, judge_model, bar, prompts: [{prompt_id, prompt_version, rates}]}` with failing prompts only, `[]` when all pass. `report.json` (same directory) holds the four rates and pass/fail for every prompt and is also printed.
- `judge_check/run.py`: `_majority` renamed `majority`. Nothing else.
- `replay/cli.py`: `judge-check --judge-model NAME [--repeats 3] [--bar 0.9] [--cases FILE] [--out DIR] [--judge-base-url] [--judge-api-key-var]`. `--out` defaults to `outputs/replay-judge-check` (gitignored; raw replies never reach a tracked folder). `--cases` overrides the registered judge's `cases` path. No registered judge: clear exit message.
- `replay/rescore.py`: `RegisteredMetric.judge_prompts: list[str]` added after `headline`; non-empty implies `needs_judge`. `rescore(..., provisional_file=None)` and `--provisional-file` (default `<run-dir>/provisional.json` when present). `provisional.json` is loaded with a pydantic model (a bad `schema_version` fails clearly). A metric is provisional when its static flag is set or a `judge_prompts` entry appears in the file for `ctx.judge_model`; a file for another judge model marks nothing. Matching is on `prompt_id` only (conservative, mvp). The guide says `judge-check` writes under `--out`, and the file reaches rescore by `--provisional-file` or by copying it into the run directory.

## Alternatives rejected
- Parsing with a regex for `{.*}`: breaks on braces in strings and on a second object.
- A separate JSON schema library: pydantic is already used (`Case`, trace models).

## Files & interfaces touched
- NEW `replay/judging/{__init__,parse,base,robustness}.py`, `tests/test_replay_judging.py`, `tests/fixtures/replay_judging/cases.json` (synthetic)
- CHANGED `judge_check/run.py` (rename), `replay/cli.py`, `replay/rescore.py`
- Docs: `docs/quality/judge-robustness.md`, `docs/guides/replay.md` (Rescore, summary.json, Verdict cache, `judge-check`), `docs/concepts/replay.md` if it lists files, `CHANGELOG.md`, this file.

## Test plan
(Additions after design review: repeats=3 makes 3 chat calls per case/variant; a free-text field does not break invariance with a custom `key`; a passing rerun replaces an earlier failing `provisional.json`; a file for another judge model marks nothing; the parser skips an invalid balanced span; a missing item id returns an error record; `load_cases` rejects a prompt with no variants; `judge_prompts` metric is skipped under `--no-judges`.)
`tests/test_replay_judging.py`, fake `ChatFn` only: parser table (prose + JSON, fenced, two objects -> first, brace in string, escaped quote, truncated, none); strict validation (extra key, wrong type, missing field); `run_judge` caching (error not cached and returned, success cached, second call makes no chat call), model override in record and key; robustness with a fake judge that flips on paraphrase (fails bar, in `provisional.json`), a stable one (passes, no file entry), `--repeats` instability, `--bar`; rescore marks a metric with `judge_prompts` provisional, byte-identical rerun; CLI with no registered judge. Existing `tests/test_judge_check.py` still passes.

## Risks
- Privacy: fixtures are hand-written; `raw` replies stay in the gitignored run dir.
- Contract: the verdict record and `provisional.json` schema are what #46 builds on; both carry a version field (`schema_version` in `provisional.json`).
- No new dependencies; Hub taskset untouched (no change to `convomem_arena/__init__.py`, `pyproject.toml`).
- Docs impact as listed.

## Open questions
None. Approved: `summary.json` `provisional` is the only surface (no leaderboard); all four rates must reach the bar; the rendered-prompt hash stays in the cache key.

## Size estimate
M

## Build notes
`provisional.json` read/write lives in `judging/provisional.py` (NEW; shared by CLI and rescore). Case-file `expected` values are full verdicts validated with the schema and compared through `key`. A tied or all-error baseline counts against agreement. `validate` checks unknown keys itself, since pydantic's `model_validate` has no `extra` argument across supported versions.

## Outcome (PR #83)

- `replay/judging/`: tolerant `parse_verdict`, strict `validate`, uncached `judge_once` wrapped by cached `run_judge`, `ReplayJudge` registry (empty until #46), `check_prompt` with four rates, and `provisional.json` (`schema_version: 1`) written atomically every run.
- `judge-check` CLI writes `report.json` and `provisional.json` under `--out`; rescore reads `--provisional-file` (default `<run-dir>/provisional.json`) and marks matching `judge_prompts` metrics provisional.
- Review follow-ups (nested unknown keys, up-front case validation, `--cases` with several judges, "never checked" visibility, a `--no-judges` test) are in #84.
