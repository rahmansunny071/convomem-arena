# Design: Replay stream: matching and id hardening (#65)

## Problem
`load_stream` can over-label turns (short evidence matched by plain substring), guesses the
user/assistant split of evidence from which text matched even when the data states the speaker,
and reports a conversation without an `id` as an unrelated "conflicting" or "duplicate turn ids"
error. Two cheap test and docs gaps remain. All five were checked against main and are still open.

## Proposed approach
- `stream._match`: keep exact match after `norm`. Containment counts only on whole-word
  boundaries (`f" {target} " in f" {text} "`) and only when `target` has at least 3 words
  (`MIN_CONTAINMENT_WORDS = 3`). Anything else that fails the exact match goes to
  `unmatched_evidence`.
- `PlannedQuestion.evidence_speakers: list[str] = []`, filled in `build_plan` from
  `message_evidences[].speaker` through `normalize_speaker` (empty string when the field is absent).
  `label_turns` matches evidence `role` against user turns when the speaker is `User`, against
  assistant messages when `Assistant`, and keeps today's inference when the speaker is empty or the
  list is shorter than `evidence_messages`.
- `load_stream` (via a small `_require_ids(plan, persona_file)`): raise `ValueError` naming the
  persona and the question ids whose conversations lack an id, before the conflict and duplicate
  checks. `parse_conversation` stays as it is (`""` is the "missing" marker).
- Docs: `docs/concepts/replay.md` stream example lists `--per-category`, `--max-evidence`,
  `--seed`, and a sentence states the matching rule and the speaker use.

## Alternatives rejected
- A counter for fallback matches in `counts()`: new output surface, not asked for.
- Raising in `parse_conversation` on a missing id: other callers (`vellum_eval`, exporters) rely on it.

## Files & interfaces touched
- `convomem_arena/replay/stream.py`: CHANGED (`_match`, `label_turns`, `load_stream`).
- `convomem_arena/vellum_eval/plan.py`: CHANGED (`PlannedQuestion.evidence_speakers`, `build_plan`).
- `tests/test_replay_stream.py`: CHANGED.
- `docs/concepts/replay.md`, `CHANGELOG.md`: CHANGED.

## Test plan
Offline, with `FakeSource` and synthetic conversations in `tests/test_replay_stream.py`: one-word
evidence stays unmatched and does not label several turns; multi-word containment matches on word
boundaries but not inside a longer word; same text on both sides routed by speaker, and unchanged
without a speaker; a missing id raises naming the persona; a fake source with `revision = "rev1"`
gives `Stream.dataset_revision == "rev1"`. Existing `vellum_eval` plan tests must still pass.

## Risks
No data, dependency or Hub change. `EvalPlan` JSON gains a defaulted field (`vellum_eval` output
only grows by it). Stricter matching can move some real evidence from labelled to
`unmatched_evidence`: it is counted and visible in `counts()`, never silent. Docs updated as listed.

## Open questions
- Minimum words for containment: proposed default 3.

## Size estimate
S

## Outcome (PR #88)

- Stream matching: exact after `norm`, plus whole-word containment for evidence of 3+ words; the rest is counted in `unmatched_evidence`.
- `PlannedQuestion.evidence_speakers` routes evidence to user turns or assistant messages when the data states a `User`/`Assistant` speaker. vellum_eval selection and scoring are unchanged (verified against main on the local fixture, seeds 0/1/7); every new `plan.json` gains the `evidence_speakers` key, and old plans load with `[]`.
- A conversation without an id raises a `ValueError` naming the persona. Review improvements (two doc wording fixes) were applied in this PR.
