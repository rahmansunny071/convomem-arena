# Issue #35: replay turn ids and the persona stream loader

Built in yolo mode (maintainer's standing OK for lane #34, 2026-11-30): plan and build in one PR.

## Approach
- `convomem_arena/replay/stream.py`: `Turn`, `StreamParams`, `Stream`, `load_stream`.
  The history is `vellum_eval.plan.build_plan` with `now_ms=0` (timestamps don't matter to replay).
- Turn id `<stem>/<conversation id>/<message index>`; `stream_hash` = sha256 over
  `id\tsha256(text)` lines.
- Evidence matching per question, inside its own evidence conversations: `text.norm` equality,
  else containment. No user match but an assistant match → `unreplayable_evidence` and the question
  leaves the labels; no match at all → `unmatched_evidence`.
- `build_plan` gains `EvalPlan.conflicting_ids` (default `[]`), so `vellum_eval` keeps its
  behaviour and `load_stream` raises on a conflict.
- CLI `python -m convomem_arena.replay stream` reuses `pick_persona` / `parse_categories` from
  `vellum_eval.run` (no move).

## Decisions
- `evidence_roles: dict[question id, index]` instead of a single `evidence_role`, because one turn
  can be evidence for several questions (shared conversations).
- `dataset_revision` is the source's `revision` (Hub) or `"local"`.

## Implementation notes
- Review: one blocker (a docstring pointed at a guide page that doesn't exist yet), fixed.
- Follow-up improvements filed in one issue: containment fallback can over-match short evidence,
  use `message_evidences[].speaker` when present, explicit error for conversations without an id,
  a HubSource revision test.
