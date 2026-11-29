# Issue #28: vellum_eval categories, persona split, local datasets, summary.json

Built in yolo mode (maintainer's standing OK, 2026-11-29): plan and build in one PR.

## Approach
- `convomem_arena.data.persona_split(persona_file, test_fraction=0.3)`: the first 8 bytes of
  SHA-256 of the file name as a fraction in [0, 1); below `test_fraction` is `test`. Stable across
  processes and Python versions (no `random`, no `hash()`), pinned by a test.
- `vellum_eval.plan` takes any `Source` (Hub or `LocalSource`).
- `vellum_eval.run`: `--categories`, `--split`, `--local-root`, `--list-personas`; `personas()`,
  `pick_persona(..., split)`, `parse_categories()`, `summarize()`. `summary.json` (schema 1) is
  written after scoring.

## Decisions
- The README (the Hub listing) is unchanged; the new options are documented in
  `docs/getting-started/personal-assistant.md`, so the Hub-facing text needs no design approval.
- `--split all` stays the default, so existing commands behave as before.
- Split membership uses the persona file name as ConvoMem ships it (`<uuid>_<Role>.json`).

## Implementation notes
- 151 tests pass offline; the CLI is tested against `tests/fixtures/local_dataset`.
