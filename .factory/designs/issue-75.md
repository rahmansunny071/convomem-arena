# Design: Vellum replay harness: follow-ups from #61 (#75)

## Problem
Review of PR #74 left open items on the Vellum harness. Checked against main, two are done (#69 stops the run on a driver timeout, so no send lock is needed; #76 dedups chosen slugs and keeps only concept pages). One needs a maintainer rule (memory config keys, filed as #99). Not the same as #86 (judge endpoint allow-list) or #87 (redirect/Authorization forwarding).

## Proposed approach
- `VellumHarness._send`: catch `subprocess.TimeoutExpired` from `ask` and `OSError`/`KeyError`/`ValueError` from `wait_turn_trace`, raising `TurnError` (not `TransportError`: the message may have been delivered, and a retry would send it twice). `RuntimeError`/`OSError` from `ask` stay `TransportError`.
- `VellumInstance.ask`: raise `RuntimeError` on "Message rejected" (verified in the Vellum CLI source) before matching the id.
- Injections: `item_ids` become `page:<slug>` (the write ids, so `injection_metrics` resolves them); `chars` and `text_hash` come from `self.state.pages` (state before the turn), falling back to the after-state for a slug missing before.
- `memory_calls`: a tool input that is not a JSON object falls back to its raw string as `query_or_content`; only `remember` (write), `recall` (search) and `delete_memory_page` (delete) are recorded, other tools are skipped.
- Resume: after each turn `_send` writes `<workdir>/vellum_state.json` (buffer + pages); `_start` on `run.resumed` loads it as `self.state` when present, so writes made between the crash and the resume land on the next turn. Falls back to a fresh snapshot.
- `vellum_harness` in `replay/cli.py`: `--harness-opt` is refused for vellum, as for memory.

## Alternatives rejected
- Retrying a timed-out `ask`: could double-send a turn and break the persona order.
- Rebuilding the resume gap from the run log: it holds no memory state.

## Files & interfaces touched
- CHANGED `convomem_arena/replay/harnesses/vellum.py`, `convomem_arena/vellum_eval/instance.py` (`ask`), `convomem_arena/replay/cli.py`
- CHANGED `tests/test_replay_vellum.py`, `tests/test_vellum_eval.py` (rejected ask)
- CHANGED docs: `docs/guides/replay.md`, `CHANGELOG.md`

## Test plan
Fakes only: `FakeInstance` gains raising modes (timeout, URLError, KeyError, rejected); tests for each mapping, injection ids/hash resolving in `rescore` with zero unresolved, raw-string fallback, skipped tools and `delete`, crash-then-resume attribution, and the CLI refusal.

## Risks
No new dependencies, no data in the repo. `vellum_state.json` holds page text, in the run directory like `traces.jsonl` (never committed). Hub compatibility untouched. Docs: replay guide.

## Open questions
None. (Defaults: skip non-memory tools; a timed-out or failed trace read is not retried.)

## Size estimate
M

## Outcome
Merged via PR #100. Review (Opus): no blockers. No path sends a message twice or drops a turn;
a run dir from main with no state file resumes from a fresh snapshot, and old injection ids rescore
(as unresolved). Small deviations from this plan: the rejected-`ask` test is in
`tests/test_replay_vellum.py`, and the id-resolution test calls `injection_metrics` directly rather
than going through `rescore`. Four improvements filed as #101 (state saved before the record is
appended, non-atomic state write, harness version not bumped for the new ids, baseline pages
unresolved). Memory config keys in `config.json` need a maintainer rule: #99.
