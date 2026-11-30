# Design: Replay driver: follow-ups from #37 (#69)

## Problem
After a timeout the driver sends the next turn while the assistant may still be busy; a
harness's own `TimeoutError` is reported as the driver's timeout; the CLI exits 0 after errors;
error text can carry URL secrets into `traces.jsonl`; a harness's `status` is unchecked.

## Proposed approach
All in `convomem_arena/replay/driver.py` unless noted.
- `_send_one` wraps `harness.send(turn)` in `async with asyncio.timeout(timeout) as scope`
  (Python 3.11+) and checks `scope.expired()`. Own timeout: error record "timed out after Ns",
  and `_send_one` returns `(record, stop)`; `replay` sets `summary.stopped_early` and breaks on
  `stop`, so no probes run. A harness's own `TimeoutError` (scope not expired): error record
  "harness raised TimeoutError: <scrubbed msg>", no stop, not retried.
- `scrub_error(text) -> str`: replaces `user:password@` in URLs, query-string values
  (`?k=v&k2=v2` becomes `?k=[redacted]&k2=[redacted]`) and `Bearer`/`Basic <token>` with
  `[redacted]`. Applied to every `error` string the driver records.
- Status check: after `send`, a `result.status` not in `{"completed", "suspended"}` is recorded
  as an `error` turn "harness returned invalid status 'X'" (reply and calls kept).
- `cli.cmd_run` prints the summary, then `raise SystemExit(1)` if `summary.errors`.
- Docs: error table and exit code in `docs/guides/replay.md`, a CHANGELOG entry; the harness
  contract says `status` must be `completed` or `suspended`.

## Alternatives rejected
- Ask the harness to confirm it is idle after a timeout: needs a new `Harness` method every
  harness must implement; stopping is simpler and resume still works.
- A scrub allowlist inside harnesses: drivers see all of them, one place is safer.

## Files & interfaces touched
- CHANGED `convomem_arena/replay/driver.py`, `convomem_arena/replay/cli.py`
- CHANGED `tests/test_replay_driver.py`; `docs/guides/replay.md`, `docs/concepts/replay.md` if
  they describe the old behavior; `CHANGELOG.md`
- Formats of `config.json` and `traces.jsonl` unchanged, so runs written by main resume.

## Test plan
Offline, `ScriptedHarness`: slow turn stops the run, later turns unsent, no probes, resume
continues; harness `TimeoutError` is an error and the run goes on; invalid status recorded as
error; scrub unit tests (password URL, token query, Bearer); CLI exit 1 on an erroring harness
and normal return on a clean run; existing tests still pass.

## Risks
No data, dependencies or Hub impact. Behavior change: a timeout now ends the run (documented);
a CI script that relied on exit 0 after errors will see 1. Scrubbing is best effort for the
listed shapes.

## Open questions
- Stop on timeout vs. a flag? Default taken: always stop (strict order is the contract).
- Retry of error turns on resume: split out as #90.

## Size estimate
S

## Outcome
Built as designed. `scrub_error` is public in `driver.py`; `_send_one` returns `(record, stop)`. Open questions resolved with the defaults above (always stop on timeout; retry-errors split to #90).

- Review follow-ups (scrub_error edge cases, a stop signal for Vellum trace timeouts) are in #92; retrying error turns on resume is #90. Run dirs written by main resume and rescore on this head (checked by hand in review).
