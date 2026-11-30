# Design: Replay: backend guards (endpoint allow-list, telemetry off, workdirs, forced tool_choice contract) (#41)

## Problem
A library memory backend (#42, #43) will be handed conversation text, and libraries can default to hosted APIs, send telemetry or tracing, and write to a global store. Replay has no check that an endpoint is local (`EndpointChat` takes any URL), no telemetry control, and `RunContext.workdir` (`<run dir>/work`) is created with `exist_ok` and never checked to be empty. Libraries that force `tool_choice` also fail confusingly on endpoints that ignore it. All guards must be testable now with bm25 and fakes and must not import mem0, LangMem or any optional library.

## Proposed approach
New `convomem_arena/replay/guards.py` (stdlib only):
- `GuardError(Exception)`.
- `assert_allowed_endpoint(url, allow_hosts=(), *, resolve=socket.getaddrinfo)`: parse with `urllib.parse`; reject userinfo (`@` in the netloc), non-http(s) schemes and a missing host; a host is allowed when it is in `allow_hosts`, or every address it resolves to is loopback (`ipaddress.is_loopback`; `localhost` and IP literals included). One unresolvable or mixed answer is a rejection. `resolve` is injectable so tests need no DNS.
- `TELEMETRY_FLAGS` (name -> off value): `MEM0_TELEMETRY=False`, `LANGSMITH_TRACING=false`, `LANGCHAIN_TRACING_V2=false`, `ANONYMIZED_TELEMETRY=False`, `DO_NOT_TRACK=1`. `force_telemetry_off()` overwrites them in `os.environ`; `assert_telemetry_off()` raises `GuardError` naming the flag if any differs.
- `rollout_workdir(run_dir, resumed) -> Path`: creates `<run_dir>/work`; when not resumed and it is not empty, raises `GuardError`. `redirect_home(workdir)`: context manager that points `HOME`, `XDG_DATA_HOME`, `XDG_CONFIG_HOME` and `XDG_CACHE_HOME` into `workdir/.home` and restores them after, so a library's default `~/.x` store lands inside the run. `assert_inside(path, workdir)` for backends.
- `import_optional(name, extra)`: calls `force_telemetry_off()`, imports inside `redirect_stdout`/`redirect_stderr` to a buffer and `warnings.catch_warnings()`, and on `ImportError` raises `GuardError("<name> is not installed; install the extra: pip install 'convomem-arena[<extra>]'")`.
- `ToolChoiceResult(ok, message)` and `check_forced_tool_choice(base_url, model, api_key_var=None, allow_hosts=(), post=...)`: asserts the endpoint, sends a request with one tool `record_check` and `tool_choice` forcing it, and passes only when `choices[0].message.tool_calls` holds exactly one call named `record_check` with JSON arguments; otherwise a hint ("endpoint ignored tool_choice"). `require_forced_tool_choice(...)` caches per `(base_url, model)` for the process, for backends to call once at start.

Wiring:
- `EndpointChat.__init__` takes `allow_hosts` and calls `assert_allowed_endpoint` at construction and again in `reply` (the call site that builds the request); a violation raises `GuardError`, which is not a `TransportError`, so it is never retried.
- `MemoryBackend` gains an optional attribute `endpoints: list[str]` (model and embedding URLs it is configured with); `memory_harness` in `cli.py` checks each with `assert_allowed_endpoint`, so no library default can silently go hosted. A backend with no endpoints (bm25) passes.
- `memory_harness` calls `force_telemetry_off()` before `get_backend` and `assert_telemetry_off()` after; `MemoryAugmentedHarness.start` asserts again (a backend with a flag on refuses to start). `replay()` in `driver.py` uses `rollout_workdir`.
- CLI: `run --allow-host HOST` (repeatable, `--harness memory` only, same stray-flag rule as the other memory flags); `config.json` `options` gains `allow_hosts` (sorted) and `telemetry: "off"`. `check-endpoint --base-url URL --model NAME [--api-key-var VAR] [--allow-host HOST]` prints pass/fail and the hint, exit code 1 on failure.
- `GuardError` at run start becomes a one-line `SystemExit`.

Review changes (design review on PR #85):
- `MemoryAugmentedHarness.start` calls `force_telemetry_off()`, then enters `redirect_home(run.workdir)`, then `backend.reset(run)`, then `assert_telemetry_off()`, so the direct-API path (no `memory_harness`) works and a backend that switches a flag on while setting up is refused. It stays inside `redirect_home` until `close()` leaves it, so `update`, `search` and the driver's end-of-run probes all run with HOME and XDG_* redirected.
- `assert_allowed_endpoint` turns resolver failures (`socket.gaierror`) into `GuardError`. In `EndpointChat.reply` the guard call sits outside the `try` that maps `OSError` to a retried `TransportError`.
- `--allow-host` matching is case-insensitive and handles IPv6 with or without brackets; port ignored.
- `replay()` calls `rollout_workdir` before `RunDir.create` for new runs, so a non-empty `work/` leaves no run directory behind. Two rollouts never share a path because a run is one persona and `RunDir.create` refuses an existing run; the docs say so.
- `endpoints` stays out of the `MemoryBackend` Protocol body; callers read `getattr(backend, "endpoints", ())`. The contract docs say a library backend's factory must set every endpoint explicitly before it builds a client.
- A remote Ollama now needs `--allow-host` (behaviour change, documented). `vellum` harness untouched; `--allow-host` is memory-only.
- Tests set flags with `monkeypatch.setenv/delenv`; the "backend start refused" test turns a flag on inside a fake backend's `reset`; a fake backend writing to `Path.home()` must land under `work/.home`. The CLI test's `EndpointChat` fake accepts `allow_hosts=` without weakening it.
- Open questions: all three defaults approved. The judge-endpoint follow-up is filed by the coordinator.

## Alternatives rejected
- Extend `score_export.is_loopback`: name-only, no resolution; left alone (no drive-by), `guards` is the one checker for replay.
- A global `socket` monkeypatch blocking non-loopback connections: broad, fragile, hides which endpoint was wrong.

## Files & interfaces touched
- NEW `convomem_arena/replay/guards.py`, `tests/test_replay_guards.py`
- CHANGED `replay/harnesses/memory.py` (`EndpointChat`, `start`), `replay/backends/base.py` (optional `endpoints`), `replay/driver.py` (`rollout_workdir`), `replay/cli.py` (`--allow-host`, `check-endpoint`, wiring)
- Docs: `docs/guides/replay.md` ("Safety and privacy"), `docs/reference/configuration.md` (flags, env flags), `docs/concepts/replay.md` (config.json options), `CHANGELOG.md`, this file.

## Test plan
`tests/test_replay_guards.py`, no network: allow-list table (loopback names and literals incl. `127.0.0.2`, `[::1]`; a name resolving to loopback vs public via fake `resolve`; mixed answer; `http://127.0.0.1@example.com`; `file://`; `--allow-host` override; port ignored in host match); telemetry set, asserted, tampered value refused, backend start refused; workdir fresh, non-empty refused unless resumed, home redirect restored, two runs never share a path; `import_optional` on an absent module (message names the extra) and on a noisy stdlib-like fake module (output captured); a subprocess check that `import convomem_arena.replay` leaves `mem0`/`langmem` out of `sys.modules`; `check_forced_tool_choice` against an in-process loopback `http.server` that honours, ignores or returns two calls; CLI `check-endpoint` exit codes; `run` rejects a non-loopback `--chat-base-url` and records `allow_hosts` when allowed.

## Risks
- Privacy: this is the guard; a DNS answer can change between check and connect (rebinding); mitigated by loopback-only default, not eliminated. Documented.
- Env redirection is process-global; applied only around backend calls and restored. `config.json` holds hosts only, never keys.
- No new dependency, no `pyproject.toml` change; verifiers/Hub package untouched. Docs impact above.

## Open questions
- Extras `replay-mem0`, `replay-langmem`, `replay-embeddings`: default is to add none here (libraries on hold, no dependency without a listed design); the error text still names the extra, added with #42/#43.
- Local embedding default (fastembed): default is documentation only, in the guide, until a backend uses it.
- Judge endpoints (`rescore`, `judge-check`) are not covered; default is a follow-up issue.

## Size estimate
M

## Outcome (PR #85)

- Built as planned, with the review changes: `start` is `force_telemetry_off()`, enter `redirect_home`, `backend.reset`, `assert_telemetry_off()`; `close()` leaves the redirect. `GuardError` subclasses `ValueError`, so `cmd_run` turns it into a one-line exit.
- `replay()` checks `work/` with `check_fresh_workdir` before `RunDir.create`, then `rollout_workdir(path, resume)`.
- `tests/conftest.py` (autouse) clears the telemetry flags per test so `force_telemetry_off()` never leaks.
- No extras added to `pyproject.toml`; judge endpoints (`rescore`, `judge-check`) are not covered (follow-up filed by the coordinator).

- Review follow-ups (redirects forwarding `Authorization`, direct-API backend endpoint check, tool-choice cache key, absolute HOME) are in #87; judge endpoints get the allow-list in #86.
