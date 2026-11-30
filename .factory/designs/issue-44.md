# Design: Replay: probe recall, injection recall and injection-size metrics (#44)

## Problem
Replay scores what a harness writes, not what it retrieves: a backend that writes well but retrieves badly looks perfect. `Injection` records only ids, size and a hash, and nothing asks the store a question after the last turn.

## Proposed approach
- `trace.py`: `RunDir.write_probes(rows, items)` (atomic), `probes()`, `snapshot()`; files `probes.jsonl` (`ProbeRow`: `question_id`, `k`, `hit_ids`, `error`) and `snapshot.json` (`{schema_version, items: [{id, text}]}`). Run dir only.
- NEW `replay/probes.py`: `write_probes(run, stream, backend, k)`: for each `stream.labelled_questions`, `backend.search(q.question, k)` (read-only; an exception becomes `error`, never fails the run), then writes both files.
- `driver.replay(..., probes: bool | None = None, probe_k: int = 5)`: after the loop, unless `stopped_early`, calls `write_probes` when the harness has `memory_backend()` (NEW on `MemoryAugmentedHarness`, returns its backend). `None` = on when that method exists.
- CLI `run`: `--probes` / `--no-probes` (`BooleanOptionalAction`), `--probe-k N` (5). `--probes` with a harness without a backend is an error.
- `rescore.py`: `RescoreContext.run_dir` (set per persona) so a metric can read the two files; register `injection` and `probes` with pools; headline adds `injection_recall`, `probe_recall_facts`.
- NEW `replay/retrieval_metrics.py`:
  - `injection_metrics(stream, records, ctx)`: needed units are (turn T, question q, earlier evidence turn U): `T.evidence_roles[q] > U.evidence_roles[q]`, U replayed and earlier in position. Text of T's injection = texts of its `item_ids`, resolved from `WriteEvent`s of earlier turns (update replaces, delete removes), then `snapshot.json`. Hit when `coverage(fact_terms(U, stream, q), text) >= min_coverage`. Keys: `injection_recall`, `injection_needed`, `injection_hit`, `injection_unresolved_items`.
  - size: per replayed turn that has injections, `chars` = sum, items = count. Keys: `injection_size_mean`, `injection_size_p95` (nearest rank), `injection_size_max` (floats), `injection_chars_total`, `injection_items_mean`, `injection_turns`.
  - `probe_metrics`: only `user_facts`, `assistant_facts`, `changing_facts` count. Covered when `coverage(key_terms(answer, question), joined hit texts) >= min_coverage` (computed at rescore, so `--coverage` works). Questions need all evidence turns replayed. Keys: `probe_recall_facts`, `probe_recall_<category>`, `probe_hit_facts`, `probe_n_facts`; counts `probe_skipped_rubric` (preferences, implicit_connections), `probe_abstention_questions` (never recall), `probe_errors`. Missing files give `None`.

## Alternatives rejected
- Storing injected text in `Injection`: changes the trace contract (#36) and copies text.
- Probing through the harness: mixes in the chat model; the issue scopes probes to the backend.

## Files & interfaces touched
- NEW `replay/probes.py`, `replay/retrieval_metrics.py`, `tests/test_replay_probes.py`
- CHANGED `replay/trace.py`, `replay/driver.py`, `replay/harnesses/memory.py`, `replay/cli.py`, `replay/rescore.py`
- Docs: `docs/guides/replay.md` (run flags, "Reading results", "Rescore" headline), `docs/concepts/replay.md` (run directory table), `CHANGELOG.md`, this file.

## Test plan
`tests/test_replay_probes.py`, synthetic stream with a changing fact and a `bm25`-free fake backend: injection hit and miss; resolution through writes, update and delete; size stats on known lengths (p95, max, empty); probes written by `replay()` and read by `rescore()` with no harness; `--coverage` changes probe results offline; rubric, abstention and error grouping; a partial run skips unreplayed questions; `--no-probes`; `--probes` on `echo` is an error; byte-identical rescore.

## Risks
- Privacy: `snapshot.json` holds item text derived from ConvoMem rows; it stays in the gitignored run dir. Fixtures are synthetic.
- No new dependency, no network, no workflow change. Docs impact listed above.
- Vellum injections are concept page ids; they may not resolve to stored text, so injection recall can be low or `None` there (counted in `injection_unresolved_items`).

## Decisions (maintainer approved the defaults)
- `covered` is not stored in `probes.jsonl`; it is derived at rescore from hit ids and `snapshot.json`.
- A turn needing several earlier facts counts one needed unit per earlier fact.
- Rubric categories are skipped and counted (`probe_skipped_rubric`); abstention is counted, never recall.
- Vellum ids that don't resolve are counted in `injection_unresolved_items`; not verified here.

## Size estimate
M

## Outcome (PR #81)

- End-of-run probes (`replay/probes.py`) search the backend for every labelled question and write `probes.jsonl` and `snapshot.json`; any harness with `memory_backend()` opts in, and `--probes` without one is rejected before a run directory is created.
- `replay/retrieval_metrics.py` adds `injection_recall`, `probe_recall_facts`, `probe_recall_<category>` and `injection_size_*`, derived offline at rescore. Rubric categories and abstention are counted, never in recall.
- Review follow-ups (probe write failures, pooled per-category recall, an e2e injection-recall check) are in #82.
