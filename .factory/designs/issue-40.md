# Design: Replay: MemoryBackend contract, registry, write policies and a BM25 baseline (#40)

## Problem
Replay can drive a whole assistant (`vellum`) but cannot compare memory systems on one plain chat
model: there is no backend contract, no way to choose when a backend may write, and no offline
baseline. `RunConfig` already has `backend`, `write_policy` and `retrieval_mode`, but nothing sets
them and `--backend` was left for this issue (#37 design). The contract is what #42/#43 implement
and #41/#44 build on, so it must be small and stable.

## Proposed approach
New package `convomem_arena/replay/backends/`:
- `base.py`: dataclasses `MemoryItem(id, text, metadata)` and `MemoryHit(item, score)`; `MemoryBackend`
  Protocol with `name`, `reset(run: RunContext)`, `update(turn, reply) -> list[WriteEvent]`,
  `search(query, k) -> list[MemoryHit]`, `snapshot() -> list[MemoryItem]`. Rule: all state lives in
  memory or under `run.workdir` (paths come only from `run.workdir`, so #41's per-rollout workdirs drop in);
  `reset` clears it, except when `run.resumed`, where it reloads what it persisted there.
- `registry.py`: `register_backend(name, factory)`, `get_backend(name, **options)`,
  `list_backends()`. Factories import lazily; `bm25` is registered at import of the package.
- `bm25.py`: `Bm25Backend` stores each user turn under the stable id `m-<turn.id>` (a re-sent turn
  overwrites its own item, so a crash between `update` and the `TurnRecord` append stores nothing
  twice), appends it to `workdir/items.jsonl`, reloads that file on a resumed `reset` deduping by id
  (last wins), and on a non-resumed `reset` truncates only `workdir/items.jsonl`, nothing else;
  rebuilds `servers.memory.BM25` when dirty, searches with `BM25.top`. No LLM, no new dependency.
- `policies.py`: `WritePolicy` Protocol `should_update(turn) -> bool`; `every_turn`, `labelled_turns`
  (`turn.is_evidence`); `get_policy(name)`; `ORACLE_POLICIES` moves here and `rescore.py` imports it.
- `retrieval.py`: `inject_all(backend, char_budget)` (no budget: everything; else the newest whole
  items that fit, emitted in snapshot order) and `topk(backend, query, k)` (hit ids in rank order, plus
  a `search` `MemoryCall`). Every turn records one `Injection`, empty (`item_ids=[]`, `chars=0`) when
  nothing is injected. `Injection.text_hash` is the sha256 of the injected text.
- `convomem_arena/replay/harnesses/memory.py`: `ChatModel` Protocol (`async reply(prompt) -> str`),
  `EndpointChat(endpoint: JudgeEndpoint, chat_fn=chat)` (runs `judge_client.chat` in
  `asyncio.to_thread`; `URLError`/`HTTPError`/timeout/`ConnectionError` become `TransportError`, a
  malformed body a `TurnError`), `PREAMBLE` (module constant; its hash goes in `config.json`
  `options`) and `MemoryAugmentedHarness(chat_model, backend, policy, retrieval)` with
  `name="memory"`; `start(run)` calls `backend.reset(run)`, `close()` leaves the store alone. Per turn: retrieve (record a `search` `MemoryCall` for topk), build one prompt from
  memory block plus `turn.text` (no thread history, otherwise memory is untested), get the reply,
  then if the policy says so call `update` and record a `write` `MemoryCall` and the `WriteEvent`s.
  Chat failures before any write raise `TransportError`; an `update` failure raises `TurnError` with
  `partial`, so the driver never retries a turn that wrote.
- CLI (`cli.py`): `--harness memory` is built in `cmd_run` by a `memory_harness(args)` builder like
  `vellum_harness` (not a `HARNESSES` entry); `--backend`, `--write-policy`, `--retrieval`, `--top-k`,
  `--char-budget` and `--chat-*` with any other harness are a CLI error; a missing key variable is
  caught before the run. Flags: `--backend NAME`,
  `--backend-opt KEY=VALUE` (repeatable; names only in `config.json`), `--write-policy
  {every_turn,labelled_turns}` (default `every_turn`), `--retrieval {topk,inject_all}` (default
  `topk`), `--top-k N` (5), `--char-budget N`, `--chat-base-url`, `--chat-model`,
  `--chat-api-key-var`. It sets `RunConfig.backend/write_policy/retrieval_mode`, the endpoint host
  and key variable name, and `options["oracle"]=true` for `labelled_turns` with a stderr warning.

## Alternatives rejected
- Feeding the chat model the whole thread history: makes memory unnecessary and measures nothing.
- A new `oracle` field on `RunConfig`: `rescore` already derives it from the policy; one rule, kept in `options`.

## Files & interfaces touched
- NEW `convomem_arena/replay/backends/{__init__,base,registry,bm25,policies,retrieval}.py`
- NEW `convomem_arena/replay/harnesses/memory.py`
- CHANGED `convomem_arena/replay/cli.py`, `rescore.py` (import `ORACLE_POLICIES`)
- NEW `tests/test_replay_backends.py`
- Docs: `docs/guides/replay.md` (new "Memory backends"; "Run a replay" flags; "Write a harness" pointer),
  `docs/concepts/replay.md` (config.json row: oracle option), `CHANGELOG.md`, `.factory/designs/issue-40.md`.

## Test plan
`tests/test_replay_backends.py`, synthetic `FakeSource` stream and a fake `ChatModel`: bm25
store/search/snapshot/ordering; an end-to-end test (`replay()` with the memory harness, fake chat, bm25, `every_turn`, `topk`, then `rescore()`: write coverage non-zero, `oracle` false; `labelled_turns` gives `oracle` true); policy call patterns (every_turn calls N times, labelled_turns only
on evidence turns); `inject_all` budget truncation and `topk` ordering; Injection records ids, chars
and hash, not text; oracle flagged in config, summary and stderr; two consecutive `replay()` rollouts
share nothing (same instance and a file-writing fake backend); resume reloads the store; registry
import with `huggingface_hub`-style optional modules blocked; resume rejects a changed backend,
policy or retrieval; transport error before a write is retried, an `update` error is not.

## Risks
- Privacy: `WriteEvent.text` carries the stored item text and the topk `search` `MemoryCall` carries
  the query (as vellum does; the write metrics read `WriteEvent.text`); only `Injection` is hash-only.
  All of it, and `items.jsonl`, stays in the gitignored run dir like `manifest.jsonl`; fixtures are synthetic.
- No new dependency; `servers.memory` imports `verifiers`, already a base dependency.
- Contract churn hits #41-#45; kept minimal and Protocol-based. Docs impact: listed above.

## Open questions
None (newest-items truncation and the fixed preamble are approved).

## Size estimate
M

## Outcome (PR #79)

- Built as planned: `replay/backends/` (contract, registry, `bm25`, policies, retrieval) and `replay/harnesses/memory.py` (`MemoryAugmentedHarness`, `EndpointChat`).
- Item ids are `m-<turn.id>`; resume reloads `work/items.jsonl`, last row per id wins; a fresh `reset` truncates only that file.
- `WriteEvent.text` and topk queries carry text so the write metrics work; `Injection` is hash-only. One `Injection` per turn.
- `labelled_turns` sets `options.oracle` and the CLI warns; `rescore` reads `ORACLE_POLICIES` from `policies.py`.
- Review follow-ups (self-retrieval after crash-resume, resume config comparison, flag validation, isolation assertion) are in #80.
