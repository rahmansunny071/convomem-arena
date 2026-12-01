---
title: "Quick start: evaluate a personal assistant"
description: "Make a personal assistant live through a ConvoMem persona's history, let it build its own memory, then ask it the questions. Vellum is the worked example."
---

# Quick start: evaluate a personal assistant

The [model quick start](quickstart.md) hands the history to the model. A personal assistant is never handed its history: it hears each conversation once, decides what to remember, files it away, and has to find it again later. To test that, the assistant has to **live through** the conversations first.

`convomem_arena.vellum_eval` does this for [Vellum](https://github.com/vellum-ai/vellum-assistant), an open-source personal assistant with its own memory system. The same four stages apply to any assistant with a memory you can fill and query.

## How it works

1. **Plan.** Pick *N* questions per category for one persona, and merge their evidence conversations (plus filler from the same persona) into **one time-ordered history**, one day apart and ending yesterday. One memory then answers every question.
2. **Build.** Import the history into a clean Vellum instance, let Vellum's own *memory retrospective* review each conversation and call `remember`, force a consolidation pass that files the facts into concept pages, and save the result as a `vellum backup` snapshot. This is the slow part, so it is cached.
3. **Ask.** With memory writing switched off, ask each question in a new conversation. The reply is read from the turn's MLflow trace, and the injected memory from Vellum's memory-v3 pool log.
4. **Score.** Grade with ConvoMem's official judge prompts (any OpenAI-compatible endpoint; default local Ollama), plus two rough diagnostics for fact categories: is the answer anywhere in memory (capture), and was it in what got injected (retrieval).

## Run it

```bash
python -m convomem_arena.vellum_eval.run \
  --source /path/to/vellum-assistant \
  --instance vellum-rsi-eval --persona Small_Business_Owner \
  --per-category 2 --history-size 16
```

`--source` is a vellum-assistant checkout (with `cli/` and `assistant/`), and `--instance` a hatched instance. To run the stages separately, use `--stages build`, then `--stages ask,score --run-dir outputs/vellum-eval/<run-id>`. Each run writes `plan.json`, `build.json`, `answers.jsonl`, `scores.jsonl`, a `report.md` with accuracy per category, and `summary.json` (below).

## A fixed slice for comparing runs

A tuning loop compares one run of the assistant with the next, so it needs the same slice of ConvoMem every time and a result it can read:

```bash
python -m convomem_arena.vellum_eval.run --source /path/to/vellum-assistant --instance vellum-rsi-eval \
  --split dev --list-personas                                   # personas in the dev split
python -m convomem_arena.vellum_eval.run --source /path/to/vellum-assistant --instance vellum-rsi-eval \
  --split dev --persona <persona> --categories changing_facts,abstention,preferences \
  --per-category 4 --seed 0 [--local-root /path/to/dataset]
```

| Option | What it does |
|---|---|
| `--categories a,b` | Ask only these categories (default: all six). |
| `--split dev\|test\|all` | Keep to one persona split. `convomem_arena.data.persona_split(persona_file)` puts about 30% of personas in `test` by a stable hash of the file name, so every repo and run agrees which personas are held out. Tune on `dev`; report on `test`. `--persona` outside the split stops with an error. Default `all`. |
| `--local-root DIR` | Read a local ConvoMem-layout folder (for example one built by pensieve-traces) instead of the Hub. A folder without `core_benchmark` stops with an error. |
| `--list-personas` | Print the persona file names in `--split` and exit. |

## Score a candidate

To score a change to the assistant's memory (a prompt file, a config key) against an untouched run, pass it as an overlay. The harness applies it after every restore (the clean `--baseline` or a cached snapshot) and again before the questions, because a restore replaces the workspace and would wipe anything set up by hand:

```bash
python -m convomem_arena.vellum_eval.run --source /path/to/vellum-assistant --instance vellum-rsi-eval \
  --split dev --persona <persona> --baseline clean.vbundle \
  --workspace-file ./selector.md=rsi-candidate/selector.md \
  --config memory.v3.selectorPromptPath=rsi-candidate/selector.md
```

| Option | What it does |
|---|---|
| `--workspace-file SRC=DEST` | Copy the file `SRC` to `DEST` under the instance workspace. `DEST` must be relative and stay inside the workspace (Vellum only loads prompt overrides from there). Repeatable. |
| `--credential SERVICE:FIELD=FILE` | Store the file's value in the instance vault (`assistant credentials set`) after every restore, which wipes vault values. The file must be readable only by you (`chmod 600`) and is checked before the run starts. The value is kept out of logs, errors and run outputs, though it is on the `assistant` command line (visible in `ps`) for that moment. Repeatable. |
| `--config KEY=VALUE` | Run `assistant config set KEY VALUE` (the CLI reads `VALUE` as JSON, else as text). Applied after the files. Repeatable. |

Write-path keys (the consolidation or retrospective prompt) take effect because the overlay goes on before the history is imported. A cached snapshot (`--reuse-snapshot`) was built under whatever overlay was active then, so rebuild memory when a candidate changes the write path.

`summary.json` holds aggregates only, never questions or replies:

| Field | Meaning |
|---|---|
| `schema` | `1`; bumped when a field changes meaning |
| `persona_file`, `split`, `seed`, `history_size`, `max_evidence` | The slice this run used. `split` is the persona's own split, whatever `--split` was. |
| `categories` | Per category: `n` (judged answers), `right`, `accuracy` (`null` when `n` is 0), `errors` (questions with no verdict; they are left out of `accuracy`, so a comparison should require `errors` to be 0 or count them as wrong) |
| `overall` | `n`, `right`, `accuracy` over all categories |
| `categories_requested`, `judge_model`, `dataset` (`hub` or `local`), `run_id`, `convomem_arena_version` | How it was run |
| `overlay` | The candidate: `config` (key, value) and `files` (destination, SHA-256), never file contents; both empty for an untouched run |

## Before you start

!!! warning "Use a dedicated instance"
    The build restores snapshots over the instance's workspace. Never point it at an assistant you use day to day.

- **A freshly hatched instance** with `mlflowTracing.enabled`, connections and profiles for every call site, and a Claude Code token if call sites use the `claude-code` provider. A snapshot restore wipes that token's value, so keep it in a file only you can read (`chmod 600`) and pass `--credential acp:claude_oauth_token=FILE`: the harness stores it again after every restore.
- **A clean shell environment.** The harness strips `VELLUM_WORKSPACE_DIR` and `*_IPC_SOCKET_DIR` inherited from your shell; a profile that exports another instance's values would otherwise make daemons bind that instance's socket.
- **The Vellum checkout's dependencies, the credential executor included.** `assistant config set` (the overlay, and any setup by hand) waits on the credential executor, so install it with the assistant: `bun install --frozen-lockfile --filter=@vellumai/assistant --filter=@vellumai/vellum-gateway --filter=@vellumai/credential-executor`.
- **PID files survive a restore.** Bundles carry the `*.pid` files of the instance they were taken from, and `vellum restore` writes them over the live ones, so the next `vellum sleep` would miss the running assistant. The harness reads the live PID files before each restore, puts them back after it, and removes stale ones.
- **Restores wait for a settled assistant.** Before each restore the harness waits (best effort, never blocking) until the assistant answers and, for up to two minutes, until its memory jobs are idle: a restore that races the assistant's own writes to `data/` (first-boot jobs on a fresh instance, a daemon still starting) fails with a server error. Such a 5xx is retried once, 30 seconds later.
- **The memory worker is restarted after every restore.** `vellum restore` moves the old databases aside, and a running memory worker keeps them open and never sees the restored instance's jobs, so builds would stall. The harness runs `assistant memory worker stop`, waits for the old worker to exit, and runs `start` after each restore, and `assistant memory v3 rebuild-index` before the questions, so cached v3 lanes pick up the restored pages and the overlay's keys.
- **A build in which no retrospective ran fails.** If the retrospective sweep makes no progress (for example, no memory worker), the run stops before asking and saves no snapshot, instead of scoring an empty memory.
- **The vector index is reset for every persona.** `vellum backup` bundles exclude the Qdrant vector index, and a restore keeps the live one, so persona B restored over persona A would still find A's vectors. After each restore (the clean baseline, or a reused snapshot) the harness stops the instance with `vellum sleep`, removes the index storage under `<workspace>/data/qdrant` (keeping the Qdrant binary in `bin/`), clears the messages lexical-backfill checkpoints so conversation search is re-indexed, starts it with `vellum wake`, checks that Qdrant came up, waits for Vellum to re-embed the restored pages and messages, and rebuilds the v3 lanes. It refuses to remove the index while Qdrant still runs. `build.json` records `"vector_index": "reset"`. This adds a restart (about a minute) per build.
- **Time.** Retrospectives take about 3–5 minutes per conversation on a local 30B model, so a 17-conversation history takes about an hour to build.

## Reading the result

A low score has four possible causes, and the diagnostics help separate them: the fact was never **captured**, **consolidation** dropped it, **retrieval** didn't inject it, or the model had it and still **answered** wrong. Below ten concept pages, Vellum's memory v3 runs a *lean profile* that skips its selector, so a small history never tests retrieval; the report says so when that happens.

`answer_in_memory` in `scores.jsonl` tells you whether a fact made it into the concept pages, but not whether it was captured at all. The probe separates the two from the build's snapshot:

```bash
python -m convomem_arena.vellum_eval.probe outputs/vellum-eval/<run-id> [<run-dir> ...]
```

For every `user_facts` and `changing_facts` question it records `in_buffer` (the answer is in `memory/buffer.md` or `memory/archive/*.md`, which keeps every captured entry after consolidation drains the buffer) and `in_pages` (the answer is in `memory/concepts/`), with the same matcher the run uses. It writes `probe.json` in the run directory: question ids, categories, the two flags, counts (buffer entries, archive files and entries, pages), per-category `capture_rate` and `write_rate`, and overall `never_captured` and `lost_in_consolidation`. It holds no question, answer or memory text. The snapshot is the one `build.json` names (`snapshot`, or `reused_snapshot` for a reused build; a moved run finds it in the `snapshots/` folder next to it), read in place without extracting it. A run without a snapshot (`--no-snapshot`) gets `"snapshot": null` and no flags.

To grade saved replies again with another judge, without rebuilding memory or asking again, write the items to grade as JSON lines (`id`, `category`, `evidence_count`, `question`, `answer`, `response`, `evidence_messages`, taken from `plan.json` and `answers.jsonl`) and run:

```bash
python -m convomem_arena.vellum_eval.grade --items items.jsonl --out verdicts.jsonl \
    --judge-model MODEL --judge-base-url URL [--workers 2]
```

Each output line is `{"id", "right"}` in item order (`right` is null on a judge error, with `error` naming its type), with no prompt or reply text. `--prompt-hashes` prints the sha256 of each official judge prompt, for pinning a judge.

!!! tip "Only want to test Vellum's model?"
    To run the ordinary benchmark with a Vellum assistant answering from a history in its prompt, see [Use a Vellum assistant as the model](../guides/vellum-as-model.md).
