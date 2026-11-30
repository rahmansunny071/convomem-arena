---
title: "Replay a persona"
description: "Run a replay of one ConvoMem persona through a harness, smoke-test it, resume it, and write your own harness."
---

# Replay a persona

[Replay](../concepts/replay.md) sends a persona's recorded user turns, one at a time, to an
assistant under test (a **harness**) and records what happened on every turn in a run directory.

## Run a replay

```bash
python -m convomem_arena.replay run --persona Financial_Advisor --split dev \
    --harness <name or package.module:Class> [--harness-opt KEY=VALUE ...] \
    [--local-root PATH] [--categories user_facts,changing_facts] [--history-size 24] \
    [--out outputs/replay | --run-dir DIR] [--smoke] [--max-turns N] [--resume] \
    [--timeout 600] [--retries 2] [--fail-fast] [--probes | --no-probes] [--probe-k 5]
```

`--harness memory` wraps a plain chat model with a memory backend and adds its own flags
(`--backend`, `--backend-opt`, `--write-policy`, `--retrieval`, `--top-k`, `--char-budget`,
`--chat-base-url`, `--chat-model`, `--chat-api-key-var`); see [Memory backends](#memory-backends).
Those flags with any other harness are an error.

- Turns are sent **strictly in order**, each only after the previous one ended, into **one
  continuous thread**: the harness is started once per call and never opens a new thread
  mid-persona. (A timed-out turn is the exception: the next turn is sent although the assistant
  may still be busy, so a harness should wait until its assistant is idle before returning.)
- A new run goes to `--out/<timestamp>-<persona>/` (default `outputs/replay/`, which git ignores;
  a folder outside the checkout is better for real runs) or exactly to `--run-dir`. A directory that
  already holds a run is refused unless you resume it.
- The harness gets a fresh working directory, `<run dir>/work/`.
- It prints a summary (turns sent, completed, suspended, errors) as JSON, never conversation text.

The built-in `echo` harness replies "ok" and never calls memory. It checks the plumbing (stream,
run directory, resume) without an assistant.

### Smoke-test first

Before a full live run, check one persona with `--smoke`: it sends the first `--max-turns` turns
(default 3) plus the first evidence turn, so one memory-relevant turn is always exercised.
`config.json` records `smoke: true` and the limit, so a smoke run is never mistaken for a full one.
`--max-turns N` without `--smoke` sends exactly the first N turns.

### Suspended turns

An assistant may stop mid-turn and ask the user something ("shall I save this?"). Replay has no
simulated user, so the turn is recorded as `suspended` with everything observed up to that point,
and the next **recorded** user turn is sent without an answer. Suspended turns are counted on their
own: they are neither errors nor "no memory call".

### Errors and retries

| What happens | Recorded as | Retried? |
|---|---|---|
| The harness raises `TransportError` (could not reach the assistant) | `error` after the last retry | up to `--retries` times, with a growing pause |
| A `TransportError` whose partial result already wrote memory (a write event, or a write, update or delete call) | `error` ("not retried: it wrote memory") | never: a retry could store the fact twice |
| The turn takes longer than `--timeout` seconds | `error` ("timed out"), and the run stops | never: the assistant may still be working on it, so sending the next turn would break the order; `--resume` continues after it |
| The harness raises its own `TimeoutError` (for example a socket timeout) | `error` ("harness raised TimeoutError") | no |
| The harness raises `TurnError` | `error` | no |
| The harness returns a `status` other than `completed` or `suspended` | `error` ("invalid status") | no |
| Any other exception | nothing; the run stops | resume it |

After an `error` turn the run goes on, unless `--fail-fast` is set or the turn timed out. Error
text is scrubbed before it is recorded: `user:password@` in a URL, query-string values and
`Bearer`/`Basic` tokens become `[redacted]`. `run` prints its summary and then exits 1 if any turn
of that invocation was an `error` (so also after `--fail-fast` or a timeout), 0 otherwise. A run
stopped early is not probed.

### Resume

`--resume --run-dir DIR` skips the turns already in `traces.jsonl` (including `error` turns) and
continues with the rest. It refuses a directory without a run, and a run whose harness, backend,
policies, stream parameters, `stream_hash`, `smoke` or `max_turns` differ, so the records always
come from one configuration. The harness's `start()` gets `run.resumed = True` and the same
`run.run_id`: a harness should reattach to the thread it opened for that run (for example by
keeping the thread id under `run.workdir`). One that can't opens a new thread, and the turns after
the resume then see no earlier context.

## Replay through Vellum

The `vellum` harness replays a persona into a **dedicated, freshly hatched Vellum test instance**
(`vellum hatch --disable-platform`), never your everyday assistant: with `--baseline` it restores a
snapshot over the instance's workspace, and every replayed turn writes to its memory.

```bash
python -m convomem_arena.replay run --persona Financial_Advisor --split dev --harness vellum \
    --instance vellum-rsi-eval --vellum-source ~/src/vellum-assistant \
    [--baseline ~/.vellum-rsi/eval/baseline.vbundle] [--settle-s 60] \
    [--credential acp:claude_oauth_token=~/.vellum-rsi/claude-token] \
    [--mlflow-url http://127.0.0.1:5055] [--mlflow-experiment vellum-rsi-eval] --smoke
```

Smoke-test one persona first (`--smoke`), then run it in full. `--instance` and `--vellum-source`
are required. The instance needs MLflow turn tracing on, as for `vellum_eval`, and uses whatever
model provider you configured; the harness adds no model calls of its own.

- **Start.** A new run restores `--baseline` (if given) and waits until the instance is healthy.
  All turns go to one conversation, keyed `convomem-replay:<run id>`; a resumed run uses the same
  key and never restores over the memory built so far.
- **Each turn.** `vellum message` on that key, then the finished turn's MLflow trace (the reply is
  on its root span). Memory calls come from its tool spans (`remember` is a write, `recall` a
  search, `delete_memory_page` a delete; other tools are not recorded; a tool input clipped by
  tracing is kept as its raw text); injections are the concept pages memory v3 chose for the turn
  (`memory.v3.retrieve` span: `page:<slug>` ids, the same ids the writes use, each once, characters
  and a hash of the page text as the turn read it, that is, before the turn; the
  capability pages it also chooses, such as skills and CLI docs, are not memory and are only
  counted, in `notes.non_memory_pages_chosen`); a turn with an
  `ask_question` call is `suspended`.
- **Settling.** After the trace, the harness waits until no memory job is running or due (a job
  deferred to later doesn't count) and the buffer has stopped growing between two polls, for at most `--settle-s` seconds (default 60).
  A turn that hits the cap is recorded with `notes.settle_timed_out: true` and the run goes on.
  (The buffer itself only drains when consolidation runs, so waiting for an empty buffer would hit
  the cap on every turn.)
- **Credentials.** `--credential SERVICE:FIELD=FILE` (repeatable) stores a vault value again
  after the baseline restore, which wipes it; the file must be `chmod 600`. Use it for the Claude
  Code token (`acp:claude_oauth_token`) when call sites run on the `claude-code` provider.
- **Writes.** New buffer entries and new, changed or deleted concept pages since the previous
  turn, attributed to the turn in which they first appear. A write that lands while a turn settles
  counts for that turn; one that lands after the cap counts for the next, which the windowed
  metrics match. The memory state after each turn is saved to `work/vellum_state.json` in the run
  directory, so a resumed run attributes writes made since a crash to its first turn.
- **Failures.** A turn whose `vellum message` command times out, or whose MLflow trace can't be
  read, is recorded as an error and not retried (the message may have been delivered, and a retry
  would send it twice); a message the instance rejects is an undelivered message and is retried.
  `--harness-opt` is not accepted with `--harness vellum`.
- `config.json` records the instance name, the Vellum source commit, the baseline file name, the
  settle cap and `retrospective_every: null` (no extra retrospective runs).

Vellum has no explicit "declined to save" signal in its traces, so `declined_saves` stays 0 for
this harness.

## Memory backends

`--harness memory` compares memory systems on the same plain chat model. The chat model is any
OpenAI-compatible endpoint (`--chat-base-url`, `--chat-model`; `--chat-api-key-var` names the
environment variable that holds a key, which must be set before the run starts). The backend is
what differs:

```bash
python -m convomem_arena.replay run --persona Financial_Advisor --split dev \
    --harness memory --backend bm25 --write-policy every_turn --retrieval topk --top-k 5
```

Per turn the harness retrieves from the backend, puts the memory and the current user message in
one prompt (the model never sees the earlier thread, or memory would not be what is measured),
asks the chat model, then lets the write policy decide whether the backend gets `update`.

### The contract

A backend (`convomem_arena.replay.backends.base.MemoryBackend`) has a `name`, a `version` and:

| Method | Purpose |
|---|---|
| `reset(run)` | a fresh store for this rollout; keep all state in memory or under `run.workdir`, and take paths only from it. With `run.resumed` it reloads what it persisted there instead |
| `update(turn, reply) -> list[WriteEvent]` | the write path; return what the store received (the item id and its text) |
| `search(query, k) -> list[MemoryHit]` | the retrieval path, best first |
| `snapshot() -> list[MemoryItem]` | everything stored, oldest first |

Register one with `register_backend(name, factory)`; `get_backend(name, **options)` builds it
(`--backend-opt KEY=VALUE`, repeatable; `config.json` records the option names only). The factory is
called on first use, so a backend that needs an optional library imports it there and listing
backends never imports one. The built-in `bm25` backend stores each user turn under the id
`m-<turn id>` (a turn sent twice overwrites its own item) in `<run dir>/work/items.jsonl` and
retrieves with BM25; it needs no model and nothing beyond the base install.

### Write policies

| `--write-policy` | `update` is called | Rankable |
|---|---|---|
| `every_turn` (default) | after every turn | yes |
| `labelled_turns` | only after evidence turns | no: an **oracle** |

`labelled_turns` writes exactly where a fact is, so its call and write scores are trivially high
(call F1 of 1.0 says nothing). The run is flagged: `config.json` has `options.oracle: true`,
`summary.json` has `oracle: true`, and the command prints a warning. Rankings leave oracle runs out.

### Retrieval modes

| `--retrieval` | Memory in the prompt |
|---|---|
| `topk` (default) | the `--top-k` best hits (default 5) for the turn's text, recorded as a `search` call |
| `inject_all` | everything stored; with `--char-budget N`, the newest whole items that fit, in stored order |

Every turn records one `Injection` (item ids in rank order for `topk`, empty when nothing was
injected). The trace holds the stored item text in `WriteEvent.text` and the query in the `search`
call, as the vellum harness does, so the write metrics can read them; an `Injection` holds ids, size
and a hash only. All of it stays in the run directory, which is never committed. `config.json`
records a hash of the prompt preamble in `options.harness_info.preamble_hash`, so runs made with a
different preamble are not mistaken for the same harness.

### End-of-run probes

After the last turn a `--harness memory` run asks the **backend** (not the chat model) every
labelled question: `backend.search(question, k)`, with `k` from `--probe-k` (default 5). It writes
`probes.jsonl` (question id, `k`, the ranked ids of the hits, an `error` name if the search
failed) and `snapshot.json` (the store's final items) into the run directory, so rescoring needs
nothing else. `--no-probes` skips it; `--probes` insists on it and is an error, before any run directory is
created, with a harness that has no `memory_backend()`. A harness opts in by having a `memory_backend()` method. `search` must not change
the store. A run that stopped early (`--fail-fast`) is not probed. Both files hold text derived
from ConvoMem rows and stay in the run directory.

### Endpoint rules for a backend

A backend that talks to a model or embedding endpoint lists every URL it is configured with in an
optional `endpoints` attribute (it is not part of the Protocol; bm25 has none). The factory of a
library backend must set every endpoint explicitly, with no library default, before it builds a
client: a library that falls back to a hosted API when none is set would send conversation text
off the machine. `--harness memory` checks each listed URL before the run starts.

## Safety and privacy

Conversation text stays on this machine. `convomem_arena.replay.guards` enforces it for
`--harness memory` (the `vellum` harness drives a local test instance and is unchanged):

- **Endpoint allow-list.** The chat endpoint and every endpoint a backend lists (model or
  embedding) must be loopback: an IP literal in `127.0.0.0/8` or `::1`, or a name that resolves only
  to such addresses. Anything else, a name that does not resolve, a non-http(s) scheme and user info
  (`http://127.0.0.1@example.com`) are refused. `--allow-host HOST` (repeatable) allows one
  non-loopback host; matching is case-insensitive, ignores the port and takes IPv6 with or without
  brackets. The allowed hosts are recorded in `config.json` `options.allow_hosts`. The check runs
  when the chat client is built and again before every request, and a refusal is never retried.
  **A model server on another machine, for example a remote Ollama, now needs `--allow-host`.**
  A DNS answer can change between the check and the connection; the loopback-only default is the
  protection, not a guarantee against a hostile resolver.
- **Telemetry off.** Before any optional library is imported, `MEM0_TELEMETRY`,
  `ANONYMIZED_TELEMETRY`, `LANGSMITH_TRACING`, `LANGCHAIN_TRACING_V2` and `DO_NOT_TRACK` are set to
  their off values (see [Configuration](../reference/configuration.md#replay-safety)); the harness
  checks them again after the backend's `reset` and refuses to start if one is on.
  `config.json` records `options.telemetry: "off"`.
- **A fresh working directory.** A run's `work/` must be empty (a new run with a non-empty `work/`
  fails before anything is written), and two runs never share one: a run is one persona and a run
  directory that holds a run is refused. While the harness runs, `HOME` and the XDG directories
  point into `work/.home`, so a library's default `~/.something` store lands inside the run
  directory. Backends take their paths from `run.workdir` only.
- **Optional libraries.** A library is imported lazily with `guards.import_optional(name, extra)`,
  which captures its import output and warnings and, when it is missing, fails with one line naming
  the extra to install. Importing `convomem_arena.replay` imports no optional library.
- **Local embeddings.** A backend that embeds text should use a local embedding model (for example
  fastembed) so embedding calls never leave the machine; its embedding endpoint is subject to the
  same allow-list.

### Check that an endpoint honours a forced tool_choice

Some libraries force a tool call to extract structured data. Not every server honours that.

```bash
python -m convomem_arena.replay check-endpoint --base-url http://127.0.0.1:11434/v1 --model qwen3:30b-a3b
```

It sends a request that forces one tool and passes only when the reply holds exactly that tool call
with JSON arguments; otherwise it prints `fail:` with a hint and exits 1. A backend that needs
forcing calls `guards.require_forced_tool_choice` once at start (cached per process).

## Write a harness

A harness is any class with a `name`, a `version` and three async methods
(`convomem_arena.replay.driver.Harness`):

```python
from convomem_arena.replay.driver import RunContext, TransportError, TurnResult
from convomem_arena.replay.stream import Turn
from convomem_arena.replay.trace import MemoryCall, WriteEvent


class MyHarness:
    name = "my-assistant"
    version = "0.1"

    def __init__(self, base_url: str = "http://127.0.0.1:8080") -> None:
        self.base_url = base_url

    async def start(
        self, run: RunContext
    ) -> None: ...  # open one new thread; run.workdir is a fresh folder for this run

    async def send(self, turn: Turn) -> TurnResult:
        ...  # send turn.text, wait until the turn ends, then report what you observed
        return TurnResult(
            reply="...",
            memory_calls=[MemoryCall(kind="write", tool="remember", query_or_content="...")],
            writes=[WriteEvent(item_id="m1", text="...")],
        )

    async def close(self) -> None: ...
```

Run it with `--harness mypackage.module:MyHarness --harness-opt base_url=http://127.0.0.1:9000`.
Options are passed to the constructor as strings; `config.json` records their names, never their
values. Report what the assistant did, without judging it: set `declined=True` on a call where the
assistant chose not to save, return `status="suspended"` when it paused for the user (`status` must be `completed` or `suspended`), and raise
`TransportError(message, partial)` only when the turn was **not delivered** (with `partial`
holding anything already observed): a retry sends the user turn again. The driver never decides what a memory call means; the metrics do.

`convomem_arena.replay.driver.ScriptedHarness` replays a script of results keyed by turn id; use
it in tests.

## Reading results

`convomem_arena.replay.metrics.persona_metrics(stream, records, window=2, min_coverage=0.6)`
computes the deterministic metrics of one persona's run from the manifest's stream and the
records in `traces.jsonl` alone. Only replayed turns count, so a smoke run is scored on the turns
it sent (`turns_replayed` next to `turns_in_stream`).

Terms: **E** is the replayed evidence turns, **F** the other replayed turns (filler). A **call
turn** has at least one memory call of kind `write` or `update` that is not `declined`. A **fact**
is one (evidence turn, question) pair; its terms are the answer's key terms that the turn states,
or the turn's own content words when it states none of them (an earlier value of a changing fact).

| Metric | Definition |
|---|---|
| `call_precision_*`, `call_recall_*`, `call_f1_*` | matched call turns / call turns; matched evidence turns / evidence turns; their F1 (0 when either is 0, so a harness that saves nothing scores 0) |
| `write_precision_*`, `write_recall_*`, `write_f1_*` | matched writes / writes (deletes excluded); matched facts / facts. A write matches a fact when its text holds at least `min_coverage` of the fact's terms as whole words |
| `*_strict` | a call or write matches only on the evidence turn itself |
| `*_w<N>` | it may land up to N turns later (default `w2`). Both are always reported side by side |
| `call_matched_*`, `write_matched_*` | the numerators, for pooling across personas |
| `call_declined_*`, `write_declined_*` | evidence turns or facts left unmatched where the assistant declined to save inside the window: a choice, not a late save, so they leave the recall denominator. Each declined turn excuses at most one (earliest first) |
| `records_unknown_turns` | records whose turn id is not in the stream (they are not scored; a non-zero count means the traces and stream don't belong together) |
| `declined_saves` | memory calls marked `declined` |
| `false_call_turns`, `false_call_rate` | filler turns that are call turns (a write or update that wasn't declined); rate over F |
| `over_call_turns`, `over_call_rate` | filler turns with any memory call (`search`, `write`, `update` or `delete`, not declined; `other` tool calls don't count); rate over F |
| `suspended_turns`, `error_turns` | turns recorded as `suspended` or `error` (a suspended turn's calls still count) |
| `labels_excluded_unreplayable` | questions left out of the labels because their evidence was spoken by the assistant |
| `labels_unmatched_evidence` | evidence messages that matched no turn |

Matching is **one-to-one** and maximal (earliest first on ties): a single late call inside the
windows of two evidence turns satisfies only one of them, and a write that covers two nearby facts
goes to the one no other write can cover. A ratio whose denominator is 0 is `null`, never 0. The
window and the coverage threshold are recorded in the output (`window`, `min_coverage`). The
result also has a per-turn table (`turns`) that says which call or write matched each evidence
turn, for debugging.

Matching stored text to a fact uses whole words without stemming, so a memory that says "lives"
for "live" misses, while a memory that happens to share common words with a fact can match it.
Read the write numbers as approximate; the judge metrics (#46) exist partly for this.
`labels_excluded_unreplayable` and `labels_unmatched_evidence` count over the whole stream, the
other counts over the replayed turns. `error` and `skipped` turns count as replayed.

### Retrieval metrics

These read what memory handed to the model, not what it stored. They are registered with rescore
and need no harness.

| Metric | Definition |
|---|---|
| `injection_recall`, `injection_needed`, `injection_hit` | For an evidence turn *k > 0* of a question (multi-evidence, `changing_facts`), each earlier evidence turn of the same question is a *needed fact*. It is a hit when the memory text injected for turn *k* holds at least `min_coverage` of that fact's terms (the same terms as the write metrics). Recall is hits / needed |
| `probe_recall_facts`, `probe_recall_<category>` | Over `user_facts`, `assistant_facts` and `changing_facts`: the share of questions whose top-`k` retrieved items together hold at least `min_coverage` of the answer's key terms. `--coverage` applies at rescore time. Questions with an evidence turn that was not replayed, a failed search (`probe_errors`) or no key terms (`probe_unscorable`) are left out |
| `probe_skipped_rubric`, `probe_abstention_questions` | `preferences` and `implicit_connections` are judged by rubric, not by a gold string, so they are counted and left out of recall. `abstention` wants nothing relevant retrieved, so it is counted and never scored as recall |
| `injection_size_mean`, `injection_size_p95`, `injection_size_max`, `injection_chars_total`, `injection_items_mean`, `injection_turns` | Characters (and items) injected per replayed turn that recorded an injection; p95 is nearest-rank. Compare backends at equal recall |

Limits: injection recall is an **approximation**. It only measures the turns the dataset lets us
label (a later statement of a fact that needs an earlier one), says nothing about other turns, and
matches whole words without stemming. The trace keeps only item ids for an injection, so the
injected text is rebuilt from the text the store was sent before that turn, then from
`snapshot.json`; ids that resolve to neither (for example Vellum's concept pages) are counted in
`injection_unresolved_items` and contribute no text, so recall there reads low. Probe recall
needs `probes.jsonl` and `snapshot.json`; without them it is `null`. `injection_size_p95` and
`_max` are not pooled across personas.

## Rescore

```bash
python -m convomem_arena.replay rescore --run-dir DIR [--window 2] [--coverage 0.6] \
    [--judge-model NAME] [--no-judges] [--cache-dir DIR] [--provisional-file FILE]
```

recomputes every metric from the files of a run, **without the harness**, and writes
`metrics.json` and `summary.json` into `DIR`. `DIR` is one run directory, or a folder whose
sub-folders are run directories (one per persona) made with the same harness, backend, write
policy and retrieval mode. It checks that the manifest's turns still hash to the recorded
`stream_hash`, never changes `traces.jsonl`, and refuses to overwrite a `metrics.json` or `summary.json` written for
other runs (the error names the file to delete to start over). `--window` must be 0 or more. Change `--window` or `--coverage` and run it again: the traces stay as they are.

With no judge metrics or with `--no-judges`, rescore makes no network calls and
the same inputs give a byte-identical `metrics.json`.

`metrics.json` holds, per persona, every metric and the per-turn match table. Metrics are
registered with `convomem_arena.replay.rescore.register_metric(name, fn, pool=..., needs_judge=...,
provisional=..., headline=[...])`, so a new metric needs no change to rescore.

### summary.json

Aggregates only, never text (schema 1):

| Field | Meaning |
|---|---|
| `schema` | the summary format version (1) |
| `run_ids` | the `run_id` of every run scored, sorted; a `metrics.json` or `summary.json` with other ids is never overwritten |
| `harness`, `backend`, `write_policy`, `retrieval_mode` | what was run |
| `oracle` | `true` for the `labelled_turns` write policy, which writes only on turns known to hold facts: its call scores are trivially high, so it is never ranked |
| `smoke` | any of the runs was a smoke run |
| `window`, `min_coverage` | the matching parameters |
| `judge_models` | judge models used, if any |
| `counts` | personas, replayed turns, evidence turns, suspended and error turns |
| `macro` | per-persona mean of every ratio; personas where it is `null` are skipped |
| `macro_skipped_personas` | for each ratio, how many personas were skipped because it was `null` |
| `pooled` | the same ratios computed over all personas together (sum of numerators over sum of denominators) |
| `headline` | `call_f1_strict`, `call_f1_w<N>`, `write_f1_strict`, `write_f1_w<N>`, `false_call_rate`, `injection_recall`, `injection_size_mean`, `probe_recall_facts`, each with the aggregate it uses (`macro` by default, because personas differ in length) |
| `provisional` | metrics that are registered as provisional, or whose `judge_prompts` include a prompt listed in `provisional.json` for the judge model in use (see "Judge robustness") |
| `convomem_arena_version` | the version that computed it |

### Verdict cache

Judge metrics keep their verdicts in `<run-dir>/verdicts/` (or `--cache-dir`),
keyed by the sha256 of the prompt version, the judge model, the item id and the rendered prompt
(`convomem_arena.replay.cache.VerdictCache`). A hit is reused; an error (transport, parse,
timeout) is never cached, so a re-run judges only what failed. Entries are written atomically, and
a corrupt one is judged again.

### Judge infrastructure

Replay judge prompts answer with a JSON object. `convomem_arena.replay.judging` holds what they
share (the ConvoMem RIGHT/WRONG judges keep their own parser):

- `extract_json_object(text)` returns the first balanced `{...}` object that parses, ignoring prose,
  code fences and braces inside strings; `validate(model, obj)` is strict (unknown keys, wrong types
  and missing fields are errors naming the field).
- `ReplayJudge(prompt_id, prompt_version, render, schema, key=..., cases=...)` describes a prompt.
  `run_judge(endpoint, judge, item, cache)` returns a verdict record
  `{item_id, prompt_id, prompt_version, judge_model, verdict, raw}`, or an error record with an
  `error` key instead of `verdict`. Errors are returned, never raised, and never cached; the cache
  key is `cache_key(prompt_version, judge_model, item_id, rendered_prompt)`. `judge_once` is the
  uncached call.
- A metric declares the prompts it depends on with `register_metric(..., judge_prompts=[...])`
  (this implies `needs_judge`).

### Judge robustness check

```bash
python -m convomem_arena.replay judge-check --judge-model NAME [--repeats 3] [--bar 0.9] \
    [--cases FILE] [--out outputs/replay-judge-check]
```

Run by hand against a local endpoint (`--judge-base-url`, `--judge-api-key-var`). It judges every
registered replay prompt with its committed synthetic case file (`ReplayJudge.cases`, or `--cases`)
and writes `report.json` (the four rates for every prompt, also printed) and `provisional.json` to
`--out` (under the gitignored `outputs/`). `provisional.json` is written on every run, replacing the
last one, and lists only the prompts below the bar (`prompts: []` when all pass). Rescore reads
`<run-dir>/provisional.json` by default: copy the file there or pass `--provisional-file`. A
prompt is matched by `prompt_id` only, whatever its version (conservative for now). See
[Judge robustness](../quality/judge-robustness.md#replay-judges).
