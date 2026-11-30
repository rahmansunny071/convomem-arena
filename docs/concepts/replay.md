---
title: "Replay"
description: "Replaying a ConvoMem persona's user turns through an assistant, one at a time, to measure what its memory does while the conversation unfolds."
---

# Replay

The taskset hands a persona's history to a model in one go, and `vellum_eval` imports it in bulk
and asks the questions afterwards. Neither shows **what an assistant does while the conversation
unfolds**: whether it saves a fact when the user states it, what it stores, and whether it calls
memory on small talk. Replay makes that measurable. It sends a persona's recorded **user** turns,
in order, one at a time, into one continuous thread, and records what the assistant and its memory
do on each turn. There is no simulated user: the recorded user turns are the script, so runs are
reproducible and cheap.

Replay scores *memory behaviour*. Answering ConvoMem questions stays with the taskset and
`vellum_eval`.

## The stream

`load_stream` turns one persona into the list of turns a replay sends:

```python
from convomem_arena.data import LocalSource
from convomem_arena.replay.stream import load_stream

stream = load_stream(
    LocalSource("path/to/dataset"),
    persona_file,
    seed=0,
    categories=None,
    per_category=2,
    history_size=24,
)
for turn in stream.turns:
    turn.id, turn.position, turn.is_evidence, turn.evidence_for
```

- **The history** is `vellum_eval`'s: `build_plan` picks up to `per_category` questions per
  category and merges their evidence conversations with same-persona filler into about
  `history_size` conversations, seeded by `(seed, persona)`. The order of a question's evidence
  conversations is kept, so for `changing_facts` the later value stays later.
- **Turns** are the `User` messages of that history, in order. Assistant messages are never sent:
  the assistant under test writes its own replies.
- **Turn ids** are `<persona stem>/<conversation id>/<message index>`, where the index counts every
  message of the original conversation. An id depends only on the data, never on the seed or the
  order, so a turn keeps its id when `history_size` or `per_category` change. Labels, caches and
  comparisons between runs are keyed by it.
- **`stream_hash`** is a sha256 over the ordered ids and the hashes of their text. A run records
  it, so a later rescore can check it is reading the same stream.

## Evidence labels

ConvoMem marks the evidence *messages* of each question. A user turn is an **evidence turn** for
a question when its text equals one of the question's evidence messages after normalising (case,
accents, punctuation and spaces, as in `convomem_arena.text.norm`), or contains it. Only the
question's own evidence conversations are searched. `evidence_roles` gives the turn's index among
that question's evidence messages, which orders the values of a changing fact.

Two kinds of evidence can't be labelled, and both are counted, never dropped silently:

| Field | What it counts |
|---|---|
| `unreplayable_evidence` | evidence messages spoken by the **assistant** (for example `assistant_facts`). Replay never sends them, so their questions are left out of the call and write labels (`Stream.labelled_questions` lists the rest). |
| `unmatched_evidence` | evidence messages that match no message of the question's conversations under the matching rule below (including short evidence found only inside a longer turn, and evidence not found on its stated speaker's side). |

An evidence message is matched to a user turn of its question's conversations by equality after
normalising (case, punctuation, spacing). Evidence of three or more words may also match inside a
longer turn, on whole-word boundaries; shorter evidence must match exactly, or it is counted in
`unmatched_evidence`. When the data states a `User` or `Assistant` evidence speaker (`message_evidences[].speaker`),
it decides whether the message is looked for among user turns or assistant messages.

A conversation without an `id` is an error, since turn ids are built from it. Two copies of an
evidence conversation with the same id but different messages are an error, since the turn ids would no longer say which copy was replayed.

## Inspect a stream

```bash
python -m convomem_arena.replay stream --persona Financial_Advisor --split dev \
    [--local-root PATH] [--categories user_facts,changing_facts] [--per-category 2] [--max-evidence 2] \
    [--history-size 24] [--seed 0]
```

prints counts (turns, evidence turns, questions, unreplayable and unmatched evidence, the stream
hash) as JSON, never conversation text.

## The run directory

A replay writes everything it observes into one run directory, `<out>/<run_id>/`, so every metric
can be recomputed later without the assistant (`convomem_arena.replay.trace.RunDir`):

| File | Content |
|---|---|
| `config.json` | `RunConfig`: schema version, harness and backend (name, version), write policy, retrieval mode, the model endpoint's host only (never a key; at most the *name* of the environment variable that holds one), the stream parameters, `stream_hash`, `dataset_revision`, the convomem-arena version, whether it was a smoke run, and `options` (for `--harness memory`, `oracle: true` when the write policy is `labelled_turns`, `allow_hosts` and `telemetry: "off"`) |
| `manifest.jsonl` | the stream: a `stream` line (`schema_version`, parameters, hash, unreplayable and unmatched evidence), one `turn` line per turn (id, position, evidence labels, text) and one `question` line per planned question. Derived from ConvoMem rows: it stays in the run directory and is never committed |
| `traces.jsonl` | one `TurnRecord` per line, appended and flushed to disk after every turn |
| `probes.jsonl` | `--harness memory` only, written after the last turn: one line per labelled question with the ranked ids the backend returned (`question_id`, `k`, `hit_ids`, `error`). Never committed |
| `snapshot.json` | `--harness memory` only: the store's final items (`id`, `text`), so rescore can resolve ids to text. Derived from ConvoMem rows: stays in the run directory |

A `TurnRecord` holds:

| Field | Meaning |
|---|---|
| `turn_id`, `position` | the turn, from the stream |
| `user_text_ref` | conversation id, message index and sha256 of the user text (the text is in the manifest) |
| `reply` | the assistant's reply |
| `status` | `completed`, `suspended` (the assistant paused to ask the user something), `error` or `skipped` |
| `suspended_reason` | why it paused, for a suspended turn |
| `memory_calls` | each memory or tool call: `kind` (`search`, `write`, `update`, `delete`, `other`), `tool`, what was searched or written, result ids, `declined` (the assistant chose not to save), `error` |
| `writes` | what the store actually received (`op`, `item_id`, `text`) |
| `injections` | memory placed in the model's context: item ids, size in characters, a hash of the text |
| `started_at`, `duration_s`, `error` | timing, and the error of an `error` turn |
| `notes` | harness-specific observations without text, for example Vellum's `trace_id` and `settle_timed_out` |

Reading rules: an unterminated last line of `traces.jsonl` (a crash in the middle of a write) is
skipped even if it parses, and cut before the next append, so a resume sends that turn again; any other malformed line is an error, and so is a turn id
that appears twice. Fields a later version adds are ignored, but an unknown `schema_version` is an
error.

Reading the manifest checks its `schema_version` (a manifest without one counts as version 1) and
recomputes `stream_hash` from the turns, so an edited manifest is an error. `model_endpoint_host`
must be `host` or `host:port` (an IPv6 host keeps its brackets); a URL, user info or path is
rejected. `append` refuses a turn id that is not in the manifest's stream.

`create` writes the manifest and then the config, each atomically. A crash between the two leaves a
manifest without a `config.json`; the directory does not count as a run, and creating it again
overwrites that manifest.

To run a replay, see [Replay a persona](../guides/replay.md).
