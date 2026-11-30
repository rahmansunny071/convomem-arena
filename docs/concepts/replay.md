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
| `unmatched_evidence` | evidence messages that match no message of the question's conversations. |

Two copies of an evidence conversation with the same id but different messages are an error,
since the turn ids would no longer say which copy was replayed.

## Inspect a stream

```bash
python -m convomem_arena.replay stream --persona Financial_Advisor --split dev \
    [--local-root PATH] [--categories user_facts,changing_facts] [--history-size 24]
```

prints counts (turns, evidence turns, questions, unreplayable and unmatched evidence, the stream
hash) as JSON, never conversation text.
