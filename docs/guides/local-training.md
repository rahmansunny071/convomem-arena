---
title: "Train a small model locally"
description: "Export ConvoMem items for local trainers (QLoRA, GRPO, DPO) and score replies with the same rules the eval uses."
---

# Train a small model locally

Prime's RL trainer needs NVIDIA GPUs. To fine-tune or RL-train a small model on a laptop (for example
with MLX on Apple Silicon: `mlx-lm` for LoRA/QLoRA, `mlx-lm-lora` for GRPO and DPO, or TRL as a
fallback), convomem-arena provides two pieces so the trainer doesn't reimplement prompts or scoring.

## 1. Export training items

```bash
python -m convomem_arena.train_export --split dev \
  --categories changing_facts,abstention,preferences --history-size 12 \
  --out ~/scratch/convomem-train
```

This writes `<out>/<category>.jsonl`, one item per line:

| Field | Meaning |
|---|---|
| `id` | `<category folder>/<n>_evidence/<persona>/<item index>` |
| `category`, `persona`, `evidence_count` | Where the item comes from |
| `prompt` | Exactly what the `context` memory mode shows a model: ConvoMem's official answer prompt around the evidence mixed into `--history-size` same-persona filler conversations |
| `answer`, `question`, `evidence_messages` | The gold answer and what the reward needs |

- Only personas in `--split` are exported. `convomem_arena.data.persona_split` puts about 30% of personas in `test` by a stable hash, so train on `dev` and keep `test` for the final score. `--split test` needs `--allow-test` and is meant for building an eval set, never for training.
- `--out` must be outside the convomem-arena checkout: ConvoMem rows are never committed.
- `--local-root DIR` reads a local ConvoMem-layout folder; `--max-per-category` and `--max-evidence` limit the export; `--seed` changes the mixes.

## 2. Reward a reply

```python
from convomem_arena.judge_client import JudgeEndpoint
from convomem_arena.rewards import reward

score = reward(
    row["category"],
    row["question"],
    row["answer"],
    reply,
    evidence_messages=row["evidence_messages"],
    evidence_count=row["evidence_count"],
    judge=JudgeEndpoint(model="qwen3:30b-a3b"),
)  # local Ollama by default
```

- **Fact categories** (`user_facts`, `assistant_facts`, `changing_facts`) are scored with [exact match](../concepts/scoring.md), deterministic and free. Pass `use_judge_for_facts=True` to use the judge instead.
- **Other categories** use ConvoMem's official judge for that category. Without `judge=` they raise `ValueError`. A judge call that fails or can't be parsed scores 0.
- `chat_fn=` replaces the HTTP call, for tests or another client.

!!! warning "Training rewards are not results"
    Exact match can be gamed: a policy can learn short replies that state the gold details without
    understanding the history. Report final scores with the official judges on `test` personas
    only, for example with `vf-run` in `context` mode or `vellum_eval --split test`.

## 3. Score a trained model on test personas

Export the held-out personas once, as an eval set, and let the model answer them. Serve the model
on an OpenAI-compatible endpoint on this machine, for example `mlx_lm.server`:

```bash
python -m convomem_arena.train_export --split test --allow-test \
  --categories changing_facts,abstention,preferences --history-size 12 --out <scratch>/test-export
mlx_lm.server --model <base model> [--adapter-path <adapter>] --port 8080 &
python -m convomem_arena.score_export --rows <scratch>/test-export/changing_facts.jsonl \
  --model-url http://127.0.0.1:8080/v1 --model default_model --out <scratch>/scores/adapter
```

`--model default_model` matters: `mlx_lm.server` applies `--adapter-path` only to requests that
name `default_model`, and a request naming the base model's id reloads the base without the
adapter, so the "adapter" scores would silently be the base model's.

Each row's `prompt` is the exact `context`-mode prompt, so this is the `context`-mode eval for
those items. Every reply is graded with the official judge for its category (local Ollama
`qwen3:30b-a3b` by default; `--judge-model`, `--judge-url`). `--limit N` scores the first N rows of
each file. A `<think>` block in a reply is dropped before judging, and replies are capped at
`--max-tokens` (1024).

| Output | What it holds |
|---|---|
| `replies.jsonl` | One line per row and sample: `id`, `category`, `persona`, `sample`, `reply`, `right`, `error` |
| `summary.json` | Per category: `n` (all replies), `right`, `errors` (no reply or no verdict), `accuracy` with errors counted as wrong; `overall`; `model`, `judge_model`, `rows`, `samples`, `temperature`, `convomem_arena_version` |

Replies are greedy (temperature 0) by default. `--samples N --temperature T` asks for N replies
per row at temperature T, each judged on its own: a judged right and a judged wrong reply to the
same row make a preference pair for DPO. Sample on `dev` rows for training data, never on `test`.

Both endpoints must be loopback URLs, so scoring never reaches a paid API, and `--out` must be
outside the repository. Run it twice, base and base plus adapter, on the same rows to compare.
