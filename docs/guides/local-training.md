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

score = reward(row["category"], row["question"], row["answer"], reply,
               evidence_messages=row["evidence_messages"],
               evidence_count=row["evidence_count"],
               judge=JudgeEndpoint(model="qwen3:30b-a3b"))  # local Ollama by default
```

- **Fact categories** (`user_facts`, `assistant_facts`, `changing_facts`) are scored with [exact match](../concepts/scoring.md), deterministic and free. Pass `use_judge_for_facts=True` to use the judge instead.
- **Other categories** use ConvoMem's official judge for that category. Without `judge=` they raise `ValueError`. A judge call that fails or can't be parsed scores 0.
- `chat_fn=` replaces the HTTP call, for tests or another client.

!!! warning "Training rewards are not results"
    Exact match can be gamed: a policy can learn short replies that state the gold details without
    understanding the history. Report final scores with the official judges on `test` personas
    only, for example with `vf-run` in `context` mode or `vellum_eval --split test`.
