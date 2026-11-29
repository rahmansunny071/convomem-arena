# Issue #29: training export and reward function for local trainers

Built in yolo mode (maintainer's standing OK, 2026-11-29).

## Approach
- `convomem_arena.train_export`: per category, stream items (`EvidenceStream.category_items`), keep
  personas whose `persona_split` matches `--split`, mix with same-persona filler (`mix`, seeded by
  item id and history size) and render `CONTEXT_PROMPT`, the `context` mode's official prompt.
- `convomem_arena.rewards.reward`: `exact_match` for fact categories; otherwise the official judge
  through `judge_client.judge_answer` with an injectable `chat_fn`. No judge: `ValueError`. A failed
  or unparseable verdict scores 0.

## Decisions
- `--split test` needs `--allow-test` (eval sets only). `--out` inside the checkout is refused, a
  cheap guard against committing ConvoMem rows.
- No new dependency: trainers (MLX, TRL) belong to the consumer repo.
