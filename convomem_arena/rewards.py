"""Rewards for local trainers (SFT filters, GRPO, DPO pair labelling) on ConvoMem items.

    from convomem_arena.rewards import reward
    score = reward(category, question, answer, response, evidence_messages=[...])

- Fact categories (`user_facts`, `assistant_facts`, `changing_facts`) are scored with
  `exact_match`, which is deterministic and free.
- Other categories (`abstention`, `preferences`, `implicit_connections`) need ConvoMem's official
  judge: pass `judge=` a `JudgeEndpoint` (for example local Ollama). Without one they raise
  `ValueError` instead of guessing. `chat_fn` is injectable so tests never reach a model.

Training rewards are not results. `exact_match` can be gamed (it rewards short replies that state
the gold details), so report final scores with the official judges on `test` personas only.
"""

from __future__ import annotations

from convomem_arena.exact_match import FACT_CATEGORIES, exact_match
from convomem_arena.judge_client import ChatFn, JudgeEndpoint, chat, judge_answer


def reward(
    category: str,
    question: str,
    answer: str,
    response: str,
    *,
    evidence_messages: list[str] | None = None,
    evidence_count: int = 1,
    judge: JudgeEndpoint | None = None,
    chat_fn: ChatFn = chat,
    use_judge_for_facts: bool = False,
) -> float:
    """1.0 for a right answer, 0.0 otherwise.

    `use_judge_for_facts=True` scores fact categories with the judge too (needs `judge`). A judge
    call that fails or can't be parsed scores 0.0, so a flaky endpoint never rewards a reply.
    """
    if not response.strip():
        return 0.0
    if category in FACT_CATEGORIES and not use_judge_for_facts:
        return exact_match(response, answer, question, category, evidence_messages or [])
    if judge is None:
        raise ValueError(
            f"category {category!r} needs a judge: pass judge=JudgeEndpoint(...) "
            "(exact_match only covers the fact categories)"
        )
    verdict = judge_answer(
        judge,
        chat_fn,
        category=category,
        evidence_count=evidence_count,
        question=question,
        answer=answer,
        response=response,
        evidence_messages=evidence_messages or [],
    )
    return 1.0 if verdict.right else 0.0
