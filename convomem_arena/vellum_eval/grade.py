"""Grade saved (question, answer, reply) items with the official ConvoMem judges, no instance.

    python -m convomem_arena.vellum_eval.grade --items items.jsonl --out verdicts.jsonl \
        --judge-model claude-opus-5-5 --judge-base-url http://127.0.0.1:8765/v1
    python -m convomem_arena.vellum_eval.grade --prompt-hashes

Each line of `--items` has `id`, `category`, `evidence_count`, `question`, `answer`, `response`
and `evidence_messages`, the fields `judge_answer` renders into the category's official prompt.
Each line of `--out` is `{"id", "right"}` (`right` is null on a judge error, with `error` naming
the error type), in item order; no prompt or reply text. Callers (Vellum's `rsi judge calibrate`,
`rsi judge regrade`) build the items from a run's `plan.json` and `answers.jsonl`, so a different
judge can re-grade saved answers without rebuilding memory.

`--prompt-hashes` prints the sha256 of each official judge prompt template, for a judge card.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from convomem_arena import judges
from convomem_arena.vellum_eval.judge import JudgeEndpoint, judge_answer

ITEM_FIELDS = (
    "category",
    "evidence_count",
    "question",
    "answer",
    "response",
    "evidence_messages",
)
PROMPTS = (
    "DEFAULT_PROMPT",
    "RUBRIC_PROMPT",
    "ABSTENTION_PROMPT",
    "USER_FACTS_SINGLE_PROMPT",
    "USER_FACTS_MULTI_PROMPT",
)


def prompt_hashes() -> dict[str, str]:
    return {name: hashlib.sha256(getattr(judges, name).encode()).hexdigest() for name in PROMPTS}


def grade_item(endpoint: JudgeEndpoint, item: dict, chat_fn=None) -> dict:
    kw = {k: item[k] for k in ITEM_FIELDS}
    verdict = (
        judge_answer(endpoint, **kw) if chat_fn is None else judge_answer(endpoint, chat_fn, **kw)
    )
    row = {"id": item["id"], "right": verdict.right}
    if verdict.error:
        row["error"] = verdict.error.split(":", 1)[0][:80]
    return row


def grade(endpoint: JudgeEndpoint, items: list[dict], workers: int = 1, chat_fn=None) -> list[dict]:
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(lambda it: grade_item(endpoint, it, chat_fn), items))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m convomem_arena.vellum_eval.grade")
    p.add_argument("--items", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--judge-model", default="qwen3:30b-a3b")
    p.add_argument("--judge-base-url", default="http://127.0.0.1:11434/v1")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--prompt-hashes", action="store_true", help="print prompt hashes and exit")
    args = p.parse_args(argv)
    if args.prompt_hashes:
        print(json.dumps(prompt_hashes(), indent=1, sort_keys=True))
        return 0
    if not args.items or not args.out:
        p.error("--items and --out are required")
    items = [json.loads(line) for line in args.items.read_text().splitlines() if line.strip()]
    missing = [i for i, it in enumerate(items) if not all(k in it for k in ("id", *ITEM_FIELDS))]
    if missing:
        raise SystemExit(f"items {missing[:5]} lack one of: id, {', '.join(ITEM_FIELDS)}")
    rows = grade(JudgeEndpoint(args.judge_base_url, args.judge_model), items, args.workers)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    errors = sum(r["right"] is None for r in rows)
    print(f"graded {len(rows)} items ({errors} judge errors) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
