"""Export ConvoMem items as JSONL for local trainers (QLoRA/SFT, GRPO, DPO).

    python -m convomem_arena.train_export --split dev \\
        --categories changing_facts,abstention,preferences --history-size 12 --out <scratch dir>

Writes `<out>/<category>.jsonl`, one item per line:

    {"id", "category", "persona", "evidence_count", "prompt", "answer", "question",
     "evidence_messages"}

`prompt` is exactly what the `context` memory mode shows a model: ConvoMem's official answer
prompt around the item's evidence mixed into `history_size` same-persona filler conversations
(the official mixing, seeded per item). A trained model therefore sees what the eval shows it.

Only personas in `--split` are exported (`convomem_arena.data.persona_split`), so `test`
personas never reach a trainer. `--split test` is refused unless `--allow-test` is passed, which
is meant for building a final eval set, never for training. The output folder must be outside
this repository: ConvoMem rows are never committed.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from convomem_arena.data import (
    CATEGORIES,
    EvidenceItem,
    EvidenceStream,
    HubSource,
    LocalSource,
    Source,
    format_context,
    mix,
    persona_split,
)
from convomem_arena.taskset import CONTEXT_PROMPT

REPO_ROOT = Path(__file__).resolve().parents[1]


def item_row(item: EvidenceItem, filler, history_size: int, seed: int) -> dict:
    """One training row for `item`, with a reproducible mix."""
    folder, _ = CATEGORIES[item.category]
    item_id = (
        f"{folder}/{item.evidence_count}_evidence/{item.persona_file.removesuffix('.json')}"
        f"/{item.item_index}"
    )
    # the same seed string as ConvoMemTaskset.build, so the mix equals the eval's for this size
    rng = random.Random(f"{seed}:{item_id}/ctx{history_size}")
    conversations, _ = mix(item.conversations, filler, history_size, rng)
    return {
        "id": item_id,
        "category": item.category,
        "persona": item.persona_file,
        "evidence_count": item.evidence_count,
        "prompt": CONTEXT_PROMPT.format(
            context=format_context(conversations), question=item.question
        ),
        "answer": item.answer,
        "question": item.question,
        "evidence_messages": item.evidence_messages,
    }


def export(
    source: Source,
    out: Path,
    split: str,
    categories: list[str],
    history_size: int = 12,
    seed: int = 0,
    max_per_category: int | None = None,
    max_evidence: int | None = None,
) -> dict[str, int]:
    """Write one JSONL per category into `out`; return the row count per category."""
    out.mkdir(parents=True, exist_ok=True)
    stream = EvidenceStream(source, seed)
    counts: dict[str, int] = {}
    for category in categories:
        _, available = CATEGORIES[category]
        evidence = [n for n in available if max_evidence is None or n <= max_evidence]
        n = 0
        with open(out / f"{category}.jsonl", "w", encoding="utf-8") as f:
            for item in stream.category_items(category, evidence):
                if persona_split(item.persona_file) != split:
                    continue
                row = item_row(item, stream.filler(item.persona_file), history_size, seed)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
                if max_per_category is not None and n >= max_per_category:
                    break
        counts[category] = n
    return counts


def _inside_repo(path: Path) -> bool:
    if not (REPO_ROOT / "pyproject.toml").exists():
        return False  # installed as a package, not run from a checkout
    return path.resolve().is_relative_to(REPO_ROOT)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="convomem_arena.train_export")
    p.add_argument("--out", required=True, help="output folder, outside this repository")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--allow-test", action="store_true", help="allow --split test (eval sets only)")
    p.add_argument("--categories", default=",".join(CATEGORIES), help="comma list")
    p.add_argument("--history-size", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-per-category", type=int)
    p.add_argument("--max-evidence", type=int)
    p.add_argument("--local-root", help="local ConvoMem-layout dataset instead of the Hub")
    args = p.parse_args(argv)

    if args.split == "test" and not args.allow_test:
        raise SystemExit("--split test is for final eval sets only: add --allow-test")
    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    unknown = [c for c in categories if c not in CATEGORIES]
    if unknown:
        raise SystemExit(f"unknown categories: {', '.join(unknown)}")
    out = Path(args.out).expanduser()
    if _inside_repo(out):
        raise SystemExit(f"{out} is inside the convomem-arena checkout: write exports elsewhere")
    if args.local_root:
        source: Source = LocalSource(args.local_root)
        try:
            source.check_layout()
        except ValueError as err:
            raise SystemExit(str(err)) from None
    else:
        source = HubSource()
    counts = export(
        source,
        out,
        args.split,
        categories,
        history_size=args.history_size,
        seed=args.seed,
        max_per_category=args.max_per_category,
        max_evidence=args.max_evidence,
    )
    for category, n in counts.items():
        print(f"{category}: {n} rows -> {out / (category + '.jsonl')}")


if __name__ == "__main__":
    main()
