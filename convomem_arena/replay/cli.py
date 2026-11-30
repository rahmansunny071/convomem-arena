"""Command line for replay. Prints counts and paths, never conversation text."""

from __future__ import annotations

import argparse
import json

from convomem_arena.data import HubSource, LocalSource, Source
from convomem_arena.replay.stream import Stream, load_stream
from convomem_arena.vellum_eval.run import parse_categories, pick_persona


def source_from(local_root: str | None) -> Source:
    if not local_root:
        return HubSource()
    local = LocalSource(local_root)
    try:
        local.check_layout()
    except ValueError as err:
        raise SystemExit(str(err)) from None
    return local


def add_stream_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--persona", required=True, help="substring of the persona file name")
    p.add_argument("--split", choices=["dev", "test", "all"], default="all")
    p.add_argument("--local-root", help="local ConvoMem-layout dataset folder instead of the Hub")
    p.add_argument("--categories", help="comma list of categories (default: all)")
    p.add_argument("--per-category", type=int, default=2)
    p.add_argument("--history-size", type=int, default=24)
    p.add_argument("--max-evidence", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)


def stream_from_args(args: argparse.Namespace) -> Stream:
    source = source_from(args.local_root)
    persona = pick_persona(source, args.persona, args.split)
    try:
        return load_stream(
            source,
            persona,
            seed=args.seed,
            categories=parse_categories(args.categories),
            per_category=args.per_category,
            history_size=args.history_size,
            max_evidence=args.max_evidence,
        )
    except ValueError as err:
        raise SystemExit(str(err)) from None


def cmd_stream(args: argparse.Namespace) -> None:
    print(json.dumps(stream_from_args(args).counts(), indent=1))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m convomem_arena.replay")
    sub = p.add_subparsers(dest="command", required=True)
    stream = sub.add_parser("stream", help="print a persona's replay stream counts (no text)")
    add_stream_args(stream)
    stream.set_defaults(func=cmd_stream)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)
