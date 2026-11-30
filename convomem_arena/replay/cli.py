"""Command line for replay. Prints counts and paths, never conversation text."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import time
from pathlib import Path

from convomem_arena.data import HubSource, LocalSource, Source
from convomem_arena.replay.driver import EchoHarness, Harness, replay
from convomem_arena.replay.rescore import rescore
from convomem_arena.replay.stream import Stream, load_stream, persona_stem
from convomem_arena.replay.trace import Component, RunConfig, RunDirError
from convomem_arena.vellum_eval.run import arena_version, parse_categories, pick_persona

HARNESSES = {"echo": EchoHarness}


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


def parse_options(pairs: list[str] | None) -> dict[str, str]:
    options = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"--harness-opt expects KEY=VALUE, got {pair!r}")
        options[key] = value
    return options


def make_harness(name: str, options: dict[str, str]) -> Harness:
    """A built-in harness by name, or `package.module:Class` for any other harness."""
    if name in HARNESSES:
        factory = HARNESSES[name]
    elif ":" in name:
        module, _, attr = name.partition(":")
        factory = getattr(importlib.import_module(module), attr)
    else:
        raise SystemExit(f"unknown harness {name!r} (built in: {', '.join(HARNESSES)})")
    return factory(**options)


def vellum_harness(args: argparse.Namespace) -> Harness:
    from convomem_arena.replay.harnesses.vellum import VellumHarness
    from convomem_arena.vellum_eval.instance import VellumInstance

    if not args.instance or not args.vellum_source:
        raise SystemExit(
            "--harness vellum needs --instance (a dedicated, freshly hatched test instance, "
            "never your everyday assistant) and --vellum-source"
        )
    instance = VellumInstance(
        args.instance,
        Path(args.vellum_source).expanduser(),
        mlflow_url=args.mlflow_url,
        mlflow_experiment=args.mlflow_experiment,
    )
    return VellumHarness(instance, baseline=args.baseline, settle_s=args.settle_s)


def cmd_run(args: argparse.Namespace) -> None:
    stream = stream_from_args(args)
    options = parse_options(args.harness_opt)
    if args.harness == "vellum":
        harness = vellum_harness(args)
    else:
        harness = make_harness(args.harness, options)
    describe = getattr(harness, "describe", None)
    max_turns = args.max_turns if args.max_turns is not None else (3 if args.smoke else None)
    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_dir = Path(args.out) / f"{stamp}-{persona_stem(stream.params.persona_file)[-24:]}"
    config = RunConfig(
        run_id=run_dir.name,
        harness=Component(name=harness.name, version=harness.version),
        stream=stream.params,
        stream_hash=stream.stream_hash,
        dataset_revision=stream.dataset_revision,
        convomem_arena_version=arena_version(),
        smoke=args.smoke,
        max_turns=max_turns,
        options={
            "harness": sorted(options),
            "timeout_s": args.timeout,
            "retries": args.retries,
            **({"harness_info": describe()} if describe else {}),
        },
    )
    summary = asyncio.run(
        replay(
            harness,
            stream,
            run_dir,
            config,
            resume=args.resume,
            timeout=args.timeout,
            retries=args.retries,
            fail_fast=args.fail_fast,
        )
    )
    print(json.dumps(summary.as_dict(), indent=1))


def cmd_rescore(args: argparse.Namespace) -> None:
    try:
        _, summary = rescore(
            args.run_dir,
            window=args.window,
            min_coverage=args.coverage,
            judges=not args.no_judges and bool(args.judge_model),
            judge_model=args.judge_model,
            cache_dir=args.cache_dir,
        )
    except (RunDirError, ValueError) as err:
        raise SystemExit(str(err)) from None
    print(json.dumps({"counts": summary["counts"], "headline": summary["headline"]}, indent=1))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m convomem_arena.replay")
    sub = p.add_subparsers(dest="command", required=True)
    stream = sub.add_parser("stream", help="print a persona's replay stream counts (no text)")
    add_stream_args(stream)
    stream.set_defaults(func=cmd_stream)

    run = sub.add_parser("run", help="replay a persona through a harness into a run directory")
    add_stream_args(run)
    run.add_argument("--harness", required=True, help="built-in name or package.module:Class")
    run.add_argument(
        "--harness-opt",
        action="append",
        metavar="KEY=VALUE",
        help="keyword argument for the harness (repeatable; values stay out of config.json)",
    )
    run.add_argument("--out", default="outputs/replay", help="parent folder of new run dirs")
    run.add_argument("--run-dir", help="exact run directory (needed with --resume)")
    run.add_argument("--resume", action="store_true", help="continue the run in --run-dir")
    run.add_argument("--max-turns", type=int, help="send only the first N turns")
    run.add_argument(
        "--smoke",
        action="store_true",
        help="first N turns (default 3) plus the first evidence turn; recorded in config.json",
    )
    run.add_argument("--timeout", type=float, default=600.0, help="seconds per turn")
    run.add_argument("--retries", type=int, default=2, help="retries after a transport error")
    run.add_argument("--fail-fast", action="store_true", help="stop at the first failed turn")
    vellum = run.add_argument_group("--harness vellum")
    vellum.add_argument("--instance", help="dedicated, freshly hatched Vellum test instance")
    vellum.add_argument("--vellum-source", help="vellum-assistant checkout (cli/, assistant/)")
    vellum.add_argument("--baseline", help=".vbundle restored before the first turn (new runs)")
    vellum.add_argument(
        "--settle-s", type=float, default=60.0, help="max seconds to wait for idle memory per turn"
    )
    vellum.add_argument("--mlflow-url", default="http://127.0.0.1:5055")
    vellum.add_argument("--mlflow-experiment", default="vellum-rsi-eval")
    run.set_defaults(func=cmd_run)

    score = sub.add_parser("rescore", help="recompute every metric from run directories, offline")
    score.add_argument("--run-dir", required=True, help="a run directory or a folder of them")
    score.add_argument("--window", type=int, default=2, help="turns a late call may lag")
    score.add_argument("--coverage", type=float, default=0.6, help="share of a fact's terms")
    score.add_argument("--judge-model", help="judge model for judge metrics, when any exist")
    score.add_argument("--no-judges", action="store_true", help="skip judge metrics (offline)")
    score.add_argument("--cache-dir", help="verdict cache (default: <run-dir>/verdicts)")
    score.set_defaults(func=cmd_rescore)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if getattr(args, "resume", False) and not args.run_dir:
        raise SystemExit("--resume needs --run-dir")
    args.func(args)
