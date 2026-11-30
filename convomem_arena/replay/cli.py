"""Command line for replay. Prints counts and paths, never conversation text."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import sys
import time
from pathlib import Path

from convomem_arena.data import HubSource, LocalSource, Source
from convomem_arena.judge_client import JudgeEndpoint
from convomem_arena.replay.backends import get_backend, list_backends
from convomem_arena.replay.backends.policies import ORACLE_POLICIES, POLICIES, get_policy
from convomem_arena.replay.backends.retrieval import MODES
from convomem_arena.replay.driver import EchoHarness, Harness, replay
from convomem_arena.replay.guards import (
    GuardError,
    assert_allowed_endpoint,
    assert_telemetry_off,
    check_forced_tool_choice,
    force_telemetry_off,
    normalize_host,
)
from convomem_arena.replay.rescore import rescore
from convomem_arena.replay.stream import Stream, load_stream, persona_stem
from convomem_arena.replay.trace import Component, RunConfig, RunDirError, endpoint_host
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
    from convomem_arena.vellum_eval.run import parse_credentials

    if not args.instance or not args.vellum_source:
        raise SystemExit(
            "--harness vellum needs --instance (a dedicated, freshly hatched test instance, "
            "never your everyday assistant) and --vellum-source"
        )
    if args.harness_opt:
        raise SystemExit(
            "--harness vellum takes --instance, --baseline, --settle-s and --credential, "
            "not --harness-opt"
        )
    try:
        credentials = parse_credentials(args.credential)
    except ValueError as err:
        raise SystemExit(str(err)) from None
    instance = VellumInstance(
        args.instance,
        Path(args.vellum_source).expanduser(),
        mlflow_url=args.mlflow_url,
        mlflow_experiment=args.mlflow_experiment,
        credential_files=credentials,
    )
    return VellumHarness(instance, baseline=args.baseline, settle_s=args.settle_s)


MEMORY_FLAGS = {
    "backend": "--backend",
    "backend_opt": "--backend-opt",
    "write_policy": "--write-policy",
    "retrieval": "--retrieval",
    "top_k": "--top-k",
    "char_budget": "--char-budget",
    "chat_base_url": "--chat-base-url",
    "chat_model": "--chat-model",
    "chat_api_key_var": "--chat-api-key-var",
    "allow_host": "--allow-host",
}


def memory_harness(args: argparse.Namespace) -> Harness:
    from convomem_arena.replay.harnesses.memory import EndpointChat, MemoryAugmentedHarness

    if not args.backend:
        raise SystemExit(f"--harness memory needs --backend (known: {', '.join(list_backends())})")
    if args.harness_opt:
        raise SystemExit("--harness memory takes --backend-opt, not --harness-opt")
    if args.chat_api_key_var and args.chat_api_key_var not in os.environ:
        raise SystemExit(f"--chat-api-key-var: {args.chat_api_key_var} is not set")
    force_telemetry_off()
    try:
        backend = get_backend(args.backend, **parse_options(args.backend_opt))
        policy = get_policy(args.write_policy or "every_turn")
        assert_telemetry_off()
        for url in getattr(backend, "endpoints", ()):
            assert_allowed_endpoint(url, args.allow_host or ())
    except (KeyError, TypeError) as err:
        raise SystemExit(str(err.args[0] if err.args else err)) from None
    except GuardError as err:
        raise SystemExit(str(err)) from None
    endpoint = JudgeEndpoint(
        **{
            k: v
            for k, v in {
                "base_url": args.chat_base_url,
                "model": args.chat_model,
                "api_key_var": args.chat_api_key_var,
            }.items()
            if v
        }
    )
    try:
        chat_model = EndpointChat(endpoint, allow_hosts=args.allow_host or ())
    except GuardError as err:
        raise SystemExit(str(err)) from None
    return MemoryAugmentedHarness(
        chat_model,
        backend,
        policy,
        args.retrieval or "topk",
        k=args.top_k if args.top_k is not None else 5,
        char_budget=args.char_budget,
    )


def cmd_run(args: argparse.Namespace) -> None:
    if args.probe_k < 1:
        raise SystemExit("--probe-k must be at least 1")
    stream = stream_from_args(args)
    options = parse_options(args.harness_opt)
    memory_extra: dict = {}
    if args.harness != "memory":
        stray = [flag for dest, flag in MEMORY_FLAGS.items() if getattr(args, dest)]
        if stray:
            raise SystemExit(f"{', '.join(stray)} only apply to --harness memory")
    if args.harness == "vellum":
        harness = vellum_harness(args)
    elif args.harness == "memory":
        harness = memory_harness(args)
        oracle = harness.policy.name in ORACLE_POLICIES
        if oracle:
            print(
                f"warning: --write-policy {harness.policy.name} is an oracle: it writes only on "
                "evidence turns, so its scores are not rankable",
                file=sys.stderr,
            )
        memory_extra = {
            "backend": Component(name=harness.backend.name, version=harness.backend.version),
            "write_policy": harness.policy.name,
            "retrieval_mode": harness.retrieval,
            "model_endpoint_host": endpoint_host(harness.chat_model.endpoint.base_url),
            "api_key_env": harness.chat_model.endpoint.api_key_var,
        }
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
        **memory_extra,
        smoke=args.smoke,
        max_turns=max_turns,
        options={
            "harness": sorted(options),
            **(
                {
                    "backend": sorted(parse_options(args.backend_opt)),
                    "oracle": oracle,
                    "allow_hosts": sorted({normalize_host(h) for h in args.allow_host or ()}),
                    "telemetry": "off",
                }
                if args.harness == "memory"
                else {}
            ),
            "timeout_s": args.timeout,
            "retries": args.retries,
            **({"harness_info": describe()} if describe else {}),
        },
    )
    try:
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
                probes=args.probes,
                probe_k=args.probe_k,
            )
        )
    except ValueError as err:
        raise SystemExit(str(err)) from None
    print(json.dumps(summary.as_dict(), indent=1))
    if summary.errors:
        raise SystemExit(1)


def cmd_check_endpoint(args: argparse.Namespace) -> None:
    try:
        result = check_forced_tool_choice(
            args.base_url, args.model, args.api_key_var, args.allow_host or ()
        )
    except GuardError as err:
        raise SystemExit(str(err)) from None
    print(f"{'pass' if result.ok else 'fail'}: {result.message}")
    if not result.ok:
        raise SystemExit(1)


def cmd_rescore(args: argparse.Namespace) -> None:
    try:
        _, summary = rescore(
            args.run_dir,
            window=args.window,
            min_coverage=args.coverage,
            judges=not args.no_judges and bool(args.judge_model),
            judge_model=args.judge_model,
            cache_dir=args.cache_dir,
            provisional_file=args.provisional_file,
        )
    except (RunDirError, ValueError) as err:
        raise SystemExit(str(err)) from None
    print(json.dumps({"counts": summary["counts"], "headline": summary["headline"]}, indent=1))


def cmd_judge_check(args: argparse.Namespace) -> None:
    from convomem_arena.replay.judging.base import JUDGES
    from convomem_arena.replay.judging.provisional import (
        PROVISIONAL_FILE,
        write_atomic,
        write_provisional,
    )
    from convomem_arena.replay.judging.robustness import check_prompt, load_cases

    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1")
    if not 0 <= args.bar <= 1:
        raise SystemExit("--bar must be between 0 and 1")
    if not JUDGES:
        raise SystemExit("no replay judge prompts are registered, nothing to check")
    endpoint = JudgeEndpoint(
        **{
            k: v
            for k, v in {
                "base_url": args.judge_base_url,
                "model": args.judge_model,
                "api_key_var": args.judge_api_key_var,
            }.items()
            if v
        }
    )
    reports = []
    for judge in JUDGES.values():
        path = args.cases or judge.cases
        if path is None:
            raise SystemExit(f"{judge.prompt_id}: no case file (pass --cases)")
        try:
            cases = load_cases(path, judge.prompt_id)
        except ValueError as err:
            raise SystemExit(str(err)) from None
        reports.append(check_prompt(endpoint, judge, cases, args.repeats, args.bar))
    out = Path(args.out)
    write_provisional(out / PROVISIONAL_FILE, reports, args.judge_model, args.bar)
    doc = {
        "judge_model": args.judge_model,
        "bar": args.bar,
        "repeats": args.repeats,
        "prompts": [r.as_dict() for r in reports],
    }
    write_atomic(out / "report.json", doc)
    print(json.dumps(doc, indent=1))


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
    run.add_argument(
        "--probes",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="after the last turn, ask the memory backend every question and write probes.jsonl "
        "and snapshot.json (default: on when the harness has a backend)",
    )
    run.add_argument("--probe-k", type=int, default=5, help="hits retrieved per probe (default 5)")
    run.add_argument("--fail-fast", action="store_true", help="stop at the first failed turn")
    memory = run.add_argument_group("--harness memory")
    memory.add_argument("--backend", help=f"memory backend (known: {', '.join(list_backends())})")
    memory.add_argument(
        "--backend-opt", action="append", metavar="KEY=VALUE", help="backend option (repeatable)"
    )
    memory.add_argument("--write-policy", choices=sorted(POLICIES), help="default every_turn")
    memory.add_argument("--retrieval", choices=MODES, help="default topk")
    memory.add_argument("--top-k", type=int, help="hits injected per turn with topk (default 5)")
    memory.add_argument("--char-budget", type=int, help="inject_all: newest items up to N chars")
    memory.add_argument("--chat-base-url", help="OpenAI-compatible endpoint (default: Ollama)")
    memory.add_argument("--chat-model", help="chat model name")
    memory.add_argument("--chat-api-key-var", help="name of the environment variable with a key")
    memory.add_argument(
        "--allow-host",
        action="append",
        metavar="HOST",
        help="allow a non-loopback model or embedding host (repeatable; recorded in config.json)",
    )
    vellum = run.add_argument_group("--harness vellum")
    vellum.add_argument("--instance", help="dedicated, freshly hatched Vellum test instance")
    vellum.add_argument("--vellum-source", help="vellum-assistant checkout (cli/, assistant/)")
    vellum.add_argument("--baseline", help=".vbundle restored before the first turn (new runs)")
    vellum.add_argument(
        "--settle-s", type=float, default=60.0, help="max seconds to wait for idle memory per turn"
    )
    vellum.add_argument("--mlflow-url", default="http://127.0.0.1:5055")
    vellum.add_argument("--mlflow-experiment", default="vellum-rsi-eval")
    vellum.add_argument(
        "--credential",
        action="append",
        default=[],
        metavar="SERVICE:FIELD=FILE",
        help="a vault field stored again after every restore (repeatable; file chmod 600)",
    )
    run.set_defaults(func=cmd_run)

    check_ep = sub.add_parser(
        "check-endpoint", help="check that a chat endpoint honours a forced tool_choice"
    )
    check_ep.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    check_ep.add_argument("--model", required=True)
    check_ep.add_argument("--api-key-var", help="env var holding the API key")
    check_ep.add_argument(
        "--allow-host", action="append", metavar="HOST", help="allow a non-loopback host"
    )
    check_ep.set_defaults(func=cmd_check_endpoint)

    score = sub.add_parser("rescore", help="recompute every metric from run directories, offline")
    score.add_argument("--run-dir", required=True, help="a run directory or a folder of them")
    score.add_argument("--window", type=int, default=2, help="turns a late call may lag")
    score.add_argument("--coverage", type=float, default=0.6, help="share of a fact's terms")
    score.add_argument("--judge-model", help="judge model for judge metrics, when any exist")
    score.add_argument("--no-judges", action="store_true", help="skip judge metrics (offline)")
    score.add_argument("--cache-dir", help="verdict cache (default: <run-dir>/verdicts)")
    score.add_argument(
        "--provisional-file",
        help="provisional.json from judge-check (default: <run-dir>/provisional.json if present)",
    )
    score.set_defaults(func=cmd_rescore)

    check = sub.add_parser(
        "judge-check", help="check replay judge prompts for robustness (manual, local endpoint)"
    )
    check.add_argument("--judge-model", required=True)
    check.add_argument(
        "--judge-base-url", help="OpenAI-compatible endpoint (default: local Ollama)"
    )
    check.add_argument("--judge-api-key-var", help="env var holding the API key")
    check.add_argument("--repeats", type=int, default=3, help="judge calls per case and variant")
    check.add_argument("--bar", type=float, default=0.9, help="every rate must reach this")
    check.add_argument("--cases", help="case file (default: the registered judge's own)")
    check.add_argument("--out", default="outputs/replay-judge-check", help="output folder")
    check.set_defaults(func=cmd_judge_check)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if getattr(args, "resume", False) and not args.run_dir:
        raise SystemExit("--resume needs --run-dir")
    args.func(args)
