"""Recompute every replay metric from run directories, offline.

    python -m convomem_arena.replay rescore --run-dir DIR [--window 2] [--coverage 0.6]

`DIR` is one run directory, or a folder of run directories (one per persona) from the same
harness and configuration. Writes `metrics.json` (per persona, with per-turn match tables) and
`summary.json` (macro and pooled aggregates, no text) into `DIR`. Never calls the harness and
never changes `traces.jsonl`; with no judge metrics (or `--no-judges`) it makes no network calls
and the same inputs give byte-identical `metrics.json`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from convomem_arena.replay.backends.policies import ORACLE_POLICIES
from convomem_arena.replay.cache import VerdictCache
from convomem_arena.replay.judging.provisional import PROVISIONAL_FILE, provisional_prompts
from convomem_arena.replay.metrics import (
    DEFAULT_COVERAGE,
    DEFAULT_WINDOW,
    f1,
    persona_metrics,
    ratio,
)
from convomem_arena.replay.retrieval_metrics import (
    injection_metrics,
    pool_injection,
    pool_probes,
    probe_metrics,
)
from convomem_arena.replay.stream import Stream
from convomem_arena.replay.trace import CONFIG, RunConfig, RunDir, RunDirError, TurnRecord
from convomem_arena.vellum_eval.run import arena_version

SUMMARY_SCHEMA = 1
METRICS_FILE = "metrics.json"
SUMMARY_FILE = "summary.json"


@dataclass
class RescoreContext:
    window: int = DEFAULT_WINDOW
    min_coverage: float = DEFAULT_COVERAGE
    judge_model: str | None = None
    cache: VerdictCache | None = None
    run_dir: Path | None = None  # the run being scored (set per persona)


MetricFn = Callable[[Stream, list[TurnRecord], RescoreContext], dict]
PoolFn = Callable[[list[dict], RescoreContext], dict]


@dataclass
class RegisteredMetric:
    name: str
    fn: MetricFn  # -> {"metrics": {...}, optional "turns": {...}}
    pool: PoolFn | None = None  # pooled figures from the per-persona metric dicts
    needs_judge: bool = False
    provisional: bool = False
    headline: list[str] = field(default_factory=list)  # keys; "{w}" is the window
    judge_prompts: list[str] = field(default_factory=list)  # judge prompt ids; implies needs_judge


REGISTRY: dict[str, RegisteredMetric] = {}


def register_metric(
    name: str,
    fn: MetricFn,
    *,
    pool: PoolFn | None = None,
    needs_judge: bool = False,
    provisional: bool = False,
    headline: list[str] | None = None,
    judge_prompts: list[str] | None = None,
) -> None:
    REGISTRY[name] = RegisteredMetric(
        name,
        fn,
        pool,
        needs_judge or bool(judge_prompts),
        provisional,
        headline or [],
        judge_prompts or [],
    )


def _memory(stream: Stream, records: list[TurnRecord], ctx: RescoreContext) -> dict:
    return persona_metrics(stream, records, ctx.window, ctx.min_coverage)


def _sum(rows: list[dict], key: str) -> int:
    return sum(r.get(key) or 0 for r in rows)


def _pool_memory(rows: list[dict], ctx: RescoreContext) -> dict:
    """Pooled: sums of numerators over sums of denominators across personas."""
    out: dict = {}
    for suffix in ("strict", f"w{ctx.window}"):
        for kind, total, units in (
            ("call", "call_turns", "evidence_turns"),
            ("write", "writes", "facts"),
        ):
            matched = _sum(rows, f"{kind}_matched_{suffix}")
            precision = ratio(matched, _sum(rows, total))
            recall = ratio(matched, _sum(rows, units) - _sum(rows, f"{kind}_declined_{suffix}"))
            out[f"{kind}_precision_{suffix}"] = precision
            out[f"{kind}_recall_{suffix}"] = recall
            out[f"{kind}_f1_{suffix}"] = f1(precision, recall)
    out["false_call_rate"] = ratio(_sum(rows, "false_call_turns"), _sum(rows, "filler_turns"))
    out["over_call_rate"] = ratio(_sum(rows, "over_call_turns"), _sum(rows, "filler_turns"))
    return out


register_metric(
    "memory",
    _memory,
    pool=_pool_memory,
    headline=[
        "call_f1_strict",
        "call_f1_w{w}",
        "write_f1_strict",
        "write_f1_w{w}",
        "false_call_rate",
    ],
)


register_metric(
    "injection",
    injection_metrics,
    pool=pool_injection,
    headline=["injection_recall", "injection_size_mean"],
)
register_metric("probes", probe_metrics, pool=pool_probes, headline=["probe_recall_facts"])


def find_runs(path: str | Path) -> list[RunDir]:
    """`path` itself when it holds a run, else every sub-folder that does (sorted)."""
    root = Path(path)
    if (root / CONFIG).exists():
        return [RunDir(root)]
    folders = sorted(p for p in root.iterdir() if (p / CONFIG).exists()) if root.is_dir() else []
    runs = [RunDir(p) for p in folders]
    if not runs:
        raise RunDirError(f"no run directory in {root}")
    return runs


def load_run(run: RunDir) -> tuple[RunConfig, Stream, list[TurnRecord]]:
    config = run.config()
    stream = run.stream()
    run.check_stream(stream)
    return config, stream, list(run.records())


PARAMETERS = {"window", "min_coverage"}


def macro(rows: list[dict]) -> tuple[dict, dict]:
    """Mean over personas of every ratio (a float or `None` in every persona; integer counts
    are left out). Personas with `None` are skipped and counted per key."""
    keys = sorted({k for r in rows for k in r} - PARAMETERS)
    means, skipped = {}, {}
    for k in keys:
        values = [r.get(k) for r in rows]
        if not all(v is None or isinstance(v, float) for v in values):
            continue
        present = [v for v in values if v is not None]
        means[k] = sum(present) / len(present) if present else None
        if len(present) < len(rows):
            skipped[k] = len(rows) - len(present)
    return means, skipped


def _check_owner(path: Path, run_ids: list[str]) -> None:
    """Refuse to overwrite a result file that was written for other runs."""
    if not path.exists():
        return
    previous = json.loads(path.read_text("utf-8")).get("run_ids")
    if previous != run_ids:
        raise RunDirError(f"{path} belongs to other runs: {previous}; delete it to start over")


_SHARED = ("harness", "backend", "write_policy", "retrieval_mode")


def rescore(
    path: str | Path,
    window: int = DEFAULT_WINDOW,
    min_coverage: float = DEFAULT_COVERAGE,
    *,
    judges: bool = False,
    judge_model: str | None = None,
    cache_dir: str | Path | None = None,
    provisional_file: str | Path | None = None,
) -> tuple[dict, dict]:
    """Recompute the metrics of the run(s) under `path`; write and return
    (`metrics.json`, `summary.json`)."""
    if window < 0:
        raise ValueError(f"window must be 0 or more, not {window}")
    root = Path(path)
    runs = find_runs(root)
    loaded = [load_run(r) for r in runs]
    configs = [c for c, _, _ in loaded]
    first = configs[0].model_dump()
    for c in configs[1:]:
        differ = [k for k in _SHARED if c.model_dump()[k] != first[k]]
        if differ:
            raise RunDirError(f"runs under {root} differ in {', '.join(differ)}")

    run_ids = sorted(c.run_id for c in configs)
    metrics_path = root / METRICS_FILE
    _check_owner(metrics_path, run_ids)
    _check_owner(root / SUMMARY_FILE, run_ids)

    ctx = RescoreContext(
        window=window,
        min_coverage=min_coverage,
        judge_model=judge_model if judges else None,
        cache=VerdictCache(cache_dir or root / "verdicts") if judges else None,
    )
    active = [m for m in REGISTRY.values() if judges or not m.needs_judge]
    failing_prompts: set[str] = set()
    prov_path = Path(provisional_file) if provisional_file else root / PROVISIONAL_FILE
    if judges and (provisional_file or prov_path.exists()):
        failing_prompts = provisional_prompts(prov_path, judge_model)

    personas = []
    for run, (config, stream, records) in zip(runs, loaded):
        ctx.run_dir = run.path
        entry: dict = {"run_id": config.run_id, "persona_file": stream.params.persona_file}
        merged: dict = {}
        turns: dict = {}
        for metric in active:
            result = metric.fn(stream, records, ctx)
            merged.update(result.get("metrics", {}))
            for tid, row in result.get("turns", {}).items():
                turns.setdefault(tid, {}).update(row)
        entry["metrics"] = merged
        entry["turns"] = turns
        personas.append(entry)

    rows = [p["metrics"] for p in personas]
    macro_values, macro_skipped = macro(rows)
    pooled: dict = {}
    for metric in active:
        if metric.pool:
            pooled.update(metric.pool(rows, ctx))
    headline = {}
    for metric in active:
        for key in metric.headline:
            key = key.format(w=window)
            headline[key] = {"value": macro_values.get(key), "aggregate": "macro"}

    metrics_doc = {
        "schema": SUMMARY_SCHEMA,
        "run_ids": run_ids,
        "window": window,
        "min_coverage": min_coverage,
        "personas": personas,
    }
    policy = configs[0].write_policy
    summary = {
        "schema": SUMMARY_SCHEMA,
        "run_ids": run_ids,
        "harness": first["harness"],
        "backend": first["backend"],
        "write_policy": policy,
        "oracle": policy in ORACLE_POLICIES,
        "retrieval_mode": first["retrieval_mode"],
        "smoke": any(c.smoke for c in configs),
        "window": window,
        "min_coverage": min_coverage,
        "judge_models": [ctx.judge_model] if ctx.judge_model else [],
        "counts": {
            "personas": len(personas),
            "turns": sum(r["turns_replayed"] for r in rows),
            "evidence_turns": sum(r["evidence_turns"] for r in rows),
            "suspended_turns": sum(r["suspended_turns"] for r in rows),
            "error_turns": sum(r["error_turns"] for r in rows),
        },
        "headline": headline,
        "macro": macro_values,
        "macro_skipped_personas": macro_skipped,
        "pooled": pooled,
        "provisional": sorted(
            m.name for m in active if m.provisional or failing_prompts.intersection(m.judge_prompts)
        ),
        "convomem_arena_version": arena_version(),
    }
    metrics_path.write_text(json.dumps(metrics_doc, indent=1, sort_keys=True) + "\n", "utf-8")
    (root / SUMMARY_FILE).write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", "utf-8")
    return metrics_doc, summary
