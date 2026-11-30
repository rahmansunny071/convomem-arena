"""Retrieval-side replay metrics: injection recall, question-probe recall, injection size.

Pure functions of a run's stream, traces and (for probes) `probes.jsonl` / `snapshot.json`.
Definitions are in `docs/guides/replay.md` ("Reading results").

- **Injection recall** is approximate: only an evidence turn *k > 0* of a question is checked,
  against each earlier evidence turn of the same question (its "needed" fact). The injected text
  is rebuilt from the item ids of the turn's `Injection`, using the text the store was sent
  before that turn (`WriteEvent`s), then `snapshot.json`.
- **Probe recall** counts only the fact categories (gold answer strings). `preferences` and
  `implicit_connections` are rubric-scored and skipped; `abstention` is never recall.
- **Injection size** is characters and items per replayed turn that recorded an injection.
- Ratios with an empty denominator are `None`.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from convomem_arena.exact_match import FACT_CATEGORIES
from convomem_arena.replay.metrics import fact_terms, ratio
from convomem_arena.replay.stream import Stream
from convomem_arena.replay.trace import RunDir, TurnRecord
from convomem_arena.text import coverage, key_terms

if TYPE_CHECKING:
    from convomem_arena.replay.rescore import RescoreContext

RUBRIC_CATEGORIES = ("preferences", "implicit_connections")


def p95(values: list[int]) -> float | None:
    """Nearest-rank 95th percentile."""
    if not values:
        return None
    ordered = sorted(values)
    return float(ordered[math.ceil(0.95 * len(ordered)) - 1])


def injection_metrics(stream: Stream, records: list[TurnRecord], ctx: RescoreContext) -> dict:
    by_id = {r.turn_id: r for r in records}
    turns = [t for t in stream.turns if t.id in by_id]
    snapshot = RunDir(ctx.run_dir).snapshot() if ctx.run_dir else None
    stored: dict[str, str] = {}  # item id -> text, as the store held it before the turn
    needed: list[tuple[int, str, int]] = []  # (turn index, question id, earlier turn index)
    for i, t in enumerate(turns):
        for q, role in t.evidence_roles.items():
            for j, u in enumerate(turns[:i]):
                if u.evidence_roles.get(q, role) < role:
                    needed.append((i, q, j))
    injected: dict[int, str] = {}
    unresolved = 0
    chars: list[int] = []
    items: list[int] = []
    for i, t in enumerate(turns):
        rec = by_id[t.id]
        if rec.injections:
            parts = []
            for inj in rec.injections:
                for item_id in inj.item_ids:
                    text = stored.get(item_id, (snapshot or {}).get(item_id))
                    if text is None:
                        unresolved += 1
                    else:
                        parts.append(text)
            injected[i] = "\n".join(parts)
            chars.append(sum(inj.chars for inj in rec.injections))
            items.append(sum(len(inj.item_ids) for inj in rec.injections))
        for w in rec.writes:
            if w.op == "delete":
                stored.pop(w.item_id or "", None)
            elif w.item_id:
                stored[w.item_id] = w.text

    hits = 0
    table: dict[str, dict] = {}
    n_needed = 0
    for i, q, j in needed:
        if i not in injected:
            continue
        n_needed += 1
        terms = fact_terms(turns[j], stream, q)
        hit = coverage(terms, injected[i]) >= ctx.min_coverage
        hits += hit
        table.setdefault(turns[i].id, {}).setdefault("injection_needed", {})[
            f"{q}:{turns[j].id}"
        ] = hit
    out = {
        "injection_recall": ratio(hits, n_needed),
        "injection_needed": n_needed,
        "injection_hit": hits,
        "injection_unresolved_items": unresolved,
        "injection_turns": len(chars),
        "injection_chars_total": sum(chars),
        "injection_size_mean": sum(chars) / len(chars) if chars else None,
        "injection_size_p95": p95(chars),
        "injection_size_max": float(max(chars)) if chars else None,
        "injection_items_mean": sum(items) / len(items) if items else None,
    }
    return {"metrics": out, "turns": table}


def probe_metrics(stream: Stream, records: list[TurnRecord], ctx: RescoreContext) -> dict:
    run = RunDir(ctx.run_dir) if ctx.run_dir else None
    rows = run.probes() if run else None
    snapshot = run.snapshot() if run else None
    categories = list(FACT_CATEGORIES)
    out: dict = {
        "probe_recall_facts": None,
        "probe_hit_facts": 0,
        "probe_n_facts": 0,
        "probe_skipped_rubric": 0,
        "probe_abstention_questions": 0,
        "probe_errors": 0,
        "probe_unscorable": 0,
        "probe_unreplayed": 0,
        **{f"probe_recall_{c}": None for c in categories},
    }
    if rows is None or snapshot is None:
        return {"metrics": out}
    replayed = {r.turn_id for r in records}
    needed_turns: dict[str, list[str]] = {}
    for t in stream.turns:
        for q in t.evidence_for:
            needed_turns.setdefault(q, []).append(t.id)
    questions = {q.id: q for q in stream.questions}
    count = {c: [0, 0] for c in categories}  # category -> [hits, scored]
    for row in rows:
        q = questions.get(row.question_id)
        if q is None:
            continue
        if q.category in RUBRIC_CATEGORIES:
            out["probe_skipped_rubric"] += 1
        elif q.category == "abstention":
            out["probe_abstention_questions"] += 1
        elif q.category not in count:
            continue
        elif any(tid not in replayed for tid in needed_turns.get(q.id, [])):
            out["probe_unreplayed"] += 1
        elif row.error:
            out["probe_errors"] += 1
        else:
            terms = key_terms(q.answer, q.question)
            if not terms:
                out["probe_unscorable"] += 1
                continue
            text = "\n".join(snapshot.get(i, "") for i in row.hit_ids)
            count[q.category][0] += coverage(terms, text) >= ctx.min_coverage
            count[q.category][1] += 1
    for c, (hit, n) in count.items():
        out[f"probe_recall_{c}"] = ratio(hit, n)
    out["probe_hit_facts"] = sum(h for h, _ in count.values())
    out["probe_n_facts"] = sum(n for _, n in count.values())
    out["probe_recall_facts"] = ratio(out["probe_hit_facts"], out["probe_n_facts"])
    return {"metrics": out}


def _sum(rows: list[dict], key: str) -> int:
    return sum(r.get(key) or 0 for r in rows)


def pool_injection(rows: list[dict], ctx: RescoreContext) -> dict:
    return {
        "injection_recall": ratio(_sum(rows, "injection_hit"), _sum(rows, "injection_needed")),
        "injection_size_mean": ratio(
            _sum(rows, "injection_chars_total"), _sum(rows, "injection_turns")
        ),
    }


def pool_probes(rows: list[dict], ctx: RescoreContext) -> dict:
    return {"probe_recall_facts": ratio(_sum(rows, "probe_hit_facts"), _sum(rows, "probe_n_facts"))}
