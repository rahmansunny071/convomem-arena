"""Deterministic memory-call and memory-write metrics, computed from a run's stream and traces.

Every function here is pure: `(stream, records)` in, numbers out. Definitions are in
`docs/guides/replay.md` ("Reading results"). In short, over the replayed turns:

- E: evidence turns (the stream's labels; unreplayable questions are already left out),
  F: every other replayed turn (filler).
- A **call turn** has at least one `write` or `update` memory call that is not `declined`.
- **Strict** matching pairs a call (or write) with an evidence turn only on the same turn;
  **windowed** matching (window `w`) lets it land up to `w` turns later. Matching is one-to-one,
  earliest first, so one late call can't satisfy two evidence turns.
- An evidence turn (or fact) left unmatched where the harness *declined* to save is a choice,
  not a timing miss: it leaves the recall denominator and is counted in `*_declined`.
- A declined turn excuses at most one unmatched target inside its window (one-to-one, earliest
  first), so a decline next to two misses excuses one.
- Ratios with an empty denominator are `None`, never 0.
"""

from __future__ import annotations

from collections.abc import Callable

from convomem_arena.replay.stream import Stream, Turn
from convomem_arena.replay.trace import TurnRecord, WriteEvent
from convomem_arena.text import content_words, coverage, key_terms

WRITE_KINDS = {"write", "update"}
MEMORY_KINDS = {"search", "write", "update", "delete"}
DEFAULT_WINDOW = 2
DEFAULT_COVERAGE = 0.6


def ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def f1(precision: float | None, recall: float | None) -> float | None:
    """F1; 0.0 when either side is 0 (a harness that saves nothing scores 0, not `None`)."""
    if precision == 0 or recall == 0:
        return 0.0
    if precision is None or recall is None:
        return None
    return 2 * precision * recall / (precision + recall)


def is_call_turn(record: TurnRecord) -> bool:
    return any(c.kind in WRITE_KINDS and not c.declined for c in record.memory_calls)


def has_declined(record: TurnRecord) -> bool:
    return any(c.declined for c in record.memory_calls)


def match_one_to_one(
    targets: list[int], candidates: list[int], window: int, fits: Callable[[int, int], bool]
) -> dict[int, int]:
    """A maximum one-to-one matching of targets (positions in the replay order) to candidates
    at or up to `window` turns after them for which `fits(target_i, candidate_j)` holds
    (augmenting paths, targets and candidates tried earliest first).
    Returns {target list index: candidate list index}."""
    order_c = sorted(range(len(candidates)), key=lambda j: candidates[j])
    options = {
        i: [j for j in order_c if targets[i] <= candidates[j] <= targets[i] + window and fits(i, j)]
        for i in range(len(targets))
    }
    owner: dict[int, int] = {}  # candidate -> target

    def augment(i: int, seen: set[int]) -> bool:
        for j in options[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or augment(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in sorted(range(len(targets)), key=lambda i: targets[i]):
        augment(i, set())
    return {i: j for j, i in owner.items()}


def excused(targets: list[int], declined_at: list[int], window: int) -> set[int]:
    """Indices of the unmatched targets a declined turn excuses: one declined turn per target,
    inside the target's window, earliest first."""
    return set(match_one_to_one(targets, declined_at, window, lambda i, j: True))


def fact_terms(turn: Turn, stream: Stream, question_id: str) -> list[str]:
    """The words a stored memory must cover to hold this evidence turn's fact: the answer's key
    terms that the turn states, or, when it states none of them (an earlier value of a changing
    fact), the turn's own content words."""
    question = next(q for q in stream.questions if q.id == question_id)
    said = set(content_words(turn.text))
    terms = [t for t in key_terms(question.answer, question.question) if t in said]
    return terms or content_words(turn.text)


def persona_metrics(
    stream: Stream,
    records: list[TurnRecord],
    window: int = DEFAULT_WINDOW,
    min_coverage: float = DEFAULT_COVERAGE,
) -> dict:
    """Metrics of one persona's run, plus a per-turn match table for debugging."""
    by_id = {r.turn_id: r for r in records}
    stream_ids = {t.id for t in stream.turns}
    turns = [t for t in stream.turns if t.id in by_id]  # replayed, in stream order
    recs = [by_id[t.id] for t in turns]
    evidence = [i for i, t in enumerate(turns) if t.is_evidence]
    filler = [i for i, t in enumerate(turns) if not t.is_evidence]
    calls = [i for i, r in enumerate(recs) if is_call_turn(r)]
    declined_at = [i for i, r in enumerate(recs) if has_declined(r)]

    # facts: one per (evidence turn, labelled question)
    facts = [(i, q) for i in evidence for q in turns[i].evidence_for]
    terms = [fact_terms(turns[i], stream, q) for i, q in facts]
    writes: list[tuple[int, WriteEvent]] = [
        (i, w) for i, r in enumerate(recs) for w in r.writes if w.op != "delete"
    ]

    out: dict = {
        "window": window,
        "min_coverage": min_coverage,
        "turns_in_stream": len(stream.turns),
        "turns_replayed": len(turns),
        "evidence_turns": len(evidence),
        "filler_turns": len(filler),
        "call_turns": len(calls),
        "facts": len(facts),
        "writes": len(writes),
        "records_unknown_turns": sum(r.turn_id not in stream_ids for r in records),
        "suspended_turns": sum(r.status == "suspended" for r in recs),
        "error_turns": sum(r.status == "error" for r in recs),
        "declined_saves": sum(c.declined for r in recs for c in r.memory_calls),
        "labels_excluded_unreplayable": len(stream.unreplayable_evidence),
        "labels_unmatched_evidence": sum(stream.unmatched_evidence.values()),
    }
    table = {
        t.id: {
            "position": t.position,
            "evidence": t.is_evidence,
            "call": is_call_turn(recs[i]),
            "status": recs[i].status,
        }
        for i, t in enumerate(turns)
    }

    for suffix, w in (("strict", 0), (f"w{window}", window)):
        # calls
        pairs = match_one_to_one(evidence, calls, w, lambda i, j: True)
        unmatched = [evidence[i] for i in range(len(evidence)) if i not in pairs]
        excused_at = excused(unmatched, declined_at, w)
        declined = [e for k, e in enumerate(unmatched) if k in excused_at]
        precision = ratio(len(pairs), len(calls))
        recall = ratio(len(pairs), len(evidence) - len(declined))
        out[f"call_precision_{suffix}"] = precision
        out[f"call_recall_{suffix}"] = recall
        out[f"call_f1_{suffix}"] = f1(precision, recall)
        out[f"call_declined_{suffix}"] = len(declined)
        out[f"call_matched_{suffix}"] = len(pairs)
        for i, j in pairs.items():
            table[turns[evidence[i]].id][f"call_match_{suffix}"] = turns[calls[j]].id

        # writes
        fact_pos = [i for i, _ in facts]
        write_pos = [i for i, _ in writes]
        wpairs = match_one_to_one(
            fact_pos,
            write_pos,
            w,
            lambda i, j: coverage(terms[i], writes[j][1].text) >= min_coverage,
        )
        missed = [k for k in range(len(facts)) if k not in wpairs]
        excused_at = excused([fact_pos[k] for k in missed], declined_at, w)
        wdeclined = [k for n, k in enumerate(missed) if n in excused_at]
        precision = ratio(len(wpairs), len(writes))
        recall = ratio(len(wpairs), len(facts) - len(wdeclined))
        out[f"write_precision_{suffix}"] = precision
        out[f"write_recall_{suffix}"] = recall
        out[f"write_f1_{suffix}"] = f1(precision, recall)
        out[f"write_declined_{suffix}"] = len(wdeclined)
        out[f"write_matched_{suffix}"] = len(wpairs)
        for k, j in wpairs.items():
            row = table[turns[fact_pos[k]].id].setdefault(f"write_match_{suffix}", {})
            row[facts[k][1]] = turns[write_pos[j]].id

    false_calls = sum(is_call_turn(recs[i]) for i in filler)
    over_calls = sum(
        any(c.kind in MEMORY_KINDS and not c.declined for c in recs[i].memory_calls) for i in filler
    )
    out["false_call_turns"] = false_calls
    out["false_call_rate"] = ratio(false_calls, len(filler))
    out["over_call_turns"] = over_calls
    out["over_call_rate"] = ratio(over_calls, len(filler))
    return {"persona_file": stream.params.persona_file, "metrics": out, "turns": table}
