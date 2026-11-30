"""Offline tests for the deterministic replay metrics, on hand-built streams and traces."""

from __future__ import annotations

from convomem_arena.replay.metrics import persona_metrics
from convomem_arena.replay.stream import Stream, StreamParams, Turn, stream_hash
from convomem_arena.replay.trace import MemoryCall, TextRef, TurnRecord, WriteEvent
from convomem_arena.vellum_eval.plan import PlannedQuestion

PERSONA = "p.json"


ANSWERS = {"q1": "Your shop is Aether Pets.", "q2": "You live in Denver."}


def make_stream(texts: list[str], evidence: dict[int, str], unreplayable=None) -> Stream:
    """`evidence` maps a turn position to the question id it is evidence for."""
    turns = [
        Turn(
            id=f"p/c/{i}",
            persona_file=PERSONA,
            conversation_id="c",
            message_index=i,
            position=i,
            text=text,
            is_evidence=i in evidence,
            evidence_for=[evidence[i]] if i in evidence else [],
            evidence_roles={evidence[i]: 0} if i in evidence else {},
        )
        for i, text in enumerate(texts)
    ]
    questions = [
        PlannedQuestion(
            id=q,
            category="user_facts",
            evidence_count=1,
            question="What is it?",
            answer=ANSWERS.get(q, texts[i]),
            evidence_messages=[texts[i]],
            evidence_conversation_ids=["c"],
        )
        for i, q in evidence.items()
    ]
    return Stream(
        params=StreamParams(persona_file=PERSONA),
        dataset_revision="local",
        turns=turns,
        questions=questions,
        unreplayable_evidence=unreplayable or {},
        stream_hash=stream_hash(turns),
    )


def rec(stream: Stream, i: int, *calls: MemoryCall, writes=(), status="completed") -> TurnRecord:
    t = stream.turns[i]
    return TurnRecord(
        turn_id=t.id,
        position=t.position,
        user_text_ref=TextRef.of(t),
        status=status,
        memory_calls=list(calls),
        writes=list(writes),
    )


def write(text: str = "") -> MemoryCall:
    return MemoryCall(kind="write", tool="remember", query_or_content=text)


TEXTS = [
    "Hi there.",
    "My shop is called Aether Pets.",
    "Nice weather.",
    "How are you?",
    "Anything new?",
    "I live in Denver now.",
    "Bye.",
]
EVIDENCE = {1: "q1", 5: "q2"}


def records_with(stream, at: dict[int, list], writes: dict[int, list] | None = None):
    writes = writes or {}
    return [rec(stream, i, *at.get(i, []), writes=writes.get(i, [])) for i in range(len(TEXTS))]


def test_perfect_run():
    s = make_stream(TEXTS, EVIDENCE)
    recs = records_with(
        s,
        {1: [write()], 5: [write()]},
        {1: [WriteEvent(text="Shop: Aether Pets")], 5: [WriteEvent(text="User: live in Denver")]},
    )
    m = persona_metrics(s, recs)["metrics"]
    for key in ("call", "write"):
        for suffix in ("strict", "w2"):
            assert m[f"{key}_precision_{suffix}"] == 1.0
            assert m[f"{key}_recall_{suffix}"] == 1.0
            assert m[f"{key}_f1_{suffix}"] == 1.0
    assert m["false_call_rate"] == 0.0 and m["window"] == 2 and m["min_coverage"] == 0.6


def test_empty_run_gives_null_not_zero():
    s = make_stream(TEXTS, EVIDENCE)
    m = persona_metrics(s, records_with(s, {}))["metrics"]
    assert m["call_precision_strict"] is None  # no calls
    assert m["call_recall_strict"] == 0.0  # evidence, none matched
    assert m["call_f1_strict"] == 0.0  # recall 0: saving nothing scores 0, not null
    assert m["write_precision_w2"] is None
    no_evidence = make_stream(TEXTS, {})
    m = persona_metrics(no_evidence, records_with(no_evidence, {}))["metrics"]
    assert m["call_recall_strict"] is None and m["write_recall_strict"] is None


def test_late_by_one_is_a_strict_miss_and_a_window_hit():
    s = make_stream(TEXTS, EVIDENCE)
    recs = records_with(s, {2: [write()]}, {2: [WriteEvent(text="Aether Pets shop")]})
    m = persona_metrics(s, recs)["metrics"]
    assert m["call_recall_strict"] == 0.0 and m["call_precision_strict"] == 0.0
    assert m["call_recall_w2"] == 0.5 and m["call_precision_w2"] == 1.0
    assert m["write_recall_strict"] == 0.0 and m["write_recall_w2"] == 0.5
    # a strict miss sits on a filler turn, so it is also a false call
    assert m["false_call_turns"] == 1


def test_late_by_three_needs_window_three():
    s = make_stream(TEXTS, EVIDENCE)
    recs = records_with(s, {4: [write()]})
    assert persona_metrics(s, recs, window=2)["metrics"]["call_recall_w2"] == 0.0
    m = persona_metrics(s, recs, window=3)["metrics"]
    assert m["call_recall_w3"] == 0.5 and m["window"] == 3
    assert "call_recall_w2" not in m


def test_one_late_call_cannot_satisfy_two_evidence_turns():
    texts = ["Shop is Aether Pets.", "Dog is Rex.", "ok", "ok"]
    s = make_stream(texts, {0: "q1", 1: "q2"})
    recs = [rec(s, 0), rec(s, 1), rec(s, 2, write()), rec(s, 3)]
    m = persona_metrics(s, recs)["metrics"]
    assert m["call_matched_w2"] == 1
    assert m["call_recall_w2"] == 0.5 and m["call_precision_w2"] == 1.0


def test_declined_save_is_not_a_timing_miss():
    s = make_stream(TEXTS, EVIDENCE)
    declined = MemoryCall(kind="write", tool="remember", declined=True)
    recs = records_with(s, {1: [write()], 5: [declined]}, {1: [WriteEvent(text="Aether Pets")]})
    m = persona_metrics(s, recs)["metrics"]
    assert m["declined_saves"] == 1
    assert m["call_declined_strict"] == 1
    assert m["call_recall_strict"] == 1.0  # the declined turn left the denominator
    assert m["call_precision_strict"] == 1.0  # a declined call is not a call turn
    assert m["write_declined_strict"] == 1 and m["write_recall_strict"] == 1.0


def test_suspended_evidence_turn_still_counts_its_calls():
    s = make_stream(TEXTS, EVIDENCE)
    recs = records_with(s, {})
    recs[1] = rec(s, 1, write(), status="suspended")
    m = persona_metrics(s, recs)["metrics"]
    assert m["suspended_turns"] == 1
    assert m["call_matched_strict"] == 1


def test_false_and_over_calls_on_filler():
    s = make_stream(TEXTS, EVIDENCE)
    search = MemoryCall(kind="search", tool="recall")
    other = MemoryCall(kind="other", tool="web_search")
    declined = MemoryCall(kind="write", tool="remember", declined=True)
    recs = records_with(s, {0: [write()], 2: [search], 3: [search, write()], 4: [other, declined]})
    m = persona_metrics(s, recs)["metrics"]
    assert m["filler_turns"] == 5
    assert m["false_call_turns"] == 2 and m["false_call_rate"] == 2 / 5
    assert m["over_call_turns"] == 3 and m["over_call_rate"] == 3 / 5


def test_a_write_must_cover_the_fact():
    s = make_stream(TEXTS, EVIDENCE)
    recs = records_with(s, {1: [write()]}, {1: [WriteEvent(text="User has a shop")]})
    m = persona_metrics(s, recs)["metrics"]
    assert m["write_recall_strict"] == 0.0 and m["write_precision_strict"] == 0.0
    loose = persona_metrics(s, recs, min_coverage=0.2)["metrics"]
    assert loose["write_matched_strict"] == 1 and loose["min_coverage"] == 0.2


def test_deletes_are_not_writes():
    s = make_stream(TEXTS, EVIDENCE)
    recs = records_with(s, {1: [write()]}, {1: [WriteEvent(op="delete", text="Aether Pets")]})
    assert persona_metrics(s, recs)["metrics"]["writes"] == 0


def test_unreplayable_labels_are_counted():
    s = make_stream(TEXTS, EVIDENCE, unreplayable={"q9": 1})
    m = persona_metrics(s, records_with(s, {}))["metrics"]
    assert m["labels_excluded_unreplayable"] == 1


def test_only_replayed_turns_count():
    s = make_stream(TEXTS, EVIDENCE)
    recs = [rec(s, i, *([write()] if i == 1 else [])) for i in range(3)]  # a smoke run
    m = persona_metrics(s, recs)["metrics"]
    assert m["turns_replayed"] == 3 and m["turns_in_stream"] == 7
    assert m["evidence_turns"] == 1 and m["call_recall_strict"] == 1.0


def test_match_table_says_which_call_matched():
    s = make_stream(TEXTS, EVIDENCE)
    result = persona_metrics(s, records_with(s, {2: [write()]}))
    row = result["turns"]["p/c/1"]
    assert row["evidence"] and "call_match_strict" not in row
    assert row["call_match_w2"] == "p/c/2"


def test_write_matching_is_maximum_not_greedy():
    from convomem_arena.replay.metrics import match_one_to_one

    # fact A at 0 and B at 1; W1 at 1 covers both, W2 at 2 covers only A
    covers = {(0, 0): True, (1, 0): True, (0, 1): True, (1, 1): False}
    pairs = match_one_to_one([0, 1], [1, 2], 2, lambda i, j: covers[(i, j)])
    assert pairs == {0: 1, 1: 0}


def test_two_facts_one_late_consolidated_write_and_one_later():
    texts = ["My shop is Aether Pets.", "I live in Denver now.", "ok", "ok"]
    s = make_stream(texts, {0: "q1", 1: "q2"})
    recs = [
        rec(s, 0),
        rec(s, 1, write(), writes=[WriteEvent(text="Aether Pets shop; live in Denver")]),
        rec(s, 2, write(), writes=[WriteEvent(text="shop Aether Pets")]),
        rec(s, 3),
    ]
    m = persona_metrics(s, recs)["metrics"]
    assert m["write_matched_w2"] == 2 and m["write_recall_w2"] == 1.0


def declined_call() -> MemoryCall:
    return MemoryCall(kind="write", tool="remember", declined=True)


def test_windowed_decline_excuses_a_miss_strict_does_not():
    s = make_stream(TEXTS, EVIDENCE)
    recs = records_with(s, {1: [write()], 6: [declined_call()]})
    m = persona_metrics(s, recs)["metrics"]
    assert m["call_declined_strict"] == 0 and m["call_recall_strict"] == 0.5
    assert m["call_declined_w2"] == 1 and m["call_recall_w2"] == 1.0


def test_one_decline_excuses_one_miss_not_two():
    s = make_stream(
        ["a", "My shop is Aether Pets.", "I live in Denver now.", "ok", "ok"], {1: "q1", 2: "q2"}
    )
    recs = [rec(s, i, *([declined_call()] if i == 3 else [])) for i in range(5)]
    m = persona_metrics(s, recs)["metrics"]
    assert m["call_declined_w2"] == 1 and m["call_recall_w2"] == 0.0
    assert m["write_declined_w2"] == 1


def test_a_decline_outside_every_window_excuses_nothing():
    s = make_stream(TEXTS, EVIDENCE)
    recs = records_with(s, {4: [declined_call()]})
    m = persona_metrics(s, recs)["metrics"]
    assert m["call_declined_w2"] == 0 and m["write_declined_w2"] == 0  # windows are [1, 3], [5, 7]


def test_fallback_terms_are_the_turns_own_words():
    texts = ["I moved to Boston last spring.", "ok", "ok"]
    s = make_stream(texts, {0: "q2"})  # answer "You live in Denver." is not stated by the turn
    recs = [
        rec(s, 0, write(), writes=[WriteEvent(text="moved to Boston last spring")]),
        rec(s, 1),
        rec(s, 2),
    ]
    assert persona_metrics(s, recs)["metrics"]["write_recall_strict"] == 1.0
    recs[0] = rec(s, 0, write(), writes=[WriteEvent(text="Denver")])
    assert persona_metrics(s, recs)["metrics"]["write_recall_strict"] == 0.0


def test_records_outside_the_stream_are_counted():
    s = make_stream(TEXTS, EVIDENCE)
    recs = records_with(s, {})
    assert persona_metrics(s, recs)["metrics"]["records_unknown_turns"] == 0
    stray = recs[0].model_copy(update={"turn_id": "other/c/0"})
    m = persona_metrics(s, [*recs, stray])["metrics"]
    assert m["records_unknown_turns"] == 1 and m["turns_replayed"] == len(TEXTS)
