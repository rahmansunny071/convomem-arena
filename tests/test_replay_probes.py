"""Offline tests for injection recall, probe recall and injection size."""

from __future__ import annotations

import json

import pytest
from test_replay_backends import FakeChat, no_sleep, run_memory
from test_replay_stream import FIXTURE, PERSONA, FakeSource

from convomem_arena.replay import cli
from convomem_arena.replay.backends import get_backend
from convomem_arena.replay.backends.base import MemoryHit, MemoryItem
from convomem_arena.replay.driver import EchoHarness, replay
from convomem_arena.replay.probes import write_probes
from convomem_arena.replay.rescore import RescoreContext, rescore
from convomem_arena.replay.retrieval_metrics import injection_metrics, p95, probe_metrics
from convomem_arena.replay.stream import Stream, StreamParams, Turn, load_stream, stream_hash
from convomem_arena.replay.trace import (
    Component,
    Injection,
    RunConfig,
    RunDir,
    TextRef,
    TurnRecord,
    WriteEvent,
)
from convomem_arena.vellum_eval.plan import PlannedQuestion

TEXTS = ["Hello.", "I live in Denver.", "Nice day.", "I moved to Austin.", "Bye."]


def make_stream(questions: list[tuple[str, str, str, str]] | None = None) -> Stream:
    """Turn 1 and 3 are the two statements of a changing fact (roles 0 and 1)."""
    roles = {1: 0, 3: 1}
    turns = [
        Turn(
            id=f"p/c/{i}",
            persona_file=PERSONA,
            conversation_id="c",
            message_index=i,
            position=i,
            text=text,
            is_evidence=i in roles,
            evidence_for=["q1"] if i in roles else [],
            evidence_roles={"q1": roles[i]} if i in roles else {},
        )
        for i, text in enumerate(TEXTS)
    ]
    rows = questions or [("q1", "changing_facts", "Where do I live?", "You live in Austin.")]
    planned = [
        PlannedQuestion(
            id=qid,
            category=cat,
            evidence_count=2,
            question=question,
            answer=answer,
            evidence_messages=TEXTS[1::2],
            evidence_conversation_ids=["c"],
        )
        for qid, cat, question, answer in rows
    ]
    return Stream(
        params=StreamParams(persona_file=PERSONA),
        dataset_revision="local",
        turns=turns,
        questions=planned,
        stream_hash=stream_hash(turns),
    )


def record(stream, i, inj=None, writes=()):
    t = stream.turns[i]
    return TurnRecord(
        turn_id=t.id,
        position=i,
        user_text_ref=TextRef.of(t),
        status="completed",
        writes=list(writes),
        injections=[inj] if inj else [],
    )


def inj(*ids, chars=10):
    return Injection(item_ids=list(ids), chars=chars)


def stored(i):
    return WriteEvent(item_id=f"m{i}", text=TEXTS[i])


def test_injection_hit_and_miss():
    s = make_stream()
    ctx = RescoreContext()
    hit = [
        record(s, 0, inj()),
        record(s, 1, inj(), [stored(1)]),
        record(s, 3, inj("m1")),
    ]
    out = injection_metrics(s, hit, ctx)["metrics"]
    assert (out["injection_needed"], out["injection_hit"], out["injection_recall"]) == (1, 1, 1.0)
    miss = [record(s, 1, inj(), [stored(1)]), record(s, 3, inj())]
    out = injection_metrics(s, miss, ctx)["metrics"]
    assert (out["injection_needed"], out["injection_hit"], out["injection_recall"]) == (1, 0, 0.0)


def test_injection_text_comes_from_writes_before_the_turn_and_follows_updates_and_deletes():
    s = make_stream()
    ctx = RescoreContext()
    base = [record(s, 1, inj(), [stored(1)])]
    updated = WriteEvent(op="update", item_id="m1", text="Unrelated words only.")
    recs = base + [record(s, 2, inj(), [updated]), record(s, 3, inj("m1"))]
    assert injection_metrics(s, recs, ctx)["metrics"]["injection_hit"] == 0
    deleted = WriteEvent(op="delete", item_id="m1")
    recs = base + [record(s, 2, inj(), [deleted]), record(s, 3, inj("m1"))]
    out = injection_metrics(s, recs, ctx)["metrics"]
    assert out["injection_hit"] == 0 and out["injection_unresolved_items"] == 1
    # a write on the needing turn itself is not in the prompt yet
    recs = [record(s, 1, inj()), record(s, 3, inj("m1"), [stored(1)])]
    assert injection_metrics(s, recs, RescoreContext())["metrics"]["injection_hit"] == 0


def test_no_needed_turns_gives_none_and_unreplayed_earlier_fact_is_skipped():
    s = make_stream()
    out = injection_metrics(s, [record(s, 3, inj("m1"))], RescoreContext())["metrics"]
    assert out["injection_needed"] == 0 and out["injection_recall"] is None


def test_size_stats_on_known_lengths():
    s = make_stream()
    recs = [
        record(s, i, inj(*[f"x{n}" for n in range(i)], chars=c))
        for i, c in enumerate([0, 10, 20, 30, 100])
    ]
    recs[2] = record(s, 2)  # a turn with no injection record is not counted
    out = injection_metrics(s, recs, RescoreContext())["metrics"]
    assert out["injection_turns"] == 4 and out["injection_chars_total"] == 140
    assert out["injection_size_mean"] == 35.0 and out["injection_size_max"] == 100.0
    assert out["injection_size_p95"] == 100.0 and out["injection_items_mean"] == 2.0
    empty = injection_metrics(s, [record(s, 0)], RescoreContext())["metrics"]
    assert empty["injection_size_mean"] is None and empty["injection_size_p95"] is None
    assert p95([1, 2, 3, 4]) == 4.0 and p95([]) is None


class CannedBackend:
    """Canned search results: the question text picks the ids."""

    name = "canned"
    version = "1"

    def __init__(self, results, fail=()):
        self.results, self.fail, self.searches = results, fail, []
        self.items = [MemoryItem("a", "I live in Austin now."), MemoryItem("b", "Cats are nice.")]

    def search(self, query, k):
        self.searches.append((query, k))
        if query in self.fail:
            raise RuntimeError("boom")
        return [MemoryHit(i, 1.0) for i in self.items if i.id in self.results.get(query, [])][:k]

    def snapshot(self):
        return self.items


QUESTIONS = [
    ("q1", "changing_facts", "Where do I live?", "You live in Austin."),
    ("q2", "user_facts", "Pets?", "Cats."),
    ("q3", "preferences", "Likes?", "Something long."),
    ("q4", "abstention", "Boss?", "Unknown."),
    ("q5", "user_facts", "Hobby?", "Chess."),
]


def probed_run(tmp_path, results, fail=(), questions=QUESTIONS):
    s = make_stream(questions)
    config = RunConfig(
        run_id="r",
        harness=Component(name="x"),
        stream=s.params,
        stream_hash=s.stream_hash,
        dataset_revision="local",
        convomem_arena_version="t",
    )
    run = RunDir.create(tmp_path, config, s)
    backend = CannedBackend(results, fail)
    write_probes(run, s, backend, 3)
    recs = [record(s, i) for i in range(len(TEXTS))]
    return s, recs, run, backend


def test_probe_recall_groups_and_exclusions(tmp_path):
    results = {"Where do I live?": ["a"], "Pets?": ["a"], "Likes?": ["b"], "Boss?": ["a", "b"]}
    s, recs, _run, backend = probed_run(tmp_path, results, fail=("Hobby?",))
    assert all(k == 3 for _, k in backend.searches)
    out = probe_metrics(s, recs, RescoreContext(run_dir=tmp_path))["metrics"]
    assert out["probe_recall_changing_facts"] == 1.0
    assert out["probe_recall_user_facts"] == 0.0  # q2 missed, q5 errored (not counted)
    assert out["probe_recall_facts"] == 0.5 and out["probe_n_facts"] == 2
    assert out["probe_skipped_rubric"] == 1 and out["probe_abstention_questions"] == 1
    assert out["probe_errors"] == 1
    assert out["probe_recall_assistant_facts"] is None


def test_coverage_threshold_is_applied_at_rescore_time(tmp_path):
    two_terms = [("q1", "changing_facts", "Where do I live?", "You live in Austin Texas.")]
    s, recs, _, _ = probed_run(tmp_path, {"Where do I live?": ["a"]}, questions=two_terms)
    for cov, expected in ((0.5, 1.0), (1.0, 0.0)):
        ctx = RescoreContext(run_dir=tmp_path, min_coverage=cov)
        assert probe_metrics(s, recs, ctx)["metrics"]["probe_recall_changing_facts"] == expected


def test_unreplayed_questions_and_missing_files(tmp_path):
    s, recs, _, _ = probed_run(tmp_path, {"Where do I live?": ["a"]})
    out = probe_metrics(s, recs[:3], RescoreContext(run_dir=tmp_path))["metrics"]
    assert out["probe_unreplayed"] >= 1 and out["probe_recall_changing_facts"] is None
    none = probe_metrics(s, recs, RescoreContext(run_dir=tmp_path / "missing"))["metrics"]
    assert none["probe_recall_facts"] is None
    assert probe_metrics(s, recs, RescoreContext())["metrics"]["probe_n_facts"] == 0


def test_end_to_end_replay_probes_then_rescore_offline(tmp_path, stream=None):
    stream = load_stream(FakeSource(), PERSONA, history_size=5)
    path = tmp_path / "run"
    run_memory(stream, path)
    run = RunDir(path)
    rows = run.probes()
    assert rows is not None and {r.question_id for r in rows} == {
        q.id for q in stream.labelled_questions
    }
    assert all(r.k == 5 and not r.error for r in rows)
    assert len(run.snapshot()) == len(stream.turns)
    (path / "traces.jsonl").stat()  # rescore needs the run dir only
    _, summary = rescore(path)
    assert summary["pooled"]["probe_recall_facts"] is not None
    assert "injection_recall" in summary["headline"] and "probe_recall_facts" in summary["headline"]
    first = (path / "metrics.json").read_bytes()
    rescore(path)
    assert (path / "metrics.json").read_bytes() == first
    assert "text" not in json.dumps(summary["headline"])


def test_no_probes_flag_and_non_backend_harness(tmp_path):
    stream = load_stream(FakeSource(), PERSONA, history_size=5)
    config = RunConfig(
        run_id="e",
        harness=Component(name="echo"),
        stream=stream.params,
        stream_hash=stream.stream_hash,
        dataset_revision="x",
        convomem_arena_version="t",
    )
    asyncio_run(replay(EchoHarness(), stream, tmp_path / "e", config, sleep=no_sleep))
    assert RunDir(tmp_path / "e").probes() is None
    with pytest.raises(ValueError, match="memory_backend"):
        asyncio_run(
            replay(EchoHarness(), stream, tmp_path / "e2", config, probes=True, sleep=no_sleep)
        )
    backend = get_backend("bm25")
    from convomem_arena.replay.backends.policies import get_policy
    from convomem_arena.replay.harnesses.memory import MemoryAugmentedHarness

    harness = MemoryAugmentedHarness(FakeChat(), backend, get_policy("every_turn"), "topk")
    cfg = config.model_copy(update={"run_id": "m"})
    asyncio_run(replay(harness, stream, tmp_path / "m", cfg, probes=False, sleep=no_sleep))
    assert RunDir(tmp_path / "m").probes() is None


class BackendHarness(EchoHarness):
    """A custom harness (not named `memory`) that opts in to probes."""

    name = "backend-harness"

    def __init__(self) -> None:
        super().__init__()
        self.backend = CannedBackend({})

    def memory_backend(self):
        return self.backend


CLI_RUN = ["run", "--persona", "me", "--local-root", str(FIXTURE), "--history-size", "6"]


def test_cli_probes_accepts_any_harness_with_a_memory_backend(tmp_path):
    out = tmp_path / "run"
    cli.main(
        [
            *CLI_RUN,
            "--harness",
            "test_replay_probes:BackendHarness",
            "--probes",
            "--run-dir",
            str(out),
        ]
    )
    assert RunDir(out).probes() is not None and RunDir(out).snapshot() is not None


def test_cli_probes_without_a_backend_exits_cleanly_and_leaves_no_run_dir(tmp_path):
    out = tmp_path / "run"
    with pytest.raises(SystemExit, match="memory_backend"):
        cli.main([*CLI_RUN, "--harness", "echo", "--probes", "--run-dir", str(out)])
    assert not out.exists()


def test_replay_rejects_probes_before_creating_or_resuming_a_run(tmp_path):
    stream = load_stream(FakeSource(), PERSONA, history_size=5)
    config = RunConfig(
        run_id="e",
        harness=Component(name="echo"),
        stream=stream.params,
        stream_hash=stream.stream_hash,
        dataset_revision="x",
        convomem_arena_version="t",
    )
    with pytest.raises(ValueError, match="memory_backend"):
        asyncio_run(replay(EchoHarness(), stream, tmp_path / "n", config, probes=True))
    assert not (tmp_path / "n").exists()
    with pytest.raises(ValueError, match="memory_backend"):
        asyncio_run(replay(EchoHarness(), stream, tmp_path / "n", config, resume=True, probes=True))


def asyncio_run(coro):
    import asyncio

    return asyncio.run(coro)
