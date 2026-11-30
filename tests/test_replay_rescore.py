"""Offline tests for replay rescore, summary.json and the verdict cache."""

from __future__ import annotations

import asyncio
import json
import socket

import pytest
from test_replay_stream import PERSONA, FakeSource

from convomem_arena.replay import cli
from convomem_arena.replay import rescore as rescore_module
from convomem_arena.replay.cache import VerdictCache, cache_key
from convomem_arena.replay.driver import ScriptedHarness, TurnResult, replay
from convomem_arena.replay.metrics import fact_terms
from convomem_arena.replay.rescore import rescore
from convomem_arena.replay.stream import load_stream
from convomem_arena.replay.trace import Component, MemoryCall, RunConfig, RunDirError, WriteEvent


async def no_sleep(_):
    return None


def make_run(path, history_size, script_fn, run_id="r", write_policy="every_turn"):
    stream = load_stream(FakeSource(), PERSONA, history_size=history_size)
    config = RunConfig(
        run_id=run_id,
        harness=Component(name="scripted", version="1"),
        write_policy=write_policy,
        stream=stream.params,
        stream_hash=stream.stream_hash,
        dataset_revision=stream.dataset_revision,
        convomem_arena_version="test",
    )
    script = {t.id: script_fn(t) for t in stream.turns}
    asyncio.run(replay(ScriptedHarness(script), stream, path, config, sleep=no_sleep))
    return stream


def saves_evidence(turn):
    if turn.is_evidence:
        return TurnResult(
            "ok",
            memory_calls=[MemoryCall(kind="write", tool="remember")],
            writes=[WriteEvent(item_id="m", text=turn.text)],
        )
    return TurnResult("ok")


def saves_everything(turn):
    return TurnResult("ok", memory_calls=[MemoryCall(kind="write", tool="remember")])


def block_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("rescore opened a socket")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def test_rescore_is_offline_and_byte_identical(tmp_path, monkeypatch):
    make_run(tmp_path / "r", 5, saves_evidence)
    block_network(monkeypatch)
    traces = (tmp_path / "r" / "traces.jsonl").read_bytes()
    _, summary = rescore(tmp_path / "r")
    first = (tmp_path / "r" / "metrics.json").read_bytes()
    rescore(tmp_path / "r")
    assert (tmp_path / "r" / "metrics.json").read_bytes() == first
    assert (tmp_path / "r" / "traces.jsonl").read_bytes() == traces  # never modified
    assert summary["headline"]["call_f1_strict"] == {"value": 1.0, "aggregate": "macro"}
    assert summary["oracle"] is False and summary["judge_models"] == []
    assert summary["counts"]["personas"] == 1


def test_summary_holds_no_text(tmp_path):
    stream = make_run(tmp_path / "r", 5, saves_evidence)
    rescore(tmp_path / "r")
    text = (tmp_path / "r" / "summary.json").read_text()
    assert all(t.text not in text for t in stream.turns)


def test_macro_and_pooled_differ_on_unbalanced_personas(tmp_path):
    make_run(tmp_path / "all" / "a", 3, saves_evidence, run_id="a")  # few filler turns
    make_run(tmp_path / "all" / "b", 8, saves_everything, run_id="b")  # many false calls
    metrics, summary = rescore(tmp_path / "all")
    assert [p["run_id"] for p in metrics["personas"]] == ["a", "b"]
    rates = [p["metrics"]["false_call_rate"] for p in metrics["personas"]]
    assert summary["macro"]["false_call_rate"] == pytest.approx(sum(rates) / 2)
    assert summary["pooled"]["false_call_rate"] != pytest.approx(
        summary["macro"]["false_call_rate"]
    )
    assert summary["counts"]["personas"] == 2
    assert set(summary["headline"]) == {
        "call_f1_strict",
        "call_f1_w2",
        "write_f1_strict",
        "write_f1_w2",
        "false_call_rate",
        "injection_recall",
        "injection_size_mean",
        "probe_recall_facts",
    }


def test_null_metrics_are_skipped_and_counted_in_macro(tmp_path):
    make_run(tmp_path / "all" / "a", 4, lambda t: TurnResult("ok"), run_id="a")  # no calls
    make_run(tmp_path / "all" / "b", 4, saves_evidence, run_id="b")
    _, summary = rescore(tmp_path / "all")
    assert summary["macro"]["call_precision_strict"] == 1.0
    assert summary["macro_skipped_personas"]["call_precision_strict"] == 1


def test_oracle_runs_are_marked(tmp_path):
    make_run(tmp_path / "r", 4, saves_evidence, write_policy="labelled_turns")
    _, summary = rescore(tmp_path / "r")
    assert summary["oracle"] is True


def test_window_and_coverage_change_results_not_traces(tmp_path):
    planned = load_stream(FakeSource(), PERSONA, history_size=5)
    after = {
        planned.turns[t.position + 1].id
        for t in planned.turns
        if t.is_evidence and t.position + 1 < len(planned.turns)
    }
    assert after

    def late(turn):  # saves one turn after each evidence turn
        if turn.id in after:
            return TurnResult("ok", memory_calls=[MemoryCall(kind="write", tool="remember")])
        return TurnResult("ok")

    make_run(tmp_path / "r", 5, late)
    traces = (tmp_path / "r" / "traces.jsonl").read_bytes()
    _, narrow = rescore(tmp_path / "r", window=0)
    _, wide = rescore(tmp_path / "r", window=1)
    assert narrow["window"] == 0 and wide["window"] == 1
    assert wide["macro"]["call_recall_w1"] > narrow["macro"]["call_recall_w0"]
    _, strict = rescore(tmp_path / "r", min_coverage=1.0)
    assert strict["min_coverage"] == 1.0
    assert (tmp_path / "r" / "traces.jsonl").read_bytes() == traces


def test_coverage_changes_a_write_metric(tmp_path):
    stream = load_stream(FakeSource(), PERSONA, history_size=5)

    def partial(turn):  # stores the first of the fact's two terms
        if not turn.is_evidence:
            return TurnResult("ok")
        terms = fact_terms(turn, stream, turn.evidence_for[0])
        assert len(terms) == 2  # one term stored: coverage 0.5
        return TurnResult(
            "ok",
            memory_calls=[MemoryCall(kind="write", tool="remember")],
            writes=[WriteEvent(item_id="m", text=" ".join(terms[:-1]))],
        )

    make_run(tmp_path / "r", 5, partial)
    _, base = rescore(tmp_path / "r", min_coverage=0.5)
    _, strict = rescore(tmp_path / "r", min_coverage=1.0)
    assert base["macro"]["write_recall_w2"] > 0
    assert strict["macro"]["write_recall_w2"] < base["macro"]["write_recall_w2"]


def test_refuses_another_runs_metrics(tmp_path):
    make_run(tmp_path / "r", 4, saves_evidence)
    (tmp_path / "r" / "metrics.json").write_text(json.dumps({"run_ids": ["other"]}))
    with pytest.raises(RunDirError, match="other runs"):
        rescore(tmp_path / "r")


def declines_evidence(turn):
    if turn.is_evidence:
        return TurnResult(
            "ok", memory_calls=[MemoryCall(kind="write", tool="remember", declined=True)]
        )
    return TurnResult("ok")


def test_pooled_figures_with_declined_saves(tmp_path):
    make_run(tmp_path / "all" / "a", 6, saves_evidence, run_id="a")
    make_run(tmp_path / "all" / "b", 6, declines_evidence, run_id="b")
    make_run(tmp_path / "all" / "c", 6, lambda t: TurnResult("ok"), run_id="c")  # misses, no choice
    metrics, summary = rescore(tmp_path / "all")
    a, b = (load_stream(FakeSource(), PERSONA, history_size=6) for _ in range(2))
    evidence = sum(t.is_evidence for t in a.turns)
    assert evidence and a.turns == b.turns
    rows = [p["metrics"] for p in metrics["personas"]]
    assert rows[1]["call_declined_strict"] == evidence  # every miss of `b` is a choice
    # independent calculation: `a` matches `evidence` turns, `b`'s misses are declined (out of the
    # denominator), `c` misses `evidence` turns: recall is evidence / (3 * evidence - evidence)
    assert summary["pooled"]["call_precision_strict"] == 1.0
    assert summary["pooled"]["call_recall_strict"] == pytest.approx(0.5)
    assert summary["macro_skipped_personas"]["call_precision_strict"] == 2  # `b` and `c`: no calls
    assert summary["pooled"]["false_call_rate"] == 0.0


def test_refuses_a_stray_summary_of_other_runs(tmp_path):
    make_run(tmp_path / "r", 4, saves_evidence)
    (tmp_path / "r" / "summary.json").write_text(json.dumps({"run_ids": ["other"]}))
    with pytest.raises(RunDirError, match="delete it"):
        rescore(tmp_path / "r")
    assert json.loads((tmp_path / "r" / "summary.json").read_text()) == {"run_ids": ["other"]}


def test_rescores_a_run_dir_written_before(tmp_path):
    make_run(tmp_path / "r", 4, saves_evidence)
    rescore(tmp_path / "r")
    first = (tmp_path / "r" / "summary.json").read_bytes()
    rescore(tmp_path / "r")  # both files carry this run's id: written again, same bytes
    assert (tmp_path / "r" / "summary.json").read_bytes() == first


def test_negative_window_is_refused(tmp_path):
    make_run(tmp_path / "r", 4, saves_evidence)
    with pytest.raises(ValueError, match="window"):
        rescore(tmp_path / "r", window=-1)
    with pytest.raises(SystemExit, match="window"):
        cli.main(["rescore", "--run-dir", str(tmp_path / "r"), "--window", "-1"])
    assert not (tmp_path / "r" / "metrics.json").exists()


def test_refuses_a_tampered_manifest(tmp_path):
    make_run(tmp_path / "r", 4, saves_evidence)
    manifest = tmp_path / "r" / "manifest.jsonl"
    lines = manifest.read_text().splitlines()
    turn = next(i for i, line in enumerate(lines) if '"type": "turn"' in line)
    row = json.loads(lines[turn])
    row["text"] = "changed"
    lines[turn] = json.dumps(row)
    manifest.write_text("\n".join(lines) + "\n")
    with pytest.raises(RunDirError, match="stream_hash"):
        rescore(tmp_path / "r")


def test_refuses_runs_of_different_harnesses(tmp_path):
    make_run(tmp_path / "all" / "a", 4, saves_evidence, run_id="a")
    make_run(tmp_path / "all" / "b", 4, saves_evidence, run_id="b", write_policy="labelled_turns")
    with pytest.raises(RunDirError, match="write_policy"):
        rescore(tmp_path / "all")


def test_cli_rescore(tmp_path, capsys):
    make_run(tmp_path / "r", 4, saves_evidence)
    cli.main(["rescore", "--run-dir", str(tmp_path / "r"), "--window", "1"])
    out = json.loads(capsys.readouterr().out)
    assert "call_f1_w1" in out["headline"]
    with pytest.raises(SystemExit, match="no run"):
        cli.main(["rescore", "--run-dir", str(tmp_path / "missing")])


def test_judge_metrics_use_the_cache_and_never_cache_errors(tmp_path, monkeypatch):
    calls: list[str] = []
    failed: list[str] = []

    def fake_judge(item_id: str) -> dict:
        calls.append(item_id)
        if not failed:  # the first item fails once
            failed.append(item_id)
            raise TimeoutError("judge timed out")
        return {"verdict": "RIGHT"}

    def judged(stream, records, ctx):
        verdicts = [
            ctx.cache.judge(
                cache_key("v1", ctx.judge_model, r.turn_id, "prompt"),
                lambda r=r: fake_judge(r.turn_id),
            )
            for r in records
        ]
        return {"metrics": {"judge_errors": sum("error" in v for v in verdicts)}}

    monkeypatch.setitem(
        rescore_module.REGISTRY,
        "fake_judge",
        rescore_module.RegisteredMetric("fake_judge", judged, needs_judge=True, provisional=True),
    )
    stream = make_run(tmp_path / "r", 4, saves_evidence)
    metrics, summary = rescore(tmp_path / "r", judges=True, judge_model="fake")
    assert metrics["personas"][0]["metrics"]["judge_errors"] == 1
    assert summary["provisional"] == ["fake_judge"] and summary["judge_models"] == ["fake"]
    first_round = len(calls)
    assert first_round == len(stream.turns)
    metrics, _ = rescore(tmp_path / "r", judges=True, judge_model="fake")
    assert calls[first_round:] == failed  # only the failures are judged again
    assert metrics["personas"][0]["metrics"]["judge_errors"] == 0
    # without judges the judge metric is not run at all
    metrics, _ = rescore(tmp_path / "r")
    assert "judge_errors" not in metrics["personas"][0]["metrics"]


def test_cache_hits_misses_and_corrupt_entries(tmp_path):
    cache = VerdictCache(tmp_path)
    key = cache_key("v1", "m", "item", "prompt")
    assert key != cache_key("v2", "m", "item", "prompt")
    assert key != cache_key("v1", "m", "item", "other prompt")
    assert cache.get(key) is None
    cache.put(key, {"verdict": "RIGHT"})
    assert cache.get(key) == {"verdict": "RIGHT"}
    null_error = cache_key("v1", "m", "null", "p")
    cache.put(null_error, {"verdict": "RIGHT", "error": None})  # no error: cached and read back
    assert cache.get(null_error) == {"verdict": "RIGHT", "error": None}
    cache.put(cache_key("v1", "m", "bad", "p"), {"error": "parse"})
    assert cache.get(cache_key("v1", "m", "bad", "p")) is None
    path = next(tmp_path.rglob(f"{key}.json"))
    path.write_text("{not json")
    assert cache.get(key) is None
    assert cache.judge(key, lambda: {"verdict": "WRONG"}) == {"verdict": "WRONG"}
    assert cache.get(key) == {"verdict": "WRONG"}
    assert not list(tmp_path.rglob("*.tmp"))
