"""Offline tests for the Vellum replay harness, with a fake VellumInstance."""

from __future__ import annotations

import asyncio
import json
import subprocess
import urllib.error

import pytest
from test_replay_stream import FIXTURE, PERSONA, FakeSource

from convomem_arena.replay import cli
from convomem_arena.replay.driver import RunContext, TransportError, replay
from convomem_arena.replay.harnesses.vellum import VellumHarness, memory_calls
from convomem_arena.replay.rescore import RescoreContext, rescore
from convomem_arena.replay.retrieval_metrics import injection_metrics
from convomem_arena.replay.stream import load_stream
from convomem_arena.replay.trace import Component, RunConfig, RunDir


def tool_span(tool: str, **args) -> dict:
    return {
        "name": f"tool.{tool}",
        "parent_span_id": "root",
        "attributes": {"mlflow.spanInputs": json.dumps({"input": json.dumps(args)})},
    }


def retrieve_span(*slugs: str) -> dict:
    chosen = [{"slug": s, "section": None, "lane": "a"} for s in slugs]
    return {
        "name": "memory.v3.retrieve",
        "parent_span_id": "root",
        "attributes": {"mlflow.spanOutputs": json.dumps({"chosen": chosen})},
    }


def root_span(reply: str) -> dict:
    return {"name": "turn", "attributes": {"mlflow.spanOutputs": json.dumps({"reply": reply})}}


class FakeInstance:
    """Scripted Vellum: each `ask` plays the next step of the script.

    A step is a dict with optional `spans`, `buffer` (entries appended at once), `late`
    (entries appended while settling), `pages` (page updates), `busy` (polls with a pending
    job), `no_trace`, `undelivered`."""

    name = "replay-test"

    def __init__(self, steps: list[dict]):
        self.steps = list(steps)
        self.buffer: list[str] = []
        self.pages: dict[str, str] = {}
        self.restored: list[str] = []
        self.calls: list[str] = []
        self.keys: set[str] = set()
        self.busy = 0
        self.late: list[str] = []

    def source_commit(self):
        return "abc123"

    def restore(self, path):
        self.restored.append(str(path))
        self.buffer, self.pages = [], {}

    def wait_healthy(self):
        self.calls.append("healthy")

    def ask(self, key, text):
        self.keys.add(key)
        step = self.steps.pop(0) if self.steps else {}
        if step.get("undelivered"):
            raise RuntimeError("message not accepted")
        if step.get("ask_timeout"):
            raise subprocess.TimeoutExpired("vellum message", 300)
        self.current = step
        self.buffer += step.get("buffer", [])
        self.pages.update(step.get("pages", {}))
        self.busy = step.get("busy", 0)
        self.late = list(step.get("late", []))
        return f"msg-{len(self.calls)}"

    def wait_turn_trace(self, message_id, timeout_s=900):
        if self.current.get("mlflow_error"):
            raise self.current["mlflow_error"]
        if self.current.get("no_trace"):
            raise TimeoutError(f"no turn trace for {message_id}")
        return {
            "trace_id": f"t-{message_id}",
            "spans": [root_span("ok"), *self.current.get("spans", [])],
        }

    def pending_memory_jobs(self):
        if self.busy:
            self.busy -= 1
            if not self.busy:
                self.buffer += self.late
            return 1
        return 0

    def buffer_lines(self):
        return list(self.buffer)

    def concept_pages(self):
        return dict(self.pages)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def harness_for(instance, settle_s=60.0, baseline="clean.vbundle"):
    clock = Clock()
    return VellumHarness(
        instance, baseline=baseline, settle_s=settle_s, poll_s=2.0, clock=clock, sleep=clock.sleep
    )


@pytest.fixture
def stream():
    return load_stream(FakeSource(), PERSONA, history_size=4)


def config_for(stream, harness):
    return RunConfig(
        run_id="r1",
        harness=Component(name=harness.name, version=harness.version),
        stream=stream.params,
        stream_hash=stream.stream_hash,
        dataset_revision=stream.dataset_revision,
        convomem_arena_version="test",
        options={"harness_info": harness.describe()},
    )


async def no_sleep(_):
    return None


def run(harness, stream, path, **kw):
    return asyncio.run(
        replay(harness, stream, path, config_for(stream, harness), sleep=no_sleep, **kw)
    )


def records(path):
    return list(RunDir(path).records())


def test_calls_writes_and_injections_are_mapped(stream, tmp_path):
    inst = FakeInstance(
        [
            {
                "spans": [
                    retrieve_span("skills/visualize", "people/me", "people/me"),
                    tool_span("recall", query="shop"),
                    tool_span("remember", content="Shop is Aether Pets"),
                    tool_span("web_search", q="x"),
                ],
                "buffer": ["Shop is Aether Pets"],
                "pages": {"people/me": "Owns a pet shop."},
            }
        ]
    )
    harness = harness_for(inst)
    run(harness, stream, tmp_path / "r")
    first = records(tmp_path / "r")[0]
    kinds = [(c.kind, c.tool, c.query_or_content) for c in first.memory_calls]
    assert kinds == [
        ("search", "recall", "shop"),
        ("write", "remember", "Shop is Aether Pets"),
    ]
    assert [(w.op, w.item_id) for w in first.writes] == [
        ("add", first.writes[0].item_id),
        ("add", "page:people/me"),
    ]
    assert first.writes[0].text == "Shop is Aether Pets"
    assert first.injections[0].item_ids == ["page:people/me"]
    assert first.injections[0].chars == len("Owns a pet shop.")
    assert first.notes["non_memory_pages_chosen"] == 1
    assert first.notes["settle_timed_out"] is False and first.notes["trace_id"]
    assert first.reply == "ok"
    assert len(inst.keys) == 1  # one conversation for the whole run


def test_a_late_write_lands_on_the_turn_where_it_first_appears(stream, tmp_path):
    inst = FakeInstance([{"busy": 3, "late": ["Lives in Denver"]}, {}])
    run(harness_for(inst), stream, tmp_path / "r")
    first, second = records(tmp_path / "r")[:2]
    assert [w.text for w in first.writes] == ["Lives in Denver"]  # seen while settling
    assert second.writes == []


def test_a_write_after_the_cap_counts_for_the_next_turn(stream, tmp_path):
    inst = FakeInstance([{"busy": 100, "late": []}, {"buffer": ["late entry"]}])
    run(harness_for(inst, settle_s=10), stream, tmp_path / "r")
    first, second = records(tmp_path / "r")[:2]
    assert first.notes["settle_timed_out"] is True and first.notes["settle_s"] >= 10
    assert [w.text for w in second.writes] == ["late entry"]


def test_changed_and_deleted_pages(stream, tmp_path):
    inst = FakeInstance([{"pages": {"a": "one", "b": "two"}}, {"pages": {"a": "one!"}}])
    harness = harness_for(inst)

    def drop_b():
        inst.pages.pop("b", None)

    asyncio.run(harness.start(RunContext("r1", tmp_path, tmp_path, stream, None)))
    asyncio.run(harness.send(stream.turns[0]))
    result = asyncio.run(harness.send(stream.turns[1]))
    assert [(w.op, w.item_id) for w in result.writes] == [("update", "page:a")]
    drop_b()
    inst.steps.append({})
    result = asyncio.run(harness.send(stream.turns[2]))
    assert [(w.op, w.item_id) for w in result.writes] == [("delete", "page:b")]


def test_a_question_to_the_user_suspends_the_turn(stream, tmp_path):
    inst = FakeInstance([{"spans": [tool_span("ask_question", question="Save this?")]}])
    summary = run(harness_for(inst), stream, tmp_path / "r")
    first = records(tmp_path / "r")[0]
    assert first.status == "suspended" and first.suspended_reason
    assert summary.suspended == 1


def test_a_missing_trace_is_a_turn_error(stream, tmp_path):
    inst = FakeInstance([{"no_trace": True}])
    summary = run(harness_for(inst), stream, tmp_path / "r")
    first = records(tmp_path / "r")[0]
    assert first.status == "error" and "no turn trace" in first.error
    assert summary.errors == 1 and summary.sent == len(stream.turns)


def test_an_undelivered_message_is_retried(stream, tmp_path):
    inst = FakeInstance([{"undelivered": True}, {}])
    run(harness_for(inst), stream, tmp_path / "r")
    assert records(tmp_path / "r")[0].status == "completed"


def test_baseline_is_restored_before_the_first_turn_but_not_on_resume(stream, tmp_path):
    inst = FakeInstance([])
    harness = harness_for(inst)
    asyncio.run(harness.start(RunContext("r1", tmp_path, tmp_path, stream, None)))
    assert inst.restored and inst.restored[0].endswith("clean.vbundle")
    inst.buffer = ["kept"]
    again = harness_for(inst)
    ctx = RunContext("r1", tmp_path, tmp_path, stream, None, resumed=True)
    asyncio.run(again.start(ctx))
    assert len(inst.restored) == 1 and inst.buffer == ["kept"]
    assert again.key == harness.key  # reattaches to the same conversation


def test_describe_records_the_settle_cap_and_no_secrets(stream, tmp_path):
    harness = harness_for(FakeInstance([]), settle_s=45)
    run(harness, stream, tmp_path / "r")
    info = RunDir(tmp_path / "r").config().options["harness_info"]
    assert info == {
        "instance": "replay-test",
        "vellum_source_commit": "abc123",
        "baseline": "clean.vbundle",
        "settle_s": 45,
        "retrospective_every": None,
    }


def test_rescore_reads_a_vellum_run(stream, tmp_path):
    steps = [{"buffer": [t.text]} if t.is_evidence else {} for t in stream.turns]
    inst = FakeInstance(steps)
    run(harness_for(inst), stream, tmp_path / "r")
    _, summary = rescore(tmp_path / "r")
    assert summary["harness"]["name"] == "vellum"
    assert summary["counts"]["turns"] == len(stream.turns)


def test_cli_refuses_vellum_without_an_instance():
    with pytest.raises(SystemExit, match="dedicated"):
        cli.main(["run", "--persona", "me", "--local-root", str(FIXTURE), "--harness", "vellum"])


def test_transport_error_type_is_raised_for_undelivered(stream):
    inst = FakeInstance([{"undelivered": True}])
    harness = harness_for(inst)
    asyncio.run(harness.start(RunContext("r1", None, None, stream, None)))
    with pytest.raises(TransportError):
        asyncio.run(harness.send(stream.turns[0]))


def test_pending_memory_jobs_ignores_deferred_jobs(tmp_path, monkeypatch):
    import sqlite3
    import time as _time

    from convomem_arena.vellum_eval.instance import VellumInstance

    inst = VellumInstance("x", tmp_path)
    monkeypatch.setattr(VellumInstance, "workspace", property(lambda self: tmp_path))
    db = inst.db("assistant-memory")
    db.parent.mkdir(parents=True)
    now = int(_time.time() * 1000)
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE memory_jobs (type TEXT, status TEXT, run_after INTEGER)")
        con.execute("INSERT INTO memory_jobs VALUES ('sweep', 'pending', ?)", (now + 6 * 3600_000,))
        con.execute("INSERT INTO memory_jobs VALUES ('done', 'completed', ?)", (now,))
    assert inst.pending_memory_jobs() == 0
    with sqlite3.connect(db) as con:
        con.execute("INSERT INTO memory_jobs VALUES ('extract', 'pending', ?)", (now - 1000,))
        con.execute("INSERT INTO memory_jobs VALUES ('embed', 'running', ?)", (now + 9999,))
    assert inst.pending_memory_jobs() == 2


def test_only_capability_pages_chosen_is_no_injection(stream, tmp_path):
    inst = FakeInstance([{"spans": [retrieve_span("skills/visualize", "cli-commands/oauth")]}])
    run(harness_for(inst), stream, tmp_path / "r")
    first = records(tmp_path / "r")[0]
    assert first.injections == []
    assert first.notes["non_memory_pages_chosen"] == 2


@pytest.mark.parametrize(
    "step",
    [
        {"ask_timeout": True},
        {"mlflow_error": urllib.error.URLError("connection refused")},
        {"mlflow_error": urllib.error.HTTPError("http://x", 500, "boom", {}, None)},
        {"mlflow_error": KeyError("experiment")},
        {"mlflow_error": json.JSONDecodeError("bad", "", 0)},
    ],
)
def test_command_and_mlflow_failures_end_one_turn_not_the_run(stream, tmp_path, step):
    inst = FakeInstance([step, {}])
    summary = run(harness_for(inst), stream, tmp_path / "r")
    first = records(tmp_path / "r")[0]
    assert first.status == "error" and first.error
    assert summary.sent == len(stream.turns) and summary.errors == 1
    assert len(inst.keys) == 1 and inst.steps == []  # not retried: it would send twice


def test_injection_text_is_the_state_before_the_turn_and_ids_resolve(stream, tmp_path):
    steps = [
        {"pages": {"people/me": "Owns a pet shop."}},
        {"spans": [retrieve_span("people/me")], "pages": {"people/me": "Owns a pet shop. Extra."}},
    ]
    inst = FakeInstance(steps)
    run(harness_for(inst), stream, tmp_path / "r")
    second = records(tmp_path / "r")[1]
    injection = second.injections[0]
    assert injection.item_ids == ["page:people/me"]
    assert injection.chars == len("Owns a pet shop.")
    assert [w.item_id for w in second.writes] == ["page:people/me"]
    out = injection_metrics(stream, records(tmp_path / "r"), RescoreContext())["metrics"]
    assert out["injection_unresolved_items"] == 0 and out["injection_size_mean"] > 0


def test_a_clipped_tool_input_keeps_its_raw_text():
    clipped = '{"content": "Shop is Aether Pe'
    span = {
        "name": "tool.remember",
        "attributes": {"mlflow.spanInputs": json.dumps({"input": clipped})},
    }
    (call,) = memory_calls({"spans": [span]})
    assert call.kind == "write" and call.query_or_content == clipped


def test_only_memory_tools_are_recorded_and_page_delete_is_a_delete():
    spans = [tool_span("web_search", q="x"), tool_span("delete_memory_page", slug="a")]
    assert [(c.kind, c.tool) for c in memory_calls({"spans": spans})] == [
        ("delete", "delete_memory_page")
    ]


def test_a_resume_attributes_writes_made_since_the_crash(stream, tmp_path):
    inst = FakeInstance([{"buffer": ["first"]}])
    harness = harness_for(inst)
    ctx = RunContext("r1", tmp_path, tmp_path, stream, None)
    asyncio.run(harness.start(ctx))
    asyncio.run(harness.send(stream.turns[0]))
    inst.buffer.append("written after the last turn")  # a late job, then the crash
    again = harness_for(inst)
    asyncio.run(again.start(RunContext("r1", tmp_path, tmp_path, stream, None, resumed=True)))
    inst.steps.append({})
    result = asyncio.run(again.send(stream.turns[1]))
    assert [w.text for w in result.writes] == ["written after the last turn"]


def test_a_resume_without_saved_state_snapshots_afresh(stream, tmp_path):
    inst = FakeInstance([])
    inst.buffer = ["old"]
    harness = harness_for(inst)
    asyncio.run(harness.start(RunContext("r1", tmp_path, tmp_path, stream, None, resumed=True)))
    inst.steps.append({})
    assert asyncio.run(harness.send(stream.turns[0])).writes == []


def test_cli_refuses_harness_opt_for_vellum():
    with pytest.raises(SystemExit, match="--harness-opt"):
        cli.main(
            [
                "run",
                "--persona",
                "me",
                "--local-root",
                str(FIXTURE),
                "--harness",
                "vellum",
                "--instance",
                "x",
                "--vellum-source",
                "/nonexistent",
                "--harness-opt",
                "a=b",
            ]
        )


@pytest.mark.parametrize(
    ("out", "ok"),
    [
        ("Message accepted (id: 123e4567-e89b-12d3-a456-426614174000)", True),
        ("Message rejected (id: 123e4567-e89b-12d3-a456-426614174000)", False),
    ],
)
def test_ask_fails_fast_on_a_rejected_message(tmp_path, monkeypatch, out, ok):
    from convomem_arena.vellum_eval.instance import VellumInstance

    inst = VellumInstance("x", tmp_path)
    monkeypatch.setattr(VellumInstance, "vellum", lambda self, *a, **k: out)
    if ok:
        assert inst.ask("k", "hi") == "123e4567-e89b-12d3-a456-426614174000"
    else:
        with pytest.raises(RuntimeError, match="not accepted"):
            inst.ask("k", "hi")
