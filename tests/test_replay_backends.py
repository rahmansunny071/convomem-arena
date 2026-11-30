"""Offline tests for memory backends, policies, retrieval and the memory harness."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import urllib.error

import pytest
from test_replay_stream import PERSONA, FakeSource

from convomem_arena.judge_client import JudgeEndpoint
from convomem_arena.replay import cli
from convomem_arena.replay.backends import get_backend, list_backends, register_backend
from convomem_arena.replay.backends.policies import ORACLE_POLICIES, get_policy
from convomem_arena.replay.backends.retrieval import inject_all
from convomem_arena.replay.driver import RunContext, TransportError, TurnError, replay
from convomem_arena.replay.harnesses.memory import (
    PREAMBLE_HASH,
    EndpointChat,
    MemoryAugmentedHarness,
)
from convomem_arena.replay.rescore import rescore
from convomem_arena.replay.stream import load_stream
from convomem_arena.replay.trace import Component, RunConfig, RunDir


class FakeChat:
    endpoint = JudgeEndpoint()

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def reply(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return "noted"


async def no_sleep(_):
    return None


@pytest.fixture
def stream():
    return load_stream(FakeSource(), PERSONA, history_size=5)


def context(tmp_path, stream, resumed=False) -> RunContext:
    workdir = tmp_path / "work"
    workdir.mkdir(exist_ok=True)
    cfg = RunConfig(
        run_id="r",
        harness=Component(name="memory"),
        stream=stream.params,
        stream_hash=stream.stream_hash,
        dataset_revision="x",
        convomem_arena_version="t",
    )
    return RunContext("r", tmp_path, workdir, stream, cfg, resumed=resumed)


def run_memory(stream, path, policy="every_turn", retrieval="topk", backend=None, **kw):
    backend = backend or get_backend("bm25")
    harness = MemoryAugmentedHarness(FakeChat(), backend, get_policy(policy), retrieval, **kw)
    config = RunConfig(
        run_id=path.name,
        harness=Component(name="memory", version="1"),
        backend=Component(name=backend.name, version=backend.version),
        write_policy=policy,
        retrieval_mode=retrieval,
        stream=stream.params,
        stream_hash=stream.stream_hash,
        dataset_revision=stream.dataset_revision,
        convomem_arena_version="test",
    )
    asyncio.run(replay(harness, stream, path, config, sleep=no_sleep))
    return harness


def test_bm25_stores_searches_and_snapshots(tmp_path, stream):
    backend = get_backend("bm25")
    backend.reset(context(tmp_path, stream))
    turns = stream.turns
    for t in turns:
        events = backend.update(t, None)
        assert events[0].item_id == f"m-{t.id}" and events[0].text == t.text
    assert [i.id for i in backend.snapshot()] == [f"m-{t.id}" for t in turns]
    hits = backend.search("shop Aether Pets", 3)
    assert hits and "Aether" in hits[0].item.text
    assert hits == sorted(hits, key=lambda h: -h.score)
    assert backend.search("zzzz", 3) == []


def test_resending_a_turn_overwrites_its_item(tmp_path, stream):
    backend = get_backend("bm25")
    ctx = context(tmp_path, stream)
    backend.reset(ctx)
    backend.update(stream.turns[0], None)
    event = backend.update(stream.turns[0], None)[0]
    assert event.op == "update" and len(backend.snapshot()) == 1
    resumed = get_backend("bm25")
    resumed.reset(context(tmp_path, stream, resumed=True))
    assert [i.id for i in resumed.snapshot()] == [event.item_id]


def test_policies_call_update_on_the_right_turns(stream, tmp_path):
    every = run_memory(stream, tmp_path / "a", "every_turn")
    assert len(every.backend.snapshot()) == len(stream.turns)
    oracle = run_memory(stream, tmp_path / "b", "labelled_turns")
    evidence = [t.id for t in stream.turns if t.is_evidence]
    assert evidence and [i.metadata["turn_id"] for i in oracle.backend.snapshot()] == evidence
    assert ORACLE_POLICIES == {"labelled_turns"}


def test_inject_all_budget_keeps_the_newest_items_in_order(tmp_path, stream):
    backend = get_backend("bm25")
    backend.reset(context(tmp_path, stream))
    for t in stream.turns:
        backend.update(t, None)
    everything = inject_all(backend)
    assert everything.injection.item_ids == [i.id for i in backend.snapshot()]
    texts = [t.text for t in stream.turns]
    budget = len(texts[-1]) + len(texts[-2]) + 5  # two items with their prefixes and newline
    cut = inject_all(backend, budget)
    assert cut.injection.item_ids == [f"m-{stream.turns[-2].id}", f"m-{stream.turns[-1].id}"]
    assert cut.injection.chars <= budget
    assert inject_all(backend, 1).injection.item_ids == []


def test_topk_records_the_search_and_an_injection_every_turn(stream, tmp_path):
    run_memory(stream, tmp_path / "r", k=2)
    records = list(RunDir(tmp_path / "r").records())
    assert all(len(r.injections) == 1 for r in records)
    assert records[0].injections[0].item_ids == [] and records[0].injections[0].text_hash is None
    last = records[-1]
    search = next(c for c in last.memory_calls if c.kind == "search")
    assert search.result_ids == last.injections[0].item_ids and len(search.result_ids) <= 2
    assert [c.kind for c in last.memory_calls] == ["search", "write"]
    assert last.writes[0].text == stream.turns[-1].text


def test_inject_all_puts_memory_in_the_prompt(stream, tmp_path):
    harness = run_memory(stream, tmp_path / "r", retrieval="inject_all")
    memory = harness.chat_model.prompts[1].split("User message:")[0]
    assert stream.turns[0].text in memory and stream.turns[1].text not in memory


def test_two_rollouts_share_nothing(stream, tmp_path):
    backend = get_backend("bm25")
    run_memory(stream, tmp_path / "one", backend=backend)
    first = tmp_path / "one" / "work" / "items.jsonl"
    before = first.read_text("utf-8")
    run_memory(stream, tmp_path / "two", backend=backend)
    assert [i.id for i in backend.snapshot()] == [f"m-{t.id}" for t in stream.turns]
    assert first.read_text("utf-8") == before  # the second rollout never touched the first
    rows = (tmp_path / "two" / "work" / "items.jsonl").read_text("utf-8").splitlines()
    assert len(rows) == len(stream.turns)
    assert {p.name for p in (tmp_path / "two").iterdir()} >= {"work", "traces.jsonl"}


def test_listing_backends_imports_no_library():
    code = (
        "import sys; from convomem_arena.replay.backends import list_backends;"
        "assert 'bm25' in list_backends();"
        "assert 'convomem_arena.replay.backends.bm25' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_registry_refuses_unknown_and_duplicate_names():
    with pytest.raises(KeyError):
        get_backend("nope")
    with pytest.raises(ValueError):
        register_backend("bm25", lambda: None)
    assert "bm25" in list_backends()


def test_end_to_end_replay_then_rescore(stream, tmp_path):
    run_memory(stream, tmp_path / "every")
    _, summary = rescore(tmp_path / "every")
    assert summary["oracle"] is False and summary["backend"]["name"] == "bm25"
    assert summary["pooled"] or summary["macro"]
    metrics = json.loads((tmp_path / "every" / "metrics.json").read_text("utf-8"))
    row = metrics["personas"][0]["metrics"]
    assert row["write_matched_strict"] > 0
    run_memory(stream, tmp_path / "oracle", "labelled_turns")
    _, oracle = rescore(tmp_path / "oracle")
    assert oracle["oracle"] is True and oracle["write_policy"] == "labelled_turns"


class Failing:
    def __init__(self, exc):
        self.exc = exc

    def __call__(self, endpoint, prompt):
        raise self.exc


@pytest.mark.parametrize(
    "exc, kind",
    [
        (urllib.error.URLError("down"), TransportError),
        (TimeoutError(), TransportError),
        (ConnectionResetError(), TransportError),
        (KeyError("choices"), TurnError),
        (json.JSONDecodeError("x", "y", 0), TurnError),
    ],
)
def test_chat_errors_map_to_transport_or_turn_errors(exc, kind):
    chat = EndpointChat(JudgeEndpoint(), Failing(exc))
    with pytest.raises(kind) as err:
        asyncio.run(chat.reply("p"))
    assert (kind is TransportError) == isinstance(err.value, TransportError)


def test_an_update_failure_is_not_retried(stream, tmp_path):
    class Broken:
        name = "broken"
        version = None

        def reset(self, run):
            pass

        def update(self, turn, reply):
            raise RuntimeError("disk full")

        def search(self, query, k):
            return []

        def snapshot(self):
            return []

    run_memory(stream, tmp_path / "r", backend=Broken())
    records = list(RunDir(tmp_path / "r").records())
    assert {r.status for r in records} == {"error"}
    assert "update failed" in (records[0].error or "")
    assert records[0].injections  # what was observed before the failure is kept


def memory_args(tmp_path, *extra):
    p = cli.build_parser()
    return p.parse_args(["run", "--persona", "x", "--local-root", str(tmp_path), *extra])


def test_memory_flags_with_another_harness_are_a_cli_error(tmp_path, monkeypatch, stream):
    monkeypatch.setattr(cli, "stream_from_args", lambda args: stream)
    args = memory_args(tmp_path, "--harness", "echo", "--backend", "bm25")
    with pytest.raises(SystemExit, match="--backend"):
        cli.cmd_run(args)


def test_memory_harness_needs_a_backend_and_an_existing_key_variable(tmp_path, monkeypatch, stream):
    monkeypatch.setattr(cli, "stream_from_args", lambda args: stream)
    with pytest.raises(SystemExit, match="--backend"):
        cli.cmd_run(memory_args(tmp_path, "--harness", "memory"))
    monkeypatch.delenv("NO_SUCH_KEY_VAR", raising=False)
    args = memory_args(
        tmp_path,
        "--harness",
        "memory",
        "--backend",
        "bm25",
        "--chat-api-key-var",
        "NO_SUCH_KEY_VAR",
    )
    with pytest.raises(SystemExit, match="NO_SUCH_KEY_VAR"):
        cli.cmd_run(args)


def test_cli_run_records_backend_policy_oracle_and_warns(tmp_path, monkeypatch, stream, capsys):
    monkeypatch.setattr(cli, "stream_from_args", lambda args: stream)
    monkeypatch.setattr(
        "convomem_arena.replay.harnesses.memory.EndpointChat",
        lambda endpoint, allow_hosts=(): FakeChat(),
    )
    monkeypatch.setattr(cli, "arena_version", lambda: "test")
    out = tmp_path / "run"
    args = memory_args(
        tmp_path,
        "--harness",
        "memory",
        "--backend",
        "bm25",
        "--write-policy",
        "labelled_turns",
        "--retrieval",
        "inject_all",
        "--run-dir",
        str(out),
    )
    cli.cmd_run(args)
    assert "oracle" in capsys.readouterr().err
    config = RunDir(out).config()
    assert config.backend.name == "bm25" and config.write_policy == "labelled_turns"
    assert config.retrieval_mode == "inject_all" and config.options["oracle"] is True
    assert config.options["harness_info"]["preamble_hash"] == PREAMBLE_HASH
    assert config.model_endpoint_host == "127.0.0.1:11434" and config.api_key_env is None
