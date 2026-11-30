"""Offline tests for the replay driver with the scripted harness."""

from __future__ import annotations

import asyncio
import json

import pytest
from test_replay_stream import FIXTURE, PERSONA, FakeSource

from convomem_arena.replay import cli
from convomem_arena.replay.driver import (
    ScriptedHarness,
    TransportError,
    TurnError,
    TurnResult,
    replay,
    scrub_error,
    select_turns,
)
from convomem_arena.replay.stream import load_stream
from convomem_arena.replay.trace import (
    Component,
    MemoryCall,
    RunConfig,
    RunDir,
    RunDirError,
    WriteEvent,
)


async def no_sleep(_):
    return None


@pytest.fixture
def stream():
    return load_stream(FakeSource(), PERSONA, history_size=5)


def config_for(stream, **kw) -> RunConfig:
    return RunConfig(
        run_id="r1",
        harness=Component(name="scripted", version="1"),
        stream=stream.params,
        stream_hash=stream.stream_hash,
        dataset_revision=stream.dataset_revision,
        convomem_arena_version="test",
        **kw,
    )


def run(harness, stream, path, config=None, **kw):
    return asyncio.run(
        replay(harness, stream, path, config or config_for(stream), sleep=no_sleep, **kw)
    )


def test_turns_go_in_order_in_one_thread(stream, tmp_path):
    harness = ScriptedHarness()
    summary = run(harness, stream, tmp_path / "r")
    assert harness.seen == [t.id for t in stream.turns]
    assert len(harness.threads) == 1 and harness.closed
    records = list(RunDir(tmp_path / "r").records())
    assert [r.turn_id for r in records] == harness.seen
    assert [r.position for r in records] == sorted(r.position for r in records)
    assert summary.completed == len(stream.turns)


def test_a_suspended_turn_is_recorded_and_the_run_goes_on(stream, tmp_path):
    middle = stream.turns[1].id
    paused = TurnResult(
        reply="Shall I save that?",
        status="suspended",
        suspended_reason="asked the user",
        memory_calls=[MemoryCall(kind="search", tool="recall")],
    )
    summary = run(ScriptedHarness({middle: paused}), stream, tmp_path / "r")
    records = {r.turn_id: r for r in RunDir(tmp_path / "r").records()}
    assert records[middle].status == "suspended"
    assert records[middle].suspended_reason == "asked the user"
    assert records[middle].memory_calls[0].kind == "search"
    assert summary.suspended == 1 and summary.errors == 0
    assert len(records) == len(stream.turns)


def test_transport_error_then_success_is_retried(stream, tmp_path):
    first = stream.turns[0].id
    harness = ScriptedHarness({first: [TransportError("reset"), TurnResult("ok")]})
    summary = run(harness, stream, tmp_path / "r")
    assert harness.seen.count(first) == 2
    assert summary.errors == 0


def test_retries_are_bounded(stream, tmp_path):
    first = stream.turns[0].id
    harness = ScriptedHarness({first: TransportError("down")})
    summary = run(harness, stream, tmp_path / "r", retries=2)
    assert harness.seen.count(first) == 3
    record = next(RunDir(tmp_path / "r").records())
    assert record.status == "error" and record.error == "down"
    assert summary.errors == 1 and summary.sent == len(stream.turns)  # the run goes on


def test_a_turn_that_wrote_memory_is_never_retried(stream, tmp_path):
    first = stream.turns[0].id
    partial = TurnResult(writes=[WriteEvent(item_id="m1", text="shop is Aether Pets")])
    harness = ScriptedHarness({first: TransportError("reset", partial)})
    run(harness, stream, tmp_path / "r", retries=3)
    assert harness.seen.count(first) == 1
    record = next(RunDir(tmp_path / "r").records())
    assert record.status == "error" and record.writes[0].item_id == "m1"
    assert "not retried" in record.error


def test_fail_fast_stops_at_the_first_error(stream, tmp_path):
    second = stream.turns[1].id
    harness = ScriptedHarness({second: TurnError("boom")})
    summary = run(harness, stream, tmp_path / "r", fail_fast=True)
    assert harness.seen == [t.id for t in stream.turns[:2]]
    assert summary.stopped_early and harness.closed


def test_timeout_is_an_error_and_not_retried(stream, tmp_path):
    class Slow(ScriptedHarness):
        async def send(self, turn):
            self.seen.append(turn.id)
            await asyncio.sleep(1)

    harness = Slow()
    config = config_for(stream, max_turns=1)
    run(harness, stream, tmp_path / "r", config, timeout=0.01)
    record = next(RunDir(tmp_path / "r").records())
    assert record.status == "error" and "timed out" in record.error
    assert harness.seen == [stream.turns[0].id]


def test_timeout_stops_the_run_and_resume_continues(stream, tmp_path):
    class SlowFirst(ScriptedHarness):
        async def send(self, turn):
            if turn.id == stream.turns[0].id:
                self.seen.append(turn.id)
                await asyncio.sleep(1)
            return await super().send(turn)

    harness = SlowFirst()
    summary = run(harness, stream, tmp_path / "r", timeout=0.01)
    assert summary.stopped_early and summary.errors == 1 and summary.sent == 1
    assert harness.seen == [stream.turns[0].id]
    assert not (tmp_path / "r" / "probes.jsonl").exists()
    resumed = ScriptedHarness()
    summary = run(resumed, stream, tmp_path / "r", resume=True)
    assert resumed.seen == [t.id for t in stream.turns[1:]] and not summary.stopped_early


def test_a_harness_timeout_is_not_the_drivers_timeout(stream, tmp_path):
    first = stream.turns[0].id
    harness = ScriptedHarness({first: TimeoutError("socket read")})
    summary = run(harness, stream, tmp_path / "r", timeout=60)
    record = next(RunDir(tmp_path / "r").records())
    assert record.status == "error" and "timed out after" not in record.error
    assert "socket read" in record.error
    assert not summary.stopped_early and summary.sent == len(stream.turns)


def test_an_invalid_harness_status_is_an_error(stream, tmp_path):
    first = stream.turns[0].id
    harness = ScriptedHarness({first: TurnResult("hm", status="error")})  # type: ignore[arg-type]
    summary = run(harness, stream, tmp_path / "r")
    record = next(RunDir(tmp_path / "r").records())
    assert record.status == "error" and "invalid status 'error'" in record.error
    assert record.reply == "hm" and summary.errors == 1 and summary.sent == len(stream.turns)


def test_scrub_error_removes_credentials():
    text = (
        "GET https://user:hunter2@host.example/v1?api_key=abc123&x=1 failed; "
        "Authorization: Bearer tok.en-1 and Basic dXNlcjpwdw=="
    )
    out = scrub_error(text)
    for secret in ("hunter2", "abc123", "x=1", "tok.en-1", "dXNlcjpwdw"):
        assert secret not in out
    assert "host.example/v1?api_key=[redacted]&x=[redacted]" in out
    assert scrub_error("connection refused") == "connection refused"


def test_error_text_is_scrubbed_in_the_trace(stream, tmp_path):
    first = stream.turns[0].id
    harness = ScriptedHarness({first: TurnError("bad https://h.example/p?token=sekret")})
    run(harness, stream, tmp_path / "r")
    assert "sekret" not in next(RunDir(tmp_path / "r").records()).error


def test_resume_continues_after_a_crash(stream, tmp_path):
    crash_at = stream.turns[2].id

    class Crashing(ScriptedHarness):
        async def send(self, turn):
            if turn.id == crash_at:
                raise KeyboardInterrupt
            return await super().send(turn)

    with pytest.raises(KeyboardInterrupt):
        run(Crashing(), stream, tmp_path / "r")
    assert len(list(RunDir(tmp_path / "r").records())) == 2
    harness = ScriptedHarness()
    summary = run(harness, stream, tmp_path / "r", resume=True)
    assert harness.seen == [t.id for t in stream.turns[2:]]
    assert harness.resumed and harness.threads == ["thread-r1"]  # same run id to reattach to
    assert summary.already_recorded == 2
    ids = [r.turn_id for r in RunDir(tmp_path / "r").records()]
    assert ids == [t.id for t in stream.turns]


def test_a_call_that_wrote_without_a_write_event_is_not_retried(stream, tmp_path):
    first = stream.turns[0].id
    partial = TurnResult(memory_calls=[MemoryCall(kind="write", tool="remember")])
    harness = ScriptedHarness({first: TransportError("reset", partial)})
    run(harness, stream, tmp_path / "r", retries=3)
    assert harness.seen.count(first) == 1


def test_resume_without_a_run_is_refused(stream, tmp_path):
    with pytest.raises(RunDirError, match="no run"):
        run(ScriptedHarness(), stream, tmp_path / "missing", resume=True)


def test_a_new_run_refuses_an_existing_directory(stream, tmp_path):
    run(ScriptedHarness(), stream, tmp_path / "r")
    with pytest.raises(RunDirError, match="already holds a run"):
        run(ScriptedHarness(), stream, tmp_path / "r")


def test_resume_refuses_a_different_config_or_stream(stream, tmp_path):
    run(ScriptedHarness(), stream, tmp_path / "r", config_for(stream, max_turns=2))
    with pytest.raises(RunDirError, match="max_turns"):
        run(ScriptedHarness(), stream, tmp_path / "r", config_for(stream), resume=True)
    same_params = config_for(stream, max_turns=2).model_copy(update={"stream_hash": "0" * 64})
    with pytest.raises(RunDirError, match="stream_hash"):
        run(ScriptedHarness(), stream, tmp_path / "r", same_params, resume=True)
    other = load_stream(FakeSource(), PERSONA, history_size=7, seed=4)
    config = config_for(other, max_turns=2).model_copy(update={"stream_hash": stream.stream_hash})
    with pytest.raises(RunDirError, match="stream"):
        run(ScriptedHarness(), other, tmp_path / "r", config, resume=True)


def test_smoke_adds_the_first_evidence_turn(stream):
    first_evidence = next(t for t in stream.turns if t.is_evidence)
    assert first_evidence.position > 0
    chosen = select_turns(stream, max_turns=1, smoke=True)
    assert [t.id for t in chosen] == [stream.turns[0].id, first_evidence.id]
    assert [t.id for t in select_turns(stream, max_turns=1, smoke=False)] == [stream.turns[0].id]
    assert len(select_turns(stream, None, smoke=False)) == len(stream.turns)


def test_cli_run_smoke_and_resume(tmp_path, capsys):
    out = tmp_path / "r"
    base = ["run", "--persona", "me", "--local-root", str(FIXTURE), "--history-size", "6"]
    cli.main([*base, "--harness", "echo", "--smoke", "--max-turns", "1", "--run-dir", str(out)])
    summary = json.loads(capsys.readouterr().out)
    config = json.loads((out / "config.json").read_text())
    assert config["smoke"] is True and config["max_turns"] == 1
    assert config["harness"]["name"] == "echo"
    assert summary["sent"] == 2  # one turn plus the first evidence turn
    cli.main([*base, "--harness", "echo", "--smoke", "--max-turns", "1", "--run-dir", str(out),
              "--resume"])  # fmt: skip
    assert json.loads(capsys.readouterr().out)["already_recorded"] == 2


class ErroringHarness(ScriptedHarness):
    name = "erroring"

    async def send(self, turn):
        raise TurnError("boom")


def test_cli_exits_1_after_errors(tmp_path, capsys):
    argv = ["run", "--persona", "me", "--local-root", str(FIXTURE), "--history-size", "6",
            "--max-turns", "1", "--out", str(tmp_path)]  # fmt: skip
    with pytest.raises(SystemExit) as err:
        cli.main([*argv, "--harness", f"{__name__}:ErroringHarness"])
    assert err.value.code == 1
    assert json.loads(capsys.readouterr().out)["errors"] == 1
    cli.main(
        [*argv[:-1], str(tmp_path / "clean"), "--harness", "echo"]
    )  # a clean run returns normally


def test_cli_default_out_and_harness_by_import_path(tmp_path, capsys):
    cli.main(
        ["run", "--persona", "me", "--local-root", str(FIXTURE), "--history-size", "6",
         "--harness", "convomem_arena.replay.driver:EchoHarness", "--out", str(tmp_path)]
    )  # fmt: skip
    run_dir = json.loads(capsys.readouterr().out)["run_dir"]
    assert run_dir.startswith(str(tmp_path)) and (tmp_path / run_dir).exists()


def test_cli_resume_needs_run_dir():
    with pytest.raises(SystemExit, match="run-dir"):
        cli.main(["run", "--persona", "me", "--harness", "echo", "--resume"])
