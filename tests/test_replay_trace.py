"""Offline tests for TurnRecord and the replay run directory."""

from __future__ import annotations

import json

import pytest
from test_replay_stream import PERSONA, FakeSource

from convomem_arena.replay.stream import load_stream
from convomem_arena.replay.trace import (
    TRACE_SCHEMA,
    Component,
    Injection,
    MemoryCall,
    RunConfig,
    RunDir,
    RunDirError,
    TextRef,
    TurnRecord,
    WriteEvent,
    endpoint_host,
)


@pytest.fixture
def stream():
    return load_stream(FakeSource(), PERSONA, history_size=4)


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


def record_for(turn, **kw) -> TurnRecord:
    return TurnRecord(
        turn_id=turn.id,
        position=turn.position,
        user_text_ref=TextRef.of(turn),
        status=kw.pop("status", "completed"),
        **kw,
    )


def test_turn_record_round_trip(stream):
    turn = stream.turns[0]
    record = record_for(
        turn,
        reply="ok",
        memory_calls=[
            MemoryCall(kind="write", tool="remember", query_or_content="x", declined=True)
        ],
        writes=[WriteEvent(item_id="m1", text="x")],
        injections=[Injection(item_ids=["m1"], chars=1, text_hash="h")],
        status="suspended",
        suspended_reason="asked the user",
    )
    again = TurnRecord.model_validate_json(record.model_dump_json())
    assert again == record
    assert again.memory_calls[0].declined and again.status == "suspended"
    assert again.user_text_ref.sha256 != turn.text  # a reference, not the text


def test_create_and_read_back(stream, tmp_path):
    run = RunDir.create(tmp_path / "r1", config_for(stream), stream)
    assert run.config().stream_hash == stream.stream_hash
    assert run.stream() == stream
    run.check_stream(stream)
    for turn in stream.turns[:2]:
        run.append(record_for(turn))
    assert [r.turn_id for r in run.records()] == [t.id for t in stream.turns[:2]]
    assert run.last_record().turn_id == stream.turns[1].id
    assert run.recorded_ids() == {t.id for t in stream.turns[:2]}


def test_create_refuses_an_existing_run(stream, tmp_path):
    RunDir.create(tmp_path / "r1", config_for(stream), stream)
    with pytest.raises(RunDirError, match="already holds a run"):
        RunDir.create(tmp_path / "r1", config_for(stream), stream)


def test_stream_mismatch_is_detected(stream, tmp_path):
    run = RunDir.create(tmp_path / "r1", config_for(stream), stream)
    other = load_stream(FakeSource(), PERSONA, history_size=6, seed=9)
    assert other.stream_hash != stream.stream_hash
    with pytest.raises(RunDirError, match="stream_hash"):
        run.check_stream(other)


def test_truncated_last_line_is_ignored_and_repaired(stream, tmp_path):
    run = RunDir.create(tmp_path / "r1", config_for(stream), stream)
    run.append(record_for(stream.turns[0]))
    with open(run.traces_path, "a") as f:
        f.write('{"schema_version": 1, "turn_id": "half')
    assert [r.turn_id for r in run.records()] == [stream.turns[0].id]
    run.append(record_for(stream.turns[1]))  # resume after the crash
    assert [r.turn_id for r in run.records()] == [t.id for t in stream.turns[:2]]


def test_a_multibyte_character_cut_mid_write_is_skipped(stream, tmp_path):
    run = RunDir.create(tmp_path / "r1", config_for(stream), stream)
    run.append(record_for(stream.turns[0]))
    cut = record_for(stream.turns[1], reply="café 🙂").model_dump_json().encode("utf-8")
    with open(run.traces_path, "ab") as f:
        f.write(cut[: cut.index("🙂".encode()) + 2])
    assert [r.turn_id for r in run.records()] == [stream.turns[0].id]
    run.append(record_for(stream.turns[1], reply="café 🙂"))
    assert [r.reply for r in run.records()] == [None, "café 🙂"]


def test_a_complete_record_without_its_newline_is_not_counted(stream, tmp_path):
    run = RunDir.create(tmp_path / "r1", config_for(stream), stream)
    run.append(record_for(stream.turns[0]))
    with open(run.traces_path, "a") as f:
        f.write(record_for(stream.turns[1]).model_dump_json())  # no trailing newline
    assert run.recorded_ids() == {stream.turns[0].id}  # resume re-runs turn 1
    run.append(record_for(stream.turns[1]))
    assert [r.turn_id for r in run.records()] == [t.id for t in stream.turns[:2]]


def test_a_bad_line_in_the_middle_raises(stream, tmp_path):
    run = RunDir.create(tmp_path / "r1", config_for(stream), stream)
    with open(run.traces_path, "w") as f:
        f.write("not json\n" + record_for(stream.turns[0]).model_dump_json() + "\n")
    with pytest.raises(RunDirError, match="not JSON"):
        list(run.records())


def test_duplicate_turn_ids_are_an_error(stream, tmp_path):
    run = RunDir.create(tmp_path / "r1", config_for(stream), stream)
    run.append(record_for(stream.turns[0]))
    with pytest.raises(RunDirError, match="already recorded"):
        run.append(record_for(stream.turns[0]))
    line = record_for(stream.turns[0]).model_dump_json() + "\n"
    with open(run.traces_path, "a") as f:
        f.write(line)
    with pytest.raises(RunDirError, match="repeats"):
        list(run.records())


def test_unknown_schema_version_is_rejected(stream, tmp_path):
    run = RunDir.create(tmp_path / "r1", config_for(stream), stream)
    data = json.loads(record_for(stream.turns[0]).model_dump_json())
    data["schema_version"] = TRACE_SCHEMA + 1
    run.traces_path.write_text(json.dumps(data) + "\n")
    with pytest.raises(RunDirError, match="schema_version"):
        list(run.records())
    cfg = json.loads(run.config_path.read_text())
    cfg["schema_version"] = 99
    run.config_path.write_text(json.dumps(cfg))
    with pytest.raises(RunDirError, match="schema_version"):
        run.config()


def test_unknown_future_fields_are_ignored(stream, tmp_path):
    run = RunDir.create(tmp_path / "r1", config_for(stream), stream)
    data = json.loads(record_for(stream.turns[0]).model_dump_json())
    data["new_field"] = {"anything": 1}
    run.traces_path.write_text(json.dumps(data) + "\n")
    assert [r.turn_id for r in run.records()] == [stream.turns[0].id]


def test_config_never_holds_secrets(stream, tmp_path, monkeypatch):
    secret = "sk-test-0123456789abcdef"
    monkeypatch.setenv("REPLAY_TEST_KEY", secret)
    url = f"https://user:{secret}@models.example.com:8443/v1?key={secret}"
    cfg = config_for(stream, model_endpoint_host=endpoint_host(url), api_key_env="REPLAY_TEST_KEY")
    run = RunDir.create(tmp_path / "r1", cfg, stream)
    text = run.config_path.read_text()
    assert secret not in text
    assert "models.example.com:8443" in text and "REPLAY_TEST_KEY" in text


def test_endpoint_host():
    assert endpoint_host("http://127.0.0.1:11434/v1") == "127.0.0.1:11434"
    assert endpoint_host("localhost:8080") == "localhost:8080"
    assert endpoint_host(None) is None
    assert endpoint_host("http://[::1]:8080/v1") == "[::1]:8080"
    assert endpoint_host("http://[::1]/v1") == "[::1]"


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1:11434", "[::1]:8080"])
def test_model_endpoint_host_accepts_host_only(stream, host):
    assert config_for(stream, model_endpoint_host=host).model_endpoint_host == host


@pytest.mark.parametrize(
    "bad", ["http://h/v1", "user:pw@h", "h/v1", "h?key=1", "h#frag", "h 1", "https://h"]
)
def test_model_endpoint_host_rejects_more_than_a_host(stream, bad):
    with pytest.raises(ValueError):
        config_for(stream, model_endpoint_host=bad)


def _rewrite_manifest(run, edit):
    rows = [json.loads(x) for x in run.manifest_path.read_text().splitlines()]
    edit(rows)
    run.manifest_path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_manifest_carries_a_schema_version_and_reads_without_one(stream, tmp_path):
    run = RunDir.create(tmp_path / "r1", config_for(stream), stream)
    assert json.loads(run.manifest_path.read_text().splitlines()[0])["schema_version"] == 1
    _rewrite_manifest(run, lambda rows: rows[0].pop("schema_version"))
    assert run.stream().stream_hash == stream.stream_hash


def test_manifest_with_an_unknown_schema_version_is_rejected(stream, tmp_path):
    run = RunDir.create(tmp_path / "r1", config_for(stream), stream)
    _rewrite_manifest(run, lambda rows: rows[0].update(schema_version=99))
    with pytest.raises(RunDirError, match="schema_version"):
        run.stream()


def test_an_edited_manifest_turn_is_detected(stream, tmp_path):
    run = RunDir.create(tmp_path / "r1", config_for(stream), stream)
    _rewrite_manifest(run, lambda rows: rows[1].update(text=rows[1]["text"] + " edited"))
    with pytest.raises(RunDirError, match="stream_hash"):
        run.stream()


def test_append_rejects_a_turn_outside_the_stream(stream, tmp_path):
    run = RunDir.create(tmp_path / "r1", config_for(stream), stream)
    foreign = record_for(stream.turns[0]).model_copy(update={"turn_id": "other/c/0"})
    with pytest.raises(RunDirError, match="not in the stream"):
        run.append(foreign)
    assert not run.traces_path.exists()


def test_append_reads_the_trace_once(stream, tmp_path, monkeypatch):
    run = RunDir.create(tmp_path / "r1", config_for(stream), stream)
    calls = []
    original = RunDir.records

    def counting(self):
        calls.append(1)
        return original(self)

    monkeypatch.setattr(RunDir, "records", counting)
    for turn in stream.turns[:3]:
        run.append(record_for(turn))
    assert len(calls) == 1
    with pytest.raises(RunDirError, match="already recorded"):
        run.append(record_for(stream.turns[0]))


def test_create_retries_after_a_crash_between_manifest_and_config(stream, tmp_path):
    run = RunDir.create(tmp_path / "r1", config_for(stream), stream)
    run.config_path.unlink()  # the state a crash between the two writes leaves
    again = RunDir.create(tmp_path / "r1", config_for(stream), stream)
    assert again.config().run_id == "r1" and again.stream().stream_hash == stream.stream_hash
    assert not list(again.path.glob("*.tmp"))
