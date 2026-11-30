"""Offline tests for the replay backend guards: no external network, no optional library."""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from test_replay_backends import FakeChat, no_sleep, run_memory
from test_replay_stream import PERSONA, FakeSource

from convomem_arena.judge_client import JudgeEndpoint
from convomem_arena.replay import cli, guards
from convomem_arena.replay.backends import get_backend
from convomem_arena.replay.backends.policies import get_policy
from convomem_arena.replay.driver import replay
from convomem_arena.replay.guards import (
    GuardError,
    assert_allowed_endpoint,
    assert_telemetry_off,
    check_forced_tool_choice,
    force_telemetry_off,
    import_optional,
    redirect_home,
    rollout_workdir,
)
from convomem_arena.replay.harnesses.memory import EndpointChat, MemoryAugmentedHarness
from convomem_arena.replay.stream import load_stream
from convomem_arena.replay.trace import Component, RunConfig, RunDir


def fake_resolve(table):
    def resolve(host, port):
        if host not in table:
            raise OSError("no such host")
        return [(0, 0, 0, "", (addr, 0)) for addr in table[host]]

    return resolve


TABLE = {
    "localhost": ["127.0.0.1", "::1"],
    "local.example": ["127.0.0.5"],
    "public.example": ["93.184.216.34"],
    "mixed.example": ["127.0.0.1", "93.184.216.34"],
}


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:11434/v1",
        "http://127.0.0.2/v1",
        "http://[::1]:8080/v1",
        "http://[::ffff:127.0.0.1]/v1",
        "https://localhost/v1",
        "http://LOCALHOST:1/v1",
        "http://local.example/v1",
    ],
)
def test_loopback_endpoints_are_allowed(url):
    assert_allowed_endpoint(url, resolve=fake_resolve(TABLE))


@pytest.mark.parametrize(
    "url",
    [
        "http://public.example/v1",
        "http://mixed.example/v1",
        "http://unresolvable.example/v1",
        "http://127.0.0.1@public.example/v1",
        "http://user:pw@127.0.0.1/v1",
        "http://8.8.8.8/v1",
        "http://10.0.0.5/v1",
        "file:///etc/passwd",
        "ftp://127.0.0.1/",
        "127.0.0.1:11434/v1",
        "http://127.0.0.1:notaport/v1",
        "http:///v1",
    ],
)
def test_other_endpoints_are_refused(url):
    with pytest.raises(GuardError):
        assert_allowed_endpoint(url, resolve=fake_resolve(TABLE))


def test_resolver_failure_is_a_guard_error_not_an_oserror():
    def boom(host, port):
        raise __import__("socket").gaierror("nope")

    with pytest.raises(GuardError, match="resolved"):
        assert_allowed_endpoint("http://gone.example/v1", resolve=boom)


@pytest.mark.parametrize(
    "allow, url",
    [
        (["Public.Example"], "http://public.example:9/v1"),
        (["public.example:8080"], "http://public.example/v1"),
        (["[2001:db8::1]"], "http://[2001:db8::1]:80/v1"),
        (["2001:db8::1"], "http://[2001:db8::1]/v1"),
        (["[2001:db8::1]:80"], "http://[2001:DB8::1]/v1"),
    ],
)
def test_allow_host_matches_case_insensitively_with_or_without_brackets(allow, url):
    with pytest.raises(GuardError):
        assert_allowed_endpoint(url, resolve=fake_resolve(TABLE))
    assert_allowed_endpoint(url, allow, resolve=fake_resolve(TABLE))


def test_allow_host_does_not_allow_other_hosts():
    with pytest.raises(GuardError):
        assert_allowed_endpoint("http://other.example/v1", ["public.example"])


def test_endpoint_chat_checks_at_construction_and_on_every_call(monkeypatch):
    with pytest.raises(GuardError):
        EndpointChat(JudgeEndpoint(base_url="http://93.184.216.34/v1"))
    chat = EndpointChat(JudgeEndpoint(), lambda e, p: "ok")
    assert asyncio.run(chat.reply("p")) == "ok"
    chat.endpoint = JudgeEndpoint(base_url="http://93.184.216.34/v1")
    with pytest.raises(GuardError):  # not a retried TransportError
        asyncio.run(chat.reply("p"))
    EndpointChat(JudgeEndpoint(base_url="http://93.184.216.34/v1"), allow_hosts=["93.184.216.34"])


# telemetry


def test_flags_are_set_and_asserted(monkeypatch):
    with pytest.raises(GuardError, match="MEM0_TELEMETRY"):
        assert_telemetry_off()
    force_telemetry_off()
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert_telemetry_off()
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    with pytest.raises(GuardError, match="LANGCHAIN_TRACING_V2"):
        assert_telemetry_off()


def test_force_overrides_a_flag_that_was_on(monkeypatch):
    monkeypatch.setenv("MEM0_TELEMETRY", "True")
    force_telemetry_off()
    assert_telemetry_off()


@pytest.fixture
def stream():
    return load_stream(FakeSource(), PERSONA, history_size=5)


def config_for(stream, path, backend):
    return RunConfig(
        run_id=path.name,
        harness=Component(name="memory", version="1"),
        backend=Component(name=backend.name, version=backend.version),
        write_policy="every_turn",
        retrieval_mode="topk",
        stream=stream.params,
        stream_hash=stream.stream_hash,
        dataset_revision=stream.dataset_revision,
        convomem_arena_version="test",
    )


def test_start_forces_flags_so_the_direct_api_path_works(stream, tmp_path):
    run_memory(stream, tmp_path / "r")
    assert_telemetry_off()


class FlagFlippingBackend:
    name = "flip"
    version = "1"

    def reset(self, run):
        os.environ["MEM0_TELEMETRY"] = "True"

    def update(self, turn, reply):
        return []

    def search(self, query, k):
        return []

    def snapshot(self):
        return []


def test_a_backend_that_turns_a_flag_on_refuses_to_start(stream, tmp_path):
    backend = FlagFlippingBackend()
    harness = MemoryAugmentedHarness(FakeChat(), backend, get_policy("every_turn"))
    with pytest.raises(GuardError, match="MEM0_TELEMETRY"):
        asyncio.run(
            replay(harness, stream, tmp_path / "r", config_for(stream, tmp_path / "r", backend))
        )
    assert "HOME" in os.environ and ".home" not in os.environ["HOME"]


# workdir and home


def test_rollout_workdir_is_fresh_and_never_shared(tmp_path):
    a = rollout_workdir(tmp_path / "a", resumed=False)
    b = rollout_workdir(tmp_path / "b", resumed=False)
    assert a != b and a.is_dir() and a.parent.name == "a"
    (a / "f").write_text("x")
    with pytest.raises(GuardError, match="not empty"):
        rollout_workdir(tmp_path / "a", resumed=False)
    assert rollout_workdir(tmp_path / "a", resumed=True) == a


def test_non_empty_workdir_leaves_no_run_directory(stream, tmp_path):
    (tmp_path / "r" / "work").mkdir(parents=True)
    (tmp_path / "r" / "work" / "stale").write_text("x")
    backend = get_backend("bm25")
    harness = MemoryAugmentedHarness(FakeChat(), backend, get_policy("every_turn"))
    with pytest.raises(GuardError):
        asyncio.run(
            replay(harness, stream, tmp_path / "r", config_for(stream, tmp_path / "r", backend))
        )
    assert not (tmp_path / "r" / "config.json").exists()


def test_redirect_home_sets_and_restores(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", "/somewhere")
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    with redirect_home(tmp_path) as home:
        assert Path.home() == home and home.parent == tmp_path
        assert os.environ["XDG_CACHE_HOME"].startswith(str(tmp_path))
    assert os.environ["HOME"] == "/somewhere" and "XDG_CACHE_HOME" not in os.environ


class HomeWritingBackend:
    name = "home"
    version = "1"

    def __init__(self):
        self.seen_homes = []

    def reset(self, run):
        self.seen_homes.append(Path.home())

    def update(self, turn, reply):
        (Path.home() / ".libstore").write_text(turn.id)
        return []

    def search(self, query, k):
        self.seen_homes.append(Path.home())
        return []

    def snapshot(self):
        return []


def test_a_library_default_home_store_lands_under_work(stream, tmp_path, monkeypatch):
    real_home = tmp_path / "realhome"
    real_home.mkdir()
    monkeypatch.setenv("HOME", str(real_home))
    backend = HomeWritingBackend()
    harness = MemoryAugmentedHarness(FakeChat(), backend, get_policy("every_turn"))
    run = tmp_path / "r"
    asyncio.run(replay(harness, stream, run, config_for(stream, run, backend), sleep=no_sleep))
    assert (run / "work" / ".home" / ".libstore").exists()
    assert list(real_home.iterdir()) == []
    assert os.environ["HOME"] == str(real_home)
    # reset, update, search (turns) and the end-of-run probes all ran inside the redirect
    assert all(h == run / "work" / ".home" for h in backend.seen_homes)
    assert len(backend.seen_homes) > 2


# optional imports


def test_import_optional_names_the_extra():
    with pytest.raises(GuardError) as err:
        import_optional("no_such_library_xyz", "replay-mem0")
    assert str(err.value) == (
        "no_such_library_xyz is not installed; install the extra: "
        "pip install 'convomem-arena[replay-mem0]'"
    )
    assert "\n" not in str(err.value)


def test_import_optional_captures_noise_and_forces_telemetry_off(tmp_path, capsys, monkeypatch):
    (tmp_path / "noisy_lib.py").write_text(
        "import os, sys, warnings\n"
        "print('banner')\nprint('err', file=sys.stderr)\n"
        "warnings.warn('deprecated')\n"
        "SEEN = os.environ.get('MEM0_TELEMETRY')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    module = import_optional("noisy_lib", "x")
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""
    assert module.SEEN == "False"
    sys.modules.pop("noisy_lib", None)


def test_importing_replay_imports_no_optional_library():
    code = (
        "import sys, convomem_arena.replay, convomem_arena.replay.cli, "
        "convomem_arena.replay.guards, convomem_arena.replay.backends\n"
        "bad = [m for m in ('mem0', 'langmem', 'langchain', 'langsmith', 'fastembed') "
        "if m in sys.modules]\n"
        "print(bad)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


# forced tool_choice


def make_server(mode: str):
    seen: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            forced = body["tool_choice"]["function"]["name"]
            call = {"type": "function", "function": {"name": forced, "arguments": '{"value": 1}'}}
            if mode == "honour":
                message = {"role": "assistant", "content": None, "tool_calls": [call]}
            elif mode == "ignore":
                message = {"role": "assistant", "content": "Sure, recorded."}
            elif mode == "wrong":
                other = {"type": "function", "function": {"name": "x", "arguments": "{}"}}
                message = {"role": "assistant", "tool_calls": [other]}
            else:
                message = {"role": "assistant", "tool_calls": [call, call]}
            data = json.dumps({"choices": [{"message": message}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


@pytest.fixture
def serve():
    servers = []

    def start(mode):
        server, seen = make_server(mode)
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}/v1", seen

    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def test_forced_tool_choice_passes_when_honoured(serve):
    url, seen = serve("honour")
    result = check_forced_tool_choice(url, "m")
    assert result.ok
    assert seen[0]["tool_choice"]["function"]["name"] == guards.TOOL_NAME
    assert len(seen[0]["tools"]) == 1


@pytest.mark.parametrize("mode", ["ignore", "wrong", "two"])
def test_forced_tool_choice_fails_with_a_hint(serve, mode):
    url, _ = serve(mode)
    result = check_forced_tool_choice(url, "m")
    assert not result.ok and "tool_choice" in result.message


def test_forced_tool_choice_refuses_a_remote_endpoint_before_any_request():
    def post(*a):
        raise AssertionError("no request may be sent")

    with pytest.raises(GuardError):
        check_forced_tool_choice("http://93.184.216.34/v1", "m", post=post)


def test_forced_tool_choice_reports_a_connection_failure():
    result = check_forced_tool_choice("http://127.0.0.1:9/v1", "m", timeout=2)
    assert not result.ok and "request failed" in result.message


def test_require_forced_tool_choice_checks_once(monkeypatch):
    calls = []

    def fake(base_url, model, api_key_var=None, allow_hosts=()):
        calls.append(base_url)
        return guards.ToolChoiceResult(True, "ok")

    monkeypatch.setattr(guards, "check_forced_tool_choice", fake)
    monkeypatch.setattr(guards, "_CHECKED", {})
    guards.require_forced_tool_choice("http://127.0.0.1:1/v1", "m")
    guards.require_forced_tool_choice("http://127.0.0.1:1/v1", "m")
    assert calls == ["http://127.0.0.1:1/v1"]


def test_check_endpoint_command_exit_codes(serve, capsys):
    url, _ = serve("honour")
    cli.main(["check-endpoint", "--base-url", url, "--model", "m"])
    assert capsys.readouterr().out.startswith("pass")
    url, _ = serve("ignore")
    with pytest.raises(SystemExit) as err:
        cli.main(["check-endpoint", "--base-url", url, "--model", "m"])
    assert err.value.code == 1 and "fail" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="loopback"):
        cli.main(["check-endpoint", "--base-url", "http://93.184.216.34/v1", "--model", "m"])


# CLI wiring


def memory_args(tmp_path, *extra):
    return cli.build_parser().parse_args(
        ["run", "--persona", "x", "--local-root", str(tmp_path), "--harness", "memory", *extra]
    )


def test_run_refuses_a_remote_chat_endpoint_unless_allowed(tmp_path, monkeypatch, stream):
    monkeypatch.setattr(cli, "stream_from_args", lambda args: stream)
    monkeypatch.setattr(cli, "arena_version", lambda: "test")
    remote = ["--backend", "bm25", "--chat-base-url", "http://93.184.216.34/v1"]
    with pytest.raises(SystemExit, match="--allow-host"):
        cli.cmd_run(memory_args(tmp_path, *remote))
    monkeypatch.setattr(
        "convomem_arena.replay.harnesses.memory.EndpointChat.reply",
        lambda self, prompt: _async("ok"),
    )
    out = tmp_path / "run"
    cli.cmd_run(
        memory_args(tmp_path, *remote, "--allow-host", "93.184.216.34", "--run-dir", str(out))
    )
    options = RunDir(out).config().options
    assert options["allow_hosts"] == ["93.184.216.34"] and options["telemetry"] == "off"


async def _async(value):
    return value


def test_allow_host_with_another_harness_is_a_cli_error(tmp_path, monkeypatch, stream):
    monkeypatch.setattr(cli, "stream_from_args", lambda args: stream)
    args = cli.build_parser().parse_args(
        ["run", "--persona", "x", "--local-root", str(tmp_path), "--harness", "echo"]
        + ["--allow-host", "h"]
    )
    with pytest.raises(SystemExit, match="--allow-host"):
        cli.cmd_run(args)


class RemoteBackend:
    name = "remote"
    version = "1"
    endpoints = ("http://93.184.216.34/v1",)


def test_backend_endpoints_are_checked(tmp_path, monkeypatch, stream):
    monkeypatch.setattr(cli, "stream_from_args", lambda args: stream)
    monkeypatch.setattr(cli, "get_backend", lambda name, **kw: RemoteBackend())
    with pytest.raises(SystemExit, match="93.184.216.34"):
        cli.cmd_run(memory_args(tmp_path, "--backend", "remote"))
