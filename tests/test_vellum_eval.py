"""Vellum eval harness: planning, judge prompts, scoring helpers, instance plumbing.

No network, model or Vellum instance: a tiny in-memory ConvoMem source stands in for
the Hugging Face Hub.
"""

import json
import os
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import convomem_arena.vellum_eval.instance as instance_module
from convomem_arena.data import EVIDENCE_ROOT, FILLER_ROOT
from convomem_arena.vellum_eval.instance import VellumInstance, reply_text
from convomem_arena.vellum_eval.judge import judge_prompt
from convomem_arena.vellum_eval.plan import DAY_MS, build_plan, import_payload
from convomem_arena.vellum_eval.run import contains_answer, key_terms

PERSONA = "00000000-0000-0000-0000-000000000000_Test_Owner.json"


def conv(cid, *texts):
    msgs = [
        {"speaker": "User" if i % 2 == 0 else "Assistant", "text": t} for i, t in enumerate(texts)
    ]
    return {"id": cid, "messages": msgs}


class FakeSource:
    def __init__(self):
        self.files = {
            f"{EVIDENCE_ROOT}/user_evidence/1_evidence/{PERSONA}": {
                "evidence_items": [
                    {
                        "question": "What is my shop called?",
                        "answer": "Aether Pets",
                        "message_evidences": [{"text": "My shop is Aether Pets."}],
                        "conversations": [conv("u1", "My shop is Aether Pets.", "Nice!")],
                    },
                    {
                        "question": "Where do I live?",
                        "answer": "Denver",
                        "message_evidences": [{"text": "I live in Denver."}],
                        "conversations": [conv("u2", "I live in Denver.", "Got it.")],
                    },
                ]
            },
            f"{EVIDENCE_ROOT}/changing_evidence/2_evidence/{PERSONA}": {
                "evidence_items": [
                    {
                        "question": "When does the walker come?",
                        "answer": "9:30 AM",
                        "message_evidences": [
                            {"text": "Walker at 8 AM."},
                            {"text": "Walker now 9:30 AM."},
                        ],
                        "conversations": [
                            conv("c1", "Walker at 8 AM.", "ok"),
                            conv("c2", "Walker now 9:30 AM.", "ok"),
                        ],
                    },
                ]
            },
            f"{FILLER_ROOT}/{PERSONA}": {
                "evidence_items": [
                    {"conversations": [conv(f"f{i}", f"filler {i}", "ok") for i in range(10)]}
                ]
            },
        }

    def list_files(self, folder):
        return sorted(p.rsplit("/", 1)[1] for p in self.files if p.rsplit("/", 1)[0] == folder)

    def read_json(self, path):
        return self.files[path]


def test_plan_merges_one_history_and_keeps_changing_order():
    plan = build_plan(
        PERSONA,
        per_category=2,
        history_size=8,
        seed=3,
        categories=["user_facts", "changing_facts"],
        now_ms=100 * DAY_MS,
        source=FakeSource(),
    )
    assert {q.category for q in plan.questions} == {"user_facts", "changing_facts"}
    assert len(plan.questions) == 3
    ids = [h.id for h in plan.history]
    assert len(ids) == 8 and len(set(ids)) == 8
    assert {"u1", "u2", "c1", "c2"} <= set(ids)
    assert ids.index("c1") < ids.index("c2")  # the later fact stays later
    times = [h.created_at_ms for h in plan.history]
    assert times == sorted(times) and times[-1] < 100 * DAY_MS
    assert sum(h.is_evidence for h in plan.history) == 4
    assert plan.persona_role == "Test Owner"


def test_plan_is_deterministic_per_seed():
    a = build_plan(PERSONA, history_size=6, seed=1, now_ms=0, source=FakeSource())
    b = build_plan(PERSONA, history_size=6, seed=1, now_ms=0, source=FakeSource())
    assert a.model_dump() == b.model_dump()


def test_import_payload_shape():
    plan = build_plan(
        PERSONA,
        history_size=5,
        seed=0,
        now_ms=10 * DAY_MS,
        categories=["user_facts"],
        source=FakeSource(),
    )
    payload = import_payload(plan)
    first = payload["conversations"][0]
    assert first["sourceKey"] == f"convomem:{plan.history[0].id}"
    assert [m["role"] for m in first["messages"]] == ["user", "assistant"]
    assert first["messages"][1]["createdAt"] > first["messages"][0]["createdAt"]


def test_judge_prompts_are_the_official_ones_filled_in():
    p = judge_prompt(
        category="changing_facts",
        evidence_count=2,
        question="Q?",
        answer="9:30 AM",
        response="R",
        evidence_messages=["a", "b"],
    )
    assert "9:30 AM" in p and "{answer}" not in p and "RIGHT" in p
    rubric = judge_prompt(
        category="preferences",
        evidence_count=1,
        question="Q?",
        answer="must recommend Rover",
        response="R",
        evidence_messages=["x"],
    )
    assert "must recommend Rover" in rubric


def test_answer_matching_helpers():
    assert key_terms("The vendor is Staples Business Advantage.") == [
        "vendor",
        "staples",
        "business",
        "advantage",
    ]
    assert contains_answer("we use staples business advantage", "Staples Business Advantage")
    assert not contains_answer("we use fedex", "Staples Business Advantage")
    assert contains_answer("save $500 each month", "$500")
    # Words the question already contains don't count as evidence of the answer.
    q = "What is our go-to spot for a casual weeknight dinner?"
    gold = "Your go-to spot for a casual weeknight dinner is Siam Spice."
    assert key_terms(gold, q) == ["siam", "spice"]
    assert contains_answer("we love siam spice on tuesdays", gold, question=q)


def _on(monkeypatch, sysname: str) -> None:
    """Pretend to run on `sysname`: the CLI's socket rule depends on the platform."""
    real = os.uname()
    fake = SimpleNamespace(**{f: getattr(real, f) for f in ("nodename", "release", "machine")})
    fake.sysname = sysname
    monkeypatch.setattr(instance_module.os, "uname", lambda: fake)


def test_socket_dir_follows_the_cli_rule(monkeypatch):
    inst = VellumInstance("a", Path("/src"))
    long_ws = Path("/w/" + "x" * 120)
    _on(monkeypatch, "Darwin")
    monkeypatch.setattr(VellumInstance, "workspace", property(lambda self: Path("/w/ws")))
    assert inst.ipc_socket_dir == Path("/w/ws")  # short enough: the socket stays in the workspace
    monkeypatch.setattr(VellumInstance, "workspace", property(lambda self: long_ws))
    assert inst.ipc_socket_dir.name.startswith("vellum-ipc-")  # too long on macOS: hashed tmp dir
    _on(monkeypatch, "Linux")
    assert inst.ipc_socket_dir == long_ws  # the hashed dir is a macOS-only rule


def test_env_drops_inherited_instance_vars(monkeypatch):
    monkeypatch.setenv("VELLUM_WORKSPACE_DIR", "/other/workspace")
    monkeypatch.setenv("ASSISTANT_IPC_SOCKET_DIR", "/other/sock")
    inst = VellumInstance("mine", Path("/src"))
    daemon_env = inst._env(for_daemon=True)
    assert "VELLUM_WORKSPACE_DIR" not in daemon_env
    assert "ASSISTANT_IPC_SOCKET_DIR" not in daemon_env
    cli_env = inst._env()
    assert cli_env["VELLUM_WORKSPACE_DIR"].endswith("/assistants/mine/.vellum/workspace")
    assert cli_env["ASSISTANT_IPC_SOCKET_DIR"] != "/other/sock"


def test_reply_text_reads_the_root_span():
    trace = {
        "spans": [
            {
                "parent_span_id": "",
                "attributes": {"mlflow.spanOutputs": json.dumps({"reply": "640 dollars"})},
            },
            {"parent_span_id": "abc", "attributes": {"mlflow.spanOutputs": json.dumps({"x": 1})}},
        ]
    }
    assert reply_text(trace) == "640 dollars"


def test_persona_split_is_stable_and_respects_the_fraction():
    from convomem_arena.data import persona_split

    names = [f"{i:04d}-uuid_Role_{i}.json" for i in range(400)]
    first = [persona_split(n) for n in names]
    assert first == [persona_split(n) for n in names]
    share = first.count("test") / len(first)
    assert 0.2 < share < 0.4
    # pinned values: changing the hash would silently move held-out personas into dev
    for n in ["0006-uuid_Role_6.json", "0007-uuid_Role_7.json", "0010-uuid_Role_10.json"]:
        assert persona_split(n) == "test"
    for n in ["0000-uuid_Role_0.json", "0001-uuid_Role_1.json", "0002-uuid_Role_2.json"]:
        assert persona_split(n) == "dev"
    assert persona_split(names[0], test_fraction=0.0) == "dev"
    assert persona_split(names[0], test_fraction=1.0) == "test"


def test_personas_and_pick_persona_follow_the_split():
    import pytest

    from convomem_arena.data import persona_split
    from convomem_arena.vellum_eval.run import personas, pick_persona

    source = FakeSource()
    split = persona_split(PERSONA)
    other = "test" if split == "dev" else "dev"
    assert personas(source, split) == [PERSONA]
    assert personas(source, other) == []
    assert personas(source, "all") == [PERSONA]
    assert pick_persona(source, "Test_Owner", split) == PERSONA
    with pytest.raises(SystemExit, match="split"):
        pick_persona(source, "Test_Owner", other)


def test_parse_categories():
    import pytest

    from convomem_arena.vellum_eval.run import parse_categories

    assert parse_categories(None) is None
    assert parse_categories("changing_facts, abstention") == ["changing_facts", "abstention"]
    with pytest.raises(SystemExit, match="unknown"):
        parse_categories("changing_facts,nope")


def test_summary_counts_only_judged_answers():
    from convomem_arena.vellum_eval.run import SUMMARY_SCHEMA, summarize

    plan = build_plan(PERSONA, per_category=2, history_size=6, seed=1, source=FakeSource())
    scores = [
        {"question_id": "a", "category": "user_facts", "right": True},
        {"question_id": "b", "category": "user_facts", "right": False},
        {"question_id": "c", "category": "changing_facts", "error": "timeout"},
    ]
    summary = summarize(plan, scores, {"judge_model": "fake"})
    assert summary["schema"] == SUMMARY_SCHEMA
    assert summary["categories"]["user_facts"] == {"n": 2, "right": 1, "errors": 0, "accuracy": 0.5}
    assert summary["categories"]["changing_facts"] == {
        "n": 0,
        "right": 0,
        "errors": 1,
        "accuracy": None,
    }
    assert summary["overall"] == {"n": 2, "right": 1, "accuracy": 0.5}
    assert summary["persona_file"] == PERSONA and summary["judge_model"] == "fake"
    assert "question" not in json.dumps(summary).lower().replace("question_id", "")


def test_cli_lists_personas_from_a_local_dataset(capsys):
    from convomem_arena.vellum_eval.run import main

    root = Path(__file__).parent / "fixtures" / "local_dataset"
    main(["--source", ".", "--instance", "x", "--local-root", str(root), "--list-personas"])
    assert capsys.readouterr().out.split() == ["me.json"]


def test_cli_refuses_a_folder_without_core_benchmark(tmp_path):
    import pytest

    from convomem_arena.vellum_eval.run import main

    with pytest.raises(SystemExit, match="core_benchmark"):
        main(["--source", ".", "--instance", "x", "--local-root", str(tmp_path), "--list-personas"])


def test_restore_puts_the_live_pid_files_back(monkeypatch, tmp_path):
    inst = VellumInstance("a", Path("/src"))
    monkeypatch.setattr(VellumInstance, "workspace", property(lambda self: tmp_path))
    me = str(os.getpid())
    (tmp_path / "vellum.pid").write_text(me)
    (tmp_path / "worker.pid").write_text("999999999")  # already dead before the restore

    def vellum(*a, **kw):
        # The bundle's stale PID files land over the live ones.
        (tmp_path / "vellum.pid").write_text("999999998")
        (tmp_path / "monitoring.pid").write_text("999999997")
        return ""

    monkeypatch.setattr(inst, "vellum", vellum)
    monkeypatch.setattr(inst, "wait_healthy", lambda: None)
    monkeypatch.setattr(inst, "_settle", lambda: None)
    monkeypatch.setattr(inst, "restart_memory_worker", lambda: None)
    inst.restore(Path("/b/x.vbundle"))
    assert (tmp_path / "vellum.pid").read_text() == me
    assert not (tmp_path / "monitoring.pid").exists()
    assert not (tmp_path / "worker.pid").exists()


def test_restore_restarts_the_memory_worker(monkeypatch):
    inst = VellumInstance("a", Path("/src"))
    calls = []
    monkeypatch.setattr(inst, "vellum", lambda *a, **kw: calls.append(("vellum", *a)) or "")
    monkeypatch.setattr(inst, "wait_healthy", lambda: calls.append(("healthy",)))
    status = iter(
        ["Memory worker process is running (PID 7)", "Memory worker process is not running"]
    )
    monkeypatch.setattr(time, "sleep", lambda s: None)

    def assistant(*a, **kw):
        calls.append(a)
        return next(status) if a[-1] == "status" else ""

    monkeypatch.setattr(inst, "assistant", assistant)
    monkeypatch.setattr(inst, "_settle", lambda: None)
    inst.restore(Path("/b/x.vbundle"))
    assert calls[0][:2] == ("vellum", "restore") and calls[1] == ("healthy",)
    # after the restore is healthy, the worker restarts so it opens the restored databases;
    # `start` waits until the old process has exited (stop only signals it)
    assert calls[2:] == [
        ("memory", "worker", "stop"),
        ("memory", "worker", "status"),
        ("memory", "worker", "status"),
        ("memory", "worker", "start"),
    ]
    calls.clear()
    monkeypatch.setattr(inst, "assistant", lambda *a, **kw: calls.append(a) or "")
    inst.rebuild_memory_index()
    assert calls == [("memory", "v3", "rebuild-index")]


def _reset_instance(monkeypatch, tmp_path, qdrant_states):
    inst = VellumInstance("a", Path("/src"))
    ws = tmp_path / "ws"
    q = ws / "data" / "qdrant"
    (q / "collections").mkdir(parents=True)
    (q / "bin").mkdir()
    (q / "bin" / "qdrant").write_text("binary")
    (q / "qdrant.pid").write_text("1")
    (ws / "memory").mkdir()
    (ws / "data" / "db").mkdir()
    with sqlite3.connect(ws / "data" / "db" / "assistant.db") as con:
        con.execute("CREATE TABLE memory_checkpoints (key TEXT PRIMARY KEY, value TEXT)")
        con.executemany(
            "INSERT INTO memory_checkpoints VALUES (?, ?)",
            [
                ("lexical:messages:backfill_complete", "1"),
                ("lexical:messages:last_id", "m"),
                ("step:other", "1"),
            ],
        )
    monkeypatch.setattr(VellumInstance, "workspace", property(lambda self: ws))
    calls = []

    def vellum(*a, **kw):
        calls.append(("vellum", a[0], (q / "collections").exists()))
        return ""

    states = iter(qdrant_states)
    monkeypatch.setattr(inst, "vellum", vellum)
    monkeypatch.setattr(inst, "qdrant_running", lambda: next(states))
    monkeypatch.setattr(inst, "wait_healthy", lambda: calls.append(("healthy",)))
    monkeypatch.setattr(inst, "restart_memory_worker", lambda: calls.append(("worker",)))
    jobs = iter([2, 0])
    monkeypatch.setattr(inst, "pending_memory_jobs", lambda: next(jobs))
    monkeypatch.setattr(time, "sleep", lambda s: calls.append(("wait",)))
    monkeypatch.setattr(inst, "rebuild_memory_index", lambda: calls.append(("rebuild",)))
    return inst, ws, calls


def test_reset_vector_index_order_and_removal(monkeypatch, tmp_path):
    inst, ws, calls = _reset_instance(monkeypatch, tmp_path, [False, False, True])
    inst.reset_vector_index()
    assert calls == [
        ("vellum", "sleep", True),
        ("vellum", "wake", False),  # removed while the instance was stopped
        ("healthy",),
        ("worker",),
        ("wait",),  # Qdrant not up yet
        ("wait",),  # one memory job pending
        ("rebuild",),
    ]
    q = ws / "data" / "qdrant"
    assert (ws / "memory").is_dir() and (q / "bin" / "qdrant").read_text() == "binary"
    assert not (q / "qdrant.pid").exists()
    with sqlite3.connect(ws / "data" / "db" / "assistant.db") as con:
        keys = [k for (k,) in con.execute("SELECT key FROM memory_checkpoints")]
    assert keys == ["step:other"]  # the lexical backfill re-runs on start


def test_reset_vector_index_refuses_a_live_qdrant_and_a_dead_one(monkeypatch, tmp_path):
    inst, ws, _calls = _reset_instance(monkeypatch, tmp_path / "a", [True])
    with pytest.raises(RuntimeError, match="still runs"):
        inst.reset_vector_index()
    assert (ws / "data" / "qdrant" / "collections").is_dir()
    inst, ws, _calls = _reset_instance(monkeypatch, tmp_path / "b", [False] * 100)
    t = iter(range(0, 10_000, 100))
    monkeypatch.setattr(time, "time", lambda: next(t))
    with pytest.raises(RuntimeError, match="did not start"):
        inst.reset_vector_index()


def test_qdrant_running_reads_the_pid_file(monkeypatch, tmp_path):
    inst = VellumInstance("a", Path("/src"))
    monkeypatch.setattr(VellumInstance, "workspace", property(lambda self: tmp_path))
    assert not inst.qdrant_running()
    (tmp_path / "data" / "qdrant").mkdir(parents=True)
    (tmp_path / "data" / "qdrant" / "qdrant.pid").write_text(str(os.getpid()))
    assert inst.qdrant_running()


def test_reset_vector_index_refuses_a_symlinked_index(monkeypatch, tmp_path):
    inst = VellumInstance("a", Path("/src"))
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    other = tmp_path / "elsewhere"
    other.mkdir()
    (ws / "data" / "qdrant").symlink_to(other)
    monkeypatch.setattr(VellumInstance, "workspace", property(lambda self: ws))
    monkeypatch.setattr(inst, "vellum", lambda *a, **kw: pytest.fail("must not stop the instance"))
    with pytest.raises(RuntimeError, match="not the instance's own"):
        inst.reset_vector_index()
    assert other.is_dir()


class _BuildInstance:
    workspace = Path("/nonexistent-ws")

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def record(*a, **kw):
            self.calls.append(name)
            return {
                "import_history": {},
                "conversation_id_for_key": "c1",
                "run_retrospective_sweep": {"wanted": 1, "done": 1},
                "consolidate": {},
                "concept_pages": {},
                "backup": Path("/x.vbundle"),
            }.get(name)

        return record


def test_build_resets_the_index_after_restore_and_before_retrospectives(tmp_path):
    from convomem_arena.vellum_eval.run import stage_build

    plan = build_plan(PERSONA, per_category=1, history_size=4, seed=0, source=FakeSource())
    args = SimpleNamespace(reuse_snapshot=False, baseline="/b.vbundle", no_snapshot=False)
    inst = _BuildInstance()
    build = stage_build(inst, plan, tmp_path / "run", args)
    order = [c for c in inst.calls if c != "config_set"]
    assert order[:3] == ["restore", "reset_vector_index", "import_history"]
    assert order.index("reset_vector_index") < order.index("run_retrospective_sweep")
    assert build["vector_index"] == "reset"
    snap = tmp_path / "snapshots"
    snap.mkdir()
    name = f"{PERSONA.removesuffix('.json')}-s0-h{len(plan.history)}.vbundle"
    (snap / name).write_text("x")
    inst = _BuildInstance()
    args.reuse_snapshot = True
    assert stage_build(inst, plan, tmp_path / "run", args)["vector_index"] == "reset"
    assert inst.calls[:2] == ["restore", "reset_vector_index"]


def test_restore_settles_first_and_retries_a_server_error_once(monkeypatch, tmp_path):
    inst = VellumInstance("a", Path("/src"))
    monkeypatch.setattr(VellumInstance, "workspace", property(lambda self: tmp_path))
    calls = []
    monkeypatch.setattr(inst, "_settle", lambda: calls.append("settle"))
    monkeypatch.setattr(inst, "wait_healthy", lambda: None)
    monkeypatch.setattr(inst, "restart_memory_worker", lambda: None)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    answers = iter(
        [RuntimeError('restore failed (1): Import failed (503): {"status":"starting"}'), ""]
    )

    def vellum(*a, **kw):
        calls.append("restore")
        got = next(answers)
        if isinstance(got, Exception):
            raise got
        return got

    monkeypatch.setattr(inst, "vellum", vellum)
    inst.restore(Path("/b/x.vbundle"))
    assert calls == ["settle", "restore", "settle", "restore"]

    calls.clear()
    monkeypatch.setattr(
        inst, "vellum", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("bad bundle"))
    )
    with pytest.raises(RuntimeError, match="bad bundle"):
        inst.restore(Path("/b/x.vbundle"))


def test_settle_never_blocks_on_a_busy_or_missing_database(monkeypatch):
    inst = VellumInstance("a", Path("/src"))

    def asleep(timeout_s):
        raise TimeoutError("down")

    monkeypatch.setattr(inst, "wait_healthy", asleep)
    inst._settle()  # an asleep assistant doesn't block the restore
    monkeypatch.setattr(inst, "wait_healthy", lambda timeout_s: None)

    def busy(timeout_s):
        raise TimeoutError("still pending")

    monkeypatch.setattr(inst, "wait_memory_idle", busy)
    inst._settle()
    monkeypatch.setattr(
        inst,
        "wait_memory_idle",
        lambda timeout_s: (_ for _ in ()).throw(sqlite3.OperationalError("no db")),
    )
    inst._settle()
