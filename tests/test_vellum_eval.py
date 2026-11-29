"""Vellum eval harness: planning, judge prompts, scoring helpers, instance plumbing.

No network, model or Vellum instance: a tiny in-memory ConvoMem source stands in for
the Hugging Face Hub.
"""

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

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
