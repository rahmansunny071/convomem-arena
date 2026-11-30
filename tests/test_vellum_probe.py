"""The vellum_eval capture/write probe on a hand-made run directory and `.vbundle`.

Synthetic data only: a two-fact plan and a tiny gzip tar shaped like a Vellum backup.
"""

import io
import json
import tarfile
from pathlib import Path

from convomem_arena.vellum_eval.plan import EvalPlan, PlannedQuestion
from convomem_arena.vellum_eval.probe import main, probe_run, read_snapshot

PERSONA = "00000000-0000-0000-0000-000000000000_Test_Owner.json"
CAPTURED_AND_KEPT = ("What is my dog's name?", "Your dog is called Biscuit")
CAPTURED_NOT_KEPT = ("Which city did I move to?", "You moved to Lisbon")
NEVER_CAPTURED = ("What is my favourite tea?", "Your favourite tea is oolong")
PREFERENCE = ("Suggest a weekend plan", "Something outdoors near water")


def question(qid: str, category: str, qa: tuple[str, str]) -> PlannedQuestion:
    return PlannedQuestion(
        id=qid,
        category=category,
        evidence_count=1,
        question=qa[0],
        answer=qa[1],
        evidence_messages=[],
        evidence_conversation_ids=[],
    )


def write_bundle(path: Path, files: dict[str, str]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


BUNDLE_FILES = {
    "manifest.json": "{}",
    "workspace/memory/buffer.md": "- [Nov 1, 9:05 AM] the user has a dog named Biscuit\n- [ ] not an entry\n",
    "workspace/memory/archive/2026-11-01.md": (
        "- [Nov 1, 9:05 AM] the user has a dog named Biscuit\n"
        "- [Nov 1, 10:30 PM] the user moved to Lisbon last spring\n"
    ),
    "workspace/memory/concepts/pets.md": "# Pets\n\nThe dog is Biscuit.\n",
    "workspace/memory/concepts/people/owner.md": "# Owner\n\nLikes hiking.\n",
    "workspace/notes.md": "favourite tea: oolong (not memory, must be ignored)",
}


def make_run(root: Path, build: dict | None, name: str = "run-1") -> Path:
    run = root / "vellum-eval" / name
    run.mkdir(parents=True)
    plan = EvalPlan(
        persona_file=PERSONA,
        persona_role="Test Owner",
        seed=1,
        questions=[
            question("q1", "user_facts", CAPTURED_AND_KEPT),
            question("q2", "changing_facts", CAPTURED_NOT_KEPT),
            question("q3", "user_facts", NEVER_CAPTURED),
            question("q4", "preferences", PREFERENCE),
        ],
        history=[],
    )
    (run / "plan.json").write_text(plan.model_dump_json())
    if build is not None:
        (run / "build.json").write_text(json.dumps(build))
    return run


def test_probe_flags_and_counts(tmp_path):
    bundle = write_bundle(tmp_path / "persona-s1-h0.vbundle", BUNDLE_FILES)
    run = make_run(tmp_path, {"snapshot": str(bundle), "concept_pages": 2})
    assert main([str(run)]) == 0
    result = json.loads((run / "probe.json").read_text())
    flags = {r["question_id"]: (r["in_buffer"], r["in_pages"]) for r in result["questions"]}
    assert flags == {"q1": (True, True), "q2": (True, False), "q3": (False, False)}
    assert result["snapshot"] == "persona-s1-h0.vbundle"
    assert result["reused"] is False
    assert result["counts"] == {
        "buffer_entries": 1,
        "archive_files": 1,
        "archive_entries": 2,
        "pages": 2,
    }
    assert result["categories"]["user_facts"] == {"n": 2, "capture_rate": 0.5, "write_rate": 0.5}
    assert result["categories"]["changing_facts"]["write_rate"] == 0.0
    assert result["overall"]["never_captured"] == 1
    assert result["overall"]["lost_in_consolidation"] == 1


def test_reused_snapshot_is_probed(tmp_path):
    bundle = write_bundle(tmp_path / "reused.vbundle", BUNDLE_FILES)
    run = make_run(tmp_path, {"reused_snapshot": str(bundle)})
    result = probe_run(run)
    assert result["reused"] is True
    assert result["snapshot"] == "reused.vbundle"
    assert len(result["questions"]) == 3


def test_moved_snapshot_is_found_next_to_the_run(tmp_path):
    snaps = tmp_path / "vellum-eval" / "snapshots"
    snaps.mkdir(parents=True)
    write_bundle(snaps / "persona-s1-h0.vbundle", BUNDLE_FILES)
    run = make_run(tmp_path, {"snapshot": "/elsewhere/persona-s1-h0.vbundle"})
    assert probe_run(run)["snapshot"] == "persona-s1-h0.vbundle"


def test_no_snapshot_reports_null(tmp_path):
    for i, build in enumerate([None, {"concept_pages": 0}, {"snapshot": "/missing.vbundle"}]):
        run = make_run(tmp_path, build, name=f"run-{i}")
        assert main([str(run)]) == 0
        result = json.loads((run / "probe.json").read_text())
        assert result["snapshot"] is None
        assert result["questions"] == []
        assert "overall" not in result


def test_probe_json_holds_no_text(tmp_path):
    bundle = write_bundle(tmp_path / "b.vbundle", BUNDLE_FILES)
    run = make_run(tmp_path, {"snapshot": str(bundle)})
    main([str(run)])
    out = (run / "probe.json").read_text().lower()
    for q, a in (CAPTURED_AND_KEPT, CAPTURED_NOT_KEPT, NEVER_CAPTURED, PREFERENCE):
        assert q.lower() not in out
        assert a.lower() not in out
    for word in ("biscuit", "lisbon", "oolong", "hiking"):
        assert word not in out


def test_unsafe_members_are_skipped_and_nothing_is_extracted(tmp_path):
    files = {
        "../workspace/memory/buffer.md": "- the user has a dog named Biscuit\n",
        "/workspace/memory/concepts/abs.md": "Biscuit",
        "workspace/memory/../../evil.md": "Biscuit",
        "workspace/memory/concepts/ok.md": "nothing here",
    }
    bundle = write_bundle(tmp_path / "evil.vbundle", files)
    before = sorted(p.name for p in tmp_path.rglob("*"))
    mem = read_snapshot(bundle)
    assert mem.buffer == ""
    assert list(mem.pages) == ["memory/concepts/ok.md"]
    assert sorted(p.name for p in tmp_path.rglob("*")) == before
    assert not (tmp_path.parent / "evil.md").exists()


def test_missing_plan_is_skipped(tmp_path, capsys):
    assert main([str(tmp_path)]) == 1
    assert "no plan.json" in capsys.readouterr().out


def test_corrupt_bundle_is_skipped(tmp_path, capsys):
    bad = tmp_path / "bad.vbundle"
    bad.write_bytes(b"not a tar")
    run = make_run(tmp_path, {"snapshot": str(bad)})
    assert main([str(run)]) == 1
    assert "unreadable snapshot" in capsys.readouterr().out
