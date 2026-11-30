"""Offline tests for the replay stream: turn ids, order, evidence labels."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from convomem_arena.data import EVIDENCE_ROOT, FILLER_ROOT, LocalSource
from convomem_arena.replay import cli
from convomem_arena.replay.stream import load_stream

PERSONA = "0000_Test_Owner.json"
FIXTURE = Path(__file__).parent / "fixtures" / "local_dataset"


def conv(cid: str, *messages: tuple[str, str]) -> dict:
    return {"id": cid, "messages": [{"speaker": s, "text": t} for s, t in messages]}


class FakeSource:
    def __init__(self, extra_items: list[dict] | None = None):
        self.files = {
            f"{EVIDENCE_ROOT}/user_evidence/1_evidence/{PERSONA}": {
                "evidence_items": [
                    {
                        "question": "What is my shop called?",
                        "answer": "Aether Pets",
                        "message_evidences": [{"text": "  my SHOP is Aether   Pets! "}],
                        "conversations": [
                            conv(
                                "u1",
                                ("User", "Hello there."),
                                ("Assistant", "Hi!"),
                                ("User", "My shop is Aether Pets."),
                            )
                        ],
                    },
                    *(extra_items or []),
                ]
            },
            f"{EVIDENCE_ROOT}/assistant_facts_evidence/1_evidence/{PERSONA}": {
                "evidence_items": [
                    {
                        "question": "What did you suggest for my cat?",
                        "answer": "Salmon treats",
                        "message_evidences": [{"text": "Try salmon treats for your cat."}],
                        "conversations": [
                            conv(
                                "a1",
                                ("User", "My cat is picky."),
                                ("Assistant", "Try salmon treats for your cat."),
                            )
                        ],
                    }
                ]
            },
            f"{FILLER_ROOT}/{PERSONA}": {
                "evidence_items": [
                    {
                        "conversations": [
                            conv(f"f{i}", ("User", f"Filler {i}."), ("Assistant", "Ok."))
                            for i in range(6)
                        ]
                    }
                ]
            },
        }

    def list_files(self, folder: str) -> list[str]:
        prefix = folder.rstrip("/") + "/"
        return sorted(k[len(prefix) :] for k in self.files if k.startswith(prefix))

    def read_json(self, path: str) -> dict:
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]


def test_ids_are_derived_from_the_data():
    stream = load_stream(FakeSource(), PERSONA, history_size=5)
    assert "0000_Test_Owner/u1/2" in {t.id for t in stream.turns}
    assert [t.position for t in stream.turns] == list(range(len(stream.turns)))
    for t in stream.turns:
        assert t.id == f"0000_Test_Owner/{t.conversation_id}/{t.message_index}"


def test_only_user_messages_become_turns():
    stream = load_stream(FakeSource(), PERSONA, history_size=5)
    assert "Hi!" not in {t.text for t in stream.turns}
    assert "Ok." not in {t.text for t in stream.turns}


def test_same_parameters_same_stream_across_processes():
    code = (
        "import sys; sys.path.insert(0, 'tests');"
        "from test_replay_stream import FakeSource, PERSONA;"
        "from convomem_arena.replay.stream import load_stream;"
        "s = load_stream(FakeSource(), PERSONA, seed=3, history_size=6);"
        "print(s.stream_hash, ','.join(t.id for t in s.turns))"
    )
    root = Path(__file__).parent.parent
    runs = {
        subprocess.run(
            [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True
        ).stdout
        for _ in range(2)
    }
    here = load_stream(FakeSource(), PERSONA, seed=3, history_size=6)
    assert runs == {f"{here.stream_hash} {','.join(t.id for t in here.turns)}\n"}


def test_ids_survive_parameter_changes():
    small = load_stream(FakeSource(), PERSONA, history_size=3, per_category=1)
    large = load_stream(FakeSource(), PERSONA, history_size=8, per_category=2)
    large_by_id = {t.id: t for t in large.turns}
    for t in small.turns:
        other = large_by_id.get(t.id)
        if other is not None:
            assert (other.conversation_id, other.message_index, other.text) == (
                t.conversation_id,
                t.message_index,
                t.text,
            )
    evidence = {t.id for t in small.turns if t.is_evidence}
    assert evidence and evidence <= set(large_by_id)


def test_evidence_matches_after_normalising():
    stream = load_stream(FakeSource(), PERSONA, history_size=5, categories=["user_facts"])
    evidence = [t for t in stream.turns if t.is_evidence]
    assert [t.id for t in evidence] == ["0000_Test_Owner/u1/2"]
    assert evidence[0].evidence_for == ["user_facts/1/0"]
    assert evidence[0].evidence_roles == {"user_facts/1/0": 0}
    assert stream.unmatched_evidence == {}


def test_assistant_only_evidence_is_reported_not_dropped():
    stream = load_stream(FakeSource(), PERSONA, history_size=5)
    qid = "assistant_facts/1/0"
    assert stream.unreplayable_evidence == {qid: 1}
    assert qid in {q.id for q in stream.questions}
    assert qid not in {q.id for q in stream.labelled_questions}
    assert all(qid not in t.evidence_for for t in stream.turns)
    assert stream.counts()["unreplayable_evidence"] == 1


def test_unmatched_evidence_is_reported():
    extra = {
        "question": "Where do I live?",
        "answer": "Denver",
        "message_evidences": [{"text": "I live in Denver."}],
        "conversations": [conv("u2", ("User", "Nice weather today."))],
    }
    stream = load_stream(FakeSource([extra]), PERSONA, history_size=5, categories=["user_facts"])
    assert stream.unmatched_evidence == {"user_facts/1/1": 1}


def test_conflicting_duplicate_conversation_ids_raise():
    extra = {
        "question": "What is my dog called?",
        "answer": "Rex",
        "message_evidences": [{"text": "My dog is Rex."}],
        "conversations": [conv("u1", ("User", "My dog is Rex."))],
    }
    with pytest.raises(ValueError, match="u1"):
        load_stream(FakeSource([extra]), PERSONA, history_size=5, categories=["user_facts"])


def test_identical_duplicate_conversation_ids_are_kept_once():
    same = FakeSource().files[f"{EVIDENCE_ROOT}/user_evidence/1_evidence/{PERSONA}"]
    extra = dict(same["evidence_items"][0], question="Name of my shop?")
    stream = load_stream(FakeSource([extra]), PERSONA, history_size=5, categories=["user_facts"])
    ids = [t.id for t in stream.turns]
    assert len(ids) == len(set(ids))
    turn = next(t for t in stream.turns if t.id == "0000_Test_Owner/u1/2")
    assert turn.evidence_for == ["user_facts/1/0", "user_facts/1/1"]


def test_local_source_stream():
    stream = load_stream(LocalSource(FIXTURE), "me.json", history_size=6)
    assert stream.dataset_revision == "local"
    assert any(t.is_evidence for t in stream.turns)
    changing = [t for t in stream.turns if any(q.startswith("changing") for q in t.evidence_for)]
    roles = [next(iter(t.evidence_roles.values())) for t in changing]
    assert roles == sorted(roles) and len(roles) == 2  # the later fact stays later


def test_cli_prints_counts_not_text(capsys):
    cli.main(["stream", "--persona", "me", "--local-root", str(FIXTURE), "--history-size", "6"])
    out = capsys.readouterr().out
    counts = json.loads(out)
    assert counts["turns"] > 0 and counts["evidence_turns"] > 0
    assert "Siam" not in out


def test_cli_honours_the_split(monkeypatch):
    monkeypatch.setattr("convomem_arena.vellum_eval.run.persona_split", lambda p: "dev")
    with pytest.raises(SystemExit, match="split"):
        cli.main(["stream", "--persona", "me", "--local-root", str(FIXTURE), "--split", "test"])


def _item(question: str, evidence: dict, *convs: dict) -> dict:
    return {
        "question": question,
        "answer": "x",
        "message_evidences": [evidence],
        "conversations": list(convs),
    }


def test_short_evidence_does_not_label_longer_turns():
    extra = _item(
        "Which pet?",
        {"text": "cat"},
        conv("u2", ("User", "My cat is picky."), ("User", "The cat sat; another cat too.")),
    )
    stream = load_stream(FakeSource([extra]), PERSONA, history_size=5, categories=["user_facts"])
    assert stream.unmatched_evidence == {"user_facts/1/1": 1}
    assert not any("user_facts/1/1" in t.evidence_for for t in stream.turns)


def test_containment_needs_word_boundaries():
    extra = _item(
        "Where?",
        {"text": "I live in Den"},
        conv("u2", ("User", "I live in Denver now."), ("User", "Well, I live in Den, really.")),
    )
    stream = load_stream(FakeSource([extra]), PERSONA, history_size=5, categories=["user_facts"])
    hits = [t.id for t in stream.turns if "user_facts/1/1" in t.evidence_for]
    assert hits == ["0000_Test_Owner/u2/1"]
    assert stream.unmatched_evidence == {}


def test_evidence_speaker_routes_text_spoken_on_both_sides():
    def build(speaker: str | None) -> dict:
        ev = {"text": "Try salmon treats for your cat."}
        if speaker:
            ev["speaker"] = speaker
        return _item(
            "What?",
            ev,
            conv("b1", ("User", "Try salmon treats for your cat."), ("Assistant", ev["text"])),
        )

    unlabeled = load_stream(
        FakeSource([build(None)]), PERSONA, history_size=5, categories=["user_facts"]
    )
    assert unlabeled.unreplayable_evidence == {}
    assert any("user_facts/1/1" in t.evidence_for for t in unlabeled.turns)

    spoken = load_stream(
        FakeSource([build("assistant")]), PERSONA, history_size=5, categories=["user_facts"]
    )
    assert spoken.unreplayable_evidence == {"user_facts/1/1": 1}
    assert not any("user_facts/1/1" in t.evidence_for for t in spoken.turns)

    user = load_stream(
        FakeSource([build("user")]), PERSONA, history_size=5, categories=["user_facts"]
    )
    assert user.unreplayable_evidence == {}
    assert any("user_facts/1/1" in t.evidence_for for t in user.turns)


def test_missing_conversation_id_raises_a_clear_error():
    extra = _item("Q?", {"text": "I like tea."}, conv("", ("User", "I like tea.")))
    with pytest.raises(ValueError, match=rf"{PERSONA}: a conversation has no id"):
        load_stream(FakeSource([extra]), PERSONA, history_size=5, categories=["user_facts"])


def test_source_revision_reaches_the_stream():
    source = FakeSource()
    source.revision = "rev-abc"
    stream = load_stream(source, PERSONA, history_size=5)
    assert stream.dataset_revision == "rev-abc"
