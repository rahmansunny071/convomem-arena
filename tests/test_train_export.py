"""Training export and rewards: offline, synthetic data, fake judge."""

import json

import pytest

from convomem_arena.data import EVIDENCE_ROOT, FILLER_ROOT, persona_split
from convomem_arena.judge_client import JudgeEndpoint
from convomem_arena.rewards import reward
from convomem_arena.train_export import export, main

DEV = "p1_Tester.json"
TEST = "p0_Tester.json"


def conv(cid, *texts):
    return {
        "id": cid,
        "messages": [
            {"speaker": "User" if i % 2 == 0 else "Assistant", "text": t}
            for i, t in enumerate(texts)
        ],
    }


def item(question, answer, cid, text):
    return {
        "question": question,
        "answer": answer,
        "message_evidences": [{"text": text}],
        "conversations": [conv(cid, text, "Noted.")],
    }


class TwoPersonaSource:
    def __init__(self):
        self.files = {}
        for persona, tag in ((DEV, "d"), (TEST, "t")):
            self.files[f"{EVIDENCE_ROOT}/user_evidence/1_evidence/{persona}"] = {
                "evidence_items": [
                    item("What is my dog called?", f"Rex{tag}", f"{tag}u1", f"My dog is Rex{tag}.")
                ]
            }
            self.files[f"{EVIDENCE_ROOT}/abstention_evidence/1_evidence/{persona}"] = {
                "evidence_items": [
                    item("What is my cat called?", "not mentioned", f"{tag}a1", "I have a dog.")
                ]
            }
            self.files[f"{FILLER_ROOT}/{persona}"] = {
                "evidence_items": [
                    {"conversations": [conv(f"{tag}f{i}", f"filler {i}", "ok") for i in range(6)]}
                ]
            }

    def list_files(self, folder):
        return sorted(p.rsplit("/", 1)[1] for p in self.files if p.rsplit("/", 1)[0] == folder)

    def read_json(self, path):
        return self.files[path]


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_fixture_personas_are_in_the_expected_splits():
    assert persona_split(DEV) == "dev" and persona_split(TEST) == "test"


def test_export_writes_only_the_requested_split(tmp_path):
    counts = export(TwoPersonaSource(), tmp_path, "dev", ["user_facts", "abstention"], 4)
    assert counts == {"user_facts": 1, "abstention": 1}
    rows = read(tmp_path / "user_facts.jsonl")
    assert [r["persona"] for r in rows] == [DEV]
    row = rows[0]
    assert row["answer"] == "Rexd" and row["category"] == "user_facts"
    assert "Question: What is my dog called?" in row["prompt"]
    assert "My dog is Rexd." in row["prompt"]
    assert "Rext" not in (tmp_path / "user_facts.jsonl").read_text()  # no test persona


def test_export_is_reproducible(tmp_path):
    export(TwoPersonaSource(), tmp_path / "a", "dev", ["user_facts"], 4, seed=2)
    export(TwoPersonaSource(), tmp_path / "b", "dev", ["user_facts"], 4, seed=2)
    a = (tmp_path / "a" / "user_facts.jsonl").read_text()
    assert a == (tmp_path / "b" / "user_facts.jsonl").read_text()


def test_cli_refuses_test_split_and_repo_output(tmp_path):
    with pytest.raises(SystemExit, match="allow-test"):
        main(["--out", str(tmp_path), "--split", "test"])
    with pytest.raises(SystemExit, match="inside"):
        main(["--out", "outputs/train", "--categories", "user_facts"])
    with pytest.raises(SystemExit, match="unknown"):
        main(["--out", str(tmp_path), "--categories", "nope"])


def test_cli_reads_a_local_dataset(tmp_path, capsys):
    from pathlib import Path

    root = Path(__file__).parent / "fixtures" / "local_dataset"
    main(["--out", str(tmp_path), "--local-root", str(root), "--categories", "user_facts"])
    rows = read(tmp_path / "user_facts.jsonl")
    assert rows and all(r["persona"] == "me.json" for r in rows)
    assert "user_facts" in capsys.readouterr().out


def test_reward_uses_exact_match_for_facts():
    assert reward("user_facts", "What is my dog called?", "Rex", "Rex.") == 1.0
    assert reward("user_facts", "What is my dog called?", "Rex", "Spot.") == 0.0
    assert reward("user_facts", "What is my dog called?", "Rex", "   ") == 0.0


def test_reward_needs_a_judge_outside_facts():
    with pytest.raises(ValueError, match="needs a judge"):
        reward("abstention", "What is my cat called?", "not mentioned", "I don't know.")


def test_reward_with_a_fake_judge():
    seen = []

    def right(endpoint, prompt):
        seen.append(prompt)
        return "RIGHT"

    judge = JudgeEndpoint(model="fake")
    args = ("abstention", "What is my cat called?", "not mentioned", "You never said.")
    assert reward(*args, judge=judge, chat_fn=right) == 1.0
    assert "You never said." in seen[0]
    assert reward(*args, judge=judge, chat_fn=lambda e, p: "WRONG") == 0.0
    assert reward(*args, judge=judge, chat_fn=lambda e, p: "unparseable") == 0.0

    def boom(endpoint, prompt):
        raise TimeoutError("slow")

    assert reward(*args, judge=judge, chat_fn=boom) == 0.0
    facts = ("user_facts", "What is my dog called?", "Rex", "Spot.")
    assert reward(*facts, judge=judge, chat_fn=right, use_judge_for_facts=True) == 1.0


def test_export_mix_matches_the_context_mode_task(tmp_path):
    from convomem_arena.taskset import ConvoMemConfig, ConvoMemTaskset

    source = TwoPersonaSource()
    export(source, tmp_path, "dev", ["user_facts"], 4, seed=5)
    row = read(tmp_path / "user_facts.jsonl")[0]
    taskset = ConvoMemTaskset(ConvoMemConfig(seed=5, context_sizes=[4]))
    from convomem_arena.data import EvidenceStream

    stream = EvidenceStream(source, 5)
    item = next(i for i in stream.category_items("user_facts", None) if i.persona_file == DEV)
    task = taskset.build(item, stream.filler(DEV), 4)
    assert task.data.prompt == row["prompt"]
