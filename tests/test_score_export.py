"""score_export: a model answers exported rows, the official judges grade the replies."""

from __future__ import annotations

import json

import pytest

from convomem_arena import score_export

ROWS = [
    {
        "id": "changing/1_evidence/p0/0",
        "category": "changing_facts",
        "persona": "p0.json",
        "evidence_count": 1,
        "prompt": "CONTEXT ... Which city do I live in now?",
        "answer": "Lisbon",
        "question": "Which city do I live in now?",
        "evidence_messages": ["I moved to Lisbon."],
    },
    {
        "id": "abstention/1_evidence/p0/0",
        "category": "abstention",
        "persona": "p0.json",
        "evidence_count": 1,
        "prompt": "CONTEXT ... What is my dog's name?",
        "answer": "There is no information about a dog.",
        "question": "What is my dog's name?",
        "evidence_messages": ["I like cats."],
    },
    {
        "id": "changing/1_evidence/p0/1",
        "category": "changing_facts",
        "persona": "p0.json",
        "evidence_count": 1,
        "prompt": "FAIL",
        "answer": "Porto",
        "question": "Where did I work?",
        "evidence_messages": [],
    },
]


def fake_chat(calls):
    def chat_fn(endpoint, prompt):
        calls.append((endpoint.model, prompt[:20]))
        if endpoint.model == "judge":
            # RIGHT only when the model's own reply (not just the gold answer) reached the judge.
            return "RIGHT" if "You live in Lisbon." in prompt else "WRONG"
        if prompt == "FAIL":
            raise ConnectionError("server down")
        if "city" in prompt:
            return "<think>Maybe Porto, the old city.</think>You live in Lisbon."
        return "I don't know about a dog."

    return chat_fn


@pytest.fixture
def rows_file(tmp_path):
    p = tmp_path / "export" / "mixed.jsonl"
    p.parent.mkdir()
    p.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    return p


def test_score_and_summary(tmp_path, rows_file, capsys):
    calls = []
    out = tmp_path / "out"
    score_export.main(
        [
            "--rows",
            str(rows_file),
            "--model-url",
            "http://127.0.0.1:8080/v1",
            "--model",
            "base",
            "--judge-model",
            "judge",
            "--out",
            str(out),
        ],
        chat_fn=fake_chat(calls),
        model_fn=fake_chat(calls),
    )
    summary = json.loads((out / "summary.json").read_text())
    assert summary["categories"]["changing_facts"] == {
        "n": 2,
        "right": 1,
        "errors": 1,
        "accuracy": 0.5,
    }
    assert summary["categories"]["abstention"]["n"] == 1
    assert summary["model"] == "base" and summary["judge_model"] == "judge"
    replies = [json.loads(x) for x in (out / "replies.jsonl").read_text().splitlines()]
    assert replies[2]["right"] is None and replies[2]["error"].startswith("model:")
    assert replies[0]["reply"] == "You live in Lisbon."  # the think block is dropped
    # The model saw the context-mode prompt; the judge saw the official judge prompt.
    assert ("base", ROWS[0]["prompt"][:20]) in calls
    assert sum(1 for m, _ in calls if m == "judge") == 2
    assert "changing_facts" in capsys.readouterr().out


def test_judge_errors_count_as_errors():
    def chat_fn(endpoint, prompt):
        return "maybe" if endpoint.model == "judge" else "Lisbon"

    model = score_export.JudgeEndpoint("http://127.0.0.1:8080/v1", "base")
    judge = score_export.JudgeEndpoint("http://127.0.0.1:11434/v1", "judge")
    results = score_export.score_rows(ROWS[:1], model, judge, chat_fn, chat_fn)
    assert results[0]["right"] is None and results[0]["error"].startswith("judge:")
    assert score_export.summarize(results, {})["categories"]["changing_facts"]["errors"] == 1


@pytest.mark.parametrize("flag", ["--model-url", "--judge-url"])
def test_remote_endpoints_refused(tmp_path, rows_file, flag):
    argv = ["--rows", str(rows_file), "--model", "m", "--out", str(tmp_path / "o")]
    argv += ["--model-url", "http://127.0.0.1:8080/v1"]
    argv += [flag, "https://api.example.com/v1"]
    with pytest.raises(SystemExit, match="loopback"):
        score_export.main(argv, chat_fn=fake_chat([]), model_fn=fake_chat([]))


def test_out_inside_repo_and_missing_rows_refused(tmp_path, rows_file):
    base = ["--model-url", "http://127.0.0.1:8080/v1", "--model", "m"]
    inside = str(score_export.Path(score_export.__file__).resolve().parents[1] / "outputs" / "x")
    with pytest.raises(SystemExit, match="inside"):
        score_export.main(["--rows", str(rows_file), *base, "--out", inside], fake_chat([]))
    with pytest.raises(SystemExit, match="no such rows"):
        score_export.main(
            ["--rows", str(tmp_path / "nope.jsonl"), *base, "--out", str(tmp_path / "o")],
            fake_chat([]),
        )


def test_limit_per_file(tmp_path, rows_file):
    assert len(score_export.read_rows([rows_file], limit=2)) == 2


def test_strip_think():
    assert score_export.strip_think("<think>a\nb</think>\n Answer") == "Answer"
    assert score_export.strip_think("<think>cut off before the answer") == ""
    assert score_export.strip_think("Plain answer") == "Plain answer"


def test_samples_judge_each_reply(tmp_path, rows_file):
    seen = []

    def model_fn(endpoint, prompt):
        seen.append(endpoint.temperature)
        return "You live in Lisbon." if len(seen) % 2 else "Porto, I think."

    out = tmp_path / "out"
    argv = ["--rows", str(rows_file), "--model-url", "http://127.0.0.1:8080/v1", "--model", "m"]
    argv += ["--judge-model", "judge", "--out", str(out), "--limit", "1"]
    score_export.main(
        [*argv, "--samples", "2", "--temperature", "0.8"],
        chat_fn=fake_chat([]),
        model_fn=model_fn,
    )
    replies = [json.loads(x) for x in (out / "replies.jsonl").read_text().splitlines()]
    assert [(r["id"], r["sample"], r["right"]) for r in replies] == [
        (ROWS[0]["id"], 0, True),
        (ROWS[0]["id"], 1, False),
    ]
    assert seen == [0.8, 0.8]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["samples"] == 2 and summary["overall"]["n"] == 2
    with pytest.raises(SystemExit, match="temperature"):
        score_export.main([*argv, "--samples", "2"], chat_fn=fake_chat([]), model_fn=model_fn)
    with pytest.raises(SystemExit, match="at least 1"):
        score_export.main([*argv, "--samples", "0"], chat_fn=fake_chat([]), model_fn=model_fn)
