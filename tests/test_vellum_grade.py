"""Grading saved items with the official judges: a fake chat function, no network."""

import json

from convomem_arena.vellum_eval import grade as grade_mod
from convomem_arena.vellum_eval.judge import JudgeEndpoint

ITEM = {
    "id": "a",
    "category": "user_facts",
    "evidence_count": 1,
    "question": "What is my dog's name?",
    "answer": "Biscuit",
    "response": "Your dog is Biscuit.",
    "evidence_messages": ["My dog Biscuit loves the park."],
}


def test_grade_returns_verdicts_in_order_without_text():
    prompts = []

    def chat(endpoint, prompt):
        prompts.append(prompt)
        return "RIGHT" if "Biscuit." in prompt else "unclear-reply"

    items = [ITEM, {**ITEM, "id": "b", "response": "No idea"}]
    rows = grade_mod.grade(JudgeEndpoint(), items, workers=2, chat_fn=chat)
    assert rows == [
        {"id": "a", "right": True},
        {"id": "b", "right": None, "error": rows[1]["error"]},
    ]
    assert "Biscuit" not in json.dumps(rows) and "unclear-reply" not in json.dumps(rows)
    assert all("What is my dog's name?" in p for p in prompts)


def test_prompt_hashes_cover_every_official_prompt(capsys):
    assert grade_mod.main(["--prompt-hashes"]) == 0
    hashes = json.loads(capsys.readouterr().out)
    assert set(hashes) == set(grade_mod.PROMPTS)
    assert all(len(h) == 64 for h in hashes.values())


def test_cli_rejects_incomplete_items(tmp_path):
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps({"id": "a", "category": "user_facts"}) + "\n")
    try:
        grade_mod.main(["--items", str(items), "--out", str(tmp_path / "v.jsonl")])
    except SystemExit as err:
        assert "lack one of" in str(err)
    else:
        raise AssertionError("expected SystemExit")
