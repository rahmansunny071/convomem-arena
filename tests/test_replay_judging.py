"""Offline tests for replay judge infrastructure (fake chat functions, no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel
from test_replay_rescore import make_run, saves_evidence

from convomem_arena.judge_client import JudgeEndpoint
from convomem_arena.replay import cli
from convomem_arena.replay import rescore as rescore_module
from convomem_arena.replay.cache import VerdictCache
from convomem_arena.replay.judging import base
from convomem_arena.replay.judging import robustness as rob
from convomem_arena.replay.judging.base import ReplayJudge, judge_once, run_judge
from convomem_arena.replay.judging.parse import extract_json_object, validate
from convomem_arena.replay.judging.provisional import (
    load_provisional,
    provisional_prompts,
    write_provisional,
)
from convomem_arena.replay.judging.robustness import check_prompt, load_cases
from convomem_arena.replay.rescore import rescore

CASES = Path(__file__).parent / "fixtures" / "replay_judging" / "cases.json"
EP = JudgeEndpoint(model="fake-judge")


class Verdict(BaseModel):
    label: str
    reason: str = ""


def by_label(v: Verdict):
    return v.label


def make_judge(**kw) -> ReplayJudge:
    return ReplayJudge("demo", "v1", lambda item: item["text"], Verdict, **kw)


def reply(label: str, reason: str = "r") -> str:
    return "Sure.\n```json\n" + json.dumps({"label": label, "reason": reason}) + "\n```"


# ---------------------------------------------------------------- parser

TABLE = [
    ('Here: {"a": 1} done', {"a": 1}),
    ('```json\n{"a": {"b": [1, 2]}}\n```', {"a": {"b": [1, 2]}}),
    ('{"a": 1} then {"b": 2}', {"a": 1}),
    ('{"a": "x } y { z"}', {"a": "x } y { z"}),
    ('{"a": "quote \\" } still"}', {"a": 'quote " } still'}),
    ('I use the {verdict} format: {"a": 1}', {"a": 1}),
]


@pytest.mark.parametrize("text,expected", TABLE)
def test_extract_json_object(text, expected):
    assert extract_json_object(text) == expected


def test_extract_json_object_failures():
    with pytest.raises(ValueError, match="cut off"):
        extract_json_object('{"a": 1, "b": ')
    with pytest.raises(ValueError, match="no JSON object"):
        extract_json_object("RIGHT")
    with pytest.raises(ValueError, match="no JSON object"):
        extract_json_object("{not json}")


def test_validate_strict():
    assert validate(Verdict, {"label": "yes"}).label == "yes"
    with pytest.raises(ValueError, match="extra: unknown field"):
        validate(Verdict, {"label": "yes", "extra": 1})
    with pytest.raises(ValueError, match="label"):
        validate(Verdict, {"label": 3})
    with pytest.raises(ValueError, match="label"):
        validate(Verdict, {"reason": "x"})


# ---------------------------------------------------------------- run_judge


def test_run_judge_records_and_caches(tmp_path):
    calls = []

    def chat_fn(endpoint, prompt):
        calls.append(prompt)
        return reply("yes")

    cache = VerdictCache(tmp_path)
    judge = make_judge()
    first = run_judge(EP, judge, {"id": "i1", "text": "t"}, cache, chat_fn)
    assert first["verdict"] == {"label": "yes", "reason": "r"} and "error" not in first
    assert first["judge_model"] == "fake-judge" and first["prompt_version"] == "v1"
    assert first["prompt_id"] == "demo" and first["item_id"] == "i1"
    assert run_judge(EP, judge, {"id": "i1", "text": "t"}, cache, chat_fn) == first
    assert len(calls) == 1
    other = JudgeEndpoint(model="other")
    assert (
        run_judge(other, judge, {"id": "i1", "text": "t"}, cache, chat_fn)["judge_model"] == "other"
    )
    assert len(calls) == 2


def test_run_judge_errors_are_returned_not_cached(tmp_path):
    cache = VerdictCache(tmp_path)
    judge = make_judge()
    item = {"id": "i1", "text": "t"}

    def boom(endpoint, prompt):
        raise TimeoutError("slow")

    for chat_fn, text in (
        (boom, "TimeoutError"),
        (lambda e, p: "nope", "no JSON"),
        (lambda e, p: '{"label": 5}', "label"),
    ):
        rec = run_judge(EP, judge, item, cache, chat_fn)
        assert text in rec["error"] and rec["prompt_id"] == "demo" and "verdict" not in rec
    assert not list(tmp_path.rglob("*.json"))
    assert run_judge(EP, judge, item, cache, lambda e, p: reply("yes"))["verdict"]["label"] == "yes"
    missing = run_judge(EP, judge, {"text": "t"}, cache, lambda e, p: reply("yes"))
    assert "KeyError" in missing["error"]
    assert "KeyError" in judge_once(EP, judge, {"text": "t"})["error"]


# ---------------------------------------------------------------- robustness


def good_judge(endpoint, prompt):
    """Says yes only to the cat or Oakland statements, whatever the wording."""
    bad = "dog" in prompt or "Denver" in prompt
    return reply("no" if bad else "yes", reason=prompt)  # free text varies on every call


def test_load_cases_fixture_and_rejections(tmp_path):
    assert len(load_cases(CASES, "demo")) == 2
    with pytest.raises(ValueError, match="not 'other'"):
        load_cases(CASES, "other")
    doc = json.loads(CASES.read_text())
    for field, message in (("paraphrases", "paraphrase"), ("changes", "change")):
        for c in doc["cases"]:
            c[field] = []
        p = tmp_path / f"{field}.json"
        p.write_text(json.dumps(doc))
        with pytest.raises(ValueError, match=message):
            load_cases(p)
        doc = json.loads(CASES.read_text())


def test_robust_judge_passes_and_ignores_free_text():
    report = check_prompt(EP, make_judge(key=by_label), load_cases(CASES), 3, 0.9, good_judge)
    assert report.passed and set(report.rates.values()) == {1.0}
    # without a key, the free-text reason makes the dump differ on every prompt
    strict = check_prompt(EP, make_judge(), load_cases(CASES), 3, 0.9, good_judge)
    assert not strict.passed


def test_repeats_bypass_the_cache():
    calls = []

    def chat_fn(endpoint, prompt):
        calls.append(prompt)
        return good_judge(endpoint, prompt)

    check_prompt(EP, make_judge(key=by_label), load_cases(CASES), 3, 0.9, chat_fn)
    assert len(calls) == 3 * 2 * 3  # cases x (baseline, paraphrase, change) x repeats


def test_paraphrase_flipping_judge_fails(tmp_path):
    def flips(endpoint, prompt):
        return reply("no" if "relocated" in prompt or "took in" in prompt else "yes")

    report = check_prompt(EP, make_judge(key=by_label), load_cases(CASES), 3, 0.9, flips)
    assert report.rates["paraphrase_invariance"] == 0.0 and not report.passed
    path = tmp_path / "provisional.json"
    write_provisional(path, [report], "fake-judge", 0.9)
    assert [p["prompt_id"] for p in json.loads(path.read_text())["prompts"]] == ["demo"]


def test_insensitive_and_unstable_judges():
    always_yes = check_prompt(
        EP, make_judge(key=by_label), load_cases(CASES), 3, 0.9, lambda e, p: reply("yes")
    )
    assert always_yes.rates["change_sensitivity"] == 0.0 and not always_yes.passed
    n = iter(range(10_000))
    noisy = check_prompt(
        EP,
        make_judge(key=by_label),
        load_cases(CASES),
        3,
        0.9,
        lambda e, p: reply("yes" if next(n) % 2 else "no"),
    )
    assert noisy.rates["stability"] < 0.9 and not noisy.passed


def test_errors_count_against_stability_and_bar_is_configurable():
    n = iter(range(10_000))

    def sometimes_errors(endpoint, prompt):
        if next(n) % 7 == 0:
            raise TimeoutError("slow")
        return good_judge(endpoint, prompt)

    r = check_prompt(EP, make_judge(key=by_label), load_cases(CASES), 3, 0.5, sometimes_errors)
    assert r.rates["stability"] < 1.0
    all_errors = check_prompt(EP, make_judge(key=by_label), load_cases(CASES), 3, 0.5, boom_all)
    assert all_errors.rates["paraphrase_invariance"] is None and not all_errors.passed


def boom_all(endpoint, prompt):
    raise TimeoutError("down")


def test_provisional_file_roundtrip_and_replacement(tmp_path):
    path = tmp_path / "provisional.json"
    bad = check_prompt(
        EP, make_judge(key=by_label), load_cases(CASES), 1, 0.9, lambda e, p: reply("yes")
    )
    good = check_prompt(EP, make_judge(key=by_label), load_cases(CASES), 1, 0.9, good_judge)
    write_provisional(path, [bad], "fake-judge", 0.9)
    assert provisional_prompts(path, "fake-judge") == {"demo"}
    assert provisional_prompts(path, "another-model") == set()
    write_provisional(path, [good], "fake-judge", 0.9)  # a passing rerun replaces it
    assert load_provisional(path).prompts == [] and provisional_prompts(path, "fake-judge") == set()
    assert not list(tmp_path.glob("*.tmp"))
    path.write_text(json.dumps({"schema_version": 9, "judge_model": "m", "bar": 1, "prompts": []}))
    with pytest.raises(ValueError, match="schema_version"):
        load_provisional(path)
    path.write_text("{")
    with pytest.raises(ValueError, match="provisional.json"):
        load_provisional(path)


# ---------------------------------------------------------------- rescore


def fake_metric(monkeypatch, **kw):
    def fn(stream, records, ctx):
        return {"metrics": {"judged": len(records)}}

    monkeypatch.setitem(
        rescore_module.REGISTRY,
        "fake",
        rescore_module.RegisteredMetric("fake", fn, needs_judge=True, **kw),
    )


def write_prov(path, judge_model, prompts):
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "judge_model": judge_model,
                "bar": 0.9,
                "prompts": [{"prompt_id": p, "prompt_version": "v1", "rates": {}} for p in prompts],
            }
        )
    )


def test_rescore_marks_dependent_metrics_provisional(tmp_path, monkeypatch):
    fake_metric(monkeypatch, judge_prompts=["demo"])
    make_run(tmp_path / "r", 4, saves_evidence)
    _, summary = rescore(tmp_path / "r", judges=True, judge_model="fake-judge")
    assert summary["provisional"] == []
    write_prov(tmp_path / "r" / "provisional.json", "fake-judge", ["demo"])
    _, summary = rescore(tmp_path / "r", judges=True, judge_model="fake-judge")
    assert summary["provisional"] == ["fake"]
    first = (tmp_path / "r" / "summary.json").read_bytes()
    rescore(tmp_path / "r", judges=True, judge_model="fake-judge")
    assert (tmp_path / "r" / "summary.json").read_bytes() == first
    _, summary = rescore(tmp_path / "r", judges=True, judge_model="other-model")
    assert summary["provisional"] == []
    other = tmp_path / "elsewhere.json"
    write_prov(other, "fake-judge", ["unrelated"])
    _, summary = rescore(
        tmp_path / "r", judges=True, judge_model="fake-judge", provisional_file=other
    )
    assert summary["provisional"] == []


def test_judge_prompts_imply_needs_judge(tmp_path, monkeypatch):
    rescore_module.register_metric("tmp_judged", lambda s, r, c: {}, judge_prompts=["demo"])
    try:
        assert rescore_module.REGISTRY["tmp_judged"].needs_judge
    finally:
        rescore_module.REGISTRY.pop("tmp_judged")


# ---------------------------------------------------------------- CLI


def test_cli_judge_check(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(base, "JUDGES", {})
    with pytest.raises(SystemExit, match="no replay judge prompts"):
        cli.main(["judge-check", "--judge-model", "m"])
    monkeypatch.setattr(base, "JUDGES", {"demo": make_judge(key=by_label, cases=CASES)})
    out = tmp_path / "out"
    real = rob.check_prompt
    monkeypatch.setattr(
        rob, "check_prompt", lambda ep, j, c, rep, bar: real(ep, j, c, rep, bar, good_judge)
    )
    cli.main(["judge-check", "--judge-model", "m", "--repeats", "2", "--out", str(out)])
    assert json.loads((out / "provisional.json").read_text())["prompts"] == []
    report = json.loads((out / "report.json").read_text())
    assert report["prompts"][0]["passed"] and "demo" in capsys.readouterr().out
