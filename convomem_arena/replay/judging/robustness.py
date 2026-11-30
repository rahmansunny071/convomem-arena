"""The replay judge robustness check.

Per prompt, a hand-written synthetic case file (never ConvoMem rows):

    {"prompt_id": "...", "cases": [{"id": "c1", "item": {...}, "expected": {<verdict>},
      "paraphrases": [{<item>}], "changes": [{"item": {...}, "expected": {<verdict>}}]}]}

`expected` values are full verdicts for the prompt's schema; they are compared through the
judge's `key`. Every item has an `id`. Each baseline, paraphrase and change is judged `repeats`
times with `judge_once` (no verdict cache, or stability would be trivially 1.0) and reduced to a
majority key. Rates:

- agreement: the baseline majority is the expected verdict (a tie or all errors counts against);
- paraphrase_invariance: a paraphrase majority equals the baseline majority;
- change_sensitivity: a change majority equals that variant's own expected verdict;
- stability: share of groups whose repeats all agree and none errored.

A `None` majority is left out of the invariance and sensitivity denominators. An empty
denominator gives `None`, which fails the bar.
"""

from __future__ import annotations

import json
from collections.abc import Hashable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from convomem_arena.judge_check.run import majority
from convomem_arena.judge_client import ChatFn, JudgeEndpoint, chat
from convomem_arena.replay.judging.base import ReplayJudge, judge_once
from convomem_arena.replay.judging.parse import validate

RATES = ("agreement", "paraphrase_invariance", "change_sensitivity", "stability")
DEFAULT_BAR = 0.9


class Change(BaseModel):
    item: dict
    expected: dict


class RobustCase(BaseModel):
    id: str
    item: dict
    expected: dict
    paraphrases: list[dict] = Field(default_factory=list)
    changes: list[Change] = Field(default_factory=list)


@dataclass
class PromptReport:
    prompt_id: str
    prompt_version: str
    rates: dict[str, float | None]
    passed: bool

    def as_dict(self) -> dict:
        return {
            "prompt_id": self.prompt_id,
            "prompt_version": self.prompt_version,
            "rates": self.rates,
            "passed": self.passed,
        }


def load_cases(path: str | Path, prompt_id: str | None = None) -> list[RobustCase]:
    """Read a case file. Rejects a prompt with no paraphrase or no change variants, because an
    empty denominator would make the prompt provisional without saying why."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text("utf-8"))
        cases = [RobustCase.model_validate(c) for c in doc["cases"]]
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise ValueError(f"{path}: not a valid robustness case file ({err})") from None
    if prompt_id is not None and doc.get("prompt_id") != prompt_id:
        raise ValueError(
            f"{path}: cases are for prompt {doc.get('prompt_id')!r}, not {prompt_id!r}"
        )
    if not cases:
        raise ValueError(f"{path}: no cases")
    if not any(c.paraphrases for c in cases):
        raise ValueError(f"{path}: no paraphrase variants (paraphrase invariance is untestable)")
    if not any(c.changes for c in cases):
        raise ValueError(f"{path}: no change variants (change sensitivity is untestable)")
    return cases


def _rate(hits: int, total: int) -> float | None:
    return hits / total if total else None


def check_prompt(
    endpoint: JudgeEndpoint,
    judge: ReplayJudge,
    cases: list[RobustCase],
    repeats: int = 3,
    bar: float = DEFAULT_BAR,
    chat_fn: ChatFn = chat,
) -> PromptReport:
    def keys(item: dict) -> list[Hashable | None]:
        out: list[Hashable | None] = []
        for _ in range(repeats):
            record = judge_once(endpoint, judge, item, chat_fn)
            out.append(
                None if "error" in record else judge.key(validate(judge.schema, record["verdict"]))
            )
        return out

    def expected_key(verdict: dict) -> Hashable:
        return judge.key(validate(judge.schema, verdict))

    def reduce(group: list[Hashable | None]) -> Hashable | None:
        # majority is typed for bools but only counts values, so comparison keys work too
        return majority(group)  # type: ignore[arg-type]

    groups: list[list[Hashable | None]] = []
    agree = inv_hit = inv_n = sens_hit = sens_n = 0
    for case in cases:
        base = keys(case.item)
        groups.append(base)
        base_maj = reduce(base)
        agree += base_maj is not None and base_maj == expected_key(case.expected)
        for para in case.paraphrases:
            g = keys(para)
            groups.append(g)
            maj = reduce(g)
            if maj is not None and base_maj is not None:
                inv_n += 1
                inv_hit += maj == base_maj
        for change in case.changes:
            g = keys(change.item)
            groups.append(g)
            maj = reduce(g)
            if maj is not None:
                sens_n += 1
                sens_hit += maj == expected_key(change.expected)
    stable = sum(len(set(g)) == 1 and None not in g for g in groups)
    rates = {
        "agreement": _rate(agree, len(cases)),
        "paraphrase_invariance": _rate(inv_hit, inv_n),
        "change_sensitivity": _rate(sens_hit, sens_n),
        "stability": _rate(stable, len(groups)),
    }
    passed = all(r is not None and r >= bar for r in rates.values())
    return PromptReport(judge.prompt_id, judge.prompt_version, rates, passed)
