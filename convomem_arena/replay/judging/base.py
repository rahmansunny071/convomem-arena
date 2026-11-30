"""One replay judge call: render, ask, parse, validate, record; cached for metrics.

A verdict record is `{item_id, prompt_id, prompt_version, judge_model, verdict, raw}` (no `error`
key) or `{item_id, prompt_id, prompt_version, judge_model, error, raw}`. Failures are returned,
never raised, and `VerdictCache` never stores a record with an `error`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from convomem_arena.judge_client import ChatFn, JudgeEndpoint, chat
from convomem_arena.replay.cache import VerdictCache, cache_key
from convomem_arena.replay.judging.parse import extract_json_object, validate


def dump_key(verdict: BaseModel) -> Hashable:
    """The default comparison key: the whole verdict as sorted JSON."""
    return json.dumps(verdict.model_dump(mode="json"), sort_keys=True)


@dataclass
class ReplayJudge:
    prompt_id: str
    prompt_version: str
    render: Callable[[dict], str]
    schema: type[BaseModel]
    key: Callable[[BaseModel], Hashable] = dump_key
    """What counts as "the same verdict" in the robustness check. Override it to ignore
    free-text fields such as a reason."""
    cases: Path | None = None
    """The committed robustness case file for this prompt (`judge-check` default)."""


JUDGES: dict[str, ReplayJudge] = {}


def register_judge(judge: ReplayJudge) -> None:
    JUDGES[judge.prompt_id] = judge


def judge_once(
    endpoint: JudgeEndpoint, judge: ReplayJudge, item: dict, chat_fn: ChatFn = chat
) -> dict:
    """One uncached judge call. Never raises."""
    record: dict[str, Any] = {
        "item_id": None,
        "prompt_id": judge.prompt_id,
        "prompt_version": judge.prompt_version,
        "judge_model": endpoint.model,
        "raw": "",
    }
    try:
        record["item_id"] = item["id"]
        prompt = judge.render(item)
        record["raw"] = chat_fn(endpoint, prompt)
        parsed = validate(judge.schema, extract_json_object(record["raw"]))
    except Exception as err:  # noqa: BLE001 - recorded, not fatal
        record["error"] = f"{type(err).__name__}: {err}"
        return record
    record["verdict"] = parsed.model_dump(mode="json")
    return record


def run_judge(
    endpoint: JudgeEndpoint,
    judge: ReplayJudge,
    item: dict,
    cache: VerdictCache,
    chat_fn: ChatFn = chat,
) -> dict:
    """The cached verdict for `item`, or a fresh `judge_once` (successes only are stored)."""
    try:
        key = cache_key(judge.prompt_version, endpoint.model, item["id"], judge.render(item))
    except Exception as err:  # noqa: BLE001
        return {
            "item_id": None,
            "prompt_id": judge.prompt_id,
            "prompt_version": judge.prompt_version,
            "judge_model": endpoint.model,
            "error": f"{type(err).__name__}: {err}",
            "raw": "",
        }
    return cache.judge(key, lambda: judge_once(endpoint, judge, item, chat_fn))
