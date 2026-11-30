"""`provisional.json`: the judge prompts that missed the robustness bar for one judge model."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel

PROVISIONAL_FILE = "provisional.json"
PROVISIONAL_SCHEMA = 1


class ProvisionalPrompt(BaseModel):
    prompt_id: str
    prompt_version: str
    rates: dict[str, float | None]


class ProvisionalFile(BaseModel):
    schema_version: int
    judge_model: str
    bar: float
    prompts: list[ProvisionalPrompt]


def write_atomic(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_provisional(path: Path, reports: list, judge_model: str, bar: float) -> None:
    """Write `path` on every run, replacing any earlier file; `prompts` is empty when all pass."""
    failing = [r for r in reports if not r.passed]
    write_atomic(
        path,
        {
            "schema_version": PROVISIONAL_SCHEMA,
            "judge_model": judge_model,
            "bar": bar,
            "prompts": [
                {"prompt_id": r.prompt_id, "prompt_version": r.prompt_version, "rates": r.rates}
                for r in failing
            ],
        },
    )


def load_provisional(path: Path) -> ProvisionalFile:
    """Read and validate; `ValueError` with a clear message on a bad file or schema."""
    try:
        doc = ProvisionalFile.model_validate_json(path.read_text("utf-8"))
    except (OSError, ValueError) as err:
        raise ValueError(f"{path}: not a valid provisional.json ({err})") from None
    if doc.schema_version != PROVISIONAL_SCHEMA:
        raise ValueError(f"{path}: unsupported schema_version {doc.schema_version}")
    return doc


def provisional_prompts(path: Path, judge_model: str | None) -> set[str]:
    """Prompt ids listed for `judge_model` (matched on prompt id only)."""
    doc = load_provisional(path)
    if judge_model is None or doc.judge_model != judge_model:
        return set()
    return {p.prompt_id for p in doc.prompts}
