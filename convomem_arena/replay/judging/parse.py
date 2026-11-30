"""Pull a JSON object out of a judge's reply and validate it against a pydantic model."""

from __future__ import annotations

import json
from typing import TypeVar

from pydantic import BaseModel, ValidationError

M = TypeVar("M", bound=BaseModel)


def _balanced_end(text: str, start: int) -> int | None:
    """Index just past the `}` that closes the `{` at `start`, ignoring braces in strings."""
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def extract_json_object(text: str) -> dict:
    """The first balanced `{...}` span in `text` that parses as a JSON object.

    Prose and code fences around it are ignored. A balanced span that is not valid JSON is
    skipped and scanning goes on from the next `{`. Raises `ValueError` when none parses."""
    truncated = False
    start = text.find("{")
    while start != -1:
        end = _balanced_end(text, start)
        if end is None:
            truncated = True
        else:
            try:
                obj = json.loads(text[start:end])
            except ValueError:
                obj = None
            if isinstance(obj, dict):
                return obj
        start = text.find("{", start + 1)
    if truncated:
        raise ValueError("no complete JSON object in the reply (it is cut off)")
    raise ValueError("no JSON object in the reply")


def validate(model_cls: type[M], obj: dict) -> M:
    """Strict validation: unknown keys, wrong types and missing fields are errors."""
    known = {f.alias or name for name, f in model_cls.model_fields.items()} | set(
        model_cls.model_fields
    )
    unknown = sorted(set(obj) - known)
    if unknown:
        raise ValueError(f"{unknown[0]}: unknown field")
    try:
        return model_cls.model_validate(obj, strict=True)
    except ValidationError as err:
        first = err.errors()[0]
        field = ".".join(str(p) for p in first["loc"]) or "<object>"
        raise ValueError(f"{field}: {first['msg']}") from None
