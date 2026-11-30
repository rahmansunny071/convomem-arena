"""A content-addressed verdict cache for judge metrics.

A verdict is stored under the sha256 of `(prompt_version, judge_model, item_id, prompt_hash)`.
Errors (transport, parse, timeout) are never stored, so a re-run judges only what failed.
Writes are atomic (a temp file, then a rename); a corrupt entry reads as a miss and is judged
again.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path


def cache_key(prompt_version: str, judge_model: str, item_id: str, prompt: str) -> str:
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    raw = json.dumps([prompt_version, judge_model, item_id, prompt_hash])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _is_error(verdict: dict) -> bool:
    return bool(verdict.get("error"))


class VerdictCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        try:
            data = json.loads(self._path(key).read_text("utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and not _is_error(data) else None

    def put(self, key: str, verdict: dict) -> None:
        if _is_error(verdict):
            return  # errors are never cached
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(verdict, f, sort_keys=True)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def judge(self, key: str, call: Callable[[], dict]) -> dict:
        """The cached verdict, or `call()`'s; an exception or an `error` verdict is returned as
        `{"error": ...}` and not cached."""
        hit = self.get(key)
        if hit is not None:
            return hit
        try:
            verdict = call()
        except Exception as err:  # noqa: BLE001 - any judge failure is a retryable error
            return {"error": f"{type(err).__name__}: {err}"}
        self.put(key, verdict)
        return verdict
