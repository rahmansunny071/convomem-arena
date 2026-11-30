"""What a replay observes on each turn (`TurnRecord`) and the run directory that holds it.

A run directory `<out>/<run_id>/` holds:

- `config.json`: the `RunConfig` (harness, backend, policies, stream parameters, `stream_hash`).
- `manifest.jsonl`: the stream: one `stream` line, one `turn` line per turn (with its text) and
  one `question` line per planned question. Derived from ConvoMem rows, so it stays in the run
  directory and is never committed.
- `traces.jsonl`: one `TurnRecord` per line, appended and flushed as the replay proceeds.
- `probes.jsonl` and `snapshot.json`: written once at the end of a replay whose harness has a
  memory backend: the ids each end-of-run probe retrieved, and the store's final contents.

`create` writes the manifest, then the config, each atomically. `config.json` is what marks a run
as existing, so a crash between the two leaves a manifest alone, which a retry overwrites.

Everything a metric needs is in these files, so a run can be rescored without the harness.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator

from convomem_arena.replay.stream import Stream, StreamParams, Turn, stream_hash, text_sha256
from convomem_arena.vellum_eval.plan import PlannedQuestion

TRACE_SCHEMA = 1

CONFIG = "config.json"
MANIFEST = "manifest.jsonl"
TRACES = "traces.jsonl"
PROBES = "probes.jsonl"
SNAPSHOT = "snapshot.json"


class RunDirError(ValueError):
    """A run directory is missing, malformed or doesn't match what it is used with."""


class TextRef(BaseModel):
    """Points at a turn's user text in the manifest; the text itself is not in the trace."""

    conversation_id: str
    message_index: int
    sha256: str

    @classmethod
    def of(cls, turn: Turn) -> TextRef:
        return cls(
            conversation_id=turn.conversation_id,
            message_index=turn.message_index,
            sha256=text_sha256(turn.text),
        )


class MemoryCall(BaseModel):
    """One memory or tool call observed during the turn."""

    kind: Literal["search", "write", "update", "delete", "other"]
    tool: str
    query_or_content: str | None = None  # what was searched or written
    result_ids: list[str] = []  # items returned or affected
    declined: bool = False  # the harness chose not to save (it judged the content not worth it)
    error: str | None = None


class WriteEvent(BaseModel):
    """What the store actually received on this turn."""

    op: Literal["add", "update", "delete"] = "add"
    item_id: str | None = None
    text: str = ""


class Injection(BaseModel):
    """Memory text placed in the model's context for the turn (its hash, not the text)."""

    item_ids: list[str] = []
    chars: int = 0
    text_hash: str | None = None


class ProbeRow(BaseModel):
    """One end-of-run probe: the ids the backend returned for a planned question."""

    schema_version: int = TRACE_SCHEMA
    question_id: str
    k: int
    hit_ids: list[str] = []
    error: str | None = None


Status = Literal["completed", "suspended", "error", "skipped"]


class TurnRecord(BaseModel):
    schema_version: int = TRACE_SCHEMA
    turn_id: str
    position: int
    user_text_ref: TextRef
    reply: str | None = None
    status: Status
    suspended_reason: str | None = None  # e.g. the harness asked the user a question
    memory_calls: list[MemoryCall] = []
    writes: list[WriteEvent] = []
    injections: list[Injection] = []
    started_at: float = 0.0
    duration_s: float = 0.0
    error: str | None = None
    # harness-specific observations (no text), e.g. {"settle_timed_out": true}
    notes: dict = Field(default_factory=dict)


class Component(BaseModel):
    name: str
    version: str | None = None


class RunConfig(BaseModel):
    """`config.json`. Never holds credentials: an endpoint is stored as its host only and a key
    as the name of the environment variable that holds it."""

    schema_version: int = TRACE_SCHEMA
    run_id: str
    harness: Component
    backend: Component | None = None
    write_policy: str | None = None
    retrieval_mode: str | None = None
    model_endpoint_host: str | None = None
    api_key_env: str | None = None
    stream: StreamParams
    stream_hash: str
    dataset_revision: str
    convomem_arena_version: str
    smoke: bool = False
    max_turns: int | None = None
    options: dict = Field(default_factory=dict)  # harness/backend settings (no secrets)

    @field_validator("model_endpoint_host")
    @classmethod
    def _host_only(cls, value: str | None) -> str | None:
        if value is not None and _NOT_HOST.search(value):
            raise ValueError("model_endpoint_host must be host[:port] only")
        return value


_NOT_HOST = re.compile(r"://|[@/?#\s]")


def endpoint_host(url: str | None) -> str | None:
    """`host[:port]` of `url`, without scheme, user info, path or query."""
    if not url:
        return None
    parts = urlsplit(url if "//" in url else f"//{url}")
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    return f"{host}:{parts.port}" if parts.port else host or None


def _check_schema(data: dict, what: str) -> None:
    version = data.get("schema_version")
    if version != TRACE_SCHEMA:
        raise RunDirError(f"{what}: unknown schema_version {version!r} (expected {TRACE_SCHEMA})")


def _fsync_append(path: Path, line: str) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _replace(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _drop_partial_tail(path: Path) -> None:
    """Cut an unterminated last line (a crash mid-write) so the next append starts clean."""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return
    with open(path, "r+b") as f:
        f.truncate(data.rfind(b"\n") + 1)


class RunDir:
    """A replay run directory: create it, append records, read them back."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._recorded: set[str] | None = None
        self._stream_ids: set[str] | None = None

    @property
    def config_path(self) -> Path:
        return self.path / CONFIG

    @property
    def traces_path(self) -> Path:
        return self.path / TRACES

    @property
    def manifest_path(self) -> Path:
        return self.path / MANIFEST

    @property
    def probes_path(self) -> Path:
        return self.path / PROBES

    @property
    def snapshot_path(self) -> Path:
        return self.path / SNAPSHOT

    @classmethod
    def create(cls, path: str | Path, config: RunConfig, stream: Stream) -> RunDir:
        """A new run directory; refuses a directory that already holds a run."""
        run = cls(path)
        if run.config_path.exists():
            raise RunDirError(f"{run.path} already holds a run (use resume)")
        if config.stream_hash != stream.stream_hash:
            raise RunDirError("config.stream_hash does not match the stream")
        run.path.mkdir(parents=True, exist_ok=True)
        lines = [
            {
                "type": "stream",
                "schema_version": TRACE_SCHEMA,
                "params": stream.params.model_dump(),
                "dataset_revision": stream.dataset_revision,
                "stream_hash": stream.stream_hash,
                "unreplayable_evidence": stream.unreplayable_evidence,
                "unmatched_evidence": stream.unmatched_evidence,
            },
            *({"type": "turn", **t.model_dump()} for t in stream.turns),
            *({"type": "question", **q.model_dump()} for q in stream.questions),
        ]
        _replace(run.manifest_path, "".join(json.dumps(x) + "\n" for x in lines))
        _replace(run.config_path, config.model_dump_json(indent=1))
        return run

    def config(self) -> RunConfig:
        if not self.config_path.exists():
            raise RunDirError(f"no {CONFIG} in {self.path}")
        data = json.loads(self.config_path.read_text("utf-8"))
        _check_schema(data, str(self.config_path))
        return RunConfig.model_validate(data)

    def stream(self) -> Stream:
        """The stream as recorded in the manifest."""
        header: dict | None = None
        turns: list[Turn] = []
        questions: list[PlannedQuestion] = []
        for line in self.manifest_path.read_text("utf-8").splitlines():
            row = json.loads(line)
            kind = row.pop("type")
            if kind == "stream":
                header = row
            elif kind == "turn":
                turns.append(Turn.model_validate(row))
            elif kind == "question":
                questions.append(PlannedQuestion.model_validate(row))
        if header is None:
            raise RunDirError(f"{self.manifest_path}: no stream line")
        _check_schema(
            {"schema_version": header.get("schema_version", TRACE_SCHEMA)}, str(self.manifest_path)
        )
        if stream_hash(turns) != header["stream_hash"]:
            raise RunDirError(f"{self.manifest_path}: turns do not match the recorded stream_hash")
        return Stream(
            params=StreamParams.model_validate(header["params"]),
            dataset_revision=header["dataset_revision"],
            turns=turns,
            questions=questions,
            unreplayable_evidence=header.get("unreplayable_evidence", {}),
            unmatched_evidence=header.get("unmatched_evidence", {}),
            stream_hash=header["stream_hash"],
        )

    def check_stream(self, stream: Stream) -> None:
        recorded = self.config().stream_hash
        if recorded != stream.stream_hash:
            raise RunDirError(
                f"{self.path}: stream_hash {recorded[:12]}… does not match "
                f"this stream's {stream.stream_hash[:12]}…"
            )

    def records(self) -> Iterator[TurnRecord]:
        """Records in file order. An unterminated last line (a crash mid-write) is skipped,
        whether or not it parses, and the next `append` cuts it; any other bad line, an unknown
        schema version or a repeated turn id raises."""
        if not self.traces_path.exists():
            return
        lines = self.traces_path.read_bytes().split(b"\n")
        complete = lines[:-1]  # the last element is b"" or an unterminated line
        seen: set[str] = set()
        for number, raw in enumerate(complete, 1):
            if not raw.strip():
                continue
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise RunDirError(f"{self.traces_path}:{number}: not JSON") from None
            if not isinstance(data, dict):
                raise RunDirError(f"{self.traces_path}:{number}: not a record")
            _check_schema(data, f"{self.traces_path}:{number}")
            record = TurnRecord.model_validate(data)
            if record.turn_id in seen:
                raise RunDirError(f"{self.traces_path}:{number}: turn {record.turn_id} repeats")
            seen.add(record.turn_id)
            yield record

    def recorded_ids(self) -> set[str]:
        return {r.turn_id for r in self.records()}

    def last_record(self) -> TurnRecord | None:
        """The last record written, whatever its status (resume continues after it)."""
        last = None
        for last in self.records():
            pass
        return last

    def append(self, record: TurnRecord) -> None:
        """Append one record and flush it to disk; a turn id may be recorded once only."""
        if self._stream_ids is None:
            self._stream_ids = {t.id for t in self.stream().turns}
        if record.turn_id not in self._stream_ids:
            raise RunDirError(f"turn {record.turn_id} is not in the stream of {self.path}")
        if self._recorded is None:
            self._recorded = self.recorded_ids()
        if record.turn_id in self._recorded:
            raise RunDirError(f"turn {record.turn_id} is already recorded in {self.traces_path}")
        _drop_partial_tail(self.traces_path)
        _fsync_append(self.traces_path, record.model_dump_json() + "\n")
        self._recorded.add(record.turn_id)

    def write_probes(self, rows: list[ProbeRow], items: list[tuple[str, str]]) -> None:
        """Replace `probes.jsonl` and `snapshot.json` (each written atomically)."""
        _replace(self.probes_path, "".join(r.model_dump_json() + "\n" for r in rows))
        doc = {
            "schema_version": TRACE_SCHEMA,
            "items": [{"id": i, "text": t} for i, t in items],
        }
        _replace(self.snapshot_path, json.dumps(doc, indent=1) + "\n")

    def probes(self) -> list[ProbeRow] | None:
        """The recorded probes, or `None` when the run has none."""
        if not self.probes_path.exists():
            return None
        rows = []
        for number, line in enumerate(self.probes_path.read_text("utf-8").splitlines(), 1):
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                raise RunDirError(f"{self.probes_path}:{number}: not JSON") from None
            _check_schema(data, f"{self.probes_path}:{number}")
            rows.append(ProbeRow.model_validate(data))
        return rows

    def snapshot(self) -> dict[str, str] | None:
        """Item id -> text of the store's final contents, or `None` when not recorded."""
        if not self.snapshot_path.exists():
            return None
        try:
            data = json.loads(self.snapshot_path.read_text("utf-8"))
        except json.JSONDecodeError:
            raise RunDirError(f"{self.snapshot_path}: not JSON") from None
        _check_schema(data, str(self.snapshot_path))
        return {i["id"]: i["text"] for i in data["items"]}
