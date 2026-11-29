"""A candidate overlay: config keys and workspace files applied on top of the clean instance.

`stage_build` restores a bundle over the workspace, which wipes anything applied before the run, so
the harness applies the overlay itself: after every restore, and again before the questions are
asked. Applying it twice is harmless: each step sets a value or copies a file.

`summary.json` records what was applied (keys, values, destinations and file hashes), never file
contents.
"""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Protocol


class OverlayTarget(Protocol):
    @property
    def workspace(self) -> Path: ...

    def config_set(self, key: str, value: str) -> None: ...


@dataclass(frozen=True)
class Overlay:
    config: list[tuple[str, str]] = field(default_factory=list)
    """`assistant config set KEY VALUE` pairs, in order. VALUE is parsed as JSON by the CLI."""
    files: list[tuple[Path, str]] = field(default_factory=list)
    """(source file, destination relative to the workspace)."""

    def __bool__(self) -> bool:
        return bool(self.config or self.files)

    def apply(self, inst: OverlayTarget) -> None:
        # Files first, so a config key that points at one never names a missing file.
        root = inst.workspace.resolve()
        for src, dest in self.files:
            target = inst.workspace / dest
            target.parent.mkdir(parents=True, exist_ok=True)
            # A symlink already in the workspace must not carry the copy outside it.
            if not target.resolve().is_relative_to(root):
                raise ValueError(f"workspace file {dest!r} resolves outside the workspace")
            shutil.copyfile(src, target)
        for key, value in self.config:
            inst.config_set(key, value)

    def describe(self) -> dict:
        return {
            "config": [{"key": k, "value": v} for k, v in self.config],
            "files": [
                {"dest": dest, "sha256": hashlib.sha256(src.read_bytes()).hexdigest()}
                for src, dest in self.files
            ],
        }


def parse_overlay(config: list[str] | None, files: list[str] | None) -> Overlay:
    """Parse `--config KEY=VALUE` and `--workspace-file SRC=DEST`; raise ValueError when bad."""
    pairs = []
    for item in config or []:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--config expects KEY=VALUE, got {item!r}")
        pairs.append((key.strip(), value))
    copies = []
    for item in files or []:
        src, sep, dest = item.rpartition("=")
        if not sep or not src or not dest:
            raise ValueError(f"--workspace-file expects SRC=DEST, got {item!r}")
        path = Path(src).expanduser()
        if not path.is_file():
            raise ValueError(f"--workspace-file source {src!r} is not a file")
        rel = PurePosixPath(dest)
        if rel.is_absolute() or ".." in rel.parts or dest.startswith("~"):
            raise ValueError(
                f"--workspace-file destination {dest!r} must stay inside the workspace"
            )
        copies.append((path.resolve(), rel.as_posix()))
    return Overlay(pairs, copies)
