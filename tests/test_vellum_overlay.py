"""The candidate overlay: parsing, guards, and where `stage_build` applies it."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pytest

from convomem_arena.vellum_eval import run
from convomem_arena.vellum_eval.overlay import Overlay, parse_overlay


class FakeInstance:
    def __init__(self, root: Path):
        self.root = root
        self.events: list[tuple] = []

    @property
    def workspace(self) -> Path:
        return self.root / "workspace"

    def config_set(self, key: str, value: str) -> None:
        self.events.append(("config", key, value))

    def restore(self, path: Path) -> None:
        self.events.append(("restore", path.name))

    def reset_vector_index(self) -> None:
        self.events.append(("reset_index",))

    def import_history(self, payload):
        self.events.append(("import",))
        return {"conversations": 0}

    def conversation_id_for_key(self, key):
        return None

    def run_retrospective_sweep(self, ids):
        return {}

    def consolidate(self):
        return {}

    def concept_pages(self):
        return {}

    def backup(self, path):
        return path


@pytest.fixture
def prompt(tmp_path):
    p = tmp_path / "selector.md"
    p.write_text("You pick memory sections.\n")
    return p


def test_parse_and_describe(prompt):
    o = parse_overlay(
        ['memory.v3.selectorPromptPath="rsi/selector.md"', "memory.v3.k=3"],
        [f"{prompt}=rsi/selector.md"],
    )
    assert o.config == [("memory.v3.selectorPromptPath", '"rsi/selector.md"'), ("memory.v3.k", "3")]
    d = o.describe()
    assert d["files"] == [
        {"dest": "rsi/selector.md", "sha256": hashlib.sha256(prompt.read_bytes()).hexdigest()}
    ]
    assert "You pick" not in str(d)


@pytest.mark.parametrize(
    "config,files",
    [
        (["novalue"], None),
        (["=1"], None),
        (None, ["missing.md=a.md"]),
        (None, ["{p}=/etc/x"]),
        (None, ["{p}=../out.md"]),
        (None, ["{p}=a/../../out.md"]),
        (None, ["{p}=~/x.md"]),
        (None, ["{p}"]),
    ],
)
def test_bad_overlay_refused(prompt, config, files):
    files = [f.format(p=prompt) for f in files] if files else None
    with pytest.raises(ValueError):
        parse_overlay(config, files)


def test_apply_copies_files_then_sets_config(tmp_path, prompt):
    inst = FakeInstance(tmp_path)
    o = parse_overlay(
        ["memory.v3.selectorPromptPath=rsi/selector.md"], [f"{prompt}=rsi/selector.md"]
    )
    o.apply(inst)
    assert (inst.workspace / "rsi/selector.md").read_text() == prompt.read_text()
    assert inst.events == [("config", "memory.v3.selectorPromptPath", "rsi/selector.md")]
    assert not Overlay()


def _plan():
    return argparse.Namespace(persona_file="p.json", seed=0, history=[], questions=[])


def _args(tmp_path, **kw):
    base = {
        "reuse_snapshot": False,
        "baseline": str(tmp_path / "clean.vbundle"),
        "no_snapshot": True,
    }
    return argparse.Namespace(**{**base, **kw})


def test_build_applies_overlay_after_restore_before_import(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "import_payload", lambda plan: {})
    inst = FakeInstance(tmp_path)
    o = Overlay(config=[("memory.substrate.consolidation_prompt_path", "c.md")])
    run.stage_build(inst, _plan(), tmp_path / "out", _args(tmp_path), o)
    kinds = [e[0] if e[0] != "config" else e[1] for e in inst.events]
    assert kinds.index("restore") < kinds.index("memory.substrate.consolidation_prompt_path")
    assert kinds.index("memory.substrate.consolidation_prompt_path") < kinds.index("import")


def test_reused_snapshot_gets_overlay(tmp_path):
    inst = FakeInstance(tmp_path)
    out = tmp_path / "runs" / "r1"
    snap = out.parent / "snapshots" / "p-s0-h0.vbundle"
    snap.parent.mkdir(parents=True)
    snap.write_text("x")
    o = Overlay(config=[("memory.v3.k", "3")])
    build = run.stage_build(inst, _plan(), out, _args(tmp_path, reuse_snapshot=True), o)
    assert "reused_snapshot" in build
    assert inst.events == [
        ("restore", "p-s0-h0.vbundle"),
        ("reset_index",),
        ("config", "memory.v3.k", "3"),
    ]


def test_cli_rejects_bad_overlay_before_running():
    with pytest.raises(SystemExit, match="workspace"):
        run.main(
            ["--source", ".", "--instance", "x", "--list-personas", "--workspace-file", "a=/b"]
        )


def test_apply_refuses_symlink_out_of_workspace(tmp_path, prompt):
    inst = FakeInstance(tmp_path)
    inst.workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (inst.workspace / "rsi").symlink_to(outside)
    with pytest.raises(ValueError, match="outside the workspace"):
        parse_overlay(None, [f"{prompt}=rsi/selector.md"]).apply(inst)
    assert not (outside / "selector.md").exists()


def test_build_with_no_retrospective_done_fails(tmp_path):
    class Stalled(FakeInstance):
        def run_retrospective_sweep(self, ids):
            return {"done": 0, "wanted": 3, "missing": ["a", "b", "c"], "seconds": 900}

        def backup(self, path):
            self.events.append(("backup",))
            return path

    inst = Stalled(tmp_path)
    with pytest.raises(RuntimeError, match="0 of 3 retrospectives"):
        run.stage_build(
            inst, _plan(), tmp_path / "out", _args(tmp_path, no_snapshot=False), Overlay()
        )
    assert not any(e[0] == "backup" for e in inst.events)  # nothing is snapshotted


def test_build_with_some_retrospectives_done_continues(tmp_path):
    class Partial(FakeInstance):
        def run_retrospective_sweep(self, ids):
            return {"done": 2, "wanted": 3, "missing": ["c"], "seconds": 900}

    build = run.stage_build(
        Partial(tmp_path), _plan(), tmp_path / "out", _args(tmp_path), Overlay()
    )
    assert build["retrospectives"]["done"] == 2
