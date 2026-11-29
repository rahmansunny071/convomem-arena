"""Offline tests for LocalSource, `data_check --local` and the taskset's `local_root`."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest

from convomem_arena.data import EvidenceStream, LocalSource
from convomem_arena.data_check import __main__ as data_check
from convomem_arena.taskset import ConvoMemConfig, ConvoMemTaskset

FIXTURE = Path(__file__).parent / "fixtures" / "local_dataset"
EVIDENCE = "core_benchmark/evidence_questions"


def tree_hash(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def no_hub(*args, **kwargs):
    raise AssertionError("the Hub must not be used")


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """A writable copy, so the tests can add files and check the source leaves it alone."""
    copy = tmp_path / "ds"
    shutil.copytree(FIXTURE, copy)
    return copy


def test_list_files_sorted_json_only_and_missing_folder_is_empty(dataset):
    (dataset / EVIDENCE / "user_evidence/1_evidence/a.json").write_text("{}")
    (dataset / EVIDENCE / "user_evidence/1_evidence/notes.txt").write_text("x")
    (dataset / EVIDENCE / "user_evidence/1_evidence/sub.json").mkdir()
    source = LocalSource(dataset)
    assert source.list_files(f"{EVIDENCE}/user_evidence/1_evidence") == ["a.json", "me.json"]
    assert source.list_files(f"{EVIDENCE}/preference_evidence/1_evidence") == []
    assert source.list_files("core_benchmark/nope") == []


def test_read_json_roundtrips_and_extra_keys_survive(dataset):
    payload = LocalSource(dataset).read_json(f"{EVIDENCE}/user_evidence/1_evidence/me.json")
    item = payload["evidence_items"][0]
    assert item["topics"] == ["food"]
    assert item["conversations"][0]["topic"] == ["dinner", "weeknights"]


def test_missing_file_raises_file_not_found(dataset):
    with pytest.raises(FileNotFoundError):
        LocalSource(dataset).read_json("core_benchmark/filler_conversations/ghost.json")


def test_paths_outside_root_are_rejected(dataset, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.json").write_text("{}")
    (dataset / "link").symlink_to(outside, target_is_directory=True)
    source = LocalSource(dataset)
    with pytest.raises(ValueError):
        source.read_json("../outside/x.json")
    with pytest.raises(ValueError):
        source.read_json("link/x.json")
    with pytest.raises(ValueError):
        source.list_files("link")


def test_data_check_local_runs_without_the_hub_and_leaves_the_dataset_alone(
    dataset, tmp_path, monkeypatch
):
    monkeypatch.setattr("convomem_arena.data_check.__main__.HubSource", no_hub)
    before = tree_hash(dataset)
    out = tmp_path / "out"
    data_check.main(["--local", str(dataset), "--out", str(out)])
    assert tree_hash(dataset) == before
    report = (out / "report.md").read_text()
    assert "4 items from 1 personas. Filler checks ran on 4 items (1 personas)." in report
    assert (out / "flags.jsonl").read_text().count("\n") == 4
    assert (out / "review.md").exists()
    categories = {
        line.split('"category":"')[1].split('"')[0] for line in (out / "flags.jsonl").open()
    }
    assert categories == {"user_facts", "changing_facts"}  # absent category folders are skipped


def test_data_check_local_skips_a_persona_without_filler(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr("convomem_arena.data_check.__main__.HubSource", no_hub)
    (dataset / "core_benchmark/filler_conversations/me.json").unlink()
    out = tmp_path / "out"
    data_check.main(["--local", str(dataset), "--out", str(out)])
    assert "Filler checks ran on 0 items (0 personas)." in (out / "report.md").read_text()


def test_data_check_local_needs_a_core_benchmark_folder(tmp_path):
    with pytest.raises(SystemExit) as err:
        data_check.main(["--local", str(tmp_path), "--out", str(tmp_path / "out")])
    assert err.value.code == 2


def test_data_check_without_local_builds_the_hub_source(tmp_path, monkeypatch):
    built = []

    class FakeHub:
        def __init__(self) -> None:
            built.append(self)

        def list_files(self, folder: str) -> list[str]:
            return []

        def read_json(self, path: str) -> dict:
            raise AssertionError("nothing to read")

    monkeypatch.setattr("convomem_arena.data_check.__main__.HubSource", FakeHub)
    data_check.main(["--out", str(tmp_path / "out")])
    assert len(built) == 1


def test_stream_without_filler_file_gives_empty_filler_and_other_errors_still_raise(dataset):
    (dataset / "core_benchmark/filler_conversations/me.json").unlink()
    assert EvidenceStream(LocalSource(dataset), seed=0).filler("me.json") == []

    class Broken:
        def read_json(self, path: str) -> dict:
            raise FileNotFoundError(path)

    with pytest.raises(FileNotFoundError):
        EvidenceStream(Broken(), seed=0).filler("me.json")  # type: ignore[arg-type]


def test_taskset_loads_a_local_dataset_without_the_hub(monkeypatch):
    monkeypatch.setattr("convomem_arena.taskset.HubSource", no_hub)
    config = ConvoMemConfig(local_root=str(FIXTURE), context_sizes=[1, 4])
    tasks = list(ConvoMemTaskset(config))
    # 4 items x 2 context sizes; categories without folders add nothing
    assert len(tasks) == 8
    assert {t.data.category for t in tasks} == {"user_facts", "changing_facts"}
    assert all("me" in t.data.id for t in tasks)
    biggest = max(tasks, key=lambda t: t.data.num_conversations)
    assert biggest.data.num_conversations == 4


def test_check_layout_accepts_a_good_dataset_and_names_a_wrong_root(dataset, tmp_path):
    LocalSource(dataset).check_layout()
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no core_benchmark folder in") as err:
        LocalSource(empty).check_layout()
    assert str(empty.resolve()) in str(err.value)
    (empty / "core_benchmark").write_text("not a folder")
    with pytest.raises(ValueError, match="no core_benchmark folder"):
        LocalSource(empty).check_layout()


def test_check_layout_rejects_a_core_benchmark_symlinked_outside(tmp_path):
    outside = tmp_path / "outside" / "core_benchmark"
    outside.mkdir(parents=True)
    root = tmp_path / "root"
    root.mkdir()
    (root / "core_benchmark").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="resolves outside the dataset folder"):
        LocalSource(root).check_layout()


def test_list_files_skips_a_json_symlink_that_escapes_the_root(dataset, tmp_path):
    secret = tmp_path / "elsewhere.json"
    secret.write_text("{}")
    folder = dataset / EVIDENCE / "user_evidence/1_evidence"
    (folder / "link.json").symlink_to(secret)
    assert LocalSource(dataset).list_files(f"{EVIDENCE}/user_evidence/1_evidence") == ["me.json"]


def test_taskset_with_a_wrong_local_root_raises_naming_the_path(tmp_path, monkeypatch):
    monkeypatch.setattr("convomem_arena.taskset.HubSource", no_hub)
    wrong = tmp_path / "typo"
    wrong.mkdir()
    with pytest.raises(ValueError, match="no core_benchmark folder in") as err:
        list(ConvoMemTaskset(ConvoMemConfig(local_root=str(wrong))))
    assert str(wrong.resolve()) in str(err.value)


def test_data_check_with_a_wrong_local_dir_creates_no_out_folder(tmp_path, capsys):
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as err:
        data_check.main(["--local", str(tmp_path / "missing"), "--out", str(out)])
    assert err.value.code == 2
    assert "no core_benchmark folder in" in capsys.readouterr().err
    assert not out.exists()


def escaping_filler(dataset: Path, tmp_path: Path) -> None:
    filler = dataset / "core_benchmark/filler_conversations/me.json"
    outside = tmp_path / "outside" / "me.json"
    outside.parent.mkdir()
    shutil.move(filler, outside)
    filler.symlink_to(outside)


def test_data_check_local_treats_an_escaping_filler_file_as_missing(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr("convomem_arena.data_check.__main__.HubSource", no_hub)
    escaping_filler(dataset, tmp_path)
    out = tmp_path / "out"
    data_check.main(["--local", str(dataset), "--out", str(out)])
    assert "Filler checks ran on 0 items (0 personas)." in (out / "report.md").read_text()


def test_taskset_local_treats_an_escaping_filler_file_as_missing(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr("convomem_arena.taskset.HubSource", no_hub)
    escaping_filler(dataset, tmp_path)
    config = ConvoMemConfig(local_root=str(dataset), context_sizes=[4])
    tasks = list(ConvoMemTaskset(config))
    assert tasks
    assert all(t.data.num_conversations == len(t.data.evidence_positions) for t in tasks)


def test_a_corrupt_local_filler_file_still_raises(dataset):
    (dataset / "core_benchmark/filler_conversations/me.json").write_text("{not json")
    with pytest.raises(ValueError):
        EvidenceStream(LocalSource(dataset), 0).filler("me.json")
