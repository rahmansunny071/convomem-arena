"""Where was a missed fact lost: never captured, or dropped by consolidation?

    python -m convomem_arena.vellum_eval.probe outputs/vellum-eval/<run-id> [<run-dir> ...]

For each `vellum_eval` run directory, the probe opens the build's memory snapshot (the
`.vbundle` named by `build.json`: `snapshot`, or `reused_snapshot` for a reused build) and checks
every fact question (`user_facts`, `changing_facts`) with the same `contains_answer` matcher the
run uses:

- `in_buffer`: the answer is in the capture buffer (`memory/buffer.md` plus `memory/archive/*.md`,
  which keeps every entry after consolidation drains the buffer).
- `in_pages`: the answer is in the concept pages (`memory/concepts/**/*.md`).

A fact that is in neither was never captured; one in the buffer but not in the pages was dropped
by consolidation. The result is `probe.json` in the run directory: question ids, categories,
booleans, counts and per-category rates. It never holds question, answer or memory text. The
snapshot is read in place (a gzip tar, members read into memory, nothing extracted).
"""

from __future__ import annotations

import argparse
import json
import re
import tarfile
from pathlib import Path, PurePosixPath

from convomem_arena.vellum_eval.plan import EvalPlan
from convomem_arena.vellum_eval.run import contains_answer

PROBE_SCHEMA = 1
PROBE_CATEGORIES = ("user_facts", "changing_facts")
# A Vellum buffer or archive entry: `- [Mon D, h:mm AM] text`.
ENTRY = re.compile(r"^- \[[A-Z][a-z]{2} \d{1,2}, \d{1,2}:\d{2} [AP]M\] ", re.MULTILINE)


class MemoryText:
    """The buffer, archive and concept-page text of one snapshot, keyed by workspace path."""

    def __init__(self, buffer: str, archive: dict[str, str], pages: dict[str, str]):
        self.buffer = buffer
        self.archive = archive
        self.pages = pages

    @property
    def captured(self) -> str:
        return "\n".join([self.buffer, *self.archive.values()])

    @property
    def page_text(self) -> str:
        return "\n".join(self.pages.values())


def _workspace_path(name: str) -> str | None:
    """`memory/...` for a bundle member under `workspace/`, or None. Unsafe names are skipped."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        return None
    parts = [p for p in path.parts if p not in ("", ".")]
    if "workspace" not in parts:
        return None
    rest = parts[parts.index("workspace") + 1 :]
    return "/".join(rest) if rest and rest[0] == "memory" else None


def read_snapshot(path: Path) -> MemoryText:
    """Read the memory files of a `.vbundle` without extracting it."""
    buffer = ""
    archive: dict[str, str] = {}
    pages: dict[str, str] = {}
    with tarfile.open(path, "r:*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            rel = _workspace_path(member.name)
            if rel is None or not rel.endswith(".md"):
                continue
            f = tar.extractfile(member)
            if f is None:
                continue
            text = f.read().decode("utf-8", errors="replace")
            if rel == "memory/buffer.md":
                buffer = text
            elif rel.startswith("memory/archive/") and rel.count("/") == 2:
                archive[rel] = text
            elif rel.startswith("memory/concepts/"):
                pages[rel] = text
    return MemoryText(buffer, archive, pages)


def snapshot_path(run_dir: Path, build: dict) -> Path | None:
    """The build's snapshot, also found next to the run if the recorded path moved."""
    named = build.get("snapshot") or build.get("reused_snapshot")
    if not named:
        return None
    path = Path(named).expanduser()
    if path.is_file():
        return path
    moved = run_dir.parent / "snapshots" / path.name
    return moved if moved.is_file() else None


def _rate(rows: list[dict], key: str) -> float | None:
    return round(sum(r[key] for r in rows) / len(rows), 4) if rows else None


def probe_run(run_dir: Path) -> dict:
    """The probe result for one run directory (also written to `probe.json`)."""
    run_dir = run_dir.resolve()
    plan = EvalPlan.model_validate_json((run_dir / "plan.json").read_text())
    build_file = run_dir / "build.json"
    build = json.loads(build_file.read_text()) if build_file.is_file() else {}
    facts = [q for q in plan.questions if q.category in PROBE_CATEGORIES]
    snap = snapshot_path(run_dir, build)
    result: dict = {
        "schema": PROBE_SCHEMA,
        "run_dir": run_dir.name,
        "persona_file": plan.persona_file,
        "seed": plan.seed,
        "snapshot": None,
        "reused": bool(build.get("reused_snapshot")),
        "fact_questions": len(facts),
    }
    if snap is None:
        result["questions"] = []
        return result
    mem = read_snapshot(snap)
    captured, page_text = mem.captured, mem.page_text
    rows = []
    for q in facts:
        in_buffer = contains_answer(captured, q.answer, question=q.question)
        in_pages = contains_answer(page_text, q.answer, question=q.question)
        rows.append(
            {
                "question_id": q.id,
                "category": q.category,
                "in_buffer": in_buffer,
                "in_pages": in_pages,
            }
        )
    by_cat = {}
    for cat in PROBE_CATEGORIES:
        cat_rows = [r for r in rows if r["category"] == cat]
        if cat_rows:
            by_cat[cat] = {
                "n": len(cat_rows),
                "capture_rate": _rate(cat_rows, "in_buffer"),
                "write_rate": _rate(cat_rows, "in_pages"),
            }
    result.update(
        {
            "snapshot": snap.name,
            "counts": {
                "buffer_entries": len(ENTRY.findall(mem.buffer)),
                "archive_files": len(mem.archive),
                "archive_entries": sum(len(ENTRY.findall(t)) for t in mem.archive.values()),
                "pages": len(mem.pages),
            },
            "questions": rows,
            "categories": by_cat,
            "overall": {
                "n": len(rows),
                "capture_rate": _rate(rows, "in_buffer"),
                "write_rate": _rate(rows, "in_pages"),
                "never_captured": sum(not r["in_buffer"] and not r["in_pages"] for r in rows),
                "lost_in_consolidation": sum(r["in_buffer"] and not r["in_pages"] for r in rows),
            },
        }
    )
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m convomem_arena.vellum_eval.probe",
        description="Capture and write probe for vellum_eval run directories.",
    )
    p.add_argument("run_dirs", nargs="+", type=Path, help="vellum_eval run directories")
    p.add_argument("--print", action="store_true", help="also print each result as JSON")
    args = p.parse_args(argv)
    status = 0
    for run_dir in args.run_dirs:
        if not (run_dir / "plan.json").is_file():
            print(f"{run_dir}: no plan.json, skipped")
            status = 1
            continue
        try:
            result = probe_run(run_dir)
        except (tarfile.TarError, OSError) as err:
            print(f"{run_dir}: unreadable snapshot ({type(err).__name__}), skipped")
            status = 1
            continue
        (run_dir / "probe.json").write_text(json.dumps(result, indent=1, sort_keys=True))
        if args.print:
            print(json.dumps(result, sort_keys=True))
        else:
            overall = result.get("overall") or {}
            print(
                f"{run_dir}: snapshot={result['snapshot']} facts={result['fact_questions']} "
                f"capture={overall.get('capture_rate')} write={overall.get('write_rate')}"
            )
    return status


if __name__ == "__main__":
    raise SystemExit(main())
