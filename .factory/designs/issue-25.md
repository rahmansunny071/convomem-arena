# Design: LocalSource follow-ups from the PR #23 review (#25)

## Problem
A wrong `local_root` silently yields 0 tasks, while `data_check --local` errors. A `core_benchmark` symlinked to another disk, or a stray `.json` symlink that escapes the root, ends in a `ValueError` traceback. `data_check` creates the `--out` folder before it validates `--local`, so a wrong DIR leaves an empty folder. Docs still describe the Hub as the only source.

## Proposed approach
- `data.py`: new `LocalSource.check_layout()`. It raises `ValueError(f"no core_benchmark folder in {root}")` when `<root>/core_benchmark` is not a directory, and `ValueError(f"core_benchmark in {root} resolves outside the dataset folder")` when it escapes the root (one line, no traceback chain).
- `LocalSource.list_files` skips entries that resolve outside the root (stray `.json` symlinks). Why: it is listing, so skipping one stray file is harmless and `read_json` is never reached for it. `read_json` still raises `ValueError` for escaping paths (decided in #18).
- `taskset.py`: `load` calls `LocalSource(local_root).check_layout()` first, so the error names the path. Default config is untouched.
- `data_check/__main__.py`: build the source and call `check_layout()` (on `ValueError`, `p.error(f"--local: {e}")`) before `out.mkdir`. The message keeps the existing wording.
- Review follow-up: `read_json` raises `PathEscapesError(ValueError)` (new, in `data.py`). For a `LocalSource` only, `EvidenceStream._filler` and data_check's filler loading catch it next to `FileNotFoundError`, so an escaping filler file is treated like a missing one (no filler, data_check prints its note). A corrupt filler file (`JSONDecodeError`) still raises, and `HubSource` is not affected.
- Docstring/doc text: `data.py` module docstring, `docs/reference/architecture.md` (`data.py` line and data-flow diagram), `docs/concepts/tasks.md`, `docs/reference/configuration.md` (`local_root` row: error when the folder is missing), README local-folder section, `CHANGELOG.md` Unreleased entry.

## Alternatives rejected
- Skip escaping entries everywhere, including `core_benchmark`: a wrong root would again yield 0 tasks silently.
- Following symlinks out of the root: rejected by design in #18.

## Files & interfaces touched
- `convomem_arena/data.py` CHANGED: `check_layout`, `list_files`, module docstring.
- `convomem_arena/taskset.py` CHANGED: `load`.
- `convomem_arena/data_check/__main__.py` CHANGED: validate before `--out`.
- `tests/test_local_source.py` CHANGED.
- Docs above CHANGED.

## Test plan
Offline, synthetic `tmp_path` trees in `tests/test_local_source.py`: `check_layout` on a wrong root, a file named `core_benchmark`, and a `core_benchmark` symlink to an outside temp dir; `list_files` skips an escaping `.json` symlink; `load` on a wrong `local_root` raises naming the path; `data_check main` with a wrong `--local` exits with the message and creates no `--out` folder. Existing tests cover the default config.

## Risks
- Privacy: synthetic trees only. Licensing/deps: none new.
- Hub/verifiers: `local_root` default `None`; `vf-validate --only-setup` unchanged. `__all__` and pyproject untouched.
- Docs: README edit is limited to the local-folder section.

## Open questions
None.

## Size estimate
S

## Implementation notes (from the PR #26 Handoff)
- `LocalSource.check_layout()` raises a one-line `ValueError` when `<root>/core_benchmark` is missing, not a folder, or resolves outside the root; `ConvoMemTaskset.load` and `data_check --local` (before `--out` is created) call it.
- `list_files` skips `.json` entries that resolve outside the root; `read_json` raises `PathEscapesError` (a `ValueError` subclass) for escaping paths, and an escaping filler file counts as missing for a `LocalSource` only (code review blocker fix). Corrupt JSON and Hub errors still raise.
- Follow-up: escaping category or `<n>_evidence` subfolders still raise from `_resolve` → #27.
