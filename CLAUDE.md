# convomem-arena — agent guide

A Prime Intellect verifiers v1 environment (Environments Hub: `memcova/convomem-arena`) that turns
Salesforce ConvoMem into memory tasks for evaluation and RL, plus `vellum_eval`, which scores a
Vellum personal assistant's own memory on the same tasks.

The repo has two parts, and both matter. (1) **The environment**: `convomem_arena/` is a verifiers
package. The taskset ID `convomem-arena` maps to `import convomem_arena`, whose `__all__` lists
`ConvoMemTaskset` (`taskset.py`); `pyproject.toml` (name, version, `tags`, dependencies, hatch
wheel layout) and `README.md` (the Hub listing) are what the Hub publishes. Memory modes
`context` / `tools` (`servers/memory.py`, an MCP memory server) / `files`; scoring with ConvoMem's
official RIGHT/WRONG judges (`judges.py`) or the optional `exact_match.py`; dataset loading and
mixing in `data.py`. (2) **Tooling around it**: `vellum_eval/` (live a Vellum instance through a
persona's history, then ask and judge), `judge_check/` and `data_check/` (quality checkers), and
`scripts/vellum_adapter.py`. Docs are a MkDocs site in `docs/` (`mkdocs.yml`).

Distribution `convomem-arena` → `import convomem_arena`.
Python ≥3.11.

## Release phase
mvp. In mvp, only blockers are fixed inside a PR: the main path breaks on realistic
input; private data leaks on realistic input; a hard-rule violation; irreversible loss or overwrite of
the user's existing data (source files, history, remote repos) on a plausible invocation, even a
mistaken one, when a cheap guard would prevent it; or a test that falsely passes. Everything else is
filed as an `improvement` issue. Change this line to `hardening` before a first formal release.

## Real data
Real data: allowed. Agents may read real data on the maintainer's machine when a task needs it.

At every level: never commit real data, and never quote values from it in issues, PRs or commits (field
names, counts and shapes only). Tests use synthetic fixtures only. Read real data where it lives; never
copy it into the repo or worktree (use a scratch directory outside the repo). A stricter hard rule in
this file overrides the level.

## Where knowledge lives
- **GitHub and the repo are the source of truth:** issues, PRs, review threads, labels, plans and
  implementation notes in `.factory/designs/`, and this file. Decisions and their reasons go here, where
  the maintainer and every agent can see them.
- **Each PR's "## Handoff" section** says what changed and why, the key decisions, how to test, and
  what's open. Keep it current after every change, so the next agent or reviewer starts from it.
- **The factory run log** (`.factory/runs/`, gitignored) is a local cache and cost ledger. It points at
  PRs, commits and threads and never holds decisions.
- **Questions for the maintainer** go on the PR as inline review comments, with options and a
  recommendation. Work continues elsewhere until they're answered.

## Models
The factory skill (`.claude/skills/factory/`) runs in Claude Code or GitHub Copilot (the CLI or the app)
and gives each role its own model. Pass the role's model explicitly whenever you spawn it; the names
differ by harness.

| Role | Claude Code | GitHub Copilot |
|---|---|---|
| **Orchestrator**: your session; plans lanes, checks plans, runs the gates, merges | `opus` | `claude-opus-5.5` |
| **Builder**: plans, builds and fixes one issue; also the resume builder and issue writers | `sonnet` | `claude-sonnet-5.5` |
| **Reviewer**: the design reviewer and the code reviewer, fresh for each issue | `opus` | `claude-opus-5.5` |

`/model` shows and changes the session's model in both. To use other models, the maintainer edits this
table. An organization's policy can limit the models on offer: if a role's model isn't available, use the
closest one that is and say so in the run summary.

## Setup
uv sync --locked --extra dev    # same lockfile CI uses

## Definition of "checks pass" (identical to .github/workflows/ci.yml; run all, in order)
1. uvx ruff@0.17.4 format --check .         # ruff pinned to match CI
2. uvx ruff@0.17.4 check .
3. uv run --no-sync pytest -q               # offline: no network, no model, no real data
4. uv sync --locked --extra docs, then NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs build --strict
   (CI job "Docs build"; it runs on Python 3.12). Re-sync with --extra dev afterwards if you
   continue working.

If ci.yml changes, update this list to match. Never "fix" a failure by
changing lint rules, the ruff pin, or skipping tests.

## Hard rules
- The environment must stay a valid, publishable verifiers v1 package: `convomem_arena/__init__.py`
  keeps `ConvoMemTaskset` in `__all__`, and changes to `pyproject.toml`'s name, `tags`,
  dependencies or wheel layout, or to the README's Hub-facing content, need the approved design to
  say so. Keep `vf-validate convomem-arena --only-setup` working.
- Never publish to the Environments Hub (`prime env push`) or run `prime` commands that change
  anything; publishing is the maintainer's step. Never ask for or use `PRIME_API_KEY`.
- Judges, the agent client and the Vellum client stay injectable; tests use fakes (`FakeSource`,
  fake judges) and never reach Hugging Face, a model endpoint or a Vellum instance.
- Never commit ConvoMem dataset rows or downloaded data beyond small hand-written fixtures, and
  never commit eval outputs (`outputs/`).
- `vellum_eval` runs only against a dedicated, freshly hatched test instance, never the
  maintainer's personal assistant: its build restores snapshots over the instance's workspace.
- Never commit secrets, credentials, personal data or private datasets.
- Never upload anything to an external service (package indexes, dataset hubs,
  the Environments Hub, …), and never ask for or use credentials beyond what the workflows provide.
- Never call paid model endpoints. Code that needs an LLM takes an injectable
  client, and tests use a fake one.
- New dependencies only when the approved design lists them. Heavy or optional
  ones go behind an extra, and the base install must work without them.
- Never bump the version, publish a release, or edit release tooling unless the
  approved design says so explicitly.
- Never touch .github/workflows/ unless the approved design says so explicitly.
  Such changes go in a PR of their own.
- Every issue an agent files or refines (lanes, stubs, `improvement` issues, doc todos, lessons) has
  `### Background / problem`, `### What to fix` and `### Acceptance criteria` sections with real
  content: why it's needed with the evidence, what should be true when it's done, and checkable
  criteria (`.claude/skills/factory/references/issue-format.md`). Check with
  `python3 .claude/skills/factory/scripts/lanes.py spec-check`; refine an issue that fails before
  planning it.
- Every code change ships its docs in the same PR: new docs for new behaviour,
  and updates to any doc it makes wrong or stale (README, CHANGELOG,
  docstrings, `.factory/designs/`). Docs that disagree with the PR's code break
  this rule, so they're a blocker even in `mvp`. Mismatches outside the PR's
  diff aren't fixed in it: file them as sub-issues of the "Documentation
  tech-debt" issue.

## Style
- Match existing code style; ruff is the formatter of record.
- Small, reviewable diffs. No drive-by refactors.
- Type hints everywhere.
