---
title: "How this repo is built"
description: "The agent factory: issues in lanes, a builder and a reviewer per issue, merge gates, and the rules that keep the environment publishable."
---

# How this repo is built: an agent factory

convomem-arena has two parts. **The environment** (`convomem_arena/`, the verifiers v1 taskset published on the Environments Hub as `memcova/convomem-arena`) is the product. **The development process** around it is an issue-driven agent factory from [amplifactory](https://github.com/rahmansunny071/amplifactory) (v0.17.0; the version is in `.claude/skills/factory/VERSION`). The factory changes the code; it never publishes the environment. Publishing to the Hub stays a manual step for the maintainer.

## Running the factory

Only the maintainer (@rahmansunny071) starts or advances work, merges to `main` or publishes anything. The factory runs from a Claude Code or GitHub Copilot session with the **`factory` skill** (`.claude/skills/factory/`); the Actions mode is off, so no agent runs on GitHub by itself.

1. Start Claude Code (`claude`) or GitHub Copilot (`copilot`) in this repo, on the orchestrator model from [`CLAUDE.md`](https://github.com/rahmansunny071/convomem-arena/blob/main/CLAUDE.md) → "Models".
2. Say **"brainstorm X into issues"** or **"organise the open issues into lanes"**. The orchestrator proposes lanes (priorities `P0` to `P3`) and ordered issues; after you confirm, it creates them.
3. Say **"run the factory"**. Per issue, a builder plans, builds and fixes on a `local/issue-N` branch and opens a PR that says "Closes #N" with a Handoff section; a fresh reviewer checks it against `CLAUDE.md`. The orchestrator merges when the gates pass, or labels the PR `factory:ready-to-merge` for you.
4. When it needs you, it asks inline on the PR, labels it `factory:needs-maintainer` and works on other issues. Reply in the thread, then say **"resume the factory"**.

The full guide is the [amplifactory docs site](https://rahmansunny071.github.io/amplifactory/).

## Rules that protect the environment

`CLAUDE.md` holds every rule the agents follow. These are specific to this repo:

- The taskset stays loadable and publishable: `convomem_arena/__init__.py` keeps `ConvoMemTaskset` in `__all__`, and changes to `pyproject.toml`'s name, `tags`, dependencies or wheel layout, or to the README's Hub-facing content, need an approved design.
- No agent runs `prime env push`, uses `PRIME_API_KEY`, calls a paid model endpoint or uploads anything.
- Tests stay offline: judges, the agent client and the Vellum client are injectable, and tests use fakes.
- No ConvoMem rows, downloaded data or eval outputs are committed.
- `vellum_eval` runs only against a dedicated, freshly hatched test instance.
- Real data: `with-approval`. An agent reads real data (for example a dataset built from your own sessions) only after you approve that source on the issue or PR, and never commits or quotes it.
- Every code change ships its docs, including this site and `CHANGELOG.md`, in the same PR.

## Checks

"Checks pass" means the same four steps as CI (`.github/workflows/ci.yml`): `ruff format --check`, `ruff check`, the offline tests on Python 3.11 and 3.12, and `mkdocs build --strict`. CI skips draft PRs. Two repository variables steer it: `FACTORY_RUNNER=local` runs the jobs on the maintainer's own runner pool (the `factory-ci` skill sets it up), and `FACTORY_CI=off` skips every job.

## Companion skills

- **`sync-root-factory`**: "sync the factory to the latest release" brings the repo up to the latest amplifactory tag as a PR (`copier update` under the hood, using `.copier-answers.yml`).
- **`factory-lesson`**: "file a factory lesson: …" files a factory problem as a `lesson` issue in amplifactory, after one confirmation and with no real data in the text.
- **`factory-ci`**: "set up CI runners" sets up a local runner pool for when GitHub-hosted runners are not an option.
