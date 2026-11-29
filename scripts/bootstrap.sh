#!/usr/bin/env bash
# One-time setup for a repo generated from amplifactory. Safe to re-run.
#
#   ./scripts/bootstrap.sh --public    # recommended where allowed: rulesets work, Actions minutes are free
#   ./scripts/bootstrap.sh --private   # EMU (enterprise-managed) accounts: the only choice. Rulesets on
#                                      # private repos need a plan that supports them (GitHub Pro or up)
#
# Does: uv lock, first commit, create + push the GitHub repo, factory labels, the
# "Documentation tech-debt" tracking issue, a ruleset protecting main (when the
# plan allows it), a Project board, and fork-PR approval.
# Does NOT: set up an agent or a secret. The factory skill runs in GitHub Copilot or Claude Code;
# the GitHub Actions mode is off (actions_agent: none), so no agent token is needed.
set -euo pipefail
# Under pipefail, never end a pipe in grep -q: it exits at the first match, the writer gets SIGPIPE and
# the pipeline reads as a failure. Send grep's output to /dev/null so it reads all its input.

REPO="rahmansunny071/convomem-arena"
DESCRIPTION="ConvoMem conversational-memory tasks: answer questions about a user's past conversations, delivered in context, through memory tools, or as files (official ConvoMem LLM judges)."
LABELS=(factory:design factory:designing design:approved factory:building factory:review factory:blocked factory:needs-maintainer factory:ready-to-merge improvement lane P0 P1 P2 P3 documentation)
DOC_DEBT_TITLE="Documentation tech-debt"   # the factory skill finds this issue by its exact title
PROJECT_TITLE="convomem-arena factory"
CHECKS=("Tests (Python 3.11)" "Tests (Python 3.12)" "Lint")

visibility=""
for arg in "$@"; do
  case "$arg" in
    --public) visibility=public ;;
    --private) visibility=private ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done
if [ -z "$visibility" ]; then
  echo "Choose --public or --private." >&2
  exit 2
fi

for tool in uv git gh; do
  command -v "$tool" >/dev/null || { echo "missing required tool: $tool" >&2; exit 1; }
done
cd "$(dirname "$0")/.."

step() { printf '\n== %s\n' "$*"; }

step "Lockfile"
uv lock

step "Local git repository"
if [ ! -d .git ]; then
  git init -q -b main
fi
if ! git rev-parse -q --verify HEAD >/dev/null; then
  git add -A
  git commit -q -m "Scaffold convomem-arena from amplifactory"
  echo "created the first commit"
else
  echo "already has commits"
fi

step "GitHub repository ($visibility)"
if gh repo view "$REPO" >/dev/null 2>&1; then
  echo "$REPO already exists"
  git remote get-url origin >/dev/null 2>&1 || git remote add origin "git@github.com:$REPO.git"
  git fetch -q origin main 2>/dev/null || true
  if ! git rev-parse -q --verify origin/main >/dev/null; then
    git push -u origin main
  elif git merge-base --is-ancestor main origin/main; then
    echo "local main has nothing to push (origin/main is up to date or ahead; git pull to catch up)"
  elif git merge-base --is-ancestor origin/main main; then
    git push -u origin main
  else
    echo "local main and origin/main have diverged: reconcile them (git pull --rebase), then re-run" >&2
    exit 1
  fi
else
  gh repo create "$REPO" "--$visibility" --source . --remote origin --push --description "$DESCRIPTION"
fi

step "Factory labels"
for label in "${LABELS[@]}"; do
  gh label create "$label" -R "$REPO" --force >/dev/null
  echo "  $label"
done

step "Documentation tech-debt issue"
num=$(gh issue list -R "$REPO" --state open --label documentation --limit 1000 --json number,title \
  --jq ".[] | select(.title == \"$DOC_DEBT_TITLE\") | .number" | head -1)
if [ -n "$num" ]; then
  echo "already present: #$num"
else
  url=$(gh issue create -R "$REPO" --title "$DOC_DEBT_TITLE" --label documentation --label P2 --body \
"Tracking issue for documentation todos (README, CHANGELOG, docstrings, design notes) that are not blockers.

Each todo is a **sub-issue** of this one (labels \`documentation\`, \`improvement\`, \`P2\`). A fix can ride along
with the next PR that touches the same file; that PR closes the sub-issue. Keep this title: the factory skill
finds the issue by it.")
  echo "created: $url"
fi

step "Ruleset protecting main"
if gh api "repos/$REPO/rulesets" --jq '.[].name' 2>/dev/null | grep -x "Protect main" >/dev/null; then
  echo "already present"
else
  checks_json=$(printf '{"context":"%s"},' "${CHECKS[@]}")
  checks_json="[${checks_json%,}]"
  ruleset=$(cat <<JSON
{
  "name": "Protect main",
  "target": "branch",
  "enforcement": "active",
  "conditions": { "ref_name": { "include": ["~DEFAULT_BRANCH"], "exclude": [] } },
  "bypass_actors": [ { "actor_id": 5, "actor_type": "RepositoryRole", "bypass_mode": "pull_request" } ],
  "rules": [
    { "type": "deletion" },
    { "type": "non_fast_forward" },
    { "type": "pull_request", "parameters": {
        "required_approving_review_count": 1,
        "dismiss_stale_reviews_on_push": true,
        "require_code_owner_review": true,
        "require_last_push_approval": true,
        "required_review_thread_resolution": true } },
    { "type": "required_status_checks", "parameters": {
        "strict_required_status_checks_policy": false,
        "required_status_checks": $checks_json } }
  ]
}
JSON
)
  if echo "$ruleset" | gh api -X POST "repos/$REPO/rulesets" --input - >/dev/null 2>&1; then
    echo "created: no deletion or force push; PR + 1 approval; all conversations resolved; checks: ${CHECKS[*]}"
  else
    echo "WARNING: could not create the ruleset (private repos need a plan with rulesets, such as GitHub Pro). main is NOT protected." >&2
  fi
fi

step "Project board"
if ! gh auth status 2>&1 | grep "'project'" >/dev/null; then
  echo "skipped: your gh login lacks the 'project' scope. Run: gh auth refresh -h github.com -s project"
  echo "         then re-run this script (it's safe to re-run)."
else
  OWNER="${REPO%%/*}"
  num=$(gh project list --owner "$OWNER" --format json --jq ".projects[] | select(.title == \"$PROJECT_TITLE\") | .number" | head -1)
  if [ -z "$num" ]; then
    num=$(gh project create --owner "$OWNER" --title "$PROJECT_TITLE" --format json --jq .number)
    echo "created project #$num: $PROJECT_TITLE"
  else
    echo "project #$num already exists: $PROJECT_TITLE"
  fi
  gh project link "$num" --owner "$OWNER" --repo "$REPO" >/dev/null 2>&1 || true
  if ! gh project field-list "$num" --owner "$OWNER" --format json --jq '.fields[].name' | grep -x Priority >/dev/null; then
    gh project field-create "$num" --owner "$OWNER" --name Priority --data-type SINGLE_SELECT \
      --single-select-options "P0,P1,P2,P3" >/dev/null
    echo "added the Priority field (P0–P3)"
  fi
  echo "linked to $REPO. Group by Parent issue to see lanes; the factory skill adds issues to it."
fi

step "Fork pull requests"
if [ "$visibility" = public ]; then
  gh api -X PUT "repos/$REPO/actions/permissions/fork-pr-contributor-approval" \
    -f approval_policy=all_external_contributors >/dev/null
  echo "workflows from fork PRs need approval for all external contributors"
else
  echo "private repo: only collaborators can fork; nothing to set"
fi

cat <<EOF

Done: https://github.com/$REPO

Remaining (manual):
  1. Start GitHub Copilot in this repo (copilot, or the Copilot app), or Claude Code (claude), on the
     orchestrator model in CLAUDE.md → Models. Then say "brainstorm X into issues" or "run the factory".
     The factory skill works from here and needs no secret. CI runs on GitHub-hosted runners.
     Where they're off (EMU accounts), say "set up CI runners": the factory-ci skill sets up CI on
     this Mac (a runner pool, opt-in).
  2. Keep yourself the only collaborator with Triage access or higher.
  3. The GitHub Actions mode is off (actions_agent: none). To add it, in a PR of its own:
       uvx copier update --data actions_agent=copilot    # or actions_agent=claude
EOF
