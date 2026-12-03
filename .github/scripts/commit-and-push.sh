#!/usr/bin/env bash
# Commit the given paths and push. Rebases onto any commits pushed since checkout,
# and retries, so a push to main during the run does not lose this run's files.
#
# Usage: commit-and-push.sh "commit message" path [path ...]
set -euo pipefail

message=$1
shift

git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git add -- "$@"
if git diff --cached --quiet; then
  echo "Nothing to commit."
  exit 0
fi
git commit -q -m "$message"

branch=$(git branch --show-current)
for attempt in 1 2 3; do
  if git pull -q --rebase origin "$branch" && git push -q origin "HEAD:$branch"; then
    echo "Pushed: $message"
    exit 0
  fi
  git rebase --abort 2>/dev/null || true
  echo "Push failed (attempt $attempt of 3); retrying."
  sleep $((attempt * 10))
done
exit 1
