#!/usr/bin/env bash
# Update the orion checkout from GitHub. Results are produced on orion, synced to etracker1 and committed there, so the
# same files come back as tracked copies of what is already on disk untracked; a plain `git pull` refuses to overwrite
# them. This removes untracked files that are byte-identical to the incoming version (anything that differs is kept
# and reported, and the pull is left to the operator), fast-forwards, and moves the vllm_fork submodule to its pin.
#   bash hpc/orion/pull.sh
set -euo pipefail
REPO=${REPO:-$HOME/multi_modal_parallelism}; cd "$REPO"
git fetch -q origin
same=0; differ=0
while IFS= read -r f; do
  [ -f "$f" ] || continue
  git ls-files --error-unmatch "$f" >/dev/null 2>&1 && continue
  if git show "origin/main:$f" 2>/dev/null | cmp -s - "$f"; then rm -f "$f"; same=$((same+1)); else differ=$((differ+1)); echo "   differs from origin/main, kept: $f"; fi
done < <(git diff --name-only --diff-filter=A HEAD origin/main)
[ "$differ" -eq 0 ] || { echo "$differ untracked file(s) differ from the incoming version; resolve by hand"; exit 1; }
git pull -q --ff-only
git submodule update --init vllm_fork >/dev/null 2>&1 || echo "   (submodule update skipped: $(git -C vllm_fork status --short | wc -l) local change(s) in vllm_fork?)"
echo "== $(git log --oneline -1 | cut -c1-90)"
echo "== vllm_fork $(git -C vllm_fork log --oneline -1 | cut -c1-90)"
[ "$same" -eq 0 ] || echo "   ($same identical untracked copies replaced by the tracked files)"
