# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SWE-bench Pro history cut (Cascade bring-up harness evals/trials.py, function trial): the original V1 images hold the
# upstream history including each task's fix commit. Keep only the base tree as a single-commit history. The task
# Dockerfile has checked out the base commit, so HEAD is the base.
set -e
cd /app 2>/dev/null || cd /testbed
base=$(git rev-parse HEAD)
git checkout --detach "$base"
git reset --hard "$base"
git clean -fd
git for-each-ref --format='delete %(refname)' | git update-ref --no-deref --stdin
rm -f .git/ORIG_HEAD .git/FETCH_HEAD .git/MERGE_HEAD .git/objects/info/alternates
echo "$base" > .git/shallow
git reflog expire --expire=now --all
git gc --prune=now --quiet
test "$(git rev-list --all HEAD --count)" = 1
test "$(git cat-file --batch-all-objects --batch-check='%(objecttype)' | grep -c '^commit$')" = 1
