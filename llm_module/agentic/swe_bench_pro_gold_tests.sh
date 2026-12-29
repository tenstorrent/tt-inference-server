# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# Verifier side of the SWE-bench Pro history cut, loaded through BASH_ENV by the task's test.sh. test.sh takes the
# gold test files with `git checkout <fix commit> -- <files>`, and the cut removed that commit. When the commit is
# absent, the same files are rebuilt as the fix commit has them: the base version, then the task's test_patch
# (both from /tests/config.json, which reaches the container only at verification). Every other git call is unchanged.
git() {
    if [ "$1" = checkout ] && [ "$3" = -- ] && ! command git cat-file -e "$2^{commit}" 2>/dev/null; then
        local base patch f rc
        base=$(python3 -c 'import json; print(json.load(open("/tests/config.json"))["base_commit"])') || return 1
        patch=$(mktemp)
        python3 -c 'import json,sys; sys.stdout.write(json.load(open("/tests/config.json"))["test_patch"])' > "$patch" || return 1
        shift 3
        set -- "$@"
        for f in "$@"; do
            if command git cat-file -e "$base:$f" 2>/dev/null; then
                command git checkout "$base" -- "$f" || return 1
            else
                command git rm -q --cached --ignore-unmatch -- "$f" && rm -f -- "$f"
            fi
        done
        local inc=()
        for f in "$@"; do inc+=("--include=$f"); done
        command git apply --index --whitespace=nowarn "${inc[@]}" "$patch"
        rc=$?
        rm -f "$patch"
        return $rc
    fi
    command git "$@"
}
