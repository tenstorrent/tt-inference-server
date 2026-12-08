# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""Codeforces Elo on open-r1/codeforces (verifiable-prompts, test split).

The test split holds 422 problems from late-2024 / early-2025 contests, each
with open-r1's ready-made C++17 prompt. A solution is judged like open-r1's
pass_fail mode: it must pass every official test plus open-r1's generated
tests, compared token-wise or with the problem's generated checker (a Python
program printing 1 for an accepted output). Judging compiles with the host's
g++ and runs the binary on this host under time, memory and output-size
limits, so the EvalTask must set allow_code_execution. Compiled programs and
checkers run with a scrubbed environment (no host credentials), in new user,
network, PID and mount namespaces, chrooted into a minimal root: no network, no
host file but the read-only system directories and the work directory, and the
whole process tree killed when a run ends (see _SANDBOX_ROOT_SCRIPT). A host that refuses
unprivileged namespaces refuses to judge unless CODEFORCES_ALLOW_UNISOLATED=1
opts in to running model-written code with the host's network and filesystem
access. Output that is not UTF-8, and a checker that exits non-zero, fail the
submission.

``codeforces_elo`` is the maximum-likelihood rating R under Codeforces'
problem-rating model, where a contestant rated R solves a problem rated r with
probability 1 / (1 + 10 ** ((r - R) / 400)) (a problem's rating is the
contestant rating with a 50% solve chance). Google does not publish how the
Gemma 4 card's Codeforces ELO is computed, so this is the closest public
protocol, not a reproduction of it.
"""

import logging
import os
import random
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from functools import lru_cache
from itertools import zip_longest

import datasets

LANGUAGE = "cpp"
# The CI runner is not a Codeforces judge machine: allow some headroom over
# the problem's time limit. Override with CODEFORCES_TIME_LIMIT_MULTIPLIER.
TIME_LIMIT_MULTIPLIER = float(os.environ.get("CODEFORCES_TIME_LIMIT_MULTIPLIER", "2.0"))
COMPILE_TIMEOUT_SEC = 120
CHECKER_TIMEOUT_SEC = 60
# Address-space limits count reserved but untouched memory, which Codeforces'
# peak-memory measurement does not; double the limit to compensate.
MEMORY_LIMIT_FACTOR = 2
# Rating buckets (lower bounds) for the round-robin order of process_docs.
RATING_BUCKETS = (1200, 1600, 2000, 2400)
SHUFFLE_SEED = 1234
ELO_RANGE = (0.0, 4000.0)
# Any file a judged program or checker writes, its stdout included, is capped
# here (RLIMIT_FSIZE): a runaway writer is killed instead of filling memory or
# disk. Codeforces outputs are a few MB at most.
OUTPUT_LIMIT_BYTES = 64 * 1024 * 1024
CHECKER_MEMORY_BYTES = 4 * 1024 * 1024 * 1024
_SYSTEM_PATH = "/usr/local/bin:/usr/bin:/bin"
# Opt-in for hosts without unprivileged namespaces: judged programs then run
# with the host's network and filesystem access (environment still scrubbed).
ALLOW_UNISOLATED_ENV = "CODEFORCES_ALLOW_UNISOLATED"

logger = logging.getLogger(__name__)

_CODE_BLOCK = re.compile(r"```([\w+#-]*)[ \t]*\n(.*?)```", re.DOTALL)
_CPP_TAGS = {"cpp", "c++", "cc", "cxx", "c"}


def process_docs(dataset):
    """Rated, non-interactive C++ prompts, interleaved round-robin across
    rating buckets so a --limit prefix spans the difficulty range."""
    # Refuse an unisolated host when the task loads, before any generation.
    _require_isolation()
    buckets = [[] for _ in range(len(RATING_BUCKETS) + 1)]
    for row in dataset:
        if (
            row["language"] != LANGUAGE
            or row["rating"] is None
            or row["interaction_format"]
            or not row["executable"]
        ):
            continue
        buckets[sum(row["rating"] >= b for b in RATING_BUCKETS)].append(row)
    rng = random.Random(SHUFFLE_SEED)
    for rows in buckets:
        rows.sort(key=lambda r: r["id"])
        rng.shuffle(rows)
    ordered = [row for group in zip_longest(*buckets) for row in group if row]
    return datasets.Dataset.from_list(ordered)


def extract_code(response: str):
    """The last C++ code block (or the last code block of any language)."""
    blocks = _CODE_BLOCK.findall(response or "")
    if not blocks:
        return None
    cpp = [code for tag, code in blocks if tag.lower() in _CPP_TAGS]
    return (cpp or [code for _, code in blocks])[-1]


@lru_cache(maxsize=8)
def _contest_generated_tests(contest_id: str):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    try:
        path = hf_hub_download(
            repo_id="open-r1/codeforces",
            filename=f"generated_tests/test_cases_{int(contest_id):04d}.parquet",
            repo_type="dataset",
        )
    except EntryNotFoundError:
        return {}
    df = pd.read_parquet(path).sort_values("test_i")
    return {
        problem_id: group[["input", "output"]].to_dict("records")
        for problem_id, group in df.groupby("problem_id")
    }


def _tests(doc):
    generated = []
    if doc["generated_tests"]:
        generated = _contest_generated_tests(doc["contest_id"]).get(doc["id"], [])
    return list(doc["official_tests"] or []) + generated


def _limit_resources(memory_bytes: int, cpu_seconds: int):
    # Best effort: an exception here would abort the whole scoring pass, and the
    # wall-clock timeout in judge() still bounds every run. Codeforces runs with
    # a stack as large as the memory limit.
    limits = (
        (resource.RLIMIT_AS, (memory_bytes, memory_bytes)),
        (resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1)),
        (resource.RLIMIT_STACK, (memory_bytes, memory_bytes)),
        (resource.RLIMIT_FSIZE, (OUTPUT_LIMIT_BYTES, OUTPUT_LIMIT_BYTES)),
    )

    def _apply():
        for limit, value in limits:
            try:
                resource.setrlimit(limit, value)
            except (ValueError, OSError):
                pass

    return _apply


def _sandbox_env(workdir: str, compiler_dir: str = "") -> dict:
    """The whole environment of a judged program, checker or compile: no host
    variable (HF_TOKEN, API keys, cloud credentials) is passed through."""
    path = f"{compiler_dir}:{_SYSTEM_PATH}" if compiler_dir else _SYSTEM_PATH
    return {
        "PATH": path,
        "HOME": workdir,
        "TMPDIR": workdir,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }


def _under(path: str, root: str) -> bool:
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


# Directories a judged program sees in its sandbox root, read-only: the
# compiled binary's shared libraries and the checker's interpreter live here.
_SANDBOX_SYSTEM_DIRS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32")

# Runs as root of the new user namespace, inside the new mount namespace, so no
# mount is visible outside it: a tmpfs root holding read-only binds of the
# system directories and the loader cache, the four harmless device nodes, an
# empty /tmp, and the work directory (read-write) at its own path; then chroot
# into it and exec the program from the work directory. Nothing else of the
# host filesystem (home, the repository, other results, /etc) is reachable.
_SANDBOX_ROOT_SCRIPT = r"""set -e
root=$1; work=$2; chroot_bin=$3; shift 3
mount -t tmpfs -o size=16m,mode=755 tmpfs "$root"
for d in /usr /bin /sbin /lib /lib32 /lib64 /libx32; do
  if [ -L "$d" ]; then
    ln -s "$(readlink "$d")" "$root$d"
  elif [ -d "$d" ]; then
    mkdir -p "$root$d"
    mount --rbind "$d" "$root$d"
    mount -o remount,bind,ro "$root$d"
  fi
done
mkdir -p "$root/etc" "$root/dev" "$root/tmp" "$root$work"
if [ -f /etc/ld.so.cache ]; then
  : > "$root/etc/ld.so.cache"
  mount --bind /etc/ld.so.cache "$root/etc/ld.so.cache"
  mount -o remount,bind,ro "$root/etc/ld.so.cache"
fi
for f in null zero random urandom; do
  : > "$root/dev/$f"
  mount --bind "/dev/$f" "$root/dev/$f"
done
mount --bind "$work" "$root$work"
exec "$chroot_bin" "$root" /bin/sh -c 'cd "$0" && exec "$@"' "$work" "$@"
"""


def _sandbox_prefix(workdir: str):
    """Command prefix that runs a judged program in new user, network, PID and
    mount namespaces, chrooted into a minimal root (_SANDBOX_ROOT_SCRIPT): no
    network, and no host file but the read-only system directories and its
    own work directory. None when unshare or chroot is missing.

    --pid --fork makes the program PID 1 of its own namespace: when it exits or
    is killed, the kernel kills every process it left behind, and
    --kill-child kills it when unshare itself is killed on a timeout."""
    unshare = shutil.which("unshare", path=_SYSTEM_PATH)
    chroot = shutil.which("chroot", path=f"/usr/sbin:/sbin:{_SYSTEM_PATH}")
    if not unshare or not chroot:
        return None
    workdir = os.path.realpath(workdir)
    root = os.path.join(workdir, ".sandbox_root")
    os.makedirs(root, exist_ok=True)
    return (
        unshare,
        "--user",
        "--map-root-user",
        "--net",
        "--pid",
        "--fork",
        "--kill-child",
        "--mount",
        "--",
        "/bin/sh",
        "-c",
        _SANDBOX_ROOT_SCRIPT,
        "codeforces_sandbox",
        root,
        workdir,
        chroot,
    )


@lru_cache(maxsize=None)
def _sandbox_available() -> bool:
    """Whether this host builds the sandbox: probed once by running ``true``
    in it. False where unprivileged namespaces are refused (Docker's default
    seccomp profile, Ubuntu 24.04's default AppArmor policy)."""
    with tempfile.TemporaryDirectory(prefix="codeforces_probe_") as workdir:
        prefix = _sandbox_prefix(workdir)
        if prefix is None:
            return False
        try:
            probe = subprocess.run(
                [*prefix, "true"],
                capture_output=True,
                timeout=30,
                env=_sandbox_env(workdir),
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        if probe.returncode != 0:
            logger.info(
                "codeforces_elo: sandbox probe failed: %s",
                probe.stderr.decode("utf-8", "replace").strip(),
            )
        return probe.returncode == 0


def _allow_unisolated() -> bool:
    return os.environ.get(ALLOW_UNISOLATED_ENV) == "1"


@lru_cache(maxsize=None)
def _warn_unisolated():
    logger.warning(
        "codeforces_elo: %s=1, so judged programs and checkers run with the "
        "host's network and filesystem access (the environment is still "
        "scrubbed)",
        ALLOW_UNISOLATED_ENV,
    )


def _refuse(why: str):
    raise RuntimeError(
        f"codeforces_elo runs model-written code only in a sandbox, and {why}. "
        "The sandbox needs unprivileged user, network, PID and mount namespaces "
        f"(unshare) and chroot. Set {ALLOW_UNISOLATED_ENV}=1 to run without "
        "isolation on a host you trust."
    )


def _require_isolation() -> None:
    """Refuse a host without the sandbox, unless ALLOW_UNISOLATED_ENV opts in."""
    if _sandbox_available():
        return
    if not _allow_unisolated():
        _refuse("this host cannot build it")
    _warn_unisolated()


def _isolation(program: str, workdir: str):
    """The sandbox prefix for running ``program`` from ``workdir``; () when
    ALLOW_UNISOLATED_ENV opts in to running without one. The sandbox only
    holds the system directories and the work directory, so a program
    elsewhere (an interpreter in a virtualenv) cannot run in it."""
    if _sandbox_available():
        if _under(program, workdir) or any(
            os.path.isdir(d) and _under(program, d) for d in _SANDBOX_SYSTEM_DIRS
        ):
            return _sandbox_prefix(workdir)
        if not _allow_unisolated():
            _refuse(f"{program} is outside the sandbox's system directories")
    elif not _allow_unisolated():
        _refuse("this host cannot build it")
    _warn_unisolated()
    return ()


def _checker_python() -> str:
    # Generated checkers use the standard library only, so the system
    # interpreter (inside the sandbox's /usr) runs them.
    return shutil.which("python3", path=_SYSTEM_PATH) or sys.executable


def _kill_tree(proc) -> None:
    """Kill the run's whole process group (it started a new session), then
    reap it. Without namespaces this is what stops a forked descendant from
    outliving its test; with them, the PID namespace already does."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    proc.wait()


def _run_judged(cmd, workdir, preexec, timeout, stdin_bytes=None):
    """Run ``cmd`` isolated; (returncode, stdout bytes), or None on timeout.
    stdout goes to a file under RLIMIT_FSIZE, so it is bounded. Every process
    the run started is killed when it ends or times out."""
    stdout_path = os.path.join(workdir, "stdout.bin")
    prefix = _isolation(cmd[0], workdir)
    with open(stdout_path, "wb") as stdout:
        proc = subprocess.Popen(
            [*prefix, *cmd],
            cwd=workdir,
            stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
            stdout=stdout,
            stderr=subprocess.DEVNULL,
            env=_sandbox_env(workdir),
            preexec_fn=preexec,
            start_new_session=True,
        )
        try:
            proc.communicate(stdin_bytes, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
        finally:
            _kill_tree(proc)
    with open(stdout_path, "rb") as f:
        return proc.returncode, f.read()


def _decode(data: bytes):
    """UTF-8 text, or None: output that is not UTF-8 fails the submission."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _outputs_match(workdir, test_input, expected, actual, checker) -> bool:
    if not checker:
        return actual.split() == expected.split()
    for name, text in (
        ("input.txt", test_input),
        ("correct_output.txt", expected),
        ("solution_output.txt", actual),
    ):
        with open(os.path.join(workdir, name), "w", encoding="utf-8") as f:
            f.write(text)
    result = _run_judged(
        [
            _checker_python(),
            "-I",
            "checker.py",
            "input.txt",
            "correct_output.txt",
            "solution_output.txt",
        ],
        workdir,
        _limit_resources(CHECKER_MEMORY_BYTES, CHECKER_TIMEOUT_SEC),
        CHECKER_TIMEOUT_SEC,
    )
    # A checker that crashes or exits non-zero gives no verdict, whatever it
    # printed before.
    if result is None or result[0] != 0:
        return False
    stdout = _decode(result[1])
    try:
        verdict = float(stdout.split()[-1])
    except (AttributeError, ValueError, IndexError):
        return False
    # Checkers print 0-1 (or 0-100); only a full score accepts the output.
    return abs(verdict - 1.0) < 1e-6 or abs(verdict - 100.0) < 1e-6


def judge(doc, response: str) -> bool:
    code = extract_code(response)
    if code is None:
        return False
    tests = _tests(doc)
    if not tests:
        return False
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("codeforces_elo needs g++ on the eval host")

    with tempfile.TemporaryDirectory(prefix="codeforces_") as workdir:
        # The sandbox binds the work directory at its resolved path.
        workdir = os.path.realpath(workdir)
        with open(os.path.join(workdir, "main.cpp"), "w", encoding="utf-8") as f:
            f.write(code)
        try:
            build = subprocess.run(
                [compiler, "-std=c++17", "-O2", "-pipe", "-o", "main", "main.cpp"],
                cwd=workdir,
                capture_output=True,
                timeout=COMPILE_TIMEOUT_SEC,
                env=_sandbox_env(workdir, os.path.dirname(compiler)),
            )
        except subprocess.TimeoutExpired:
            return False
        if build.returncode != 0:
            return False
        if doc["generated_checker"]:
            with open(os.path.join(workdir, "checker.py"), "w", encoding="utf-8") as f:
                f.write(doc["generated_checker"])

        time_limit = float(doc["time_limit"] or 1.0) * TIME_LIMIT_MULTIPLIER
        memory_bytes = int(float(doc["memory_limit"] or 256.0) * MEMORY_LIMIT_FACTOR)
        memory_bytes *= 1024 * 1024
        limits = _limit_resources(memory_bytes, int(time_limit) + 1)
        file_mode = doc["input_mode"] == "file"
        output_path = os.path.join(workdir, "output.txt")
        for test in tests:
            if file_mode:
                with open(
                    os.path.join(workdir, "input.txt"), "w", encoding="utf-8"
                ) as f:
                    f.write(test["input"])
                # A previous test's output must not stand in for this one's.
                if os.path.exists(output_path):
                    os.remove(output_path)
            run = _run_judged(
                [os.path.join(workdir, "main")],
                workdir,
                limits,
                time_limit + 1.0,
                stdin_bytes=None if file_mode else test["input"].encode("utf-8"),
            )
            if run is None or run[0] != 0:
                return False
            output = run[1]
            if file_mode:
                if not os.path.exists(output_path):
                    return False
                with open(output_path, "rb") as f:
                    output = f.read()
            actual = _decode(output)
            if actual is None:
                return False
            if not _outputs_match(
                workdir,
                test["input"],
                test["output"],
                actual,
                doc["generated_checker"],
            ):
                return False
    return True


def process_results(doc, results):
    solved = float(judge(doc, results[0]))
    return {
        "pass_at_1": solved,
        "codeforces_elo": (float(doc["rating"]), solved),
    }


def _solve_probability(contestant: float, problem: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((problem - contestant) / 400.0))


def elo_aggregation(items) -> float:
    """Maximum-likelihood rating: the R at which the expected number of solved
    problems equals the observed number (clamped to ELO_RANGE)."""
    items = [(float(rating), float(solved)) for rating, solved in items]
    solved = sum(s for _, s in items)
    lo, hi = ELO_RANGE
    if solved <= 0:
        return lo
    if solved >= len(items):
        return hi
    for _ in range(100):
        mid = (lo + hi) / 2.0
        expected = sum(_solve_probability(mid, rating) for rating, _ in items)
        if expected < solved:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0
