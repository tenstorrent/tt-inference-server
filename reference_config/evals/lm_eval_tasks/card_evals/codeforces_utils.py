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
limits, so the EvalTask must set allow_code_execution. The compile, every run
and every checker happen in a sandbox (see _SANDBOX_ROOT_SCRIPT): a scrubbed
environment (no host credentials), new user, network, PID and mount
namespaces, a minimal root of its own after pivot_root with the host's root
detached, and no capabilities. Each sees no network and no host file but the
read-only system directories and its own directories: the compile writes only
its build directory, each test runs in a fresh directory with the binary
read-only, and the checker and expected outputs sit where no submission can
write. The whole process tree is killed when a run ends. A host that refuses
unprivileged namespaces refuses to judge unless CODEFORCES_ALLOW_UNISOLATED=1
opts in to running model-written code with the host's network and filesystem
access. Output that is not UTF-8, an output file that is not a regular file,
and a checker that exits non-zero fail the submission.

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
import stat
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


def _sandbox_env(cwd: str, tmpdir: str, compiler_dir: str = "") -> dict:
    """The whole environment of a judged program, checker or compile: no host
    variable (HF_TOKEN, API keys, cloud credentials) is passed through."""
    path = f"{compiler_dir}:{_SYSTEM_PATH}" if compiler_dir else _SYSTEM_PATH
    return {
        "PATH": path,
        "HOME": cwd,
        "TMPDIR": tmpdir,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }


def _under(path: str, root: str) -> bool:
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


# Directories every sandbox sees, read-only: the compiler and its headers, the
# compiled binary's shared libraries and the checker's interpreter live here.
_SANDBOX_SYSTEM_DIRS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32")

# Runs as root of the new user namespace, inside the new mount namespace, so no
# mount is visible outside it. Builds a tmpfs root holding read-only binds of
# the system directories and the loader cache, the four harmless device nodes,
# an empty /tmp, and the run's own directories (writable and read-only ones,
# each at its host path), pivot_roots into it, and hands over to
# _SANDBOX_LAUNCHER.
_SANDBOX_ROOT_SCRIPT = r"""set -e
root=$1; writable=$2; readable=$3; cwd=$4; pivot_root=$5; python=$6; launcher=$7
shift 7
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
mkdir -p "$root/etc" "$root/dev" "$root/tmp"
if [ -f /etc/ld.so.cache ]; then
  : > "$root/etc/ld.so.cache"
  mount --bind /etc/ld.so.cache "$root/etc/ld.so.cache"
  mount -o remount,bind,ro "$root/etc/ld.so.cache"
fi
for f in null zero random urandom; do
  : > "$root/dev/$f"
  mount --bind "/dev/$f" "$root/dev/$f"
done
IFS=:
for d in $readable; do
  mkdir -p "$root$d"
  mount --bind "$d" "$root$d"
  mount -o remount,bind,ro "$root$d"
done
for d in $writable; do
  mkdir -p "$root$d"
  mount --bind "$d" "$root$d"
done
unset IFS
cd "$root"
mkdir .old_root
"$pivot_root" . .old_root
cd /
exec "$python" -I -S -c "$launcher" "$cwd" "$@"
"""

# Runs in the new root, still with the namespace's full capabilities, then
# execs the judged command. It detaches the old root, so the host filesystem
# is gone from this mount namespace, not just out of reach of a chroot; then it
# empties the capability bounding set, the ambient, inheritable, permitted and
# effective sets, and sets no_new_privs. The command runs as uid 0 of the
# namespace with no capability at all and no way to regain one, so it can
# neither mount, chroot nor pivot. (umount(8) and setpriv(1) would need a
# /proc, which the new root does not have, hence the direct calls.)
_SANDBOX_LAUNCHER = r"""
import ctypes, errno, os, sys
libc = ctypes.CDLL(None, use_errno=True)
def check(result, what):
    if result != 0:
        sys.exit(f"codeforces sandbox: {what}: {os.strerror(ctypes.get_errno())}")
check(libc.umount2(b"/.old_root", 2), "umount2")  # MNT_DETACH
os.rmdir("/.old_root")
for cap in range(64):  # PR_CAPBSET_DROP, up to the kernel's last capability
    if libc.prctl(24, cap, 0, 0, 0) != 0:
        if ctypes.get_errno() == errno.EINVAL:
            break
        check(-1, "PR_CAPBSET_DROP")
libc.prctl(47, 4, 0, 0, 0)  # PR_CAP_AMBIENT_CLEAR_ALL; absent on old kernels
check(libc.prctl(38, 1, 0, 0, 0), "PR_SET_NO_NEW_PRIVS")
class Header(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]
class Data(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in ("eff", "perm", "inh")]
check(libc.capset(ctypes.byref(Header(0x20080522, 0)), (Data * 2)()), "capset")
os.chdir(sys.argv[1])
os.execvp(sys.argv[2], sys.argv[2:])
"""


def _system_tool(name: str):
    """``name`` resolved inside the system directories, which the sandbox
    keeps at the same paths; None when missing."""
    path = shutil.which(name, path=f"/usr/sbin:/sbin:{_SYSTEM_PATH}")
    if path is None:
        return None
    path = os.path.realpath(path)
    if any(os.path.isdir(d) and _under(path, d) for d in _SANDBOX_SYSTEM_DIRS):
        return path
    return None


def _sandbox_prefix(root: str, cwd: str, writable=(), readable=()):
    """Command prefix that runs a judged program, checker or compile in new
    user, network, PID and mount namespaces, in a minimal root of its own
    (_SANDBOX_ROOT_SCRIPT) with no capabilities: no network, and no host file
    but the read-only system directories, ``readable`` (read-only) and
    ``writable``. ``root`` is an empty host directory used as the mount point.
    None when unshare, pivot_root or the system python3 is missing.

    --pid --fork makes the program PID 1 of its own namespace: when it exits or
    is killed, the kernel kills every process it left behind, and
    --kill-child kills it when unshare itself is killed on a timeout."""
    unshare = _system_tool("unshare")
    pivot_root = _system_tool("pivot_root")
    python = _system_tool("python3")
    if not (unshare and pivot_root and python):
        return None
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
        ":".join(os.path.realpath(d) for d in writable),
        ":".join(os.path.realpath(d) for d in readable),
        os.path.realpath(cwd),
        pivot_root,
        python,
        _SANDBOX_LAUNCHER,
    )


@lru_cache(maxsize=None)
def _sandbox_available() -> bool:
    """Whether this host builds the sandbox: probed once by running ``true``
    in it. False where unprivileged namespaces are refused (Docker's default
    seccomp profile, Ubuntu 24.04's default AppArmor policy)."""
    with tempfile.TemporaryDirectory(prefix="codeforces_probe_") as base:
        base = os.path.realpath(base)
        root, work = os.path.join(base, "root"), os.path.join(base, "work")
        os.mkdir(root)
        os.mkdir(work)
        prefix = _sandbox_prefix(root, work, writable=(work,))
        if prefix is None:
            return False
        try:
            probe = subprocess.run(
                [*prefix, "true"],
                capture_output=True,
                timeout=30,
                env=_sandbox_env(work, work),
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
        "codeforces_elo: %s=1, so compiles, judged programs and checkers run "
        "with the host's network and filesystem access (the environment is "
        "still scrubbed)",
        ALLOW_UNISOLATED_ENV,
    )


def _refuse(why: str):
    raise RuntimeError(
        f"codeforces_elo runs model-written code only in a sandbox, and {why}. "
        "The sandbox needs unprivileged user, network, PID and mount namespaces "
        f"(unshare), pivot_root and the system python3. Set {ALLOW_UNISOLATED_ENV}=1 to run "
        "without isolation on a host you trust."
    )


def _require_isolation() -> None:
    """Refuse a host without the sandbox, unless ALLOW_UNISOLATED_ENV opts in."""
    if _sandbox_available():
        return
    if not _allow_unisolated():
        _refuse("this host cannot build it")
    _warn_unisolated()


def _isolation(program: str, root: str, cwd: str, writable=(), readable=()):
    """The sandbox prefix for running ``program``; () when
    ALLOW_UNISOLATED_ENV opts in to running without one. The sandbox holds
    only the system directories and the run's own directories, so a program
    elsewhere (an interpreter in a virtualenv) cannot run in it."""
    if _sandbox_available():
        visible = (*writable, *readable) + tuple(
            d for d in _SANDBOX_SYSTEM_DIRS if os.path.isdir(d)
        )
        if any(_under(program, d) for d in visible):
            return _sandbox_prefix(root, cwd, writable, readable)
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


def _run_judged(
    cmd,
    base,
    cwd,
    preexec,
    timeout,
    stdin_bytes=None,
    writable=(),
    readable=(),
    compiler_dir="",
):
    """Run ``cmd`` isolated from ``cwd``, seeing only ``writable`` and
    ``readable`` besides the system directories; (returncode, stdout bytes),
    or None on timeout. ``base`` is the judge's private directory: the sandbox
    mount point and the stdout file live there, out of the run's reach.
    stdout is read back through the descriptor the run was given, under
    RLIMIT_FSIZE, so it is bounded and cannot be swapped for a link. Every
    process the run started is killed when it ends or times out."""
    root = os.path.join(base, "root")
    os.makedirs(root, exist_ok=True)
    # Resolved first: /usr/bin/g++ is often a link through /etc/alternatives,
    # which the sandbox does not hold.
    cmd = [os.path.realpath(cmd[0]), *cmd[1:]]
    prefix = _isolation(cmd[0], root, cwd, writable, readable)
    tmpdir = writable[0] if writable else "/tmp"
    with tempfile.TemporaryFile(dir=base) as stdout:
        proc = subprocess.Popen(
            [*prefix, *cmd],
            cwd=cwd,
            stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
            stdout=stdout,
            stderr=subprocess.DEVNULL,
            env=_sandbox_env(cwd, tmpdir, compiler_dir),
            preexec_fn=preexec,
            start_new_session=True,
        )
        try:
            proc.communicate(stdin_bytes, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
        finally:
            _kill_tree(proc)
        stdout.seek(0)
        return proc.returncode, stdout.read()


def _read_regular_file(path: str):
    """The bytes of a regular file the run wrote, or None. A link (to a host
    file the run cannot read itself) or any other kind of file is refused."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            return None
        return f.read(OUTPUT_LIMIT_BYTES + 1)


def _decode(data: bytes):
    """UTF-8 text, or None: output that is not UTF-8 fails the submission."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _outputs_match(base, judge_dir, test_input, expected, actual, checker) -> bool:
    """Token-wise comparison, or the problem's checker. The checker and its
    files live in ``judge_dir``, which no submission can write to; the
    checker sees it read-only and nothing else of the host."""
    if not checker:
        return actual.split() == expected.split()
    for name, text in (
        ("input.txt", test_input),
        ("correct_output.txt", expected),
        ("solution_output.txt", actual),
    ):
        with open(os.path.join(judge_dir, name), "w", encoding="utf-8") as f:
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
        base,
        judge_dir,
        _limit_resources(CHECKER_MEMORY_BYTES, CHECKER_TIMEOUT_SEC),
        CHECKER_TIMEOUT_SEC,
        readable=(judge_dir,),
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
    """Compile and run a submission against every test. Each step gets its own
    directories inside the judge's private one: the compile writes only
    build/, each test runs in a fresh directory of its own with build/
    read-only, and the checker reads judge/, which no submission can reach."""
    code = extract_code(response)
    if code is None:
        return False
    tests = _tests(doc)
    if not tests:
        return False
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("codeforces_elo needs g++ on the eval host")

    with tempfile.TemporaryDirectory(prefix="codeforces_") as base:
        # The sandbox binds every directory at its resolved path.
        base = os.path.realpath(base)
        build_dir = os.path.join(base, "build")
        judge_dir = os.path.join(base, "judge")
        os.mkdir(build_dir)
        os.mkdir(judge_dir)
        with open(os.path.join(build_dir, "main.cpp"), "w", encoding="utf-8") as f:
            f.write(code)
        # Compiled in the sandbox too: a source directive (#include, .incbin)
        # can only reach the system directories and the source itself.
        build = _run_judged(
            [compiler, "-std=c++17", "-O2", "-pipe", "-o", "main", "main.cpp"],
            base,
            build_dir,
            None,
            COMPILE_TIMEOUT_SEC,
            writable=(build_dir,),
            compiler_dir=os.path.dirname(compiler),
        )
        if build is None or build[0] != 0:
            return False
        binary = os.path.join(build_dir, "main")
        if not os.path.isfile(binary) or os.path.islink(binary):
            return False
        if doc["generated_checker"]:
            with open(
                os.path.join(judge_dir, "checker.py"), "w", encoding="utf-8"
            ) as f:
                f.write(doc["generated_checker"])

        time_limit = float(doc["time_limit"] or 1.0) * TIME_LIMIT_MULTIPLIER
        memory_bytes = int(float(doc["memory_limit"] or 256.0) * MEMORY_LIMIT_FACTOR)
        memory_bytes *= 1024 * 1024
        limits = _limit_resources(memory_bytes, int(time_limit) + 1)
        file_mode = doc["input_mode"] == "file"
        for test in tests:
            # A fresh directory per test: nothing an earlier run left behind
            # (files, links, a stale output.txt) reaches this one.
            run_dir = tempfile.mkdtemp(prefix="run_", dir=base)
            if file_mode:
                with open(
                    os.path.join(run_dir, "input.txt"), "w", encoding="utf-8"
                ) as f:
                    f.write(test["input"])
            run = _run_judged(
                [binary],
                base,
                run_dir,
                limits,
                time_limit + 1.0,
                stdin_bytes=None if file_mode else test["input"].encode("utf-8"),
                writable=(run_dir,),
                readable=(build_dir,),
            )
            if run is None or run[0] != 0:
                return False
            output = run[1]
            if file_mode:
                output = _read_regular_file(os.path.join(run_dir, "output.txt"))
                if output is None:
                    return False
            actual = _decode(output)
            if actual is None:
                return False
            if not _outputs_match(
                base,
                judge_dir,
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
