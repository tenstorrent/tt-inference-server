# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Remove an answer that a task image ships in its git repository.

Some tasks plant their problem as an uncommitted edit of a cloned repository: the
commit the image checks out still holds the original code, and its history holds
the upstream fix, so ``git diff HEAD`` or ``git show <fix>`` gives the agent the
answer. Terminal-Bench 2.1 ``fix-code-vulnerability`` is one: its image
(``alexgshaw/fix-code-vulnerability:20251031``) clones bottle at 0207a34, which
contains the header checks the task then deletes from the working tree with
``sed``, and the fix commit 6d7e13d is in the history.

For the tasks in :data:`GIT_ANSWER_TASKS`, the selected tasks are downloaded at the
pinned ``dataset_ref`` with Harbor's own client (as ``agent_no_network`` does) and
each listed task gets an ``environment/docker-compose.yaml``. Harbor merges it
after its prebuilt/build file, so the task's ``main`` service first replaces the
repository with a one-commit history of the tree as shipped (the planted problem
included) and only then sleeps; its healthcheck passes only after that, and
Harbor starts the agent only once the service is healthy (``up --wait``). A failed
reset ends the container, so the trial errors instead of running on the old
repository. The files do not change, and these tasks' verifiers do not use git.

The same answer is upstream: a fix that is in the project's git history is in its
public repository and in its later releases (in Muse-Glimmer-1.5's
agentic-models run 52720296626 the agent cloned bottle from GitHub and read
6d7e13d). So each listed task also runs its agent phase offline: its
``task.toml`` gets ``[agent] network_mode = "no-network"``, as ``agent_no_network``
does for a whole dataset (setup and verifier keep the task's network; the run
needs ``allow_agent_endpoint`` so the agent reaches the inference server; Harbor
ignores that allowlist for the tasks that stay public). Other tasks of the
dataset are copied unchanged.

The ordering (reset done before the agent starts) holds only where Harbor gates
startup on the compose healthcheck: the local ``docker`` environment, whose
``docker compose up --detach --wait`` returns only when ``main`` is healthy and
fails when it exits. Other backends do not: Kubernetes ``pods`` rejects the
``main.command`` override, Kubernetes ``dind`` treats ``main`` as ready once an
exec of ``true`` succeeds, and Podman starts without healthcheck gating. So
:func:`check_environment` refuses every environment but ``docker`` before any
download or trial, and :func:`check_harbor_docker_waits` confirms in Harbor's
interpreter that its docker environment still starts with ``--wait``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

logger = logging.getLogger(__name__)

PATCH_VERSION = 2
_CACHE_DIR_NAME = "harbor-datasets"
_DONE_FILE = "/tmp/tt-task-git-reset.done"
_LOG_FILE = "/tmp/tt-task-git-reset.log"

# Harbor environments whose startup waits for the compose healthcheck of ``main``.
SUPPORTED_ENVIRONMENTS = ("docker",)

# Registry task name -> (repository path in the task container, branch name to keep).
# A listed task also runs its agent phase offline (see the module docstring).
GIT_ANSWER_TASKS: Dict[str, Tuple[str, str]] = {
    "terminal-bench/fix-code-vulnerability": ("/app", "master"),
}


def check_environment(environment_type: str) -> None:
    """Refuse a Harbor environment that cannot hold the agent until the reset is done."""
    if environment_type not in SUPPORTED_ENVIRONMENTS:
        raise ValueError(
            f"task_git_reset needs a Harbor environment that starts the agent only after "
            f"main's healthcheck passes ({', '.join(SUPPORTED_ENVIRONMENTS)}); "
            f"{environment_type!r} does not guarantee that ordering"
        )


def check_harbor_docker_waits(python: Path) -> None:
    """Fail unless Harbor's docker environment (in *python*) starts with ``up --wait``."""
    subprocess.run(
        [str(python), "-I", str(Path(__file__).resolve()), "--check-docker-wait"],
        check=True,
    )


def _check_docker_wait() -> None:
    """Harbor-interpreter side of :func:`check_harbor_docker_waits`."""
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.environment_type import EnvironmentType

    runtime = EnvironmentFactory.get_environment_class(EnvironmentType.DOCKER).runtime()
    if not runtime.supports_compose_wait or "--wait" not in runtime.up_args:
        raise SystemExit(
            f"Harbor's docker environment starts with {runtime.up_args}, without "
            "--wait: task_git_reset cannot hold the agent until the reset is done"
        )


def local_task_name(task_name: str) -> str:
    """Directory name of a registry task: ``org/name`` -> ``name``."""
    local = task_name.rsplit("/", 1)[-1]
    if not local or any(ch in local for ch in "*?["):
        raise ValueError(f"task_git_reset needs exact task names, not {task_name!r}")
    return local


def reset_command(repo: str, branch: str) -> str:
    """Shell command that replaces *repo*'s git data with one commit of its tree.

    POSIX sh. ``git add -A`` follows the repository's own ``.gitignore``, so files
    the original history ignored stay untracked-and-ignored, as before; nothing in
    the tree is written. The checks fail the command if the new history is not one
    commit or the tree differs from it.
    """
    q_repo, q_ref = shlex.quote(repo), shlex.quote(f"refs/heads/{branch}")
    return (
        f"cd {q_repo}"
        " && rm -rf .git"
        " && git init -q"
        f" && git symbolic-ref HEAD {q_ref}"
        " && git add -A"
        " && git -c user.name=task -c user.email=task@localhost"
        " -c commit.gpgsign=false commit -q -m 'task start'"
        " && git diff --quiet HEAD"
        ' && test -z "$(git status --porcelain)"'
        ' && test "$(git rev-list --all --count)" = 1'
    )


def compose_override(repo: str, branch: str) -> Dict[str, Any]:
    """The task's ``environment/docker-compose.yaml`` (JSON is valid YAML).

    ``$`` is doubled: compose interpolates ``$VAR`` in the file.
    """
    script = (
        f"( {reset_command(repo, branch)} ) > {_LOG_FILE} 2>&1"
        f" && touch {_DONE_FILE} && exec sleep infinity"
    ).replace("$", "$$")
    return {
        "services": {
            "main": {
                "command": ["sh", "-c", script],
                "healthcheck": {
                    "test": ["CMD", "test", "-f", _DONE_FILE],
                    "interval": "5s",
                    "start_period": "10m",
                    "start_interval": "1s",
                    "retries": 3,
                },
            }
        }
    }


def add_git_reset(task_dir: Path, task_name: str) -> None:
    """Write the reset override into *task_dir* (a downloaded copy of *task_name*)."""
    repo, branch = GIT_ANSWER_TASKS[task_name]
    env_dir = task_dir / "environment"
    if not env_dir.is_dir():
        raise RuntimeError(f"{task_dir}: no environment/ directory")
    compose = env_dir / "docker-compose.yaml"
    if compose.exists():
        raise RuntimeError(
            f"{compose} exists; task_git_reset does not merge into a task's own compose file"
        )
    compose.write_text(
        json.dumps(compose_override(repo, branch), indent=2) + "\n", encoding="utf-8"
    )


def block_listed_agent_network(out: Path, names: Sequence[str]) -> None:
    """Harbor-interpreter side: the agent phase of each listed task in *out* runs offline."""
    for name in names:
        if name in GIT_ANSWER_TASKS:
            _block_agent_network(out / local_task_name(name) / "task.toml")


def _block_agent_network(task_toml: Path) -> None:
    """``agent_no_network.block_agent_network``, also when this file runs as a script.

    As a script (``-I``) the package is not importable, so the sibling module is
    loaded from its file; it imports only the standard library.
    """
    if __package__:
        from .agent_no_network import block_agent_network
    else:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "_tt_agent_no_network", Path(__file__).with_name("agent_no_network.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        block_agent_network = module.block_agent_network
    block_agent_network(task_toml)


def agent_offline(task_toml: Path) -> bool:
    """Whether *task_toml*'s ``[agent]`` table sets ``network_mode = "no-network"``.

    A line check, because the driver's interpreter may have no ``tomllib``; the
    Harbor side already verified the file with ``tomllib`` after writing it.
    """
    section = None
    for raw in task_toml.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line.startswith("["):
            section = line
        elif (
            section == "[agent]"
            and line.replace(" ", "") == 'network_mode="no-network"'
        ):
            return True
    return False


def prepare_task_git_reset_dataset(
    dataset: str,
    dataset_ref: str | None,
    task_names: Sequence[str],
    python: Path,
) -> Tuple[Path, List[str]]:
    """Local copy of *task_names* of *dataset* at *dataset_ref*, listed tasks reset
    and their agent offline.

    Returns the task directory and the local task names (directory names) to
    filter it with. *python* is the EVALS_AGENTIC interpreter (Harbor's).
    """
    if not dataset_ref:
        raise ValueError(f"task_git_reset needs a pinned dataset_ref for {dataset}")
    if not task_names:
        raise ValueError(f"task_git_reset needs explicit task_names for {dataset}")
    names = sorted(dict.fromkeys(task_names))
    local_names = [local_task_name(n) for n in names]
    listed = [n for n in names if n in GIT_ANSWER_TASKS]
    if not listed:
        raise ValueError(
            f"task_git_reset: none of the requested tasks of {dataset} is in GIT_ANSWER_TASKS"
        )

    key = hashlib.sha256(
        json.dumps(
            [
                dataset,
                dataset_ref,
                names,
                PATCH_VERSION,
                sorted(GIT_ANSWER_TASKS.items()),
            ]
        ).encode()
    ).hexdigest()[:12]
    # Not resolved: a venv interpreter is a symlink to the base Python, and the
    # cache belongs to the venv.
    venv_dir = Path(python).parent.parent
    key_dir = (
        venv_dir / _CACHE_DIR_NAME / f"{dataset.replace('/', '__')}-git-reset-{key}"
    )
    dest = key_dir / dataset.rsplit("/", 1)[-1]
    if dest.is_dir():
        logger.info("Using cached git-reset copy of %s at %s", dataset, dest)
        return dest, local_names

    tmp = key_dir.with_name(f"{key_dir.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / dest.name).mkdir(parents=True)
    logger.info(
        "Downloading %d task(s) of %s@%s for a git-reset copy (%s: reset, agent offline)",
        len(names),
        dataset,
        dataset_ref,
        ", ".join(listed),
    )
    # This file runs as a script in the Harbor interpreter (``-I``: neither the
    # working directory nor this file's directory, which holds ``harbor.py``, is
    # on sys.path, so ``harbor`` is the Harbor package).
    subprocess.run(
        [
            str(python),
            "-I",
            str(Path(__file__).resolve()),
            dataset,
            dataset_ref,
            str(tmp / dest.name),
            *names,
        ],
        check=True,
    )
    downloaded = sorted(p.name for p in (tmp / dest.name).iterdir())
    if downloaded != sorted(local_names):
        raise RuntimeError(
            f"{dataset}@{dataset_ref}: downloaded {downloaded}, expected {sorted(local_names)}"
        )
    for name in listed:
        task_dir = tmp / dest.name / local_task_name(name)
        if not agent_offline(task_dir / "task.toml"):
            raise RuntimeError(
                f"{task_dir}: the agent network of {name} is not blocked"
            )
        add_git_reset(task_dir, name)

    key_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp.rename(key_dir)
    except OSError:
        # A concurrent run published the same copy first.
        if not dest.is_dir():
            raise
        shutil.rmtree(tmp, ignore_errors=True)
    return dest, local_names


def _download(dataset: str, ref: str, out: Path, names: List[str]) -> None:
    """Harbor-interpreter side: download *names* of *dataset* at *ref* into *out*,
    then take the listed tasks' agent offline."""
    import asyncio

    from harbor.models.job.config import DatasetConfig
    from harbor.tasks.client import TaskClient

    async def download() -> None:
        config = DatasetConfig(name=dataset, ref=ref, task_names=names)
        task_ids = [c.get_task_id() for c in await config.get_task_configs()]
        await TaskClient().download_tasks(
            task_ids=task_ids, output_dir=out, export=True
        )

    asyncio.run(download())
    block_listed_agent_network(out, names)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-docker-wait"]:
        _check_docker_wait()
    else:
        _download(sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
