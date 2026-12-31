# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Run a registry dataset with the agent phase offline.

Harbor takes a trial's phase network policy only from the task's own
``task.toml``; a job config can add hosts to a restricted policy
(``extra_allowed_hosts``) but cannot restrict a public one. To block the agent's
network for a dataset whose tasks leave it public (SWE-bench Pro), the selected
tasks are downloaded at the pinned ``dataset_ref`` with Harbor's own client and
each ``task.toml`` gets ``[agent] network_mode = "no-network"``. Nothing else in
the task changes. Harbor then:

- installs the agent (setup) under the task's baseline policy, as before;
- applies no-network plus the run-specific allowlist (``allow_agent_endpoint``:
  the inference host) for the agent phase only, through the docker
  environment's egress-control sidecar;
- restores the baseline for the verifier.

The copy is cached in the venv of the Harbor interpreter, keyed by dataset,
ref, task names and :data:`PATCH_VERSION`. Running a local copy instead of the
registry dataset has the effects listed in ``local_datasets`` (job metric,
``n_tasks`` order, provenance); the job lock records the patched tasks' digests.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

logger = logging.getLogger(__name__)

PATCH_VERSION = 1
NO_NETWORK = "no-network"
_CACHE_DIR_NAME = "harbor-datasets"
_AGENT_HEADER_RE = re.compile(r"^\[agent\][ \t]*(#.*)?$", re.MULTILINE)


def local_task_name(task_name: str) -> str:
    """Directory name of a registry task: ``org/instance_x`` -> ``instance_x``."""
    local = task_name.rsplit("/", 1)[-1]
    if not local or any(ch in local for ch in "*?["):
        raise ValueError(f"agent_no_network needs exact task names, not {task_name!r}")
    return local


def block_agent_network(task_toml: Path) -> None:
    """Set ``[agent] network_mode = "no-network"`` in *task_toml*, in place."""
    import tomllib  # Python 3.11+: runs in the Harbor interpreter

    text = task_toml.read_text(encoding="utf-8")
    agent = tomllib.loads(text).get("agent", {})
    mode = agent.get("network_mode")
    if mode == NO_NETWORK:
        return
    if mode is not None:
        raise ValueError(
            f"{task_toml}: [agent] network_mode is {mode!r}; not overriding it"
        )
    line = f'network_mode = "{NO_NETWORK}"\n'
    match = _AGENT_HEADER_RE.search(text)
    if match is None:
        text = text.rstrip("\n") + f"\n\n[agent]\n{line}"
    else:
        end = match.end() + 1
        text = text[:end] + line + text[end:]
    if tomllib.loads(text)["agent"].get("network_mode") != NO_NETWORK:
        raise RuntimeError(f"{task_toml}: failed to set [agent] network_mode")
    task_toml.write_text(text, encoding="utf-8")


def prepare_agent_no_network_dataset(
    dataset: str,
    dataset_ref: str | None,
    task_names: Sequence[str],
    python: Path,
) -> Tuple[Path, List[str]]:
    """Local copy of *task_names* of *dataset* at *dataset_ref*, agent offline.

    Returns the task directory and the local task names (directory names) to
    filter it with. *python* is the EVALS_AGENTIC interpreter.
    """
    if not dataset_ref:
        raise ValueError(f"agent_no_network needs a pinned dataset_ref for {dataset}")
    if not task_names:
        raise ValueError(f"agent_no_network needs explicit task_names for {dataset}")
    names = sorted(dict.fromkeys(task_names))
    local_names = [local_task_name(n) for n in names]

    key = hashlib.sha256(
        json.dumps([dataset, dataset_ref, names, PATCH_VERSION]).encode()
    ).hexdigest()[:12]
    # Not resolved: a venv interpreter is a symlink to the base Python, and
    # the cache belongs to the venv.
    venv_dir = Path(python).parent.parent
    key_dir = (
        venv_dir / _CACHE_DIR_NAME / f"{dataset.replace('/', '__')}-no-network-{key}"
    )
    dest = key_dir / dataset.rsplit("/", 1)[-1]
    if dest.is_dir():
        logger.info("Using cached agent-offline copy of %s at %s", dataset, dest)
        return dest, local_names

    tmp = key_dir.with_name(f"{key_dir.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / dest.name).mkdir(parents=True)
    logger.info(
        "Downloading %d task(s) of %s@%s for an agent-offline copy",
        len(names),
        dataset,
        dataset_ref,
    )
    # This file runs as a script in the Harbor interpreter (``-I``: neither the
    # working directory nor this file's directory, which holds ``harbor.py``,
    # is on sys.path, so ``harbor`` is the Harbor package).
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

    key_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp.rename(key_dir)
    except OSError:
        # A concurrent run published the same copy first.
        if not dest.is_dir():
            raise
        shutil.rmtree(tmp, ignore_errors=True)
    return dest, local_names


def _download_and_block(dataset: str, ref: str, out: Path, names: List[str]) -> None:
    """Harbor-interpreter side: download *names* into *out*, then patch them."""
    import asyncio

    from harbor.models.job.config import DatasetConfig
    from harbor.tasks.client import TaskClient

    async def download() -> List[Path]:
        config = DatasetConfig(name=dataset, ref=ref, task_names=names)
        task_ids = [c.get_task_id() for c in await config.get_task_configs()]
        result = await TaskClient().download_tasks(
            task_ids=task_ids, output_dir=out, export=True
        )
        return list(result.paths)

    for path in asyncio.run(download()):
        block_agent_network(Path(path) / "task.toml")


if __name__ == "__main__":
    _download_and_block(sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
