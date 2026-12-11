# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""CWE-bench public set, downloaded from the Hugging Face dataset.

CWE-bench (https://cwe-bench.com, Collinear AI) gives the agent a checkout of
a real open-source repository and one instruction: audit the code and fix what
it finds. Deterministic verifiers check that the exploit is blocked and that
existing behaviour still works. Artificial Analysis's CWE-Bench-AA is built on
the same benchmark, but on the private held-out set; the 100-task public set
here is the part anyone can run.

The public set is not in the Harbor registry. It ships in Harbor's task format
(``tasks/<name>/{task.toml,instruction.md,environment,tests,solution}``) in the
gated dataset ``collinear-ai/cwe-bench``, so downloading it needs a Hugging
Face token whose account has accepted the dataset's terms.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

CWE_BENCH_DATASET = "collinear-ai/cwe-bench"
# main at 2026-11-07: CWE-bench v2 public set, 100 tasks.
CWE_BENCH_REVISION = "c72f8647f649aca1a00a7ec61c097202fb95d517"
_CACHE_DIR_NAME = "harbor-datasets"

_DOWNLOAD = (
    "import sys; from huggingface_hub import snapshot_download; "
    "snapshot_download(repo_id=sys.argv[1], repo_type='dataset', "
    "revision=sys.argv[2], local_dir=sys.argv[3])"
)


def download_cwe_bench(python: Path) -> Path:
    """Task directory of the CWE-bench public set at :data:`CWE_BENCH_REVISION`.

    Cached in the venv that owns *python*, keyed by the revision, so a run
    reuses it and a pin bump downloads the new one.
    """
    # Not resolved: a venv interpreter is a symlink to the base Python, and
    # the cache belongs to the venv.
    venv_dir = Path(python).parent.parent
    dest = venv_dir / _CACHE_DIR_NAME / f"cwe-bench-{CWE_BENCH_REVISION[:12]}"
    tasks = dest / "tasks"
    if tasks.is_dir():
        logger.info("Using cached %s tasks at %s", CWE_BENCH_DATASET, tasks)
        return tasks

    logger.info(
        "Downloading %s at %s into %s", CWE_BENCH_DATASET, CWE_BENCH_REVISION, dest
    )
    tmp = dest.with_name(f"{dest.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [
                str(python),
                "-c",
                _DOWNLOAD,
                CWE_BENCH_DATASET,
                CWE_BENCH_REVISION,
                str(tmp),
            ],
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Could not download {CWE_BENCH_DATASET}. It is gated: accept its "
            "terms at https://huggingface.co/datasets/collinear-ai/cwe-bench and "
            "log in (`hf auth login`) or set HF_TOKEN."
        ) from exc
    # The download's own metadata is not part of the task set.
    shutil.rmtree(tmp / ".cache", ignore_errors=True)
    try:
        tmp.rename(dest)
    except OSError:
        # A concurrent run published the same download first.
        if not dest.is_dir():
            raise
        shutil.rmtree(tmp, ignore_errors=True)
    return tasks
