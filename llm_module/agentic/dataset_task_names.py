# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Check that every requested task name exists in a pinned Harbor dataset.

Harbor filters a dataset with ``fnmatch`` on the full task name, which is
case-sensitive, and raises only when no task matches at all: a requested name
that matches nothing is dropped silently while the others run, and the score
is then taken over fewer tasks. Hub task names are lower case, so a name copied
in mixed case (``instance_NodeBB__NodeBB-...``) is one such silent drop.
:func:`check_task_names` lists the dataset at its pinned ref with Harbor's own
client (in the Harbor interpreter) and raises :class:`TaskNamesNotFoundError`
naming every requested task that is not there.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence


class TaskNamesNotFoundError(ValueError):
    """Requested task names that are not in the dataset at its pinned ref."""

    def __init__(self, dataset: str, ref: str, missing: Dict[str, str]) -> None:
        self.dataset = dataset
        self.ref = ref
        self.missing = dict(missing)
        lines = [
            f"  {name}" + (f" (the dataset has {hint!r})" if hint else "")
            for name, hint in self.missing.items()
        ]
        super().__init__(
            f"{len(self.missing)} requested task name(s) not in {dataset}@{ref} "
            "(Harbor matches names case-sensitively and would drop them silently):\n"
            + "\n".join(lines)
        )


def missing_task_names(
    requested: Sequence[str], available: Sequence[str]
) -> Dict[str, str]:
    """Requested names not in *available*, each with a case-insensitive match or ''."""
    present = set(available)
    by_lower = {name.lower(): name for name in available}
    return {
        name: by_lower.get(name.lower(), "")
        for name in dict.fromkeys(requested)
        if name not in present
    }


def check_task_names(
    dataset: str, dataset_ref: str | None, task_names: Sequence[str], python: Path
) -> None:
    """Raise :class:`TaskNamesNotFoundError` unless every name is in *dataset*.

    *python* is the EVALS_AGENTIC (Harbor) interpreter. Names must be exact.
    """
    if not dataset_ref:
        raise ValueError(
            f"checking task names needs a pinned dataset_ref for {dataset}"
        )
    if not task_names:
        raise ValueError(f"checking task names needs explicit task_names for {dataset}")
    globs = [n for n in task_names if any(ch in n for ch in "*?[")]
    if globs:
        raise ValueError(f"checking task names needs exact names, not {globs}")
    # ``-I``: this file's directory (which holds ``harbor.py``) is not on
    # sys.path, so ``harbor`` is the Harbor package.
    out = subprocess.run(
        [str(python), "-I", str(Path(__file__).resolve()), dataset, dataset_ref],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout
    available: List[str] = json.loads(out)
    missing = missing_task_names(task_names, available)
    if missing:
        raise TaskNamesNotFoundError(dataset, dataset_ref, missing)


def _list_task_names(dataset: str, ref: str) -> List[str]:
    """Harbor-interpreter side: every task name of *dataset* at *ref*."""
    import asyncio

    from harbor.models.job.config import DatasetConfig

    configs = asyncio.run(DatasetConfig(name=dataset, ref=ref).get_task_configs())
    return sorted(c.get_task_id().get_name() for c in configs)


if __name__ == "__main__":
    print(json.dumps(_list_task_names(sys.argv[1], sys.argv[2])))
