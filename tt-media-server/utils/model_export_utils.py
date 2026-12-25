# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Export a full fine-tune's checkpoint as a HuggingFace model directory, which the
inference container serves.

A full fine-tune saves ttml's "tt" checkpoints: the dcp state of every weight.
``python -m ttml.jobs.export`` writes one as the HuggingFace model directory the
run would have saved, on the host with no device, finding the model the run trained
in the state's header (and loading the ttml.jobs plug-ins installed in the image,
for a model one of them provides). It runs in the image's main environment, which has
ttml, as a subprocess: importing ttml registers a teardown hook that claims chip
ownership on exit, which the training worker holds during a job and releases between
jobs, so the training service runs an export only while no training job is queued or
running.
"""

import os
import subprocess
import sys
from typing import Optional

from utils.logger import TTLogger

logger = TTLogger()


def run_export_subprocess(
    checkpoint_path: str,
    output_dir: str,
    *,
    python_executable: Optional[str] = None,
) -> None:
    """Run ``python -m ttml.jobs.export <checkpoint> <output_dir>``; raise on failure."""
    cmd = [
        python_executable or sys.executable,
        "-m",
        "ttml.jobs.export",
        checkpoint_path,
        output_dir,
    ]
    logger.info(f"Launching model export subprocess: {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=dict(os.environ), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Model export subprocess failed (exit {proc.returncode}).\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
