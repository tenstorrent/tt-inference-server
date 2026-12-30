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

import asyncio
import os
import subprocess
import sys
from typing import Optional

from utils.logger import TTLogger

logger = TTLogger()

DEFAULT_EXPORT_TIMEOUT_SECONDS = 1800.0
_TERMINATE_GRACE_SECONDS = 5.0


def _export_cmd(
    checkpoint_path: str,
    output_dir: str,
    python_executable: Optional[str] = None,
) -> list[str]:
    return [
        python_executable or sys.executable,
        "-m",
        "ttml.jobs.export",
        checkpoint_path,
        output_dir,
    ]


def run_export_subprocess(
    checkpoint_path: str,
    output_dir: str,
    *,
    python_executable: Optional[str] = None,
    timeout: Optional[float] = DEFAULT_EXPORT_TIMEOUT_SECONDS,
) -> None:
    """Run ``python -m ttml.jobs.export <checkpoint> <output_dir>``; raise on failure."""
    cmd = _export_cmd(checkpoint_path, output_dir, python_executable)
    logger.info(f"Launching model export subprocess: {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        env=dict(os.environ),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Model export subprocess failed (exit {proc.returncode}).\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )


async def _terminate_and_reap(proc: asyncio.subprocess.Process) -> None:
    """Terminate *proc* and wait until it has exited before returning."""
    if proc.returncode is not None:
        return
    try:
        proc.terminate()
    except ProcessLookupError:
        return
    try:
        await asyncio.shield(
            asyncio.wait_for(proc.wait(), timeout=_TERMINATE_GRACE_SECONDS)
        )
        return
    except (asyncio.TimeoutError, asyncio.CancelledError):
        pass
    if proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            return
        await asyncio.shield(proc.wait())


async def run_export_subprocess_async(
    checkpoint_path: str,
    output_dir: str,
    *,
    python_executable: Optional[str] = None,
    timeout: Optional[float] = DEFAULT_EXPORT_TIMEOUT_SECONDS,
) -> None:
    """Async counterpart of :func:`run_export_subprocess`: terminates and reaps the child
    process on task cancellation or timeout before returning so callers never race
    directory cleanup or chip-lock release against a live ``ttml`` subprocess."""
    cmd = _export_cmd(checkpoint_path, output_dir, python_executable)
    logger.info(f"Launching model export subprocess: {' '.join(cmd)}")
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        env=dict(os.environ),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        await _terminate_and_reap(proc)
        raise RuntimeError(
            f"Model export subprocess timed out after {timeout}s"
        ) from None
    except BaseException:
        await _terminate_and_reap(proc)
        raise
    if proc.returncode != 0:
        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Model export subprocess failed (exit {proc.returncode}).\n"
            f"stdout:\n{stdout}\nstderr:\n{stderr}"
        )


async def run_merge_subprocess_async(
    base_model_name: str,
    adapter_path: str,
    output_dir: str,
    *,
    python_executable: Optional[str] = None,
    cwd: Optional[str] = None,
    dtype_str: str = "torch.bfloat16",
    timeout: Optional[float] = DEFAULT_EXPORT_TIMEOUT_SECONDS,
) -> None:
    """Async counterpart of ``utils.adapter_merge_utils.run_merge_subprocess``:
    terminates and reaps the child process on task cancellation or timeout before
    returning so callers never race output cleanup, temporary adapter cleanup, or
    ``_adapter_merge_lock`` release against a live merge process."""
    from utils.adapter_merge_utils import _app_root, _merge_venv_python

    if python_executable is None:
        python_executable = _merge_venv_python()
    if cwd is None:
        cwd = _app_root()
    cmd = [
        python_executable,
        "-m",
        "utils.adapter_merge_utils",
        "--base-model",
        base_model_name,
        "--adapter-path",
        adapter_path,
        "--output-dir",
        output_dir,
        "--dtype",
        dtype_str,
    ]
    env = {**os.environ, "PYTHONPATH": cwd}
    env.pop("TT_METAL_HOME", None)

    logger.info(f"Launching adapter merge subprocess: {' '.join(cmd)}")
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=cwd,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        await _terminate_and_reap(proc)
        raise RuntimeError(
            f"Adapter merge subprocess timed out after {timeout}s"
        ) from None
    except BaseException:
        await _terminate_and_reap(proc)
        raise
    if proc.returncode != 0:
        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Adapter merge subprocess failed (exit {proc.returncode}).\n"
            f"stdout:\n{stdout}\nstderr:\n{stderr}"
        )
