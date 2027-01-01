# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
import asyncio
import contextlib
import functools
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
from multiprocessing import Manager

from model_services.base_job_service import BaseJobService
from config.constants import (
    JobTypes,
    adapters_root,
    checkpoints_root,
    merged_models_root,
    training_model_id,
)
from config.settings import get_settings
from domain.adapter_merge_request import AdapterMergeRequest
from domain.training_request import TrainingRequest
from fastapi import HTTPException
from typing import Optional
from utils.job_manager import JobFailure
from utils.model_export_utils import (
    run_export_subprocess_async,
    run_merge_subprocess_async,
)


MERGE_INFO_FILE_NAME = "merge_info.json"
# A LoRA checkpoint holds the PEFT adapter; a full fine-tune's, the dcp state of every weight.
ADAPTER_CONFIG_FILE_NAME = "adapter_config.json"
CHECKPOINT_STATE_DIR_NAME = "state"
TRAINING_HOLDS_THE_CHIPS = (
    "a training job is queued or running, and an export waits for the chips it "
    "holds; request the export again once no training job is queued or running"
)
EXPORT_HOLDS_THE_CHIPS = (
    "a model export job is queued or running and uses ttml chip teardown; "
    "submit the training job again once the export finishes"
)


def holds_model_state(checkpoint_path: str) -> bool:
    """Whether a checkpoint holds a dcp state directory without an exported PEFT
    adapter (full fine-tune ``tt`` checkpoints, or LoRA ``tt`` checkpoints)."""
    return not os.path.isfile(
        os.path.join(checkpoint_path, ADAPTER_CONFIG_FILE_NAME)
    ) and os.path.isdir(os.path.join(checkpoint_path, CHECKPOINT_STATE_DIR_NAME))


def holds_hf_model(checkpoint_path: str) -> bool:
    """Whether a checkpoint holds a directly exported full HuggingFace model directory
    (``format: "hf"``, with or without ``resume_state: true`` ``state/``): has
    ``config.json`` without ``adapter_config.json``."""
    return not os.path.isfile(
        os.path.join(checkpoint_path, ADAPTER_CONFIG_FILE_NAME)
    ) and os.path.isfile(os.path.join(checkpoint_path, "config.json"))


def holds_lora_state(checkpoint_path: str) -> bool:
    """Whether a ``tt`` checkpoint's DCP state was saved by a LoRA run (whose
    ``ttml.jobs.export`` produces a PEFT adapter rather than a full HF model).

    ``ttml.distributed_checkpointing`` writes the user header to ``state/header.json``
    wrapped under ``"user"`` (``header["user"]["job"]``).
    """
    if not holds_model_state(checkpoint_path):
        return False
    header_path = os.path.join(
        checkpoint_path, CHECKPOINT_STATE_DIR_NAME, "header.json"
    )
    try:
        with open(header_path, encoding="utf-8") as handle:
            header = json.load(handle)
    except (OSError, ValueError):
        return False
    if not isinstance(header, dict):
        return False
    user = header.get("user")
    if not isinstance(user, dict):
        return False
    job = user.get("job")
    if not isinstance(job, dict):
        return False
    version = job.get("schema_version")
    if type(version) is not int or version != 1:
        return False
    return isinstance(job.get("lora"), dict)


def _json_safe(value):
    """JSON has no inf or NaN, so a number that isn't finite (the loss of a run that
    diverged) reads as null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


class TrainingService(BaseJobService):
    def __init__(self):
        self.settings = get_settings()
        self._manager = Manager()
        if not self.settings.training_model:
            raise ValueError("TRAINING_MODEL must be set to start TrainingService")
        self._model_name = self.settings.training_model
        # Base model HF repo id backing the configured training model; used when
        # merging LoRA adapters back into the base weights.
        self._base_model_hf_repo_id = training_model_id(self.settings.training_model)
        self._adapter_merge_lock = asyncio.Lock()
        # A full fine-tune's export runs apart from merges: it imports ttml, which
        # waits for the chips while a training job holds them, and a merge needs none.
        self._model_export_lock = asyncio.Lock()
        # IDs of unfinished export jobs that invoke ttml (not LoRA-only merges).
        self._active_ttml_export_jobs: set[str] = set()
        super().__init__()

    def _has_unfinished_ttml_export(self) -> bool:
        """Whether any ttml-backed export job is still queued, running, or terminating."""
        if self._model_export_lock.locked():
            return True
        if not self._active_ttml_export_jobs:
            return False
        if not hasattr(self._job_manager, "get_job_metadata"):
            return bool(self._active_ttml_export_jobs)
        finished = set()
        for job_id in list(self._active_ttml_export_jobs):
            meta = self._job_manager.get_job_metadata(job_id)
            if meta is None or meta.get("status") in {
                "completed",
                "failed",
                "cancelled",
            }:
                finished.add(job_id)
        self._active_ttml_export_jobs.difference_update(finished)
        return bool(self._active_ttml_export_jobs)

    def _get_request_processing_timeout(self) -> Optional[float]:
        return None

    async def create_job(
        self,
        job_type: JobTypes,
        request: TrainingRequest,
        org_id: Optional[str] = None,
    ) -> dict:
        if job_type == JobTypes.TRAINING and self._has_unfinished_ttml_export():
            raise HTTPException(
                status_code=409,
                detail=f"Cannot start a training job now: {EXPORT_HOLDS_THE_CHIPS}",
            )
        request.device_type = self.settings.device
        # A LoRA run's adapters, or a full fine-tune's checkpoints (model.lora null).
        is_lora = getattr(getattr(request, "model", None), "lora", True) is not None
        root = adapters_root() if is_lora else checkpoints_root()
        output_path = os.path.join(root, request._task_id)
        os.makedirs(output_path, exist_ok=True)
        request._output_model_path = output_path
        self.logger.info(f"Generated output path: {request._output_model_path}")

        request._start_event = self._manager.Event()
        request._cancel_event = self._manager.Event()
        request._training_metrics = self._manager.list()
        request._training_logs = self._manager.list()
        request._training_checkpoints = self._manager.list()
        request._progress_tracker = self._manager.Value("d", time.monotonic())
        request._worker_assignment = self._manager.Namespace()
        request._worker_assignment.identity = None

        return await self._job_manager.create_job(
            job_id=request._task_id,
            job_type=job_type,
            model=self._model_name,
            request=request,
            task_function=self.process_request,
            result_path=request._output_model_path,
            start_event=request._start_event,
            cancel_event=request._cancel_event,
            job_metrics=request._training_metrics,
            job_logs=request._training_logs,
            job_checkpoints=request._training_checkpoints,
            progress_tracker=request._progress_tracker,
            worker_assignment=request._worker_assignment,
            mark_worker_retiring=self.scheduler.mark_worker_retiring,
            replace_worker=self.scheduler.replace_worker,
            org_id=org_id,
        )

    def get_job_metrics(
        self, job_id: str, org_id: Optional[str] = None, after: int = 0
    ) -> list:
        metrics_list = super().get_job_metrics(job_id, org_id=org_id)
        if metrics_list is None:
            raise ValueError(f"Job {job_id} not found")
        return [_json_safe(metric) for metric in metrics_list[after:]]

    def get_job_logs(self, job_id: str, org_id: Optional[str] = None) -> list:
        logs_list = super().get_job_logs(job_id, org_id=org_id)
        if logs_list is None:
            raise ValueError(f"Job {job_id} not found")
        return list(logs_list)

    def get_job_checkpoints(self, job_id: str, org_id: Optional[str] = None) -> list:
        """The job's checkpoints that are still on disk. A full fine-tune keeps only
        its last few, and deletes the older ones as it saves new ones."""
        checkpoints_list = super().get_job_checkpoints(job_id, org_id=org_id)
        if checkpoints_list is None:
            raise ValueError(f"Job {job_id} not found")
        result_path = self._job_manager.get_job_result_path(job_id, org_id=org_id)
        return [
            _json_safe(ckpt)
            for ckpt in list(checkpoints_list)
            if result_path and os.path.isdir(os.path.join(result_path, ckpt["id"]))
        ]

    def get_checkpoint_download_path(
        self, job_id: str, checkpoint_id: str, org_id: Optional[str] = None
    ) -> Optional[str]:
        checkpoints = self.get_job_checkpoints(job_id, org_id=org_id)
        if not any(ckpt["id"] == checkpoint_id for ckpt in checkpoints):
            return None
        result_path = self._job_manager.get_job_result_path(job_id, org_id=org_id)
        if not result_path:
            return None
        checkpoint_path = os.path.join(result_path, checkpoint_id)

        # `checkpoint_id` is a user-supplied URL segment, so
        # confirm the resolved path stays strictly inside the job's result dir
        if not self._is_within_dir(result_path, checkpoint_path):
            self.logger.warning(
                f"Rejecting checkpoint path outside job dir: {checkpoint_id!r}"
            )
            return None
        if os.path.isdir(checkpoint_path):
            return checkpoint_path
        return None

    async def create_checkpoint_export_job(
        self, request: AdapterMergeRequest, org_id: Optional[str] = None
    ) -> dict:
        """Prepare a checkpoint for inference with a model_export job: a LoRA
        checkpoint's adapter is merged into the base model (``run_adapter_merge``),
        and a full fine-tune's checkpoint is exported with ttml
        (``run_model_export``). Either way the result is a HuggingFace model
        directory under the merged-models root, which the inference container
        serves.

        A full fine-tune's export waits for the chips, so it is refused with a 409
        while a training job is queued or running; a merge needs no chips and runs
        any time."""
        checkpoint_path = self.get_checkpoint_download_path(
            request.source_job_id, request.checkpoint_id, org_id=org_id
        )
        if not checkpoint_path:
            raise ValueError(
                f"Checkpoint '{request.checkpoint_id}' not found for job "
                f"'{request.source_job_id}'"
            )
        # Directly exported HF model checkpoints (format="hf") need only staging
        # into merged_models_root (no chip lock or PEFT merge).
        if holds_hf_model(checkpoint_path):
            return await self._create_export_job(
                request, checkpoint_path, org_id, self.run_hf_checkpoint_stage
            )
        # Anything with adapter_config.json is a LoRA checkpoint's adapter,
        # which the merge reads and checks.
        if not holds_model_state(checkpoint_path):
            return await self._create_export_job(
                request, checkpoint_path, org_id, self.run_adapter_merge
            )
        if self._job_manager.has_unfinished_jobs(JobTypes.TRAINING):
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Cannot export checkpoint '{request.checkpoint_id}' now: "
                    f"{TRAINING_HOLDS_THE_CHIPS}"
                ),
            )
        task_fn = (
            self.run_lora_state_export
            if holds_lora_state(checkpoint_path)
            else self.run_model_export
        )
        self._active_ttml_export_jobs.add(request._task_id)
        try:
            return await self._create_export_job(
                request, checkpoint_path, org_id, task_fn
            )
        except BaseException:
            self._active_ttml_export_jobs.discard(request._task_id)
            raise

    def _output_dir(self, request: AdapterMergeRequest) -> str:
        name = re.sub(r"[^a-zA-Z0-9_.-]", "-", f"{self._model_name}-{request._task_id}")
        return os.path.join(merged_models_root(), name)

    async def _create_export_job(
        self,
        request: AdapterMergeRequest,
        checkpoint_path: str,
        org_id: Optional[str],
        task_function,
    ) -> dict:
        output_dir = self._output_dir(request)
        request._adapter_path = checkpoint_path
        request._output_model_path = output_dir
        self.logger.info(
            f"Creating model export job {request._task_id} "
            f"({task_function.__name__}): base={self._base_model_hf_repo_id}, "
            f"checkpoint={checkpoint_path}, output={output_dir}"
        )
        return await self._job_manager.create_job(
            job_id=request._task_id,
            job_type=JobTypes.MODEL_EXPORT,
            model=self._base_model_hf_repo_id,
            request=request,
            task_function=task_function,
            result_path=output_dir,
            org_id=org_id,
        )

    async def run_model_export(self, request: AdapterMergeRequest) -> str:
        """Export a full fine-tune's checkpoint as a HuggingFace model directory with
        ttml (``python -m ttml.jobs.export``), in a subprocess of the image's
        main environment, with no device. One export runs at a time.

        Its import of ttml registers an exit teardown hook that claims chip ownership
        while a training job holds them, and a job that waits for one ends up failed
        as stuck, with its subprocess still running. So an export never waits for
        training: it is refused while a training job is queued or running, and fails
        here if one started while it waited for another export."""
        try:
            async with self._model_export_lock:
                if self._job_manager.has_unfinished_jobs(JobTypes.TRAINING):
                    raise JobFailure(
                        "training_in_progress",
                        f"The export of checkpoint '{request.checkpoint_id}' did not "
                        f"start: {TRAINING_HOLDS_THE_CHIPS}",
                    )
                self.logger.info(f"Starting model export for job {request._task_id}")
                try:
                    await run_export_subprocess_async(
                        request._adapter_path,
                        request._output_model_path,
                    )
                    self._write_merge_info(request)
                except BaseException:
                    self._safe_rmtree_under_root(request._output_model_path)
                    raise
                self.logger.info(
                    f"Completed model export for job {request._task_id}: "
                    f"{request._output_model_path}"
                )
                return request._output_model_path
        finally:
            self._active_ttml_export_jobs.discard(request._task_id)

    async def run_lora_state_export(self, request: AdapterMergeRequest) -> str:
        """Export a LoRA ``tt`` checkpoint: first extract its PEFT adapter via
        ``python -m ttml.jobs.export``, then merge that adapter into the base model."""
        with tempfile.TemporaryDirectory(prefix="lora-export-") as temp_adapter_dir:
            try:
                async with self._model_export_lock:
                    if self._job_manager.has_unfinished_jobs(JobTypes.TRAINING):
                        raise JobFailure(
                            "training_in_progress",
                            f"The export of checkpoint '{request.checkpoint_id}' did not "
                            f"start: {TRAINING_HOLDS_THE_CHIPS}",
                        )
                    self.logger.info(
                        f"Starting LoRA state export for job {request._task_id}"
                    )
                    await run_export_subprocess_async(
                        request._adapter_path,
                        temp_adapter_dir,
                    )
            finally:
                # Release chip exclusion as soon as ttml.jobs.export exits so
                # training jobs are not blocked during the CPU-only merge phase.
                self._active_ttml_export_jobs.discard(request._task_id)
            async with self._adapter_merge_lock:
                try:
                    await run_merge_subprocess_async(
                        self._base_model_hf_repo_id,
                        temp_adapter_dir,
                        request._output_model_path,
                    )
                    self._write_merge_info(request)
                except BaseException:
                    self._safe_rmtree_under_root(request._output_model_path)
                    raise
                self.logger.info(
                    f"Completed LoRA state export for job {request._task_id}: "
                    f"{request._output_model_path}"
                )
                return request._output_model_path

    async def run_hf_checkpoint_stage(self, request: AdapterMergeRequest) -> str:
        """Stage a full fine-tune ``hf`` checkpoint into ``merged_models_root``
        with ``merge_info.json`` so the inference container can serve it."""
        loop = asyncio.get_running_loop()
        cancel_copy = threading.Event()

        def _ignore_top_state(directory: str, _names: list[str]) -> set[str]:
            if os.path.samefile(directory, request._adapter_path):
                return {CHECKPOINT_STATE_DIR_NAME}
            return set()

        def _cancellable_copy(src: str, dst: str) -> str:
            if cancel_copy.is_set():
                raise asyncio.CancelledError()
            with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
                while chunk := fsrc.read(8 * 1024 * 1024):
                    if cancel_copy.is_set():
                        raise asyncio.CancelledError()
                    fdst.write(chunk)
            shutil.copystat(src, dst)
            return dst

        fut = loop.run_in_executor(
            None,
            functools.partial(
                shutil.copytree,
                request._adapter_path,
                request._output_model_path,
                ignore=_ignore_top_state,
                copy_function=_cancellable_copy,
            ),
        )
        try:
            await fut
            self._write_merge_info(request)
        except BaseException:
            cancel_copy.set()
            with contextlib.suppress(BaseException):
                await asyncio.shield(fut)
            self._safe_rmtree_under_root(request._output_model_path)
            raise
        self.logger.info(
            f"Staged HF checkpoint for job {request._task_id}: "
            f"{request._output_model_path}"
        )
        return request._output_model_path

    async def run_adapter_merge(self, request: AdapterMergeRequest) -> str:
        """
        Export a LoRA checkpoint: merge its adapter into the base model.
        The merge runs in a dedicated virtual environment,
        launched as a subprocess so that:
          - the checkpoint is written by the same major `transformers` version
            that the vLLM inference container serves it.
          - the large base-model memory footprint is fully reclaimed by the OS
            when the process exits, and
          - a crash or OOM in the merge cannot take down the API process.
          - merges are serialized via a lock to allow only one merge at a time
            and to bound peak host memory usage.
        """
        async with self._adapter_merge_lock:
            self.logger.info(f"Starting adapter merge for job {request._task_id}")
            try:
                await run_merge_subprocess_async(
                    self._base_model_hf_repo_id,
                    request._adapter_path,
                    request._output_model_path,
                )
                # Written last, in the parent, so its presence marks the checkpoint
                # fully complete and records provenance for `list_merged_checkpoints`.
                self._write_merge_info(request)
            except BaseException:
                self._safe_rmtree_under_root(request._output_model_path)
                raise
            self.logger.info(
                f"Completed adapter merge for job {request._task_id}: "
                f"{request._output_model_path}"
            )
            return request._output_model_path

    @staticmethod
    def _is_within_dir(base: str, path: str) -> bool:
        """True if `path` resolves to a location strictly inside `base`.
        Rejects traversal and absolute-path escapes when
        `path` was built from untrusted input.
        """
        base = os.path.realpath(base)
        target = os.path.realpath(path)
        return target != base and os.path.commonpath([base, target]) == base

    def _safe_rmtree_under_root(self, path: str) -> None:
        """Delete `path` only if it resolves to a location strictly inside the
        merged-models root."""
        if self._is_within_dir(merged_models_root(), path):
            shutil.rmtree(os.path.realpath(path), ignore_errors=True)
        else:
            self.logger.error(
                f"Refusing to delete path outside merged-models root: {path!r}"
            )

    def _write_merge_info(self, request: AdapterMergeRequest) -> None:
        # Enforce locally that we only ever write inside the merged-models root,
        # rather than trusting the caller to have set a safe output path.
        if not self._is_within_dir(merged_models_root(), request._output_model_path):
            raise ValueError(
                f"Refusing to write merge info outside merged-models root: "
                f"{request._output_model_path!r}"
            )
        info = {
            "merge_id": request._task_id,
            "model": self._base_model_hf_repo_id,
            "source_job_id": request.source_job_id,
            "checkpoint_id": request.checkpoint_id,
            "created_at": time.time(),
        }
        info_path = os.path.join(request._output_model_path, MERGE_INFO_FILE_NAME)

        fd, tmp_path = tempfile.mkstemp(
            dir=request._output_model_path, prefix=".merge_info.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(info, f)
            os.replace(tmp_path, info_path)
        except Exception:
            os.unlink(tmp_path)
            raise
