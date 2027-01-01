# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import asyncio
import math
import os
import shutil
import time
from dataclasses import dataclass, field
from enum import Enum
from multiprocessing import Event
from pathlib import Path
from sqlite3 import IntegrityError
from threading import Lock
from typing import Any, Callable, Dict, Optional

from config.constants import (
    JobTypes,
    adapters_root,
    checkpoints_root,
    generations_root,
    job_database_path,
    merged_models_root,
)
from config.settings import get_settings
from domain.base_request import BaseRequest
from domain.worker_replacement import WorkerReplacementOutcome
from fastapi import HTTPException
from starlette.status import HTTP_429_TOO_MANY_REQUESTS, HTTP_503_SERVICE_UNAVAILABLE

from utils.logger import TTLogger

TASK_QUEUE_FULL_DETAIL = "Task queue is full. Please try again later."
MAX_JOBS_REACHED_DETAIL = "Maximum job limit reached"
WORKER_REPLACEMENT_RETRY_DELAY_SECONDS = 0.1
WORKER_REPLACEMENT_MAX_RETRIES = 3
AUTO_CLEANUP_EXEMPT_JOB_TYPES = frozenset(
    {
        JobTypes.TRAINING.value,
        JobTypes.ADAPTER_MERGE.value,
        JobTypes.MODEL_EXPORT.value,
    }
)
# The jobs that prepare a training job's checkpoint for inference (the export
# endpoint's model_export, and earlier servers' adapter_merge). Each is linked
# to its training job, whose export_job_ids lists it, and is deleted with it.
EXPORT_JOB_TYPES = frozenset(
    {
        JobTypes.ADAPTER_MERGE.value,
        JobTypes.MODEL_EXPORT.value,
    }
)


class JobFailure(Exception):
    """An error that fails its job with ``code`` rather than ``processing_error``.

    ``str(error)`` becomes the job's error message, which clients see.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class JobStatus(str, Enum):
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    CANCELLING = "cancelling"


@dataclass
class Job:
    id: str
    job_type: str
    model: str
    request_parameters: dict = field(default_factory=dict)
    org_id: Optional[str] = None
    status: JobStatus = JobStatus.QUEUED
    created_at: int = None
    completed_at: Optional[int] = None
    result_path: Optional[str] = None
    error: Optional[dict] = None
    export_job_ids: set[str] = field(default_factory=set)
    local_progress_time: Optional[float] = None
    _task: Callable = None
    _progress_tracker: Any = None
    _worker_assignment: Any = None
    _mark_worker_retiring: Optional[Callable[[str, int], bool]] = None
    _replace_worker: Optional[Callable[[str, int, Any], WorkerReplacementOutcome]] = (
        None
    )
    start_event: Optional[Event] = None
    cancel_event: Optional[Event] = None
    job_metrics: list = field(default_factory=list)
    job_logs: list = field(default_factory=list)
    job_checkpoints: list = field(default_factory=list)
    # Private to this job. Never include object keys in public metadata.
    generation_outputs: Optional[list[dict]] = field(default=None, repr=False)

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = int(time.time())
        if self.local_progress_time is None:
            self.local_progress_time = time.monotonic()

    def mark_in_progress(self):
        self.status = JobStatus.IN_PROGRESS
        if self._progress_tracker is not None:
            self.touch_progress()

    def touch_progress(self) -> float:
        """Record progress locally and in the shared worker heartbeat."""
        self.local_progress_time = time.monotonic()
        if self._progress_tracker is not None:
            self._progress_tracker.value = self.local_progress_time
        return self.local_progress_time

    def progress_time(self) -> float:
        """Return worker progress when shared, otherwise local job progress."""
        if self._progress_tracker is not None:
            return float(self._progress_tracker.value)
        return self.local_progress_time

    def assigned_worker_identity(self) -> Optional[tuple[str, int]]:
        if self._worker_assignment is None:
            return None
        return self._worker_assignment.identity

    def mark_completed(self, result_path: str):
        self.completed_at = int(time.time())
        self.status = JobStatus.COMPLETED
        self.result_path = result_path

    def mark_cancelling(self):
        self.status = JobStatus.CANCELLING

    def mark_cancelled(self):
        self.status = JobStatus.CANCELLED
        self.completed_at = int(time.time())

    def mark_failed(self, error_code: str, error_message: str):
        self.completed_at = int(time.time())
        self.status = JobStatus.FAILED
        self.error = {"code": error_code, "message": error_message}

    def is_in_progress(self) -> bool:
        return self.status == JobStatus.IN_PROGRESS

    def is_cancelling(self) -> bool:
        return self.status == JobStatus.CANCELLING

    def is_completed(self) -> bool:
        return self.status == JobStatus.COMPLETED

    def is_terminal(self) -> bool:
        return self.status in [
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
        ]

    def to_public_dict(self) -> dict:
        data = {
            "id": self.id,
            "job_type": self.job_type,
            "status": self.status.value,
            "created_at": self.created_at,
            "model": self.model,
            "request_parameters": self.request_parameters,
        }
        if self.job_type == JobTypes.TRAINING.value:
            # The exports made from its checkpoints.
            data["export_job_ids"] = sorted(self.export_job_ids)
        if self.org_id:
            data["org_id"] = self.org_id
        if self.completed_at:
            data["completed_at"] = self.completed_at
        if self.error:
            data["error"] = self.error
        return data


class JobManager:
    def __init__(self):
        self._logger = TTLogger()
        self._settings = get_settings()
        # In-memory storage for submitted jobs
        self._jobs: Dict[str, Job] = {}
        self._deleting_job_ids: set[str] = set()
        self._jobs_lock = Lock()

        self.db = None

        if self._settings.enable_job_persistence:
            from utils.job_database import JobDatabase

            self.db = JobDatabase(db_path=Path(job_database_path()))
            self._logger.info("Job persistence enabled with database")
            self._restore_jobs_from_db()

        # Background cleanup task
        self._cleanup_task: Callable = None
        self._start_cleanup_task()

    async def create_job(
        self,
        job_id: str,
        job_type: JobTypes,
        model: str,
        request: BaseRequest,
        task_function: Callable,
        result_path: Optional[str] = None,
        start_event: Optional[Event] = None,
        cancel_event: Optional[Event] = None,
        job_metrics: list = None,
        job_logs: list = None,
        job_checkpoints: list = None,
        progress_tracker: Any = None,
        worker_assignment: Any = None,
        mark_worker_retiring: Optional[Callable[[str, int], bool]] = None,
        replace_worker: Optional[
            Callable[[str, int, Any], WorkerReplacementOutcome]
        ] = None,
        org_id: Optional[str] = None,
        request_parameters: Optional[dict] = None,
    ) -> dict:
        """Create job, start processing in background, and return initial job metadata.

        ``request_parameters`` overrides the stored and echoed request, e.g.
        the client's URL form of a request whose media was since downloaded.
        """
        if request_parameters is None:
            request_parameters = request.model_dump(mode="json")
        with self._jobs_lock:
            self._enforceAdmissionLimits()

            job = Job(
                id=job_id,
                job_type=job_type.value,
                model=model,
                request_parameters=request_parameters,
                org_id=org_id,
                _progress_tracker=progress_tracker,
                _worker_assignment=worker_assignment,
                _mark_worker_retiring=mark_worker_retiring,
                _replace_worker=replace_worker,
            )

            parent_job = None
            if job_type.value in EXPORT_JOB_TYPES:
                source_job_id = request_parameters.get("source_job_id")
                if not source_job_id:
                    raise ValueError("Export jobs must provide source_job_id")
                parent_job = self._get_job_if_authorized(source_job_id, org_id)
                if parent_job is None or parent_job.job_type != JobTypes.TRAINING.value:
                    raise ValueError(f"Training job '{source_job_id}' not found")
                if parent_job.id in self._deleting_job_ids:
                    raise ValueError(f"Training job '{source_job_id}' is being deleted")

            if result_path:
                job.result_path = result_path
            if start_event:
                job.start_event = start_event
            if cancel_event:
                job.cancel_event = cancel_event
            if job_metrics is not None:
                job.job_metrics = job_metrics
            if job_logs is not None:
                job.job_logs = job_logs
            if job_checkpoints is not None:
                job.job_checkpoints = job_checkpoints

            if self.db:
                try:
                    self.db.insert_job(
                        job_id=job.id,
                        job_type=job.job_type,
                        model=job.model,
                        request_parameters=job.request_parameters,
                        status=job.status.value,
                        created_at=job.created_at,
                        org_id=job.org_id,
                    )
                    if result_path:
                        self.db.update_result_path(job_id, result_path)
                except Exception as e:
                    self._logger.error(
                        f"Failed to insert job {job_id} into database: {e}"
                    )
                    raise

            # we only add the job to the in-memory storage if the database insert was successful
            self._jobs[job_id] = job
            if parent_job is not None:
                parent_job.export_job_ids.add(job.id)
            self._logger.info(f"Job {job_id} created.")

        job._task = asyncio.create_task(self._process_job(job, request, task_function))

        return job.to_public_dict()

    def check_admission(self) -> None:
        """Raise the 429 or 503 that ``create_job`` would, before costly
        request preparation. ``create_job`` checks again."""
        with self._jobs_lock:
            self._enforceAdmissionLimits()

    def _enforceAdmissionLimits(self) -> None:
        """Reject new work when outstanding jobs or stored records are full."""
        activeCount = sum(1 for job in self._jobs.values() if not job.is_terminal())
        if activeCount >= self._settings.max_queue_size:
            raise HTTPException(
                status_code=HTTP_429_TOO_MANY_REQUESTS,
                detail=TASK_QUEUE_FULL_DETAIL,
                headers={"Retry-After": "60"},
            )
        if len(self._jobs) >= self._settings.max_jobs:
            raise HTTPException(
                status_code=HTTP_503_SERVICE_UNAVAILABLE,
                detail=MAX_JOBS_REACHED_DETAIL,
                headers={"Retry-After": "60"},
            )

    def _get_job_if_authorized(
        self, job_id: str, org_id: Optional[str] = None
    ) -> Optional[Job]:
        """Retrieve a job by ID, returning None if org_id is set and doesn't match."""
        job = self._jobs.get(job_id)
        if job is None or (org_id is not None and job.org_id != org_id):
            return None
        return job

    def get_all_jobs_metadata(
        self, job_type: JobTypes = None, org_id: Optional[str] = None
    ) -> list[dict]:
        """Get metadata for all jobs, optionally filtered by job type and org."""
        with self._jobs_lock:
            return [
                job.to_public_dict()
                for job in self._jobs.values()
                if (job_type is None or job.job_type == job_type.value)
                and (org_id is None or job.org_id == org_id)
            ]

    def has_unfinished_jobs(self, job_type: JobTypes) -> bool:
        """Whether a ``job_type`` job of any organization is queued, running or
        cancelling."""
        with self._jobs_lock:
            return any(
                job.job_type == job_type.value and not job.is_terminal()
                for job in self._jobs.values()
            )

    def get_job_metadata(
        self, job_id: str, org_id: Optional[str] = None
    ) -> Optional[dict]:
        """Get job metadata (public fields only)."""
        with self._jobs_lock:
            job = self._get_job_if_authorized(job_id, org_id)
            if job:
                return job.to_public_dict()
            return None

    def save_generation_outputs(self, job_id: str, outputs: list[dict]) -> None:
        """Keep the S3 manifest for the lifetime of the owning job."""
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if (
                job
                and job.job_type == JobTypes.GENERATION.value
                and not job.is_terminal()
            ):
                job.generation_outputs = outputs

    def generation_outputs(self, job_id: str) -> Optional[list[dict]]:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            return job.generation_outputs if job and job.is_completed() else None

    def fail_missing_output(self, job_id: str) -> None:
        """Preserve the original expiry when a local fallback disappears."""
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if (
                job_id in self._deleting_job_ids
                or not job
                or not job.is_completed()
                or not job.generation_outputs
            ):
                return
            job.status = JobStatus.FAILED
            job.error = {
                "code": "output_lost",
                "message": "Generation output is no longer available",
            }
            self._sync_status_to_db(job)

    def get_job_result_path(
        self, job_id: str, org_id: Optional[str] = None
    ) -> Optional[str]:
        """Get job result path if completed."""
        with self._jobs_lock:
            job = self._get_job_if_authorized(job_id, org_id)
            if job:
                if job.job_type != JobTypes.TRAINING.value and job.is_terminal():
                    return job.result_path if job.is_completed() else None
                else:
                    return job.result_path
            return None

    def get_job_metrics(
        self, job_id: str, org_id: Optional[str] = None
    ) -> Optional[list]:
        with self._jobs_lock:
            job = self._get_job_if_authorized(job_id, org_id)
            if job:
                return job.job_metrics
        return None

    def get_job_logs(self, job_id: str, org_id: Optional[str] = None) -> Optional[list]:
        with self._jobs_lock:
            job = self._get_job_if_authorized(job_id, org_id)
            if job:
                return job.job_logs
        return None

    def get_job_checkpoints(
        self, job_id: str, org_id: Optional[str] = None
    ) -> Optional[list]:
        with self._jobs_lock:
            job = self._get_job_if_authorized(job_id, org_id)
            if job:
                return job.job_checkpoints
        return None

    def cancel_job(self, job_id: str, org_id: Optional[str] = None) -> Optional[dict]:
        """Cancel job, cancel if in progress, and return cancellation confirmation."""
        with self._jobs_lock:
            job = self._get_job_if_authorized(job_id, org_id)
            if not job:
                self._logger.warning(f"Cancel failed: Job {job_id} not found.")
                return None
            if job_id in self._deleting_job_ids:
                self._logger.warning(f"Cancel failed: Job {job_id} is being deleted.")
                return None

            if job.is_terminal():
                self._logger.warning(
                    f"Cancel failed: Job {job_id} is already {job.status.value}."
                )
                return None

            # Publish cancellation before deciding whether a queued job is
            # unassigned. A worker that already passed its first cancellation
            # check either publishes its assignment for this re-read or sees
            # the event on its second check and rejects the request.
            if job.status == JobStatus.QUEUED and job.cancel_event:
                job.cancel_event.set()

            # The start-event monitor can briefly lag behind a worker claim.
            # Only a still-unassigned queued job is safe to finish immediately.
            if (
                job.status == JobStatus.QUEUED
                and job.assigned_worker_identity() is None
            ):
                self._cleanup_job(job, force=True)
                job.mark_cancelled()
                self._sync_status_to_db(job)
                self._logger.info(f"Queued job {job_id} cancelled immediately.")
                return job.to_public_dict()

            job.mark_cancelling()
            self._sync_status_to_db(job)

            self._cleanup_job(job)

            self._logger.info(f"Job {job_id} cancellation initiated.")
            return job.to_public_dict()

    async def delete_job(
        self,
        job_id: str,
        org_id: Optional[str] = None,
    ) -> bool:
        """Delete a job, force-stopping its training worker when still active."""
        with self._jobs_lock:
            job = self._get_job_if_authorized(job_id, org_id)
            if job is None:
                return False

            force_delete = not job.is_terminal()
            if force_delete and job.job_type != JobTypes.TRAINING.value:
                raise ValueError(
                    f"Only active training jobs can be force-deleted; job "
                    f"'{job.id}' is {job.status.value}"
                )
            if (
                force_delete
                and job.status != JobStatus.QUEUED
                and (job._mark_worker_retiring is None or job._replace_worker is None)
            ):
                raise ValueError(
                    f"Active training job '{job.id}' does not support force-delete"
                )

            jobs_to_delete = self._collect_jobs_for_manual_deletion(
                job, allow_active_root=force_delete
            )
            # Validate every path before force-stopping a worker so a malformed
            # result path cannot leave the job stopped but undeletable.
            for job_to_delete in jobs_to_delete:
                self._validate_result_path_for_deletion(job_to_delete)
            self._deleting_job_ids.update(
                job_to_delete.id for job_to_delete in jobs_to_delete
            )
            worker_identity = None
            if force_delete:
                job.mark_cancelling()
                self._sync_status_to_db(job)
                worker_identity = self._prepare_force_delete(job)

        try:
            if force_delete:
                if worker_identity is not None:
                    await self._replace_worker_for_force_delete(job, worker_identity)

                running_task = self._cleanup_job(job, force=True)
                if running_task is not None:
                    await asyncio.gather(running_task, return_exceptions=True)

            # Delete children first so a partial failure never leaves an export
            # job whose parent training record has already been removed.
            deletion_order = jobs_to_delete[1:] + jobs_to_delete[:1]
            for job_to_delete in deletion_order:
                self._delete_job_and_result(job_to_delete)
                with self._jobs_lock:
                    self._jobs.pop(job_to_delete.id, None)
                    if job_to_delete.job_type in EXPORT_JOB_TYPES:
                        source_job_id = job_to_delete.request_parameters.get(
                            "source_job_id"
                        )
                        parent_job = self._jobs.get(source_job_id)
                        if parent_job is not None:
                            parent_job.export_job_ids.discard(job_to_delete.id)
        finally:
            with self._jobs_lock:
                self._deleting_job_ids.difference_update(
                    job_to_delete.id for job_to_delete in jobs_to_delete
                )

        self._logger.info(
            f"Manually deleted {len(jobs_to_delete)} job(s): "
            f"{', '.join(job.id for job in jobs_to_delete)}"
        )
        return True

    def _collect_jobs_for_manual_deletion(
        self, job: Job, *, allow_active_root: bool = False
    ) -> list[Job]:
        """Collect the job and its export jobs while ``_jobs_lock`` is held."""
        jobs_to_delete = [job]
        if job.job_type == JobTypes.TRAINING.value:
            for child_job_id in sorted(job.export_job_ids):
                if child_job_id in self._deleting_job_ids:
                    raise ValueError(f"Export job '{child_job_id}' is being deleted")
                child_job = self._jobs.get(child_job_id)
                if child_job is not None:
                    if child_job.org_id != job.org_id:
                        raise ValueError(
                            f"Export job '{child_job.id}' belongs to a "
                            "different organization"
                        )
                    jobs_to_delete.append(child_job)

        for index, job_to_delete in enumerate(jobs_to_delete):
            if job_to_delete.id in self._deleting_job_ids:
                raise ValueError(f"Job '{job_to_delete.id}' is being deleted")
            if not job_to_delete.is_terminal() and not (
                allow_active_root and index == 0
            ):
                raise ValueError(
                    f"Only terminal jobs can be deleted; job "
                    f"'{job_to_delete.id}' is {job_to_delete.status.value}"
                )
        return jobs_to_delete

    async def shutdown(self):
        """Gracefully shutdown job manager and transition active jobs to terminal states."""
        self._logger.info("Shutting down job manager")

        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass

        running_tasks = []
        with self._jobs_lock:
            for job_id in list(self._jobs.keys()):
                job = self._jobs[job_id]

                if not job.is_terminal():
                    self._logger.info(
                        f"Terminating active job {job_id} during shutdown."
                    )

                    job.mark_cancelling()
                    self._sync_status_to_db(job)

                    # force the job to be cancelled without waiting for the runner to handle it, since we are shutting down the server
                    task = self._cleanup_job(job, force=True)
                    if task:
                        running_tasks.append(task)

                # Always remove from memory tracking during shutdown
                self._jobs.pop(job_id)

        if running_tasks:
            await asyncio.gather(*running_tasks, return_exceptions=True)
        self._logger.info("Job manager shutdown complete")

    async def _mark_job_in_progress(self, job: Job):
        if job.start_event:
            while not job.start_event.is_set():
                if (
                    job.status == JobStatus.CANCELLING
                    and job.cancel_event
                    and job.cancel_event.is_set()
                    and job.assigned_worker_identity() is None
                ):
                    self._logger.info(
                        f"Job {job.id} was rejected by the worker during cancellation"
                    )
                    self._cleanup_job(job, force=True)
                    return
                await asyncio.sleep(0.5)

        if job.status == JobStatus.QUEUED:
            job.mark_in_progress()
            self._sync_status_to_db(job)

    async def _process_job(self, job: Job, request: BaseRequest, task_function):
        data_persister = None
        try:
            progress_monitor = asyncio.create_task(self._mark_job_in_progress(job))

            if self.db:
                data_persister = asyncio.create_task(self._persist_job_data_to_db(job))

            result_path = await task_function(request)

            # enforcing result_path to be a string
            if result_path is not None and not isinstance(result_path, str):
                raise TypeError(f"result_path must be str, not {type(result_path)}")
            # for training job types, the path is set on job creation, and needs to be the same as the path returned by the task function
            if job.result_path and job.result_path != result_path:
                raise ValueError(
                    f"The initially set result_path differs from the path returned by the task function ({job.result_path} != {result_path})."
                )

            if job.status == JobStatus.CANCELLING:
                self._logger.info(f"Job {job.id} was cooperatively cancelled by runner")
                # The runner can finish the file before the cancel reaches it.
                # Record the path even though the job is not `completed`: without
                # it neither delete_job nor the retention sweep can ever remove
                # the file. get_job_result_path still returns None for a
                # cancelled job, so /download stays 404.
                if isinstance(result_path, str):
                    job.result_path = result_path
                job.mark_cancelled()
                self._sync_status_to_db(job)
                return  # we return here to avoid marking the job as completed

            job.mark_completed(result_path=result_path)
            self._sync_status_to_db(job)

        except asyncio.CancelledError:
            self._logger.info(f"Job {job.id} was cancelled")
            if not job.is_terminal():
                job.mark_cancelled()
                self._sync_status_to_db(job)
            self._cleanup_job(job)
            raise
        except Exception as e:
            self._logger.error(f"Job {job.id} failed: {e}")
            code = e.code if isinstance(e, JobFailure) else "processing_error"
            job.mark_failed(error_code=code, error_message=str(e))
            self._sync_status_to_db(job)
            if job.cancel_event:
                self._cleanup_job(job)
        finally:
            if not progress_monitor.done():
                progress_monitor.cancel()
            if data_persister and not data_persister.done():
                await data_persister
            job._task = None

    def _start_cleanup_task(self):
        """Start background task to periodically clean up old jobs."""

        async def cleanup_loop():
            while True:
                try:
                    await asyncio.sleep(self._settings.job_cleanup_interval_seconds)
                    self._cleanup_old_jobs()
                except asyncio.CancelledError:
                    self._logger.info("Job cleanup task cancelled")
                    break
                except Exception as e:
                    self._logger.error(f"Error in job cleanup task: {e}")

        self._cleanup_task = asyncio.create_task(cleanup_loop())
        self._logger.info("Job cleanup task started")

    def _cleanup_old_jobs(self):
        """Remove old completed/failed/cancelled, stuck in-progress, and stale cancelling jobs."""
        retention_cutoff = time.time() - self._settings.job_retention_seconds
        progress_cutoff = time.monotonic() - self._settings.job_max_stuck_time_seconds

        jobs_to_remove = []
        stuck_jobs = []

        with self._jobs_lock:
            for job in self._jobs.values():
                is_old_terminal = (
                    job.is_terminal()
                    and job.job_type not in AUTO_CLEANUP_EXEMPT_JOB_TYPES
                    and job.completed_at
                    and job.completed_at < retention_cutoff
                )
                if is_old_terminal:
                    jobs_to_remove.append(job)
                elif self._is_job_stuck(job, progress_cutoff):
                    stuck_jobs.append(job)

        if not jobs_to_remove and not stuck_jobs:
            return

        for job in stuck_jobs:
            # Progress and completion happen outside _jobs_lock. Claim the job as
            # failed only after re-reading both immediately before cancellation.
            with self._jobs_lock:
                current_job = self._jobs.get(job.id)
                if current_job is not job:
                    continue
                latest_progress_cutoff = (
                    time.monotonic() - self._settings.job_max_stuck_time_seconds
                )
                if not self._is_job_stuck(job, latest_progress_cutoff):
                    continue
                was_in_progress = job.is_in_progress()
                job.mark_failed(
                    error_code="stale_job",
                    error_message=(
                        "Job made no progress and was force-cancelled by cleanup"
                    ),
                )

            if was_in_progress:
                self._logger.warning(f"Force-cancelling stuck in-progress job {job.id}")
            else:
                self._logger.warning(f"Force-cancelling stale cancelling job {job.id}")
            self._cleanup_job(job, force=True)
            self._sync_status_to_db(job)

        removed_jobs = []
        with self._jobs_lock:
            for job in jobs_to_remove:
                current_job = self._jobs.get(job.id)
                if current_job is not job:
                    continue
                self._jobs.pop(job.id, None)
                removed_jobs.append(job)

        deleted_jobs = []
        for job in removed_jobs:
            try:
                self._delete_job_and_result(job)
            except Exception as e:
                self._logger.error(
                    f"Deletion failed for job {job.id} during cleanup: {e}"
                )
                with self._jobs_lock:
                    self._jobs.setdefault(job.id, job)
                continue
            deleted_jobs.append(job)

        if deleted_jobs:
            self._logger.info(
                f"Deleted {len(deleted_jobs)} old job(s): "
                f"{', '.join(job.id for job in deleted_jobs)}"
            )

    def _is_job_stuck(self, job: Job, progress_cutoff: float) -> bool:
        if not (job.is_in_progress() or job.is_cancelling()):
            return False
        return job.progress_time() < progress_cutoff

    def _validate_result_path_for_deletion(self, job: Job) -> Optional[str]:
        if not job.result_path or not isinstance(job.result_path, str):
            return None

        result_roots = {
            # A LoRA run's adapters, or a full fine-tune's checkpoints.
            JobTypes.TRAINING.value: (adapters_root, checkpoints_root),
            JobTypes.ADAPTER_MERGE.value: (merged_models_root,),
            JobTypes.MODEL_EXPORT.value: (merged_models_root,),
            JobTypes.GENERATION.value: (generations_root,),
        }
        root_factories = result_roots.get(job.job_type)
        if root_factories is not None:
            path = os.path.realpath(job.result_path)
            roots = [
                os.path.realpath(root_factory()) for root_factory in root_factories
            ]
            if not any(
                path != root and os.path.commonpath([root, path]) == root
                for root in roots
            ):
                raise ValueError(
                    f"Refusing to delete result outside {' or '.join(roots)}: {path}"
                )
            return job.result_path

        if os.path.islink(job.result_path) or os.path.isfile(job.result_path):
            return job.result_path
        return None

    @staticmethod
    def _delete_result_path(result_path: Optional[str]) -> None:
        if result_path is None:
            return
        if os.path.islink(result_path) or os.path.isfile(result_path):
            os.remove(result_path)
        elif os.path.isdir(result_path):
            shutil.rmtree(result_path)

    def _delete_job_and_result(self, job: Job) -> None:
        result_path = self._validate_result_path_for_deletion(job)
        self._delete_result_path(result_path)
        if self.db:
            self.db.delete_job(job.id)

    def _cleanup_job(self, job: Job, force: bool = False):
        running_task = None
        if job._task and not job._task.done():
            self._logger.warning(f"Cancelling active job {job.id}")
            if job.cancel_event:
                job.cancel_event.set()
            if not job.cancel_event or force:
                job._task.cancel()
            running_task = job._task

        return running_task

    def _prepare_force_delete(self, job: Job) -> Optional[tuple[str, int]]:
        """Publish cancellation and capture a worker that already claimed the job."""
        if job._mark_worker_retiring is None or job._replace_worker is None:
            if job.cancel_event:
                job.cancel_event.set()
            return None

        worker_identity = job.assigned_worker_identity()
        if worker_identity is not None:
            marked_for_retirement = self._mark_worker_retiring(job, worker_identity)
            if job.cancel_event:
                job.cancel_event.set()
            if not marked_for_retirement:
                self._logger.warning(
                    f"Worker retirement could not be published while deleting "
                    f"job {job.id}; replacement will revalidate its identity"
                )
        else:
            if job.cancel_event:
                job.cancel_event.set()

            # Close the race where a worker claims the request immediately
            # before cancellation becomes visible to it.
            worker_identity = job.assigned_worker_identity()
            if worker_identity is not None:
                self._mark_worker_retiring(job, worker_identity)

        return worker_identity

    def _mark_worker_retiring(self, job: Job, worker_identity: tuple[str, int]) -> bool:
        worker_id, worker_pid = worker_identity
        try:
            return job._mark_worker_retiring(worker_id, worker_pid)
        except Exception as e:
            self._logger.error(
                f"Failed to mark worker {worker_id} as retiring while deleting "
                f"job {job.id}: {e}"
            )
            return False

    async def _replace_worker_for_force_delete(
        self, job: Job, worker_identity: tuple[str, int]
    ) -> None:
        """Fence and replace the assigned worker before deleting job data."""
        expected_identity = worker_identity
        retry_count = 0
        try:
            while True:
                current_identity = job.assigned_worker_identity()
                if current_identity is None:
                    return
                if current_identity != expected_identity:
                    expected_identity = current_identity
                    self._mark_worker_retiring(job, expected_identity)

                worker_id, worker_pid = expected_identity
                outcome = await asyncio.to_thread(
                    job._replace_worker,
                    worker_id,
                    worker_pid,
                    job._worker_assignment,
                )
                if outcome == WorkerReplacementOutcome.REPLACED:
                    return

                current_identity = job.assigned_worker_identity()
                if current_identity is None:
                    return

                if outcome != WorkerReplacementOutcome.RETRY_REQUIRED:
                    if current_identity != expected_identity:
                        retry_count = 0
                        continue
                    raise RuntimeError(
                        f"Worker replacement returned {outcome.value} but job "
                        f"{job.id} still owns {current_identity}"
                    )

                retry_count += 1
                if retry_count >= WORKER_REPLACEMENT_MAX_RETRIES:
                    raise TimeoutError(
                        f"Timed out fencing worker {worker_id} for job {job.id}"
                    )
                await asyncio.sleep(WORKER_REPLACEMENT_RETRY_DELAY_SECONDS)
        except Exception as e:
            raise ValueError(
                f"Could not force-delete job {job.id}: failed to replace "
                f"worker {worker_id}"
            ) from e

    def _sync_status_to_db(self, job: Job, **overrides):
        if not self.db:
            return
        try:
            self.db.update_job_status(
                job.id,
                job.status.value,
                completed_at=overrides.get("completed_at", job.completed_at),
                result_path=overrides.get("result_path", job.result_path),
                error_message=overrides.get("error_message", job.error),
            )
        except Exception as e:
            self._logger.error(
                f"DB sync failed for job {job.id} to '{job.status.value}': {e}"
            )

    async def _persist_job_data_to_db(self, job: Job):
        if job.job_type != JobTypes.TRAINING.value:
            return
        streams = [
            (self.get_job_metrics(job.id), self._insert_metric, "metric"),
            (self.get_job_checkpoints(job.id), self._insert_checkpoint, "checkpoint"),
            (self.get_job_logs(job.id), self._insert_log, "log"),
        ]
        last_seen = [0] * len(streams)
        failed = [items is None for items, _, _ in streams]
        while True:
            for i, (items, insert_fn, label) in enumerate(streams):
                if failed[i]:
                    continue
                last_seen[i] = self._persist_new_items(
                    job, items, last_seen[i], insert_fn, label
                )
                if last_seen[i] < 0:
                    failed[i] = True
            if job.is_terminal():
                break
            await asyncio.sleep(1.0)

    def _persist_new_items(
        self,
        job: Job,
        items_list: list,
        last_seen: int,
        insert_fn: Callable[[str, Any, int], None],
        item_label: str,
    ) -> int:
        current_len = len(items_list)
        for i in range(last_seen, current_len):
            try:
                insert_fn(job.id, items_list[i], i)
            except IntegrityError:
                self._logger.warning(
                    f"Duplicate {item_label} for job {job.id}: {items_list[i]}"
                )
            except Exception as e:
                self._logger.error(
                    f"Failed to persist {item_label} for job {job.id}: {e}"
                )
                return -1
        return current_len

    def _insert_metric(self, job_id: str, metric: dict, _index: int):
        raw_value = metric["value"]
        value = (
            None
            if isinstance(raw_value, float) and not math.isfinite(raw_value)
            else raw_value
        )
        raw_lr = metric.get("learning_rate")
        learning_rate = (
            None if isinstance(raw_lr, float) and not math.isfinite(raw_lr) else raw_lr
        )
        self.db.insert_metric(
            job_id=job_id,
            global_step=metric["global_step"],
            epoch=metric["epoch"],
            metric_name=metric["metric_name"],
            value=value,
            learning_rate=learning_rate,
            timestamp=metric["timestamp"],
        )

    @staticmethod
    def _sanitize_json(value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k: JobManager._sanitize_json(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [JobManager._sanitize_json(v) for v in value]
        return value

    def _insert_checkpoint(self, job_id: str, ckpt: dict, _index: int):
        self.db.insert_checkpoint(
            job_id=job_id,
            checkpoint_id=ckpt["id"],
            step=ckpt["step"],
            epoch=ckpt["epoch"],
            metrics=self._sanitize_json(ckpt.get("metrics", {})),
            created_at=ckpt["created_at"],
        )

    def _insert_log(self, job_id: str, log_entry: dict, index: int):
        self.db.insert_log(
            job_id=job_id,
            log_index=index,
            timestamp=log_entry["timestamp"],
            log_type=log_entry["type"],
            step=log_entry.get("step"),
            message=log_entry["message"],
        )

    def _restore_jobs_from_db(self):
        """
        Restore all jobs from database on server restart.
        Mark stuck jobs as failed or cancelled.
        """
        if not self.db:
            return

        try:
            db_jobs = self.db.get_all_jobs()
            restored_jobs = {}
            for db_job in db_jobs:
                original_status = db_job["status"]

                job = Job(
                    id=db_job["id"],
                    job_type=db_job["job_type"],
                    model=db_job["model"],
                    request_parameters=db_job["request_parameters"],
                    org_id=db_job.get("org_id"),
                    status=JobStatus(original_status),
                    created_at=db_job["created_at"],
                    completed_at=db_job.get("completed_at"),
                    result_path=db_job.get("result_path"),
                    error=db_job.get("error_message"),
                )

                if db_job["job_type"] == JobTypes.TRAINING.value:
                    try:
                        metrics = self.db.get_metrics_flat(job.id)
                        if metrics:
                            job.job_metrics = metrics
                    except Exception as e:
                        self._logger.error(
                            f"Failed to restore metrics for job {job.id}: {e}"
                        )
                    try:
                        checkpoints = self.db.get_checkpoints(job.id)
                        if checkpoints:
                            job.job_checkpoints = checkpoints
                        if job.job_checkpoints:
                            job.job_checkpoints = self._validate_checkpoints_on_disk(
                                job
                            )
                    except Exception as e:
                        self._logger.error(
                            f"Failed to restore checkpoints for job {job.id}: {e}"
                        )
                    try:
                        logs = self.db.get_logs(job.id)
                        if logs:
                            job.job_logs = logs
                    except Exception as e:
                        self._logger.error(
                            f"Failed to restore logs for job {job.id}: {e}"
                        )

                # If job was stuck, mark it as failed or cancelled and sync to database
                if not job.is_terminal():
                    if original_status == "cancelling":
                        job.mark_cancelled()
                    else:
                        job.mark_failed(
                            "server_restart", "Job interrupted by system restart"
                        )

                    # we override the completed_at time with the creation time, since we don't know the time of the system restart
                    job.completed_at = db_job["created_at"]

                    self._logger.warning(
                        f"Job {db_job['id']} was stuck in '{original_status}'. "
                        f"Syncing to '{job.status.value}'."
                    )
                    try:
                        self.db.update_job_status(
                            job.id,
                            job.status.value,
                            completed_at=job.completed_at,
                            error_message=job.error,
                        )
                    except Exception as e:
                        self._logger.error(
                            f"Failed to sync corrected status for job {job.id} to DB: {e}"
                        )
                else:
                    self._logger.debug(
                        f"Restored job {job.id} from database (status: {job.status.value})"
                    )

                restored_jobs[job.id] = job

            for job in restored_jobs.values():
                if job.job_type not in EXPORT_JOB_TYPES:
                    continue
                source_job_id = job.request_parameters.get("source_job_id")
                parent_job = restored_jobs.get(source_job_id)
                if (
                    parent_job is not None
                    and parent_job.job_type == JobTypes.TRAINING.value
                    and parent_job.org_id == job.org_id
                ):
                    parent_job.export_job_ids.add(job.id)

            with self._jobs_lock:
                self._jobs.update(restored_jobs)
            if restored_jobs:
                self._logger.info(f"Restored {len(restored_jobs)} job(s) from database")

        except Exception as e:
            self._logger.error(f"Failed to restore jobs from database: {e}")

    def _validate_checkpoints_on_disk(self, job: Job) -> list:
        """Filter out checkpoints whose directories no longer exist on disk."""
        if not job.job_checkpoints:
            # no checkpoints to validate
            return job.job_checkpoints
        if not job.result_path:
            self._logger.warning(
                f"Job {job.id} has checkpoints but no result_path, clearing checkpoints"
            )
            return []
        try:
            existing_entries = set(os.listdir(job.result_path))
        except FileNotFoundError:
            self._logger.warning(
                f"Result path {job.result_path} for job {job.id} not found on disk, clearing all checkpoints"
            )
            return []
        valid_checkpoints = []
        for ckpt in job.job_checkpoints:
            if ckpt["id"] in existing_entries:
                valid_checkpoints.append(ckpt)
            else:
                self._logger.warning(
                    f"Checkpoint '{ckpt['id']}' for job {job.id} not found on disk, removing from restored data"
                )
        return valid_checkpoints


_job_manager_instance: Optional[JobManager] = None


def get_job_manager() -> JobManager:
    """Get or create singleton JobManager instance."""
    global _job_manager_instance
    if _job_manager_instance is None:
        _job_manager_instance = JobManager()
    return _job_manager_instance
