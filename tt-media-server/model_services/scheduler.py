# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import asyncio
import os
import signal
import time
from multiprocessing import Event as ProcessEvent
from multiprocessing import Lock as ProcessLock
from multiprocessing import Process  # Need multiprocessing queues
from multiprocessing import Queue as Queue
from threading import Lock
from typing import Any

from config.constants import CANARY_TASK_IDS, SHUTDOWN_SIGNAL, ModelServices, QueueType
from config.settings import get_settings
from device_workers.device_worker import device_worker
from device_workers.device_worker_dynamic_batch import (
    device_worker as device_worker_dynamic_batch,
)
from domain.worker_replacement import WorkerReplacementOutcome
from fastapi import HTTPException
from multihost import is_multihost_launch
from telemetry.multiprocess_setup import mark_worker_dead
from utils.decorators import log_execution_time
from utils.logger import TTLogger
from utils.simple_queue_factory import get_queue, get_task_queue

WORKER_CLAIM_BARRIER_TIMEOUT_SECONDS = 1.0
WORKER_TERMINATION_GRACE_PERIOD_SECONDS = 5.0
STARTUP_ERROR_MAX_CHARS = 500


class Scheduler:
    @log_execution_time("Scheduler init")
    def __init__(self):
        self.settings = get_settings()
        self.logger = TTLogger()
        self._worker_retirement_lock = Lock()
        self._worker_replacement_lock = Lock()
        self._setup_initial_variables()
        self._start_queues()

    def _start_queues(self):
        worker_count = self.get_worker_count()
        # Task queue must use a standard queue that can serialize arbitrary objects
        # SharedMemoryChunkQueue is only for result streaming
        self.task_queue = get_task_queue(
            queue_type=self.settings.queue_for_multiprocessing,
            size=self._get_max_queue_size(),
        )
        self.warmup_signals_queue = Queue(worker_count)

        # Create one result queue per worker (can use SharedMemoryChunkQueue)
        self.result_queues_by_worker = {}
        if self.settings.use_queue_per_worker:
            for i in range(worker_count):
                self.result_queues_by_worker[i] = get_queue(
                    queue_type=self.settings.queue_for_multiprocessing, size=10000
                )
        else:
            self.result_queues_by_worker[0] = get_queue(
                queue_type=self.settings.queue_for_multiprocessing, size=10000
            )

        self.error_queue = Queue()
        # Cancellation channel: when a FastAPI handler is cancelled or errored
        # out mid-flight (client read-timeout, asyncio.CancelledError, etc.),
        # base_service.process() pushes the request's task_id here so the worker
        # can abort the in-flight asyncio task in vLLM and free the slot it was
        # holding. Without this, the engine continues generating until natural
        # completion, starving sibling sub-requests waiting on max_num_seqs.
        # See #3533 (Problem 1).
        self.cancel_queue = Queue()

    def get_worker_count(self):
        if not hasattr(self, "worker_count"):
            self.worker_count = self._calculate_worker_count()
        return self.worker_count

    def _setup_initial_variables(self):
        # Rank 0 of a multi-host (tt-run) launch: a restarted worker can't
        # rejoin the other ranks, so worker failures end the whole job.
        self.is_multihost = is_multihost_launch()
        self.is_ready = False
        # Startup state of the current set of workers (see get_startup_state).
        self.ever_ready = False
        self.startup_failed = False
        self.startup_error = None
        self.startup_time = None
        self.first_ready_time = None
        self.init_errors = {}
        self.startup_exit_logged = False
        self.startup_timeout_logged = False
        self.listener_running = True
        self.device_warmup_listener_running = True
        self.workers_to_open = []
        self.worker_info = {}
        self.monitor_running = True
        self.result_queues = {}
        # Model-agnostic canary monitor; started after the first worker is ready
        # (see device_warmup_listener) and stopped in stop_workers.
        self.canary_monitor = None
        # Task references for asyncio tasks
        self.monitor_task_ref = None
        self.listener_task_ref = None
        self.device_warmup_listener_ref = None
        self.error_queue_listener_ref = None

    def cancel_task(self, task_id: str) -> None:
        """Signal the worker that the given task_id should be aborted.

        Best-effort and non-blocking: the worker may already have finished the
        task (in which case the signal is a no-op), or the cancel_queue may be
        unavailable during shutdown. Either way we don't raise.
        """
        if not task_id:
            return
        try:
            self.cancel_queue.put(task_id, block=False)
        except Exception:
            pass

    def process_request(self, request):
        try:
            self.check_is_model_ready()

            if self.task_queue.full():
                raise HTTPException(
                    status_code=429,
                    detail="Task queue is full. Please try again later.",
                )

            # Non-blocking put with timeout
            try:
                self.task_queue.put(request, timeout=1.0)
            except Exception:
                raise HTTPException(
                    status_code=429, detail="Unable to queue request - system busy"
                )

        except HTTPException:
            raise
        except Exception as e:
            self.logger.error(f"Error processing request: {e}")
            raise HTTPException(
                status_code=500, detail="Internal error processing request"
            )

    def check_is_model_ready(self) -> bool:
        if self.is_ready is not True:
            raise HTTPException(405, "Model is not ready")

        # Check if at least one worker is ready
        ready_workers = [
            worker_id
            for worker_id, info in self.worker_info.items()
            if info.get("is_ready", False)
        ]

        if not ready_workers:
            raise HTTPException(
                503,
                "Service unavailable: No workers available.",
            )

        return True

    def get_startup_state(self) -> dict:
        """Startup state for /health and /tt-liveness.

        startup_seconds runs from the start of the workers to the first ready
        worker, or to now while none is ready. The startup also counts as failed
        once every worker failed init or its process ended (see
        _worker_exit_error), and while none was ready within
        startup_timeout_seconds, when that is set.
        """
        seconds = 0.0
        if self.startup_time is not None:
            seconds = (self.first_ready_time or time.time()) - self.startup_time
        failed, error = self.startup_failed, self.startup_error
        if not failed:
            error = self._worker_exit_error() or self._startup_timeout_error(seconds)
            failed = error is not None
        state = {
            "ever_ready": self.ever_ready,
            "startup_failed": failed,
            "startup_seconds": round(seconds, 1),
        }
        if failed:
            state["startup_error"] = error[:STARTUP_ERROR_MAX_CHARS]
        return state

    def _worker_exit_error(self) -> str | None:
        """Error text once every worker failed and none was ready, counting a
        worker whose process ended without reporting (crash, kill).

        Report only: nothing is restarted. A reported init failure keeps its
        own text and comes first.
        """
        if self.ever_ready:
            return None
        failures = dict(self.init_errors)
        for worker_id, info in list(self.worker_info.items()):
            process = info["process"]
            if worker_id not in failures and not process.is_alive():
                failures[worker_id] = self._exit_reason(worker_id, process.exitcode)
        if len(failures) < self.worker_count:
            return None
        error = next(iter(failures.values()))
        if not self.startup_exit_logged:
            self.startup_exit_logged = True
            self.logger.error(
                f"All {self.worker_count} device worker(s) failed during startup; "
                f"the server will not become ready. First error: {error}"
            )
        return error

    @staticmethod
    def _exit_reason(worker_id: str, exitcode: int | None) -> str:
        """How a worker process ended before it was ready."""
        if not exitcode:
            return f"worker {worker_id} exited before it was ready"
        if exitcode > 0:
            return f"worker {worker_id} ended with exit code {exitcode}"
        try:
            name = f" ({signal.Signals(-exitcode).name})"
        except ValueError:
            name = ""
        return f"worker {worker_id} was killed by signal {-exitcode}{name}"

    def _startup_timeout_error(self, seconds: float) -> str | None:
        """Error text once no worker was ready within startup_timeout_seconds."""
        timeout = self.settings.startup_timeout_seconds
        if timeout <= 0 or self.ever_ready or seconds <= timeout:
            return None
        if not self.startup_timeout_logged:
            self.startup_timeout_logged = True
            self.logger.error(
                f"No device worker was ready after {timeout} seconds "
                "(startup_timeout_seconds); reporting the startup as failed."
            )
        return f"not ready after {timeout} seconds (startup_timeout_seconds)"

    def _record_init_failure(self, worker_id, error) -> None:
        """Mark the startup failed once every worker failed init and none was ready.

        Workers are restarted only after the first one is ready (see
        device_warmup_listener), so the server would stay "not ready" for good.
        """
        self.init_errors.setdefault(worker_id, str(error))
        if self.ever_ready or self.startup_failed:
            return
        if len(self.init_errors) < self.worker_count:
            return
        self.startup_failed = True
        self.startup_error = next(iter(self.init_errors.values()))
        self.logger.error(
            f"All {self.worker_count} device worker(s) failed to initialize; "
            f"the server will not become ready. First error: {self.startup_error}"
        )

    @log_execution_time("Scheduler - starting workers")
    async def start_workers(self):
        # keep result listener in the main event loop
        self.listener_task_ref = asyncio.create_task(self.result_listener())

        # keep device warmup listener in the main event loop, it'll close soon
        self.device_warmup_listener_ref = asyncio.create_task(
            self.device_warmup_listener()
        )
        # keep error listener in the main event loop
        self.error_queue_listener_ref = asyncio.create_task(self.error_listener())

        self.logger.info(f"Workers to start: {self.worker_count}")
        self.startup_time = time.time()

        # Start workers and wait for completion
        await self._start_workers_in_sequence()

        if self.is_multihost:
            # worker_health_monitor only starts once a worker is ready; this
            # covers a worker that dies (e.g. crashes) during startup.
            self.multihost_startup_watch_ref = asyncio.create_task(
                self._multihost_startup_watch()
            )

    async def _multihost_startup_watch(self):
        while not self.is_ready and self.monitor_running:
            dead = [
                worker_id
                for worker_id, info in self.worker_info.items()
                if not info["process"].is_alive()
            ]
            if dead:
                self._exit_multihost_job(f"worker(s) {dead} died during startup")
            await asyncio.sleep(1.0)

    async def _start_workers_in_sequence(self):
        """Start workers one by one with a delay to avoid overload"""
        while self.workers_to_open:
            self._start_worker()
            self.logger.info(
                f"Worker started, remaining workers to open: {len(self.workers_to_open)}"
            )

            # Add delay between worker starts to avoid resource contention
            if self.workers_to_open:  # Only sleep if there are more workers to start
                await asyncio.sleep(self.settings.new_device_delay_seconds)

        self.logger.info("All workers started in sequence")

    def _start_worker(self, worker_id=None, queue_index=None):
        """Start a single worker process.
        When restarting, pass queue_index from the worker's existing info so the
        correct result queue is used (worker_info is not reduced on restart).
        """
        self._validate_training_worker_configuration()

        if worker_id is None:
            worker_id = (
                self.workers_to_open.pop(0)
                if self.workers_to_open
                else Exception("No more workers to start")
            )
        worker_id = worker_id.lstrip("(").rstrip(")")

        self.logger.info(f"Starting worker {worker_id}")

        # A (re)started worker may still become ready.
        self.init_errors.pop(worker_id, None)
        self.startup_failed = False
        self.startup_error = None
        self.startup_exit_logged = False

        # Use existing queue index when restarting; otherwise assign by order
        if queue_index is not None:
            worker_index = queue_index
        else:
            worker_index = len(self.worker_info)

        result_queue = None
        if self.settings.use_queue_per_worker:
            result_queue = self.result_queues_by_worker[worker_index]
        else:
            result_queue = self.result_queues_by_worker[0]

        supports_worker_retirement = (
            self.settings.model_service == ModelServices.TRAINING.value
        )
        retirement_event = ProcessEvent() if supports_worker_retirement else None
        claim_lock = ProcessLock() if supports_worker_retirement else None

        p = Process(
            target=device_worker_dynamic_batch
            if self.settings.use_dynamic_batcher
            else device_worker,
            args=(
                worker_id,
                self.task_queue,
                result_queue,
                self.warmup_signals_queue,
                self.error_queue,
                result_queue.name
                if self.settings.queue_for_multiprocessing
                == QueueType.MemoryQueue.value
                else None,
                self.cancel_queue,
                retirement_event,
                claim_lock,
            ),
            name=f"DeviceWorker-{worker_id}",
        )
        p.start()

        self.worker_info[worker_id] = {
            "process": p,
            "start_time": time.time(),
            "restart_count": 0,
            "is_ready": False,
            "error_count": 0,
            "queue_index": worker_index,  # ✅ Track which queue this worker uses
            "retirement_event": retirement_event,
            "claim_lock": claim_lock,
        }

        self.logger.info(f"Started worker {worker_id} with PID {p.pid}")

    def _validate_training_worker_configuration(self) -> None:
        if self.settings.model_service != ModelServices.TRAINING.value:
            return
        if self.settings.use_dynamic_batcher or self.settings.max_batch_size != 1:
            raise ValueError(
                "Training workers require use_dynamic_batcher=False and "
                "max_batch_size=1 so force-deleting one job cannot terminate "
                "unrelated jobs"
            )

    def restart_worker(
        self, worker_id: str, expected_process: Process | None = None
    ) -> bool:
        """Restart a failed worker, ignoring stale health-monitor observations."""
        return self._perform_worker_replacement(
            worker_id,
            count_as_failure=True,
            expected_process=expected_process,
        )

    def replace_worker(
        self,
        worker_id: str,
        expected_pid: int | None = None,
        worker_assignment: Any = None,
    ) -> WorkerReplacementOutcome:
        """Intentionally replace the expected worker without recording a failure."""
        if worker_assignment is not None:
            validation_outcome = self._validate_worker_retirement(
                worker_id, expected_pid, worker_assignment
            )
            if validation_outcome is not None:
                return validation_outcome

        replaced = self._perform_worker_replacement(
            worker_id,
            count_as_failure=False,
            expected_pid=expected_pid,
        )
        if replaced:
            return WorkerReplacementOutcome.REPLACED

        self._clear_expected_worker_assignment(
            worker_assignment, (worker_id, expected_pid)
        )
        return WorkerReplacementOutcome.WORKER_MISMATCH

    def mark_worker_retiring(self, worker_id: str, expected_pid: int) -> bool:
        """Stop an expected worker from dequeuing more work."""
        with self._worker_retirement_lock:
            worker_info = self.worker_info.get(worker_id)
            if worker_info is None or worker_info["process"].pid != expected_pid:
                return False

            retirement_event = worker_info.get("retirement_event")
            if retirement_event is None:
                return False

            retirement_event.set()
            return True

    def _validate_worker_retirement(
        self,
        worker_id: str,
        expected_pid: int,
        worker_assignment: Any,
    ) -> WorkerReplacementOutcome | None:
        """Confirm behind the claim barrier that the job still owns the worker."""
        expected_identity = (worker_id, expected_pid)
        with self._worker_retirement_lock:
            worker_info = self.worker_info.get(worker_id)
            if worker_info is None or worker_info["process"].pid != expected_pid:
                self._clear_expected_worker_assignment(
                    worker_assignment, expected_identity
                )
                return WorkerReplacementOutcome.WORKER_MISMATCH
            if (
                worker_info.get("retirement_event") is None
                or worker_info.get("claim_lock") is None
            ):
                return WorkerReplacementOutcome.RETRY_REQUIRED
            retirement_event = worker_info["retirement_event"]
            claim_lock = worker_info["claim_lock"]

        acquired = claim_lock.acquire(timeout=WORKER_CLAIM_BARRIER_TIMEOUT_SECONDS)
        if not acquired:
            self.logger.warning(
                f"Timed out waiting for worker {worker_id} claim to finish; "
                "leaving it retired so force-delete can retry"
            )
            return WorkerReplacementOutcome.RETRY_REQUIRED

        try:
            with self._worker_retirement_lock:
                current_info = self.worker_info.get(worker_id)
                if current_info is not worker_info:
                    self._clear_expected_worker_assignment(
                        worker_assignment, expected_identity
                    )
                    return WorkerReplacementOutcome.WORKER_MISMATCH
                if worker_assignment.identity != expected_identity:
                    retirement_event.clear()
                    return WorkerReplacementOutcome.ASSIGNMENT_RELEASED
                return None
        except Exception:
            retirement_event.clear()
            raise
        finally:
            claim_lock.release()

    @staticmethod
    def _clear_expected_worker_assignment(
        worker_assignment: Any,
        expected_identity: tuple[str, int | None],
    ) -> None:
        if (
            worker_assignment is not None
            and worker_assignment.identity == expected_identity
        ):
            worker_assignment.identity = None

    def _perform_worker_replacement(
        self,
        worker_id: str,
        count_as_failure: bool,
        expected_process: Process | None = None,
        expected_pid: int | None = None,
    ) -> bool:
        """Serialize termination and replacement of a worker process."""
        with self._worker_replacement_lock:
            old_info = self.worker_info.get(worker_id, {})
            if not old_info:
                raise ValueError(f"Worker ID {worker_id} not found in worker info")
            if (
                expected_process is not None
                and old_info["process"] is not expected_process
            ):
                return False
            if expected_pid is not None and old_info["process"].pid != expected_pid:
                return False

            restart_count = old_info.get("restart_count", 0) + (
                1 if count_as_failure else 0
            )
            action = "Restarting" if count_as_failure else "Replacing"
            self.logger.warning(f"{action} worker {worker_id}")

            old_process = old_info["process"]
            old_pid = old_process.pid
            try:
                if old_process.is_alive():
                    old_process.terminate()
                    old_process.join(timeout=WORKER_TERMINATION_GRACE_PERIOD_SECONDS)
                if old_process.is_alive():
                    self.logger.warning(
                        f"Worker {worker_id} did not terminate; killing it"
                    )
                    old_process.kill()
                    old_process.join(timeout=WORKER_TERMINATION_GRACE_PERIOD_SECONDS)
                if old_process.is_alive():
                    raise RuntimeError(f"Worker {worker_id} could not be stopped")
            except Exception as e:
                self.logger.error(f"Error cleaning up old worker {worker_id}: {e}")
                raise

            mark_worker_dead(old_pid)

            self._start_worker(worker_id, queue_index=old_info.get("queue_index"))
            self.worker_info[worker_id]["restart_count"] = restart_count
            self.worker_info[worker_id]["error_count"] = (
                max(old_info.get("error_count", 1) - 1, 0) if count_as_failure else 0
            )
            return True

    async def result_listener(self):
        """✅ Read from ALL worker queues in parallel using batch reads"""
        while self.listener_running:
            try:
                result_found = False

                for worker_index, result_queue in self.result_queues_by_worker.items():
                    try:
                        # Batch read - get up to 100 results at once
                        results = result_queue.get_many(
                            max_messages_to_get=1000, block=False, timeout=0.001
                        )

                        if not results:
                            continue

                        result_found = True
                        # Process all results in batch
                        for result in results:
                            if result is None:
                                continue

                            worker_id, result_key, input_data = result

                            if result_key is None:
                                self.listener_running = False
                                break

                            queue_obj = self.result_queues.get(result_key)

                            if queue_obj:
                                await queue_obj.put(input_data)
                            elif result_key in CANARY_TASK_IDS:
                                # Expected: the canary monitor pops its result
                                # queue the moment a probe times out, so a late
                                # health_check() result (shallow OR deep) arrives
                                # after the queue is gone. Already counted as a
                                # miss — debug only.
                                self.logger.debug(
                                    f"Late canary result for {result_key} after "
                                    f"probe timeout; already counted as a miss"
                                )
                            else:
                                current_queues = list(self.result_queues.keys())
                                self.logger.warning(
                                    f"No result queue found for task {result_key}. "
                                    f"Current queues: {current_queues}"
                                )

                    except Exception:
                        pass  # Queue empty, continue to next

                # Only sleep if no results found
                if not result_found:
                    await asyncio.sleep(0.001)

            except Exception as e:
                self.logger.error(f"Error in result_listener: {e}")

        self.logger.info("Result listener stopped")

    async def error_listener(self):
        while self.listener_running:
            try:
                worker_id, result_key, error = await asyncio.to_thread(
                    self.error_queue.get
                )

                if result_key is None:
                    self.listener_running = False
                    break

                if self.is_multihost and result_key == -1:
                    # Worker init failed; the other ranks wait for it forever.
                    self._exit_multihost_job(
                        f"worker {worker_id} failed to start: {error}"
                    )

                self.worker_info[worker_id]["error_count"] += 1

                self.logger.warning(
                    f"Worker {worker_id} error count is : {self.worker_info[worker_id]['error_count']}"
                )

                self.logger.error(f"Error in worker {result_key}: {error}")

                if result_key == -1:
                    self._record_init_failure(worker_id, error)

                # ``device_worker`` pushes ``(worker_id, -1, error)`` when init
                # itself fails (see device_workers/device_worker.py). The int
                # sentinel has no task_id to route to — coerce to str so the
                # `_chunk_` membership check below doesn't crash with
                # ``argument of type 'int' is not iterable`` and silently take
                # the listener down.
                if not isinstance(result_key, str):
                    result_key = str(result_key)

                task_id = (
                    result_key.split("_chunk_")[0]
                    if "_chunk_" in result_key
                    else result_key
                )

                queue = self.result_queues.get(task_id)

                if queue:
                    await queue.put(Exception(error))

            except Exception as e:
                self.logger.error(f"Error in error_listener: {e}")

        self.logger.info("Error listener stopped")

    async def device_warmup_listener(self):
        while self.device_warmup_listener_running:
            try:
                device_id = await asyncio.to_thread(self.warmup_signals_queue.get)
                if device_id is None:  # Shutdown signal
                    break

                self.logger.info(f"Worker {device_id} reported ready")

                # Thread-safe device tracking
                self.worker_info[device_id]["is_ready"] = True
                self.worker_info[device_id]["ready_time"] = time.time()

                # Set ready as soon as first device is available
                if not self.is_ready:
                    self.is_ready = True
                    self.ever_ready = True
                    self.first_ready_time = time.time()
                    self.logger.info(
                        f"First worker ({device_id}) reported ready; "
                        "starting worker health monitor and flipping /health to 200"
                    )
                    self.monitor_task_ref = asyncio.create_task(
                        self.worker_health_monitor()
                    )
                    self._start_canary_monitor()

                all_devices_ready = all(
                    info["is_ready"] for info in self.worker_info.values()
                )
                if all_devices_ready:
                    self.logger.info(
                        "All workers ready (model readiness gated by per-runner warmup)"
                    )

                consecutive_errors = 0  # Reset on success

            except Exception as e:
                self.logger.error(
                    f"Error in device_warmup_listener (#{consecutive_errors}): {e}\n"
                )

        self.logger.info("Device warmup listener is done")

    @log_execution_time("Scheduler - stopping workers")
    def stop_workers(self):
        """Stop workers and close all queues"""
        self.logger.info("Stopping workers")

        try:
            self.monitor_running = False
            if self.monitor_task_ref:
                self.monitor_task_ref.cancel()

            if self.canary_monitor:
                self.canary_monitor.stop()
                self.canary_monitor = None

            self.is_ready = False

            for _ in self.worker_info:
                try:
                    self.task_queue.put(SHUTDOWN_SIGNAL, timeout=2.0)
                except Exception:
                    self.logger.warning("Timeout sending shutdown signal to worker")

            for i, worker_element in self.worker_info.items():
                worker = worker_element["process"]
                worker_pid = worker.pid
                if worker.is_alive():
                    worker.join(timeout=10.0)
                    if worker.is_alive():
                        self.logger.warning(f"Worker {i} did not shutdown gracefully")
                        worker.terminate()
                        worker.join(timeout=2.0)
                        if worker.is_alive():
                            worker.kill()
                mark_worker_dead(worker_pid)

            self.worker_info = {}

            self.logger.info("All workers stopped successfully")

            self.listener_running = False
            self.device_warmup_listener_running = False

            try:
                # Send shutdown signals to all worker queues
                for result_queue in self.result_queues_by_worker.values():
                    result_queue.put((None, None, None), timeout=1.0)

                self.error_queue.put((None, None, None), timeout=1.0)
                self.warmup_signals_queue.put(None, timeout=1.0)
                # Wake the worker's cancel_listener so it can exit cleanly.
                self.cancel_queue.put(None, timeout=1.0)
            except Exception:
                self.logger.warning("Timeout sending shutdown signals to listeners")

            # Close all worker queues
            self._close_queues(
                [
                    self.task_queue,
                    self.warmup_signals_queue,
                    self.error_queue,
                    self.cancel_queue,
                ]
                + list(self.result_queues_by_worker.values())
            )

            self.logger.info("Queues closed successfully")
            self.result_queues.clear()
            self.logger.info("Workers stopped")

        except Exception as e:
            self.logger.error(f"Error during worker shutdown: {e}", exc_info=True)

    def _close_queues(self, queues: list[Queue]):
        queues_closed = 0
        for idx, queue in enumerate(queues):
            try:
                queue.close()
                queue.join_thread()
                queues_closed += 1
            except Exception as e:
                self.logger.error(f"Error closing queue #{idx}: {e}")

        self.logger.info(f"Queues ({queues_closed}) closed successfully")

    def _calculate_worker_count(self) -> int:
        try:
            self.logger.info(
                f"_calculate_worker_count: raw device_ids={self.settings.device_ids!r}"
            )
            device_ids_cleaned = self.settings.device_ids.replace(" ", "").split("),(")
            worker_count = len(device_ids_cleaned)
            self.workers_to_open = device_ids_cleaned
            self.logger.info(
                f"_calculate_worker_count: split into {worker_count} workers, "
                f"workers_to_open={device_ids_cleaned}"
            )
            if worker_count < 1:
                self.logger.error("Worker count is 0")
                raise ValueError("Worker count must be at least 1")
            return worker_count
        except Exception as e:
            self.logger.error(f"Error getting workers count: {e}")
            raise HTTPException(status_code=500, detail="Workers cannot be initialized")

    def _get_max_queue_size(self) -> int:
        try:
            max_queue_size = self.settings.max_queue_size
            if max_queue_size < 1:
                self.logger.error("Max queue size is 0")
                raise ValueError("Max queue size must be at least 1")
            return max_queue_size
        except Exception as e:
            self.logger.error(f"Error getting max queue size: {e}")
            raise HTTPException(
                status_code=500, detail="Max queue size not provided in settings"
            )

    def _start_canary_monitor(self) -> None:
        """Instantiate and start the model-agnostic canary monitor."""
        if not self.settings.canary_enabled:
            return
        if self.canary_monitor is not None:
            return
        try:
            from health_monitoring.canary_monitor import CanaryMonitor

            self.canary_monitor = CanaryMonitor(self)
            self.canary_monitor.start()
        except Exception as e:
            self.logger.error(f"Failed to start canary monitor: {e}")
            self.canary_monitor = None

    async def worker_health_monitor(self):
        """Monitor worker health and restart dead workers"""
        while self.monitor_running and self.is_ready:
            try:
                workers_to_restart = {}

                for worker_id, info in self.worker_info.items():
                    try:
                        process = info["process"]
                        if not process.is_alive():
                            workers_to_restart[worker_id] = process
                    except Exception as e:
                        self.logger.error(
                            f"Error checking worker {worker_id} health: {e}"
                        )
                        workers_to_restart[worker_id] = info["process"]

                # check for any workers that have too many errors. Not in
                # multi-host mode: request errors (e.g. an invalid aspect
                # ratio) count too, and there a restart means ending the job.
                for worker_id, info in self.worker_info.items():
                    if (
                        not self.is_multihost
                        and info.get("error_count", 0)
                        > self.settings.max_worker_restart_count
                    ):
                        workers_to_restart.setdefault(worker_id, info["process"])
                        self.logger.error(
                            f"Worker {worker_id} has too many errors ({info['error_count']}), restarting"
                        )

                self.logger.info(
                    f"Worker health check: {len(workers_to_restart)} "
                    "workers need restart"
                )

                if self.is_multihost and workers_to_restart:
                    self._exit_multihost_job(
                        f"worker(s) {list(workers_to_restart)} died"
                    )

                # Restart dead workers (one failure must not block restarting others)
                for worker_id, expected_process in workers_to_restart.items():
                    worker_info = self.worker_info[worker_id]
                    restart_count = worker_info.get("restart_count", 0)
                    retirement_event = worker_info.get("retirement_event")
                    is_retiring = (
                        retirement_event is not None and retirement_event.is_set()
                    )

                    if is_retiring:
                        try:
                            await asyncio.to_thread(
                                self.replace_worker,
                                worker_id,
                                expected_pid=expected_process.pid,
                            )
                        except Exception as e:
                            self.logger.error(
                                f"Failed to replace retired worker {worker_id}: {e}"
                            )
                            worker_info["is_ready"] = False
                        continue

                    if restart_count < self.settings.max_worker_restart_count:
                        try:
                            await asyncio.to_thread(
                                self.restart_worker,
                                worker_id,
                                expected_process=expected_process,
                            )
                        except Exception as e:
                            self.logger.error(
                                f"Failed to restart worker {worker_id}: {e}"
                            )
                            # Bump restart_count so we don't infinite-loop on this worker
                            self.worker_info[worker_id]["restart_count"] = (
                                self.worker_info[worker_id].get("restart_count", 0) + 1
                            )
                            # set worker not ready
                            self.worker_info[worker_id]["is_ready"] = False
                    else:
                        self.logger.error(
                            f"Worker {worker_id} has died too many times ({restart_count}), restart did not help"
                        )
                        if self.settings.allow_deep_reset:
                            self.logger.info("Trying deep restart of all workers")
                            await self.deep_restart_workers()

                await asyncio.sleep(self.settings.worker_check_sleep_timeout)

            except Exception as e:
                self.logger.error(f"Error in worker_health_monitor: {e}\n")
                await asyncio.sleep(1.0)

        self.logger.info("Worker health monitor stopped")

    def _exit_multihost_job(self, reason: str) -> None:
        """Stop this rank with a non-zero code so tt-run stops every rank.

        The job is then relaunched cleanly; the ranks can't be re-synchronised
        in place.
        """
        self.logger.error(f"Multi-host job cannot continue: {reason}. Exiting.")
        for info in self.worker_info.values():
            try:
                process = info["process"]
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5.0)
            except Exception as e:
                self.logger.error(f"Failed to kill worker during exit: {e}")
        os._exit(1)

    async def deep_restart_workers(self):
        """Restart all workers"""
        self.logger.info("Deep restarting all workers")

        # Stop current workers
        self.stop_workers()

        # try to reset the device
        exit_code = os.system(self.settings.reset_device_command)

        # Clear worker info
        self.worker_info.clear()

        self.logger.info(f"Reset command executed with exit code: {exit_code}")

        # Wait for a short period to ensure all processes are cleaned up
        await asyncio.sleep(self.settings.reset_device_sleep_time)

        self.logger.info("Restarting queues after reset")

        self._setup_initial_variables()
        # _setup_initial_variables() clears workers_to_open; recompute it (as __init__
        # does) so there are actually workers to (re)start after the reset.
        self.worker_count = self._calculate_worker_count()
        self._start_queues()

        self.logger.info("Starting new workers after reset")

        # Start new workers (start_workers is a coroutine; must be awaited or the
        # new workers are never actually spawned -> model stays not-ready forever).
        await self.start_workers()

        self.logger.info("All workers restarted successfully")

    def get_worker_info(self) -> dict:
        """Get serializable worker information for monitoring"""
        serializable_worker_info = {}
        for worker_id, info in self.worker_info.items():
            serializable_worker_info[worker_id] = {
                "pid": info["process"].pid if info["process"].is_alive() else None,
                "is_alive": info["process"].is_alive(),
                "start_time": info["start_time"],
                "is_ready": info["is_ready"],
                "restart_count": info["restart_count"],
                "error_count": info["error_count"],
                "ready_time": info["ready_time"] if "ready_time" in info else None,
            }
        return serializable_worker_info
