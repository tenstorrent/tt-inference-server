# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import os
import queue
import threading
from multiprocessing import Queue
from typing import Any

from config.constants import SHUTDOWN_SIGNAL, CanaryProbeRequest
from config.settings import settings
from device_workers.encode_stage import EncodeStage
from device_workers.worker_utils import (
    dequeue_and_claim_requests,
    initialize_device_worker,
    release_job_from_worker,
)
from utils.logger import TTLogger


def _run_canary_probe(
    device_runner: Any,
    probe: CanaryProbeRequest,
    worker_id: str,
    result_queue: Any,
    logger: Any,
) -> None:
    """Dispatch a canary health-check off-thread and echo the result on its task_id.

    ``health_check`` blocks until the pipeline acks or the probe budget expires
    (``canary_probe_timeout_seconds``, or the much larger deep-probe budget).
    Running it inline would stall the worker for that whole budget, delaying a
    real request that lands mid-probe. The monitor keeps at most one probe per tier in flight, so this spawns at
    most one thread per probe.

    A raised ``health_check`` is converted to a ``False`` result (not an
    ``error_queue`` entry) so a probe miss does not inflate the worker's
    error_count / restart accounting.
    """

    def _probe() -> None:
        try:
            is_alive = bool(device_runner.health_check(deep=probe.deep))
        except Exception as e:
            logger.warning(f"Worker {worker_id} canary health_check raised: {e}")
            is_alive = False
        result_queue.put((worker_id, probe._task_id, is_alive))

    threading.Thread(
        target=_probe,
        name=f"canary-probe-{probe._task_id}",
        daemon=True,
    ).start()


def _shutdown_worker(
    device_runner: Any, loop: Any, encode_stage: Any, worker_id: str, logger: Any
) -> None:
    """Finish pending encodes, close the device, close the event loop.

    ``close_device`` matters on a multi-host mesh: it is how rank 0 tells the
    other ranks to exit.
    """
    if encode_stage is not None:
        encode_stage.close()
    try:
        device_runner.close_device()
    except Exception as e:
        logger.warning(f"Worker {worker_id} close_device failed: {e}")
    loop.close()


# How long an exiting slots worker may spend flushing its queues.
EXIT_FLUSH_SECONDS = 10.0


def _take_all_slots(free: queue.Queue, slots: int) -> None:
    """Wait until every slot is free and hold them."""
    for _ in range(slots):
        free.get()


def _give_back_slots(free: queue.Queue, slots: int) -> None:
    for slot in range(slots):
        free.put(slot)


def _serve_slots(
    device_runner: Any,
    slots: int,
    worker_id: str,
    task_queue,
    result_queue,
    error_queue: Queue,
    encode_stage: Any,
    loop: Any,
    logger: Any,
    retirement_event=None,
    claim_lock=None,
) -> None:
    """A runner that holds ``slots`` requests at once (its device groups and
    their queues), each on its own thread. A request is dequeued only while a
    slot is free, so the rest stay in the shared queue for the other workers.

    A request error (``ValueError``) fails only its job. Any other error, or a
    request still running after ``flux3_dp_slot_deadline_seconds`` (a hung
    group), fails every job this worker holds and exits the process, so the
    scheduler restarts it. A runner that reports ``degraded`` (it lost device
    groups) dequeues no more, finishes what it holds, then exits the same way.
    """
    free = queue.Queue()
    _give_back_slots(free, slots)
    in_flight = {}
    in_flight_lock = threading.Lock()
    # Held while the loop dequeues and registers a request, so an exit sees it.
    dequeue_lock = threading.Lock()
    exiting = threading.Event()
    # Set before an exit waits for dequeue_lock: the loop stops taking it, so a
    # loop polling an empty queue cannot keep the exit waiting (Lock is unfair).
    exit_requested = threading.Event()
    exit_lock = threading.Lock()

    def flush(q: Any) -> None:
        # os._exit skips a queue's feeder thread: push what it buffers first
        if hasattr(q, "join_thread"):
            q.close()
            q.join_thread()

    def exit_worker(reason: str) -> None:
        exit_requested.set()
        exit_lock.acquire()  # the first caller exits; any other waits for it
        # The flush is best effort: a stalled reader must not keep a dead
        # worker alive, since only a dead process gets restarted.
        cap = threading.Timer(EXIT_FLUSH_SECONDS, os._exit, (1,))
        cap.daemon = True
        cap.start()
        # together: from here a slot leaves its request's report to this exit
        with dequeue_lock, in_flight_lock:
            exiting.set()
            held = list(in_flight.values())
        logger.error(f"Worker {worker_id} exiting: {reason}")
        try:
            # processes the runner started outlive os._exit (a hung one keeps
            # its devices): end them first
            kill = getattr(device_runner, "kill", None)
            if callable(kill):
                try:
                    kill()
                except Exception as e:
                    logger.error(f"Worker {worker_id} kill failed: {e}")
            for request in held:
                error_queue.put(
                    (worker_id, request._task_id, f"Worker {worker_id}: {reason}")
                )
            if encode_stage is not None:
                encode_stage.close()
            flush(result_queue)
            flush(error_queue)
        finally:
            os._exit(1)

    def deadline_timer(what: str) -> threading.Timer:
        timer = threading.Timer(
            settings.flux3_dp_slot_deadline_seconds,
            exit_worker,
            args=(f"{what} passed its deadline",),
        )
        timer.daemon = True
        timer.start()
        return timer

    def serve(slot: int, request: Any) -> None:
        deadline = deadline_timer(f"slot {slot} task {request._task_id}")
        try:
            responses = device_runner.run([request], slot=slot)
            if not responses:
                error_queue.put((worker_id, request._task_id, "No responses generated"))
            elif encode_stage is not None:
                encode_stage.submit(request._task_id, responses[0])
            else:
                result_queue.put((worker_id, request._task_id, responses[0]))
        except ValueError as e:
            # an exiting worker reports every request it held itself
            with in_flight_lock:
                report = not exiting.is_set()
                if report:
                    in_flight.pop(slot, None)
            if report:
                error_queue.put(
                    (
                        worker_id,
                        request._task_id,
                        f"Worker {worker_id} execution error: {e}",
                    )
                )
        except Exception as e:
            exit_worker(f"slot {slot} task {request._task_id} failed: {e}")
        finally:
            deadline.cancel()
            with in_flight_lock:
                in_flight.pop(slot, None)
            release_job_from_worker(request, claim_lock)
            free.put(slot)

    while True:
        slot = free.get()
        if getattr(device_runner, "degraded", False) is True:
            # lost device groups: finish what the others hold, then exit so
            # the scheduler restarts the worker with all of them
            free.put(slot)
            logger.error(f"Worker {worker_id} degraded: draining before a restart")
            _take_all_slots(free, slots)
            exit_worker("degraded: drained, restarting with every device group")
        if exit_requested.is_set():
            exit_lock.acquire()  # dequeue no more: the exit ends the process
        with dequeue_lock:
            stopping = exiting.is_set()
            requests = (
                []
                if stopping
                else dequeue_and_claim_requests(
                    task_queue,
                    worker_id,
                    1,
                    block=True,
                    timeout=0.2,
                    retirement_event=retirement_event,
                    claim_lock=claim_lock,
                )
            )
            request = requests[0] if requests else None
            serving = request is not None and request != SHUTDOWN_SIGNAL
            serving = serving and not isinstance(request, CanaryProbeRequest)
            if serving:
                with in_flight_lock:
                    in_flight[slot] = request
        if stopping:
            exit_lock.acquire()  # dequeue no more: the exit ends the process
        if requests is None:
            free.put(slot)
            _take_all_slots(free, slots)
            logger.info(f"Worker {worker_id} retiring before dequeuing more work")
            loop.close()
            return
        if request is None:
            free.put(slot)
            continue

        if request == SHUTDOWN_SIGNAL:
            free.put(slot)
            _take_all_slots(free, slots)
            logger.info(f"Worker {worker_id} shutting down")
            _shutdown_worker(device_runner, loop, encode_stage, worker_id, logger)
            return

        if isinstance(request, CanaryProbeRequest):
            free.put(slot)
            # A shallow probe only proves this loop runs. A deep one asks the
            # runner, which checks its groups without taking a slot (a render
            # would wait behind every request the groups hold).
            deadline = None
            if request.deep:
                deadline = deadline_timer(f"deep probe {request._task_id}")
            try:
                is_alive = bool(device_runner.health_check(deep=request.deep))
            except Exception as e:
                logger.warning(f"Worker {worker_id} canary health_check raised: {e}")
                is_alive = False
            if deadline is not None:
                deadline.cancel()
            result_queue.put((worker_id, request._task_id, is_alive))
            continue

        logger.info(
            f"Worker {worker_id} slot {slot} processing task {request._task_id}"
        )
        threading.Thread(
            target=serve,
            args=(slot, request),
            name=f"slot-{slot}-{request._task_id}",
            daemon=True,
        ).start()


def device_worker(
    worker_id: str,
    task_queue,
    result_queue,
    warmup_signals_queue: Queue,
    error_queue: Queue,
    result_queue_name: None | str = None,
    cancel_queue: Queue = None,  # accepted for signature parity with dynamic-batch worker; unused here (legacy batched-sync path has no async tasks to cancel mid-flight).
    retirement_event=None,
    claim_lock=None,
):
    logger = TTLogger()

    try:
        device_runner, loop = initialize_device_worker(worker_id, logger)
        if not device_runner:
            return
    except Exception as e:
        error_queue.put((worker_id, -1, str(e)))
        return

    logger.info(f"Worker {worker_id} started with device runner: {device_runner}")
    encode_stage = EncodeStage.for_runner(
        device_runner, settings, worker_id, result_queue, error_queue
    )
    # Signal that this worker is ready after warmup
    try:
        if warmup_signals_queue is not None and not getattr(
            warmup_signals_queue, "_closed", True
        ):
            warmup_signals_queue.put(worker_id, timeout=2.0)
        else:
            logger.warning(
                f"Worker {worker_id} warmup_signals_queue is closed or invalid"
            )
    except Exception as e:
        logger.warning(f"Worker {worker_id} failed to signal warmup completion: {e}")

    # an int check, so runners without the attribute (and test Mocks) keep this loop
    slots = getattr(device_runner, "slots", 1)
    if isinstance(slots, int) and slots > 1:
        _serve_slots(
            device_runner,
            slots,
            worker_id,
            task_queue,
            result_queue,
            error_queue,
            encode_stage,
            loop,
            logger,
            retirement_event,
            claim_lock,
        )
        return

    # Main processing loop
    while True:
        requests = dequeue_and_claim_requests(
            task_queue,
            worker_id,
            settings.max_batch_size,
            block=True,
            timeout=0.2,  # 200ms timeout - the batch queue will handle optimal batching
            retirement_event=retirement_event,
            claim_lock=claim_lock,
        )
        if requests is None:
            logger.info(f"Worker {worker_id} retiring before dequeuing more work")
            loop.close()
            break
        if not requests:
            continue

        # Check for shutdown sentinel
        if requests[0] == SHUTDOWN_SIGNAL:
            logger.info(f"Worker {worker_id} shutting down")
            _shutdown_worker(device_runner, loop, encode_stage, worker_id, logger)
            break

        # Canary-monitor probe: the monitor only submits a probe when idle, so
        # it normally arrives as its own singleton batch.
        if isinstance(requests[0], CanaryProbeRequest):
            _run_canary_probe(
                device_runner, requests[0], worker_id, result_queue, logger
            )
            continue

        logger.info(f"Worker {worker_id} processing tasks: {requests.__len__()}")
        responses = None

        successful = False
        timer_ran_out = False

        def timeout_handler():
            nonlocal successful, timer_ran_out
            if not successful:
                logger.error(
                    f"Worker {worker_id} timed out after {settings.request_processing_timeout_seconds}s"
                )
                logger.info(
                    f"Still waiting for worker to complete, we're not stopping worker {worker_id}"
                )
                timer_ran_out = True

        timeout_timer = threading.Timer(
            settings.request_processing_timeout_seconds, lambda: timeout_handler()
        )
        timeout_timer.start()

        try:
            has_streaming_request = any(
                (hasattr(req, "stream") and req.stream) for req in requests
            )

            if has_streaming_request:
                # Handle streaming requests (one at a time for now)
                for request in requests:
                    if hasattr(request, "stream") and request.stream:
                        logger.info(
                            f"Worker {worker_id} processing streaming request for task {request._task_id}"
                        )

                        async def handle_streaming(request):
                            result_generator = await device_runner._run_async([request])

                            chunk_key = request._task_id
                            async for chunk in result_generator:
                                result_queue.put((worker_id, chunk_key, chunk))

                            logger.info(
                                f"Worker {worker_id} finished streaming chunks for task {request._task_id}"
                            )

                        loop.run_until_complete(handle_streaming(request))
                    else:
                        response = device_runner.run([request])
                        result_queue.put(
                            (
                                worker_id,
                                request._task_id,
                                response[0] if response else None,
                            )
                        )
            else:
                responses = device_runner.run(requests)

                if responses is None or len(responses) == 0:
                    for request in requests:
                        error_queue.put(
                            (
                                worker_id,
                                request._task_id,
                                "No responses generated",
                            )
                        )
                    continue

                if encode_stage is not None:
                    # Encoded off-thread; the device moves on to the next request.
                    for i, request in enumerate(requests):
                        encode_stage.submit(request._task_id, responses[i])
                else:
                    results = [
                        (worker_id, request._task_id, responses[i])
                        for i, request in enumerate(requests)
                    ]
                    result_queue.put_many(results, False)

            successful = True
            timeout_timer.cancel()

        except Exception as e:
            timeout_timer.cancel()
            error_msg = f"Worker {worker_id} execution error: {str(e)}"
            logger.error(error_msg)
            for request in requests:
                error_queue.put((worker_id, request._task_id, error_msg))
            continue
        finally:
            for request in requests:
                release_job_from_worker(request, claim_lock)

        logger.debug(
            f"Worker {worker_id} finished processing tasks: {requests.__len__()}"
        )

        # Process result only if timer didn't run out
        # Prevents memory leaks
        if timer_ran_out:
            # TODO need to write to error log
            for request in requests:
                logger.warning(
                    f"Worker {worker_id} task {request._task_id} ran out of time, skipping result processing"
                )
                error_queue.put(
                    (
                        worker_id,
                        request._task_id,
                        f"Worker {worker_id} task {request._task_id} ran out of time, skipping result processing",
                    )
                )
            continue
