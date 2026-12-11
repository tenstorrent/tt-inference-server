# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import asyncio
import sys
import threading
from multiprocessing import Process, Queue
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

# Mock external dependencies
sys.modules["ttnn"] = Mock()
# Note: tt_model_runners mocking is handled in conftest.py

# Mock settings
mock_settings = Mock()
mock_settings.device_ids = "(0),(1)"
mock_settings.max_queue_size = 10
mock_settings.max_batch_size = 1
mock_settings.use_queue_per_worker = True
mock_settings.use_dynamic_batcher = True
mock_settings.queue_for_multiprocessing = "MemoryQueue"
mock_settings.canary_enabled = False
mock_settings.new_device_delay_seconds = 0.1
mock_settings.max_worker_restart_count = 3
mock_settings.allow_deep_reset = False
mock_settings.worker_check_sleep_timeout = 0.5
mock_settings.reset_device_command = "echo 'reset'"
mock_settings.reset_device_sleep_time = 0.1
sys.modules["config.settings"] = Mock()
sys.modules["config.settings"].get_settings = Mock(return_value=mock_settings)
sys.modules["config.settings"].Settings = Mock()

# Mock decorators and logger
sys.modules["utils.decorators"] = Mock()
sys.modules["utils.decorators"].log_execution_time = lambda *args, **kwargs: (
    lambda func: func
)
mock_logger = Mock()
sys.modules["utils.logger"] = Mock()
sys.modules["utils.logger"].TTLogger = Mock(return_value=mock_logger)

# Import module under test after mocking dependencies
from domain.worker_replacement import WorkerReplacementOutcome
from model_services.scheduler import STARTUP_ERROR_MAX_CHARS, Scheduler


def create_mock_queue():
    """Helper to create a mock queue with common methods"""
    queue = Mock(spec=Queue)
    queue.put = Mock()
    queue.get = Mock()
    queue.full = Mock(return_value=False)
    queue.close = Mock()
    queue.join_thread = Mock()
    queue.name = "mock_result_queue"
    return queue


def create_mock_lock():
    """Helper to create a mock lock with context manager support"""
    lock = MagicMock()
    lock.__enter__ = MagicMock(return_value=lock)
    lock.__exit__ = MagicMock(return_value=None)
    return lock


class TestScheduler:
    """Test cases for the Scheduler class"""

    @pytest.fixture
    def mock_queues(self):
        """Create mock queues for testing"""
        return (
            create_mock_queue(),  # task_queue
            create_mock_queue(),  # result_queue
            create_mock_queue(),  # warmup_signals_queue
            create_mock_queue(),  # error_queue
        )

    @pytest.fixture
    def mock_process(self):
        """Create a mock process for testing"""
        process = Mock(spec=Process)
        process.join = Mock()
        process.is_alive = Mock(return_value=False)
        process.terminate = Mock()
        process.kill = Mock()
        return process

    @pytest.fixture
    def mock_locks(self):
        """Create mock locks for testing"""
        return create_mock_lock(), create_mock_lock()

    @pytest.fixture
    def mock_future(self):
        """Create a mock asyncio future"""
        future = AsyncMock()
        future.set_result = Mock()
        future.set_exception = Mock()
        future.cancelled = Mock(return_value=False)
        future.done = Mock(return_value=False)
        future.cancel = Mock()
        return future

    @pytest.fixture
    def scheduler(self, mock_queues, mock_locks):
        """Create a scheduler instance with mocked components"""
        warmup_signals_queue, task_queue, result_queue, error_queue = mock_queues
        mock_logger.reset_mock()

        with patch("multiprocessing.Queue") as mock_queue_constructor, patch(
            "threading.Lock"
        ) as mock_lock_constructor, patch(
            "model_services.scheduler.TTLogger", return_value=mock_logger
        ):
            mock_queue_constructor.side_effect = [
                warmup_signals_queue,
                task_queue,
                result_queue,
                error_queue,
            ]

            lock_sequence = list(mock_locks)
            mock_lock_constructor.side_effect = lambda: (
                lock_sequence.pop(0) if lock_sequence else create_mock_lock()
            )

            return Scheduler()

    def test_initialization(self, scheduler):
        """Test scheduler initialization"""
        # Verify initial state
        assert not scheduler.is_ready
        # assert scheduler.worker_count == 2  # From the mock_settings.device_ids
        assert scheduler.task_queue is not None
        assert scheduler.result_queues_by_worker is not None
        assert scheduler.warmup_signals_queue is not None
        assert scheduler.error_queue is not None
        # assert len(scheduler.workers_to_open) == 2  # Based on device_ids "(0),(1)"
        assert scheduler.worker_info == {}
        assert scheduler.listener_running
        assert scheduler.device_warmup_listener_running
        assert scheduler.monitor_running
        assert scheduler.result_queues == {}

        assert scheduler.logger is not None

    def test_start_queues_uses_max_queue_size(self):
        """task_queue capacity must come from settings.max_queue_size."""
        with patch(
            "model_services.scheduler.get_settings", return_value=mock_settings
        ), patch("model_services.scheduler.get_task_queue") as mockGetTaskQueue, patch(
            "model_services.scheduler.get_queue"
        ), patch("model_services.scheduler.Queue"), patch(
            "model_services.scheduler.TTLogger", return_value=mock_logger
        ):
            mockGetTaskQueue.return_value = create_mock_queue()
            Scheduler()

        mockGetTaskQueue.assert_called_once()
        assert mockGetTaskQueue.call_args.kwargs["size"] == mock_settings.max_queue_size

    def test_check_is_model_ready_when_not_ready(self, scheduler):
        """Test check_is_model_ready when model is not ready"""
        scheduler.is_ready = False

        with pytest.raises(Exception) as exc_info:
            scheduler.check_is_model_ready()

        assert "405" in str(exc_info.value) or "Model is not ready" in str(
            exc_info.value
        )

    def test_process_request_queue_full(self, scheduler):
        """Test process_request when queue is full"""
        # Setup
        scheduler.is_ready = True
        scheduler.worker_info = {"worker_0": {"is_ready": True}}
        mock_request = Mock()

        # Patch the task_queue.full method
        with patch.object(scheduler.task_queue, "full", return_value=True):
            # Execute and verify
            with pytest.raises(Exception) as exc_info:
                scheduler.process_request(mock_request)

            assert "429" in str(exc_info.value) or "Task queue is full" in str(
                exc_info.value
            )

    def test_process_request_queue_put_timeout(self, scheduler):
        """Test process_request when queue.put times out"""
        # Setup
        scheduler.is_ready = True
        scheduler.worker_info = {"worker_0": {"is_ready": True}}
        mock_request = Mock()

        # Patch the task_queue.put method to raise an exception
        with patch.object(
            scheduler.task_queue, "put", side_effect=Exception("Timeout")
        ):
            # Execute and verify
            with pytest.raises(Exception) as exc_info:
                scheduler.process_request(mock_request)

            assert "429" in str(exc_info.value) or "Unable to queue request" in str(
                exc_info.value
            )

    def test_process_request_not_ready(self, scheduler):
        """Test process_request when model is not ready"""
        # Setup
        scheduler.is_ready = False
        mock_request = Mock()

        # Execute and verify
        with pytest.raises(Exception) as exc_info:
            scheduler.process_request(mock_request)

        assert "405" in str(exc_info.value) or "Model is not ready" in str(
            exc_info.value
        )

    def test_process_request_no_ready_workers(self, scheduler):
        """Test process_request when no workers are ready"""
        # Setup
        scheduler.is_ready = True
        scheduler.worker_info = {"worker_0": {"is_ready": False}}
        mock_request = Mock()

        # Execute and verify
        with pytest.raises(Exception) as exc_info:
            scheduler.process_request(mock_request)

        assert "503" in str(exc_info.value) or "No workers available" in str(
            exc_info.value
        )

    @patch("model_services.scheduler.Process")
    def test_start_worker_with_queue_index_uses_given_index(
        self, mock_process_cls, scheduler, mock_process
    ):
        """Test _start_worker with queue_index uses that index (restart path, lines 159-160)"""
        mock_process_cls.return_value = mock_process
        scheduler.result_queues_by_worker = {
            0: create_mock_queue(),
            1: create_mock_queue(),
        }
        scheduler.worker_info = {}

        scheduler._start_worker(worker_id="0", queue_index=1)

        assert scheduler.worker_info["0"]["queue_index"] == 1
        mock_process_cls.assert_called_once()

    @patch("model_services.scheduler.Process")
    def test_start_worker_without_queue_index_uses_len_worker_info(
        self, mock_process_cls, scheduler, mock_process
    ):
        """Test _start_worker without queue_index uses len(worker_info) (first start, line 162)"""
        mock_process_cls.return_value = mock_process
        scheduler.result_queues_by_worker = {
            0: create_mock_queue(),
            1: create_mock_queue(),
        }
        scheduler.worker_info = {}

        scheduler._start_worker(worker_id="0")

        assert scheduler.worker_info["0"]["queue_index"] == 0
        mock_process_cls.assert_called_once()

    @patch("model_services.scheduler.Process")
    def test_start_worker_uses_device_worker_for_non_dynamic(
        self, mock_process_cls, scheduler, mock_process
    ):
        """Test _start_worker routes to device_worker when not dynamic batcher."""
        from device_workers.device_worker import device_worker

        mock_process_cls.return_value = mock_process
        scheduler.result_queues_by_worker = {0: create_mock_queue()}
        scheduler.worker_info = {}
        scheduler.settings.model_runner = "mock"
        scheduler.settings.use_dynamic_batcher = False

        scheduler._start_worker(worker_id="0")

        call_args = mock_process_cls.call_args
        assert call_args.kwargs["target"] == device_worker

    @patch("model_services.scheduler.ProcessLock")
    @patch("model_services.scheduler.ProcessEvent")
    @patch("model_services.scheduler.Process")
    def test_training_worker_gets_retirement_primitives(
        self, mock_process_cls, mock_event_cls, mock_lock_cls, scheduler, mock_process
    ):
        mock_process_cls.return_value = mock_process
        retirement_event = mock_event_cls.return_value
        claim_lock = mock_lock_cls.return_value
        scheduler.result_queues_by_worker = {0: create_mock_queue()}
        scheduler.worker_info = {}

        with patch.object(
            scheduler.settings, "model_service", "training"
        ), patch.object(scheduler.settings, "use_dynamic_batcher", False), patch.object(
            scheduler.settings, "max_batch_size", 1
        ):
            scheduler._start_worker(worker_id="0")

        assert scheduler.worker_info["0"]["retirement_event"] is retirement_event
        assert scheduler.worker_info["0"]["claim_lock"] is claim_lock
        process_args = mock_process_cls.call_args.kwargs["args"]
        assert process_args[-2:] == (retirement_event, claim_lock)

    @patch("model_services.scheduler.Process")
    def test_restart_worker_passes_existing_queue_index_to_start_worker(
        self, mock_process_cls, scheduler, mock_process
    ):
        """Test restart_worker passes existing queue_index to _start_worker (lines 225, 228)"""
        mock_process_cls.return_value = mock_process
        scheduler.result_queues_by_worker = {
            0: create_mock_queue(),
            1: create_mock_queue(),
        }
        old_process = Mock(spec=Process)
        old_process.is_alive = Mock(return_value=False)
        scheduler.worker_info["0"] = {
            "process": old_process,
            "restart_count": 0,
            "queue_index": 1,
            "error_count": 0,
        }

        scheduler.restart_worker("0")

        assert scheduler.worker_info["0"]["queue_index"] == 1
        mock_process_cls.assert_called_once()

    @pytest.mark.parametrize(
        ("use_dynamic_batcher", "max_batch_size"),
        [(True, 1), (False, 2)],
    )
    def test_training_workers_require_single_non_dynamic_job(
        self, scheduler, use_dynamic_batcher, max_batch_size
    ):
        with patch.object(
            scheduler.settings, "model_service", "training"
        ), patch.object(
            scheduler.settings, "use_dynamic_batcher", use_dynamic_batcher
        ), patch.object(
            scheduler.settings, "max_batch_size", max_batch_size
        ), pytest.raises(ValueError, match="one job cannot terminate unrelated jobs"):
            scheduler._validate_training_worker_configuration()

    @patch("model_services.scheduler.Process")
    def test_intentional_replacement_uses_sigkill_fallback(
        self, mock_process_cls, scheduler, mock_process
    ):
        mock_process_cls.return_value = mock_process
        scheduler.result_queues_by_worker = {0: create_mock_queue()}
        old_process = Mock(spec=Process)
        old_process.pid = 123
        old_process.is_alive.side_effect = [True, True, False]
        scheduler.worker_info["0"] = {
            "process": old_process,
            "restart_count": 0,
            "queue_index": 0,
            "error_count": 0,
        }

        outcome = scheduler.replace_worker("0", expected_pid=123)

        assert outcome == WorkerReplacementOutcome.REPLACED
        old_process.terminate.assert_called_once()
        old_process.kill.assert_called_once()

    def test_stale_worker_pid_does_not_replace_new_process(self, scheduler):
        current_process = Mock(spec=Process)
        current_process.pid = 456
        scheduler.worker_info["0"] = {"process": current_process}
        assignment = SimpleNamespace(identity=("0", 123))

        outcome = scheduler.replace_worker("0", 123, assignment)

        assert outcome == WorkerReplacementOutcome.WORKER_MISMATCH
        assert assignment.identity is None
        current_process.terminate.assert_not_called()

    def test_replacement_rechecks_assignment_after_active_claim(self, scheduler):
        process = Mock(spec=Process)
        process.pid = 123
        retirement_event = threading.Event()
        claim_lock = threading.Lock()
        claim_lock.acquire()
        scheduler.worker_info["0"] = {
            "process": process,
            "retirement_event": retirement_event,
            "claim_lock": claim_lock,
        }
        assignment = SimpleNamespace(identity=("0", 123))
        scheduler.mark_worker_retiring("0", 123)
        outcomes = []

        replacement_thread = threading.Thread(
            target=lambda: outcomes.append(
                scheduler.replace_worker("0", 123, assignment)
            )
        )
        replacement_thread.start()
        assignment.identity = None
        claim_lock.release()
        replacement_thread.join(timeout=1)

        assert outcomes == [WorkerReplacementOutcome.ASSIGNMENT_RELEASED]
        assert not retirement_event.is_set()

    @pytest.mark.asyncio
    async def test_worker_health_monitor_bumps_restart_count_when_restart_worker_raises(
        self, scheduler
    ):
        """Test worker_health_monitor logs and bumps restart_count when restart_worker raises (491-494, 498)"""
        dead_process = Mock(spec=Process)
        dead_process.is_alive = Mock(return_value=False)
        scheduler.worker_info["0"] = {
            "process": dead_process,
            "restart_count": 0,
            "queue_index": 0,
            "error_count": 0,
        }
        scheduler.is_ready = True
        scheduler.monitor_running = True
        first_sleep = True

        async def stop_after_first_iteration(timeout):
            nonlocal first_sleep
            if first_sleep:
                first_sleep = False
                scheduler.monitor_running = False

        with patch.object(
            scheduler, "restart_worker", side_effect=RuntimeError("Restart failed")
        ), patch(
            "model_services.scheduler.asyncio.sleep",
            side_effect=stop_after_first_iteration,
        ):
            await asyncio.wait_for(scheduler.worker_health_monitor(), timeout=1.0)

        mock_logger.error.assert_any_call("Failed to restart worker 0: Restart failed")
        assert scheduler.worker_info["0"]["restart_count"] == 1

    @pytest.mark.asyncio
    async def test_health_monitor_replaces_retired_worker_without_failure_count(
        self, scheduler
    ):
        dead_process = Mock(spec=Process)
        dead_process.pid = 123
        dead_process.is_alive.return_value = False
        retirement_event = Mock()
        retirement_event.is_set.return_value = True
        scheduler.worker_info["0"] = {
            "process": dead_process,
            "restart_count": 0,
            "queue_index": 0,
            "error_count": 0,
            "retirement_event": retirement_event,
        }
        scheduler.is_ready = True
        scheduler.monitor_running = True
        first_sleep = True

        async def stop_after_first_iteration(timeout):
            nonlocal first_sleep
            if first_sleep:
                first_sleep = False
                scheduler.monitor_running = False

        with patch.object(scheduler, "replace_worker") as replace_worker, patch.object(
            scheduler, "restart_worker"
        ) as restart_worker, patch(
            "model_services.scheduler.asyncio.sleep",
            side_effect=stop_after_first_iteration,
        ):
            await asyncio.wait_for(scheduler.worker_health_monitor(), timeout=1.0)

        replace_worker.assert_called_once_with("0", expected_pid=123)
        restart_worker.assert_not_called()
        assert scheduler.worker_info["0"]["restart_count"] == 0

    @pytest.mark.asyncio
    async def test_worker_health_monitor_calls_deep_restart_when_restart_count_exceeded(
        self, scheduler
    ):
        """Test worker_health_monitor calls deep_restart_workers when restart_count >= max and allow_deep_reset (500-506)"""
        dead_process = Mock(spec=Process)
        dead_process.is_alive = Mock(return_value=False)
        scheduler.settings.allow_deep_reset = True
        scheduler.settings.max_worker_restart_count = 3
        scheduler.worker_info["0"] = {
            "process": dead_process,
            "restart_count": 3,
            "queue_index": 0,
            "error_count": 0,
        }
        scheduler.is_ready = True
        scheduler.monitor_running = True
        first_sleep = True

        async def stop_after_first_iteration(timeout):
            nonlocal first_sleep
            if first_sleep:
                first_sleep = False
                scheduler.monitor_running = False

        with patch.object(
            scheduler, "deep_restart_workers", new_callable=AsyncMock
        ) as mock_deep_restart, patch(
            "model_services.scheduler.asyncio.sleep",
            side_effect=stop_after_first_iteration,
        ):
            await asyncio.wait_for(scheduler.worker_health_monitor(), timeout=1.0)

        mock_logger.info.assert_any_call("Trying deep restart of all workers")
        mock_deep_restart.assert_called_once()

    def test_stop_workers(self, scheduler):
        """Test stop_workers method"""
        # Setup
        mock_process1 = Mock(spec=Process)
        mock_process1.join = Mock()
        mock_process1.is_alive = Mock(
            return_value=True
        )  # Worker is alive, should be joined

        mock_process2 = Mock(spec=Process)
        mock_process2.join = Mock()
        mock_process2.is_alive = Mock(
            return_value=True
        )  # Worker is alive, should be joined

        scheduler.worker_info = {
            "worker_0": {"process": mock_process1},
            "worker_1": {"process": mock_process2},
        }
        scheduler.is_ready = True
        scheduler.monitor_running = True
        scheduler.monitor_task_ref = None

        # Create mock result queues by worker
        mock_result_queue_0 = Mock()
        mock_result_queue_0.put = Mock()
        mock_result_queue_0.close = Mock()
        mock_result_queue_0.join_thread = Mock()

        mock_result_queue_1 = Mock()
        mock_result_queue_1.put = Mock()
        mock_result_queue_1.close = Mock()
        mock_result_queue_1.join_thread = Mock()

        scheduler.result_queues_by_worker = {
            0: mock_result_queue_0,
            1: mock_result_queue_1,
        }

        # Patch queue methods
        with patch.object(scheduler.task_queue, "put") as mock_task_put, patch.object(
            scheduler.task_queue, "close"
        ) as mock_task_close, patch.object(
            scheduler.task_queue, "join_thread"
        ) as mock_task_join, patch.object(
            scheduler.warmup_signals_queue, "put"
        ) as mock_warmup_put, patch.object(
            scheduler.warmup_signals_queue, "close"
        ) as mock_warmup_close, patch.object(
            scheduler.warmup_signals_queue, "join_thread"
        ) as mock_warmup_join, patch.object(
            scheduler.error_queue, "put"
        ) as mock_error_put, patch.object(
            scheduler.error_queue, "close"
        ) as mock_error_close, patch.object(
            scheduler.error_queue, "join_thread"
        ) as mock_error_join:
            # Make is_alive return False after first call so join doesn't hang
            mock_process1.is_alive.side_effect = [True, False]
            mock_process2.is_alive.side_effect = [True, False]

            # Execute
            scheduler.stop_workers()

            # Verify status change
            assert not scheduler.is_ready
            assert not scheduler.monitor_running

            # Verify shutdown signals were sent to workers
            assert mock_task_put.call_count == 2

            # Verify listeners were stopped
            assert not scheduler.listener_running
            assert not scheduler.device_warmup_listener_running

            # Verify workers were joined
            assert mock_process1.join.call_count >= 1
            assert mock_process2.join.call_count >= 1

            # Verify shutdown signals sent to result queues
            mock_result_queue_0.put.assert_called()
            mock_result_queue_1.put.assert_called()
            mock_error_put.assert_called()
            mock_warmup_put.assert_called()

            # Verify queues were closed
            mock_task_close.assert_called_once()
            mock_result_queue_0.close.assert_called_once()
            mock_result_queue_1.close.assert_called_once()
            mock_warmup_close.assert_called_once()
            mock_error_close.assert_called_once()

            mock_task_join.assert_called_once()
            mock_result_queue_0.join_thread.assert_called_once()
            mock_result_queue_1.join_thread.assert_called_once()
            mock_warmup_join.assert_called_once()
            mock_error_join.assert_called_once()

            # Verify worker_info was cleared
            assert len(scheduler.worker_info) == 0


class TestSchedulerQueueTypes:
    """Test different queue type configurations"""

    def test_get_queue_default(self):
        """Test _get_queue returns multiprocessing.Queue by default"""
        mock_settings_default = Mock()
        mock_settings_default.device_ids = "(0)"
        mock_settings_default.max_queue_size = 10
        mock_settings_default.max_batch_size = 1
        mock_settings_default.use_queue_per_worker = False
        mock_settings_default.use_dynamic_batcher = False
        mock_settings_default.queue_for_multiprocessing = "default"  # Not a known type

        with patch(
            "model_services.scheduler.get_settings", return_value=mock_settings_default
        ):
            scheduler = Scheduler()
            # Default queue is multiprocessing.Queue
            assert scheduler.task_queue is not None


class TestSchedulerResultListener:
    """Test result_listener async method"""

    @pytest.fixture
    def scheduler_for_listener(self):
        """Create scheduler instance for listener tests"""
        mock_logger.reset_mock()
        mock_settings_listener = Mock()
        mock_settings_listener.device_ids = "(0)"
        mock_settings_listener.max_queue_size = 10
        mock_settings_listener.max_batch_size = 1
        mock_settings_listener.use_queue_per_worker = False
        mock_settings_listener.use_dynamic_batcher = False
        mock_settings_listener.queue_for_multiprocessing = "default"

        with patch(
            "model_services.scheduler.get_settings", return_value=mock_settings_listener
        ), patch("model_services.scheduler.TTLogger", return_value=mock_logger):
            scheduler = Scheduler()
            return scheduler

    @pytest.mark.asyncio
    async def test_result_listener_processes_results(self, scheduler_for_listener):
        """Test result_listener processes results from worker queues"""
        scheduler = scheduler_for_listener

        # Setup mock result queue
        mock_result_queue = Mock()
        call_count = [0]

        def mock_get_many(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return [("worker_0", "task_123", {"data": "result"})]
            # Stop the listener after first iteration
            scheduler.listener_running = False
            return []

        mock_result_queue.get_many = Mock(side_effect=mock_get_many)
        scheduler.result_queues_by_worker = {0: mock_result_queue}

        # Create async queue for result
        result_queue = asyncio.Queue()
        scheduler.result_queues = {"task_123": result_queue}

        # Run listener
        await scheduler.result_listener()

        # Verify result was put in queue
        assert not result_queue.empty()
        result = await result_queue.get()
        assert result == {"data": "result"}

    @pytest.mark.asyncio
    async def test_result_listener_handles_none_result(self, scheduler_for_listener):
        """Test result_listener handles None results gracefully"""
        scheduler = scheduler_for_listener

        mock_result_queue = Mock()
        call_count = [0]

        def mock_get_many(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return [None]  # None result should be skipped
            scheduler.listener_running = False
            return []

        mock_result_queue.get_many = Mock(side_effect=mock_get_many)
        scheduler.result_queues_by_worker = {0: mock_result_queue}
        scheduler.result_queues = {}

        # Should complete without error
        await scheduler.result_listener()

    @pytest.mark.asyncio
    async def test_result_listener_handles_shutdown_signal(
        self, scheduler_for_listener
    ):
        """Test result_listener stops on None result_key (shutdown signal)"""
        scheduler = scheduler_for_listener

        mock_result_queue = Mock()
        mock_result_queue.get_many = Mock(
            return_value=[("worker_0", None, None)]  # Shutdown signal
        )
        scheduler.result_queues_by_worker = {0: mock_result_queue}
        scheduler.result_queues = {}

        await scheduler.result_listener()

        # Listener should have stopped
        assert not scheduler.listener_running

    @pytest.mark.asyncio
    async def test_result_listener_handles_missing_queue(self, scheduler_for_listener):
        """Test result_listener logs warning for missing result queue"""
        scheduler = scheduler_for_listener

        mock_result_queue = Mock()
        call_count = [0]

        def mock_get_many(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return [("worker_0", "missing_task", {"data": "orphan"})]
            scheduler.listener_running = False
            return []

        mock_result_queue.get_many = Mock(side_effect=mock_get_many)
        scheduler.result_queues_by_worker = {0: mock_result_queue}
        scheduler.result_queues = {}  # No queue registered for this task

        await scheduler.result_listener()

        # Verify warning was logged
        mock_logger.warning.assert_called()

    @pytest.mark.asyncio
    async def test_result_listener_handles_exception(self, scheduler_for_listener):
        """Test result_listener handles exceptions gracefully"""
        scheduler = scheduler_for_listener

        mock_result_queue = Mock()
        call_count = [0]

        def mock_get_many(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                raise Exception("Queue error")
            scheduler.listener_running = False
            return []

        mock_result_queue.get_many = Mock(side_effect=mock_get_many)
        scheduler.result_queues_by_worker = {0: mock_result_queue}

        # Should complete without raising
        await scheduler.result_listener()

    @pytest.mark.asyncio
    async def test_result_listener_continues_when_one_queue_get_many_raises(
        self, scheduler_for_listener
    ):
        """Test result_listener inner except (271-272): one queue raises, listener continues"""
        scheduler = scheduler_for_listener

        queue_ok = Mock()
        queue_ok.get_many = Mock(return_value=[])

        queue_raises = Mock()
        queue_raises.get_many = Mock(side_effect=RuntimeError("Queue read error"))

        scheduler.result_queues_by_worker = {0: queue_ok, 1: queue_raises}
        scheduler.result_queues = {}
        call_count = [0]

        async def stop_after_few(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] >= 4:
                scheduler.listener_running = False

        with patch(
            "model_services.scheduler.asyncio.sleep",
            side_effect=stop_after_few,
        ):
            await scheduler.result_listener()

        queue_ok.get_many.assert_called()
        queue_raises.get_many.assert_called()
        assert not scheduler.listener_running

    @pytest.mark.asyncio
    async def test_result_listener_sleeps_when_no_results(self, scheduler_for_listener):
        """Test result_listener sleeps when no results found"""
        scheduler = scheduler_for_listener

        mock_result_queue = Mock()
        call_count = [0]

        def mock_get_many(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] >= 3:
                scheduler.listener_running = False
            return []  # Empty results

        mock_result_queue.get_many = Mock(side_effect=mock_get_many)
        scheduler.result_queues_by_worker = {0: mock_result_queue}

        start = asyncio.get_event_loop().time()
        await scheduler.result_listener()
        elapsed = asyncio.get_event_loop().time() - start

        # Should have slept at least twice (0.001 * 2)
        assert elapsed >= 0.002


class TestSchedulerErrorListener:
    """``error_listener`` routes worker errors onto the per-task result queues.

    The historical bug: ``device_worker.initialize_device_worker`` pushes
    ``(worker_id, -1, error)`` when init itself fails (e.g. SHM ENOENT). The
    int sentinel ``-1`` blew up the listener with ``argument of type 'int'
    is not iterable`` on ``"_chunk_" in result_key``, silently taking the
    listener down and masking the real failure behind /health 500s.
    """

    @pytest.fixture
    def scheduler_for_listener(self):
        mock_logger.reset_mock()
        mock_settings_listener = Mock()
        mock_settings_listener.device_ids = "(0)"
        mock_settings_listener.max_queue_size = 10
        mock_settings_listener.max_batch_size = 1
        mock_settings_listener.use_queue_per_worker = False
        mock_settings_listener.use_dynamic_batcher = False
        mock_settings_listener.queue_for_multiprocessing = "default"

        with patch(
            "model_services.scheduler.get_settings", return_value=mock_settings_listener
        ), patch("model_services.scheduler.TTLogger", return_value=mock_logger):
            return Scheduler()

    @pytest.mark.asyncio
    async def test_error_listener_handles_int_sentinel_result_key(
        self, scheduler_for_listener
    ):
        """Init-failure path pushes int sentinel ``-1``. Listener must not
        crash on the ``"_chunk_" in result_key`` membership check."""

        scheduler = scheduler_for_listener
        scheduler.worker_info["worker_0"] = {"error_count": 0}

        call_count = [0]

        def fake_get():
            call_count[0] += 1
            if call_count[0] == 1:
                return ("worker_0", -1, "device init failed")
            # After our int-sentinel error, signal shutdown by returning a
            # tuple whose result_key is None — the listener treats that as
            # the shutdown sentinel and exits cleanly.
            return ("worker_0", None, None)

        scheduler.error_queue.get = Mock(side_effect=fake_get)

        # If the int guard regressed, this would raise TypeError ->
        # logger.error('Error in error_listener: ...'). The listener catches
        # internally, so we instead assert: (a) it doesn't crash hard, and
        # (b) it didn't log the specific masked-bug message.
        await scheduler.error_listener()

        masked_msg = "argument of type 'int' is not iterable"
        error_calls = [str(call) for call in mock_logger.error.call_args_list]
        assert not any(masked_msg in msg for msg in error_calls), (
            f"int-sentinel guard regressed; saw masked TypeError in: {error_calls}"
        )

    @pytest.mark.asyncio
    async def test_error_listener_routes_string_task_id_to_queue(
        self, scheduler_for_listener
    ):
        """Happy path: string task_id with chunk suffix maps correctly back to
        the per-task asyncio queue so the API caller sees the Exception."""
        import asyncio

        scheduler = scheduler_for_listener
        scheduler.worker_info["worker_0"] = {"error_count": 0}

        result_queue = asyncio.Queue()
        scheduler.result_queues = {"task-abc": result_queue}

        call_count = [0]

        def fake_get():
            call_count[0] += 1
            if call_count[0] == 1:
                return ("worker_0", "task-abc_chunk_0", "boom")
            return ("worker_0", None, None)

        scheduler.error_queue.get = Mock(side_effect=fake_get)

        await scheduler.error_listener()

        assert not result_queue.empty()
        item = await result_queue.get()
        assert isinstance(item, Exception)
        assert "boom" in str(item)


def _worker_process(exitcode=None):
    """A fake worker process: alive, or ended with ``exitcode``."""
    process = Mock(spec=Process)
    process.is_alive.return_value = exitcode is None
    process.exitcode = exitcode
    return process


class TestSchedulerStartupState:
    """The startup state the scheduler reports: loading, ready, or failed
    (every worker failed, the start raised, or the timeout passed)."""

    _NOT_STARTED = {
        "ever_ready": False,
        "startup_failed": False,
        "startup_seconds": 0.0,
    }
    _ALL_FAILED = "failed during startup"
    _TIMED_OUT = "not ready after 600 seconds (startup_timeout_seconds)"

    @pytest.fixture
    def scheduler(self, monkeypatch):
        monkeypatch.delenv("OMPI_COMM_WORLD_SIZE", raising=False)
        mock_logger.reset_mock()
        settings = Mock()
        settings.device_ids = "(0),(1)"
        settings.max_queue_size = 10
        settings.max_batch_size = 1
        settings.use_queue_per_worker = False
        settings.use_dynamic_batcher = False
        settings.queue_for_multiprocessing = "default"
        settings.new_device_delay_seconds = 0
        settings.reset_device_command = "true"
        settings.reset_device_sleep_time = 0
        settings.startup_timeout_seconds = 0
        with patch(
            "model_services.scheduler.get_settings", return_value=settings
        ), patch("model_services.scheduler.TTLogger", return_value=mock_logger):
            scheduler = Scheduler()
        self._started(scheduler, None, None)
        return scheduler

    def _started(self, scheduler, *exitcodes):
        """Workers started so far, in order; None for one that is still alive."""
        scheduler.worker_info = {
            str(worker_id): {
                "error_count": 0,
                "is_ready": False,
                "process": _worker_process(exitcode),
            }
            for worker_id, exitcode in enumerate(exitcodes)
        }

    def _errors(self, scheduler, *errors):
        scheduler.error_queue.get = Mock(side_effect=[*errors, ("0", None, None)])

    def _error_lines(self, text):
        return [
            str(call) for call in mock_logger.error.call_args_list if text in str(call)
        ]

    def _state_at(self, scheduler, seconds):
        """The startup state ``seconds`` after the workers were started."""
        scheduler.startup_time = 1000.0
        with patch("model_services.scheduler.time") as clock:
            clock.monotonic.return_value = 1000.0 + seconds
            return scheduler.get_startup_state()

    def _ready(self, scheduler, seconds):
        """A first worker reported ready ``seconds`` after the start."""
        scheduler.startup_time = 1000.0
        scheduler.first_ready_time = 1000.0 + seconds
        scheduler.is_ready = True

    def test_state_before_the_workers_start(self, scheduler):
        assert scheduler.get_startup_state() == self._NOT_STARTED

    @pytest.mark.asyncio
    async def test_start_workers_starts_the_clock(self, scheduler):
        with patch.object(scheduler, "result_listener", AsyncMock()), patch.object(
            scheduler, "device_warmup_listener", AsyncMock()
        ), patch.object(scheduler, "error_listener", AsyncMock()), patch.object(
            scheduler, "_start_workers_in_sequence", AsyncMock()
        ), patch("model_services.scheduler.time") as clock:
            clock.monotonic.return_value = 1000.0
            await scheduler.start_workers()
            clock.monotonic.return_value = 1042.5

            assert scheduler.get_startup_state() == {
                "ever_ready": False,
                "startup_failed": False,
                "startup_seconds": 42.5,
            }

    @pytest.mark.asyncio
    async def test_first_ready_worker_sets_ever_ready_and_stops_the_clock(
        self, scheduler
    ):
        scheduler.startup_time = 1000.0
        scheduler.warmup_signals_queue.get = Mock(side_effect=["1", None])

        with patch.object(
            scheduler, "worker_health_monitor", AsyncMock()
        ), patch.object(scheduler, "_start_canary_monitor"), patch(
            "model_services.scheduler.time"
        ) as clock:
            clock.monotonic.return_value = 1600.0
            await scheduler.device_warmup_listener()
            clock.monotonic.return_value = 9999.0

            assert scheduler.get_startup_state() == {
                "ever_ready": True,
                "startup_failed": False,
                "startup_seconds": 600.0,
            }

    @pytest.mark.asyncio
    async def test_last_reported_init_failure_fails_the_startup_and_logs_it(
        self, scheduler
    ):
        self._errors(scheduler, ("0", -1, "no device"), ("1", -1, "other error"))

        await scheduler.error_listener()

        lines = self._error_lines(self._ALL_FAILED)
        assert len(lines) == 1
        assert "All 2 device worker(s) failed during startup" in lines[0]
        assert "will not become ready" in lines[0]
        assert "no device" in lines[0]
        assert scheduler.get_startup_state() == {
            "ever_ready": False,
            "startup_failed": True,
            "startup_seconds": 0.0,
            "error": "no workers are alive",
            "startup_error": "no device",
        }

    @pytest.mark.parametrize(
        "exitcodes, reports, error",
        [
            pytest.param(
                (-9, 1),
                {},
                "worker 0 was killed by signal 9 (SIGKILL)",
                id="every_process_ended",
            ),
            pytest.param(
                (0, -9), {"0": "no device"}, "no device", id="reported_and_killed"
            ),
            pytest.param(
                (-9, 0), {"1": "no device"}, "no device", id="killed_and_reported"
            ),
            pytest.param(
                (0, -9),
                {"0": ""},
                "worker 0 failed to initialize",
                id="reported_without_text_and_killed",
            ),
        ],
    )
    def test_startup_fails_once_every_worker_failed(
        self, scheduler, exitcodes, reports, error
    ):
        self._started(scheduler, *exitcodes)
        for worker_id, text in reports.items():
            scheduler._record_init_failure(worker_id, text)

        for _ in range(3):
            state = scheduler.get_startup_state()
            assert state["startup_failed"] is True
            assert state["error"] == "no workers are alive"
            assert state["startup_error"] == error

        assert len(self._error_lines(self._ALL_FAILED)) == 1

    @pytest.mark.parametrize(
        "exitcode, error",
        [
            (-9, "worker 0 was killed by signal 9 (SIGKILL)"),
            (-250, "worker 0 was killed by signal 250"),
            (1, "worker 0 ended with exit code 1"),
            (0, "worker 0 exited before it was ready"),
        ],
    )
    def test_reason_says_how_a_worker_process_ended(self, scheduler, exitcode, error):
        scheduler.worker_count = 1
        self._started(scheduler, exitcode)

        assert scheduler.get_startup_state()["startup_error"] == error

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "errors",
        [
            pytest.param([("0", -1, "no device")], id="another_worker_warming_up"),
            pytest.param(
                [("0", -1, "no device"), ("0", -1, "no device")],
                id="same_worker_failed_twice",
            ),
            pytest.param(
                [("0", "task-1", "bad prompt"), ("1", "task-2", "bad prompt")],
                id="request_errors",
            ),
        ],
    )
    async def test_startup_not_failed_while_a_worker_may_come_up(
        self, scheduler, errors
    ):
        self._errors(scheduler, *errors)

        await scheduler.error_listener()

        assert scheduler.get_startup_state() == self._NOT_STARTED
        assert not self._error_lines(self._ALL_FAILED)

    @pytest.mark.parametrize(
        "exitcodes",
        [
            pytest.param((-9, None), id="another_worker_alive"),
            pytest.param((-9,), id="another_worker_not_started_yet"),
        ],
    )
    def test_startup_not_failed_while_another_worker_may_come_up(
        self, scheduler, exitcodes
    ):
        self._started(scheduler, *exitcodes)

        assert scheduler.get_startup_state() == self._NOT_STARTED
        assert not self._error_lines(self._ALL_FAILED)

    def test_worker_that_reported_and_then_exited_counts_once(self, scheduler):
        self._started(scheduler, 0, None)
        scheduler._record_init_failure("0", "no device")

        assert scheduler.get_startup_state()["startup_failed"] is False

    def test_late_init_failure_report_replaces_the_exit_text(self, scheduler):
        scheduler.worker_count = 1
        self._started(scheduler, 0)
        exited = "worker 0 exited before it was ready"
        assert scheduler.get_startup_state()["startup_error"] == exited

        scheduler._record_init_failure("0", "no device")

        assert scheduler.get_startup_state()["startup_error"] == "no device"
        assert len(self._error_lines(self._ALL_FAILED)) == 1

    @pytest.mark.parametrize("failure", ["reported", "process_ended"])
    def test_worker_failures_after_ready_leave_the_startup_state(
        self, scheduler, failure
    ):
        # The health monitor restarts workers from the first ready one on.
        self._ready(scheduler, 300)
        if failure == "reported":
            scheduler._record_init_failure("0", "no device")
            scheduler._record_init_failure("1", "no device")
        else:
            self._started(scheduler, -9, -9)

        assert self._state_at(scheduler, 6000) == {
            "ever_ready": True,
            "startup_failed": False,
            "startup_seconds": 300.0,
        }
        assert not self._error_lines(self._ALL_FAILED)

    @patch("model_services.scheduler.Process")
    def test_restarted_worker_clears_the_failed_startup(self, process_cls, scheduler):
        self._started(scheduler, 0, -9)
        scheduler._record_init_failure("0", "no device")
        assert scheduler.get_startup_state()["startup_failed"] is True

        process_cls.return_value = _worker_process()
        scheduler._start_worker("0", queue_index=0)

        assert scheduler.get_startup_state() == self._NOT_STARTED

        scheduler.worker_info["0"]["process"] = _worker_process(1)

        state = scheduler.get_startup_state()
        assert state["startup_error"] == "worker 0 ended with exit code 1"
        assert len(self._error_lines(self._ALL_FAILED)) == 2

    @patch("model_services.scheduler.Process")
    def test_worker_being_replaced_counts_as_not_started_yet(
        self, process_cls, scheduler
    ):
        scheduler.worker_count = 1
        self._started(scheduler, 0)
        scheduler.worker_info["0"]["restart_count"] = 0
        scheduler._record_init_failure("0", "no device")
        mock_logger.reset_mock()
        process_cls.return_value = _worker_process()
        during_replacement = []

        # Runs after the old process is stopped, before the new one is registered.
        with patch(
            "model_services.scheduler.mark_worker_dead",
            side_effect=lambda pid: during_replacement.append(
                scheduler.get_startup_state()
            ),
        ):
            assert scheduler.restart_worker("0") is True

        assert during_replacement == [self._NOT_STARTED]
        assert scheduler.get_startup_state() == self._NOT_STARTED
        assert not self._error_lines(self._ALL_FAILED)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("started_before_the_raise", [0, 1])
    async def test_raise_while_starting_the_workers_fails_the_startup(
        self, scheduler, started_before_the_raise
    ):
        scheduler.worker_info = {}
        alive = _worker_process()

        def start_worker():
            if len(scheduler.worker_info) == started_before_the_raise:
                raise ValueError("bad worker configuration")
            scheduler.worker_info[scheduler.workers_to_open.pop(0)] = {"process": alive}

        with patch.object(scheduler, "result_listener", AsyncMock()), patch.object(
            scheduler, "device_warmup_listener", AsyncMock()
        ), patch.object(scheduler, "error_listener", AsyncMock()), patch.object(
            scheduler, "_start_worker", side_effect=start_worker
        ), pytest.raises(ValueError):
            await scheduler.start_workers()

        if started_before_the_raise:
            # The worker that did start may still become ready.
            assert scheduler.get_startup_state()["startup_failed"] is False
            alive.is_alive.return_value = False
            alive.exitcode = -9

        state = scheduler.get_startup_state()
        assert state["startup_failed"] is True
        assert state["error"] == "no workers are alive"
        assert state["startup_error"] == (
            "failed to start the workers: bad worker configuration"
        )
        assert len(self._error_lines(self._ALL_FAILED)) == 1

    def test_without_a_timeout_a_long_startup_is_not_failed(self, scheduler):
        assert self._state_at(scheduler, 6000) == {
            "ever_ready": False,
            "startup_failed": False,
            "startup_seconds": 6000.0,
        }
        assert not self._error_lines("startup_timeout_seconds")

    def test_startup_fails_once_the_timeout_has_passed(self, scheduler):
        scheduler.settings.startup_timeout_seconds = 600

        assert self._state_at(scheduler, 600)["startup_failed"] is False
        for seconds in (601, 700, 800):
            state = self._state_at(scheduler, seconds)
            assert state["startup_failed"] is True
            assert state["ever_ready"] is False
            assert state["error"] == "startup timed out"
            assert state["startup_error"] == self._TIMED_OUT

        lines = self._error_lines("startup_timeout_seconds")
        assert len(lines) == 1
        assert "No device worker was ready after 600 seconds" in lines[0]

    def test_timeout_never_applies_once_a_worker_was_ready(self, scheduler):
        scheduler.settings.startup_timeout_seconds = 600
        self._ready(scheduler, 900)

        assert self._state_at(scheduler, 6000) == {
            "ever_ready": True,
            "startup_failed": False,
            "startup_seconds": 900.0,
        }
        assert not self._error_lines("startup_timeout_seconds")

    @pytest.mark.parametrize("timed_out_first", [False, True])
    def test_failed_workers_win_over_the_timeout(self, scheduler, timed_out_first):
        scheduler.settings.startup_timeout_seconds = 600
        if timed_out_first:
            assert self._state_at(scheduler, 700)["startup_error"] == self._TIMED_OUT
        scheduler._record_init_failure("0", "no device")
        scheduler._record_init_failure("1", "no device")

        state = self._state_at(scheduler, 700)

        assert state["error"] == "no workers are alive"
        assert state["startup_error"] == "no device"
        assert len(self._error_lines(self._ALL_FAILED)) == 1
        timeout_lines = self._error_lines("startup_timeout_seconds")
        assert len(timeout_lines) == (1 if timed_out_first else 0)

    @pytest.mark.asyncio
    async def test_deep_restart_starts_the_state_over(self, scheduler):
        self._ready(scheduler, 300)
        scheduler.init_errors["0"] = "no device"
        scheduler.start_error = "failed to start the workers: no device"
        scheduler.startup_failure_logged = scheduler.startup_timeout_logged = True

        with patch.object(scheduler, "stop_workers"), patch(
            "model_services.scheduler.os.system", return_value=0
        ), patch.object(scheduler, "_start_queues"), patch.object(
            scheduler, "start_workers", AsyncMock()
        ):
            await scheduler.deep_restart_workers()

        assert scheduler.get_startup_state() == self._NOT_STARTED
        assert scheduler.first_ready_time is None
        assert scheduler.init_errors == {}
        assert scheduler.start_error is None
        assert not scheduler.startup_failure_logged
        assert not scheduler.startup_timeout_logged

    def test_reported_error_is_capped(self, scheduler):
        scheduler._record_init_failure("0", "x" * 5000)
        scheduler._record_init_failure("1", "y")

        error = scheduler.get_startup_state()["startup_error"]

        assert error == "x" * STARTUP_ERROR_MAX_CHARS


class _JobExited(BaseException):
    """Stands in for os._exit: ``_exit_multihost_job`` never returns."""


class TestSchedulerMultihost:
    """Rank 0 of a tt-run launch exits instead of restarting a worker."""

    @pytest.fixture
    def scheduler(self, monkeypatch):
        monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
        mock_logger.reset_mock()
        multihost_settings = Mock()
        multihost_settings.device_ids = "(0)"
        multihost_settings.max_queue_size = 10
        multihost_settings.max_batch_size = 1
        multihost_settings.use_queue_per_worker = False
        multihost_settings.use_dynamic_batcher = False
        multihost_settings.queue_for_multiprocessing = "default"
        multihost_settings.max_worker_restart_count = 3
        with patch(
            "model_services.scheduler.get_settings", return_value=multihost_settings
        ), patch("model_services.scheduler.TTLogger", return_value=mock_logger):
            scheduler = Scheduler()
        assert scheduler.is_multihost
        return scheduler

    def _worker(self, alive: bool):
        process = Mock(spec=Process)
        process.is_alive = Mock(return_value=alive)
        return {"process": process, "restart_count": 0, "error_count": 0}

    def test_single_host_is_not_multihost(self, monkeypatch):
        monkeypatch.delenv("OMPI_COMM_WORLD_SIZE", raising=False)
        from multihost import is_multihost_launch

        assert not is_multihost_launch()

    @pytest.mark.asyncio
    async def test_init_failure_exits(self, scheduler):
        scheduler.worker_info["0"] = self._worker(alive=False)
        scheduler.error_queue.get = Mock(
            side_effect=[("0", -1, "mesh open failed"), ("0", None, None)]
        )
        with patch.object(scheduler, "_exit_multihost_job") as exit_job:
            await scheduler.error_listener()
        exit_job.assert_called_once()
        assert "mesh open failed" in exit_job.call_args[0][0]

    @pytest.mark.asyncio
    async def test_request_error_does_not_exit(self, scheduler):
        scheduler.worker_info["0"] = self._worker(alive=True)
        scheduler.error_queue.get = Mock(
            side_effect=[("0", "task-1", "bad prompt"), ("0", None, None)]
        )
        with patch.object(scheduler, "_exit_multihost_job") as exit_job:
            await scheduler.error_listener()
        exit_job.assert_not_called()

    @pytest.mark.asyncio
    async def test_dead_worker_exits_instead_of_restarting(self, scheduler):
        scheduler.worker_info["0"] = self._worker(alive=False)
        scheduler.is_ready = True

        with patch.object(
            scheduler, "_exit_multihost_job", side_effect=_JobExited
        ) as exit_job, patch.object(scheduler, "restart_worker") as restart:
            with pytest.raises(_JobExited):
                await asyncio.wait_for(scheduler.worker_health_monitor(), timeout=1.0)
        exit_job.assert_called_once()
        restart.assert_not_called()

    @pytest.mark.asyncio
    async def test_request_errors_do_not_end_the_job(self, scheduler):
        worker = self._worker(alive=True)
        worker["error_count"] = 100
        scheduler.worker_info["0"] = worker
        scheduler.is_ready = True

        async def stop(_seconds):
            scheduler.monitor_running = False

        with patch.object(scheduler, "_exit_multihost_job") as exit_job, patch.object(
            scheduler, "restart_worker"
        ) as restart, patch("model_services.scheduler.asyncio.sleep", side_effect=stop):
            await asyncio.wait_for(scheduler.worker_health_monitor(), timeout=1.0)
        exit_job.assert_not_called()
        restart.assert_not_called()

    @pytest.mark.asyncio
    async def test_worker_death_during_startup_exits(self, scheduler):
        scheduler.worker_info["0"] = self._worker(alive=False)

        with patch.object(
            scheduler, "_exit_multihost_job", side_effect=_JobExited
        ) as exit_job:
            with pytest.raises(_JobExited):
                await asyncio.wait_for(
                    scheduler._multihost_startup_watch(), timeout=1.0
                )
        exit_job.assert_called_once()

    def test_exit_kills_workers_and_exits_non_zero(self, scheduler):
        worker = self._worker(alive=True)
        scheduler.worker_info["0"] = worker
        with patch("model_services.scheduler.os._exit") as os_exit:
            scheduler._exit_multihost_job("test")
        worker["process"].kill.assert_called_once()
        os_exit.assert_called_once_with(1)


if __name__ == "__main__":
    pytest.main([__file__])
