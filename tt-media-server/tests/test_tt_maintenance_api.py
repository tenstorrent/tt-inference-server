# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

from unittest.mock import AsyncMock, Mock, patch

import model_services.scheduler as scheduler_module
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from open_ai_api.tt_maintenance_api import router
from resolver.service_resolver import service_resolver


@pytest.fixture
def mock_service():
    """Create a mock service for testing"""
    service = Mock()
    service.check_is_model_ready = Mock(
        return_value={
            "model_ready": True,
            "queue_size": 2,
            "max_queue_size": 10,
            "device_mesh_shape": "(1,1)",
            "device": "metal",
            "worker_info": {"worker_0": "ready"},
            "runner_in_use": "vllm",
        }
    )
    service.deep_reset = AsyncMock(return_value=True)
    service.device_reset = AsyncMock(return_value=True)
    return service


@pytest.fixture
def test_client(mock_service):
    """Create a test client with mocked service dependency"""
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[service_resolver] = lambda: mock_service
    return TestClient(app)


class TestHealthEndpoint:
    """Test cases for the /health endpoint"""

    def test_health_returns_empty_dict_when_model_ready(
        self, test_client, mock_service
    ):
        """Health endpoint returns empty dict with 200 when model is ready"""
        response = test_client.get("/health")

        assert response.status_code == 200
        assert response.json() == {}
        mock_service.check_is_model_ready.assert_called_once()

    def test_health_returns_503_when_model_not_ready(self, test_client, mock_service):
        """Health endpoint returns 503 when model is not ready"""
        mock_service.check_is_model_ready.return_value = {"model_ready": False}

        response = test_client.get("/health")

        assert response.status_code == 503
        assert response.json()["detail"] == "Model not ready"

    def test_health_returns_503_when_model_ready_key_missing(
        self, test_client, mock_service
    ):
        """Health endpoint returns 503 when model_ready key is missing"""
        mock_service.check_is_model_ready.return_value = {}

        response = test_client.get("/health")

        assert response.status_code == 503
        assert response.json()["detail"] == "Model not ready"

    def test_health_returns_500_on_exception(self, test_client, mock_service):
        """Health endpoint returns 500 when check_is_model_ready raises exception"""
        mock_service.check_is_model_ready.side_effect = RuntimeError(
            "Scheduler not available"
        )

        response = test_client.get("/health")

        assert response.status_code == 500
        assert "Health check failed" in response.json()["detail"]
        assert "Scheduler not available" in response.json()["detail"]


class TestLivenessEndpoint:
    """Test cases for the /tt-liveness endpoint"""

    def test_liveness_returns_status_with_model_info(self, test_client, mock_service):
        """Liveness endpoint returns alive status with model info"""
        response = test_client.get("/tt-liveness")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "alive"
        assert data["model_ready"] is True
        assert data["queue_size"] == 2
        assert data["device"] == "metal"

    def test_liveness_returns_500_on_exception(self, test_client, mock_service):
        """Liveness endpoint returns 500 when service check fails"""
        mock_service.check_is_model_ready.side_effect = RuntimeError("Service error")

        response = test_client.get("/tt-liveness")

        assert response.status_code == 500
        assert "Liveness check failed" in response.json()["detail"]


_NOT_READY = HTTPException(405, "Model is not ready")
_LOADING = {"ever_ready": False, "startup_failed": False, "startup_seconds": 42.0}
_STARTUP_FAILED = {
    "ever_ready": False,
    "startup_failed": True,
    "startup_seconds": 12.0,
    "startup_error": "no device",
}
_READY = {"ever_ready": True, "startup_failed": False, "startup_seconds": 600.0}


class TestStartupState:
    """/health and /tt-liveness report the scheduler's startup state"""

    def _service_answers(self, mock_service, state, error=None):
        mock_service.scheduler.get_startup_state = Mock(return_value=state)
        if error is not None:
            mock_service.check_is_model_ready.side_effect = error

    @pytest.mark.parametrize("path", ["/health", "/tt-liveness"])
    def test_loading_keeps_the_service_answer_and_adds_the_state(
        self, test_client, mock_service, path
    ):
        self._service_answers(mock_service, _LOADING, _NOT_READY)

        response = test_client.get(path)

        assert response.status_code == 405
        assert response.json() == {"detail": "Model is not ready", **_LOADING}

    def test_health_says_so_when_the_startup_failed(self, test_client, mock_service):
        self._service_answers(mock_service, _STARTUP_FAILED, _NOT_READY)

        response = test_client.get("/health")

        assert response.status_code == 503
        assert response.json() == {
            "detail": "Model startup failed",
            "status": "unhealthy",
            "error": "no workers are alive",
            **_STARTUP_FAILED,
        }

    def test_liveness_keeps_its_answer_when_the_startup_failed(
        self, test_client, mock_service
    ):
        self._service_answers(mock_service, _STARTUP_FAILED, _NOT_READY)

        response = test_client.get("/tt-liveness")

        assert response.status_code == 405
        assert response.json() == {"detail": "Model is not ready", **_STARTUP_FAILED}

    def test_ready_health_stays_empty(self, test_client, mock_service):
        self._service_answers(mock_service, _READY)

        response = test_client.get("/health")

        assert response.status_code == 200
        assert response.json() == {}

    def test_ready_liveness_adds_the_state(self, test_client, mock_service):
        self._service_answers(mock_service, _READY)

        response = test_client.get("/tt-liveness")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "alive"
        assert data["model_ready"] is True
        assert {key: data[key] for key in _READY} == _READY

    @pytest.mark.parametrize("path", ["/health", "/tt-liveness"])
    def test_other_service_errors_keep_code_and_detail(
        self, test_client, mock_service, path
    ):
        no_workers = HTTPException(503, "Service unavailable: No workers available.")
        self._service_answers(mock_service, _READY, no_workers)

        response = test_client.get(path)

        assert response.status_code == 503
        assert response.json() == {"detail": no_workers.detail, **_READY}

    @pytest.mark.parametrize("path", ["/health", "/tt-liveness"])
    def test_service_without_startup_state_answers_as_before(
        self, test_client, mock_service, path
    ):
        mock_service.check_is_model_ready.side_effect = _NOT_READY

        response = test_client.get(path)

        assert response.status_code == 405
        assert response.json() == {"detail": "Model is not ready"}


class TestHealthWithSchedulerState:
    """/health with a real Scheduler behind it: settings -> startup state -> route"""

    _LOADING_ANSWER = {
        "detail": "Model is not ready",
        "ever_ready": False,
        "startup_failed": False,
    }
    _FAILED_ANSWER = {
        "detail": "Model startup failed",
        "status": "unhealthy",
        "error": "no workers are alive",
        "ever_ready": False,
        "startup_failed": True,
    }

    @pytest.fixture
    def scheduler(self, mock_service):
        settings = Mock()
        settings.device_ids = "(0)"
        settings.max_queue_size = 10
        settings.use_queue_per_worker = False
        settings.queue_for_multiprocessing = "default"
        settings.startup_timeout_seconds = 0
        with patch.object(
            scheduler_module, "get_settings", return_value=settings
        ), patch.object(scheduler_module, "TTLogger"):
            scheduler = scheduler_module.Scheduler()
        mock_service.scheduler = scheduler
        mock_service.check_is_model_ready.side_effect = lambda: {
            "model_ready": scheduler.check_is_model_ready()
        }
        self._worker_process(scheduler)
        return scheduler

    def _worker_process(self, scheduler, exitcode=None):
        """Worker 0 as a fake process: alive, or ended with ``exitcode``."""
        process = Mock()
        process.is_alive.return_value = exitcode is None
        process.exitcode = exitcode
        scheduler.worker_info = {"0": {"process": process, "is_ready": False}}

    def _health_after(self, test_client, scheduler, seconds):
        """/health ``seconds`` after the workers were started."""
        scheduler.startup_time = 1000.0
        with patch.object(scheduler_module, "time") as clock:
            clock.time.return_value = 1000.0 + seconds
            return test_client.get("/health")

    def test_timeout_exceeded_answers_startup_failed(self, test_client, scheduler):
        scheduler.settings.startup_timeout_seconds = 600

        response = self._health_after(test_client, scheduler, 601)

        assert response.status_code == 503
        assert response.json() == {
            **self._FAILED_ANSWER,
            "startup_seconds": 601.0,
            "startup_error": "not ready after 600 seconds (startup_timeout_seconds)",
        }

    @pytest.mark.parametrize(
        "timeout, seconds",
        [
            pytest.param(600, 599, id="timeout_not_exceeded"),
            pytest.param(0, 6000, id="timeout_off"),
        ],
    )
    def test_loading_answer_without_an_exceeded_timeout(
        self, test_client, scheduler, timeout, seconds
    ):
        scheduler.settings.startup_timeout_seconds = timeout

        response = self._health_after(test_client, scheduler, seconds)

        assert response.status_code == 405
        assert response.json() == {
            **self._LOADING_ANSWER,
            "startup_seconds": float(seconds),
        }

    def test_worker_killed_during_startup_answers_startup_failed(
        self, test_client, scheduler
    ):
        self._worker_process(scheduler, exitcode=-9)

        response = self._health_after(test_client, scheduler, 30)

        assert response.status_code == 503
        assert response.json() == {
            **self._FAILED_ANSWER,
            "startup_seconds": 30.0,
            "startup_error": "worker 0 was killed by signal 9 (SIGKILL)",
        }


class TestDeepResetEndpoint:
    """Test cases for the /tt-deep-reset endpoint"""

    def test_deep_reset_schedules_reset(self, test_client, mock_service):
        """Deep reset endpoint schedules reset and returns status"""
        response = test_client.post("/tt-deep-reset")

        assert response.status_code == 200
        assert response.json() == {"status": "Reset scheduled"}
        mock_service.deep_reset.assert_called_once()

    def test_deep_reset_returns_500_on_exception(self, test_client, mock_service):
        """Deep reset endpoint returns 500 when reset fails"""
        mock_service.deep_reset.side_effect = RuntimeError("Reset failed")

        response = test_client.post("/tt-deep-reset")

        assert response.status_code == 500
        assert "Reset failed" in response.json()["detail"]


class TestResetDeviceEndpoint:
    """Test cases for the /tt-reset-device endpoint"""

    def test_reset_device_schedules_reset(self, test_client, mock_service):
        """Reset device endpoint schedules device reset"""
        response = test_client.post("/tt-reset-device?device_id=0")

        assert response.status_code == 200
        assert response.json() == {"status": "Reset of device 0 scheduled"}
        mock_service.device_reset.assert_called_once_with("0")

    def test_reset_device_with_different_device_id(self, test_client, mock_service):
        """Reset device endpoint handles different device IDs"""
        response = test_client.post("/tt-reset-device?device_id=device_3")

        assert response.status_code == 200
        assert response.json() == {"status": "Reset of device device_3 scheduled"}
        mock_service.device_reset.assert_called_once_with("device_3")

    def test_reset_device_returns_500_on_exception(self, test_client, mock_service):
        """Reset device endpoint returns 500 when reset fails"""
        mock_service.device_reset.side_effect = RuntimeError("Device reset failed")

        response = test_client.post("/tt-reset-device?device_id=0")

        assert response.status_code == 500
        assert "Reset failed" in response.json()["detail"]

    def test_reset_device_requires_device_id(self, test_client, mock_service):
        """Reset device endpoint requires device_id parameter"""
        response = test_client.post("/tt-reset-device")

        assert response.status_code == 422  # Unprocessable Entity
