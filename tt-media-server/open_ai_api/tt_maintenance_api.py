# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from model_services.base_service import BaseService
from resolver.service_resolver import service_resolver

router = APIRouter()


def _error_with_state(exc: HTTPException, state: dict[str, Any]) -> JSONResponse:
    """The service's error (same status code and detail) plus the startup state."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, **state},
        headers=exc.headers,
    )


@router.api_route("/tt-liveness", methods=["GET", "HEAD"])
def liveness(service: BaseService = Depends(service_resolver)) -> dict[str, Any]:
    """
    Check service liveness and model readiness.

    Returns:
        dict: Dictionary containing service status and model information.

    Raises:
        HTTPException: If service is unavailable or model check fails.
            HTTPExceptions raised by the service (e.g. 405 "model not ready",
            503 "no workers available") keep their status code and detail so
            callers can distinguish "still warming up" from "actually broken".

    Every answer carries the scheduler's startup state: ever_ready,
    startup_failed, startup_seconds and, once the startup failed, error and
    startup_error.
    """
    try:
        return {
            "status": "alive",
            **service.check_is_model_ready(),
            **service.scheduler.get_startup_state(),
        }
    except HTTPException as e:
        return _error_with_state(e, service.scheduler.get_startup_state())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Liveness check failed: {e}")


@router.api_route("/health", methods=["GET", "HEAD"])
def health(service: BaseService = Depends(service_resolver)) -> dict[str, Any]:
    """
    OpenAI-compatible health check endpoint.
    Returns 200 OK when service and model are ready, compatible with vLLM health endpoint.
    Returns:
        dict: Empty dict when healthy (matches vLLM behavior).
    Raises:
        HTTPException: If service is unavailable or model is not ready.
            Service-raised HTTPExceptions keep their status code and detail;
            the scheduler's startup state is added to the body. A failed
            startup (see Scheduler.get_startup_state) answers 503 "unhealthy".
    """
    try:
        status = service.check_is_model_ready()
    except HTTPException as e:
        state = service.scheduler.get_startup_state()
        if state["startup_failed"]:
            return JSONResponse(
                status_code=503,
                content={
                    "detail": "Model startup failed",
                    "status": "unhealthy",
                    **state,
                },
            )
        return _error_with_state(e, state)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Health check failed: {e}")

    if not status.get("model_ready", False):
        raise HTTPException(status_code=503, detail="Model not ready")
    return {}


@router.post("/tt-deep-reset")
async def deep_reset(
    service: BaseService = Depends(service_resolver),
) -> dict[str, Any]:
    """
    Schedules a deep reset of the service and its model.

    Returns:
        dict: Status message indicating the result of the reset operation.

    Raises:
        HTTPException: If reset fails.
    """
    try:
        await service.deep_reset()
        return {"status": "Reset scheduled"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reset failed: {e}")


@router.post("/tt-reset-device")
async def reset_device(
    device_id: str, service: BaseService = Depends(service_resolver)
) -> dict[str, Any]:
    """
    Schedules a single device reset

    Returns:
        dict: Status message indicating the result of the reset operation.

    Raises:
        HTTPException: If reset fails.
    """
    try:
        await service.device_reset(device_id)
        return {"status": f"Reset of device {device_id} scheduled"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reset failed: {e}")
