# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
import io
import math
import os
import zipfile
from typing import Any, Iterator

from config.constants import JobTypes
from config.settings import get_settings
from domain.adapter_merge_request import AdapterMergeRequest
from domain.training_request import TrainingRequest
from fastapi import APIRouter, Depends, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from model_services.base_job_service import BaseJobService
from model_services.training_service import (
    ADAPTER_CONFIG_FILE_NAME,
    CHECKPOINT_STATE_DIR_NAME,
)
from resolver.service_resolver import service_resolver
from security.api_key_checker import get_api_key
from security.org_id_checker import get_org_id
from utils.build_catalog import build_training_catalog

router = APIRouter()


@router.get("/catalog")
async def get_catalog(api_key: str = Security(get_api_key)):
    """
    List available models, datasets, trainers, optimizers, and clusters for fine-tuning.

    Returns:
        JSONResponse: Full training catalog.
    """
    settings = get_settings()
    num_workers = len(settings.device_ids.replace(" ", "").split("),("))
    catalog = build_training_catalog(
        settings.device,
        settings.device_mesh_shape,
        num_workers,
        settings.training_model,
    )
    return JSONResponse(content=catalog)


def _non_finite_numbers(value: Any, loc: tuple = ()) -> Iterator[tuple[tuple, float]]:
    """The numbers in a parsed JSON value that are inf or NaN, with where they are."""
    if isinstance(value, float) and not math.isfinite(value):
        yield loc, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _non_finite_numbers(item, (*loc, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _non_finite_numbers(item, (*loc, index))


async def refuse_non_finite_numbers(request: Request) -> None:
    """Refuse a body with a number that is inf or NaN, before it is validated.

    JSON has neither, but Python's parser reads Infinity, NaN and 1e400 as such. A
    job that kept one could not be listed or read back (the response can't encode
    it), and a validation error that echoed one would fail the same way (a 500).
    """
    try:
        body = await request.json()
    except ValueError:
        return  # not JSON: the body's own validation refuses it
    errors = [
        {
            "type": "finite_number",
            "loc": ("body", *loc),
            "msg": "Input should be a finite number",
            "input": str(value),
        }
        for loc, value in _non_finite_numbers(body)
    ]
    if errors:
        raise RequestValidationError(errors)


@router.post("/jobs")
async def submit_fine_tuning_request(
    request: TrainingRequest,
    service: BaseJobService = Depends(service_resolver),
    api_key: str = Security(get_api_key),
    org_id: str = Depends(get_org_id),
    _finite_numbers: None = Depends(refuse_non_finite_numbers),
):
    """
    Create a new fine-tuning job.

    Returns:
        JSONResponse: Fine-tuning job object with job ID and metadata.

    Raises:
        HTTPException: If fine tuning job submission fails.
    """
    try:
        service.scheduler.check_is_model_ready()
    except Exception:
        raise HTTPException(status_code=405, detail="Model is not ready")

    settings = get_settings()
    if request.device_type != settings.device:
        raise HTTPException(
            status_code=400,
            detail=f"Request device '{request.device_type}' does not match server device '{settings.device}'",
        )

    try:
        job_data = await service.create_job(JobTypes.TRAINING, request, org_id=org_id)
        return JSONResponse(content=job_data, status_code=201)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/jobs")
async def list_fine_tuning_jobs(
    service: BaseJobService = Depends(service_resolver),
    api_key: str = Security(get_api_key),
    org_id: str = Depends(get_org_id),
):
    """
    List all fine-tuning jobs.

    Returns:
        JSONResponse: List of fine-tuning jobs.

    Raises:
        HTTPException: If listing jobs fails.
    """
    try:
        jobs = service.get_all_jobs_metadata(JobTypes.TRAINING, org_id=org_id)
        return JSONResponse(content={"jobs": jobs})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list jobs: {str(e)}")


@router.get("/jobs/{job_id}")
async def get_fine_tuning_job_metadata(
    job_id: str,
    service: BaseJobService = Depends(service_resolver),
    api_key: str = Security(get_api_key),
    org_id: str = Depends(get_org_id),
):
    """
    Retrieve details of a fine-tuning job.

    Returns:
        JSONResponse: Fine-tuning job object.

    Raises:
        HTTPException: If fine-tuning job not found.
    """
    job_data = service.get_job_metadata(job_id, org_id=org_id)
    if job_data is None:
        raise HTTPException(status_code=404, detail="Fine-tuning job not found")

    return JSONResponse(content=job_data)


@router.delete("/jobs/{job_id}", status_code=204)
async def delete_fine_tuning_job(
    job_id: str,
    service: BaseJobService = Depends(service_resolver),
    api_key: str = Security(get_api_key),
    org_id: str = Depends(get_org_id),
):
    """Permanently delete a fine-tuning job and its results."""
    try:
        deleted = await service.delete_job(job_id, org_id=org_id)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    if not deleted:
        raise HTTPException(status_code=404, detail="Fine-tuning job not found")
    return Response(status_code=204)


@router.get("/jobs/{job_id}/metrics")
async def get_training_metrics(
    job_id: str,
    service: BaseJobService = Depends(service_resolver),
    api_key: str = Security(get_api_key),
    org_id: str = Depends(get_org_id),
):
    """
    Retrieve training metrics for a fine-tuning job.

    Returns:
        JSONResponse: Training metrics for the job.

    Raises:
        HTTPException: If job not found.
    """
    try:
        metrics = service.get_job_metrics(job_id, org_id=org_id)
    except ValueError:
        raise HTTPException(404, "Job not found")
    return JSONResponse(content=metrics)


@router.post("/jobs/{job_id}/cancel")
async def cancel_fine_tuning_job(
    job_id: str,
    service: BaseJobService = Depends(service_resolver),
    api_key: str = Security(get_api_key),
    org_id: str = Depends(get_org_id),
):
    """
    Cancel a running fine-tuning job.

    Returns:
        JSONResponse: Updated job object with cancelled status.

    Raises:
        HTTPException: If job not found or cannot be cancelled.
    """
    status = service.cancel_job(job_id, org_id=org_id)
    if not status:
        raise HTTPException(
            status_code=400, detail="Job not found or cannot be cancelled"
        )

    return JSONResponse(content=status)


@router.get("/jobs/{job_id}/checkpoints")
async def list_fine_tuning_checkpoints(
    job_id: str,
    service: BaseJobService = Depends(service_resolver),
    api_key: str = Security(get_api_key),
    org_id: str = Depends(get_org_id),
):
    """
    List available checkpoints for a fine-tuning job.

    Returns:
        JSONResponse: List of checkpoints for the job.

    Raises:
        HTTPException: If job not found.
    """
    try:
        checkpoints = service.get_job_checkpoints(job_id, org_id=org_id)
    except ValueError:
        raise HTTPException(404, "Job not found")
    return JSONResponse(content={"checkpoints": checkpoints})


@router.get("/jobs/{job_id}/logs")
async def get_job_logs(
    job_id: str,
    service: BaseJobService = Depends(service_resolver),
    api_key: str = Security(get_api_key),
    org_id: str = Depends(get_org_id),
):
    """
    Retrieve log entries for a fine-tuning job.

    Returns:
        JSONResponse: List of log entries.

    Raises:
        HTTPException: If job not found.
    """
    try:
        logs = service.get_job_logs(job_id, org_id=org_id)
    except ValueError:
        raise HTTPException(404, "Job not found")
    return JSONResponse(content=logs)


@router.get("/jobs/{job_id}/checkpoints/{checkpoint_id}")
async def download_checkpoint(
    job_id: str,
    checkpoint_id: str,
    service: BaseJobService = Depends(service_resolver),
    api_key: str = Security(get_api_key),
    org_id: str = Depends(get_org_id),
):
    """
    Download a LoRA checkpoint's adapter as a zip archive. A full fine-tune's
    checkpoint, the state of every weight, isn't offered: export it as a model
    with POST .../checkpoints/{checkpoint_id}/export.

    Returns:
        StreamingResponse: Zip file containing the checkpoint adapter weights.

    Raises:
        HTTPException: If job or checkpoint not found, or the checkpoint is a full
            fine-tune's.
    """
    try:
        checkpoint_path = service.get_checkpoint_download_path(
            job_id, checkpoint_id, org_id=org_id
        )
    except ValueError:
        raise HTTPException(404, "Job not found")
    if not checkpoint_path:
        raise HTTPException(
            404, "Checkpoint not found or no longer available for download"
        )
    # Gigabytes, which the archive below would hold in memory: only PEFT LoRA
    # adapters (holding adapter_config.json) are offered for zip download.
    if not os.path.isfile(os.path.join(checkpoint_path, ADAPTER_CONFIG_FILE_NAME)):
        raise HTTPException(
            400,
            f"Checkpoint '{checkpoint_id}' is not a LoRA adapter and isn't offered "
            f"for download: export it as a model with POST .../checkpoints/{checkpoint_id}/export",
        )
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(checkpoint_path):
            # Exclude DCP resume state/ so adapters saved with resume_state=True
            # do not zip gigabytes of optimizer state into memory.
            dirs[:] = [d for d in dirs if d != CHECKPOINT_STATE_DIR_NAME]
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, checkpoint_path)
                zf.write(file_path, arcname)
    zip_buffer.seek(0)
    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={
            "Content-Disposition": f"attachment; filename=adapter_{checkpoint_id}.zip"
        },
    )


@router.post("/jobs/{job_id}/checkpoints/{checkpoint_id}/export")
async def export_checkpoint(
    job_id: str,
    checkpoint_id: str,
    service: BaseJobService = Depends(service_resolver),
    api_key: str = Security(get_api_key),
    org_id: str = Depends(get_org_id),
):
    """
    Prepare a checkpoint for inference with a model_export job: a LoRA checkpoint's
    adapter is merged into its base model, and a full fine-tune's checkpoint is
    exported. Either way the result is a HuggingFace model directory, which the
    inference container serves. The training job lists its exports in
    ``export_job_ids``.

    Poll the returned job via GET /jobs/{job_id}; on completion its result_path
    points at the model directory.

    A full fine-tune's export waits for the chips, so it is refused with a 409
    while a training job is queued or running; request it again once none is.

    Returns:
        JSONResponse: The export job object with job ID and metadata.

    Raises:
        HTTPException: If the checkpoint is not found or the job cannot start.
    """
    request = AdapterMergeRequest(
        source_job_id=job_id,
        checkpoint_id=checkpoint_id,
    )
    try:
        job_data = await service.create_checkpoint_export_job(request, org_id=org_id)
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return JSONResponse(content=job_data, status_code=201)
