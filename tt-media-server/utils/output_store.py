# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Publishes generation outputs to S3-compatible storage when `output_store`
is `s3`, and signs the URLs clients download them by."""

import os
import time
from functools import lru_cache
from pathlib import Path

from config.settings import settings
from telemetry.telemetry_client import output_upload_bytes, output_upload_duration

# SigV4 presigned URLs live at most 7 days.
MAX_URL_EXPIRY_SECONDS = 7 * 24 * 3600


def enabled() -> bool:
    return settings.output_store == "s3"


def check_settings() -> None:
    """Raise ValueError for a configuration that would fail on the first job."""
    if not enabled():
        return
    if not settings.s3_bucket:
        raise ValueError("output_store is s3 but s3_bucket is not set")
    if not 1 <= settings.s3_url_expiry_seconds <= MAX_URL_EXPIRY_SECONDS:
        raise ValueError(
            f"s3_url_expiry_seconds must be 1 to {MAX_URL_EXPIRY_SECONDS}, "
            f"not {settings.s3_url_expiry_seconds}"
        )
    if settings.s3_max_attempts < 1:
        raise ValueError("s3_max_attempts must be at least 1")


def object_key(job_id: str, file_name: str) -> str:
    prefix = settings.s3_prefix.strip("/")
    return f"{prefix}/{job_id}/{file_name}" if prefix else f"{job_id}/{file_name}"


def region() -> str:
    """The region requests are signed for. A presigned URL signed for another
    region than the bucket's is refused, so it is never left to boto3."""
    return (
        settings.s3_region
        or os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
        or "us-east-1"
    )


@lru_cache(maxsize=1)
def _client():
    # Imported here: a deployment with the local store never loads boto3.
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint_url or None,
        region_name=region(),
        config=Config(
            signature_version="s3v4",
            # total_max_attempts counts the first try; max_attempts would not.
            retries={
                "total_max_attempts": settings.s3_max_attempts,
                "mode": "standard",
            },
            s3={"addressing_style": settings.s3_addressing_style},
        ),
    )


def upload(path: Path, job_id: str, content_type: str) -> str:
    """Copy one output file to the bucket; returns its object key."""
    key = object_key(job_id, path.name)
    started = time.monotonic()
    outcome = "failure"
    try:
        _client().upload_file(
            str(path),
            settings.s3_bucket,
            key,
            ExtraArgs={"ContentType": content_type},
        )
        outcome = "success"
    finally:
        output_upload_duration.labels(
            model_type=settings.model_runner, outcome=outcome
        ).observe(time.monotonic() - started)
    output_upload_bytes.labels(model_type=settings.model_runner).inc(
        path.stat().st_size
    )
    return key


def presigned_url(key: str) -> str:
    """A GET URL for the object, signed locally: no call to the store."""
    return _client().generate_presigned_url(
        "get_object",
        Params={"Bucket": settings.s3_bucket, "Key": key},
        ExpiresIn=settings.s3_url_expiry_seconds,
    )
