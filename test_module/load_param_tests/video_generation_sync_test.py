# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Synchronous video generation on the C++ server.

``POST /v1/videos/generations?async=false`` (``/v1/videos/generations/i2v`` for an
image-to-video model) keeps the request open until the video is made and answers
with the mp4 itself: no job to poll. Every other video test submits a job and
polls it, so this is the only one that covers the synchronous path.

The C++ server has it per request. The Python media server answers synchronously
only when it was started with ``USE_ASYNC_VIDEO=False`` (server-wide, and it ignores
``?async=false``): the ``-PythonSync`` catalog variants set it in their ``env_vars``.
On a Python server started the usual way, and on any server that is neither, the test
reports NA instead of a failure.

The report has ``server`` (``cpp`` or ``python``), ``num_inference_steps`` and
``elapsed_seconds``, so the 40 step runs can be put next to the async benchmark of the
same model (``ttft``) and to each other.
"""

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

import aiohttp
import requests
from report_module.schema import Block

from .._test_common import (
    BaseTest,
    HardwareRequirement,
    NotApplicable,
    TestConfig,
    _load_fixture_image_base64,
    is_i2v_video_model,
)

if TYPE_CHECKING:
    from ..context import MediaContext

logger = logging.getLogger(__name__)

T2V_PATH = "/v1/videos/generations"
I2V_PATH = "/v1/videos/generations/i2v"

DEFAULT_NUM_INFERENCE_STEPS = 4
DEFAULT_REQUEST_TIMEOUT_SECONDS = 1200
CPP_SERVER_METRICS_PREFIX = "tt_video_"
FALSE_VALUES = ("0", "false", "no", "off")

HTTP_OK = 200

_HEADERS = {
    "accept": "video/mp4",
    "Content-Type": "application/json",
    "Authorization": "Bearer your-secret-key",
}


def is_mp4(body: bytes) -> bool:
    """True when ``body`` starts like an MP4: a box whose type is ``ftyp``."""
    return len(body) > 8 and body[4:8] == b"ftyp"


def sync_request(model_name: str, steps: int) -> tuple[str, dict]:
    """The path and body of a synchronous request for ``model_name``."""
    payload = {
        "prompt": "A red ball rolling across a green field, cinematic, smooth motion",
        "negative_prompt": "blurry, low quality, distorted",
        "num_inference_steps": steps,
        "seed": 42,
    }
    if is_i2v_video_model(model_name):
        payload["image_prompts"] = [
            {"image": _load_fixture_image_base64(), "frame_pos": 0}
        ]
        return I2V_PATH, payload
    return T2V_PATH, payload


class VideoGenerationSyncTest(BaseTest):
    KIND = "video_generation_sync"
    TASK_TYPE = "video"
    HARDWARE_REQUIREMENT = HardwareRequirement.FULL_BOARD

    """The synchronous path answers 200 with an mp4 and no job."""

    def _is_cpp_server(self) -> bool:
        try:
            response = requests.get(f"{self.base_url}/metrics", timeout=10)
        except Exception as e:  # noqa: BLE001 - no /metrics means not the C++ server
            logger.info(f"No /metrics to read: {e}")
            return False
        return response.status_code == HTTP_OK and any(
            line.startswith(CPP_SERVER_METRICS_PREFIX)
            for line in response.text.splitlines()
        )

    def _python_sync(self) -> bool:
        """The served model's spec starts the Python server with USE_ASYNC_VIDEO off."""
        spec = getattr(self.ctx, "model_spec", None)
        env_vars = getattr(spec, "env_vars", None) or {}
        return str(env_vars.get("USE_ASYNC_VIDEO", "")).lower() in FALSE_VALUES

    async def _run_specific_test_async(self):
        if self._is_cpp_server():
            server = "cpp"
        elif self._python_sync():
            server = "python"
        else:
            raise NotApplicable(
                "synchronous generation is a C++ server feature (?async=false), or a "
                "Python server started with USE_ASYNC_VIDEO=False; this server is "
                "neither (no tt_video_* metrics, USE_ASYNC_VIDEO not off in the spec)"
            )

        timeout = self.targets.get("request_timeout", DEFAULT_REQUEST_TIMEOUT_SECONDS)
        steps = self.targets.get("num_inference_steps", DEFAULT_NUM_INFERENCE_STEPS)
        model_name = self.ctx.model_spec.model_name if self.ctx is not None else ""
        path, payload = sync_request(model_name, steps)
        url = f"{self.base_url}{path}?async=false"
        logger.info(f"Synchronous request to {url} ({steps} steps, {server} server)")

        started = time.perf_counter()
        async with aiohttp.ClientSession(
            headers=_HEADERS, timeout=aiohttp.ClientTimeout(total=timeout)
        ) as session:
            async with session.post(url, json=payload) as response:
                body = await response.read()
                elapsed = time.perf_counter() - started
                status = response.status
                content_type = response.headers.get("Content-Type", "")

        if status != HTTP_OK:
            logger.error(f"sync request failed: status={status} body={body[:300]!r}")
            return {
                "success": False,
                "reason": "status",
                "status": status,
                "server": server,
            }
        if not is_mp4(body):
            logger.error(f"sync reply is not an mp4: {content_type} {body[:80]!r}")
            return {
                "success": False,
                "reason": "not_mp4",
                "content_type": content_type,
                "size_bytes": len(body),
                "server": server,
            }

        out_dir = Path("/tmp/videos")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "sync_generation.mp4"
        out_path.write_bytes(body)
        logger.info(f"Synchronous video {len(body)} bytes in {elapsed:.1f}s")
        return {
            "success": True,
            "file_path": str(out_path),
            "file_size_bytes": len(body),
            "content_type": content_type,
            "elapsed_seconds": elapsed,
            "num_inference_steps": steps,
            "server": server,
            "steps_per_second": steps / elapsed if elapsed > 0 else None,
        }


def run_video_generation_sync(
    ctx: "MediaContext", targets: dict | None = None
) -> Block:
    """Run :class:`VideoGenerationSyncTest` under ``ctx`` and return its Block."""
    test_config = TestConfig(
        {
            "timeout": 1800,
            "retry_attempts": 1,
            "retry_delay": 10,
            "break_on_failure": False,
        }
    )
    return VideoGenerationSyncTest(test_config, targets or {}, ctx=ctx).run_tests()
