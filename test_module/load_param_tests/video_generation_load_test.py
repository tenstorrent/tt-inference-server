# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

import asyncio
import logging
import time
from typing import TYPE_CHECKING

import aiohttp
from report_module.schema import Block

from .._test_common import BaseTest, HardwareRequirement, TestConfig
from .._test_common.video_generation_routing import (
    VIDEO_GENERATION_I2V_SUBMIT_ENDPOINT,
    build_video_generation_payload,
    is_i2v_video_model,
    uses_generations_api,
)

if TYPE_CHECKING:
    from ..context import MediaContext

# Set up logging
logger = logging.getLogger(__name__)

payload = {
    "prompt": "A beautiful sunset over a mountain landscape with vibrant colors, cinematic quality, smooth camera movement",
    "negative_prompt": "blurry, low quality, distorted, shaky",
    "num_inference_steps": 20,
    "seed": 42,
}

headers = {
    "accept": "application/json",
    "Content-Type": "application/json",
    "Authorization": "Bearer your-secret-key",
}


class VideoGenerationLoadTest(BaseTest):
    KIND = "video_generation_load"
    TASK_TYPE = "video"
    HARDWARE_REQUIREMENT = HardwareRequirement.FULL_BOARD

    async def _run_specific_test_async(self):
        self.url = f"{self.base_url}/v1/videos/generations"
        # The I2V variants submit to their own route; their jobs live under self.url.
        self.submit_url = self.url
        self.payload = payload
        model_name = self.ctx.model_spec.hf_model_repo if self.ctx else ""
        if is_i2v_video_model(model_name) and not uses_generations_api(model_name):
            self.submit_url = f"{self.base_url}/{VIDEO_GENERATION_I2V_SUBMIT_ENDPOINT}"
        logger.info(self.targets)
        num_concurrent_requests = self._get_num_concurrent_requests(default=1)
        video_generation_target_time = self.targets.get(
            "video_generation_target_time", 480
        )
        self.poll_timeout = self.targets.get("poll_timeout", 700)
        num_inference_steps = self.targets.get("num_inference_steps", 20)

        payload["num_inference_steps"] = num_inference_steps
        if self.submit_url != self.url:
            self.payload = build_video_generation_payload(
                prompt=payload["prompt"],
                num_inference_steps=num_inference_steps,
                model_name=model_name,
                device=self.ctx.model_spec.device_type,
            )

        (
            requests_duration,
            average_duration,
        ) = await self.test_concurrent_video_generation(
            batch_size=num_concurrent_requests
        )

        return {
            "requests_duration": requests_duration,
            "average_duration": average_duration,
            "target_time": video_generation_target_time,
            "num_concurrent_requests": num_concurrent_requests,
            "success": requests_duration <= video_generation_target_time,
        }

    async def poll_video_status(self, session, job_id, timeout=700):
        """
        Poll the video generation job status until it's completed or failed.

        Args:
            session: aiohttp client session
            job_id: The video job ID to poll
            timeout: Maximum time to wait in seconds (default 9 minutes)

        Returns:
            dict: Final job status response

        Raises:
            Exception: If job fails or times out
        """
        status_url = f"{self.url}/{job_id}"
        start_time = time.perf_counter()
        poll_interval = 5  # Poll every 5 seconds

        while True:
            elapsed = time.perf_counter() - start_time
            if elapsed > timeout:
                raise Exception(
                    f"Video generation timed out after {timeout}s for job {job_id}"
                )

            async with session.get(status_url, headers=headers) as response:
                if response.status != 200:
                    raise Exception(
                        f"Failed to get job status: {response.status} {response.reason}"
                    )

                data = await response.json()
                status = data.get("status")

                logger.info(f"Job {job_id}: status={status}, elapsed={elapsed:.1f}s")

                if status == "completed":
                    return data
                elif status == "failed":
                    raise Exception(f"Video generation failed for job {job_id}: {data}")
                elif status in ("in_progress", "queued"):
                    await asyncio.sleep(poll_interval)
                else:
                    raise Exception(f"Unknown status '{status}' for job {job_id}")

    async def delete_video_job(self, session, job_id):
        """Delete a finished job and check it is gone.

        Servers that predate ``DELETE /v1/videos/generations/{job_id}`` answer
        405; that is logged and skipped so older images still benchmark.
        """
        job_url = f"{self.url}/{job_id}"
        async with session.delete(job_url, headers=headers) as response:
            if response.status == 405:
                logger.warning(
                    f"Job {job_id}: server has no DELETE endpoint; skipping delete check"
                )
                return
            if response.status != 200:
                raise Exception(
                    f"Failed to delete job {job_id}: {response.status} {response.reason}"
                )
            data = await response.json()
            if data.get("deleted") is not True:
                raise Exception(f"Unexpected delete response for job {job_id}: {data}")

        async with session.get(job_url, headers=headers) as response:
            if response.status != 404:
                raise Exception(
                    f"Job {job_id} still present after delete: {response.status}"
                )
        logger.info(f"Job {job_id}: deleted")

    async def test_concurrent_video_generation(self, batch_size):
        async def timed_request(session, index):
            logger.info(f"Starting request {index}")
            try:
                start = time.perf_counter()

                # Step 1: Submit video generation job
                async with session.post(
                    self.submit_url, json=self.payload, headers=headers
                ) as response:
                    if response.status != 202:
                        raise Exception(
                            f"Failed to submit job: {response.status} {response.reason}"
                        )

                    job_data = await response.json()
                    job_id = job_data.get("id")

                    if not job_id:
                        raise Exception(f"No job ID returned: {job_data}")

                    logger.info(
                        f"[{index}] Job submitted: {job_id}, Status: {job_data.get('status')}"
                    )

                # Step 2: Poll until completion
                await self.poll_video_status(session, job_id, timeout=self.poll_timeout)

                duration = time.perf_counter() - start
                logger.info(f"[{index}] Completed in {duration:.2f}s")

                # Step 3: Delete the finished job (outside the timed window)
                await self.delete_video_job(session, job_id)
                return duration

            except Exception as e:
                duration = time.perf_counter() - start
                logger.info(f"[{index}] Error after {duration:.2f}s: {e}")
                raise

        # Single run (no warmup)
        session_timeout = aiohttp.ClientTimeout(
            total=800
        )  # ~13 minute timeout for session
        async with aiohttp.ClientSession(
            headers=headers, timeout=session_timeout
        ) as session:
            tasks = [timed_request(session, i + 1) for i in range(batch_size)]
            results = await asyncio.gather(*tasks)
            requests_duration = max(results)
            total_duration = sum(results)
            avg_duration = total_duration / batch_size

        logger.info(f"\n🚀 Time taken for individual concurrent requests : {results}")
        logger.info(
            f"\n🚀 Total time for {batch_size} concurrent requests: {requests_duration:.2f}s"
        )
        logger.info(
            f"🚀 Avg time for {batch_size} concurrent requests: {avg_duration:.2f}s"
        )

        return requests_duration, avg_duration


def run_video_generation_load(
    ctx: "MediaContext", targets: dict | None = None
) -> Block:
    """Run :class:`VideoGenerationLoadTest` under ``ctx`` and return its Block."""
    test_config = TestConfig(
        {
            "timeout": 1800,
            "retry_attempts": 1,
            "retry_delay": 10,
            "break_on_failure": False,
        }
    )
    return VideoGenerationLoadTest(test_config, targets or {}, ctx=ctx).run_tests()
