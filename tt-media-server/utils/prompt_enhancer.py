# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Prompt enhancers: an outside service that expands a plain prompt into the
structured caption a model was trained on.

GenerationService calls one from ``pre_process``, while the job is still
`queued` and before it reaches a device, so the device never waits on it.
"""

import asyncio
import time
from typing import Any, Awaitable, Callable, Optional, Protocol

import httpx
from config.settings import Settings, get_settings
from telemetry.telemetry_client import prompt_enhancement_call_duration
from utils.job_manager import JobFailure
from utils.logger import TTLogger

logger = TTLogger()

PROMPT_ENHANCEMENT_ERROR = "prompt_enhancement_error"

# The job messages clients see. They don't name the service behind the enhancer.
REJECTED = "The prompt enhancer rejected the prompt."
UNAVAILABLE = "The prompt enhancer is unavailable. Resubmit later."
UNUSABLE = "The prompt enhancer returned an unusable caption. Resubmit."

# Longest wait before a retry, whatever Retry-After asks for.
_MAX_RETRY_DELAY_SECONDS = 30.0


class PromptEnhancementError(JobFailure):
    """Fails the job with `prompt_enhancement_error`."""

    def __init__(self, message: str) -> None:
        super().__init__(PROMPT_ENHANCEMENT_ERROR, message)


class PromptEnhancer(Protocol):
    async def enhance(self, prompt: str, aspect_ratio: str, images: list[str]) -> Any:
        """The service's caption for ``prompt`` at ``aspect_ratio``, with the
        request's reference ``images`` (data URIs, in order;
        empty for text to image), unvalidated; the request model checks it."""
        ...


class _RetryingEnhancer:
    """An enhancer behind HTTP: timeouts, 429 and 5xx are retried with a
    backoff; any other error fails at once."""

    # Statuses that mean the prompt can never be enhanced.
    _REJECTED_STATUSES: tuple[int, ...] = ()
    # The setting holding the key, named when the service refuses it.
    _KEY_SETTING = ""

    def __init__(
        self,
        *,
        url: str,
        timeout_seconds: float,
        max_in_flight: int,
        max_retries: int,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._url = url
        self._timeout = timeout_seconds
        self._max_in_flight = max_in_flight
        self._max_retries = max_retries
        self._transport = transport
        self._sleep = sleep
        # Per event loop, as utils.media_downloader does: tests run several.
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._client: Optional[httpx.AsyncClient] = None
        self._semaphore: Optional[asyncio.Semaphore] = None

    def _loop_state(self) -> tuple[httpx.AsyncClient, asyncio.Semaphore]:
        loop = asyncio.get_running_loop()
        if self._loop is not loop or self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                transport=self._transport,
                headers={"User-Agent": "tt-media-server"},
            )
            self._semaphore = asyncio.Semaphore(self._max_in_flight)
            self._loop = loop
        return self._client, self._semaphore

    def _headers(self) -> dict[str, str]:
        raise NotImplementedError

    def _caption(self, body: Any) -> Any:
        """The caption in a 200's JSON body; None when it has none."""
        raise NotImplementedError

    async def _post(self, body: dict) -> Any:
        client, semaphore = self._loop_state()
        for attempt in range(self._max_retries + 1):
            async with semaphore:
                start = time.monotonic()
                outcome, delay, result = await self._call(client, body)
                prompt_enhancement_call_duration.labels(outcome=outcome).observe(
                    time.monotonic() - start
                )
            if outcome == "ok":
                return result
            if delay is None or attempt == self._max_retries:
                logger.warning(
                    f"Prompt enhancer failed after {attempt + 1} call(s): {outcome}"
                )
                raise PromptEnhancementError(
                    REJECTED if outcome == "rejected" else UNAVAILABLE
                )
            logger.info(
                f"Prompt enhancer call {attempt + 1} failed ({outcome}); "
                f"retrying in {delay:.1f} s"
            )
            await self._sleep(delay)
        raise AssertionError("unreachable")

    async def _call(
        self, client: httpx.AsyncClient, body: dict
    ) -> tuple[str, Optional[float], Any]:
        """(outcome, delay before a retry or None to give up, caption)."""
        backoff = None
        try:
            response = await client.post(
                self._url,
                json=body,
                headers=self._headers(),
                timeout=self._timeout,
            )
        except httpx.TimeoutException:
            return "timeout", self._backoff(), None
        except httpx.TransportError:
            return "transport_error", self._backoff(), None

        status = response.status_code
        if status == 200:
            try:
                return "ok", None, self._caption(response.json())
            except (ValueError, AttributeError):
                # Not JSON, or not an object: unusable like a bad caption.
                return "ok", None, None
        if status in self._REJECTED_STATUSES:
            return "rejected", backoff, None
        if status in (401, 403):
            # The deployment's key, not the request: needs an operator.
            logger.error(
                f"Prompt enhancer: the API key was refused (HTTP {status}); "
                f"check {self._KEY_SETTING}"
            )
            return "auth_error", backoff, None
        if status == 429:
            return "rate_limited", self._retry_after(response), None
        if status >= 500:
            return "server_error", self._retry_after(response), None
        return "other_error", backoff, None

    def _backoff(self) -> float:
        return 1.0

    def _retry_after(self, response: httpx.Response) -> float:
        try:
            seconds = float(response.headers.get("Retry-After", ""))
        except ValueError:
            return self._backoff()
        return min(max(seconds, 0.0), _MAX_RETRY_DELAY_SECONDS)


class IdeogramMagicPrompt(_RetryingEnhancer):
    """Ideogram's hosted magic-prompt API, for Ideogram 4.

    ``POST {url}`` with ``{"text_prompt", "aspect_ratio": "WxH"}`` returns
    ``{"json_prompt": {...}, "aspect_ratio": ...}``. 400 and 422 reject the
    prompt.
    """

    _REJECTED_STATUSES = (400, 422)
    _KEY_SETTING = "IDEOGRAM_API_KEY"

    def __init__(self, *, api_key: str, **kwargs) -> None:
        if not api_key:
            raise ValueError(
                "The Ideogram prompt enhancer needs IDEOGRAM_API_KEY; set it, or "
                "unset IDEOGRAM_MAGIC_PROMPT_URL to turn it off"
            )
        super().__init__(**kwargs)
        self._api_key = api_key

    async def enhance(self, prompt: str, aspect_ratio: str, images: list[str]) -> Any:
        """``aspect_ratio`` is "W:H". The API takes no images, so ``images``
        is ignored: an edit's caption is written from the text alone."""
        return await self._post(
            {"text_prompt": prompt, "aspect_ratio": aspect_ratio.replace(":", "x")}
        )

    def _headers(self) -> dict[str, str]:
        return {"Api-Key": self._api_key}

    def _caption(self, body: Any) -> Any:
        return body.get("json_prompt")


class MagicPromptService(_RetryingEnhancer):
    """A magic-prompt service for Ideogram 4.6 that is shown the reference
    images, as the reference code's magic prompt is.

    ``POST {url}`` with ``{"prompt", "aspect_ratio", "images"}`` returns
    ``{"caption": "<JSON caption>", ...}``; ``aspect_ratio`` is "W:H" or
    "adaptive", ``images`` data URIs or https URLs. 422 rejects the prompt;
    503 means the LLM behind it is down.
    """

    _REJECTED_STATUSES = (422,)
    _KEY_SETTING = "MAGIC_PROMPT_API_KEY"

    def __init__(self, *, api_key: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._api_key = api_key

    async def enhance(self, prompt: str, aspect_ratio: str, images: list[str]) -> Any:
        body = {"prompt": prompt, "aspect_ratio": aspect_ratio}
        if images:
            body["images"] = images
        return await self._post(body)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

    def _caption(self, body: Any) -> Any:
        caption = body.get("caption")
        return caption if isinstance(caption, str) else None


# A request's PROMPT_ENHANCER: (client, the setting holding its key).
_ENHANCERS: dict[str, tuple[type[_RetryingEnhancer], str]] = {
    "ideogram-api": (IdeogramMagicPrompt, "ideogram_api_key"),
    "magic-prompt": (MagicPromptService, "magic_prompt_api_key"),
}

_enhancers: dict[str, PromptEnhancer] = {}


def get_prompt_enhancer(
    name: str, settings: Optional[Settings] = None
) -> Optional[PromptEnhancer]:
    """The enhancer for the format a request's ``PROMPT_ENHANCER`` names, at
    ``IDEOGRAM_MAGIC_PROMPT_URL``, or None when that is unset.

    Raises ValueError when the format needs a key the deployment lacks, so a
    misconfigured deployment fails at startup rather than on its first request.
    """
    settings = settings or get_settings()
    if not settings.ideogram_magic_prompt_url:
        return None
    if name not in _enhancers:
        cls, key = _ENHANCERS[name]
        _enhancers[name] = cls(
            api_key=getattr(settings, key).get_secret_value(),
            url=settings.ideogram_magic_prompt_url,
            timeout_seconds=settings.prompt_enhancer_timeout_seconds,
            max_in_flight=settings.prompt_enhancer_max_in_flight,
            max_retries=settings.prompt_enhancer_max_retries,
        )
    return _enhancers[name]
