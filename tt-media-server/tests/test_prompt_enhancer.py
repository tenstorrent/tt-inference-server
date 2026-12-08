# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Unit tests for the Ideogram 4 and 4.6 prompt enhancers' clients, against
mocks of the hosted magic-prompt API and of a magic-prompt service."""

import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr
from utils.prompt_enhancer import (
    REJECTED,
    UNAVAILABLE,
    IdeogramMagicPrompt,
    MagicPromptService,
    PromptEnhancementError,
    Settings,
    get_prompt_enhancer,
)

_URL = "https://enhancer.test/v1/ideogram-v4/magic-prompt"
_CAPTION = {"compositional_deconstruction": {"background": "b", "elements": []}}
_SERVICE_URL = "http://enhancer.test:8100/v1/ideogram46/upsample"
_IMAGES = ["data:image/png;base64,iVBORw0KGgo=", "data:image/jpeg;base64,/9j/4AAQ"]


def _enhancer(*responses, max_retries=2, cls=IdeogramMagicPrompt, api_key="test-key"):
    """An enhancer whose calls get ``responses`` in turn: an httpx.Response,
    or an exception to raise. Returns (enhancer, calls, sleeps)."""
    responses = list(responses)
    calls, sleeps = [], []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    async def sleep(seconds):
        sleeps.append(seconds)

    enhancer = cls(
        api_key=api_key,
        url=_SERVICE_URL if cls is MagicPromptService else _URL,
        timeout_seconds=5,
        max_in_flight=2,
        max_retries=max_retries,
        transport=httpx.MockTransport(handler),
        sleep=sleep,
    )
    return enhancer, calls, sleeps


def _ok(caption=_CAPTION):
    return httpx.Response(200, json={"json_prompt": caption, "aspect_ratio": "16x9"})


async def test_sends_the_prompt_and_ratio_and_returns_the_caption():
    enhancer, calls, _ = _enhancer(_ok())
    assert await enhancer.enhance("a cat", "16:9", []) == _CAPTION
    (request,) = calls
    assert str(request.url) == _URL
    assert request.headers["Api-Key"] == "test-key"
    assert json.loads(request.content) == {
        "text_prompt": "a cat",
        "aspect_ratio": "16x9",
    }


async def test_the_hosted_api_ignores_the_images():
    enhancer, calls, _ = _enhancer(_ok())
    assert await enhancer.enhance("add a hat", "3:2", _IMAGES) == _CAPTION
    (request,) = calls
    assert json.loads(request.content) == {
        "text_prompt": "add a hat",
        "aspect_ratio": "3x2",
    }


async def test_retries_429_after_retry_after():
    enhancer, calls, sleeps = _enhancer(
        httpx.Response(429, headers={"Retry-After": "3"}), _ok()
    )
    assert await enhancer.enhance("a cat", "1:1", []) == _CAPTION
    assert len(calls) == 2
    assert sleeps == [3.0]


async def test_retry_after_is_capped():
    enhancer, _, sleeps = _enhancer(
        httpx.Response(503, headers={"Retry-After": "600"}), _ok()
    )
    await enhancer.enhance("a cat", "1:1", [])
    assert sleeps == [30.0]


async def test_gives_up_after_the_retries():
    enhancer, calls, sleeps = _enhancer(
        httpx.ReadTimeout("slow"),
        httpx.Response(500),
        httpx.ConnectError("down"),
        max_retries=2,
    )
    with pytest.raises(PromptEnhancementError, match="unavailable") as error:
        await enhancer.enhance("a cat", "1:1", [])
    assert error.value.code == "prompt_enhancement_error"
    assert str(error.value) == UNAVAILABLE
    assert len(calls) == 3
    assert len(sleeps) == 2


@pytest.mark.parametrize(
    ("status", "message"), [(400, REJECTED), (401, UNAVAILABLE), (404, UNAVAILABLE)]
)
async def test_other_errors_fail_at_once(status, message):
    enhancer, calls, sleeps = _enhancer(httpx.Response(status))
    with pytest.raises(PromptEnhancementError) as error:
        await enhancer.enhance("a cat", "1:1", [])
    assert str(error.value) == message
    assert len(calls) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "response",
    [httpx.Response(200, text="not json"), httpx.Response(200, json=["a list"])],
)
async def test_a_malformed_body_is_no_caption(response):
    enhancer, _, _ = _enhancer(response)
    assert await enhancer.enhance("a cat", "1:1", []) is None


def test_needs_a_key():
    with pytest.raises(ValueError, match="IDEOGRAM_API_KEY"):
        IdeogramMagicPrompt(
            api_key="", url=_URL, timeout_seconds=5, max_in_flight=1, max_retries=0
        )


def _service(*responses, **kwargs):
    return _enhancer(*responses, cls=MagicPromptService, **kwargs)


def _caption_response():
    return httpx.Response(
        200, json={"caption": json.dumps(_CAPTION), "brief": None, "seconds": 2.4}
    )


async def test_service_sends_the_prompt_ratio_and_images_and_returns_the_caption():
    enhancer, calls, _ = _service(_caption_response(), api_key="")
    assert await enhancer.enhance("add a hat", "adaptive", _IMAGES) == json.dumps(
        _CAPTION
    )
    (request,) = calls
    assert str(request.url) == _SERVICE_URL
    assert "Authorization" not in request.headers
    assert json.loads(request.content) == {
        "prompt": "add a hat",
        "aspect_ratio": "adaptive",
        "images": _IMAGES,
    }


async def test_service_omits_no_images_and_sends_the_bearer_key():
    enhancer, calls, _ = _service(_caption_response(), api_key="front-key")
    await enhancer.enhance("a cat", "16:9", [])
    (request,) = calls
    assert request.headers["Authorization"] == "Bearer front-key"
    assert json.loads(request.content) == {"prompt": "a cat", "aspect_ratio": "16:9"}


@pytest.mark.parametrize(
    ("status", "message"), [(422, REJECTED), (401, UNAVAILABLE), (403, UNAVAILABLE)]
)
async def test_service_errors_that_fail_at_once(status, message):
    enhancer, calls, sleeps = _service(
        httpx.Response(status, json={"error": "no"}), api_key=""
    )
    with pytest.raises(PromptEnhancementError) as error:
        await enhancer.enhance("a cat", "1:1", [])
    assert str(error.value) == message
    assert len(calls) == 1
    assert sleeps == []


async def test_service_503_is_retried_then_unavailable():
    enhancer, calls, sleeps = _service(
        httpx.Response(503, json={"error": "LLM down"}),
        httpx.Response(503, headers={"Retry-After": "2"}),
        httpx.Response(503),
        api_key="",
        max_retries=2,
    )
    with pytest.raises(PromptEnhancementError) as error:
        await enhancer.enhance("a cat", "1:1", [])
    assert str(error.value) == UNAVAILABLE
    assert len(calls) == 3
    assert sleeps == [1.0, 2.0]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, json={"brief": None}),
        httpx.Response(200, json={"caption": {"not": "a string"}}),
        httpx.Response(200, json=["a list"]),
        httpx.Response(200, text="not json"),
    ],
)
async def test_service_body_without_a_caption_is_unusable(response):
    enhancer, _, _ = _service(response, api_key="")
    assert await enhancer.enhance("a cat", "1:1", []) is None


def _settings(url, ideogram_api_key="hosted-key"):
    return SimpleNamespace(
        ideogram_magic_prompt_url=url,
        ideogram_api_key=SecretStr(ideogram_api_key),
        magic_prompt_api_key=SecretStr(""),
        prompt_enhancer_timeout_seconds=5,
        prompt_enhancer_max_in_flight=1,
        prompt_enhancer_max_retries=0,
    )


@pytest.mark.parametrize("name", ["ideogram-api", "magic-prompt"])
def test_no_url_is_no_enhancer(monkeypatch, name):
    monkeypatch.setattr("utils.prompt_enhancer._enhancers", {})
    assert get_prompt_enhancer(name, _settings("", ideogram_api_key="")) is None


@pytest.mark.parametrize(
    ("name", "cls"),
    [("ideogram-api", IdeogramMagicPrompt), ("magic-prompt", MagicPromptService)],
)
def test_the_url_turns_on_the_format_the_request_names(monkeypatch, name, cls):
    monkeypatch.setattr("utils.prompt_enhancer._enhancers", {})
    enhancer = get_prompt_enhancer(name, _settings(_SERVICE_URL))
    assert type(enhancer) is cls
    assert enhancer._url == _SERVICE_URL
    assert get_prompt_enhancer(name, _settings(_SERVICE_URL)) is enhancer


def test_ideogram_api_with_a_url_and_no_key_fails(monkeypatch):
    monkeypatch.setattr("utils.prompt_enhancer._enhancers", {})
    with pytest.raises(ValueError, match="IDEOGRAM_API_KEY"):
        get_prompt_enhancer("ideogram-api", _settings(_URL, ideogram_api_key=""))


def test_magic_prompt_needs_no_key(monkeypatch):
    monkeypatch.setattr("utils.prompt_enhancer._enhancers", {})
    settings = _settings(_SERVICE_URL, ideogram_api_key="")
    assert type(get_prompt_enhancer("magic-prompt", settings)) is MagicPromptService


def test_the_url_is_the_only_switch():
    assert Settings.model_fields["ideogram_magic_prompt_url"].default == ""
    assert "ideogram_prompt_enhancer" not in Settings.model_fields
