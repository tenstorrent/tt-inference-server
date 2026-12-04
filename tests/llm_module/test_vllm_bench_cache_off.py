# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""The benchmark launcher wrapper: per-request cache salt and SSE fixes."""

import asyncio
import dataclasses
import json
from types import SimpleNamespace

from llm_module import vllm_bench_cache_off as wrapper


@dataclasses.dataclass
class _Input:
    prompt: str
    extra_body: dict | None = None


def test_every_request_gets_a_distinct_salt_including_repeats():
    seen = []

    async def fake_request(request_func_input, session=None, pbar=None):
        seen.append(request_func_input.extra_body["cache_salt"])
        return "ok"

    registry = {"openai-chat": fake_request}
    wrapper.patch_request_funcs(registry)
    inp = _Input(
        prompt="p",
        extra_body={
            "cache_salt": "bench-isl128-osl128-c1-abc",
            "truncate_prompt_tokens": 128,
        },
    )
    for _ in range(
        3
    ):  # the test request and two measured requests with the same prompt/body
        assert asyncio.run(registry["openai-chat"](inp, None, None)) == "ok"
    assert len(set(seen)) == 3
    assert all(s.startswith("bench-isl128-osl128-c1-abc-") for s in seen)
    assert (
        inp.extra_body["cache_salt"] == "bench-isl128-osl128-c1-abc"
    )  # caller's dict untouched


def test_requests_without_a_salt_are_passed_through_unchanged():
    async def fake_request(request_func_input, session=None, pbar=None):
        return request_func_input.extra_body

    registry = {"openai": fake_request}
    wrapper.patch_request_funcs(registry)
    assert asyncio.run(
        registry["openai"](_Input(prompt="p", extra_body={"seed": 42}), None, None)
    ) == {"seed": 42}
    assert asyncio.run(registry["openai"](_Input(prompt="p"), None, None)) is None


def test_patching_is_idempotent():
    async def fake_request(request_func_input, session=None, pbar=None):
        return 1

    registry = {"openai": fake_request}
    wrapper.patch_request_funcs(registry)
    once = registry["openai"]
    wrapper.patch_request_funcs(registry)
    assert registry["openai"] is once


class _UpstreamHandler:
    """vLLM 0.13's StreamedResponseHandler split logic."""

    def __init__(self):
        self.buffer = ""

    def add_chunk(self, chunk_bytes):
        self.buffer += chunk_bytes.decode("utf-8")
        messages = []
        while "\n\n" in self.buffer:
            message, self.buffer = self.buffer.split("\n\n", 1)
            if message.strip():
                messages.append(message.strip())
        if self.buffer.startswith("data: "):
            try:
                json.loads(self.buffer.removeprefix("data: "))
                messages.append(self.buffer.strip())
                self.buffer = ""
            except json.JSONDecodeError:
                pass
        return messages


def _parse(handler, reads):
    # 0.13's chat client strips every read before buffering it.
    return [m for read in reads for m in handler.add_chunk(read.strip())]


def test_keep_alive_read_no_longer_swallows_the_stream():
    token = b'data: {"choices": [{"delta": {"content": "a"}}]}\n\n'
    reads = [b":\n\n", token, token, b"data: [DONE]\n\n"]
    assert _parse(_UpstreamHandler(), reads) == []
    handler = wrapper._skip_comment_reads(_UpstreamHandler)()
    assert _parse(handler, reads) == [token.decode().strip()] * 2


def test_comment_after_an_event_in_one_read_is_dropped():
    token = b'data: {"choices": [{"delta": {"content": "a"}}]}'
    handler = wrapper._skip_comment_reads(_UpstreamHandler)()
    assert _parse(handler, [token + b"\n\n:\n\n", token + b"\n\n"]) == [
        token.decode()
    ] * 2


def test_tokenless_stream_fails():
    async def fake_request(*args, **kwargs):
        return SimpleNamespace(success=True, ttft=0.0, error="")

    output = asyncio.run(wrapper._fail_tokenless(fake_request)())
    assert (output.success, output.error) == (False, "Stream ended without a token")


def test_stream_with_tokens_passes():
    async def fake_request(*args, **kwargs):
        return SimpleNamespace(success=True, ttft=1.5, error="")

    assert asyncio.run(wrapper._fail_tokenless(fake_request)()).success
