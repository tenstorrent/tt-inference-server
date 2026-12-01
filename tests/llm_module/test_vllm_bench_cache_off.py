# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""The benchmark launcher wrapper gives every request its own cache salt and survives SSE keep-alives."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import types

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


# --- SSE keep-alive comments -------------------------------------------------


class _Vllm013StreamedResponseHandler:
    """vLLM 0.13.0's StreamedResponseHandler, verbatim (vllm/benchmarks/lib/endpoint_request_func.py, Apache-2.0)."""

    def __init__(self):
        self.buffer = ""

    def add_chunk(self, chunk_bytes: bytes) -> list[str]:
        chunk_str = chunk_bytes.decode("utf-8")
        self.buffer += chunk_str

        messages = []

        while "\n\n" in self.buffer:
            message, self.buffer = self.buffer.split("\n\n", 1)
            message = message.strip()
            if message:
                messages.append(message)

        if self.buffer.startswith("data: "):
            message_content = self.buffer.removeprefix("data: ").strip()
            if message_content == "[DONE]":
                messages.append(self.buffer.strip())
                self.buffer = ""
            elif message_content:
                try:
                    json.loads(message_content)
                    messages.append(self.buffer.strip())
                    self.buffer = ""
                except json.JSONDecodeError:
                    pass

        return messages


def _read_stream(handler_cls, chunks, strip_chunks=True):
    """The chat-completions read loop of vLLM 0.13.0: (content deltas, usage completion_tokens).

    ``strip_chunks=False`` is the loop of vLLM 0.33 and later, which keeps the separators.
    """
    handler = handler_cls()
    deltas, usage = 0, None
    for chunk_bytes in chunks:
        if strip_chunks:
            chunk_bytes = chunk_bytes.strip()
        if not chunk_bytes:
            continue
        for message in handler.add_chunk(chunk_bytes):
            if message.startswith(":"):
                continue
            chunk = message.removeprefix("data: ")
            if chunk == "[DONE]":
                continue
            data = json.loads(chunk)
            if data.get("choices"):
                deltas += 1
            elif data.get("usage"):
                usage = data["usage"]["completion_tokens"]
    return deltas, usage


def _event(payload) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


_KEEPALIVE = b":\n\n"
_TOKENS = [_event({"choices": [{"delta": {"content": f"t{i}"}}]}) for i in range(128)]
_USAGE = _event({"choices": [], "usage": {"completion_tokens": 128}})
_DONE = b"data: [DONE]\n\n"
_SAFE = wrapper.keepalive_safe_handler(_Vllm013StreamedResponseHandler)


def test_unpatched_handler_loses_the_answer_after_a_keepalive():
    """The failure itself: one keep-alive before the first token, one event per read."""
    chunks = [_KEEPALIVE, *_TOKENS, _USAGE, _DONE]
    assert _read_stream(_Vllm013StreamedResponseHandler, chunks) == (0, None)


def test_keepalives_before_the_first_token_keep_every_token():
    chunks = [_KEEPALIVE, _KEEPALIVE, _KEEPALIVE, *_TOKENS, _USAGE, _DONE]
    assert _read_stream(_SAFE, chunks) == (128, 128)


def test_keepalive_between_tokens_and_after_an_event_in_the_same_read():
    chunks = [
        _KEEPALIVE,
        *_TOKENS[:10],
        _TOKENS[10] + _KEEPALIVE,
        _KEEPALIVE + _TOKENS[11],
        *_TOKENS[12:],
        _USAGE + _DONE,
    ]
    assert _read_stream(_SAFE, chunks) == (128, 128)


def test_an_event_split_over_two_reads_is_still_joined():
    split = len(_TOKENS[0]) // 2
    chunks = [_KEEPALIVE, _TOKENS[0][:split], _TOKENS[0][split:], *_TOKENS[1:], _USAGE]
    assert _read_stream(_SAFE, chunks) == (128, 128)


def test_a_stream_without_keepalives_is_unchanged():
    chunks = [*_TOKENS, _USAGE, _DONE]
    assert _read_stream(_SAFE, chunks) == _read_stream(
        _Vllm013StreamedResponseHandler, chunks
    )


def test_callers_that_keep_the_separators_are_unaffected():
    chunks = [_KEEPALIVE, *_TOKENS, _KEEPALIVE, _USAGE, _DONE]
    assert _read_stream(_SAFE, chunks, strip_chunks=False) == (128, 128)


def test_patch_stream_handler_swaps_the_class_once_and_skips_modules_without_one():
    module = types.SimpleNamespace(
        StreamedResponseHandler=_Vllm013StreamedResponseHandler
    )
    wrapper.patch_stream_handler(module)
    patched = module.StreamedResponseHandler
    assert issubclass(patched, _Vllm013StreamedResponseHandler)
    wrapper.patch_stream_handler(module)
    assert module.StreamedResponseHandler is patched
    bare = types.SimpleNamespace()
    wrapper.patch_stream_handler(bare)
    assert not hasattr(bare, "StreamedResponseHandler")
