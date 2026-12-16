# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""The benchmark launcher wrapper gives every request its own cache salt and survives SSE keep-alives."""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import json

import pytest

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


# --- Streamed reads, cut anywhere, with SSE keep-alive comments -------------------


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


class _StockReader:
    """Stands in for aiohttp's StreamReader: ``iter_any()`` yields the reads one by one."""

    def __init__(self, reads):
        self._reads = reads

    async def iter_any(self):
        for read in self._reads:
            yield read


class _PatchedReader(_StockReader):
    """The same reader once the wrapper has patched it (a patch is per class)."""


wrapper.patch_chunk_iterator(_PatchedReader)


async def _read_stream(reader, strip_chunks=True):
    """The chat-completions read loop of vLLM 0.13.0: (content deltas, usage completion_tokens).

    ``strip_chunks=False`` is the loop of vLLM 0.33 and later, which keeps the separators.
    """
    handler = _Vllm013StreamedResponseHandler()
    deltas, usage = 0, None
    async for chunk_bytes in reader.iter_any():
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


def _token_event(i: int) -> bytes:
    return _event({"choices": [{"delta": {"content": f"t{i}"}}]})


def _usage_event(tokens: int) -> bytes:
    return _event({"choices": [], "usage": {"completion_tokens": tokens}})


_KEEPALIVE = b":\n\n"
_TOKENS = [_token_event(i) for i in range(128)]
_USAGE = _usage_event(128)
_DONE = b"data: [DONE]\n\n"
_PINGS = {
    "no-ping": b"",
    "empty-ping": _KEEPALIVE,
    "text-ping": b": keep-alive\n\n",
}


def _stream(tokens: int, ping: bytes) -> bytes:
    """A streamed answer with a ping in front of every event, then the usage and [DONE]."""
    events = [_token_event(i) for i in range(tokens)]
    return b"".join(ping + e for e in events) + ping + _usage_event(tokens) + _DONE


def _cuts(stream: bytes, cuts: int):
    """Every way to cut ``stream`` into ``cuts + 1`` consecutive reads."""
    for positions in itertools.combinations(range(1, len(stream)), cuts):
        edges = (0, *positions, len(stream))
        yield [stream[a:b] for a, b in zip(edges, edges[1:])]


def _assert_every_cut_keeps_every_token(ping: bytes, tokens: int, cuts: int):
    stream = _stream(tokens, ping)

    async def check():
        for reads in _cuts(stream, cuts):
            result = await _read_stream(_PatchedReader(reads))
            assert result == (tokens, tokens), reads

    asyncio.run(check())


def test_stock_vllm_loses_the_answer_after_a_lone_keepalive():
    """The failure itself: a keep-alive read on its own, then one event per read."""
    reads = [_KEEPALIVE, *_TOKENS, _USAGE, _DONE]
    assert asyncio.run(_read_stream(_StockReader(reads))) == (0, None)


def test_keepalives_before_the_first_token_keep_every_token():
    reads = [_KEEPALIVE, _KEEPALIVE, _KEEPALIVE, *_TOKENS, _USAGE, _DONE]
    assert asyncio.run(_read_stream(_PatchedReader(reads))) == (128, 128)


def test_keepalive_between_tokens_and_after_an_event_in_the_same_read():
    reads = [
        _KEEPALIVE,
        *_TOKENS[:10],
        _TOKENS[10] + _KEEPALIVE,
        _KEEPALIVE + _TOKENS[11],
        *_TOKENS[12:],
        _USAGE + _DONE,
    ]
    assert asyncio.run(_read_stream(_PatchedReader(reads))) == (128, 128)


def test_an_event_cut_just_before_a_colon_keeps_its_tokens():
    """A read that starts at a ':' inside an unfinished event is not a comment."""
    event = _TOKENS[0]
    cut = event.index(b'"content"') + len(b'"content"')  # the colon after the key
    reads = [event[:cut], event[cut:], *_TOKENS[1:], _USAGE, _DONE]
    assert asyncio.run(_read_stream(_PatchedReader(reads))) == (128, 128)

    cut = len(b"data")  # the colon of the "data:" prefix
    reads = [event[:cut], event[cut:], *_TOKENS[1:], _USAGE, _DONE]
    assert asyncio.run(_read_stream(_PatchedReader(reads))) == (128, 128)


def test_a_text_keepalive_cut_over_two_reads_is_still_a_comment():
    """The second half of a comment is not an event."""
    ping = _PINGS["text-ping"]
    reads = [ping[:5], ping[5:], *_TOKENS, _USAGE, _DONE]
    assert asyncio.run(_read_stream(_PatchedReader(reads))) == (128, 128)


@pytest.mark.parametrize("ping", _PINGS.values(), ids=_PINGS.keys())
def test_every_single_cut_of_a_stream_keeps_every_token(ping):
    _assert_every_cut_keeps_every_token(ping, tokens=3, cuts=1)


@pytest.mark.parametrize("ping", _PINGS.values(), ids=_PINGS.keys())
def test_every_pair_of_cuts_of_a_short_stream_keeps_every_token(ping):
    _assert_every_cut_keeps_every_token(ping, tokens=1, cuts=2)


def test_callers_that_keep_the_separators_are_unaffected():
    """vLLM 0.33 and later do not strip; the patched reads work the same for them."""
    reads = [_KEEPALIVE, *_TOKENS, _KEEPALIVE, _USAGE, _DONE]
    assert asyncio.run(_read_stream(_PatchedReader(reads), strip_chunks=False)) == (
        128,
        128,
    )


def test_a_patched_read_is_the_same_bytes_and_ignores_strip():
    async def first_read():
        async for read in _PatchedReader([b"\n:\n\n "]).iter_any():
            return read

    read = asyncio.run(first_read())
    assert isinstance(read, bytes)
    assert read == b"\n:\n\n "
    assert read.strip() is read


def test_patching_is_idempotent_and_classes_without_iter_any_are_skipped():
    class Reader(_StockReader):
        pass

    wrapper.patch_chunk_iterator(Reader)
    once = Reader.iter_any
    assert once is not _StockReader.iter_any
    wrapper.patch_chunk_iterator(Reader)
    assert Reader.iter_any is once

    class Bare:
        pass

    wrapper.patch_chunk_iterator(Bare)
    assert not hasattr(Bare, "iter_any")
