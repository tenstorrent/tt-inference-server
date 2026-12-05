# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""Run ``vllm bench serve`` with a distinct prefix-cache salt on EVERY request.

    python vllm_bench_cache_off.py bench serve <vllm bench serve arguments>

``vllm bench serve`` sends one untimed test request with the dataset's first
prompt before the measured run, and ``--extra-body`` is one static dict for
the whole invocation. A per-invocation ``cache_salt`` therefore lets the
measured prompt 0 hit the KV blocks the test request just filled (seen as a
2.8 s "TTFT" for a 128K prompt whose cold prefill took the engine ~60 s).
This wrapper patches the registered request functions so each request,
the test request included, carries ``<base salt>-<uuid>``; the salt the
driver passes in ``--extra-body`` is the base.

It also backports two upstream client fixes the pinned 0.13 client lacks.
0.13 strips each transport read before splitting SSE events, so a keep-alive
comment (``:`` alone in a read, as Dynamo frontends send every 30 s while a
long prefill runs) stays in the buffer, glues onto every later event and the
whole stream parses as nothing (vLLM #51172 removed the strip). And 0.13
counts such a tokenless stream as a successful request with 0 output tokens
and 0 TTFT (vLLM #54708 fails it). Without these, any request whose first
token takes longer than the keep-alive interval is recorded as a zero row.

Self-contained on purpose: the driver launches it by path from the benchmark
venv's interpreter.
"""

from __future__ import annotations

import dataclasses
import sys
import uuid

STREAMED_TEXT_BACKENDS = ("openai", "openai-chat")


def _with_unique_salt(request_func):
    async def wrapped(request_func_input, *args, **kwargs):
        body = dict(request_func_input.extra_body or {})
        base = body.get("cache_salt")
        if base is not None:
            body["cache_salt"] = f"{base}-{uuid.uuid4().hex[:12]}"
            request_func_input = dataclasses.replace(
                request_func_input, extra_body=body
            )
        return await request_func(request_func_input, *args, **kwargs)

    wrapped.__wrapped__ = request_func  # noqa: SLF001 - for tests
    return wrapped


def patch_request_funcs(registry: dict) -> None:
    """Wrap every backend's request function in ``registry`` in place."""
    for name, func in list(registry.items()):
        if not getattr(func, "__wrapped__", None):
            registry[name] = _with_unique_salt(func)


def _skip_comment_reads(handler_cls):
    """Drop an SSE comment the stripped read left alone in the buffer."""

    class Handler(handler_cls):
        def add_chunk(self, chunk_bytes):
            messages = super().add_chunk(chunk_bytes)
            if self.buffer.startswith(":") and "\n" not in self.buffer:
                self.buffer = ""
            return messages

    return Handler


def _fail_tokenless(request_func):
    """Mark a 200 stream that carried no token chunk as failed."""

    async def wrapped(*args, **kwargs):
        output = await request_func(*args, **kwargs)
        if output.success and not output.ttft:
            output.success = False
            output.error = "Stream ended without a token"
        return output

    return wrapped


def main() -> None:
    from vllm.benchmarks.lib import endpoint_request_func

    endpoint_request_func.StreamedResponseHandler = _skip_comment_reads(
        endpoint_request_func.StreamedResponseHandler
    )
    registry = endpoint_request_func.ASYNC_REQUEST_FUNCS
    for name in STREAMED_TEXT_BACKENDS:
        registry[name] = _fail_tokenless(registry[name])
    patch_request_funcs(registry)
    # serve.py imported the registry object by reference; patching in place covers it.
    from vllm.entrypoints.cli.main import main as vllm_main

    sys.argv = [sys.argv[0], *sys.argv[1:]]
    vllm_main()


if __name__ == "__main__":
    main()
