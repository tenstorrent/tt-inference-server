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
driver passes in ``--extra-body`` is the base. Self-contained on purpose:
the driver launches it by path from the benchmark venv's interpreter.

It also makes the streamed-response parser survive SSE keep-alive comments.
vLLM before 0.33 strips every transport chunk before buffering it, which
removes the blank line that ends an SSE event. A Dynamo frontend sends a ``:``
comment every ``DYN_HTTP_SSE_KEEP_ALIVE_INTERVAL_MS`` (30 s in tt-d-gen's
frontend image) while a long prefill runs; the comment then glues onto the
next event and the parser skips the glued text as a comment, so the answer's
tokens are lost (vLLM #51172, fixed upstream in 0.33). Seen on
MiMo-V2.6-Flash-MOPD: every 512K and full-window point recorded 0 tokens while
the frontend logged 128 for each request.
"""

from __future__ import annotations

import dataclasses
import sys
import uuid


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


def _is_whole_comment(data) -> bool:
    """An SSE comment is one line that starts with ``:``; with no newline left it is complete."""
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    text = text.strip()
    return text.startswith(":") and "\n" not in text


def keepalive_safe_handler(handler_cls):
    """Subclass vLLM's ``StreamedResponseHandler`` so SSE comments never reach the buffer.

    A chunk that is only a comment is dropped, and so is a comment left at the end of
    the buffer after the complete events were taken out. Everything else goes through
    the original handler unchanged, so this is a no-op on a stream without comments
    and on vLLM versions whose callers keep the SSE separators.
    """
    if getattr(handler_cls, "_keepalive_safe", False):
        return handler_cls

    class KeepAliveSafeStreamedResponseHandler(handler_cls):
        _keepalive_safe = True

        def add_chunk(self, chunk_bytes):
            if _is_whole_comment(chunk_bytes):
                return []
            messages = super().add_chunk(chunk_bytes)
            if _is_whole_comment(self.buffer):
                self.buffer = ""
            return messages

    return KeepAliveSafeStreamedResponseHandler


def patch_stream_handler(module) -> None:
    """Swap ``module.StreamedResponseHandler`` for the keep-alive-safe subclass, if it has one.

    The request functions look the class up in their module's globals on every request,
    so replacing the module attribute covers all of them.
    """
    handler_cls = getattr(module, "StreamedResponseHandler", None)
    if handler_cls is not None:
        module.StreamedResponseHandler = keepalive_safe_handler(handler_cls)


def main() -> None:
    from vllm.benchmarks.lib import endpoint_request_func

    patch_request_funcs(endpoint_request_func.ASYNC_REQUEST_FUNCS)
    patch_stream_handler(endpoint_request_func)
    # serve.py imported the registry object by reference; patching in place covers it.
    from vllm.entrypoints.cli.main import main as vllm_main

    sys.argv = [sys.argv[0], *sys.argv[1:]]
    vllm_main()


if __name__ == "__main__":
    main()
