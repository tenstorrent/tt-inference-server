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

It also keeps the blank line that ends each SSE event. vLLM before 0.33 strips every
chunk it reads from the network (``chunk_bytes.strip()``) before buffering it, which
removes that blank line. A Dynamo frontend sends a ``:`` comment every
``DYN_HTTP_SSE_KEEP_ALIVE_INTERVAL_MS`` (30 s in tt-d-gen's frontend image) while a long
prefill runs; read on its own, the comment loses its blank line, glues onto the next
event and the parser skips the glued text as a comment, so the answer's tokens are lost
(vLLM #51172, fixed upstream in 0.33). Seen on MiMo-V2.6-Flash-MOPD: every 512K and
full-window point recorded 0 tokens while the frontend logged 128 for each request.
The reads that aiohttp's ``StreamReader.iter_any()`` hands out therefore ignore
``strip()`` here: vLLM's own parser then sees the real separators, cuts events and
comments at line boundaries wherever the network cut the stream, and skips the comments.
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


class _SeparatorKeepingRead(bytes):
    """A read from the network that ``strip()`` leaves as it is."""

    def strip(self, *args, **kwargs):
        return self


def patch_chunk_iterator(stream_reader_cls) -> None:
    """Make the reads ``stream_reader_cls.iter_any()`` yields ignore ``strip()``.

    vLLM's request functions read a streamed response with ``iter_any()``. Before 0.33 they
    strip every read, which removes the blank line that ends an SSE event; a read patched
    here keeps it. The bytes are the same, so a caller that does not strip sees no change.
    """
    iter_any = getattr(stream_reader_cls, "iter_any", None)
    if iter_any is None or getattr(iter_any, "__wrapped__", None):
        return

    async def iter_any_keeping_separators(self):
        async for read in iter_any(self):
            yield _SeparatorKeepingRead(read)

    iter_any_keeping_separators.__wrapped__ = iter_any
    stream_reader_cls.iter_any = iter_any_keeping_separators


def main() -> None:
    from aiohttp.streams import StreamReader
    from vllm.benchmarks.lib import endpoint_request_func

    patch_request_funcs(endpoint_request_func.ASYNC_REQUEST_FUNCS)
    patch_chunk_iterator(StreamReader)
    # serve.py imported the registry object by reference; patching in place covers it.
    from vllm.entrypoints.cli.main import main as vllm_main

    sys.argv = [sys.argv[0], *sys.argv[1:]]
    vllm_main()


if __name__ == "__main__":
    main()
