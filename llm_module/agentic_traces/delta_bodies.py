# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC

"""Delta request bodies: send only the new part of each agentic request.

An agentic client re-sends the whole conversation on every turn, so each
request body is mostly the previous one (AgentX: p50 641 KB, 99% shared with
the previous body). Through a tunnel such as ngrok the upload is the dominant
cost of time to first token. This module holds both ends of a small HTTP/1.1
protocol that removes it:

* ``client``: a local proxy the benchmark client points at. Each body above
  ``GZIP_MIN_BYTES`` is gzipped; when it shares at least ``MIN_PREFIX_BYTES``
  with a body the server is known to hold, only the suffix is sent, with
  ``X-Delta-Base`` (sha256 of the base body), ``X-Delta-Prefix`` (shared
  length) and ``X-Delta-Sha256`` (sha256 of the full body). A body becomes a
  base only once its response starts with 2xx, so the server has stored it.
  A 409 from the server (base gone) is answered by resending the full gzipped
  body on the same connection; the benchmark client never sees it. A 502
  the tunnel made itself (``Ngrok-Error-Code``, e.g. its session dropped
  before the response started) is answered by sending the request once more.
* ``gate``: a reverse proxy in front of the inference frontend (which rejects
  gzip bodies). It inflates gzip bodies with a size cap, rebuilds delta bodies
  from its store, checks the rebuilt sha256 and forwards a plain request.
  Responses are relayed as they arrive. Requests without the headers pass
  through unchanged, so clients without the proxy keep working.

Both ends keep bodies in :class:`BodyStore`: keyed by (tenant, sha256), where
the tenant is a hash of the Authorization header so one key cannot reference
another's bodies; dropped after ``BASE_TTL_S`` without use; a body stored on
base B drops B's parent, so a conversation holds at most two bodies; a byte
cap evicts the least recently used.

The file is standard-library only so it runs unchanged as a script in any
Python 3.8+ image: ``python3 delta_bodies.py client|gate ...``.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import logging
import socket
import ssl
import sys
import time
import urllib.parse
import zlib
from typing import Callable, Dict, Hashable, Iterator, List, Optional, Tuple

logger = logging.getLogger(__name__)

DELTA_BASE_HEADER = "x-delta-base"
DELTA_PREFIX_HEADER = "x-delta-prefix"
DELTA_SHA_HEADER = "x-delta-sha256"
TUNNEL_ERROR_HEADER = "ngrok-error-code"

GZIP_MIN_BYTES = 1024
GZIP_LEVEL = 1
MIN_PREFIX_BYTES = 4096
BASE_TTL_S = 3600.0
CLIENT_STORE_BYTES = 64 << 20
GATE_STORE_BYTES = 1 << 30
MAX_BODY_BYTES = 64 << 20
MAX_HEAD_BYTES = 1 << 20
READ_CHUNK = 1 << 16
TCP_CA_NAME_MAX = 16
LISTENING_MESSAGE = "delta-bodies listening"

Headers = List[Tuple[str, str]]


class BodyTooLarge(ValueError):
    """A request body, sent or inflated, over ``MAX_BODY_BYTES``."""


class BodyStore:
    """Recent bodies by key, least recently used first, with TTL, chain trim and a byte cap."""

    def __init__(
        self,
        max_bytes: int,
        ttl_s: float = BASE_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_bytes = max_bytes
        self.ttl_s = ttl_s
        self.clock = clock
        self.bytes = 0
        # key -> [body, parent key, last use]
        self._entries: "collections.OrderedDict[Hashable, list]" = (
            collections.OrderedDict()
        )

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: Hashable) -> Optional[bytes]:
        """The body under ``key``, refreshing its TTL, or None."""
        self._expire()
        entry = self._entries.get(key)
        if entry is None:
            return None
        entry[2] = self.clock()
        self._entries.move_to_end(key)
        return entry[0]

    def put(
        self, key: Hashable, body: bytes, parent: Optional[Hashable] = None
    ) -> None:
        """Store ``body``; when built on ``parent``, drop the parent's own parent."""
        self._expire()
        if key in self._entries:
            self.get(key)
            return
        if parent in self._entries:
            grandparent = self._entries[parent][1]
            if grandparent is not None:
                self._drop(grandparent)
        if len(body) > self.max_bytes:
            return
        self._entries[key] = [body, parent, self.clock()]
        self.bytes += len(body)
        while self.bytes > self.max_bytes:
            self._drop(next(iter(self._entries)))

    def newest_first(self) -> Iterator[Tuple[Hashable, bytes]]:
        """(key, body) pairs, most recently used first."""
        self._expire()
        for key in reversed(list(self._entries)):
            yield key, self._entries[key][0]

    def _drop(self, key: Hashable) -> None:
        entry = self._entries.pop(key, None)
        if entry is not None:
            self.bytes -= len(entry[0])

    def _expire(self) -> None:
        deadline = self.clock() - self.ttl_s
        while self._entries:
            key, entry = next(iter(self._entries.items()))
            if entry[2] > deadline:
                return
            self._drop(key)


def common_prefix(a: bytes, b: bytes) -> int:
    """Length of the longest common prefix of ``a`` and ``b``."""
    view, lo, hi = memoryview(a), 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if b.startswith(view[:mid]):
            lo = mid
        else:
            hi = mid - 1
    return lo


def best_base(store: BodyStore, body: bytes) -> Optional[Tuple[str, int]]:
    """(sha256, shared length) of the stored body sharing the longest prefix, or None."""
    best = None
    for key, old in store.newest_first():
        floor = best[1] if best else MIN_PREFIX_BYTES - 1
        if len(old) > floor and body.startswith(memoryview(old)[: floor + 1]):
            best = (key, common_prefix(old, body))
    return best


def parse_head(raw: bytes) -> Tuple[str, Headers]:
    """Start line and (name, value) headers of a raw HTTP/1.1 head."""
    lines = raw.decode("latin-1").split("\r\n")
    headers = []
    for line in lines[1:]:
        if ":" in line:
            name, value = line.split(":", 1)
            headers.append((name.strip(), value.strip()))
    return lines[0], headers


def header(headers: Headers, name: str) -> Optional[str]:
    """Value of the last header called ``name`` (case-insensitive), or None."""
    found = None
    for key, value in headers:
        if key.lower() == name:
            found = value
    return found


def encode_head(start: str, headers: Headers) -> bytes:
    """Serialize a start line and headers, blank line included."""
    lines = [start] + [f"{k}: {v}" for k, v in headers]
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")


def replace_headers(headers: Headers, drop: Tuple[str, ...], add: Headers) -> Headers:
    """``headers`` without the names in ``drop``, plus ``add``."""
    return [(k, v) for k, v in headers if k.lower() not in drop] + add


async def read_head(reader: asyncio.StreamReader) -> Optional[bytes]:
    """The next message head without its blank line, or None at a clean EOF."""
    try:
        raw = await reader.readuntil(b"\r\n\r\n")
    except asyncio.IncompleteReadError as exc:
        if exc.partial.strip():
            raise ConnectionError("connection closed inside a message head") from exc
        return None
    return raw[:-4]


async def read_chunked(reader: asyncio.StreamReader, limit: int) -> Tuple[bytes, bytes]:
    """(decoded body, raw wire bytes) of a chunked body; BodyTooLarge above ``limit``."""
    body, raw = bytearray(), bytearray()
    while True:
        size_line = await reader.readuntil(b"\r\n")
        raw += size_line
        size = int(size_line.split(b";", 1)[0], 16)
        if size == 0:
            while True:
                trailer = await reader.readuntil(b"\r\n")
                raw += trailer
                if trailer == b"\r\n":
                    return bytes(body), bytes(raw)
        if len(body) + size > limit:
            raise BodyTooLarge("chunked body over the size limit")
        chunk = await reader.readexactly(size + 2)
        raw += chunk
        body += chunk[:-2]


async def read_request_body(
    reader: asyncio.StreamReader, headers: Headers, limit: int
) -> Tuple[bytes, bytes]:
    """(decoded body, raw wire bytes) of a request; BodyTooLarge above ``limit``."""
    if "chunked" in (header(headers, "transfer-encoding") or "").lower():
        return await read_chunked(reader, limit)
    length = int(header(headers, "content-length") or 0)
    if length > limit:
        raise BodyTooLarge("body over the size limit")
    body = await reader.readexactly(length)
    return body, body


async def relay_body(
    reader: asyncio.StreamReader,
    writer: Optional[asyncio.StreamWriter],
    method: str,
    status: int,
    headers: Headers,
) -> bool:
    """Copy one response body as it arrives (discard when ``writer`` is None).

    Returns whether the connection can carry another message.
    """

    async def copy(data: bytes) -> None:
        if writer is not None:
            writer.write(data)
            await writer.drain()

    if method == "HEAD" or status in (204, 304) or 100 <= status < 200:
        return True
    if "chunked" in (header(headers, "transfer-encoding") or "").lower():
        while True:
            size_line = await reader.readuntil(b"\r\n")
            await copy(size_line)
            size = int(size_line.split(b";", 1)[0], 16)
            if size == 0:
                while True:
                    trailer = await reader.readuntil(b"\r\n")
                    await copy(trailer)
                    if trailer == b"\r\n":
                        return True
            remaining = size + 2
            while remaining:
                data = await reader.read(min(READ_CHUNK, remaining))
                if not data:
                    raise ConnectionError("connection closed inside a chunk")
                remaining -= len(data)
                await copy(data)
    length = header(headers, "content-length")
    if length is not None:
        remaining = int(length)
        while remaining:
            data = await reader.read(min(READ_CHUNK, remaining))
            if not data:
                raise ConnectionError("connection closed inside a body")
            remaining -= len(data)
            await copy(data)
        return True
    while True:
        data = await reader.read(READ_CHUNK)
        if not data:
            return False
        await copy(data)


async def answer_expect(writer: asyncio.StreamWriter, headers: Headers) -> Headers:
    """Send 100 Continue for ``Expect: 100-continue``; the headers without Expect."""
    if (header(headers, "expect") or "").lower() != "100-continue":
        return headers
    writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
    await writer.drain()
    return replace_headers(headers, ("expect",), [])


def wants_close(headers: Headers) -> bool:
    """Whether a message asks to close the connection after it."""
    return "close" in (header(headers, "connection") or "").lower()


def gzip_bytes(data: bytes) -> bytes:
    """``data`` as a gzip stream at ``GZIP_LEVEL``."""
    compressor = zlib.compressobj(GZIP_LEVEL, zlib.DEFLATED, 31)
    return compressor.compress(data) + compressor.flush()


def gunzip_capped(data: bytes, limit: int) -> bytes:
    """Inflate a gzip stream; ValueError when invalid, BodyTooLarge above ``limit``."""
    inflater = zlib.decompressobj(31)
    try:
        out = inflater.decompress(data, limit + 1)
    except zlib.error as exc:
        raise ValueError(f"invalid gzip body: {exc}") from exc
    if len(out) > limit:
        raise BodyTooLarge("gzip body inflates over the size limit")
    if not inflater.eof:
        raise ValueError("truncated gzip body")
    return out


def json_response(status: int, reason: str, error: str, extra: Headers = ()) -> bytes:
    """A complete keep-alive JSON error response."""
    body = json.dumps({"error": error}).encode()
    headers = [
        ("Content-Type", "application/json"),
        ("Content-Length", str(len(body))),
    ] + list(extra)
    return encode_head(f"HTTP/1.1 {status} {reason}", headers) + body


class Upstream:
    """One lazily opened upstream connection that reconnects after the peer closes it."""

    def __init__(self, host: str, port: int, tls: bool) -> None:
        self.host, self.port, self.tls = host, port, tls
        self.reader: Optional[asyncio.StreamReader] = None
        self.writer: Optional[asyncio.StreamWriter] = None
        self.resent = False

    async def exchange(self, request: bytes) -> Tuple[str, int, Headers]:
        """Send ``request`` and read the final response head: (start line, status, headers).

        A request sent on a reused connection that the peer had already closed
        is sent once more on a fresh connection.
        """
        self.resent = False
        while True:
            reused = self.writer is not None
            if not reused:
                self.reader, self.writer = await asyncio.open_connection(
                    self.host,
                    self.port,
                    ssl=ssl.create_default_context() if self.tls else None,
                    server_hostname=self.host if self.tls else None,
                    limit=MAX_HEAD_BYTES,
                )
                congestion = self.writer.get_extra_info("socket").getsockopt(
                    socket.IPPROTO_TCP, socket.TCP_CONGESTION, TCP_CA_NAME_MAX
                )
                logger.info(
                    "upstream connection %s:%d congestion=%s",
                    self.host,
                    self.port,
                    congestion.rstrip(b"\0").decode(),
                )
            try:
                self.writer.write(request)
                await self.writer.drain()
                raw = await read_head(self.reader)
                while raw is not None:
                    start, headers = parse_head(raw)
                    status = int(start.split(" ", 2)[1])
                    if status >= 200 or status == 101:
                        return start, status, headers
                    raw = await read_head(self.reader)
            except ConnectionError:
                if not reused:
                    raise
            self.close()
            self.resent = True
            if not reused:
                raise ConnectionError("upstream closed before responding")

    def close(self) -> None:
        """Drop the connection; the next exchange opens a new one."""
        if self.writer is not None:
            self.writer.close()
        self.reader = self.writer = None


async def proxy_client_connection(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    upstream_url: urllib.parse.SplitResult,
    store: BodyStore,
    log: Callable[[dict], None],
) -> None:
    """Serve one benchmark-client connection: delta + gzip each request, hide 409s."""
    tls = upstream_url.scheme == "https"
    host = upstream_url.hostname
    port = upstream_url.port or (443 if tls else 80)
    host_header = host if upstream_url.port is None else f"{host}:{port}"
    upstream = Upstream(host, port, tls)
    try:
        while True:
            raw = await read_head(reader)
            if raw is None:
                return
            start, headers = parse_head(raw)
            method = start.split(" ", 1)[0]
            headers = await answer_expect(writer, headers)
            body, _ = await read_request_body(reader, headers, MAX_BODY_BYTES)
            base_headers = replace_headers(
                headers,
                ("host", "content-length", "transfer-encoding", "content-encoding")
                + (DELTA_BASE_HEADER, DELTA_PREFIX_HEADER, DELTA_SHA_HEADER),
                [("Host", host_header)],
            )
            record = {"t": time.time(), "method": method, "bytes": len(body)}
            if len(body) >= GZIP_MIN_BYTES:
                sha = hashlib.sha256(body).hexdigest()
                base = best_base(store, body)
                wire = gzip_bytes(body[base[1] :] if base else body)
            else:
                sha, base, wire = None, None, body
            out = base_headers + [("Content-Length", str(len(wire)))]
            if sha:
                out.append(("Content-Encoding", "gzip"))
            if base:
                store.get(base[0])
                out += [
                    ("X-Delta-Base", base[0]),
                    ("X-Delta-Prefix", str(base[1])),
                    ("X-Delta-Sha256", sha),
                ]
            t0 = time.monotonic()
            record.update(t_sent=time.time(), reused=upstream.writer is not None)
            request = encode_head(start, out) + wire
            resp_start, status, resp_headers = await upstream.exchange(request)
            tunnel_retry = status == 502 and bool(
                header(resp_headers, TUNNEL_ERROR_HEADER)
            )
            if tunnel_retry:
                await relay_body(upstream.reader, None, method, status, resp_headers)
                resp_start, status, resp_headers = await upstream.exchange(request)
            record.update(
                bytes_wire=len(wire),
                prefix=base[1] if base else 0,
                fallback=False,
                tunnel_retry=tunnel_retry,
            )
            if status == 409 and base:
                await relay_body(upstream.reader, None, method, status, resp_headers)
                wire = gzip_bytes(body)
                out = base_headers + [
                    ("Content-Length", str(len(wire))),
                    ("Content-Encoding", "gzip"),
                ]
                resp_start, status, resp_headers = await upstream.exchange(
                    encode_head(start, out) + wire
                )
                record.update(
                    bytes_wire=record["bytes_wire"] + len(wire), fallback=True
                )
                base = None
            record.update(
                status=status,
                head_ms=(time.monotonic() - t0) * 1e3,
                resent=upstream.resent,
                server_timing=header(resp_headers, "server-timing"),
            )
            log(record)
            if sha and 200 <= status < 300:
                store.put(sha, body, parent=base[0] if base else None)
            writer.write(encode_head(resp_start, resp_headers))
            await writer.drain()
            reusable = await relay_body(
                upstream.reader, writer, method, status, resp_headers
            )
            if not reusable or wants_close(resp_headers):
                upstream.close()
            if not reusable or wants_close(headers):
                return
    except (
        ConnectionError,
        ValueError,
        asyncio.IncompleteReadError,
        asyncio.LimitOverrunError,
    ) as exc:
        logger.warning("client connection ended: %s", exc)
    finally:
        upstream.close()
        writer.close()


async def serve_gate_connection(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    upstream_host: str,
    upstream_port: int,
    store: BodyStore,
) -> None:
    """Serve one ingress connection: rebuild gzip/delta bodies and forward to the frontend."""
    upstream = Upstream(upstream_host, upstream_port, tls=False)
    try:
        while True:
            raw = await read_head(reader)
            if raw is None:
                return
            t_head, t_head_epoch = time.monotonic(), time.time()
            start, headers = parse_head(raw)
            method = start.split(" ", 1)[0]
            headers = await answer_expect(writer, headers)
            try:
                body, wire = await read_request_body(reader, headers, MAX_BODY_BYTES)
            except BodyTooLarge:
                writer.write(
                    json_response(413, "Payload Too Large", "request body too large")
                )
                await writer.drain()
                return
            t_body = time.monotonic()
            encoding = (header(headers, "content-encoding") or "identity").lower()
            if encoding not in ("identity", "gzip"):
                writer.write(
                    json_response(
                        415,
                        "Unsupported Media Type",
                        f"unsupported content-encoding {encoding}",
                        [("Accept-Encoding", "gzip")],
                    )
                )
                await writer.drain()
                continue
            base_sha = header(headers, DELTA_BASE_HEADER)
            if encoding == "gzip" or base_sha is not None:
                try:
                    if encoding == "gzip":
                        body = gunzip_capped(body, MAX_BODY_BYTES)
                    prefix = int(header(headers, DELTA_PREFIX_HEADER) or 0)
                except BodyTooLarge as exc:
                    writer.write(json_response(413, "Payload Too Large", str(exc)))
                    await writer.drain()
                    continue
                except ValueError as exc:
                    writer.write(json_response(400, "Bad Request", str(exc)))
                    await writer.drain()
                    continue
                auth = header(headers, "authorization") or ""
                tenant = hashlib.sha256(auth.encode("latin-1")).hexdigest()
                parent = None
                if base_sha is not None:
                    parent = (tenant, base_sha)
                    base = store.get(parent)
                    if base is None or not 0 <= prefix <= len(base):
                        writer.write(
                            json_response(409, "Conflict", "delta base not found")
                        )
                        await writer.drain()
                        continue
                    body = base[:prefix] + body
                sha = hashlib.sha256(body).hexdigest()
                if base_sha is not None and sha != header(headers, DELTA_SHA_HEADER):
                    writer.write(
                        json_response(409, "Conflict", "rebuilt body does not match")
                    )
                    await writer.drain()
                    continue
                store.put((tenant, sha), body, parent=parent)
                headers = replace_headers(
                    headers,
                    ("content-length", "transfer-encoding", "content-encoding")
                    + (DELTA_BASE_HEADER, DELTA_PREFIX_HEADER, DELTA_SHA_HEADER),
                    [("Content-Length", str(len(body)))],
                )
                wire = body
                logger.info(
                    "rebuilt %s bytes=%d delta=%s store_bodies=%d store_bytes=%d",
                    start,
                    len(body),
                    base_sha is not None,
                    len(store),
                    store.bytes,
                )
            t_rebuilt = time.monotonic()
            try:
                resp_start, status, resp_headers = await upstream.exchange(
                    encode_head(start, headers) + wire
                )
            except OSError as exc:
                logger.warning("frontend unreachable: %s", exc)
                writer.write(json_response(502, "Bad Gateway", "frontend unreachable"))
                await writer.drain()
                return
            timing = (
                f"gate-body;dur={(t_body - t_head) * 1e3:.1f}, "
                f"gate-rebuild;dur={(t_rebuilt - t_body) * 1e3:.1f}, "
                f"gate-frontend;dur={(time.monotonic() - t_rebuilt) * 1e3:.1f}, "
                f'gate-head;desc="{t_head_epoch:.3f}", '
                f"gate-resent;dur={int(upstream.resent)}"
            )
            resp_headers = resp_headers + [("Server-Timing", timing)]
            writer.write(encode_head(resp_start, resp_headers))
            await writer.drain()
            reusable = await relay_body(
                upstream.reader, writer, method, status, resp_headers
            )
            if not reusable or wants_close(resp_headers):
                upstream.close()
            if not reusable or wants_close(headers):
                return
    except (
        ConnectionError,
        ValueError,
        asyncio.IncompleteReadError,
        asyncio.LimitOverrunError,
    ) as exc:
        logger.warning("ingress connection ended: %s", exc)
    finally:
        upstream.close()
        writer.close()


def netns_tcp_settings() -> Dict[str, str]:
    """The network namespace's TCP sysctls that shape uploads after idle."""
    settings = {}
    for name in ("tcp_congestion_control", "tcp_slow_start_after_idle"):
        with open(f"/proc/sys/net/ipv4/{name}") as f:
            settings[name] = f.read().strip()
    return settings


async def run_client(
    listen_host: str, listen_port: int, upstream: str, log_path: str
) -> None:
    """Serve the client proxy until cancelled."""
    url = urllib.parse.urlsplit(upstream)
    store = BodyStore(CLIENT_STORE_BYTES)
    log_file = open(log_path, "a", buffering=1)

    def log(record: dict) -> None:
        log_file.write(json.dumps(record) + "\n")

    server = await asyncio.start_server(
        lambda r, w: proxy_client_connection(r, w, url, store, log),
        listen_host,
        listen_port,
        limit=MAX_HEAD_BYTES,
    )
    logger.info(
        "%s on %s:%d, netns %s",
        LISTENING_MESSAGE,
        listen_host,
        listen_port,
        netns_tcp_settings(),
    )
    async with server:
        await server.serve_forever()


async def run_gate(listen_host: str, listen_port: int, upstream: str) -> None:
    """Serve the gate until cancelled."""
    host, _, port = upstream.rpartition(":")
    store = BodyStore(GATE_STORE_BYTES)
    server = await asyncio.start_server(
        lambda r, w: serve_gate_connection(r, w, host, int(port), store),
        listen_host,
        listen_port,
        limit=MAX_HEAD_BYTES,
    )
    logger.info("%s on %s:%d", LISTENING_MESSAGE, listen_host, listen_port)
    async with server:
        await server.serve_forever()


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="role", required=True)
    client = sub.add_parser("client", help="local proxy for the benchmark client")
    client.add_argument("--listen-host", default="127.0.0.1")
    client.add_argument("--listen-port", type=int, required=True)
    client.add_argument("--upstream", required=True, help="http(s)://host[:port]")
    client.add_argument("--log", required=True, help="JSON line per request")
    gate = sub.add_parser("gate", help="reverse proxy in front of the frontend")
    gate.add_argument("--listen-host", default="0.0.0.0")
    gate.add_argument("--listen-port", type=int, required=True)
    gate.add_argument("--upstream", required=True, help="host:port of the frontend")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if args.role == "client":
        asyncio.run(
            run_client(args.listen_host, args.listen_port, args.upstream, args.log)
        )
    else:
        asyncio.run(run_gate(args.listen_host, args.listen_port, args.upstream))


if __name__ == "__main__":
    main(sys.argv[1:])
