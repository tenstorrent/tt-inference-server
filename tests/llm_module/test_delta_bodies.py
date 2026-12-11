# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

import asyncio
import gzip
import hashlib
import http.client
import json
import threading
import urllib.parse

import pytest

from llm_module.agentic_traces import delta_bodies as db
from llm_module.drivers import aiperf_agentic_traces


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_store_forgets_bodies_unused_for_the_ttl():
    clock = FakeClock()
    store = db.BodyStore(1 << 20, ttl_s=3600, clock=clock)
    store.put("a", b"x" * 10)
    store.put("b", b"y" * 10)
    clock.now = 3000
    assert store.get("a") == b"x" * 10
    clock.now = 3601
    assert store.get("b") is None
    assert store.get("a") == b"x" * 10
    clock.now = 3601 + 3601
    assert store.get("a") is None
    assert store.bytes == 0


def test_store_keeps_two_bodies_per_chain():
    store = db.BodyStore(1 << 20)
    store.put("a", b"a")
    store.put("b", b"ab", parent="a")
    assert store.get("a") and store.get("b")
    store.put("c", b"abc", parent="b")
    assert store.get("a") is None
    assert store.get("b") and store.get("c")
    store.put("other", b"z")
    assert store.get("other")


def test_store_byte_cap_evicts_least_recently_used():
    store = db.BodyStore(30)
    store.put("a", b"a" * 10)
    store.put("b", b"b" * 10)
    store.put("c", b"c" * 10)
    store.get("a")
    store.put("d", b"d" * 10)
    assert store.get("b") is None
    assert all(store.get(k) for k in ("a", "c", "d"))
    assert store.bytes == 30
    store.put("huge", b"h" * 31)
    assert store.get("huge") is None and store.bytes == 30


def test_best_base_takes_the_longest_shared_prefix():
    store = db.BodyStore(1 << 20)
    shared = b"s" * 5000
    store.put("short", shared + b"A" * 100)
    store.put("long", shared + b"B" * 3000)
    store.put("tiny", b"s" * 100)
    assert db.best_base(store, shared + b"B" * 2000 + b"new") == ("long", 7000)
    assert db.best_base(store, b"q" * 9000) is None


def test_gunzip_caps_the_inflated_size():
    bomb = gzip.compress(b"\0" * (db.MAX_BODY_BYTES + 1), compresslevel=9)
    assert len(bomb) < 1 << 20
    with pytest.raises(db.BodyTooLarge):
        db.gunzip_capped(bomb, db.MAX_BODY_BYTES)
    with pytest.raises(ValueError):
        db.gunzip_capped(b"not gzip", db.MAX_BODY_BYTES)
    assert db.gunzip_capped(gzip.compress(b"ok"), db.MAX_BODY_BYTES) == b"ok"


class Stack:
    """Fake frontend, gate and client proxy on one background event loop."""

    def __init__(self, tmp_path):
        self.received = []
        self.fail_next = None
        self.log_path = tmp_path / "client.jsonl"
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.clock = FakeClock()
        self.gate_store = db.BodyStore(db.GATE_STORE_BYTES, clock=self.clock)
        self.frontend_port = self._start(self._frontend)
        self.gate_port = self._start(
            lambda r, w: db.serve_gate_connection(
                r, w, "127.0.0.1", self.frontend_port, self.gate_store
            )
        )
        url = urllib.parse.urlsplit(f"http://127.0.0.1:{self.gate_port}")
        self.client_store = db.BodyStore(db.CLIENT_STORE_BYTES)
        log_file = open(self.log_path, "a", buffering=1)
        self.client_port = self._start(
            lambda r, w: db.proxy_client_connection(
                r,
                w,
                url,
                self.client_store,
                lambda rec: log_file.write(json.dumps(rec) + "\n"),
            )
        )

    def _start(self, handler):
        async def start():
            return await asyncio.start_server(handler, "127.0.0.1", 0)

        server = asyncio.run_coroutine_threadsafe(start(), self.loop).result()
        return server.sockets[0].getsockname()[1]

    async def _frontend(self, reader, writer):
        """Streams back the sha256 of each body as two chunked SSE events."""
        while True:
            raw = await db.read_head(reader)
            if raw is None:
                break
            start, headers = db.parse_head(raw)
            body, _ = await db.read_request_body(reader, headers, db.MAX_BODY_BYTES)
            self.received.append((start, headers, body))
            if self.fail_next:
                writer.write(self.fail_next)
                self.fail_next = None
                continue
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
            )
            for event in (
                b"data: " + hashlib.sha256(body).hexdigest().encode(),
                b"data: [DONE]",
            ):
                chunk = event + b"\n\n"
                writer.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                await writer.drain()
            writer.write(b"0\r\n\r\n")
        writer.close()

    def post(self, port, body, headers=None, conn=None):
        conn = conn or http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/v1/chat/completions", body=body, headers=headers or {})
        resp = conn.getresponse()
        return conn, resp.status, dict(resp.getheaders()), resp.read()

    def log(self):
        return [json.loads(line) for line in self.log_path.read_text().splitlines()]

    def close(self):
        self.loop.call_soon_threadsafe(self.loop.stop)


@pytest.fixture
def stack(tmp_path):
    s = Stack(tmp_path)
    yield s
    s.close()


def conversation(turns):
    """Request bodies that each extend the previous one, like an agentic replay."""
    messages, bodies = [], []
    for i in range(turns):
        messages.append(
            {"role": "user", "content": f"turn {i} " + "lorem ipsum " * 2000}
        )
        bodies.append(
            json.dumps({"model": "m", "stream": True, "messages": messages}).encode()
        )
    return bodies


def expected_stream(body):
    events = [b"data: " + hashlib.sha256(body).hexdigest().encode(), b"data: [DONE]"]
    return b"".join(e + b"\n\n" for e in events)


def test_delta_bodies_reach_the_frontend_byte_exact(stack):
    bodies = conversation(4)
    conn = None
    for body in bodies:
        conn, status, _, data = stack.post(
            stack.client_port, body, {"Authorization": "Bearer k"}, conn
        )
        assert status == 200
        assert data == expected_stream(body)
    assert [r[2] for r in stack.received] == bodies
    for start, headers, body in stack.received:
        assert db.header(headers, "content-encoding") is None
        assert db.header(headers, db.DELTA_BASE_HEADER) is None
        assert db.header(headers, "authorization") == "Bearer k"
    log = stack.log()
    assert log[0]["prefix"] == 0
    assert all(r["prefix"] > 0 for r in log[1:])
    assert sum(r["bytes_wire"] for r in log[1:]) * 20 < sum(r["bytes"] for r in log[1:])
    assert len(stack.gate_store) == 2 and len(stack.client_store) == 2
    for r in log:
        timing = r["server_timing"]
        for phase in (
            "gate-body",
            "gate-rebuild",
            "gate-frontend",
            "gate-head",
            "gate-resent",
        ):
            assert phase in timing
        assert r["t_sent"] > 0 and r["resent"] is False
    assert [r["reused"] for r in log] == [False, True, True, True]


def test_expired_base_is_resent_in_full_without_a_409(stack):
    bodies = conversation(3)
    conn, _, _, _ = stack.post(stack.client_port, bodies[0])
    stack.clock.now += db.BASE_TTL_S + 1
    conn, status, _, data = stack.post(stack.client_port, bodies[1], conn=conn)
    assert status == 200
    assert data == expected_stream(bodies[1])
    assert stack.received[-1][2] == bodies[1]
    assert stack.log()[-1]["fallback"] is True
    conn, status, _, _ = stack.post(stack.client_port, bodies[2], conn=conn)
    assert status == 200 and stack.log()[-1]["fallback"] is False
    assert stack.received[-1][2] == bodies[2]


def test_a_body_becomes_a_base_only_after_a_2xx(stack):
    bodies = conversation(2)
    stack.fail_next = b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n"
    conn, status, _, _ = stack.post(stack.client_port, bodies[0])
    assert status == 500
    assert len(stack.client_store) == 0
    conn, status, _, _ = stack.post(stack.client_port, bodies[1], conn=conn)
    assert status == 200 and stack.log()[-1]["prefix"] == 0


def test_a_tunnel_502_is_sent_once_more(stack):
    bodies = conversation(2)
    conn, _, _, _ = stack.post(stack.client_port, bodies[0])
    stack.fail_next = (
        b"HTTP/1.1 502 Bad Gateway\r\nNgrok-Error-Code: ERR_NGROK_3004\r\n"
        b"Content-Length: 0\r\n\r\n"
    )
    conn, status, _, data = stack.post(stack.client_port, bodies[1], conn=conn)
    assert status == 200 and data == expected_stream(bodies[1])
    assert [r[2] for r in stack.received[-2:]] == [bodies[1], bodies[1]]
    assert stack.log()[-1]["tunnel_retry"] is True
    stack.fail_next = b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n"
    _, status, _, _ = stack.post(stack.client_port, bodies[0] + b" ", conn=conn)
    assert status == 502 and stack.log()[-1]["tunnel_retry"] is False


def test_gate_isolates_tenants(stack):
    body = conversation(1)[0]
    conn, _, _, _ = stack.post(
        stack.gate_port,
        gzip.compress(body),
        {"Content-Encoding": "gzip", "Authorization": "Bearer one"},
    )
    sha = hashlib.sha256(body).hexdigest()
    next_body = body + b"more"
    delta_headers = {
        "Content-Encoding": "gzip",
        "X-Delta-Base": sha,
        "X-Delta-Prefix": str(len(body)),
        "X-Delta-Sha256": hashlib.sha256(next_body).hexdigest(),
    }
    _, status, _, data = stack.post(
        stack.gate_port,
        gzip.compress(b"more"),
        dict(delta_headers, Authorization="Bearer two"),
    )
    assert status == 409 and json.loads(data)["error"]
    conn, status, _, _ = stack.post(
        stack.gate_port,
        gzip.compress(b"more"),
        dict(delta_headers, Authorization="Bearer one"),
        conn,
    )
    assert status == 200 and stack.received[-1][2] == next_body


def test_gate_keeps_the_connection_after_a_409(stack):
    conn, status, _, _ = stack.post(
        stack.gate_port,
        gzip.compress(b"suffix"),
        {"Content-Encoding": "gzip", "X-Delta-Base": "0" * 64, "X-Delta-Prefix": "5"},
    )
    assert status == 409
    conn, status, _, data = stack.post(stack.gate_port, b"plain", conn=conn)
    assert status == 200 and data == expected_stream(b"plain")


def test_gate_rejects_bombs_and_unknown_encodings(stack):
    bomb = gzip.compress(b"\0" * (db.MAX_BODY_BYTES + 1), compresslevel=9)
    _, status, _, _ = stack.post(stack.gate_port, bomb, {"Content-Encoding": "gzip"})
    assert status == 413
    _, status, headers, _ = stack.post(
        stack.gate_port, b"x", {"Content-Encoding": "br"}
    )
    assert status == 415 and headers["Accept-Encoding"] == "gzip"
    assert stack.received == []


def test_gate_passes_plain_requests_through_unchanged(stack):
    body = conversation(1)[0]
    _, status, _, data = stack.post(
        stack.gate_port, body, {"Authorization": "Bearer k", "X-Custom": "1"}
    )
    assert status == 200 and data == expected_stream(body)
    start, headers, received = stack.received[-1]
    assert received == body
    assert db.header(headers, "x-custom") == "1"
    assert db.header(headers, "content-length") == str(len(body))
    assert len(stack.gate_store) == 0


def test_gate_answers_expect_continue_and_rebuilds_plain_deltas(stack):
    body = conversation(1)[0]
    conn, status, _, _ = stack.post(
        stack.gate_port,
        gzip.compress(body),
        {"Content-Encoding": "gzip", "Expect": "100-continue"},
    )
    assert status == 200
    assert db.header(stack.received[-1][1], "expect") is None
    next_body = body + b"tail"
    conn, status, _, _ = stack.post(
        stack.gate_port,
        b"tail",
        {
            "X-Delta-Base": hashlib.sha256(body).hexdigest(),
            "X-Delta-Prefix": str(len(body)),
            "X-Delta-Sha256": hashlib.sha256(next_body).hexdigest(),
        },
        conn,
    )
    assert status == 200 and stack.received[-1][2] == next_body


def test_driver_proxy_runs_in_its_own_netns(tmp_path, monkeypatch):
    calls = []

    class FakePopen:
        def __init__(self, cmd, stdout, stderr):
            calls.append(cmd)
            stdout.write(db.LISTENING_MESSAGE.encode())
            stdout.flush()

        def poll(self):
            return None

        def terminate(self):
            calls.append("terminate")

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(aiperf_agentic_traces.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(
        aiperf_agentic_traces.subprocess, "run", lambda cmd, **kw: calls.append(cmd)
    )
    with aiperf_agentic_traces.delta_bodies_proxy(
        "https://h.example:443", tmp_path
    ) as url:
        port = urllib.parse.urlsplit(url).port
    cmd = calls[0]
    assert cmd[:2] == ["docker", "run"]
    for sysctl in (
        "net.ipv4.tcp_congestion_control=bbr",
        "net.ipv4.tcp_slow_start_after_idle=0",
    ):
        assert cmd[cmd.index(sysctl) - 1] == "--sysctl"
    assert cmd[cmd.index("-p") + 1] == f"127.0.0.1:{port}:{port}"
    assert cmd[cmd.index("--upstream") + 1] == "https://h.example:443"
    assert calls[1] == "terminate"
    assert calls[2][:3] == ["docker", "rm", "-f"]
