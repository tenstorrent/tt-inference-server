# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""qwen4_toolcall or_proxy: relays as before, and closes the upstream request when the client goes away.

A stub upstream stands in for vLLM. It records when its own client (the proxy) disconnects, which is what vLLM's
disconnect handling turns into an abort. The proxy runs as a subprocess, as toolcall.sh starts it.
"""

import http.server
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import ClassVar

import pytest

PROXY = (
    Path(__file__).resolve().parents[2]
    / "llm_module"
    / "script_evals"
    / "qwen4_toolcall"
    / "or_proxy.py"
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Stub(http.server.BaseHTTPRequestHandler):
    """POST /v1/chat/completions: {"hold": s} waits s seconds before answering (a long non-stream generation),
    watching its connection; {"stream": true} sends one SSE event every 0.1 s for "hold" seconds."""

    protocol_version = "HTTP/1.1"
    events: ClassVar[list] = []  # (kind, time)

    def log_message(self, *a):
        pass

    def _peer_closed(self):
        self.connection.settimeout(0)
        try:
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except BlockingIOError:
            return False
        except OSError:
            return True
        finally:
            self.connection.settimeout(None)

    def do_GET(self):
        b = b'{"data": []}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        hold = float(q.get("hold", 0))
        end = time.time() + hold
        if q.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                while time.time() < end:
                    c = b'data: {"x": 1}\n\n'
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(c), c))
                    self.wfile.flush()
                    time.sleep(0.1)
                self.wfile.write(b"0\r\n\r\n")
                Stub.events.append(("finished", time.time()))
            except OSError:
                Stub.events.append(("aborted", time.time()))
            return
        while time.time() < end:
            if self._peer_closed():
                Stub.events.append(("aborted", time.time()))
                return
            time.sleep(0.05)
        Stub.events.append(("finished", time.time()))
        b = json.dumps(
            {"choices": [{"message": {"content": "ok"}}], "echo": q}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


@pytest.fixture
def proxy(tmp_path):
    Stub.events = []
    up = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    port = _free_port()
    log = tmp_path / "or_proxy.jsonl"
    p = subprocess.Popen(
        [
            sys.executable,
            str(PROXY),
            str(port),
            f"http://127.0.0.1:{up.server_address[1]}",
            str(log),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.1).close()
            break
        except OSError:
            time.sleep(0.05)
    yield port, log
    p.kill()
    p.wait()
    up.shutdown()


def _send(port, q):
    s = socket.create_connection(("127.0.0.1", port))
    b = json.dumps(q).encode()
    s.sendall(
        b"POST /api/v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
        b"Content-Length: %d\r\n\r\n%s" % (len(b), b)
    )
    return s


def _wait_event(timeout):
    t_end = time.time() + timeout
    while time.time() < t_end:
        if Stub.events:
            return Stub.events[0]
        time.sleep(0.05)
    return None


def test_non_stream_relays_the_response(proxy):
    port, log = proxy
    s = _send(port, {"model": "m", "hold": 0.2, "provider": {"x": 1}})
    s.settimeout(10)
    data = b""
    while b'"echo"' not in data or not data.rstrip().endswith(b"}}"):
        chunk = s.recv(65536)
        if not chunk:
            break
        data += chunk
    s.close()
    assert data.startswith(b"HTTP/1.1 200")
    body = json.loads(data.split(b"\r\n\r\n", 1)[1])
    assert body["echo"] == {
        "model": "m",
        "hold": 0.2,
    }  # OpenRouter-only fields dropped, the rest forwarded
    time.sleep(0.2)
    rec = json.loads(log.read_text().splitlines()[-1])
    assert rec["status"] == 200 and rec["dropped"] == ["provider"]


def test_non_stream_client_disconnect_aborts_upstream_within_5s(proxy):
    port, log = proxy
    s = _send(port, {"model": "m", "hold": 60})
    time.sleep(0.5)
    t_close = time.time()
    s.close()
    ev = _wait_event(5)
    assert ev is not None and ev[0] == "aborted", Stub.events
    assert ev[1] - t_close <= 5
    time.sleep(0.3)
    rec = json.loads(log.read_text().splitlines()[-1])
    assert rec["status"] == 499


def test_stream_client_disconnect_aborts_upstream_within_5s(proxy):
    port, _log = proxy
    s = _send(port, {"model": "m", "hold": 60, "stream": True})
    s.settimeout(5)
    assert s.recv(4096).startswith(b"HTTP/1.1 200")  # streaming started
    t_close = time.time()
    s.close()
    ev = _wait_event(5)
    assert ev is not None and ev[0] == "aborted", Stub.events
    assert ev[1] - t_close <= 5


def test_stream_relays_to_the_end(proxy):
    port, _log = proxy
    s = _send(port, {"model": "m", "hold": 0.5, "stream": True})
    s.settimeout(10)
    data = b""
    while not data.endswith(b"0\r\n\r\n"):
        chunk = s.recv(65536)
        if not chunk:
            break
        data += chunk
    s.close()
    assert data.count(b'data: {"x": 1}') >= 3
    assert _wait_event(2)[0] == "finished"
