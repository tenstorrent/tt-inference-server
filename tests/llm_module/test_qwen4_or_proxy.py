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
    port, log = proxy
    s = _send(port, {"model": "m", "hold": 60, "stream": True})
    s.settimeout(5)
    assert s.recv(4096).startswith(b"HTTP/1.1 200")  # streaming started
    t_close = time.time()
    s.close()
    ev = _wait_event(5)
    assert ev is not None and ev[0] == "aborted", Stub.events
    assert ev[1] - t_close <= 5
    time.sleep(0.3)
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert [r["status"] for r in rows] == [499], (
        rows
    )  # one row: the client-gone status, not 200 and not missing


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


# --- the watcher / reader race, forced deterministically ------------------------------------------------------------
# The real watcher thread cuts the upstream at an arbitrary point. Here the cut is pinned to the worst point: the relay
# thread is blocked in http.client's chunk-size readline of a streamed response; the watcher cuts (all of
# close_upstream runs), and only then does that readline return - with EOF, as a read on a shut-down socket does.
# The watcher is replaced by a manual one (no thread) and the interleave is replayed in that order on the relay thread,
# after the client has really closed its socket. 0839e47f's close_upstream also closed the connection, which nulls the
# response's fp under the reader: http.client's EOF handling then raises AttributeError ('NoneType' .close), the
# handler dies and no row is logged. Wanted: one log row with 499, the upstream aborted, no exception in the handler.


def _load_proxy(path, up, log):
    """The proxy module, in-process, without its serve_forever line (argv as toolcall.sh passes it)."""
    src = (
        Path(path)
        .read_text()
        .replace(
            'http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()',
            "",
        )
    )
    ns = {"__name__": "or_proxy_under_test"}
    argv = sys.argv
    sys.argv = ["or_proxy.py", "0", up, str(log)]
    try:
        exec(compile(src, str(path), "exec"), ns)  # noqa: S102 - the proxy is a script; load it in-process
    finally:
        sys.argv = argv
    return ns


def run_forced_stream_cut(proxy_path, tmp_path):
    """Returns (log rows, stub events, client-close time, exceptions raised in the proxy's handler threads)."""
    import http.client

    Stub.events = []
    up = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    log = tmp_path / "or_proxy.jsonl"
    ns = _load_proxy(proxy_path, f"http://127.0.0.1:{up.server_address[1]}", log)

    watches = []

    class ManualWatch(ns["ClientWatch"]):
        def __init__(
            self, client_sock, conn
        ):  # no watcher thread: the test decides when the cut happens
            self.sock, self.conn, self.gone = client_sock, conn, False
            self.done = threading.Event()
            watches.append(self)

    ns["ClientWatch"] = ManualWatch
    client_closed = threading.Event()

    class HookFP:
        """The response's socket file. 2nd readline = the next chunk-size line: the watcher cuts, then the blocked
        read returns EOF."""

        def __init__(self, fp):
            self._fp, self._n = fp, 0

        def readline(self, *a):
            self._n += 1
            if self._n == 2:
                client_closed.wait(5)
                w = watches[-1]
                w.gone = True  # as ClientWatch._run: gone first, then the cut
                w.close_upstream()
                return b""  # the in-flight read, woken by the shutdown
            return self._fp.readline(*a)

        def __getattr__(self, k):
            return getattr(self._fp, k)

    real_getresponse = http.client.HTTPConnection.getresponse

    def getresponse(conn):
        r = real_getresponse(conn)
        r.fp = HookFP(r.fp)
        return r

    errors = []  # exceptions that escaped the relay (do_POST); not the keep-alive read of a reset client afterwards

    class H(ns["H"]):
        def do_POST(self):
            try:
                super().do_POST()
            except BaseException as e:
                errors.append(e)
                raise

    class Server(http.server.ThreadingHTTPServer):
        def handle_error(self, request, client_address):
            pass

    http.client.HTTPConnection.getresponse = getresponse
    srv = Server(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        s = _send(srv.server_address[1], {"model": "m", "hold": 60, "stream": True})
        s.settimeout(5)
        # read all the proxy writes before the cut point (the first event and its blank line, re-chunked per line),
        # so no client write can fail first: the relay is then parked in the forced readline
        want = b'f\r\ndata: {"x": 1}\n\r\n1\r\n\n\r\n'
        data = b""
        while want not in data:
            chunk = s.recv(4096)
            assert chunk, data
            data += chunk
        assert data.startswith(b"HTTP/1.1 200")  # streaming started
        t_close = time.time()
        s.close()
        client_closed.set()
        ev = _wait_event(5)
        t_end = time.time() + 5
        while time.time() < t_end and not (log.exists() and log.read_text().strip()):
            time.sleep(0.05)
        time.sleep(0.2)
        rows = (
            [json.loads(x) for x in log.read_text().splitlines()]
            if log.exists()
            else []
        )
        return rows, list(Stub.events), t_close, errors, ev
    finally:
        http.client.HTTPConnection.getresponse = real_getresponse
        srv.shutdown()
        up.shutdown()


def test_stream_cut_mid_read_logs_499_aborts_upstream_no_exception(tmp_path):
    rows, events, t_close, errors, ev = run_forced_stream_cut(PROXY, tmp_path)
    assert errors == [], (
        errors
    )  # no exception escaped the relay (0839e47f: AttributeError / ValueError here)
    assert [r["status"] for r in rows] == [499], (
        rows
    )  # exactly one row, with the client-gone status
    assert ev is not None and ev[0] == "aborted", (
        events
    )  # the upstream saw the cut (vLLM aborts the request)
    assert ev[1] - t_close <= 5
