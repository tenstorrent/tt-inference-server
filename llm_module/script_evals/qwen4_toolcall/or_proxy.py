#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC
# ruff: noqa
"""OpenRouter benchmark-harness -> our vLLM server, standing in for OpenRouter's router (stdlib only).
Maps by path suffix: .../chat/completions -> /v1/chat/completions, .../responses -> /v1/responses, .../models ->
/v1/models (the harness builds both <base>/chat/completions and <base>/api/v1/responses). Streams SSE through
unchanged. Drops OpenRouter-only routing fields (provider, plugins, models, transforms) as the router would before
calling a provider; everything else is forwarded as sent. Logs request + non-stream response per call to LOG.
Usage: or_proxy.py PORT UPSTREAM LOG   (UP_API_KEY: bearer token sent upstream, default EMPTY)
From the Qwen4 release tool-call test (agentic-models ci/toolcall/or_proxy.py, workstream C)."""

import os, http.client, http.server, json, select, socket, sys, time, threading, urllib.parse

PORT, UP, LOG = int(sys.argv[1]), sys.argv[2].rstrip("/"), sys.argv[3]
UP_TIMEOUT = float(os.environ.get("UP_TIMEOUT", "7200"))
# client-disconnect poll interval
WATCH_S = float(os.environ.get("OR_PROXY_WATCH_S", "0.5"))
UP_AUTH = "Bearer " + os.environ.get("UP_API_KEY", "EMPTY")
DROP = ("provider", "plugins", "models", "transforms", "route", "usage")
LK = threading.Lock()


def target(p):
    p = p.split("?")[0]
    for suf in ("/chat/completions", "/responses", "/models", "/completions"):
        if p.endswith(suf):
            return "/v1" + suf
    return None


def patch_event(line):
    """vLLM's Responses events -> fields OpenRouter's SDK schema requires on the terminal response object
    (completed_at number, error object|null present, text object). Format only; model output untouched."""
    try:
        e = json.loads(line[6:])
        r = e.get("response")
        if isinstance(r, dict):
            r.setdefault("completed_at", int(time.time()))
            r.setdefault("error", None)
            if not r.get("text"):
                r["text"] = {"format": {"type": "text"}}
        # output_text parts: SDK wants logprobs absent or an array; vLLM sends null -> part parsed as UNKNOWN, text lost
        items = (r.get("output") if isinstance(r, dict) else None) or []
        if isinstance(e.get("item"), dict):
            items = items + [e["item"]]
        for it in items:
            for k in (
                "async",
                "caller",
                "namespace",
            ):  # function_call: SDK rejects null here -> item UNKNOWN, echoed back untyped
                if k in it and it[k] is None:
                    del it[k]
            for part in (
                (it.get("content") or []) if isinstance(it.get("content"), list) else []
            ):
                if (
                    isinstance(part, dict)
                    and "logprobs" in part
                    and part["logprobs"] is None
                ):
                    del part["logprobs"]
        if isinstance(e.get("part"), dict) and e["part"].get("logprobs", 0) is None:
            del e["part"]["logprobs"]
        if isinstance(r, dict) or "item" in e or "part" in e:
            return b"data: " + json.dumps(e).encode() + b"\n"
    except Exception:
        pass
    return line


class ClientWatch:
    """Closes the upstream connection when the client goes away while the request is still in flight, so vLLM's
    disconnect handling aborts the request (a non-stream request otherwise runs to its output limit: the proxy only
    notices the client is gone when it writes the response)."""

    def __init__(self, client_sock, conn):
        self.sock, self.conn, self.gone = client_sock, conn, False
        self.done = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _client_closed(self):
        try:
            r, _, _ = select.select([self.sock], [], [], WATCH_S)
            if not r:
                return False
            # EOF; any data (a pipelined request) is not a close
            return self.sock.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def _run(self):
        while not self.done.is_set():
            if self._client_closed():
                self.gone = True
                self.close_upstream()
                return
            if not self.done.is_set():
                self.done.wait(0)  # select() above already waited WATCH_S

    def close_upstream(self):
        """Shut the upstream socket down; nothing else. This runs on the watcher thread while the relay thread may be
        inside http.client reading the response, so it must not touch the connection / response objects
        (conn.close() there nulls the response's fp under the reader: AttributeError / ValueError on the relay thread).
        The reader sees EOF or an error, maps it to 499 (gone is set first) and closes the connection itself."""
        s = getattr(self.conn, "sock", None)
        try:
            if s is not None:
                s.shutdown(socket.SHUT_RDWR)
        except (OSError, ValueError):
            pass

    def stop(self):
        self.done.set()


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _relay(self, method, body):
        t = target(self.path)
        if t is None:
            b = json.dumps(
                {"error": {"message": f"or_proxy: unmapped path {self.path}"}}
            ).encode()
            self.send_response(404)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return None, None, 404
        u = urllib.parse.urlsplit(UP + t)
        conn = (
            http.client.HTTPSConnection
            if u.scheme == "https"
            else http.client.HTTPConnection
        )(u.hostname, u.port, timeout=UP_TIMEOUT)
        try:
            return self._relay_on(conn, method, u, t, body)
        finally:
            conn.close()

    def _relay_on(self, conn, method, u, t, body):
        watch = ClientWatch(self.connection, conn)
        try:
            return self._relay_watched(conn, watch, method, u, t, body)
        finally:
            watch.stop()

    def _relay_watched(self, conn, watch, method, u, t, body):
        path = u.path + ("?" + u.query if u.query else "")
        try:
            conn.request(
                method,
                path,
                body=body,
                headers={"Content-Type": "application/json", "Authorization": UP_AUTH},
            )
            r = conn.getresponse()
            st = r.status
        except (
            TimeoutError,
            OSError,
            http.client.HTTPException,
            ValueError,
        ) as e:  # upstream read timeout: socket closed -> vLLM aborts the request
            if watch.gone:  # the client left first; the upstream was closed on purpose
                return t, None, 499
            b = json.dumps(
                {
                    "error": {
                        "message": f"or_proxy: upstream {type(e).__name__} after {UP_TIMEOUT}s",
                        "code": 504,
                    }
                }
            ).encode()
            try:
                self.send_response(504)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            except OSError:
                pass
            return t, b, 504
        ct = r.headers.get("Content-Type", "application/json")
        if "text/event-stream" in ct:
            self.send_response(st)
            self.send_header("Content-Type", ct)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            chunks = []
            try:
                while True:
                    c = r.readline()
                    if not c:
                        break
                    if t == "/v1/responses" and c.startswith(b"data: {"):
                        c = patch_event(c)
                    chunks.append(c)
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(c), c))
                    self.wfile.flush()
                # the upstream ended because the watcher cut it: the client is gone
                if watch.gone:
                    return t, b"".join(chunks), 499
                self.wfile.write(b"0\r\n\r\n")
            # client gone (or upstream cut): close upstream
            except (OSError, http.client.HTTPException, ValueError):
                watch.gone = watch.gone or not self._client_alive()
                watch.close_upstream()
                return t, b"".join(chunks), 499 if watch.gone else st
            return t, b"".join(chunks), st
        try:
            b = r.read()
        except (OSError, http.client.HTTPException, ValueError):
            if watch.gone:
                return t, None, 499
            raise
        if (
            st in (400, 422)
        ):  # as OpenRouter's gateway relays a provider rejection: error.metadata.provider_name
            try:
                j = json.loads(b)
                j.setdefault("error", {}).setdefault("metadata", {})[
                    "provider_name"
                ] = "tt-local"
                b = json.dumps(j).encode()
            except Exception:
                pass
        self.send_response(st)
        self.send_header("Content-Type", ct)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)
        return t, b, st

    def _client_alive(self):
        try:
            r, _, _ = select.select([self.connection], [], [], 0)
            return not (r and self.connection.recv(1, socket.MSG_PEEK) == b"")
        except (OSError, ValueError):
            return False

    def do_GET(self):
        self._relay("GET", None)

    def do_POST(self):
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            parts = []
            while True:
                n = int(self.rfile.readline().strip().split(b";")[0], 16)
                if n == 0:
                    while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                        pass
                    break
                parts.append(self.rfile.read(n))
                self.rfile.readline()
            raw = b"".join(parts)
        else:
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        t0 = time.time()
        try:
            q = json.loads(raw)
            dropped = [k for k in DROP if k in q]
            for k in dropped:
                q.pop(k)
            body = json.dumps(q).encode()
        except Exception:
            q, dropped, body = None, [], raw
        t, b, st = self._relay("POST", body)
        rec = dict(
            ts=t0,
            path=self.path,
            upstream=t,
            status=st,
            seconds=round(time.time() - t0, 3),
            dropped=dropped,
            request=q,
        )
        try:
            if b and not (q or {}).get("stream"):
                rec["response"] = json.loads(b)
            else:
                txt = (b or b"").decode(errors="replace")
                term = None
                for ln in txt.split("\n"):
                    if ln.startswith("data: {") and (
                        '"response.completed"' in ln
                        or '"response.incomplete"' in ln
                        or '"response.failed"' in ln
                    ):
                        ev = json.loads(ln[6:])
                        if ev.get("type") in (
                            "response.completed",
                            "response.incomplete",
                            "response.failed",
                        ):
                            term = ev
                rec["response"] = term if term is not None else txt[-4000:]
        except Exception:
            rec["response"] = (b or b"").decode(errors="replace")[:4000]
        with LK, open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")


http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
