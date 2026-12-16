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

import os, http.server, json, sys, time, threading, urllib.request

PORT, UP, LOG = int(sys.argv[1]), sys.argv[2].rstrip("/"), sys.argv[3]
UP_TIMEOUT = float(os.environ.get("UP_TIMEOUT", "7200"))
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
        req = urllib.request.Request(
            UP + t,
            data=body,
            method=method,
            headers={"Content-Type": "application/json", "Authorization": UP_AUTH},
        )
        try:
            r = urllib.request.urlopen(req, timeout=UP_TIMEOUT)
            st = r.status
        except urllib.error.HTTPError as e:
            r = e
            st = e.code
        except (
            TimeoutError,
            OSError,
            urllib.error.URLError,
        ) as e:  # upstream read timeout: socket closed -> vLLM aborts the request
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
            while True:
                c = r.readline()
                if not c:
                    break
                if t == "/v1/responses" and c.startswith(b"data: {"):
                    c = patch_event(c)
                chunks.append(c)
                self.wfile.write(b"%x\r\n%s\r\n" % (len(c), c))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            return t, b"".join(chunks), st
        b = r.read()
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
