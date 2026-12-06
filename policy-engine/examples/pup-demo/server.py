#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Serves the PUP demo page and forwards /e/<name>/... to a policy engine."""
import json, os, sys, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
# name=url pairs, e.g. "live=http://127.0.0.1:8080,pup-down=http://127.0.0.1:8081"
ENGINES = dict(p.split("=", 1) for p in os.environ.get("ENGINES", "live=http://127.0.0.1:8080").split(","))
LABELS = dict(p.split("=", 1) for p in os.environ.get("ENGINE_LABELS", "").split(",") if "=" in p)
# The media server's default key; set API_KEY when the server uses another one.
API_KEY = os.environ.get("API_KEY", "your-secret-key")
DROP = {"connection", "transfer-encoding", "keep-alive", "content-length", "server", "date"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.command, self.path))

    def send(self, status, body, headers):
        self.send_response(status)
        for k, v in headers.items():
            if k.lower() not in DROP:
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Expose-Headers", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                return self.send(200, f.read(), {"Content-Type": "text/html; charset=utf-8"})
        if self.path.startswith("/assets/"):
            name = os.path.basename(self.path[8:])
            path = os.path.join(HERE, name)
            if name.endswith(".jpg") and os.path.isfile(path):
                with open(path, "rb") as f:
                    return self.send(200, f.read(), {"Content-Type": "image/jpeg"})
            return self.send(404, b"not found", {})
        if self.path == "/api/config":
            cfg = [{"name": n, "url": u, "label": LABELS.get(n, n)} for n, u in ENGINES.items()]
            return self.send(200, json.dumps(cfg).encode(), {"Content-Type": "application/json"})
        self.forward()

    do_POST = do_DELETE = do_GET

    def forward(self):
        if not self.path.startswith("/e/"):
            return self.send(404, b"not found", {})
        name, _, rest = self.path[3:].partition("/")
        if name not in ENGINES:
            return self.send(404, b"unknown engine", {})
        length = int(self.headers.get("Content-Length") or 0)
        data = self.rfile.read(length) if length else None
        req = urllib.request.Request(ENGINES[name] + "/" + rest, data=data, method=self.command)
        req.add_header("Content-Type", self.headers.get("Content-Type", "application/json"))
        req.add_header("Authorization", "Bearer " + API_KEY)
        try:
            resp = urllib.request.urlopen(req, timeout=600)
            return self.send(resp.status, resp.read(), dict(resp.headers))
        except urllib.error.HTTPError as e:
            return self.send(e.code, e.read(), dict(e.headers))
        except Exception as e:
            return self.send(502, json.dumps({"error": {"message": f"engine unreachable: {e}"}}).encode(),
                             {"Content-Type": "application/json"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8700"))
    print(f"PUP demo on http://0.0.0.0:{port}  engines: {ENGINES}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
