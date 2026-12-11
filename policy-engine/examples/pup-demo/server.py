#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Serves the PUP demo page and forwards /e/<name>/... to a policy engine."""

import http.client
import json
import os
import re
import sys
import uuid
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
# name=url pairs, e.g. "live=http://127.0.0.1:8080,pup-down=http://127.0.0.1:8081"
ENGINES = dict(
    p.split("=", 1)
    for p in os.environ.get("ENGINES", "live=http://127.0.0.1:8080").split(",")
)


# Engine name -> (host, port), fixed at startup; requests choose a name, never an address.
def _address(url):
    u = urllib.parse.urlsplit(url)
    if u.scheme != "http" or not u.hostname:
        raise SystemExit(f"engine URL must be http://host[:port]: {url}")
    return u.hostname, u.port or 80


ENGINE_ADDRESSES = {name: _address(url) for name, url in ENGINES.items()}
LABELS = dict(
    p.split("=", 1) for p in os.environ.get("ENGINE_LABELS", "").split(",") if "=" in p
)
# The media server's default key; set API_KEY when the server uses another one.
API_KEY = os.environ.get("API_KEY", "your-secret-key")
ASSETS = {
    name: os.path.join(HERE, name)
    for name in ("bike_reference.jpg", "fox_reference.jpg")
}
KLEIN = "/v1/generations/black-forest-labs/flux-3-image-klein"
JOB = re.compile(r"/v1/jobs/([0-9a-fA-F-]{36})(/content/0)?")
DROP = {
    "connection",
    "transfer-encoding",
    "keep-alive",
    "content-length",
    "server",
    "date",
}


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
                return self.send(
                    200, f.read(), {"Content-Type": "text/html; charset=utf-8"}
                )
        if self.path.startswith("/assets/"):
            name = self.path[len("/assets/") :]
            if name not in ASSETS:
                return self.send(404, b"not found", {})
            with open(ASSETS[name], "rb") as f:
                return self.send(200, f.read(), {"Content-Type": "image/jpeg"})
        if self.path == "/api/config":
            cfg = [
                {"name": n, "url": u, "label": LABELS.get(n, n)}
                for n, u in ENGINES.items()
            ]
            return self.send(
                200, json.dumps(cfg).encode(), {"Content-Type": "application/json"}
            )
        self.forward()

    do_POST = do_GET

    def forward(self):
        if not self.path.startswith("/e/"):
            return self.send(404, b"not found", {})
        name, _, rest = self.path[3:].partition("/")
        if name not in ENGINE_ADDRESSES:
            return self.send(404, b"unknown engine", {})
        path = engine_path(self.command, "/" + rest)
        if path is None:
            return self.send(404, b"not a demo endpoint", {})
        length = int(self.headers.get("Content-Length") or 0)
        data = self.rfile.read(length) if length else None
        host, port = ENGINE_ADDRESSES[name]
        headers = {
            "Content-Type": self.headers.get("Content-Type", "application/json"),
            "Authorization": "Bearer " + API_KEY,
        }
        try:
            conn = http.client.HTTPConnection(host, port, timeout=600)
            try:
                conn.request(self.command, path, body=data, headers=headers)
                resp = conn.getresponse()
                return self.send(resp.status, resp.read(), dict(resp.getheaders()))
            finally:
                conn.close()
        except Exception as e:
            return self.send(
                502,
                json.dumps({"error": {"message": f"engine unreachable: {e}"}}).encode(),
                {"Content-Type": "application/json"},
            )


def engine_path(method, path):
    """The engine path for a request the page makes, rebuilt from constants; None for anything else."""
    if method == "POST" and path == KLEIN:
        return KLEIN
    if method == "GET" and path == "/v1/models":
        return "/v1/models"
    m = JOB.fullmatch(path) if method == "GET" else None
    if m:
        return f"/v1/jobs/{uuid.UUID(m.group(1))}" + (
            "/content/0" if m.group(2) else ""
        )
    return None


if __name__ == "__main__":
    # Loopback by default: the proxy adds the engine key to every request it forwards.
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8700"))
    print(f"PUP demo on http://{host}:{port}  engines: {ENGINES}", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()
