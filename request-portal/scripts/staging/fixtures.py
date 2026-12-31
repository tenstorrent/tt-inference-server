# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Loopback media fixtures and portal subprocesses for the staging checks."""

import concurrent.futures as cf
import http.client
import http.server
import json
import os
import re
import secrets
import socket
import subprocess as sp
import tempfile
import threading
import time
from pathlib import Path

IMG, VIDEO = "/v1/images/generations", "/v1/videos/generations"
GEN = "/v1/generations/demo/video"
clock = time.monotonic


def check(condition, why):
    if not condition:
        raise RuntimeError(why)


def wait_for(predicate, why, seconds=40):
    end = clock() + seconds
    while clock() < end:
        if predicate():
            return
        time.sleep(0.15)
    raise RuntimeError("Timeout: " + why)


def request_local(port, path, data=None, method=None, headers=None, timeout=40):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        c.request(
            method or ("POST" if data is not None else "GET"),
            path,
            body=None if data is None else json.dumps(data).encode(),
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        r = c.getresponse()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
    finally:
        c.close()


def expect(r, code):
    check(r[0] == code, f"expected {code}, got {r[0]}")
    return r


class Media(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, status, val, *, retry_after=None):
        data = val if isinstance(val, bytes) else json.dumps(val).encode()
        self.send_response(status)
        self.send_header(
            "Content-Type",
            "application/octet-stream"
            if isinstance(val, bytes)
            else "application/json",
        )
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Test-Node", self.server.node)
        self.send_header("X-Content-Type-Options", "nosniff")
        if status == 206:
            self.send_header("Content-Range", "bytes 0-2/6")
        if retry_after is not None:
            self.send_header("Retry-After", str(int(retry_after)))
        self.end_headers()
        self.wfile.write(data)

    def handle_call(self):
        s = self.server
        path = self.path.split("?")[0]
        body = json.loads(
            self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}"
        )
        if path == "/tt-liveness":
            s.probes += 1
            mode = s.mode
            if mode == "timeout":
                time.sleep(3)
                return self.send(503, {})
            if mode == "invalid":
                return self.send(200, b"bad-json")
            if mode == "missing":
                return self.send(200, {"model_ready": True})
            if mode == "refuse_after_probe":
                # The caller has queued a task. Stop listening before returning
                # a final readiness response to this worker.
                s.shutdown()
                s.server_close()
                self.close_connection = True
            return self.send(
                503 if mode == "503" else 200,
                {"model_ready": mode != "cold", "queue_size": s.depth},
            )
        tag = body.get("tag", "")
        with s.lock:
            s.seen.append(
                (self.command, path, tag, clock(), self.headers.get("Authorization"))
            )
            count = sum(x[2] == tag for x in s.seen)
        if path.startswith("/v1/jobs/"):
            time.sleep(getattr(s, "latency", 0))
        if s.offline:
            return self.send(503, {"error": "offline"})
        if path in ["/v1/jobs", "/v1/videos/jobs"]:
            return self.send(200, list(s.jobs.values()))
        m = re.fullmatch(r"/v1/(?:jobs|videos/generations)/([^/]+)(/.*)?", path)
        if m and m[1] != "i2v":
            jid, suffix = m.groups()
            if jid not in s.jobs:
                return self.send(404, {"detail": "Job not found"})
            job = s.jobs[jid]
            if suffix == "/cancel":
                job["status"] = "cancelled"
            elif suffix in ("/download", "/content/0"):
                if self.headers.get("Range") == "bytes=0-2":
                    return self.send(206, b"abc")
                return self.send(200, b"abcdef")
            elif self.command == "DELETE":
                del s.jobs[jid]
                return self.send(200, {"id": jid, "deleted": True})
            return self.send(200, job.copy())
        with s.lock:
            s.active += 1
            s.peak = max(s.active, s.peak)
        try:
            if body.get("increment"):
                s.depth += 1
            time.sleep(body.get("delay", 0))
            seq = body.get("sequence", [202])
            code = seq[min(count - 1, len(seq) - 1)]
            if code != 202:
                after = body.get("after")
                if "after" in body and (
                    type(after) is not int or not 0 <= after <= 86400
                ):
                    return self.send(400, {"detail": "invalid retry delay"})
                return self.send(
                    code, {"detail": "synthetic-error", "tag": tag}, retry_after=after
                )
            job = {"id": s.node + "-" + tag, "status": "in_progress", "node": s.node}
            s.jobs[job["id"]] = job
            return self.send(code, job.copy())
        finally:
            with s.lock:
                s.active -= 1

    def serve(self):
        try:
            self.handle_call()
        except (ConnectionError, BrokenPipeError):
            pass

    do_GET = do_POST = do_DELETE = serve


def start_mock(name):
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Media)
    s.node, s.mode, s.offline = name, "ok", False
    s.seen, s.jobs, s.lock = [], {}, threading.Lock()
    s.depth = s.probes = s.active = s.peak = 0
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def ports(n):
    pool = [socket.socket() for _ in range(n)]
    try:
        for s in pool:
            s.bind(("127.0.0.1", 0))
        return [s.getsockname()[1] for s in pool]
    finally:
        for s in pool:
            s.close()


class Run:
    def __init__(self, args):
        self.a, self.procs, self.nodes = args, {}, []
        self.bin = str(args.binary.resolve())
        self.prefix = "rp" + secrets.token_hex(12)
        self.work = Path(tempfile.mkdtemp(prefix=self.prefix + "-", dir=args.output))
        print("Run:", self.prefix, "  Evidence:", self.work, flush=True)
        self.files = args.files
        self.names = ["image", "image-priority", "video", "completions"]
        if args.suite in ("queue", "jobs"):
            self.names.append("jobs")
        if args.suite == "dlq":
            self.names.append("dead")
        self.api, self.admin, self.pa, self.pb = ports(4)
        self.trace = []

    def topic(self, name):
        return self.prefix + "-" + name

    def config(self, dc, endpoints, admin):
        a = self.a
        tls = dict(zip(["ca_file", "cert_file", "key_file"], self.files))
        rabbit = {
            "url_env": "REQUEST_PORTAL_TEST_AMQPS_URL",
            "exchange": self.prefix,
            "tls": tls,
        }
        proc = {
            "instance_id": self.prefix + dc,
            "admin_listen": f"127.0.0.1:{admin}",
            "graceful_shutdown": "5s",
            "max_response_bytes": "16MiB",
        }
        if a.suite == "queue" and a.scenario != "baseline":
            proc["queue_size_threshold"] = a.threshold
        if a.suite == "dlq":
            proc["dead_letter_topic"] = self.topic("dead")
            ledger = self.work / "journal"
            ledger.mkdir(mode=0o700, exist_ok=True)
            proc["retry_journal_dir"] = str(ledger)
        upstream = {
            "url": endpoints[0],
            "headers": {"authorization": "Bearer synthetic-processor"},
        }
        if a.real:
            upstream["headers"] = {
                "authorization": "Bearer ${REQUEST_PORTAL_MEDIA_KEY}"
            }
        if len(endpoints) > 1:
            upstream["additional_urls"] = endpoints[1:]
        base = {
            "max_message_bytes": "20MiB",
        }
        retry = {
            "max_attempts": getattr(a, "attempts", 2),
            "initial_backoff": "150ms",
            "max_backoff": "300ms",
        }
        cfg = {
            "version": 1,
            "rabbitmq": rabbit,
            "topics": {
                self.topic(k): dict(
                    **base,
                    upstream="media",
                    concurrency=4,
                    request_timeout="1s" if a.scenario == "slow" else "25s",
                    retry=retry,
                )
                for k in self.names[:3]
            },
            "completions": dict(**base, topic=self.topic("completions")),
            "upstreams": {"media": upstream},
            "processor": proc,
            "sender": {
                "listen": f"127.0.0.1:{self.api}",
                "admin_listen": f"127.0.0.1:{self.admin}",
                "instance_id": self.prefix + "sender",
                "request_timeout": "30s",
                "max_body_bytes": "10MiB" if a.load else "1MiB",
                "max_buffered_bytes": "48MiB",
                "drop_request_headers": ["authorization"],
            },
        }
        if "jobs" in self.names:
            cfg["jobs"] = {
                "topic": self.topic("jobs"),
                "upstream": "media",
                "heartbeat": "1s",
                "processor_timeout": "5s",
                "departure_grace": "2m",
                "timeout": "12s",
                "owner_cache_capacity": a.cache,
                "routes": [
                    {
                        "name": "jobs",
                        "paths": [
                            "/v1/jobs/{job}",
                            "/v1/jobs/{job}/content/{index}",
                            "/v1/jobs/{job}/cancel",
                        ],
                        "probe": "/v1/jobs/{job}",
                        "lists": ["/v1/jobs"],
                    },
                    {
                        "name": "video-jobs",
                        "paths": [
                            "/v1/videos/generations/{job}",
                            "/v1/videos/generations/{job}/download",
                            "/v1/videos/generations/{job}/cancel",
                        ],
                        "probe": "/v1/videos/generations/{job}",
                        "lists": ["/v1/videos/jobs"],
                    },
                ],
            }
        if a.scenario == "replay":
            payload = self.work / "payloads"
            payload.mkdir(mode=0o700, exist_ok=True)
            cfg["dlq_replay"] = {
                "enabled": True,
                "initial_backoff": "1s",
                "admin_listen": f"127.0.0.1:{self.pb}",
                "idempotent_paths": [GEN],
                "payload_dir": str(payload),
            }
        # Reuse the actual generation routes from this checkout.
        shipped = self.a.config.read_text()
        m = re.search(r"(?ms)^routes:.*?(?=^[a-zA-Z_]+:)", shipped)
        check(m, "Cannot find routes in config/request-portal.yml")
        routes = re.sub(r"(?m)^\s*#[^\n]*$", "", m[0]).replace(
            "request-portal.", self.prefix + "-"
        )
        found = set(re.findall(r"(?m)^ +topic:\s*([^\s#]+)", routes))
        check(found == set(cfg["topics"]), "Unexpected route targets: " + repr(found))
        # JSON flow collections are YAML. Keep top-level YAML keys on separate lines.
        target = self.work / (dc + ".yml")
        target.write_text(
            "".join(f"{k}: {json.dumps(v)}\n" for k, v in cfg.items()) + routes + "\n"
        )
        return target

    def provision(self):
        raise NotImplementedError

    def setup(self):
        for f in self.files:
            check(
                Path(f).is_file() and os.access(f, os.R_OK) and chr(36) + "{" not in f,
                "Unreadable TLS path: " + f,
            )
        self.nodes = (
            []
            if self.a.real
            else [
                start_mock(k)
                for k in (
                    "ABCD"
                    if self.a.suite == "jobs"
                    else "AB"
                    if self.a.suite == "queue"
                    else "A"
                )
            ]
        )
        urls = [f"http://127.0.0.1:{s.server_port}" for s in self.nodes]
        if self.a.real:
            urls = ["http://127.0.0.1:8000"]
        self.ca = self.config("dc1", urls[:2], self.pa)
        if len(urls) > 2:
            self.cb = self.config("dc2", urls[2:], self.pb)
        (self.work / "topics.txt").write_text(
            "".join(self.topic(k) + "\n" for k in self.names)
        )
        for cfg in sorted(self.work.glob("*.yml")):
            sp.run([self.bin, "check", "-c", cfg], check=True, timeout=30)
        print((self.work / "topics.txt").read_text(), flush=True)
        if not self.a.run:
            print("Only checked configuration. Pass --run to use the brokers.")
            return
        self.provision()
        self.start("sender", self.ca, self.admin)
        self.start("dc1", self.ca, self.pa)
        if len(urls) > 2:
            self.start("dc2", self.cb, self.pb)
        if "jobs" in self.names:
            n = 2 if len(urls) > 2 else 1
            wait_for(
                lambda: re.search(
                    rf"(?m)^portal_sender_processors {n}(?:\.0+)?\s*$",
                    self.metrics(self.admin),
                ),
                f"roster = {n}",
                55,
            )
            time.sleep(2)
        print("Ready. API port", self.api, flush=True)

    def start(self, role, cfg, admin):
        with (self.work / (role + ".log")).open("ab") as f:
            cmd = [self.bin, "sender" if role == "sender" else "processor", "-c", cfg]
            child = sp.Popen(cmd, stdout=f, stderr=sp.STDOUT)
        self.procs[role] = child

        def ready():
            check(child.poll() is None, role + " exited, see log")
            try:
                return request_local(admin, "/readyz", timeout=2)[0] == 200
            except (OSError, http.client.HTTPException):
                return False

        wait_for(ready, role + " /readyz", 90)

    def metrics(self, port):
        return expect(request_local(port, "/metrics", timeout=3), 200)[2].decode()

    def close(self):
        for key, child in self.procs.items():
            if child.poll() is None:
                port = {"sender": self.admin, "dc1": self.pa, "dc2": self.pb}[key]
                try:
                    (self.work / (key + ".metrics")).write_text(self.metrics(port))
                except (OSError, RuntimeError, http.client.HTTPException) as e:
                    print("metrics:", e)
                child.terminate()
        for child in self.procs.values():
            try:
                child.wait(timeout=12)
            except sp.TimeoutExpired:
                child.kill()
                child.wait()
        for s in self.nodes:
            s.shutdown()
            s.server_close()
            # Record only synthetic tags, paths and timing.
            (self.work / (s.node + ".json")).write_text(
                json.dumps(
                    {
                        "probes": s.probes,
                        "peak": s.peak,
                        "calls": [x[:4] for x in s.seen],
                    },
                    indent=2,
                )
            )
        (self.work / "http.json").write_text(json.dumps(self.trace, indent=2))

    def submit(self, tag, path=IMG, priority=False, want=202, **params):
        headers = {"Authorization": "Bearer synthetic-caller"}
        if priority:
            headers["x-priority"] = "high"
        r = request_local(self.api, path, dict(tag=tag, **params), headers=headers)
        rid = r[1].get("x-portal-id")
        print(tag, r[0], rid, flush=True)
        self.trace.append({"tag": tag, "id": rid, "status": r[0], "path": path})
        expect(r, want)
        check(rid, "Missing x-portal-id")
        return rid, json.loads(r[2])

    def calls(self, tag):
        return [(s.node, x) for s in self.nodes for x in s.seen if x[2] == tag]

    def smoke(self):
        pairs = [
            ("normal", IMG, False, "image"),
            ("fast", IMG, True, "image-priority"),
            ("video", VIDEO, False, "video"),
            ("flux", "/v1/generations/Black-Forest-Labs/FLUX.1-dev", False, "image"),
            ("demo", GEN, False, "video"),
        ]
        sent = [
            (self.submit(tag, path, pri)[0], tag, lane)
            for tag, path, pri, lane in pairs
        ]
        expect(request_local(self.api, "/no-such-route", {}), 404)
        # curl handles an early rejection while uploading as well as 100 Continue.
        status = sp.check_output(
            [
                "curl",
                "-q",
                "--noproxy",
                "*",
                "--max-time",
                "12",
                "-sS",
                "-o",
                os.devnull,
                "-w",
                "%{http_code}",
                "-H",
                "Content-Type: application/json",
                "--data-binary",
                "@-",
                f"http://127.0.0.1:{self.api}" + IMG,
            ],
            input=json.dumps({"tag": "huge", "pad": "a" * 1050000}).encode(),
        )
        check(status == b"413", "body limit: expected 413, got " + repr(status))
        by_lane = {k: self.records(k) for k in self.names[:4]}
        for rid, tag, lane in sent:
            req = [row for row in by_lane[lane] if row.headers.get("tt-id") == rid]
            check(
                len(req) == 1 and json.loads(req[0].body) == {"tag": tag},
                "route/body: " + tag,
            )
            h = req[0].headers
            check(
                h.get("tt-kind") == "request" and "h-authorization" not in h,
                "unsafe envelope",
            )
            check(
                self.calls(tag)[0][1][-1] == "Bearer synthetic-processor",
                "upstream authorization",
            )
            done = [
                row.headers
                for row in by_lane["completions"]
                if row.headers.get("tt-id") == rid
            ]
            check(
                any(
                    d.get("tt-kind") == "completion" and d.get("tt-status") == "202"
                    for d in done
                ),
                "completion " + tag,
            )
        check(
            sum(len(by_lane[k]) for k in self.names[:3]) == 5, "unexpected extra task"
        )
        print("PASS routing, headers, replies, 404, 413", flush=True)

    def expired(self):
        # Stop only this run's local processor. The sender stays connected to RabbitMQ.
        dc = self.procs["dc1"]
        dc.terminate()
        dc.wait(timeout=15)
        print("Waiting for the 30 s sender deadline with no processor...", flush=True)
        r = expect(request_local(self.api, IMG, {"tag": "expired"}), 504)
        check(not self.calls("expired"), "dispatched with no processor")
        rid = r[1].get("x-portal-id")
        records = self.records("image")
        check(
            any(
                x.headers.get("tt-id") == rid
                and json.loads(x.body).get("tag") == "expired"
                for x in records
            ),
            "expired task not found on RabbitMQ",
        )
        self.start("dc1", self.ca, self.pa)
        self.submit("after-restart")
        wait_for(
            lambda: any(
                line.startswith("portal_processor_tasks_total{")
                and 'result="expired"' in line
                and float(line.split()[-1]) > 0
                for line in self.metrics(self.pa).splitlines()
            ),
            "expired metric",
            20,
        )
        check(not self.calls("expired"), "ran a task after its deadline")
        print("PASS 504, expired task skipped, new request accepted")

    def jobs(self):
        a, b, c, _d = self.nodes
        # Each server has a deterministic set of jobs.
        for s in self.nodes:
            s.jobs[s.node] = {"id": s.node, "node": s.node, "status": "completed"}
        _, real = self.submit("async", GEN)
        path = "/v1/jobs/" + real["id"]
        check(
            json.loads(expect(request_local(self.api, path), 200)[2])["node"]
            == real["node"],
            "wrong owner",
        )
        path = "/v1/jobs/B"

        def poll():
            return json.loads(expect(request_local(self.api, path), 200)[2])

        check(poll()["node"] == "B", "cold lookup")
        time.sleep(0.5)
        before = [len(s.seen) for s in self.nodes]
        b.jobs["B"]["status"] = "fresh"
        check(poll()["status"] == "fresh", "cached response instead of owner")
        time.sleep(0.5)
        delta = [len(s.seen) - x for s, x in zip(self.nodes, before)]
        print("Warm poll HTTP calls A,B,C,D:", delta)
        if self.a.cache and delta != [0, 1, 0, 0]:
            raise AssertionError(
                "Warm poll rediscovered owner; inspect owner_cache_events_total and RabbitMQ latency"
            )
        b.jobs["B"]["status"] = "completed"
        merged = expect(request_local(self.api, "/v1/jobs"), 200)
        check(
            {"A", "B", "C", "D", real["id"]} <= {x["id"] for x in json.loads(merged[2])}
            and "x-portal-list-incomplete" not in merged[1],
            "missing jobs",
        )
        expect(request_local(self.api, "/v1/jobs/no-such-id"), 404)
        for p in ["/v1/jobs/B/content/0", VIDEO + "/B/download"]:
            r = expect(request_local(self.api, p, headers={"Range": "bytes=0-2"}), 206)
            check(
                r[2] == b"abc" and r[1].get("content-range") == "bytes 0-2/6", "Range"
            )
        for base, s in [("/v1/jobs/A", a), (VIDEO + "/C", c)]:
            s.jobs[s.node]["status"] = "in_progress"
            expect(request_local(self.api, base + "/cancel", {}), 200)
            check(s.jobs[s.node]["status"] == "cancelled", "cancel")
            expect(request_local(self.api, base, method="DELETE"), 200)
            for method, p in [("POST", base + "/cancel"), ("DELETE", base)]:
                hits = [
                    n.node for n in self.nodes for x in n.seen if x[:2] == (method, p)
                ]
                check(
                    hits == [s.node],
                    "mutation on wrong server or repeated: " + str(hits),
                )
        # A stale hint must not make an existing job disappear.
        c.jobs["B"] = dict(b.jobs.pop("B"), node="C")
        check(poll()["node"] == "C", "stale owner lookup")
        a.offline = True
        partial = expect(request_local(self.api, "/v1/jobs"), 200)
        check("x-portal-list-incomplete" in partial[1], "partial list not marked")
        r = expect(request_local(self.api, "/v1/jobs/uncertain"), 503)
        check(
            b"owner_unknown" in r[2] and r[1].get("retry-after") == "2",
            "uncertain owner",
        )
        a.offline = False
        print(
            "PASS job routing, fresh status, lists, mutations, Range, rediscovery and 503"
        )

    def queue(self):
        a, b = self.nodes
        limit = self.a.threshold
        a.depth = b.depth = limit + 1
        time.sleep(0.7)
        with cf.ThreadPoolExecutor(2) as pool:
            x = pool.submit(self.submit, "blocked1", increment=True)
            y = pool.submit(self.submit, "blocked2", increment=True)
            time.sleep(1)
            rows = self.records("image")
            check(
                {"blocked1", "blocked2"} <= {json.loads(r.body)["tag"] for r in rows},
                "no backlog visible on broker; check sender and broker latency",
            )

            def admitted():
                return self.calls("blocked1") + self.calls("blocked2")

            check(not admitted() and not x.done() and not y.done(), "busy admitted")
            self.check_depth("image", minimum=2)
            b.depth = limit
            wait_for(lambda: len(admitted()) > 0, "admission at threshold", 10)
            time.sleep(0.6)
            check([z[0] for z in admitted()] == ["B"], "threshold not rechecked")
            a.depth = limit
            x.result()
            y.result()
            check(sorted(z[0] for z in admitted()) == ["A", "B"], "bad backlog drain")
            a.depth = limit + 1
            for mode in ["503", "invalid", "missing", "cold", "timeout"]:
                b.mode = mode
                b.depth = 0
                time.sleep(0.25)
                start = b.probes
                wait_for(lambda start=start: b.probes > start, "probe " + mode, 6)
                f = pool.submit(self.submit, "probe-" + mode)
                time.sleep(3.4 if mode == "timeout" else 0.7)
                check(
                    not f.done() and not self.calls("probe-" + mode),
                    "bad probe admitted " + mode,
                )
                b.mode = "ok"
                f.result()
            b.peak = 0
            u = pool.submit(self.submit, "share-img", delay=0.65)
            v = pool.submit(self.submit, "share-video", VIDEO, delay=0.65)
            u.result()
            v.result()
            check(b.peak == 1, "concurrent submissions to same server")
            self.submit("sticky", sequence=[503, 202])
            check(
                [s for s, _ in self.calls("sticky")] == ["B", "B"],
                "retry switched server",
            )
            b.depth = limit + 1
            time.sleep(0.6)
            t = expect(request_local(self.api, "/v1/jobs/B-sticky"), 200)
            check(json.loads(t[2])["node"] == "B", "poll while busy")
        print(
            "PASS backlog, inclusive threshold",
            limit,
            ", failed probes, per-server worker, retries, busy poll",
        )

    def dlq(self):
        wanted = {}
        for tag, seq, code, n, extra in [
            ("recovered", [503, 202], 202, 2, {}),
            ("bad", [400], 400, 1, {}),
            ("deadline", [429], 429, 1, {"after": 3600}),
            ("busy", [429], 429, 2, {"after": 1}),
            ("down", [503], 503, 2, {}),
        ]:
            rid, body = self.submit(tag, sequence=seq, want=code, **extra)
            calls = self.calls(tag)
            check(len(calls) == n, "attempt count: " + tag)
            if tag == "busy":
                check(calls[1][1][3] - calls[0][1][3] >= 0.95, "Retry-After ignored")
            if tag in ["busy", "down"]:
                check(
                    body == {"detail": "synthetic-error", "tag": tag},
                    "last response changed",
                )
                wanted[rid] = (code, "http_status")
        node = self.nodes[0]
        node.mode = "cold"
        time.sleep(0.5)
        with cf.ThreadPoolExecutor(1) as pool:
            refused = pool.submit(self.submit, "refused", want=502)
            wait_for(
                lambda: self.depth("image") == 1, "waiting for queued submission", 10
            )
            node.mode = "refuse_after_probe"
            rid, _ = refused.result()
        wanted[rid] = (502, "connect_error")
        self.wait_letters(wanted)
        requests = {row.headers["tt-id"] for row in self.records("image")}
        dead = self.records("dead")
        check(len(dead) == 3, "expected 3 DLQ records, got " + str(len(dead)))
        for key, h, value in dead:
            rid = key.decode()
            check(rid in wanted and not h, "unexpected DLQ key, duplicate or headers")
            status, reason = wanted.pop(rid)
            check(rid in requests, "unknown source UUID")
            check(
                json.loads(value)
                == {
                    "id": rid,
                    "source_topic": self.topic("image"),
                    "source_kind": "rabbitmq",
                    "reason": reason,
                    "status": status,
                    "attempts": 2,
                },
                "wrong DLQ metadata or extra payload",
            )
        check(not wanted, "missing DLQ record")
        print("PASS HTTP retries, Retry-After, 400, recovery, 502 and DLQ metadata")

    def restart(self):
        # Optional gap test. Aim to interrupt between attempt 1 and the 5 s Retry-After.
        with cf.ThreadPoolExecutor(1) as pool:
            f = pool.submit(self.submit, "restart", sequence=[503], after=5, want=503)
            wait_for(lambda: bool(self.calls("restart")), "first attempt", 10)
            time.sleep(0.6)
            check(
                len(self.calls("restart")) == 1 and not f.done(),
                "missed restart window",
            )
            child = self.procs["dc1"]
            child.kill()
            child.wait()
            self.start("dc1", self.ca, self.pa)
            rid, _ = f.result()
        time.sleep(1)
        n = len(self.calls("restart"))
        rows = [
            json.loads(x.body) for x in self.records("dead") if x.key == rid.encode()
        ]
        self.check_depth("image")
        check(
            sum(x.headers.get("tt-id") == rid for x in self.records("completions"))
            == 1,
            "terminal completion count",
        )
        print("Across restart:", n, "HTTP attempts;", len(rows), "DLQ records", rows)
        check(
            n == 2 and len(rows) == 1 and rows[0].get("attempts") == 2,
            "GAP #5802: retry budget or terminal outcome did not survive redelivery",
        )
        print("PASS this single restart case only")
