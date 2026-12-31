# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Opt-in mTLS broker checks. Run with --help for setup and scenarios."""

import argparse
import concurrent.futures as cf
import hashlib
import http.client
import io
import json
import os
import re
import secrets
import signal
import ssl
import statistics
import subprocess as sp
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote, urlsplit

import pika
from fixtures import GEN, IMG, VIDEO, Run, check, clock, expect, request_local, wait_for
from report import write_report


class Record(NamedTuple):
    key: bytes
    headers: dict
    body: bytes


def decode_message(lane, properties, body):
    if lane == "dead":
        return Record(properties.message_id.encode(), properties.headers or {}, body)
    size = int.from_bytes(body[:4], "big")
    check(0 < size <= len(body) - 4, "invalid portal frame")
    key, headers, _timestamp = json.loads(body[4 : 4 + size])
    return Record(
        bytes(key),
        {k: bytes(v).decode(errors="replace") for k, v in headers},
        body[4 + size :],
    )


class Live(Run):
    def dump(self, name, obj):
        with (self.work / (name + ".jsonl")).open("a") as f:
            f.write(json.dumps(obj) + "\n")

    @contextmanager
    def channel(self):
        check(self.a.run, "broker access requires --run")
        url = urlsplit(os.environ["REQUEST_PORTAL_TEST_AMQPS_URL"])
        check(url.scheme == "amqps" and url.hostname, "expected an AMQPS URL")
        check(
            url.query in ("", "auth_mechanism=external"),
            "unsupported AMQPS URL options",
        )
        ca, cert, key = self.files
        tls = ssl.create_default_context(cafile=ca)
        tls.load_cert_chain(cert, key)
        if url.query:
            credentials = pika.credentials.ExternalCredentials()
        else:
            check(url.username and url.password, "provide credentials or EXTERNAL")
            credentials = pika.PlainCredentials(
                unquote(url.username), unquote(url.password)
            )
        params = pika.ConnectionParameters(
            host=url.hostname,
            port=url.port or 5671,
            virtual_host=unquote(url.path[1:]) or "/",
            credentials=credentials,
            ssl_options=pika.SSLOptions(tls, url.hostname),
            socket_timeout=10,
            stack_timeout=20,
            blocked_connection_timeout=15,
        )
        with pika.BlockingConnection(params) as conn:
            yield conn.channel()

    def exists(self, kind, name):
        try:
            with self.channel() as ch:
                if kind == "exchange":
                    ch.exchange_declare(exchange=name, passive=True)
                else:
                    ch.queue_declare(queue=name, passive=True)
            return True
        except pika.exceptions.ChannelClosedByBroker as exc:
            if exc.reply_code != 404:
                raise
            return False

    def provision(self):
        queues = [self.topic(t) for t in self.names if t not in ("jobs", "completions")]
        # Observe copies on separate bindings. Never consume the processor's input.
        # Do not amplify benchmark traffic with observation queues.
        lanes = (
            []
            if self.a.scenario
            in (
                "load",
                "baseline",
                "fairness",
                "stressjobs",
                "nocache",
                "invalid",
                "replay",
            )
            else [t for t in self.names if t != "jobs"]
        )
        self.observers = {lane: self.topic("observe-" + lane) for lane in lanes}
        self.observed = {lane: [] for lane in lanes}
        resources = [("queue", q) for q in [*queues, *self.observers.values()]] + [
            ("exchange", self.prefix)
        ]
        for kind, name in resources:
            check(not self.exists(kind, name), "collision: " + name)
        self.dump("manifest", {"resources": resources})
        self.owned = resources
        for cmd in ["create", "create", "list"]:
            sp.run([self.bin, "topics", cmd, "-c", self.ca], timeout=80, check=True)
        with self.channel() as ch:
            for name in queues:
                ch.queue_declare(
                    queue=name,
                    durable=True,
                    arguments={"x-queue-type": "quorum", "x-delivery-limit": -1},
                )
            for lane, name in self.observers.items():
                route = self.topic(lane)
                if lane == "completions":
                    route += ":" + self.prefix + "sender"
                ch.queue_declare(
                    queue=name, durable=True, arguments={"x-expires": 3600000}
                )
                ch.queue_bind(queue=name, exchange=self.prefix, routing_key=route)

    def depth(self, lane):
        with self.channel() as ch:
            return ch.queue_declare(
                queue=self.topic(lane), passive=True
            ).method.message_count

    def check_depth(self, lane, minimum=0):
        with self.channel() as ch:

            def ready():
                return ch.queue_declare(
                    queue=self.topic(lane), passive=True
                ).method.message_count

            wait_for(
                lambda: ready() >= minimum if minimum else ready() == 0,
                "unexpected ready count",
                10,
            )
            self.dump("queues", {"queue": self.topic(lane), "ready": ready()})

    def wait_letters(self, ids):
        wait_for(
            lambda: all(
                (self.work / "journal" / (rid + ".letter")).is_file() for rid in ids
            ),
            "confirmed DLQ index",
            15,
        )

    def records(self, lane):
        with self.channel() as ch:
            while True:
                method, props, body = ch.basic_get(
                    queue=self.observers[lane], auto_ack=True
                )
                if method is None:
                    break
                row = decode_message(lane, props, body)
                self.observed[lane].append(row)
                self.dump(
                    "records",
                    {
                        "lane": lane,
                        "id": row.headers.get("tt-id"),
                        "bytes": len(row.body),
                    },
                )
        return self.observed[lane]

    def finish(self):
        try:
            self.close()
        finally:
            if not self.a.keep_topics:
                self.cleanup_topics()

    def cleanup_topics(self):
        failed = []
        for kind, name in getattr(self, "owned", []):
            deleted = False
            try:
                with self.channel() as ch:
                    if kind == "queue":
                        ch.queue_delete(queue=name)
                    else:
                        ch.exchange_delete(exchange=name)
                deleted = True
            except pika.exceptions.ChannelClosedByBroker as exc:
                deleted = exc.reply_code == 404
            except (pika.exceptions.AMQPError, OSError):
                pass
            self.dump("cleanup", {"name": name, "deleted": deleted})
            if not deleted:
                failed.append(name)
        check(not failed, "cleanup failed: " + str(failed))

    def command(self, *args):
        return [self.bin, "dlq", "-c", str(self.ca), *args]

    def query(self, *args):
        return json.loads(sp.check_output(self.command(*args), timeout=12))

    def exercise_replay(self, automatic):
        tag = "automatic" if automatic else "manual"
        rid, _ = self.submit(tag, path=GEN, sequence=[503, 503, 202], want=503)

        def recorded():
            chain = self.query("inspect", "--id", rid)
            return isinstance(chain, list) and "failure" in chain[0]

        wait_for(lambda: (self.work / "journal" / rid).exists(), "journal created")
        wait_for(recorded, "DLQ acknowledged", 12)
        if not automatic:
            args = ["replay", "--id", rid]
            check(self.query(*args, "--dry-run")["decision"] == "eligible", "dry run")
            check(len(self.calls(tag)) == 2, "dry run dispatched")
            decision = self.query(*args)["decision"]
            check("published" in decision, "publish")
            duplicate = self.query(*args)["decision"]
            check(duplicate == {"duplicate": decision["published"]}, "duplicate")

        def recovered():
            result = self.query("inspect", "--id", rid)[-1]
            return result.get("job_id") == "A-" + tag

        wait_for(recovered, "job ID recovered", 20)
        expect(request_local(self.nodes[0].server_port, "/v1/jobs/A-" + tag), 200)
        check(len(self.calls(tag)) == 3, "unexpected dispatch count")
        self.dump("replay", {"scenario": tag, "id": rid, "status": "PASS"})

    def replay(self):
        self.exercise_replay(False)
        with (self.work / "worker.log").open("ab") as log:
            worker = sp.Popen(self.command("worker"), stderr=log, stdout=log)
            try:
                self.exercise_replay(True)
                check(worker.poll() is None, "worker stopped")
                (self.work / "worker.metrics").write_text(self.metrics(self.pb))
            finally:
                worker.terminate()
                try:
                    worker.wait(timeout=12)
                except sp.TimeoutExpired:
                    worker.kill()
                    worker.wait()

    def invalid(self):
        for t in ("bad topic!", self.topic("image"), self.topic("completions")):
            p = self.work / "invalid.yml"
            p.write_text(self.ca.read_text().replace(self.topic("dead"), t))
            result = sp.run(
                [self.bin, "check", "-c", p],
                stdout=sp.PIPE,
                stderr=sp.STDOUT,
                text=True,
                check=False,
                timeout=20,
            )
            check(
                result.returncode != 0 and "dead_letter_topic" in result.stdout,
                "config validation " + t,
            )
        missing = self.work / "missing.yml"
        missing.write_text(
            self.ca.read_text().replace(self.topic("dead"), self.topic("absent"))
        )
        result = sp.run(
            [self.bin, "topics", "list", "-c", missing],
            stdout=sp.PIPE,
            stderr=sp.STDOUT,
            text=True,
            check=False,
            timeout=45,
        )
        check(
            result.returncode != 0,
            "missing topic not flagged",
        )

    def disabled(self):
        self.submit("failed", sequence=[503], want=503)
        check(len(self.calls("failed")) == 2, "expected 2 calls")
        self.check_depth("image")
        check(
            not self.exists("queue", self.topic("dead")),
            "unexpected dead topic",
        )

    def slow(self):
        rid, _ = self.submit("timeout", delay=3, want=504)
        self.check_depth("image")
        check(
            not self.records("dead") and len(self.calls("timeout")) == 1,
            "timeout was dead-lettered or retried",
        )
        check(
            any(
                x.headers.get("tt-id") == rid and x.headers.get("tt-status") == "504"
                for x in self.records("completions")
            ),
            "missing timeout completion",
        )

    def recovery(self):
        a, b = self.nodes
        a.depth = b.depth = 9
        time.sleep(0.5)
        with cf.ThreadPoolExecutor(1) as pool:
            f = pool.submit(self.submit, "blocked-restart")
            time.sleep(1)
            rows = self.records("image")
            check(len(rows) == 1, "missing backlog")
            self.check_depth("image", minimum=1)
            dc = self.procs["dc1"]
            dc.kill()
            dc.wait()
            self.start("dc1", self.ca, self.pa)
            check(not self.calls("blocked-restart"), "early POST after restart")
            a.depth = 0
            f.result()
            check(len(self.calls("blocked-restart")) == 1, "lost/duplicate")
            self.check_depth("image")
        dc = self.procs["sender"]
        dc.terminate()
        dc.wait(timeout=15)
        self.start("sender", self.ca, self.admin)
        self.submit("after-sender")
        check(len(self.calls("after-sender")) == 1, "sender recovery")

    def baseline(self):
        for i in range(10):
            self.submit("round" + str(i))
        counts = [sum(x[2].startswith("round") for x in s.seen) for s in self.nodes]
        check(
            sum(counts) == 10 and all(s.probes for s in self.nodes),
            "dispatches and capacity probes " + str(counts),
        )
        self.perf(1, 30)
        self.perf(10, 50, 0, VIDEO)

    def stressjobs(self):
        for i in range(24):
            self.submit("dist" + str(i))
        print("submit distribution", [(s.node, len(s.jobs)) for s in self.nodes])
        # Pull workers need not split short bursts evenly. Give each idle
        # fixture a turn so the polling test always covers both sites.
        for target in self.nodes:
            if target.jobs:
                continue
            for server in self.nodes:
                server.depth = 0 if server is target else 1
            try:
                time.sleep(0.5)
                self.submit("seed-" + target.node)
                check(target.jobs, "no job on " + target.node)
            finally:
                for server in self.nodes:
                    server.depth = 0
        ids = [next(iter(s.jobs)) for s in self.nodes]

        def poll(i):
            jid = ids[i % 4]
            r = expect(request_local(self.api, "/v1/jobs/" + jid), 200)
            check(json.loads(r[2])["id"] == jid, "poll correlation")

        with cf.ThreadPoolExecutor(10) as pool:
            list(pool.map(poll, range(100)))
        for n in self.nodes:
            print(n.node, "HTTP calls", len(n.seen))
        dc = self.procs["dc2"]
        dc.terminate()
        dc.wait(timeout=15)
        time.sleep(6)
        check(
            "x-portal-list-incomplete"
            in expect(request_local(self.api, "/v1/jobs"), 200)[1],
            "partial roster",
        )
        self.start("dc2", self.cb, self.pb)
        time.sleep(3)
        poll(3)

    def budget(self):
        n = self.a.attempts
        cases = [
            [200],
            [202],
            [503, 202],
            [429, 202],
            [429],
            [503],
            [400],
            [401],
            [403],
            [404],
            [422],
        ] + [[503], [202], [429]] * 4

        def one(x):
            i, seq = x
            tag = "batch" + str(i)
            calls = (
                min(n, len(seq)) if len(seq) > 1 else n if seq[0] in (429, 503) else 1
            )
            code = seq[min(calls - 1, len(seq) - 1)]
            rid, _ = self.submit(tag, sequence=seq, want=code, prompt="private-marker")
            check(len(self.calls(tag)) == calls, "attempt count")
            return rid, code, calls

        with cf.ThreadPoolExecutor(6) as pool:
            sent = list(pool.map(one, enumerate(cases)))
        req = self.records("image")
        self.check_depth("image")
        self.wait_letters([rid for rid, status, _ in sent if status in (429, 503)])
        done = self.records("completions")
        dead = self.records("dead")
        for rid, status, calls in sent:
            [(_, h, _)] = [r for r in req if r.headers.get("tt-id") == rid]
            check("h-authorization" not in h, "auth leaked")
            matches = [r for r in done if r.headers.get("tt-id") == rid]
            check(
                len(matches) == 1
                and matches[0].headers.get("tt-status") == str(status),
                "completion",
            )
            dl = [
                (hdr, json.loads(val)) for key, hdr, val in dead if key == rid.encode()
            ]
            expected = (
                [
                    (
                        {},
                        {
                            "id": rid,
                            "source_topic": self.topic("image"),
                            "source_kind": "rabbitmq",
                            "reason": "http_status",
                            "status": status,
                            "attempts": n,
                        },
                    )
                ]
                if status in (429, 503)
                else []
            )
            self.dump(
                "budget",
                {
                    "id": rid,
                    "status": status,
                    "attempts": calls,
                    "dlq": len(dl),
                },
            )
            check(dl == expected, "DLQ mismatch " + rid)
        check(
            len(dead) == sum(s in (429, 503) for _, s, _ in sent),
            "unexpected dead letter",
        )

    def perf(self, c, total, size=0, lane=IMG):
        tag = secrets.token_hex(4)
        before = sum(s.probes for s in self.nodes)

        def one(i):
            key = tag + str(i)
            payload = {"tag": key, "pad": ""}
            payload["pad"] = "x" * max(0, size - len(json.dumps(payload)))
            t = clock()
            try:
                st, h, b = request_local(self.api, lane, payload)
                return {
                    "tag": key,
                    "ms": (clock() - t) * 1000,
                    "ok": st == 202 and json.loads(b)["id"].endswith(key),
                    "code": st,
                    "id": h.get("x-portal-id"),
                    "queue": h.get("x-portal-queue-ms"),
                    "execution": h.get("x-portal-exec-ms"),
                }
            except (
                OSError,
                http.client.HTTPException,
                ValueError,
                KeyError,
                TypeError,
            ) as err:
                return {
                    "tag": key,
                    "ms": (clock() - t) * 1000,
                    "ok": False,
                    "code": type(err).__name__,
                }

        t = clock()
        with cf.ThreadPoolExecutor(c) as pool:
            rows = list(pool.map(one, range(total)))
        dt = clock() - t
        xs = sorted(x["ms"] for x in rows)
        for x in rows:
            self.dump("samples", x)
        counts = [len(self.calls(r["tag"])) for r in rows]
        result = dict(
            case=self.a.scenario,
            concurrency=c,
            total=total,
            payload=size,
            success=sum(r["ok"] for r in rows),
            failure=sum(not r["ok"] for r in rows),
            timeout=sum(r["code"] in (504, "TimeoutError") for r in rows),
            duplicates=sum(max(0, n - 1) for n in counts),
            missing=sum(n == 0 for n in counts),
            rps=total / dt,
            min=min(xs),
            mean=statistics.mean(xs),
            max=max(xs),
            probes_s=(sum(s.probes for s in self.nodes) - before) / dt,
            **{"p" + str(q): xs[(q * total - 1) // 100] for q in [50, 90, 95, 99]},
        )
        self.dump("performance", result)
        print(result)
        check(
            all(x.get("id") for x in rows)
            and result["success"] == total
            and not result["duplicates"]
            and not result["missing"]
            and len({x.get("id") for x in rows}) == total,
            "load errors",
        )

    def sample_liveness(self, mode):
        # A transient probe failure must not abandon a running generation.
        row = {"phase": mode, "utc": time.time()}
        try:
            status, _, raw = request_local(8000, "/tt-liveness", timeout=10)
            row["status"] = status
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise TypeError("invalid liveness response")
            ready, queue = data.get("model_ready"), data.get("queue_size")
            row["ready"] = ready if type(ready) is bool else None
            row["queue"] = queue if type(queue) is int else None
            ok = status == 200 and ready is True and type(queue) is int
        except (OSError, http.client.HTTPException, ValueError, TypeError) as exc:
            row["error"] = type(exc).__name__
            ok = False
        self.dump("liveness", {**row, "ok": ok})
        return ok

    def galaxy(self, direct):
        port = 8000 if direct else self.api
        mode = "direct" if direct else "portal"
        video = self.a.scenario == "video"
        headers = (
            {"Authorization": "Bearer " + os.environ["REQUEST_PORTAL_MEDIA_KEY"]}
            if direct
            else {}
        )

        def call(path, data=None, timeout=40):
            return request_local(port, path, data, headers=headers, timeout=timeout)

        lane = "video" if video else "image"
        path = "/v1/generations/" + (
            "lightx2v/minimax-h3-fl2va-lightx2v"
            if video
            else "black-forest-labs/flux-3-image-klein"
        )
        payload = (
            {
                "prompt": "A blue paper boat floating on a calm lake",
                "duration": 5,
                "aspect_ratio": "16:9",
            }
            if video
            else {
                "prompt": "A small blue ceramic cup on a white table",
                "size": "1K",
                "seed": 7,
            }
        )

        check(self.sample_liveness(mode), "liveness missing readiness or queue size")
        t = clock()
        r = call(path, payload, timeout=120)
        print(mode, "submit", r[0], flush=True)
        check(r[0] == 202, "submit HTTP " + str(r[0]))
        data = json.loads(r[2])
        jid = data.get("id") or data["job_id"]
        rid = r[1].get("x-portal-id")
        check(re.fullmatch("[a-zA-Z0-9_.-]+", jid), "invalid id")
        uri = "/v1/jobs/" + jid
        print("accepted", jid, rid, flush=True)
        while clock() - t < 400:
            self.sample_liveness(mode)
            st, _, raw = call(uri)
            self.dump(
                "poll",
                {
                    "mode": mode,
                    "job": jid,
                    "request": rid,
                    "http": st,
                    "elapsed": clock() - t,
                },
            )
            check(st == 200, "poll HTTP " + str(st))
            j = json.loads(raw)
            if j["status"] == "completed":
                break
            if j["status"] in ["failed", "cancelled", "canceled"]:
                raise AssertionError(j["status"])
            time.sleep(1)
        else:
            raise TimeoutError("poll")
        st, _, content = call(uri + "/content/0")
        check(st == 200 and content, "download")
        if video:
            file = self.work / (mode + ".mp4")
            file.write_bytes(content)
            check(b"ftyp" in content[:48], "MP4 header")
            sp.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-xerror",
                    "-i",
                    str(file),
                    "-frames:v",
                    "1",
                    "-f",
                    "null",
                    "-",
                ],
                timeout=60,
                check=True,
            )
            im = argparse.Namespace(format="MP4", size=None)
        else:
            from PIL import Image

            im = Image.open(io.BytesIO(content))
            im.load()
            check(
                im.format in ("JPEG", "PNG", "WEBP") and min(im.size) > 0,
                "invalid output",
            )
            (self.work / (mode + "." + im.format.lower())).write_bytes(content)
        result = {
            "job_id": jid,
            "request_id": rid,
            "metrics": {
                "mode": mode,
                "bytes": len(content),
                "format": im.format,
                "size": im.size,
                "elapsed": clock() - t,
                "status": "completed",
                "sha256": hashlib.sha256(content).hexdigest(),
                "headers": {k: v for k, v in r[1].items() if k.startswith("x-portal-")},
            },
        }
        check(self.sample_liveness(mode), "post-generation liveness")
        if not direct:
            check(rid, "missing portal id")
            req = self.records(lane)
            [(_, h, _)] = [x for x in req if x.headers.get("tt-id") == rid]
            check(
                "h-authorization" not in h
                and any(
                    x.headers.get("tt-id") == rid
                    and x.headers.get("tt-status") == "202"
                    for x in self.records("completions")
                ),
                "completion",
            )
            self.check_depth(lane)
            result.update(topic=self.topic(lane))
        self.dump("generation", result)
        print("RESULT " + json.dumps(result), flush=True)


SCENARIOS = {
    "base": ("smoke", "expired", "load", "disabled"),
    "jobs": ("jobs", "nocache", "stressjobs"),
    "queue": (
        "queue0",
        "queue1",
        "queue2",
        "fairness",
        "baseline",
        "recovery",
        "image",
        "video",
    ),
    "dlq": (
        "replay",
        "dlq",
        "restart",
        "budget1",
        "budget2",
        "budget3",
        "invalid",
        "slow",
    ),
}


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scenario", choices=[k for cases in SCENARIOS.values() for k in cases]
    )
    parser.add_argument(
        "--binary", type=Path, default=Path("target/debug/request-portal")
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/request-portal.yml"),
        help="Use generation routes from this checkout",
    )
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument(
        "--run",
        action="store_true",
        help="Create isolated topics and execute the scenario",
    )
    parser.add_argument(
        "--keep-topics",
        action="store_true",
        help="Leave this run's topics for inspection",
    )
    args = parser.parse_args(argv)

    def required(name):
        value = os.environ.get("REQUEST_PORTAL_TEST_" + name)
        if not value:
            parser.error("set REQUEST_PORTAL_TEST_" + name)
        return value

    k = args.scenario
    if args.run and not required("AMQPS_URL").startswith("amqps://"):
        parser.error("expected AMQPS URL")
    args.files = [
        str(Path(required("AMQP_" + part)).resolve()) for part in ("CA", "CERT", "KEY")
    ]
    args.suite = next(s for s, cases in SCENARIOS.items() if k in cases)
    args.real = k in ("image", "video")
    if args.real and not re.fullmatch(
        r"[A-Za-z0-9._~+/=-]+", os.environ.get("REQUEST_PORTAL_MEDIA_KEY", "")
    ):
        parser.error("set REQUEST_PORTAL_MEDIA_KEY for the local media server")
    args.cache = 0 if k == "nocache" else 16384
    args.threshold = int(k[-1]) if k.startswith("queue") else 0
    args.load = k == "load"
    args.attempts = int(k[-1]) if k.startswith("budget") else 2
    if not args.binary.is_file() or not os.access(args.binary, os.X_OK):
        parser.error("build the portal or supply --binary")
    args.output = args.output.resolve()
    args.output.mkdir(exist_ok=True, parents=True)
    return args


def exercise(r):
    k = r.a.scenario
    if r.a.real:
        r.galaxy(True)
        r.galaxy(False)
        return
    for port in (r.admin, r.pa):
        for route in ("/healthz", "/readyz", "/info", "/metrics"):
            status = request_local(port, route)[0]
            r.dump("health", {"port": port, "path": route, "status": status})
            check(status == 200, route + " " + str(status))
    if k.startswith("budget"):
        r.budget()
    elif k == "load":
        for size in (1024, 102400, 1048576, 8388608):
            r.perf(1, 1, size)
        for c, m in [(1, 50), (10, 150), (50, 300), (100, 500)]:
            r.perf(c, m)
    elif k == "fairness":
        r.nodes[1].depth = 10
        time.sleep(3)
        print("idle probes", [s.probes for s in r.nodes])
        r.perf(1, 30)
        r.perf(10, 50, 0, VIDEO)
    else:
        if k in ("dlq", "jobs", "expired", "queue0"):
            r.smoke()
        if k in ("jobs", "nocache"):
            r.jobs()
            r.nodes[2].latency = 0.16
            for _ in range(3):
                before = [len(s.seen) for s in r.nodes]
                expect(request_local(r.api, "/v1/jobs/B"), 200)
                time.sleep(0.4)
                print(
                    "slow owner delta",
                    [len(s.seen) - v for s, v in zip(r.nodes, before)],
                )
        elif k.startswith("queue"):
            r.queue()
        else:
            getattr(r, k)()
        if k in ("dlq", "restart") or k.startswith("queue"):
            r.check_depth("image")


def main():
    os.umask(0o077)
    args = options()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    run = Live(args)
    status = "FAILED"
    start = clock()
    try:
        run.setup()
        if args.run:
            exercise(run)
            status = "PASS"
        else:
            status = "CHECK ONLY"
    finally:
        try:
            run.finish()
        except Exception:
            status = "CLEANUP FAILED"
            raise
        finally:
            write_report(run.work, args.scenario, status, clock() - start)
    print(status, args.scenario)


if __name__ == "__main__":
    main()
