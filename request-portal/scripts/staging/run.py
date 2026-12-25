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
import statistics
import subprocess as sp
import sys
import tempfile
import time
from pathlib import Path

from confluent_kafka import Consumer, KafkaError, KafkaException, TopicPartition
from confluent_kafka.admin import AdminClient, ConfigResource, ResourceType
from fixtures import IMG, VIDEO, Run, check, clock, expect, request_local
from report import write_report


def watermarks(consumer, part, timeout=8):
    """The leader can change between metadata discovery and the offset read."""
    end = clock() + timeout
    delay = 0.05
    while True:
        try:
            return consumer.get_watermark_offsets(part, timeout=max(0, end - clock()))
        except KafkaException as exc:
            if (
                exc.args[0].code()
                not in (
                    KafkaError.NOT_LEADER_FOR_PARTITION,
                    KafkaError.LEADER_NOT_AVAILABLE,
                )
                or clock() + delay >= end
            ):
                raise
            time.sleep(delay)
            delay = min(0.5, delay * 2)


class Live(Run):
    def dump(self, name, obj):
        with (self.work / (name + ".jsonl")).open("a") as f:
            f.write(json.dumps(obj) + "\n")

    def kafka_config(self):
        ca, cert, key = self.files
        return {
            "bootstrap.servers": self.a.brokers,
            "security.protocol": "ssl",
            "ssl.ca.location": ca,
            "ssl.certificate.location": cert,
            "ssl.key.location": key,
            "ssl.endpoint.identification.algorithm": "https",
            "allow.auto.create.topics": False,
        }

    def provision(self):
        self.admincli = AdminClient(self.kafka_config())
        names = [self.topic(t) for t in self.names]
        check(
            not set(names).intersection(self.admincli.list_topics(timeout=15).topics),
            "collision",
        )
        self.dump(
            "manifest",
            {
                "topics": names,
                "groups": [self.prefix + "." + x for x in names[:3]],
                "prefix": self.prefix,
            },
        )
        # Even a failed create can leave a subset of our fresh names behind.
        self.owned = names
        for cmd in ["create", "create", "list"]:
            sp.run([self.bin, "topics", cmd, "-c", self.ca], timeout=80, check=True)
        meta = self.admincli.list_topics(timeout=15).topics
        for t in names:
            parts = meta[t].partitions
            rf = [len(p.replicas) for p in parts.values()]
            check(set(rf) == {3}, "replication")
            res = ConfigResource(ResourceType.TOPIC, t)
            cfg = self.admincli.describe_configs([res])[res].result(15)
            props = {k: cfg[k].value for k in ("retention.ms", "max.message.bytes")}
            self.dump(
                "manifest",
                {"topic": t, "partitions": len(parts), "replicas": rf, "config": props},
            )
            if t == self.topic("dead"):
                check(
                    len(parts) == 1
                    and int(props["retention.ms"]) == 86400000
                    and int(props["max.message.bytes"]) == 1048576,
                    "DLQ config",
                )

    def consumer(self, group):
        return Consumer(
            {
                **self.kafka_config(),
                "group.id": group,
                "enable.auto.commit": False,
                "enable.auto.offset.store": False,
                "fetch.message.max.bytes": 25000000,
            }
        )

    def offsets(self, lane, rows, busy=False):
        topic = self.topic(lane)
        c = self.consumer(self.prefix + "." + topic)
        try:
            check(rows, "no source records")
            pos = {
                p: max(x[1] for x in rows if x[0] == p) for p in {x[0] for x in rows}
            }
            for _ in range(20):
                cur = {
                    x.partition: x.offset
                    for x in c.committed(
                        [TopicPartition(topic, p) for p in pos], timeout=8
                    )
                }
                self.dump(
                    "offsets",
                    {
                        "topic": topic,
                        "busy": busy,
                        "committed": cur,
                        "last": pos,
                        "lag": {p: o + 1 - max(0, cur[p]) for p, o in pos.items()},
                    },
                )
                if busy:
                    check(
                        all(
                            cur[p] <= o
                            for p, o, _, _, v in rows
                            if json.loads(v).get("tag", "").startswith("blocked")
                        ),
                        "premature ack",
                    )
                    return
                if all(cur[p] == o + 1 for p, o in pos.items()):
                    return
                time.sleep(0.5)
            raise AssertionError("commit not observed")
        finally:
            c.close()

    def records(self, lane):
        topic = self.topic(lane)
        c = self.consumer(self.prefix + "-read")
        try:
            parts = c.list_topics(topic, timeout=12).topics[topic].partitions
            assign = []
            count = 0
            for i in parts:
                lo, hi = watermarks(c, TopicPartition(topic, i))
                count += hi - lo
                if hi > lo:
                    assign.append(TopicPartition(topic, i, lo))
            if not count:
                return []
            c.assign(assign)
            rows = []
            until = clock() + 30
            while len(rows) < count and clock() < until:
                m = c.poll(0.5)
                if m is None:
                    continue
                check(not m.error(), str(m.error()))
                h = {
                    k: (v or b"").decode(errors="replace") for k, v in m.headers() or []
                }
                rows.append(
                    (m.partition(), m.offset(), m.key() or b"", h, m.value() or b"")
                )
                self.dump(
                    "records",
                    {
                        "topic": topic,
                        "partition": m.partition(),
                        "offset": m.offset(),
                        "id": h.get("tt-id"),
                        "kind": h.get("tt-kind"),
                        "status": h.get("tt-status"),
                        "bytes": len(m.value() or b""),
                        "key": m.key().decode(errors="replace")
                        if lane == "dead" and m.key()
                        else None,
                    },
                )
            check(len(rows) == count, "read incomplete")
            return rows
        finally:
            c.close()

    def finish(self):
        try:
            self.close()
        finally:
            if not self.a.keep_topics:
                self.cleanup_topics()

    def cleanup_topics(self):
        failed = []
        for topic in getattr(self, "owned", []):
            row = {"topic": topic, "deleted": False}
            try:
                self.admincli.delete_topics([topic], request_timeout=15)[topic].result(
                    20
                )
                row["deleted"] = True
            except Exception as exc:  # noqa: BLE001 - continue with remaining topics
                if (
                    isinstance(exc, KafkaException)
                    and exc.args
                    and isinstance(exc.args[0], KafkaError)
                    and exc.args[0].code() == KafkaError.UNKNOWN_TOPIC_OR_PART
                ):
                    row["absent"] = True
                else:
                    failed.append(topic)
                    row["error"] = type(exc).__name__
            try:
                self.dump("cleanup", row)
            except OSError:
                print("Could not write cleanup evidence:", row, file=sys.stderr)
                failed.append(topic)
        check(not failed, "cleanup failed for " + repr(failed))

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
            result.returncode != 0 and self.topic("absent") in result.stdout,
            "missing topic not flagged",
        )

    def disabled(self):
        self.submit("failed", sequence=[503], want=503)
        check(len(self.calls("failed")) == 2, "expected 2 calls")
        self.offsets("image", self.records("image"))
        check(
            self.topic("dead") not in self.admincli.list_topics(timeout=12).topics,
            "unexpected dead topic",
        )

    def slow(self):
        rid, _ = self.submit("timeout", delay=3, want=504)
        self.offsets("image", self.records("image"))
        check(
            not self.records("dead") and len(self.calls("timeout")) == 1,
            "timeout was dead-lettered or retried",
        )
        check(
            any(
                x[3].get("tt-id") == rid and x[3].get("tt-status") == "504"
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
            self.offsets("image", rows, True)
            dc = self.procs["dc1"]
            dc.kill()
            dc.wait()
            self.start("dc1", self.ca, self.pa)
            check(not self.calls("blocked-restart"), "early POST after restart")
            a.depth = 0
            f.result()
            check(len(self.calls("blocked-restart")) == 1, "lost/duplicate")
            self.offsets("image", rows)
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
            counts == [5, 5] and not sum(s.probes for s in self.nodes),
            "round robin " + str(counts),
        )
        self.perf(1, 30)
        self.perf(10, 50, 0, VIDEO)

    def stressjobs(self):
        for i in range(24):
            self.submit("dist" + str(i))
        print("submit distribution", [(s.node, len(s.jobs)) for s in self.nodes])
        check(all(s.jobs for s in self.nodes), "not all servers received submissions")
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
        self.offsets("image", req)
        done = self.records("completions")
        dead = self.records("dead")
        for rid, status, calls in sent:
            [(p, o, _, h, _)] = [r for r in req if r[3].get("tt-id") == rid]
            check("h-authorization" not in h, "auth leaked")
            matches = [r for r in done if r[3].get("tt-id") == rid]
            check(
                len(matches) == 1 and matches[0][3].get("tt-status") == str(status),
                "completion",
            )
            dl = [
                (hdr, json.loads(val))
                for _, _, key, hdr, val in dead
                if key == rid.encode()
            ]
            expected = (
                [
                    (
                        {},
                        {
                            "id": rid,
                            "source_topic": self.topic("image"),
                            "partition": p,
                            "offset": o,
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
                    "partition": p,
                    "offset": o,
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
            [(p, o, _, h, _)] = [x for x in req if x[3].get("tt-id") == rid]
            check(
                "h-authorization" not in h
                and any(
                    x[3].get("tt-id") == rid and x[3].get("tt-status") == "202"
                    for x in self.records("completions")
                ),
                "completion",
            )
            self.offsets(lane, req)
            result.update(topic=self.topic(lane), partition=p, offset=o)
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
    "dlq": ("dlq", "restart", "budget1", "budget2", "budget3", "invalid", "slow"),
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
    args.brokers = required("BROKERS")
    args.files = [
        str(Path(required("TLS_" + part)).resolve()) for part in ("CA", "CERT", "KEY")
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
            r.offsets("image", r.records("image"))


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
