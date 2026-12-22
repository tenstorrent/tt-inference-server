#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The canary monitor on a multihost mesh, on ONE T3K under `tt-run` (2 ranks).

Starts the server through `run_tt_run_t3k.sh` with fast canary settings and checks, from one
start:

  1. idle: shallow probes (a barrier over every rank) and deep probes (the device check on
     every rank, on its own chips) are answered, nothing fails, the state is healthy
  2. a real job completes while the monitor is running; no probe is answered during the
     job; the video is the same as the one a multihost run gives without the monitor
     (--reference, md5)
  3. a follower that is stopped (SIGSTOP) while idle: the probes time out, the state goes
     to DEAD and /tt-liveness and /health answer 503; after SIGCONT it recovers
  4. SIGTERM to rank 0 while idle: the monitor stops, every rank exits, nothing holds the
     chips

Nothing else may use the chips. The launcher gets its folders from the environment, not
from the command line: export TT_METAL_HOME (the tt-metal folder) and TT_DIT_CACHE_DIR (the
tt_dit weight cache), and OPENAI_API_KEY if the server should not use the default key. The
server listens on 8000. Run, from cpp_server:

    TT_METAL_HOME=<tt-metal> TT_DIT_CACHE_DIR=<tt_dit weight cache> \
        python3 tests/video/real_device/multihost/canary_cases.py [--reference <md5>]

With `--i2v-image <png>` the same checks run on the Wan2.2 I2V deployment (every job
conditions on that image at frame 0).
"""

import argparse
import base64
import hashlib
import http.client
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_SCRIPT = os.path.join(HERE, "run_tt_run_t3k.sh")
GEN = "/v1/videos/generations"
KEY = os.environ.get("OPENAI_API_KEY", "your-secret-key")
REQUEST = {"prompt": "a red ball rolling on grass", "seed": 7, "num_inference_steps": 4}
CANARY_ENV = [
    "CANARY_GATE_READINESS=1",
    "CANARY_STARTUP_GRACE_SECONDS=5",
    "CANARY_WAIT_SECONDS=2",
    "CANARY_TICK_SECONDS=0.5",
    "CANARY_PROBE_TIMEOUT_SECONDS=5",
    "CANARY_DEAD_MISSES=3",
    "CANARY_DEEP_PROBE_ENABLED=1",
    "CANARY_DEEP_EVERY_N=3",
    "CANARY_DEEP_PROBE_TIMEOUT_SECONDS=60",
]
results = []
T0 = time.time()


def p(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def note(ok, name, detail=""):
    results.append(bool(ok))
    p("PASS" if ok else "FAIL", name, detail)


def call(port, method, path, body=None, raw=False):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    headers = {"authorization": f"Bearer {KEY}"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["content-type"] = "application/json"
    try:
        conn.request(method, path, data, headers)
        resp = conn.getresponse()
        content = resp.read()
        if raw:
            return resp.status, content
        try:
            return resp.status, json.loads(content or b"{}")
        except ValueError:
            return resp.status, {}
    except OSError:
        return 0, {}
    finally:
        conn.close()


def metric(port, name, label):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", "/metrics")
        text = conn.getresponse().read().decode()
    except OSError:
        return 0.0
    finally:
        conn.close()
    for line in text.splitlines():
        if line.startswith(name + "{") and label in line:
            return float(line.rsplit(" ", 1)[1])
    return 0.0


def probes(port, depth):
    return metric(port, "tt_canary_probe_latency_seconds_count", f'depth="{depth}"')


def failures(port, depth):
    return metric(port, "tt_canary_failures_total", f'depth="{depth}"')


def state(port):
    """canary_state, or None when /tt-liveness answers without it (the gate's 503 body)."""
    status, body = call(port, "GET", "/tt-liveness")
    return body.get("canary_state") if status == 200 else f"http{status}"


def chips_held():
    out = subprocess.run(
        "lsof /dev/tenstorrent/* 2>/dev/null",
        shell=True,
        capture_output=True,
        text=True,
    ).stdout
    return [ln for ln in out.splitlines()[1:] if ln.strip()]


def children(pid, name):
    out = subprocess.run(
        ["pgrep", "-P", str(pid), "-x", name], capture_output=True, text=True
    ).stdout
    return [int(x) for x in out.split()]


def wait_until(fn, timeout, step=1.0):
    end = time.time() + timeout
    while time.time() < end:
        value = fn()
        if value:
            return value
        time.sleep(step)
    return None


def run_job(port):
    path = GEN + "/i2v" if "image_prompts" in REQUEST else GEN
    status, body = call(port, "POST", path, REQUEST)
    if status != 202:
        return None, None
    jid = body["id"]
    final = wait_until(
        lambda: (lambda s: s if s in ("completed", "failed", "cancelled") else None)(
            call(port, "GET", f"{GEN}/{jid}")[1].get("status")
        ),
        900,
        3,
    )
    status, data = call(port, "GET", f"{GEN}/{jid}/download", raw=True)
    return final, hashlib.md5(data).hexdigest() if status == 200 else None


def environment_problem():
    """What is missing from the environment the launcher inherits, or None."""
    metal = os.environ.get("TT_METAL_HOME", "")
    if not os.path.isfile(os.path.join(metal, "python_env", "bin", "activate")):
        return "TT_METAL_HOME must be the tt-metal folder (python_env/bin/activate)"
    if not os.path.isdir(os.environ.get("TT_DIT_CACHE_DIR", "")):
        return "TT_DIT_CACHE_DIR must be the tt_dit weight cache folder"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--reference", help="md5 of the same request run on 2 ranks without the monitor"
    )
    ap.add_argument(
        "--i2v-image",
        help="run the Wan2.2 I2V deployment instead of T2V: the image (PNG, JPEG) is the "
        "first frame of every job",
    )
    args = ap.parse_args()
    port = 8000
    problem = environment_problem()
    if problem:
        p("ABORT:", problem)
        return 2
    if args.i2v_image:
        with open(args.i2v_image, "rb") as image:
            encoded = base64.b64encode(image.read()).decode()
        REQUEST["image_prompts"] = [{"image": encoded, "frame_pos": 0}]
        CANARY_ENV.extend(
            [
                "MODEL=Wan2.2-I2V-A14B-Diffusers",
                "MODEL_RUNNER=tt-wan2.2-i2v",
                # T3K: without these the I2V warmup runs out of DRAM
                "WAN22_I2V_DBCACHE=0",
                "I2V_ENCODE_FRAMES=5",
            ]
        )

    if chips_held() or call(port, "GET", "/tt-liveness")[0] != 0:
        p("ABORT: the chips are held or the port answers")
        return 2
    work = tempfile.mkdtemp(prefix="tt-canary-multihost-")
    log = os.path.join(work, "job.log")
    # The folders and the key reach the launcher through the environment.
    cmd = [RUN_SCRIPT, "--workdir", work]
    for item in CANARY_ENV:
        cmd += ["--env", item]
    p("starting", " ".join(cmd[:3]), "... log", log)
    with open(log, "wb") as out:
        job = subprocess.Popen(
            cmd, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )

    try:
        ready = wait_until(
            lambda: (
                call(port, "GET", "/tt-liveness")[1].get("model_ready") is True
                or job.poll() is not None
            ),
            2400,
            3,
        )
        if not ready or job.poll() is not None:
            note(False, "the job became ready", f"exit={job.poll()}")
            return finish(job, log)
        p("ready")
        mpirun = wait_until(lambda: (children(job.pid, "mpirun") or [None])[0], 30)
        ranks = children(mpirun, "tt_media_server") if mpirun else []
        _, live = call(port, "GET", "/tt-liveness")
        rank0 = list(live.get("worker_info", {}).values())[0]["pid"]
        followers = [r for r in ranks if r != rank0]
        note(
            rank0 in ranks and len(followers) == 1,
            "two ranks, rank 0 serves HTTP",
            f"ranks={ranks} rank0={rank0}",
        )

        # 1. idle probes through every rank
        time.sleep(25)
        shallow, deep = probes(port, "shallow"), probes(port, "deep")
        p(f"shallow answered={shallow:.0f} deep answered={deep:.0f}")
        note(
            state(port) in ("healthy", "probing"),
            "1. idle: state is healthy",
            state(port),
        )
        note(
            shallow >= 5,
            "1. idle: shallow probes answered by every rank",
            f"{shallow:.0f}",
        )
        note(
            deep >= 2,
            "1. idle: deep probes (device check on every rank) answered",
            f"{deep:.0f}",
        )
        note(
            failures(port, "shallow") == 0 and failures(port, "deep") == 0,
            "1. idle: no probe failed",
        )

        # 2. a real job
        before = probes(port, "shallow") + probes(port, "deep")
        final, md5 = run_job(port)
        during = probes(port, "shallow") + probes(port, "deep") - before
        note(final == "completed", "2. the job completes", f"status={final} md5={md5}")
        note(
            during <= 1, "2. at most one probe answered during the job", f"{during:.0f}"
        )
        note(
            state(port) in ("healthy", "probing"),
            "2. state stayed healthy after the job",
            state(port),
        )
        if args.reference:
            note(
                md5 == args.reference,
                "2. the video equals the run without the monitor",
                f"{md5} vs {args.reference}",
            )
        time.sleep(8)
        note(
            probes(port, "shallow") + probes(port, "deep") > before + during,
            "2. probes resume after the job",
        )

        # 3. a stopped follower
        follower = followers[0]
        p(f"SIGSTOP follower {follower}")
        os.kill(follower, signal.SIGSTOP)
        dead = wait_until(
            lambda: state(port) == "http503" or state(port) == "dead", 120, 2
        )
        note(
            dead,
            "3. a stopped follower: 503 from /tt-liveness (state dead)",
            f"state={state(port)}",
        )
        note(call(port, "GET", "/health")[0] == 503, "3. /health is 503")
        time.sleep(5)
        note(call(port, "GET", "/health")[0] == 503, "3. stays 503 (no flapping)")
        p(f"SIGCONT follower {follower}")
        os.kill(follower, signal.SIGCONT)
        back = wait_until(lambda: state(port) == "healthy", 180, 2)
        note(back, "3. after SIGCONT the monitor recovers", f"state={state(port)}")
        note(call(port, "GET", "/health")[0] == 200, "3. /health is 200 again")
        final2, md5b = run_job(port)
        note(
            final2 == "completed",
            "3. a job after the recovery completes",
            f"md5={md5b}",
        )

        # 4. clean shutdown of rank 0 while idle
        time.sleep(3)
        p(f"SIGTERM rank 0 ({rank0})")
        os.kill(rank0, signal.SIGTERM)
        gone = wait_until(lambda: job.poll() is not None, 120, 1)
        note(gone, "4. the whole job exits", f"exit={job.poll()}")
        time.sleep(3)
        held = chips_held()
        note(not held, "4. nothing holds the chips", f"{held[:2]}")
        text = open(log, errors="replace").read()
        note("Canary monitor stopped" in text, "4. the log says the monitor stopped")
        note("declared DEAD" in text, "3. the log says the model was declared DEAD")
    finally:
        if job.poll() is None:
            os.killpg(job.pid, signal.SIGTERM)
    return finish(job, log)


def finish(job, log):
    p(
        f"RESULT: {sum(results)} passed, {len(results) - sum(results)} failed (log {log})"
    )
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
