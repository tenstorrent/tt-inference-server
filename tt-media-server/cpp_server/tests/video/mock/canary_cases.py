#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Canary monitor of the video service, on the mock runner (no device).

Every case starts its own tt_media_server_cpp with fast canary settings and runs
once in each execution mode: in process (one DEVICE_IDS group, the runner on a
thread of the server) and with worker processes (two groups). The mock runner
fails, delays or passes the health check on request (TT_VIDEO_MOCK_CANARY_*).
Options covered, as an option x mode matrix:

  healthy        a passing runner: state healthy, shallow probes counted, no deep probe
  fail           failing runner, CANARY_GATE_READINESS=0: state dead, canary_alive
                 false, but /tt-liveness and /health still answer 200
  fail-gate      failing runner, CANARY_GATE_READINESS=1: /tt-liveness and /health 503
  disabled       CANARY_ENABLED=0 with a failing runner and the gate on: state
                 "disabled", no probe, 200
  deep           CANARY_DEEP_PROBE_ENABLED=1: deep probes are sent and counted
  deep-off       a runner whose deep check fails, deep probes off: stays healthy
  deep-fail      the same runner with deep probes on: dead although the shallow
                 probes pass (the misses are counted per tier)
  timeout        a runner that does not answer within CANARY_PROBE_TIMEOUT_SECONDS: misses, dead
  busy           a running request is proof of life: no probe, no dead state while
                 it runs, dead only after it ends

Usage (from cpp_server, needs a built ./build/tt_media_server_cpp):
    python3 tests/video/mock/canary_cases.py [--only healthy,fail,...] [--mode inprocess,worker]
"""

import argparse
import tempfile
import time
import urllib.request
from pathlib import Path

import inprocess_cases as ip
import worker_crash_cases as w

note = w.note

# Fast settings: grace 1s, a probe every ~1s, a miss after 1s, dead after 3 misses.
FAST = {
    "CANARY_STARTUP_GRACE_SECONDS": "1",
    "CANARY_WAIT_SECONDS": "1",
    "CANARY_TICK_SECONDS": "0.25",
    "CANARY_PROBE_TIMEOUT_SECONDS": "1",
    "CANARY_DEAD_MISSES": "3",
    "CANARY_DEEP_PROBE_TIMEOUT_SECONDS": "2",
}
MODES = {
    "inprocess": None,  # DEVICE_IDS not set: one group
    "worker": "(0),(1)",  # two groups: two worker processes
}
GATE_DETAIL = "Canary monitor: model not serving"
_ports = iter(range(18200, 18400))
_ids = iter(range(1000))


def metric(port, name, depth):
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/metrics", timeout=10
        ) as r:
            text = r.read().decode()
    except OSError:
        return 0.0
    for line in text.splitlines():
        if line.startswith(name + "{") and f'depth="{depth}"' in line:
            return float(line.rsplit(" ", 1)[1])
    return 0.0


def probes(port, depth):
    return metric(port, "tt_canary_probe_latency_seconds_count", depth)


def failures(port, depth):
    return metric(port, "tt_canary_failures_total", depth)


def liveness(port):
    return w.call(port, "GET", "/tt-liveness", auth=False)


def health(port):
    return w.call(port, "GET", "/health", auth=False)


def state(port):
    """canary_state from /tt-liveness; "http503" when the gate answers instead."""
    status, body = liveness(port)
    return body.get("canary_state") if status == 200 else f"http{status}"


def wait_state(port, wanted, timeout):
    return bool(w.wait_until(lambda: state(port) in wanted, timeout))


def start(mode, wd, **env):
    port = next(_ports)
    tag = f"c{next(_ids)}"
    proc, log, _ = ip.server(port, tag, wd, DEVICE_IDS=MODES[mode], **{**FAST, **env})
    return port, proc, log


def gated_503(port):
    """Both endpoints answer 503 with the canary's reason."""
    lstatus, lbody = liveness(port)
    hstatus, hbody = health(port)
    return (
        lstatus == 503
        and hstatus == 503
        and GATE_DETAIL in str(lbody.get("detail"))
        and GATE_DETAIL in str(hbody.get("detail"))
    )


# ----------------------------------------------------------------------------------
def case_healthy(mode, wd):
    port, proc, _ = start(mode, wd)
    try:
        note(ip.ready(port), f"[{mode}] healthy: ready")
        note(
            wait_state(port, ("healthy",), 20),
            f"[{mode}] state becomes healthy",
            state(port),
        )
        time.sleep(3)
        note(state(port) == "healthy", f"[{mode}] stays healthy", state(port))
        note(
            probes(port, "shallow") >= 2,
            f"[{mode}] shallow probes are counted",
            str(probes(port, "shallow")),
        )
        note(
            probes(port, "deep") == 0,
            f"[{mode}] no deep probe by default",
            str(probes(port, "deep")),
        )
        note(
            health(port)[0] == 200 and liveness(port)[1].get("canary_alive") is True,
            f"[{mode}] /health 200 and canary_alive true",
        )
    finally:
        w.stop(proc)


def case_fail(mode, wd):
    port, proc, _ = start(mode, wd, TT_VIDEO_MOCK_CANARY_FAIL="1")
    try:
        note(ip.ready(port), f"[{mode}] fail: ready")
        note(
            wait_state(port, ("dead",), 40), f"[{mode}] state becomes dead", state(port)
        )
        status, body = liveness(port)
        note(
            status == 200 and body.get("canary_alive") is False,
            f"[{mode}] gate off: /tt-liveness 200, canary_alive false",
            f"{status} {body.get('canary_alive')}",
        )
        note(
            health(port)[0] == 200,
            f"[{mode}] gate off: /health still 200",
            str(health(port)[0]),
        )
        note(
            failures(port, "shallow") >= 3,
            f"[{mode}] failures are counted",
            str(failures(port, "shallow")),
        )
    finally:
        w.stop(proc)


def case_fail_gate(mode, wd):
    port, proc, _ = start(
        mode, wd, TT_VIDEO_MOCK_CANARY_FAIL="1", CANARY_GATE_READINESS="1"
    )
    try:
        note(ip.ready(port), f"[{mode}] fail-gate: ready")
        note(
            bool(w.wait_until(lambda: gated_503(port), 40)),
            f"[{mode}] gate on: /tt-liveness and /health answer 503 with the canary reason",
        )
    finally:
        w.stop(proc)


def case_disabled(mode, wd):
    port, proc, _ = start(
        mode,
        wd,
        TT_VIDEO_MOCK_CANARY_FAIL="1",
        CANARY_GATE_READINESS="1",
        CANARY_ENABLED="0",
    )
    try:
        note(ip.ready(port), f"[{mode}] disabled: ready")
        time.sleep(6)
        status, body = liveness(port)
        note(
            status == 200
            and body.get("canary_state") == "disabled"
            and body.get("canary_alive") is True,
            f"[{mode}] state disabled, canary_alive true, 200",
            f"{status} {body.get('canary_state')}",
        )
        note(health(port)[0] == 200, f"[{mode}] /health 200 although the runner fails")
        note(
            probes(port, "shallow") == 0 and failures(port, "shallow") == 0,
            f"[{mode}] no probe is sent",
        )
    finally:
        w.stop(proc)


def case_deep(mode, wd):
    port, proc, _ = start(
        mode, wd, CANARY_DEEP_PROBE_ENABLED="1", CANARY_DEEP_EVERY_N="2"
    )
    try:
        note(ip.ready(port), f"[{mode}] deep: ready")
        note(
            bool(w.wait_until(lambda: probes(port, "deep") >= 1, 30)),
            f"[{mode}] a deep probe is sent and counted",
            str(probes(port, "deep")),
        )
        note(probes(port, "shallow") >= 1, f"[{mode}] shallow probes still run")
        note(state(port) == "healthy", f"[{mode}] state healthy", state(port))
    finally:
        w.stop(proc)


def case_deep_off(mode, wd):
    port, proc, _ = start(mode, wd, TT_VIDEO_MOCK_CANARY_DEEP_FAIL="1")
    try:
        note(ip.ready(port), f"[{mode}] deep-off: ready")
        note(
            wait_state(port, ("healthy",), 20),
            f"[{mode}] state becomes healthy",
            state(port),
        )
        time.sleep(6)
        note(
            state(port) == "healthy",
            f"[{mode}] a failing deep check is not asked: healthy",
            state(port),
        )
        note(probes(port, "deep") == 0, f"[{mode}] no deep probe")
    finally:
        w.stop(proc)


def case_deep_fail(mode, wd):
    port, proc, _ = start(
        mode,
        wd,
        TT_VIDEO_MOCK_CANARY_DEEP_FAIL="1",
        CANARY_DEEP_PROBE_ENABLED="1",
        CANARY_DEEP_EVERY_N="2",
        CANARY_GATE_READINESS="1",
    )
    try:
        note(ip.ready(port), f"[{mode}] deep-fail: ready")
        note(
            bool(w.wait_until(lambda: gated_503(port), 60)),
            f"[{mode}] dead and gated although the shallow probes pass",
        )
        note(
            failures(port, "deep") >= 3,
            f"[{mode}] the misses are the deep ones",
            f"deep={failures(port, 'deep')} shallow={failures(port, 'shallow')}",
        )
        note(probes(port, "shallow") >= 1, f"[{mode}] shallow probes passed meanwhile")
    finally:
        w.stop(proc)


def case_timeout(mode, wd):
    # Much slower than three timeouts. A probe that times out stays outstanding and
    # the next round waits for it again, so an answer that arrives within those
    # rounds (here: a 3 s answer with a 1 s timeout) still counts as a success.
    port, proc, _ = start(mode, wd, TT_VIDEO_MOCK_CANARY_DELAY_MS="8000")
    try:
        note(ip.ready(port), f"[{mode}] timeout: ready")
        note(
            wait_state(port, ("dead",), 60),
            f"[{mode}] answers slower than the timeout end in dead",
            state(port),
        )
        note(
            failures(port, "shallow") >= 3,
            f"[{mode}] the timeouts are counted as failures",
            str(failures(port, "shallow")),
        )
    finally:
        w.stop(proc)


def case_busy(mode, wd):
    # A failing runner would be dead within seconds; a request in flight keeps it
    # alive, because the monitor sends no probe while real work is waiting.
    port, proc, _ = start(
        mode,
        wd,
        TT_VIDEO_MOCK_CANARY_FAIL="1",
        CANARY_GATE_READINESS="1",
        CANARY_STARTUP_GRACE_SECONDS="3",
        TT_VIDEO_MOCK_DELAY_MS="14000",
    )
    try:
        note(ip.ready(port), f"[{mode}] busy: ready")
        status, body = ip.create(port)
        note(status == 202, f"[{mode}] a job is accepted", str(status))
        time.sleep(8)  # long enough for three misses, if probes were sent
        note(
            state(port) != "dead" and health(port)[0] == 200,
            f"[{mode}] while the job runs: not dead, not gated",
            f"{state(port)} {health(port)[0]}",
        )
        note(
            probes(port, "shallow") + failures(port, "shallow") == 0,
            f"[{mode}] no probe was sent during the job",
        )
        note(
            bool(w.wait_until(lambda: gated_503(port), 60)),
            f"[{mode}] dead and gated after the job ended",
        )
    finally:
        w.stop(proc)


CASES = {
    "healthy": case_healthy,
    "fail": case_fail,
    "fail-gate": case_fail_gate,
    "disabled": case_disabled,
    "deep": case_deep,
    "deep-off": case_deep_off,
    "deep-fail": case_deep_fail,
    "timeout": case_timeout,
    "busy": case_busy,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma separated case names")
    ap.add_argument("--mode", default="", help="inprocess, worker (default: both)")
    args = ap.parse_args()
    names = [n for n in args.only.split(",") if n] or list(CASES)
    modes = [m for m in args.mode.split(",") if m] or list(MODES)
    if not w.BINARY.exists():
        raise SystemExit(f"{w.BINARY} is not built")
    with tempfile.TemporaryDirectory(prefix="tt-video-canary.") as tmp:
        for n in names:
            print(f"=== {n} ===", flush=True)
            for m in modes:
                CASES[n](m, Path(tmp))
    failed = w.results.count(False)
    print(f"\n{len(w.results) - failed} PASS, {failed} FAIL")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
