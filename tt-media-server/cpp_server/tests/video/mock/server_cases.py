#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Checks that need the real server (tt_media_server_cpp), not only the HTTP contract.

Run against a server started with MODEL_RUNNER_TYPE=video_mock.
tests/video/mock/run_server_tests.sh starts the server once per --phase:

  main        (one device group: the runner runs in the server process)
              TT_VIDEO_MOCK_DELAY_MS=3000, TT_VIDEO_MOCK_WRITE_FILE=1,
              MAX_QUEUE_SIZE=3 (--max-queue 3): 401, 409, cancel queued /
              running, sync mode returns an mp4, stage metrics, async download,
              429.
  sync-error  default mock (result is mock://, not a file): sync answers 500.
  limits      MAX_JOBS=2: the third job gets 503 (job limit).
  warmup      TT_VIDEO_MOCK_WARMUP_MS=6000: POST during warmup gets 503.
  cancel-race TT_MEDIA_TEST_PRECLAIM_DELAY_MS=1500 + TT_VIDEO_MOCK_DELAY_MS=3000:
              a cancel that lands after the worker popped the task but before
              CLAIMED must still stop it (the shell script then checks the
              server log: "(after claim)" and no MockVideoRunner run). It has two
              device groups, so it is the worker process phase; the stage metrics
              are checked there too.
  s3          OUTPUT_STORE=s3 against a local S3 mock (moto): a generations job
              is published and its output URL is a presigned store URL.
  s3-fail     OUTPUT_STORE=s3 with a bucket that does not exist: the upload
              fails, so the job completes with the content route as its URL.
"""

import argparse
import http.client
import json
import os
import sys
import time
import urllib.parse
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import contract_cases as cc  # noqa: E402

GEN = cc.GEN
note = cc.note


def raw(base, method, path, body=None, token=None):
    """(status, headers, parsed json) so Retry-After can be checked."""
    data = None if body is None else json.dumps(body).encode()
    headers = {}
    if data is not None:
        headers["content-type"] = "application/json"
    if token:
        headers["authorization"] = f"Bearer {token}"
    status, resp_headers, content = cc.http_call(
        base, method, path, data, headers, timeout=60
    )
    text = content.decode()
    try:
        payload = json.loads(text) if text.strip() else {}
    except json.JSONDecodeError:
        payload = {"raw": text}
    return status, resp_headers, payload


def job_status(base, token, job_id):
    status, _, job = raw(base, "GET", f"{GEN}/{job_id}", token=token)
    return job.get("status") if status == 200 else None


def wait_for(base, token, job_id, wanted, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if job_status(base, token, job_id) in wanted:
            return True
        time.sleep(0.3)
    return False


def check_auth(base, token):
    for label, tok in (("no token", None), ("wrong token", "wrong-" + token)):
        status, _, payload = raw(base, "POST", GEN, {"prompt": "x"}, tok)
        note(
            status == 401 and isinstance(payload.get("detail"), str),
            f"401 POST {label}, with a string detail",
            f"status={status} detail={payload.get('detail')!r}",
        )
        status, _, _ = raw(base, "GET", "/v1/videos/jobs", token=tok)
        note(status == 401, f"401 GET jobs {label}", f"status={status}")
    status, _, _ = raw(base, "GET", "/v1/videos/jobs", token=token)
    note(status == 200, "200 with a valid token", f"status={status}")
    status, _, payload = raw(base, "GET", "/v1/no-such-route", token=token)
    note(
        status == 404 and isinstance(payload.get("detail"), str),
        "404 for an unknown path, with a string detail",
        f"status={status} detail={payload.get('detail')!r}",
    )


def task_counts(base):
    """(ok, error) from tt_video_tasks_total on /metrics."""
    status, _, content = cc.http_call(base, "GET", "/metrics", None, {}, timeout=30)
    counts = {"ok": 0.0, "error": 0.0}
    for line in content.decode().splitlines():
        for outcome in counts:
            if line.startswith(f'tt_video_tasks_total{{outcome="{outcome}"'):
                counts[outcome] = float(line.rsplit(" ", 1)[1])
    return counts["ok"], counts["error"]


def check_queue_cancel_delete(base, token):
    before = task_counts(base)
    ids = []
    for i in range(3):
        status, _, job = raw(base, "POST", GEN, {"prompt": f"p{i}", "seed": i}, token)
        ids.append(job.get("id"))
        note(status == 202, f"submit {i + 1}", f"status={status} id={job.get('id')}")
    first, second, third = ids

    running = wait_for(base, token, first, ("in_progress",))
    note(
        running,
        "the first job is in_progress",
        f"status={job_status(base, token, first)}",
    )

    # 409: DELETE on a running and on a queued job
    for label, jid in (("in_progress", first), ("queued", second)):
        status, _, payload = raw(base, "DELETE", f"{GEN}/{jid}", token=token)
        note(
            status == 409,
            f"409 DELETE of a {label} job",
            f"status={status} message={cc.error_message(payload)!r}",
        )

    # cancel while queued: terminal at once, no error
    status, _, payload = raw(base, "POST", f"{GEN}/{second}/cancel", token=token)
    note(
        status == 200 and payload.get("status") == "cancelled",
        "cancel of a queued job",
        f"status={status} job_status={payload.get('status')!r}",
    )
    status, _, payload = raw(base, "POST", f"{GEN}/{third}/cancel", token=token)
    note(
        status == 200 and payload.get("status") == "cancelled",
        "cancel of a queued job (2)",
        f"status={status}",
    )
    # second cancel of the same job: already terminal -> 404
    status, _, _ = raw(base, "POST", f"{GEN}/{second}/cancel", token=token)
    note(status == 404, "second cancel is 404", f"status={status}")

    # cancel the running one: cancelling now, cancelled when the worker returns
    status, _, payload = raw(base, "POST", f"{GEN}/{first}/cancel", token=token)
    note(
        status == 200 and payload.get("status") == "cancelling",
        "cancel of a running job -> cancelling",
        f"status={status} job_status={payload.get('status')!r}",
    )
    done = wait_for(base, token, first, ("cancelled",), timeout=30)
    note(
        done,
        "the running job ends as cancelled",
        f"status={job_status(base, token, first)}",
    )

    # a cancelled job is neither an "ok" nor an "error" task: the discarded result
    # of the running one and the skipped queued ones are not counted
    after = task_counts(base)
    note(
        after == before,
        "cancelled jobs are not counted in tt_video_tasks_total",
        f"ok/error before={before} after={after}",
    )

    # nothing of the three produced an error; cancelled queued jobs stay cancelled
    for label, jid in (("1", first), ("2", second), ("3", third)):
        status, _, job = raw(base, "GET", f"{GEN}/{jid}", token=token)
        note(
            status == 200 and job.get("status") == "cancelled" and "error" not in job,
            f"job {label} cancelled without an error",
            f"status={status} job_status={job.get('status')!r} error={job.get('error')!r}",
        )
        status, _, _ = raw(base, "DELETE", f"{GEN}/{jid}", token=token)
        note(status == 200, f"DELETE of cancelled job {label}", f"status={status}")


def stage_series(base):
    """{series: value} of the two stage histograms on /metrics."""
    _, _, content = cc.http_call(base, "GET", "/metrics", None, {}, timeout=30)
    series = {}
    for line in content.decode().splitlines():
        if line.startswith(("tt_video_denoise_seconds", "tt_video_vae_decode_seconds")):
            key, _, value = line.rpartition(" ")
            series[key] = float(value)
    return series


def check_stage_metrics(base, token):
    """A finished job leaves one denoising and one VAE sample, labelled with the
    device group and the size of the video. The mock reports 80 % and 10 % of its
    delay as the two stages, so the denoising sum is 8 times the VAE sum."""
    before = stage_series(base)
    status, _, job = raw(
        base,
        "POST",
        GEN,
        {"prompt": "stages", "seed": 3, "width": 640, "height": 384},
        token,
    )
    note(status == 202, "stage metrics: job accepted", f"status={status}")
    done = wait_for(base, token, job.get("id"), ("completed",), timeout=30)
    note(done, "stage metrics: job completed", f"id={job.get('id')}")
    after = stage_series(base)

    labels = '{device_id="mock",resolution="640x384"}'
    deltas = {}
    for name in ("tt_video_denoise_seconds", "tt_video_vae_decode_seconds"):
        for part in ("count", "sum"):
            key = f"{name}_{part}{labels}"
            deltas[(name, part)] = after.get(key, 0.0) - before.get(key, 0.0)
    for name in ("tt_video_denoise_seconds", "tt_video_vae_decode_seconds"):
        note(
            deltas[(name, "count")] == 1,
            f"stage metrics: one {name} sample with device and resolution labels",
            f"count delta={deltas[(name, 'count')]} (series {name}_count{labels})",
        )
    denoise = deltas[("tt_video_denoise_seconds", "sum")]
    vae = deltas[("tt_video_vae_decode_seconds", "sum")]
    note(
        denoise > 0 and abs(denoise - 8 * vae) < 0.1,
        "stage metrics: denoising is 8 times the VAE decode (mock 80 % / 10 %)",
        f"denoise={denoise:.3f}s vae={vae:.3f}s",
    )
    # +Inf bucket: one sample of each, none lost to a missing bucket
    for name in ("tt_video_denoise_seconds", "tt_video_vae_decode_seconds"):
        inf_key = f'{name}_bucket{{device_id="mock",resolution="640x384",le="+Inf"}}'
        note(
            after.get(inf_key, 0.0) - before.get(inf_key, 0.0) == 1,
            f"stage metrics: {name} has a +Inf bucket sample",
            f"before={before.get(inf_key)} after={after.get(inf_key)}",
        )


def fetch_raw(base, path, token, method="GET", body=None):
    """(status, headers, raw bytes) for non-JSON answers such as the mp4."""
    data = None if body is None else json.dumps(body).encode()
    headers = {}
    if data is not None:
        headers["content-type"] = "application/json"
    if token:
        headers["authorization"] = f"Bearer {token}"
    return cc.http_call(base, method, path, data, headers)


def check_sync_ok(base, token):
    _, _, before = fetch_raw(base, "/v1/videos/jobs", token)
    count_before = len(json.loads(before))
    for label, path, body in (
        ("?async=false", GEN + "?async=false", {"prompt": "sync one"}),
        ("JSON async:false", GEN, {"prompt": "sync two", "async": False}),
    ):
        started = time.time()
        status, headers, data = fetch_raw(base, path, token, "POST", body)
        elapsed = time.time() - started
        note(
            status == 200
            and headers.get("Content-Type", "").startswith("video/mp4")
            and data[4:8] == b"ftyp",
            f"sync {label}: 200 + mp4",
            f"status={status} type={headers.get('Content-Type')!r} bytes={len(data)} "
            f"ftyp={data[4:8]!r} duration={elapsed:.1f}s",
        )
        gen_time = headers.get("X-Generation-Time", "")
        try:
            ok_time = float(gen_time) >= 0
        except ValueError:
            ok_time = False
        note(ok_time, f"sync {label}: X-Generation-Time", f"header={gen_time!r}")
        disposition = headers.get("Content-Disposition", "")
        note(
            "attachment" in disposition and ".mp4" in disposition,
            f"sync {label}: Content-Disposition",
            f"header={disposition!r}",
        )
    _, _, after = fetch_raw(base, "/v1/videos/jobs", token)
    note(
        len(json.loads(after)) == count_before,
        "sync creates no job record",
        f"jobs before={count_before} after={len(json.loads(after))}",
    )
    # ?async=true wins over JSON async:false
    status, _, job = raw(
        base, "POST", GEN + "?async=true", {"prompt": "x", "async": False}, token
    )
    note(
        status == 202 and cc.UUID_RE.match(job.get("id", "")) is not None,
        "?async=true wins over JSON async:false",
        f"status={status}",
    )
    wait_for(
        base, token, job.get("id"), ("completed", "failed", "cancelled"), timeout=30
    )
    # async download of the finished file
    status, headers, data = fetch_raw(base, f"{GEN}/{job.get('id')}/download", token)
    note(
        status == 200 and data[4:8] == b"ftyp",
        "async download: 200 mp4",
        f"status={status} bytes={len(data)} type={headers.get('Content-Type')!r}",
    )
    if b"moov" in data:
        # a real mp4 (TT_VIDEO_MOCK_WRITE_FILE=ffmpeg): the worker remuxed it
        # once when the video finished, so moov comes before mdat
        note(
            data.find(b"moov") < data.find(b"mdat"),
            "download: faststart (moov before mdat), the worker did the remux",
            f"moov={data.find(b'moov')} mdat={data.find(b'mdat')}",
        )
    raw(base, "DELETE", f"{GEN}/{job.get('id')}", token=token)


def post_and_hang_up(base, token, body, after_s):
    """Sends a sync POST and closes the socket after `after_s`, unread."""
    import socket

    port = urllib.parse.urlparse(base).port
    data = json.dumps(body).encode()
    head = (
        f"POST {GEN}?async=false HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        f"Authorization: Bearer {token}\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(data)}\r\n\r\n"
    ).encode()
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(head + data)
        time.sleep(after_s)


def check_sync_client_gone(base, token):
    """A sync client that hangs up: skipped if queued, its mp4 deleted if running.

    run_server_tests.sh checks the two log lines; here the server must keep
    answering and create no job record.
    """
    _, _, before = fetch_raw(base, "/v1/videos/jobs", token)
    count_before = len(json.loads(before))
    # a job holds the runner (3 s), so the sync request behind it waits, and its
    # client leaves before the runner reaches it
    status, _, job = raw(base, "POST", GEN, {"prompt": "holds the runner"}, token)
    post_and_hang_up(base, token, {"prompt": "gone while queued"}, 0.5)
    wait_for(
        base, token, job.get("id"), ("completed", "failed", "cancelled"), timeout=30
    )
    # the runner is free: this one starts at once, its client leaves mid-run
    time.sleep(0.5)
    post_and_hang_up(base, token, {"prompt": "gone while running"}, 1.0)
    time.sleep(3.0)
    status, headers, data = fetch_raw(
        base, GEN + "?async=false", token, "POST", {"prompt": "after the hang-ups"}
    )
    note(
        status == 200 and data[4:8] == b"ftyp",
        "sync after two clients hung up: 200 + mp4",
        f"status={status} bytes={len(data)} type={headers.get('Content-Type')!r}",
    )
    _, _, after = fetch_raw(base, "/v1/videos/jobs", token)
    note(
        len(json.loads(after)) == count_before + 1,
        "hung-up sync requests create no job record",
        f"jobs before={count_before} after={len(json.loads(after))} (+1 job)",
    )
    raw(base, "DELETE", f"{GEN}/{job.get('id')}", token=token)


def range_get(base, token, jid, rng):
    headers = {"authorization": f"Bearer {token}"}
    if rng:
        headers["Range"] = rng
    return cc.http_call(base, "GET", f"{GEN}/{jid}/download", None, headers, timeout=30)


def check_download(base, token):
    # unknown job vs job that is not finished yet
    status, _, payload = raw(
        base,
        "GET",
        f"{GEN}/{cc.__dict__.get('ZERO_UUID', '00000000-0000-4000-8000-000000000000')}/download",
        token=token,
    )
    note(
        status == 404 and cc.error_message(payload) == "Video job not found",
        "download: unknown job -> 404",
        f"status={status} message={cc.error_message(payload)!r}",
    )
    status, _, job = raw(base, "POST", GEN, {"prompt": "dl"}, token)
    jid = job.get("id")
    status, _, payload = raw(base, "GET", f"{GEN}/{jid}/download", token=token)
    message = cc.error_message(payload)
    note(
        status == 409
        and "not completed" in message
        and ("queued" in message or "in_progress" in message),
        "download: job not finished -> 409",
        f"status={status} message={message!r}",
    )
    note(
        wait_for(base, token, jid, ("completed",), timeout=30),
        "download: job finished",
        "",
    )

    status, headers, full = range_get(base, token, jid, None)
    size = len(full)
    note(
        status == 200
        and headers.get("Accept-Ranges") == "bytes"
        and headers.get("Content-Type", "").startswith("video/mp4")
        and "attachment" in headers.get("Content-Disposition", "")
        and int(headers.get("Content-Length", -1)) == size,
        "download: 200 + Accept-Ranges, Content-Type, Content-Disposition, Content-Length",
        f"status={status} headers={dict(headers)}",
    )

    status, headers, part = range_get(base, token, jid, "bytes=0-99")
    note(
        status == 206
        and part == full[:100]
        and headers.get("Content-Range") == f"bytes 0-99/{size}"
        and int(headers.get("Content-Length", -1)) == 100,
        "download: Range 0-99 -> 206 + Content-Range",
        f"status={status} range={headers.get('Content-Range')!r} bytes={len(part)}",
    )
    status, headers, part = range_get(base, token, jid, "bytes=-10")
    note(
        status == 206
        and part == full[-10:]
        and headers.get("Content-Range") == f"bytes {size - 10}-{size - 1}/{size}",
        "download: Range -10 (end of the file) -> 206",
        f"status={status} range={headers.get('Content-Range')!r}",
    )
    status, headers, part = range_get(base, token, jid, "bytes=20-")
    note(
        status == 206 and part == full[20:],
        "download: Range 20- (to the end) -> 206",
        f"status={status} bytes={len(part)}",
    )
    status, headers, part = range_get(base, token, jid, f"bytes={size + 5}-")
    note(
        status == 416 and headers.get("Content-Range") == f"bytes */{size}",
        "download: Range beyond the file -> 416 + Content-Range */size",
        f"status={status} range={headers.get('Content-Range')!r}",
    )
    status, headers, part = range_get(base, token, jid, "bytes=0-9,20-29")
    note(
        status == 200 and part == full,
        "download: several ranges are ignored -> 200 whole file",
        f"status={status} bytes={len(part)}",
    )
    # a failed/cancelled job has nothing to download either: 409 with its status
    raw(base, "DELETE", f"{GEN}/{jid}", token=token)


def check_sync_error(base, token):
    status, _, payload = raw(base, "POST", GEN + "?async=false", {"prompt": "x"}, token)
    message = cc.error_message(payload)
    note(
        status == 500 and "file not found" in message,
        "sync: the result is not a file -> 500",
        f"status={status} message={message!r}",
    )
    status, _, payload = raw(
        base,
        "POST",
        GEN + "?async=false",
        {"prompt": "x", "num_inference_steps": 3},
        token,
    )
    note(status == 422, "sync: invalid request -> 422", f"status={status}")


def check_job_limit(base, token):
    ids = []
    for i in range(2):
        status, _, job = raw(base, "POST", GEN, {"prompt": f"l{i}"}, token)
        ids.append(job.get("id"))
        note(status == 202, f"limit: job {i + 1} accepted", f"status={status}")
    for jid in ids:
        wait_for(base, token, jid, ("completed", "failed"), timeout=30)
    status, headers, payload = raw(base, "POST", GEN, {"prompt": "l2"}, token)
    note(
        status == 503 and headers.get("Retry-After") == "60",
        "503 when the job limit is reached (MAX_JOBS=2)",
        f"status={status} retry_after={headers.get('Retry-After')!r} "
        f"message={cc.error_message(payload)!r}",
    )
    status, _, _ = raw(base, "DELETE", f"{GEN}/{ids[0]}", token=token)
    note(status == 200, "limit: DELETE frees a slot", f"status={status}")
    status, _, job = raw(base, "POST", GEN, {"prompt": "l3"}, token)
    note(status == 202, "limit: a new job after DELETE", f"status={status}")


def check_warmup(base, token):
    deadline = time.time() + 30
    live = None
    while time.time() < deadline:
        try:
            # liveness answers 503 (with model_ready=false) during warmup
            status, _, live = raw(base, "GET", "/tt-liveness")
            if status in (200, 503):
                break
        except Exception:
            pass
        time.sleep(0.2)
    note(
        live is not None and live.get("model_ready") is False,
        "warmup: model_ready=false",
        f"status={status} liveness={live}",
    )
    status, headers, payload = raw(base, "POST", GEN, {"prompt": "x"}, token)
    note(
        status == 503 and headers.get("Retry-After") == "30",
        "503 during warmup",
        f"status={status} retry_after={headers.get('Retry-After')!r} "
        f"message={cc.error_message(payload)!r}",
    )
    ready = False
    for _ in range(120):
        status, _, live = raw(base, "GET", "/tt-liveness")
        if status == 200 and live.get("model_ready") is True:
            ready = True
            break
        time.sleep(0.5)
    note(ready, "warmup finishes (model_ready=true)", f"liveness={live}")
    status, _, job = raw(base, "POST", GEN, {"prompt": "x"}, token)
    note(status == 202, "POST after warmup is 202", f"status={status}")


def check_cancel_race(base, token):
    # The worker pops the task at once and then waits 1.5 s before sending
    # CLAIMED (test hook), so for that time the job is still "queued".
    status, _, job = raw(base, "POST", GEN, {"prompt": "race"}, token)
    jid = job.get("id")
    time.sleep(0.5)
    before = job_status(base, token, jid)
    note(
        before == "queued",
        "race: the job is still queued while the worker waits",
        f"status={before!r}",
    )
    status, _, payload = raw(base, "POST", f"{GEN}/{jid}/cancel", token=token)
    note(
        status == 200 and payload.get("status") == "cancelled",
        "race: cancel -> cancelled",
        f"status={status} job_status={payload.get('status')!r}",
    )
    note(
        wait_for(base, token, jid, ("cancelled",), timeout=15),
        "race: the job stays cancelled",
        f"status={job_status(base, token, jid)!r}",
    )
    time.sleep(2.5)  # long enough for the worker to wake up and (not) start
    status, _, final = raw(base, "GET", f"{GEN}/{jid}", token=token)
    note(
        status == 200 and final.get("status") == "cancelled" and "error" not in final,
        "race: cancelled without an error",
        f"status={final.get('status')!r} error={final.get('error')!r}",
    )
    # the next job must run normally (the chip was not left busy)
    status, _, job2 = raw(base, "POST", GEN, {"prompt": "after race"}, token)
    done = wait_for(base, token, job2.get("id"), ("completed",), timeout=30)
    note(
        done,
        "race: the next job completes",
        f"status={job_status(base, token, job2.get('id'))!r}",
    )
    print(f"RACE_TASK_ID {jid}")


def check_queue_full(base, token, max_queue):
    ids = []
    last = None
    for i in range(max_queue + 1):
        status, headers, payload = raw(base, "POST", GEN, {"prompt": f"q{i}"}, token)
        last = (status, headers, payload)
        if status == 202:
            ids.append(payload.get("id"))
    status, headers, payload = last
    note(
        status == 429 and headers.get("Retry-After") == "60",
        f"429 when the queue is full (MAX_QUEUE_SIZE={max_queue})",
        f"status={status} retry_after={headers.get('Retry-After')!r} "
        f"message={cc.error_message(payload)!r}",
    )
    # free the queue again: cancel everything, wait, delete
    for jid in ids:
        raw(base, "POST", f"{GEN}/{jid}/cancel", token=token)
    for jid in ids:
        wait_for(base, token, jid, ("cancelled", "completed", "failed"), timeout=60)
        raw(base, "DELETE", f"{GEN}/{jid}", token=token)


# ---- image-to-video routes (phase i2v) ---------------------------------------------

I2V = GEN + "/i2v"
REF2VA = GEN + "/ref2va"
# a lossy JPEG (10x6) and WebP (12x8) written by PIL
JPEG_B64 = (
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwg"
    "JC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIy"
    "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAAGAAoDASIAAhEBAxEB/8QA"
    "HwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIh"
    "MUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVW"
    "V1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXG"
    "x8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQF"
    "BgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAV"
    "YnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOE"
    "hYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq"
    "8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDkKKKK8U/TD//Z"
)
WEBP_B64 = (
    "UklGRjoAAABXRUJQVlA4IC4AAACwAQCdASoMAAgAAUAmJaACdLoABDAAAP7x3I/4DdfFtMv/vYL/3YL/"
    "3YL/WwAA"
)


def png_b64(width, height):
    """A valid solid-colour PNG, built with zlib only."""
    import base64
    import struct
    import zlib

    def chunk(kind, data):
        body = kind + data
        return (
            struct.pack(">I", len(data))
            + body
            + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    row = b"\x00" + b"\xc8\x1e\x1e" * width
    raw = zlib.compress(row * height, 1)
    data = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", raw)
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(data).decode()


def multipart(fields, files):
    boundary = "----ttvideotest"
    parts = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )
    for name, (filename, content_type, data) in files.items():
        parts.append(
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
                f'filename="{filename}"\r\nContent-Type: {content_type}\r\n\r\n'
            ).encode()
            + data
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def post_form(base, path, fields, files, token):
    body, ctype = multipart(fields, files)
    headers = {"content-type": ctype, "authorization": f"Bearer {token}"}
    status, _, content = cc.http_call(base, "POST", path, body, headers)
    try:
        payload = json.loads(content.decode()) if content.strip() else {}
    except json.JSONDecodeError:
        payload = {"raw": content.decode(errors="replace")}
    return status, payload


def detail(payload):
    """The error message; the messages of a ValidationError list, joined."""
    found = payload.get("detail") or payload.get("error", {}).get("message", "")
    if isinstance(found, list):
        return " | ".join(str(e.get("msg", "")) for e in found if isinstance(e, dict))
    return found


def expect(base, token, name, path, body, status, text=None):
    got, _, payload = raw(base, "POST", path, body, token)
    message = detail(payload)
    ok = got == status and (text is None or text in message)
    note(ok, name, f"status={got} (want {status}) message={message[:110]!r}")
    return got, payload


def finish(base, token, jid, timeout=30):
    wait_for(base, token, jid, ("completed", "failed", "cancelled"), timeout=timeout)
    status = job_status(base, token, jid)
    raw(base, "DELETE", f"{GEN}/{jid}", token=token)
    return status


def check_i2v(base, token):
    """Wan2.2 I2V deployment (MODEL_RUNNER=tt-wan2.2-i2v)."""
    png = png_b64(64, 48)
    prompts = [{"image": png, "frame_pos": 0}]
    expect(
        base,
        token,
        "i2v: /generations (text) is refused, the message names /i2v",
        GEN,
        {"prompt": "a stream"},
        422,
        "/generations/i2v",
    )
    status, job = expect(
        base,
        token,
        "i2v: /generations/i2v with a PNG is accepted",
        I2V,
        {"prompt": "a stream", "image_prompts": prompts},
        202,
    )
    if status == 202:
        echo = job.get("request_parameters", {})
        note(
            "image_prompts" not in echo,
            "i2v: the job says nothing about the images (no image_prompts, no frame_pos)",
            f"keys={sorted(echo)}",
        )
        final = finish(base, token, job["id"])
        note(final == "completed", "i2v: the job completes", f"status={final}")
    for label, image in (("JPEG", JPEG_B64), ("WebP", WEBP_B64)):
        status, job = expect(
            base,
            token,
            f"i2v: a {label} image is accepted",
            I2V,
            {"prompt": "p", "image_prompts": [{"image": image, "frame_pos": -1}]},
            202,
        )
        if status == 202:
            finish(base, token, job["id"])
    # The Python decoder takes a `data:` prefix and restores stripped `=` padding.
    padded = next(
        image
        for image in (png_b64(width, 4) for width in range(1, 9))
        if image.endswith("=")
    )
    for label, image in (
        ("a data URI", "data:image/jpeg;base64," + JPEG_B64),
        ("a PNG without its = padding", padded.rstrip("=")),
    ):
        status, job = expect(
            base,
            token,
            f"i2v: {label} is accepted",
            I2V,
            {"prompt": "p", "image_prompts": [{"image": image, "frame_pos": 0}]},
            202,
        )
        if status == 202:
            finish(base, token, job["id"])
    # Valid JSON that is not an object is a 422, not a 500.
    for route, label in ((I2V, "/i2v"), (GEN, "/generations")):
        for body in ([], 123, "text"):
            expect(
                base,
                token,
                f"i2v: {label} body {json.dumps(body)} is 422",
                route,
                body,
                422,
            )
    expect(
        base,
        token,
        "i2v: image_prompts is required",
        I2V,
        {"prompt": "a stream"},
        422,
        "image_prompts",
    )
    expect(
        base,
        token,
        "i2v: an image that cannot be decoded",
        I2V,
        {
            "prompt": "p",
            "image_prompts": [{"image": "bm90IGFuIGltYWdl", "frame_pos": 0}],
        },
        422,
        "image_prompts[0] is not a decodable image",
    )
    expect(
        base,
        token,
        "i2v: frame_pos out of range",
        I2V,
        {"prompt": "p", "image_prompts": [{"image": png, "frame_pos": 81}]},
        422,
        "frame_pos",
    )
    expect(
        base,
        token,
        "i2v: duplicate frame_pos",
        I2V,
        {
            "prompt": "p",
            "image_prompts": [
                {"image": png, "frame_pos": 3},
                {"image": png, "frame_pos": 3},
            ],
        },
        422,
        "duplicate frame_pos",
    )
    expect(
        base,
        token,
        "i2v: a URL is refused with 400 (no allowed domains)",
        I2V,
        {
            "prompt": "p",
            "image_prompts": [
                {
                    "image": "https://example.com/a.png?X-Amz-Signature=secret",
                    "frame_pos": 0,
                }
            ],
        },
        400,
        "requires MEDIA_URL_ALLOWED_DOMAINS",
    )
    status, job = expect(
        base,
        token,
        "i2v: references are ignored on /i2v",
        I2V,
        {
            "prompt": "p",
            "image_prompts": prompts,
            "references": {"images": [{"b64": "x"}]},
        },
        202,
    )
    if status == 202:
        note(
            "references" not in job.get("request_parameters", {}),
            "i2v: references are not in the job",
            f"keys={sorted(job.get('request_parameters', {}))}",
        )
        finish(base, token, job["id"])
    # sync mode on the i2v route returns the mp4 like /generations
    expect(
        base,
        token,
        "i2v: /ref2va is refused on this deployment",
        REF2VA,
        {"prompt": "p", "references": {"images": [{"b64": png}]}},
        422,
        "does not serve Ref2VA",
    )
    status, _, data = fetch_raw(
        base,
        I2V + "?async=false",
        token,
        "POST",
        {"prompt": "sync i2v", "image_prompts": prompts},
    )
    note(
        status == 200 and len(data) > 0,
        "i2v: ?async=false returns the mp4",
        f"status={status} bytes={len(data)}",
    )
    # the upload route
    status, job = post_form(
        base,
        I2V + "/upload",
        {"prompt": "from a file", "frame_pos": "0", "seed": "7"},
        {"image": ("a.png", "image/png", __import__("base64").b64decode(png))},
        token,
    )
    note(
        status == 202,
        "i2v/upload: a PNG file is accepted",
        f"status={status} {detail(job)[:80]!r}",
    )
    if status == 202:
        params = job.get("request_parameters", {})
        note(
            params.get("num_inference_steps") == 12 and params.get("seed") == 7,
            "i2v/upload: steps default to 12, seed is read",
            f"steps={params.get('num_inference_steps')} seed={params.get('seed')}",
        )
        finish(base, token, job["id"])
    status, payload = post_form(
        base,
        I2V + "/upload",
        {"prompt": "p"},
        {"image": ("a.txt", "text/plain", b"not an image at all")},
        token,
    )
    note(
        status == 415,
        "i2v/upload: a text file is 415",
        f"status={status} {detail(payload)[:80]!r}",
    )
    status, payload = post_form(
        base,
        I2V + "/upload",
        {"prompt": "p"},
        {
            "image": (
                "big.png",
                "image/png",
                __import__("base64").b64decode(png) + b"\0" * 30_000_001,
            )
        },
        token,
    )
    note(
        status == 413,
        "i2v/upload: a file over 30,000,000 bytes is 413",
        f"status={status} {detail(payload)[:80]!r}",
    )
    status, payload = post_form(base, I2V + "/upload", {"prompt": "p"}, {}, token)
    note(status == 422, "i2v/upload: no image is 422", f"status={status}")


def clip_b64(kind, seconds):
    """A small mp4 (video) or wav (audio) of the given length, made by ffmpeg."""
    import base64
    import os
    import subprocess
    import tempfile

    suffix = ".mp4" if kind == "video" else ".wav"
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "clip" + suffix)
        source = (
            ["-f", "lavfi", "-i", f"testsrc=duration={seconds}:size=64x64:rate=10"]
            if kind == "video"
            else ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
        )
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", *source, path],
            check=True,
            timeout=60,
        )
        with open(path, "rb") as handle:
            return base64.b64encode(handle.read()).decode()


def check_ref2va(base, token):
    """MiniMax-H3 Ref2VA deployment (MODEL_RUNNER=tt-minimax-h3-ref2va)."""
    image = png_b64(64, 64)
    video = clip_b64("video", 3)
    audio = clip_b64("audio", 3)
    expect(
        base,
        token,
        "ref2va: /generations (text) is refused",
        GEN,
        {"prompt": "a stream"},
        422,
        "/generations/ref2va",
    )
    expect(
        base,
        token,
        "ref2va: /generations/i2v is refused",
        I2V,
        {"prompt": "p", "image_prompts": [{"image": image, "frame_pos": 0}]},
        422,
        "MiniMax-H3 Ref2VA",
    )
    status, job = expect(
        base,
        token,
        "ref2va: an image, a 3 s video and a 3 s audio are accepted",
        REF2VA,
        {
            "prompt": "a stream",
            "references": {
                "images": [{"b64": image}],
                "videos": [{"b64": video}],
                "audios": [{"b64": audio}],
            },
        },
        202,
    )
    if status == 202:
        echo = job.get("request_parameters", {})
        note(
            "references" not in echo,
            "ref2va: the job says nothing about the references (no media, no counts)",
            f"keys={sorted(echo)}",
        )
        final = finish(base, token, job["id"])
        note(final == "completed", "ref2va: the job completes", f"status={final}")
    expect(
        base,
        token,
        "ref2va: references are required",
        REF2VA,
        {"prompt": "p"},
        422,
        "references",
    )
    expect(
        base,
        token,
        "ref2va: audio alone",
        REF2VA,
        {"prompt": "p", "references": {"audios": [{"b64": audio}]}},
        422,
        "paired with at least one image or video",
    )
    expect(
        base,
        token,
        "ref2va: ten images",
        REF2VA,
        {"prompt": "p", "references": {"images": [{"b64": image}] * 10}},
        422,
        "at most 9 image references",
    )
    expect(
        base,
        token,
        "ref2va: a video that is not a media file",
        REF2VA,
        {
            "prompt": "p",
            "references": {
                "images": [{"b64": image}],
                "videos": [{"b64": "aGVsbG8gd29ybGQ="}],
            },
        },
        422,
        "references.videos[0] could not be read",
    )
    expect(
        base,
        token,
        "ref2va: a video shorter than 2 s",
        REF2VA,
        {"prompt": "p", "references": {"videos": [{"b64": clip_b64("video", 1)}]}},
        422,
        "each videos clip must be",
    )
    expect(
        base,
        token,
        "ref2va: an image that cannot be decoded",
        REF2VA,
        {"prompt": "p", "references": {"images": [{"b64": "bm90IGFuIGltYWdl"}]}},
        422,
        "references.images[0] is not a decodable image",
    )
    # the clips are probed with ffprobe (tens of ms each): that must not hold up the
    # HTTP threads, so other requests keep answering while several are checked
    import threading

    heavy = {
        "prompt": "p",
        "references": {
            "images": [{"b64": image}],
            "videos": [{"b64": video}],
            "audios": [{"b64": audio}],
        },
    }
    stop = threading.Event()

    def poster():
        while not stop.is_set():
            raw(base, "POST", REF2VA, heavy, token)

    posters = [threading.Thread(target=poster) for _ in range(8)]
    for t in posters:
        t.start()
    time.sleep(0.5)
    waits = []
    for _ in range(150):
        t0 = time.time()
        raw(base, "GET", "/tt-liveness")
        waits.append((time.time() - t0) * 1000)
        time.sleep(0.01)
    stop.set()
    for t in posters:
        t.join()
    waits.sort()
    p95 = waits[int(len(waits) * 0.95)]
    note(
        p95 < 30,
        "ref2va: /tt-liveness stays fast while 8 clients post clips",
        f"p50 {waits[len(waits) // 2]:.1f} ms, p95 {p95:.1f} ms, max {waits[-1]:.1f} ms (limit 30 ms at p95)",
    )
    expect(
        base,
        token,
        "ref2va: a URL on a host that is not allowed is 400",
        REF2VA,
        {
            "prompt": "p",
            "references": {"images": [{"url": "https://example.com/a.png"}]},
        },
        400,
        "'example.com' is not in the allowed domains list",
    )
    port, stop = start_media_server()
    try:
        status, job = expect(
            base,
            token,
            "ref2va: an image URL, a 3 s video and a 3 s audio are accepted",
            REF2VA,
            {
                "prompt": "a stream",
                "references": {
                    "images": [{"url": f"http://127.0.0.1:{port}/ref.png"}],
                    "videos": [{"b64": video}],
                    "audios": [{"b64": audio}],
                },
            },
            202,
        )
        if status == 202:
            final = finish(base, token, job["id"])
            note(
                final == "completed",
                "ref2va: the job with an image URL completes",
                f"status={final}",
            )
    finally:
        stop()


def start_media_server():
    """A local HTTP server for the media-URL checks. Returns (port, stop)."""
    import base64
    import http.server
    import threading

    png = base64.b64decode(png_b64(64, 48))
    ref = base64.b64decode(png_b64(64, 64))
    holder = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, body=b"", headers=None):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            port = holder["port"]
            if path == "/ok.png":
                self.send(200, png, {"Content-Type": "image/png"})
            elif path == "/ref.png":
                self.send(200, ref, {"Content-Type": "image/png"})
            elif path == "/redirect.png":
                self.send(302, headers={"Location": "/ok.png"})
            elif path == "/hop-out.png":
                self.send(302, headers={"Location": f"http://localhost:{port}/ok.png"})
            elif path == "/loop.png":
                self.send(302, headers={"Location": "/loop.png"})
            elif path == "/missing.png":
                self.send(404, b"gone")
            elif path == "/chunked.png":
                self.protocol_version = "HTTP/1.1"
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                # Leave the stream unfinished. Waiting for EOF instead of
                # enforcing the cap while reading would give a fetch error.
                try:
                    for _ in range(33):
                        self.wfile.write(b"10000\r\n" + b"x" * 65536 + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            elif path == "/huge.png":
                self.send(200, b"\0" * 3_000_000, {"Content-Type": "image/png"})
            elif path == "/page.png":
                self.send(
                    200,
                    b"<html>please log in</html>",
                    {"Content-Type": "text/html; charset=utf-8"},
                )
            elif path == "/octet.png":
                self.send(200, png, {"Content-Type": "application/octet-stream"})
            elif path == "/text.png":
                self.send(200, b"this is not an image", {"Content-Type": "image/png"})
            else:
                self.send(404)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    holder["port"] = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return holder["port"], server.shutdown


def check_media_url(base, token):
    """Wan2.2 I2V with MEDIA_URL_ALLOWED_DOMAINS=127.0.0.1 (the local server)."""
    port, stop = start_media_server()
    try:
        here = f"http://127.0.0.1:{port}"

        def body(url):
            return {
                "prompt": "a stream",
                "image_prompts": [{"image": url, "frame_pos": 0}],
            }

        status, job = expect(
            base,
            token,
            "media url: an image on an allowed host is accepted",
            I2V,
            body(f"{here}/ok.png?X-Amz-Signature=secret"),
            202,
        )
        if status == 202:
            params = job.get("request_parameters", {})
            note(
                "image_prompts" not in params and "secret" not in json.dumps(job),
                "media url: the job record has no image and no query string",
                f"keys={sorted(params)}",
            )
            final = finish(base, token, job["id"])
            note(
                final == "completed", "media url: the job completes", f"status={final}"
            )
        status, job = expect(
            base,
            token,
            "media url: a redirect on the same host is followed",
            I2V,
            body(f"{here}/redirect.png"),
            202,
        )
        if status == 202:
            finish(base, token, job["id"])
        expect(
            base,
            token,
            "media url: a redirect to a host that is not allowed is 400",
            I2V,
            body(f"{here}/hop-out.png"),
            400,
            "'localhost' is not in the allowed domains list",
        )
        expect(
            base,
            token,
            "media url: a redirect loop is 400 after the limit",
            I2V,
            body(f"{here}/loop.png"),
            400,
            "exceeded 3 redirects",
        )
        expect(
            base,
            token,
            "media url: a 404 is 422",
            I2V,
            body(f"{here}/missing.png"),
            422,
            "HTTP 404",
        )
        expect(
            base,
            token,
            "media url: a body over the cap is 413",
            I2V,
            body(f"{here}/huge.png"),
            413,
            "download cap",
        )
        expect(
            base,
            token,
            "media url: a chunked body over the cap is 413",
            I2V,
            body(f"{here}/chunked.png"),
            413,
            "download cap",
        )
        expect(
            base,
            token,
            "media url: an HTML page is 422 by its content type",
            I2V,
            body(f"{here}/page.png"),
            422,
            "content type 'text/html', expected an image",
        )
        status, job = expect(
            base,
            token,
            "media url: application/octet-stream is accepted",
            I2V,
            body(f"{here}/octet.png"),
            202,
        )
        if status == 202:
            finish(base, token, job["id"])
        status, payload = expect(
            base,
            token,
            "media url: a URL over the length limit is 400",
            I2V,
            body(f"{here}/ok.png?X-Amz-Signature=" + "s" * 300),
            400,
            "over the 256-character limit",
        )
        note(
            "sss" not in detail(payload),
            "media url: the long URL is not echoed",
            f"message={detail(payload)[:100]!r}",
        )
        expect(
            base,
            token,
            "media url: a file that is not an image is 422",
            I2V,
            body(f"{here}/text.png"),
            422,
            "not a decodable image",
        )
        status, payload = expect(
            base,
            token,
            "media url: a host that is not allowed is 400",
            I2V,
            body("https://example.com/a.png?X-Amz-Signature=secret"),
            400,
            "'example.com' is not in the allowed domains list",
        )
        note(
            "secret" not in detail(payload),
            "media url: the error does not carry the query string",
            f"message={detail(payload)[:100]!r}",
        )
        # not http(s): not a URL for the server, so it is read as base64 and refused as an image
        expect(
            base,
            token,
            "media url: ftp is not a URL, so it is not a decodable image",
            I2V,
            body("ftp://127.0.0.1/a.png"),
            422,
            "not a decodable image",
        )
        expect(
            base,
            token,
            "media url: credentials in the URL are refused",
            I2V,
            body("http://127.0.0.1@evil.net/a.png"),
            400,
            "credentials",
        )
        status, _, live = raw(base, "GET", "/tt-liveness")
        note(
            status == 200 and live.get("model_ready") is True,
            "media url: the server still answers",
            f"status={status}",
        )
    finally:
        stop()


# ---- the generations API (phases i2v and ref2va) ----------------------------------

WAN_GENERATIONS = "/v1/generations/wan-ai/wan2.2-i2v-a14b"
H3_LIGHTX2V_GENERATIONS = "/v1/generations/lightx2v/minimax-h3-ref2va-lightx2v"
H3_GENERATIONS = "/v1/generations/minimaxai/minimax-h3-ref2va"
H3_FASTH3_OMNI_GENERATIONS = "/v1/generations/fastvideo/minimax-h3-ref2va-fasth3-omni"
H3_T2VA_FASTH3_GENERATIONS = "/v1/generations/fastvideo/minimax-h3-t2va-fasth3"
LTX_GENERATIONS = "/v1/generations/lightricks/ltx-2.3-fast"


def fetch_bytes(base, path, token):
    """(status, body bytes) of a GET that answers with a file."""
    target = urllib.parse.urlsplit(base)
    # The mock server is always on loopback; the host is a constant, not input.
    host = "127.0.0.1" if target.hostname in ("127.0.0.1", "localhost") else None
    if target.scheme != "http" or host is None or not path.startswith("/"):
        raise ValueError(f"not the mock server: {base}{path}")
    conn = http.client.HTTPConnection(host, target.port, timeout=60)
    try:
        conn.request("GET", path, headers={"authorization": f"Bearer {token}"})
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def poll_generations_job(base, token, job_id, timeout=30):
    """The job of GET /v1/jobs/{id} once it is terminal (or the last answer)."""
    deadline = time.time() + timeout
    job = {}
    while time.time() < deadline:
        status, _, job = raw(base, "GET", f"/v1/jobs/{job_id}", token=token)
        if status == 200 and job.get("status") in ("completed", "failed", "cancelled"):
            return job
        time.sleep(0.3)
    return job


def check_generations_job(base, token, label, submit_path, body, models, download):
    """Submit through the generations API, poll /v1/jobs, look at the output."""
    status, job = expect(
        base,
        token,
        f"{label}: the generations submit is accepted",
        submit_path,
        body,
        202,
    )
    if status != 202:
        return
    jid = job.get("id", "")
    note(
        job.get("model") in models,
        f"{label}: the job names its model",
        f"model={job.get('model')!r}",
    )
    note(
        "outputs" not in job or job.get("status") == "completed",
        f"{label}: no outputs before the job is completed",
        f"keys={sorted(job)}",
    )
    done = poll_generations_job(base, token, jid)
    note(
        done.get("status") == "completed",
        f"{label}: /v1/jobs/{{id}} reports the job completed",
        f"status={done.get('status')}",
    )
    outputs = done.get("outputs") or [{}]
    note(
        outputs[0].get("url") == f"v1/jobs/{jid}/content/0"
        and outputs[0].get("content_type") == "video/mp4",
        f"{label}: the output points at v1/jobs/{{id}}/content/0",
        f"output={outputs[0]}",
    )
    if download:
        code, data = fetch_bytes(base, f"/v1/jobs/{jid}/content/0", token)
        note(
            code == 200 and len(data) > 0,
            f"{label}: the content of the output is the mp4",
            f"status={code} bytes={len(data)}",
        )
    code, _, listed = raw(base, "GET", "/v1/jobs", token=token)
    mine = [j for j in listed if j.get("id") == jid] if isinstance(listed, list) else []
    note(
        code == 200 and len(mine) == 1 and mine[0].get("status") == "completed",
        f"{label}: GET /v1/jobs lists the job like /v1/jobs/{{id}}",
        f"status={code} listed={len(mine)}",
    )
    code, _, _ = raw(base, "GET", f"/v1/jobs/{jid}/content/1", token=token)
    note(code == 404, f"{label}: there is no second output", f"status={code}")
    code, _, payload = raw(base, "POST", f"/v1/jobs/{jid}/cancel", token=token)
    note(
        code == 409 and payload.get("detail") == "Job is already completed",
        f"{label}: cancelling a completed job is a 409",
        f"status={code} detail={payload.get('detail')!r}",
    )
    code, _, _ = raw(
        base, "GET", "/v1/jobs/00000000-0000-0000-0000-000000000000", token=token
    )
    note(code == 404, f"{label}: an unknown job is 404", f"status={code}")
    code, _, payload = raw(base, "DELETE", f"/v1/jobs/{jid}", token=token)
    note(
        code == 200 and payload.get("deleted") is True,
        f"{label}: DELETE /v1/jobs/{{id}} removes the job",
        f"status={code}",
    )
    code, _, _ = raw(base, "GET", f"/v1/jobs/{jid}", token=token)
    note(code == 404, f"{label}: the deleted job is gone", f"status={code}")


def check_wan_generations(base, token):
    """Wan2.2 I2V deployment: the generations API the evals and benchmarks use."""
    frame = "data:image/png;base64," + png_b64(64, 48)
    body = {
        "prompt": "a stream",
        "first_frame": frame,
        "size": "480p",
        "aspect_ratio": "16:9",
        "seed": 42,
    }
    check_generations_job(
        base,
        token,
        "generations i2v",
        WAN_GENERATIONS,
        body,
        ("wan-ai/wan2.2-i2v-a14b",),
        download=True,
    )
    expect(
        base,
        token,
        "generations i2v: ?async=false still answers with a job",
        WAN_GENERATIONS + "?async=false",
        body,
        202,
    )
    # The output reports the seed chosen for a request without one, and has no
    # sound; a final job says when it expires.
    status, job = expect(
        base,
        token,
        "generations i2v: a request without a seed",
        WAN_GENERATIONS,
        {k: v for k, v in body.items() if k != "seed"},
        202,
    )
    if status == 202:
        done = poll_generations_job(base, token, job.get("id", ""))
        output = (done.get("outputs") or [{}])[0]
        seed = output.get("seed")
        note(
            isinstance(seed, int) and 0 <= seed <= 2**31 - 1,
            "generations i2v: the output reports the seed chosen",
            f"seed={seed!r}",
        )
        note(
            "audio" in output and output["audio"] is None,
            "generations i2v: the output has no audio",
            f"output={output}",
        )
        completed_at = done.get("completed_at")
        note(
            isinstance(completed_at, int)
            and done.get("expires_at") == completed_at + 86400,
            "generations i2v: expires_at is completed_at + 24 h",
            f"completed_at={completed_at} expires_at={done.get('expires_at')}",
        )
        raw(base, "DELETE", f"/v1/jobs/{job.get('id', '')}", token=token)
    for name, changed, fields in (
        ("a size the pipeline is not built for", {"size": "720p"}, ["size"]),
        ("an unknown field", {"num_inference_steps": 4}, ["num_inference_steps"]),
        (
            "every problem is reported",
            {"aspect_ratio": "4:3", "size": "1080p"},
            ["aspect_ratio", "size"],
        ),
        ("bare base64 is not a frame", {"last_frame": "QUJD"}, ["last_frame"]),
        ("a seed above int32", {"seed": 2**31}, ["seed"]),
        (
            "a first_frame that is not an image",
            {"first_frame": "data:image/png;base64,bm90IGFuIGltYWdl"},
            ["first_frame"],
        ),
    ):
        expect_fields(
            base,
            token,
            f"generations i2v: {name}",
            {**body, **changed},
            fields,
            WAN_GENERATIONS,
        )
    expect_fields(
        base,
        token,
        "generations i2v: first_frame is required",
        {k: v for k, v in body.items() if k != "first_frame"},
        ["first_frame"],
        WAN_GENERATIONS,
    )
    expect(
        base,
        token,
        "generations i2v: a URL is refused (no allowed domains)",
        WAN_GENERATIONS,
        {**body, "first_frame": "https://example.com/a.png"},
        400,
        "Media URL",
    )
    expect(
        base,
        token,
        "generations i2v: the LTX route is not served here",
        LTX_GENERATIONS,
        {"prompt": "p"},
        404,
        "does not serve",
    )
    expect(
        base,
        token,
        "generations i2v: the MiniMax route is not served here",
        H3_GENERATIONS,
        {"prompt": "p", "images": [frame]},
        404,
        "does not serve",
    )


# ---- the generations API of LTX-2.3 distilled (phase ltx) ---------------------------


def error_fields(payload):
    """The fields a ValidationError ``detail`` names, or None if it is not one."""
    found = payload.get("detail")
    if not isinstance(found, list) or not all(
        isinstance(e, dict)
        and isinstance(e.get("loc"), list)
        and isinstance(e.get("msg"), str)
        and isinstance(e.get("type"), str)
        for e in found
    ):
        return None
    # The field: ("body", field) or ("body", field, index); ("body",) for the body.
    return sorted(str(e["loc"][1] if len(e["loc"]) > 1 else e["loc"][0]) for e in found)


def expect_fields(base, token, name, body, fields, path=LTX_GENERATIONS):
    status, _, payload = raw(base, "POST", path, body, token)
    got = error_fields(payload)
    note(
        status == 422 and got == sorted(fields),
        name,
        f"status={status} fields={got} (want {sorted(fields)})",
    )


def check_ltx_generations(base, token):
    """LTX-2.3 distilled deployment: the generations API the spec tests use."""
    body = {"prompt": "a fishing boat at dawn", "seed": 42}
    for label, tok in (("no token", None), ("wrong token", "wrong-" + token)):
        status, _, _ = raw(base, "POST", LTX_GENERATIONS, body, tok)
        note(status == 401, f"generations ltx: 401 with {label}", f"status={status}")
    check_generations_job(
        base,
        token,
        "generations ltx",
        LTX_GENERATIONS,
        body,
        ("lightricks/ltx-2.3-fast",),
        download=True,
    )

    # The output describes the one shape, its sound, and the seed chosen for a
    # request without one; a final job says when it expires.
    status, job = expect(
        base,
        token,
        "generations ltx: a request without a seed",
        LTX_GENERATIONS,
        {"prompt": "a fishing boat at dawn", "duration": 6, "fps": 25},
        202,
    )
    if status == 202:
        done = poll_generations_job(base, token, job.get("id", ""))
        output = (done.get("outputs") or [{}])[0]
        want = {"width": 1920, "height": 1088, "fps": 25, "num_frames": 153}
        note(
            all(output.get(k) == v for k, v in want.items())
            and abs(output.get("duration", 0) - 6.12) < 1e-6,
            "generations ltx: the output is 1920x1088, 153 frames at 25 fps",
            f"output={output}",
        )
        note(
            output.get("audio")
            == {"codec": "aac", "sample_rate": 48000, "channels": 2},
            "generations ltx: the output has its AAC track",
            f"audio={output.get('audio')}",
        )
        seed = output.get("seed")
        note(
            isinstance(seed, int) and 0 <= seed <= 2**31 - 1,
            "generations ltx: the output reports the seed chosen",
            f"seed={seed!r}",
        )
        completed_at = done.get("completed_at")
        note(
            isinstance(completed_at, int)
            and done.get("expires_at") == completed_at + 86400,
            "generations ltx: expires_at is completed_at + 24 h",
            f"completed_at={completed_at} expires_at={done.get('expires_at')}",
        )
        raw(base, "DELETE", f"/v1/jobs/{job.get('id', '')}", token=token)

    expect_fields(
        base, token, "generations ltx: prompt is required", {"seed": 1}, ["prompt"]
    )
    expect_fields(
        base,
        token,
        "generations ltx: an unknown field",
        {**body, "num_inference_steps": 8},
        ["num_inference_steps"],
    )
    expect_fields(
        base,
        token,
        "generations ltx: every problem is reported",
        {**body, "aspect_ratio": "9:16", "size": "4K"},
        ["aspect_ratio", "size"],
    )
    expect_fields(
        base,
        token,
        "generations ltx: a duration it does not serve",
        {**body, "duration": 5},
        ["duration"],
    )
    expect_fields(
        base,
        token,
        "generations ltx: a seed above int32",
        {**body, "seed": 2**31},
        ["seed"],
    )
    expect(
        base,
        token,
        "generations ltx: the Wan2.2 I2V route is not served here",
        WAN_GENERATIONS,
        {"prompt": "p", "first_frame": "data:image/png;base64,QUJD"},
        404,
        "does not serve",
    )
    expect(
        base,
        token,
        "generations ltx: the text route stays open",
        GEN,
        {"prompt": "a stream"},
        202,
    )


def fetch_presigned(url):
    """(status, body bytes) of a GET of a presigned URL on the local S3 mock."""
    target = urllib.parse.urlsplit(url)
    # The S3 mock is always on loopback; the host is a constant, not input.
    if target.scheme != "http" or target.hostname != "127.0.0.1":
        raise ValueError(f"not the local S3 mock: {url}")
    conn = http.client.HTTPConnection("127.0.0.1", target.port, timeout=60)
    try:
        conn.request("GET", f"{target.path}?{target.query}")
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def wan_generations_body():
    return {
        "prompt": "a stream",
        "first_frame": "data:image/png;base64," + png_b64(64, 48),
        "size": "480p",
        "aspect_ratio": "16:9",
        "seed": 42,
    }


def hide_mock_clip(directory, expected):
    """Only touch the single mock output produced in this isolated phase."""
    clips = list(directory.glob("mock-*.mp4"))
    if len(clips) != 1 or not expected or clips[0].read_bytes() != expected:
        note(False, "identify the mock output", f"found {len(clips)} clips")
        return False
    clips[0].rename(clips[0].with_suffix(".hidden"))
    return True


def check_s3_publish(base, token, store_url, directory):
    """OUTPUT_STORE=s3: the output URL is a presigned GET of the stored mp4."""
    status, job = expect(
        base,
        token,
        "s3: the generations submit is accepted",
        WAN_GENERATIONS,
        wan_generations_body(),
        202,
    )
    if status != 202:
        return
    jid = job.get("id", "")
    done = poll_generations_job(base, token, jid)
    note(
        done.get("status") == "completed",
        "s3: the job completes",
        f"status={done.get('status')} error={done.get('error')}",
    )
    url = (done.get("outputs") or [{}])[0].get("url", "")
    note(
        url.startswith(f"{store_url}/") and "X-Amz-Signature=" in url,
        "s3: the output URL is a presigned store URL",
        f"url={url[:120]}",
    )
    note(
        f"/outputs/{jid}/" in url,
        "s3: the object key is outputs/{job_id}/{file}",
        f"url={url[:120]}",
    )
    if not url.startswith(f"{store_url}/"):
        return
    code, stored = fetch_presigned(url)
    _, local = fetch_bytes(base, f"/v1/jobs/{jid}/content/0", token)
    note(
        code == 200 and len(stored) > 0 and stored == local,
        "s3: the presigned URL serves the same bytes as /content/0",
        f"status={code} stored={len(stored)} local={len(local)}",
    )
    code, _, listed = raw(base, "GET", "/v1/jobs", token=token)
    mine = [j for j in listed if j.get("id") == jid] if isinstance(listed, list) else []
    note(
        code == 200
        and len(mine) == 1
        and (mine[0].get("outputs") or [{}])[0].get("url", "").startswith(store_url),
        "s3: GET /v1/jobs lists the presigned URL too",
        f"status={code} listed={len(mine)}",
    )

    if directory and hide_mock_clip(directory, local):
        path = f"/v1/jobs/{jid}"
        code, _, after = raw(base, "GET", path, token=token)
        url = (after.get("outputs") or [{}])[0].get("url", "")
        note(
            code == 200
            and after.get("status") == "completed"
            and url.startswith(f"{store_url}/")
            and fetch_presigned(url) == (200, local)
            and fetch_bytes(base, path + "/content/0", token)[0] == 404,
            "s3: polling still returns a readable S3 URL after local loss",
            f"poll status={code}",
        )


def check_s3_upload_fails(base, token, directory):
    """OUTPUT_STORE=s3 with a missing bucket: the job completes and serves the
    local copy."""
    status, job = expect(
        base,
        token,
        "s3-fail: the generations submit is accepted",
        WAN_GENERATIONS,
        wan_generations_body(),
        202,
    )
    if status != 202:
        return
    jid = job.get("id", "")
    done = poll_generations_job(base, token, jid)
    note(
        done.get("status") == "completed",
        "s3-fail: the job completes",
        f"status={done.get('status')} error={done.get('error')}",
    )
    url = ((done.get("outputs") or [{}])[0]).get("url")
    note(
        url == f"v1/jobs/{jid}/content/0",
        "s3-fail: the output URL is the content route",
        f"url={url}",
    )
    status, _, data = fetch_raw(base, f"/{url}", token)
    note(
        status == 200 and len(data) > 0,
        "s3-fail: the content route serves the local copy",
        f"status={status} bytes={len(data)}",
    )

    if directory and hide_mock_clip(directory, data):
        path = f"/v1/jobs/{jid}"
        code, _, listed = raw(base, "GET", "/v1/jobs", token=token)
        poll, _, failed = raw(base, "GET", path, token=token)
        note(
            code == poll == 200
            and isinstance(listed, list)
            and failed in listed
            and failed.get("status") == "failed"
            and failed.get("error", {}).get("code") == "output_lost"
            and failed.get("expires_at") == done["expires_at"]
            and "outputs" not in failed
            and fetch_bytes(base, path + "/content/0", token)[0] == 409,
            "s3-fail: list and poll report a lost fallback without an output URL",
            f"list={code} poll={poll} status={failed.get('status')}",
        )
        deleted, _, _ = raw(base, "DELETE", path, token=token)
        after, _, _ = raw(base, "GET", path, token=token)
        note(
            deleted == 200 and after == 404,
            "s3-fail: a lost job can still be deleted",
            f"delete={deleted} poll={after}",
        )


def check_h3_generations(base, token):
    """MiniMax-H3 Ref2VA deployment: the generations API the benchmark uses."""
    frame = "data:image/png;base64," + png_b64(64, 64)
    body = {
        "prompt": "a stream",
        "duration": 5,
        "seed": 0,
        "aspect_ratio": "16:9",
        "images": [frame],
    }
    models = ("minimaxai/minimax-h3-ref2va",)
    check_generations_job(
        base, token, "generations ref2va", H3_GENERATIONS, body, models, download=False
    )
    expect(
        base,
        token,
        "generations ref2va: the LightX2V route is not served by the base runner",
        H3_LIGHTX2V_GENERATIONS,
        body,
        404,
        "does not serve that model",
    )
    expect(
        base,
        token,
        "generations ref2va: the FastH3-Omni route is not served by the base runner",
        H3_FASTH3_OMNI_GENERATIONS,
        body,
        404,
        "does not serve that model",
    )
    check_h3_output(
        base,
        token,
        "generations ref2va",
        H3_GENERATIONS,
        {"prompt": "a stream", "images": [frame], "aspect_ratio": "3:4"},
        (768, 1024),
    )
    for name, changed, fields in (
        ("an unknown field", {"first_frame": frame}, ["first_frame"]),
        ("images must be a list", {"images": frame}, ["images"]),
        ("too many images", {"images": [frame] * 10}, ["images"]),
        ("bare base64 is not an image", {"images": ["QUJD"]}, ["images"]),
        ("a blank prompt", {"prompt": "   "}, ["prompt"]),
        (
            "adaptive has no frame to follow",
            {"aspect_ratio": "adaptive"},
            ["aspect_ratio"],
        ),
        (
            "every problem is reported",
            {"aspect_ratio": "2:1", "size": "4K"},
            ["aspect_ratio", "size"],
        ),
        ("a duration below 4 s", {"duration": 3}, ["duration"]),
        (
            "an image that is not one",
            {"images": [frame, "data:image/png;base64,bm90IGFuIGltYWdl"]},
            ["images"],
        ),
    ):
        expect_fields(
            base,
            token,
            f"generations ref2va: {name}",
            {**body, **changed},
            fields,
            H3_GENERATIONS,
        )
    expect(
        base,
        token,
        "generations ref2va: no reference is refused by the Ref2VA rule",
        H3_GENERATIONS,
        {"prompt": "p", "duration": 5},
        422,
        "reference",
    )
    expect(
        base,
        token,
        "generations ref2va: the Wan route is not served here",
        WAN_GENERATIONS,
        {"prompt": "p", "first_frame": frame},
        404,
        "does not serve",
    )


def check_h3_output(base, token, label, path, body, shape):
    """A MiniMax-H3 output: its canvas, 5 s at 24 fps, AAC, the seed chosen."""
    status, job = expect(
        base, token, f"{label}: a request without a seed", path, body, 202
    )
    if status != 202:
        return
    done = poll_generations_job(base, token, job.get("id", ""))
    output = (done.get("outputs") or [{}])[0]
    want = {"width": shape[0], "height": shape[1], "fps": 24, "num_frames": 124}
    note(
        all(output.get(k) == v for k, v in want.items())
        and abs(output.get("duration", 0) - 124 / 24) < 1e-6,
        f"{label}: the output is {shape[0]}x{shape[1]}, 124 frames at 24 fps",
        f"output={output}",
    )
    note(
        output.get("audio") == {"codec": "aac", "sample_rate": 32000, "channels": 2},
        f"{label}: the output has its AAC track",
        f"audio={output.get('audio')}",
    )
    seed = output.get("seed")
    note(
        isinstance(seed, int) and 0 <= seed <= 2**31 - 1,
        f"{label}: the output reports the seed chosen",
        f"seed={seed!r}",
    )
    completed_at = done.get("completed_at")
    note(
        isinstance(completed_at, int)
        and done.get("expires_at") == completed_at + 86400,
        f"{label}: expires_at is completed_at + 24 h",
        f"completed_at={completed_at} expires_at={done.get('expires_at')}",
    )
    raw(base, "DELETE", f"/v1/jobs/{job.get('id', '')}", token=token)


def check_fl2va(base, token):
    """MiniMax-H3 first/last frame deployment (MODEL_RUNNER=tt-minimax-h3-fl2va)."""
    keyframe = png_b64(320, 256)
    status, job = expect(
        base,
        token,
        "fl2va: text only is accepted (runs as t2va)",
        GEN,
        {"prompt": "a stream"},
        202,
    )
    if status == 202:
        finish(base, token, job["id"])
    expect(
        base,
        token,
        "fl2va: the public i2v route requires image_prompts",
        I2V,
        {"prompt": "a stream"},
        422,
        "image_prompts",
    )
    expect(
        base,
        token,
        "fl2va: an empty image_prompts list is refused",
        I2V,
        {"prompt": "a stream", "image_prompts": []},
        422,
        "1 to 81 entries",
    )
    status, job = expect(
        base,
        token,
        "fl2va: first and last keyframe are accepted",
        I2V,
        {
            "prompt": "p",
            "image_prompts": [
                {"image": keyframe, "frame_pos": 0},
                {"image": keyframe, "frame_pos": -1},
            ],
        },
        202,
    )
    if status == 202:
        finish(base, token, job["id"])
    expect(
        base,
        token,
        "fl2va: three keyframes",
        I2V,
        {
            "prompt": "p",
            "image_prompts": [
                {"image": keyframe, "frame_pos": 0},
                {"image": keyframe, "frame_pos": -1},
                {"image": keyframe, "frame_pos": 5},
            ],
        },
        422,
        "at most two image_prompts",
    )
    expect(
        base,
        token,
        "fl2va: frame_pos must be 0 or -1",
        I2V,
        {"prompt": "p", "image_prompts": [{"image": keyframe, "frame_pos": 7}]},
        422,
        "must be 0 (first) or -1 (last)",
    )
    expect(
        base,
        token,
        "fl2va: a keyframe under 256 pixels",
        I2V,
        {
            "prompt": "p",
            "image_prompts": [{"image": png_b64(100, 100), "frame_pos": 0}],
        },
        422,
        "each side must be from 256 to 5760",
    )
    expect(
        base,
        token,
        "fl2va: /ref2va is refused",
        REF2VA,
        {"prompt": "p", "references": {"images": [{"b64": keyframe}]}},
        422,
        "does not serve Ref2VA",
    )


FL2VA_LIGHTX2V_GENERATIONS = "/v1/generations/lightx2v/minimax-h3-fl2va-lightx2v"
FL2VA_GENERATIONS = "/v1/generations/minimaxai/minimax-h3-fl2va"


def check_fl2va_generations(base, token):
    """MiniMax-H3 FL2VA deployment: the generations API (first_frame/last_frame)."""
    frame = "data:image/png;base64," + png_b64(320, 256)
    models = ("minimaxai/minimax-h3-fl2va",)
    check_generations_job(
        base,
        token,
        "generations fl2va (first and last frame)",
        FL2VA_GENERATIONS,
        {
            "prompt": "a stream",
            "duration": 5,
            "first_frame": frame,
            "last_frame": frame,
        },
        models,
        download=False,
    )
    check_generations_job(
        base,
        token,
        "generations fl2va (base route, text only)",
        FL2VA_GENERATIONS,
        {"prompt": "a stream", "duration": 5, "aspect_ratio": "16:9"},
        models,
        download=False,
    )
    check_generations_job(
        base,
        token,
        "generations fl2va (last frame only)",
        FL2VA_GENERATIONS,
        {"prompt": "a stream", "last_frame": frame},
        models,
        download=False,
    )
    expect(
        base,
        token,
        "generations fl2va: the LightX2V route is not served by the base runner",
        FL2VA_LIGHTX2V_GENERATIONS,
        {"prompt": "p", "first_frame": frame},
        404,
        "does not serve that model",
    )
    expect(
        base,
        token,
        "generations fl2va: the text-only FastH3 route is not served by FL2VA",
        H3_T2VA_FASTH3_GENERATIONS,
        {"prompt": "p"},
        404,
        "does not serve that model",
    )
    # An adaptive output follows its keyframe (320x256 -> 960x768); a ratio
    # sets the canvas of a text-only one.
    check_h3_output(
        base,
        token,
        "generations fl2va (adaptive)",
        FL2VA_GENERATIONS,
        {"prompt": "a stream", "last_frame": frame},
        (960, 768),
    )
    check_h3_output(
        base,
        token,
        "generations fl2va (text only)",
        FL2VA_GENERATIONS,
        {"prompt": "a stream", "aspect_ratio": "21:9"},
        (1536, 672),
    )
    small = "data:image/png;base64," + png_b64(100, 100)
    for name, body, fields in (
        ("an unknown field", {"prompt": "p", "images": [frame]}, ["images"]),
        (
            "a ratio other than adaptive with a frame",
            {"prompt": "p", "first_frame": frame, "aspect_ratio": "16:9"},
            ["body"],
        ),
        (
            "adaptive without a frame",
            {"prompt": "p", "aspect_ratio": "adaptive"},
            ["body"],
        ),
        ("a size tier that is not served", {"prompt": "p", "size": "480p"}, ["size"]),
        (
            "first_frame must be a URL or a data URI",
            {"prompt": "p", "first_frame": "not a data uri"},
            ["first_frame"],
        ),
        (
            "a first_frame under 256 pixels",
            {"prompt": "p", "first_frame": small, "last_frame": frame},
            ["first_frame"],
        ),
        (
            "a last_frame under 256 pixels",
            {"prompt": "p", "last_frame": small},
            ["last_frame"],
        ),
        (
            "a first_frame wider than 4:1",
            {
                "prompt": "p",
                "first_frame": "data:image/png;base64," + png_b64(1280, 256),
            },
            ["first_frame"],
        ),
    ):
        expect_fields(
            base, token, f"generations fl2va: {name}", body, fields, FL2VA_GENERATIONS
        )
    expect(
        base,
        token,
        "generations fl2va: a URL is refused (no allowed domains)",
        FL2VA_GENERATIONS,
        {"prompt": "p", "first_frame": "https://example.com/a.png"},
        400,
        "MEDIA_URL_ALLOWED_DOMAINS",
    )
    expect(
        base,
        token,
        "generations fl2va: the Ref2VA route is not served here",
        H3_GENERATIONS,
        {"prompt": "p", "images": [frame]},
        404,
        "does not serve",
    )
    expect(
        base,
        token,
        "generations fl2va: the Wan route is not served here",
        WAN_GENERATIONS,
        {"prompt": "p", "first_frame": frame},
        404,
        "does not serve",
    )


def main():
    parser = argparse.ArgumentParser()
    # These phases only run against the server that run_server_tests.sh starts on
    # this machine, so the address is fixed and only the port is a parameter.
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument(
        "--phase",
        default="main",
        choices=[
            "main",
            "sync-error",
            "limits",
            "warmup",
            "cancel-race",
            "i2v",
            "media-url",
            "ref2va",
            "fl2va",
            "ltx",
            "s3",
            "s3-fail",
        ],
    )
    parser.add_argument(
        "--mock-output-dir",
        type=Path,
        help="isolated mock runner directory for local loss checks (s3, s3-fail)",
    )
    parser.add_argument(
        "--store-url",
        default="",
        help="S3_ENDPOINT_URL/S3_BUCKET of the server (phase s3)",
    )
    parser.add_argument(
        "--max-queue",
        type=int,
        default=0,
        help="MAX_QUEUE_SIZE of the server; 0 skips the 429 check",
    )
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    token = os.environ.get("VIDEO_API_KEY", "your-secret-key")

    if args.phase == "warmup":
        check_warmup(base, token)
    else:
        status, _, live = raw(base, "GET", "/tt-liveness")
        if not (status == 200 and live.get("model_ready") is True):
            print("server is not ready")
            return 1
        if args.phase == "main":
            check_auth(base, token)
            check_queue_cancel_delete(base, token)
            check_sync_ok(base, token)
            check_sync_client_gone(base, token)
            check_stage_metrics(base, token)
            check_download(base, token)
            if args.max_queue > 0:
                check_queue_full(base, token, args.max_queue)
        elif args.phase == "sync-error":
            check_sync_error(base, token)
        elif args.phase == "limits":
            check_job_limit(base, token)
        elif args.phase == "cancel-race":
            check_cancel_race(base, token)
            # two device groups: the worker process mode, so the stage times
            # travel from the worker to the server
            check_stage_metrics(base, token)
        elif args.phase == "i2v":
            check_i2v(base, token)
            check_wan_generations(base, token)
        elif args.phase == "media-url":
            check_media_url(base, token)
        elif args.phase == "ref2va":
            check_ref2va(base, token)
            check_h3_generations(base, token)
        elif args.phase == "fl2va":
            check_fl2va(base, token)
            check_fl2va_generations(base, token)
        elif args.phase == "ltx":
            check_ltx_generations(base, token)
        elif args.phase == "s3":
            check_s3_publish(base, token, args.store_url, args.mock_output_dir)
        elif args.phase == "s3-fail":
            check_s3_upload_fails(base, token, args.mock_output_dir)
    print(f"\n{cc.PASS} passed, {cc.FAIL} failed")
    return 0 if cc.FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
