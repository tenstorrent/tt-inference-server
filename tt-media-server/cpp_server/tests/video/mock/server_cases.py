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
"""

import argparse
import json
import os
import sys
import time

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
        note(status == 401, f"401 POST {label}", f"status={status}")
        status, _, _ = raw(base, "GET", "/v1/videos/jobs", token=tok)
        note(status == 401, f"401 GET jobs {label}", f"status={status}")
    status, _, _ = raw(base, "GET", "/v1/videos/jobs", token=token)
    note(status == 200, "200 with a valid token", f"status={status}")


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
    return payload.get("detail") or payload.get("error", {}).get("message", "")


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
        echo = job.get("request_parameters", {}).get("image_prompts")
        note(
            echo == [{"frame_pos": 0}],
            "i2v: the job echoes frame_pos only, not the image",
            f"image_prompts={echo}",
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
        "i2v: a URL is refused with 400 (downloads are off)",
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
        "URL downloads are not enabled",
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


def main():
    parser = argparse.ArgumentParser()
    # These phases only run against the server that run_server_tests.sh starts on
    # this machine, so the address is fixed and only the port is a parameter.
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument(
        "--phase",
        default="main",
        choices=["main", "sync-error", "limits", "warmup", "cancel-race", "i2v"],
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
    print(f"\n{cc.PASS} passed, {cc.FAIL} failed")
    return 0 if cc.FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
