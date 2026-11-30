# Mock tests of the video service (no device)

Tests that work without a device: a local HTTP stub, contract cases and server
tests that run against the server with the mock runner. The unit tests are described in
`tests/video/UNIT_TESTS.md`, and the tests on a real device are in
`tests/video/real_device/`.

## Files in this folder

| File | What it is |
|---|---|
| `video_mock_http.cpp` | HTTP stub: the same request parser and `VideoJobStore` as the service, without Drogon, workers or a device. A job finishes at once, the result is `mock://video/<task_id>` (not an mp4 file) |
| `run_video_mock.sh` | compiles the stub, sends requests and prints each response, the stub log and what was checked (a manual demo) |
| `run_contract_tests.sh` | starts the stub on port 18080 and runs `contract_cases.py`; with `VIDEO_BASE_URL` set it targets that server instead |
| `contract_cases.py` | contract checks of the job API (async mode). Takes `--base-url`, so it can run against any server |
| `server_cases.py` | checks against a real `tt_media_server_cpp` with the mock runner, by phase |
| `run_server_tests.sh` | starts the server with the mock runner once per phase (private shm names) and runs `server_cases.py` |
| `worker_crash_cases.py` | starts its own server with the mock runner, kills the worker with `SIGKILL` and checks the failed job, the restart, the restart limit and that a worker whose warmup fails exits |
| `inprocess_cases.py` | in process mode (one `DEVICE_IDS` group: the runner on a thread of the server, queue in memory): how the mode is chosen (one group, one group with four chips, two groups, a refused configuration), no child process / shm queue / ipc folder, cancel takes a queued job out of the queue, sync and the `429` limit, SIGTERM idle and during a generation, a failed warmup stops the server. `--only a,b` runs some cases |
| `lifecycle_cases.py` | starts its own server per case: the background cleaner, `stale_job`, SIGTERM during a job, a dropped sync request, two sync requests, the warmup window of a restarted worker, a crash before `CLAIMED`, 400 concurrent requests, 10000 jobs, parallel downloads, no ffmpeg. `--only a,b` runs some cases |
| `python_parity_cases.py` | sends the same MiniMax-H3 FL2VA / Ref2VA requests to the Python server's submit checks (called directly, no device) and to the C++ server with the mock runner, and prints status and message of both. Needs tt-metal and the Python server's code (see its header); not part of `run_server_tests.sh` |
| `canary_cases.py` | the canary monitor, once in process and once with worker processes, with fast canary settings and the mock runner failing, delaying or passing the health check (`TT_VIDEO_MOCK_CANARY_FAIL`, `_DELAY_MS`, `_DEEP_FAIL`). Cases: healthy, fail (gate off: still 200), fail-gate (503 on `/tt-liveness` and `/health`), disabled, deep, deep-off, deep-fail (misses counted per tier), timeout, busy (a running request is proof of life). `--only a,b` and `--mode inprocess,worker` select a part |

`contract_cases.py` checks the job API (async mode; sync mode is covered by
`server_cases.py`): `POST /v1/videos/generations` returns 202 and a job id,
polling until the job is `completed`, the job list, `download`, `cancel`,
`DELETE`, an unknown job 404 and body validation. `tests/video/run_device_tests.sh`
uses the same checks against a real server with a device.

Without a server (local stub):

```bash
./tests/video/mock/run_contract_tests.sh
```

The stub is built with the system jsoncpp, so `libjsoncpp-dev` must be installed
(`pkg-config --cflags --libs jsoncpp` must work).

## Server tests (401, 409, cancel, 429)

`./tests/video/mock/run_server_tests.sh` starts a real `tt_media_server_cpp` with the
mock runner (once per phase) and runs `server_cases.py`: 401, 409 on `DELETE` of
an active job, cancel of a queued and a running job, sync mode (mp4), 429 when
the queue is full, 503 at `MAX_JOBS` and during warmup, and the cancel/CLAIMED
race. No device is needed. The script needs a built `./build/tt_media_server_cpp`.

Phases (see `server_cases.py`): `main`, `sync-error`, `limits`, `warmup`,
`cancel-race`.

## Execution mode in the tests

Only the number of `DEVICE_IDS` groups decides the mode: one group runs the runner on a thread
of the server, two groups run two worker processes. The API phases of `run_server_tests.sh` and
most `lifecycle_cases.py` cases use one group. The cases that are about a worker process
(`worker_crash_cases.py`, the `sigterm`, `restart` and `preclaim` cases of `lifecycle_cases.py`,
and the `cancel-race` phase) start the server with `DEVICE_IDS="(0),(1)"`; the mock runner opens no
chip. They kill only **busy** workers: killing an idle one can block the next `POST` (see
`docs/VIDEO_SERVICE.md`, Known limitations). `inprocess_cases.py` covers what is specific to one
group.

```bash
python3 tests/video/mock/inprocess_cases.py
```

## Worker crash tests

```bash
python3 tests/video/mock/worker_crash_cases.py
```

Starts its own server (ports 18150 and 18151, private shm names, a temporary
output folder) and kills the worker with `SIGKILL`: the job the worker had taken
becomes `failed` (`processing_error`), a new worker starts, the job waiting in the
queue is served, and with `TT_VIDEO_WORKER_MAX_RESTARTS=1` the second crash makes the
server exit with code 1. Case C starts the real device runner with a wrong `TT_VIDEO_PYTHON_DIR` (the `cpp_dit_adapters` package is not found, no chip is opened) and checks that the failed worker exits, so the server exits with code 1; it guards the fix of a GIL deadlock on that path. Needs a built `./build/tt_media_server_cpp`.

## Cancel in the queue (manually, no device)

The contract tests do not cover `cancel` of a job waiting in the queue (the
server tests above do). A manual test with a slowed-down mock runner
(`TT_VIDEO_MOCK_DELAY_MS`) and its own shm queue names, so that it does not
disturb another server on the same machine:

```bash
MODEL_SERVICE=video MODEL_RUNNER_TYPE=video_mock MODEL_RUNNER=tt-wan2.2 \
OPENAI_API_KEY=test TT_VIDEO_MOCK_DELAY_MS=4000 \
TT_MEDIA_TASK_QUEUE=cxl_tasks TT_MEDIA_RESULT_QUEUE=cxl_results \
TT_WARMUP_SIGNALS_QUEUE=cxl_warm TT_WORKER_METRICS_SHM=/cxl_metrics \
./build/tt_media_server_cpp -p 18099 &
# three POSTs, then cancel 2 and 3 (queued) and 1 (running) at once
```

Expected: the log shows `MockVideoRunner task 1` and twice `skipping cancelled
task`; all three jobs end as `cancelled`, without `error`.
