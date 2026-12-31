#!/usr/bin/env bash
# Starts tt_media_server_cpp with the mock video runner (private shm names, no
# device) once per phase and runs tests/video/mock/server_cases.py against it.
# Needs a built ./build/tt_media_server_cpp. Usage (from cpp_server):
#   ./tests/video/mock/run_server_tests.sh
# Phases: contract (contract_cases.py), then main, sync-error, limits, warmup and
# cancel-race (server_cases.py), and s3 / s3-fail when moto is installed
# (pip install "moto[server]"): a local S3 mock the server publishes to.
# These phases use one DEVICE_IDS group, so the runner runs on a thread of the server
# process. The worker process (several groups) is covered by worker_crash_cases.py
# and the cancel-race phase below, which starts two groups.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="${PORT:-18099}"
KEY="${VIDEO_API_KEY:-test}"
OUT="$(mktemp -d /tmp/tt-video-server-tests.XXXXXX)"
BASE="http://127.0.0.1:$PORT"
export VIDEO_API_KEY="$KEY"
rc=0
PID=""
S3_PID=""
S3_PORT="${S3_PORT:-18097}"

stop_server() {
  if [[ -n "$PID" ]]; then
    kill "$PID" 2>/dev/null || true
    wait "$PID" 2>/dev/null || true
    PID=""
  fi
}
trap 'stop_server; [[ -n "$S3_PID" ]] && kill "$S3_PID" 2>/dev/null; rm -rf "$OUT"' EXIT

# start_server <log> [ENV=VALUE ...]
start_server() {
  local log="$1"; shift
  env MODEL_SERVICE=video MODEL_RUNNER_TYPE=video_mock MODEL_RUNNER=tt-wan2.2 \
    OPENAI_API_KEY="$KEY" TT_VIDEO_OUTPUT_DIR="$OUT/videos" \
    TT_MEDIA_TASK_QUEUE=vst_tasks TT_MEDIA_RESULT_QUEUE=vst_results \
    TT_WARMUP_SIGNALS_QUEUE=vst_warm TT_WORKER_METRICS_SHM=/vst_metrics \
    "$@" "$ROOT/build/tt_media_server_cpp" -p "$PORT" >"$log" 2>&1 &
  PID=$!
}

wait_ready() {
  for _ in $(seq 1 120); do
    if curl -sf "$BASE/tt-liveness" | grep -q '"model_ready":true'; then return 0; fi
    sleep 1
  done
  return 1
}

run_phase() {  # run_phase <phase> <extra server_cases args> -- <server env...>
  local phase="$1" extra="$2"; shift 3
  echo "=== phase: $phase ==="
  start_server "$OUT/$phase.log" "$@"
  if [[ "$phase" != "warmup" ]] && ! wait_ready; then
    echo "the server did not become ready (log: $OUT/$phase.log)"; rc=1; stop_server; return
  fi
  python3 "$HERE/server_cases.py" --port "$PORT" --phase "$phase" $extra || rc=1
  if [[ "$phase" == "cancel-race" ]]; then
    # the worker log must show the second check stopped the task and that the
    # model never ran for it (only the "after race" job ran)
    if grep -q "skipping cancelled task 1 (after claim)" "$OUT/$phase.log" \
       && ! grep -q "MockVideoRunner\] task 1 " "$OUT/$phase.log"; then
      echo "PASS  race: worker log: skipped after claim, the runner was not started"
    else
      echo "FAIL  race: the worker log does not show a skip after claim"
      grep -h "task 1\|skipping" "$OUT/$phase.log" | head -5
      rc=1
    fi
  fi
  if [[ "$phase" == "main" ]]; then
    # check_sync_client_gone: the queued one is skipped, the running one's mp4 deleted
    for want in "Skipping sync task" "mp4 discarded"; do
      if grep -q "$want" "$OUT/$phase.log"; then
        echo "PASS  $phase: sync client hung up (log: ${want})"
      else
        echo "FAIL  $phase: the server log does not show '${want}'"
        rc=1
      fi
    done
  fi
  if [[ "$phase" == "i2v" ]]; then
    # the media must reach the runner (the mock logs what it received)
    want="image_prompts 1"
    if grep -q "MockVideoRunner\] task .* ${want}" "$OUT/$phase.log"; then
      echo "PASS  $phase: the mock runner received the media (log: ${want})"
    else
      echo "FAIL  $phase: the mock runner log does not show '${want}'"
      grep -h "MockVideoRunner" "$OUT/$phase.log" | head -3
      rc=1
    fi
  fi
  stop_server
}

run_contract() {
  echo "=== phase: contract ==="
  start_server "$OUT/contract.log" TT_VIDEO_MOCK_DELAY_MS=300 TT_VIDEO_MOCK_WRITE_FILE=1
  if ! wait_ready; then
    echo "the server did not become ready (log: $OUT/contract.log)"; rc=1; stop_server; return
  fi
  python3 "$HERE/contract_cases.py" --base-url "$BASE" --require-file || rc=1
  stop_server
}

# a real mp4 made by ffmpeg when it is installed (checks the faststart remux), else a fake one
WRITE=1; command -v ffmpeg >/dev/null 2>&1 && WRITE=ffmpeg
run_contract
run_phase main "--max-queue 3" -- TT_VIDEO_MOCK_DELAY_MS=3000 TT_VIDEO_MOCK_WRITE_FILE=$WRITE MAX_QUEUE_SIZE=3
run_phase sync-error "" -- MAX_QUEUE_SIZE=3
run_phase limits "" -- MAX_JOBS=2 MAX_QUEUE_SIZE=3
run_phase warmup "" -- TT_VIDEO_MOCK_WARMUP_MS=6000
# The race is between a worker process and the service (the shm queue and the
# cancel marker); with one group there is no such window, so this phase starts two
# groups, which means two worker processes.
run_phase cancel-race "" -- "DEVICE_IDS=(0),(1)" TT_MEDIA_TEST_PRECLAIM_DELAY_MS=1500 TT_VIDEO_MOCK_DELAY_MS=3000
# The routes a deployment serves depend on MODEL_RUNNER (the mock runner ignores
# it, so these phases only exercise the API: routes, submit checks, the echo).
run_phase i2v "" -- MODEL_RUNNER=tt-wan2.2-i2v TT_VIDEO_MOCK_WRITE_FILE=$WRITE
# Media URLs: only hosts on MEDIA_URL_ALLOWED_DOMAINS (the test starts its own HTTP
# server on 127.0.0.1), a download cap, a redirect limit, a URL length limit.
run_phase media-url "" -- MODEL_RUNNER=tt-wan2.2-i2v TT_VIDEO_MOCK_WRITE_FILE=$WRITE \
  MEDIA_URL_ALLOWED_DOMAINS=127.0.0.1 MEDIA_URL_MAX_BYTES=2000000 MEDIA_URL_MAX_REDIRECTS=3 \
  MEDIA_URL_MAX_LENGTH=256
run_phase ref2va "" -- MODEL_RUNNER=tt-minimax-h3-ref2va MEDIA_URL_ALLOWED_DOMAINS=127.0.0.1
run_phase fl2va "" -- MODEL_RUNNER=tt-minimax-h3-fl2va
run_phase ltx "" -- MODEL_RUNNER=tt-ltx-2.3-distilled TT_VIDEO_MOCK_WRITE_FILE=$WRITE
# Output store: the server publishes generations outputs to a local S3 mock.
if python3 -c "import moto.server" 2>/dev/null; then
  python3 -m moto.server -H 127.0.0.1 -p "$S3_PORT" >"$OUT/moto.log" 2>&1 &
  S3_PID=$!
  STORE="http://127.0.0.1:$S3_PORT"
  for _ in $(seq 1 30); do curl -s -o /dev/null "$STORE" && break; sleep 1; done
  curl -sf -X PUT "$STORE/tt-outputs" >/dev/null || { echo "FAIL  s3: bucket not created"; rc=1; }
  S3_ENV=(OUTPUT_STORE=s3 "S3_ENDPOINT_URL=$STORE" S3_REGION=us-east-1
          AWS_ACCESS_KEY_ID=test AWS_SECRET_ACCESS_KEY=test S3_MAX_ATTEMPTS=1
          MODEL_RUNNER=tt-wan2.2-i2v TT_VIDEO_MOCK_WRITE_FILE=$WRITE)
  # Each phase moves its own mock clip out of the way after checking the download.
  run_phase s3 "--store-url $STORE/tt-outputs --mock-output-dir $OUT/s3" -- \
    "${S3_ENV[@]}" S3_BUCKET=tt-outputs TT_VIDEO_OUTPUT_DIR="$OUT/s3"
  run_phase s3-fail "--mock-output-dir $OUT/s3-fail" -- \
    "${S3_ENV[@]}" S3_BUCKET=no-such-bucket TT_VIDEO_OUTPUT_DIR="$OUT/s3-fail"
  echo "=== phase: s3-config ==="
  start_server "$OUT/s3-config.log" OUTPUT_STORE=s3 MODEL_RUNNER=tt-wan2.2-i2v
  for _ in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
  if ! kill -0 "$PID" 2>/dev/null && grep -q "S3_BUCKET is not set" "$OUT/s3-config.log"; then
    echo "PASS  s3-config: OUTPUT_STORE=s3 without S3_BUCKET stops the server"
  else
    echo "FAIL  s3-config: the server started without S3_BUCKET"; rc=1
  fi
  stop_server
  # A deployment without /v1/jobs (text-to-video) ignores the store: it starts
  # even with an incomplete S3 configuration.
  echo "=== phase: s3-text ==="
  start_server "$OUT/s3-text.log" OUTPUT_STORE=s3 MODEL_RUNNER=tt-wan2.2
  if wait_ready && grep -q "OUTPUT_STORE=s3 is ignored" "$OUT/s3-text.log"; then
    echo "PASS  s3-text: a deployment without /v1/jobs ignores OUTPUT_STORE=s3"
  else
    echo "FAIL  s3-text: OUTPUT_STORE=s3 on a text-to-video deployment (log: $OUT/s3-text.log)"; rc=1
  fi
  stop_server
else
  echo "SKIP  s3: moto is not installed (pip install \"moto[server]\")"
fi
exit $rc
