#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# End-to-end benchmark on one host:
#
#   oha -> sender -> Redpanda -> processor -> mock inference server      ("portal")
#   oha -> mock inference server                                         ("direct")
#
# The difference between the two is what the portal costs.
#
#   BROKERS=127.0.0.1:9092 scripts/bench.sh
#   BROKERS=... DELAY_MS=50 CONNS=512 scripts/bench.sh
#   BROKERS=... SCENARIOS=portal SENDERS=2 PROCESSORS=2 scripts/bench.sh
#   BROKERS=... BODY_BYTES=1048576 RESPONSE_BYTES=1048576 CONNS=32 scripts/bench.sh   # image-sized
#
# The processes are pinned to disjoint cores so they do not steal CPU from each
# other (the broker is NOT started here: point BROKERS at a running Redpanda and
# give it cores of its own, ideally with BROKER_PID set so its CPU is reported).
# What to read from the output:
#
#   rps          what this core allocation sustained (not a ceiling for bigger boxes)
#   p50/p99      client-observed latency, the mock's own time included; the difference
#                against the `direct` row is the portal's added latency
#   overhead_ms  the portal's own measurement (from the sender's metrics): request
#                duration minus the time the inference server spent on it
#   cpu_us/req   CPU-microseconds per request burned by each process (user+sys)
#
# Requires: oha (cargo install oha), taskset, python3, curl.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${BROKERS:?set BROKERS to a running Redpanda/Kafka, e.g. 127.0.0.1:9092}"
OHA="${OHA:-oha}"
DURATION="${DURATION:-10s}"
WARMUP="${WARMUP:-3s}"
CONNS="${CONNS:-256}"
DELAY_MS="${DELAY_MS:-0}"
BODY_BYTES="${BODY_BYTES:-64}"
RESPONSE_BYTES="${RESPONSE_BYTES:-256}"
LINGER="${LINGER:-0ms}"
# Raw librdkafka properties for every client, as a YAML flow map, e.g.
# KAFKA_EXTRA='{ "fetch.max.bytes": "8388608" }'
KAFKA_EXTRA="${KAFKA_EXTRA:-{\}}"
# Redpanda's default segment size is 128 MiB; the topics below are created with this one.
SEGMENT_BYTES="${SEGMENT_BYTES:-134217728}"
PARTITIONS="${PARTITIONS:-16}"
SENDERS="${SENDERS:-1}"
PROCESSORS="${PROCESSORS:-1}"
SCENARIOS="${SCENARIOS:-direct portal}"
SENDER_CPUS="${SENDER_CPUS:-8-15}"
PROCESSOR_CPUS="${PROCESSOR_CPUS:-16-23}"
MOCK_CPUS="${MOCK_CPUS:-24-27}"
LOAD_CPUS="${LOAD_CPUS:-28-31}"
BROKER_PID="${BROKER_PID:-}"
MOCK_PORT=18000
SENDER_PORT=18090
SENDER_ADMIN_PORT=19902
PROCESSOR_ADMIN_PORT=19903
RUN_ID="$(date +%s)"

count_cpus() { # "0-7,16" -> 9
  python3 - "$1" <<'PY'
import sys
n = 0
for part in sys.argv[1].split(","):
    if "-" in part:
        a, b = part.split("-")
        n += int(b) - int(a) + 1
    else:
        n += 1
print(n)
PY
}

SENDER_THREADS="$(count_cpus "$SENDER_CPUS")"
PROCESSOR_THREADS="$(count_cpus "$PROCESSOR_CPUS")"
MOCK_THREADS="$(count_cpus "$MOCK_CPUS")"
WORK="$(mktemp -d)"
PORTAL_BIN="$ROOT/target/release/request-portal"
MOCK_BIN="$ROOT/target/release/examples/mock_inference"
BODY_FILE="$WORK/body.json"
python3 -c "
import sys
sys.stdout.write('{\"prompt\":\"' + 'x' * max(0, $BODY_BYTES - 14) + '\"}')" >"$BODY_FILE"
PIDS=()

cleanup() {
  for pid in "${PIDS[@]:-}"; do [ -n "$pid" ] && kill "$pid" 2>/dev/null || true; done
  rm -rf "$WORK"
}
trap cleanup EXIT

echo "building release binaries..." >&2
(cd "$ROOT" && cargo build --release --bin request-portal --example mock_inference 2>&1 | tail -1) >&2

wait_http() { # $1 = url
  for _ in $(seq 100); do curl -sf "$1" >/dev/null && return 0; sleep 0.1; done
  echo "$1 did not come up" >&2
  exit 1
}

stop_pid() { kill "$1" 2>/dev/null || true; wait "$1" 2>/dev/null || true; }

start_mock() {
  taskset -c "$MOCK_CPUS" "$MOCK_BIN" --listen "127.0.0.1:$MOCK_PORT" --threads "$MOCK_THREADS" \
    --delay-ms "$DELAY_MS" --response-bytes "$RESPONSE_BYTES" >/dev/null 2>&1 &
  MOCK_PID=$!
  PIDS+=("$MOCK_PID")
  wait_http "http://127.0.0.1:$MOCK_PORT/health"
}

# Topics are named per run so a backlog from an earlier, interrupted run cannot
# leak into this one; retention (10m) cleans them up.
write_config() {
  local max_msg=$(( BODY_BYTES > RESPONSE_BYTES ? BODY_BYTES : RESPONSE_BYTES ))
  max_msg=$(( max_msg * 2 + 1048576 ))
  cat >"$WORK/portal.yml" <<EOF
version: 1
kafka:
  brokers: "$BROKERS"
  producer: { linger: $LINGER }
  extra: $KAFKA_EXTRA
topics:
  bench-$RUN_ID:
    partitions: $PARTITIONS
    retention: 10m
    max_message_bytes: $max_msg
    config: { "segment.bytes": "$SEGMENT_BYTES" }
    upstream: mock
    concurrency: 4096
    request_timeout: 60s
completions:
  topic: bench-$RUN_ID.completions
  partitions: 32
  retention: 10m
  max_message_bytes: $max_msg
  config: { "segment.bytes": "$SEGMENT_BYTES" }
routes:
  - { name: bench, topic: bench-$RUN_ID }
upstreams:
  mock: { url: "http://127.0.0.1:$MOCK_PORT", max_idle_per_host: ${POOL:-1024} }
sender:
  listen: "127.0.0.1:$SENDER_PORT"
  admin_listen: "\${SENDER_ADMIN:-127.0.0.1:$SENDER_ADMIN_PORT}"
  reuse_port: true
  worker_threads: $SENDER_THREADS
  max_inflight_requests: 0
  request_timeout: 60s
processor:
  admin_listen: "\${PROCESSOR_ADMIN:-127.0.0.1:$PROCESSOR_ADMIN_PORT}"
  worker_threads: $PROCESSOR_THREADS
logging: { level: warn }
EOF
}

cpu_ticks() { awk '{print $14 + $15, $14, $15}' "/proc/$1/stat"; } # total user sys

# Means from the sender's and processors' histograms (sum/count pairs).
metrics_snapshot() {
  python3 - "$SENDERS" "$SENDER_ADMIN_PORT" "$PROCESSORS" "$PROCESSOR_ADMIN_PORT" <<'PY'
import sys, urllib.request
senders, sbase, procs, pbase = (int(x) for x in sys.argv[1:5])
want = {
    'portal_sender_overhead_seconds': 0, 'portal_sender_queue_seconds': 1,
    'portal_sender_completion_lag_seconds': 2, 'portal_processor_completion_seconds': 3,
}
sums, counts = [0.0] * 4, [0.0] * 4
def scrape(port):
    text = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5).read().decode()
    for line in text.splitlines():
        for name, i in want.items():
            if line.startswith(name + '_sum') and ('route="bench"' in line or 'topic="' in line or '{' not in line):
                sums[i] += float(line.split()[-1])
            elif line.startswith(name + '_count') and ('route="bench"' in line or 'topic="' in line or '{' not in line):
                counts[i] += float(line.split()[-1])
for i in range(senders):
    scrape(sbase + i)
for i in range(procs):
    scrape(pbase + i)
print(*[v for pair in zip(sums, counts) for v in pair])
PY
}

run_oha() { # $1 = duration, $2 = url
  taskset -c "$LOAD_CPUS" "$OHA" -z "$1" -c "$CONNS" --no-tui --output-format json \
    -m POST -H 'content-type: application/json' -D "$BODY_FILE" "$2" 2>/dev/null
}

report() { # name json sender_ticks proc_ticks broker_ticks then 4 (sum,count) pairs as deltas
  python3 - "$@" <<'PY'
import json, sys
name, path = sys.argv[1], sys.argv[2]
sender_t, proc_t, broker_t = (float(x) for x in sys.argv[3:6])
m = [float(x) for x in sys.argv[6:14]]
d = json.load(open(path))
total = sum(d["statusCodeDistribution"].values())
ok = sum(v for k, v in d["statusCodeDistribution"].items() if k.startswith("2"))
rps = d["summary"]["requestsPerSec"]
p50 = d["latencyPercentiles"]["p50"] * 1e3
p99 = d["latencyPercentiles"]["p99"] * 1e3
p999 = d["latencyPercentiles"].get("p99.9", float("nan")) * 1e3
nan = float("nan")
us = lambda t: t / 100.0 / total * 1e6 if total and t else nan
mean_ms = lambda s, n: s / n * 1e3 if n else nan
over, queue, lag, ack = (mean_ms(m[i], m[i + 1]) for i in (0, 2, 4, 6))
print(f"{name:<8} {rps:>9.0f} {p50:>8.2f} {p99:>8.2f} {p999:>8.2f} {100*ok/max(total,1):>6.1f}% "
      f"{over:>11.2f} {queue:>8.2f} {lag:>7.2f} {ack:>7.2f} {us(sender_t):>10.1f} {us(proc_t):>10.1f} {us(broker_t):>10.1f}")
PY
}

printf '\n%-8s %9s %8s %8s %8s %7s %11s %8s %7s %7s %10s %10s %10s\n' \
  scenario rps p50_ms p99_ms p99.9_ms ok% overhead_ms queue_ms lag_ms ack_ms sender_us processor_us broker_us
printf '%s\n' "------------------------------------------------------------------------------------------------------------------------------"

for scenario in $SCENARIOS; do
  start_mock

  if [ "$scenario" = direct ]; then
    url="http://127.0.0.1:$MOCK_PORT/v1/images/generations"
    run_oha "$WARMUP" "$url" >/dev/null || true
    run_oha "$DURATION" "$url" >"$WORK/$scenario.json"
    report "$scenario" "$WORK/$scenario.json" 0 0 0 0 0 0 0 0 0 0 0
    stop_pid "$MOCK_PID"
    continue
  fi

  write_config
  "$PORTAL_BIN" topics create -c "$WORK/portal.yml" >/dev/null
  PROCESSOR_PIDS=()
  SENDER_PIDS=()
  for i in $(seq 0 $((PROCESSORS - 1))); do
    PROCESSOR_ADMIN="127.0.0.1:$((PROCESSOR_ADMIN_PORT + i))" taskset -c "$PROCESSOR_CPUS" "$PORTAL_BIN" processor -c "$WORK/portal.yml" \
      >/dev/null 2>"$WORK/processor-$i.err" &
    PROCESSOR_PIDS+=("$!")
    PIDS+=("$!")
  done
  for i in $(seq 0 $((SENDERS - 1))); do
    SENDER_ADMIN="127.0.0.1:$((SENDER_ADMIN_PORT + i))" taskset -c "$SENDER_CPUS" "$PORTAL_BIN" sender -c "$WORK/portal.yml" \
      >/dev/null 2>"$WORK/sender-$i.err" &
    SENDER_PIDS+=("$!")
    PIDS+=("$!")
    wait_http "http://127.0.0.1:$((SENDER_ADMIN_PORT + i))/readyz" || { cat "$WORK/sender-$i.err" >&2; exit 1; }
  done
  # The processors join their consumer group (the broker delays the first
  # rebalance by a few seconds): wait until a request makes it all the way through.
  url="http://127.0.0.1:$SENDER_PORT/v1/images/generations"
  for _ in $(seq 60); do
    code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' -X POST -H 'content-type: application/json' -d '{}' "$url" || true)
    [ "$code" = 200 ] && break
    sleep 1
  done
  [ "$code" = 200 ] || { echo "the portal never became ready" >&2; tail -5 "$WORK"/*.err >&2; exit 1; }

  run_oha "$WARMUP" "$url" >/dev/null || true
  sum_ticks() { local t=0 u s; for pid in "$@"; do read -r u _ _ < <(cpu_ticks "$pid"); t=$((t + u)); done; echo "$t"; }
  s0=$(sum_ticks "${SENDER_PIDS[@]}"); p0=$(sum_ticks "${PROCESSOR_PIDS[@]}")
  b0=0; [ -n "$BROKER_PID" ] && b0=$(sum_ticks "$BROKER_PID")
  m0=$(metrics_snapshot)
  run_oha "$DURATION" "$url" >"$WORK/$scenario.json"
  s1=$(sum_ticks "${SENDER_PIDS[@]}"); p1=$(sum_ticks "${PROCESSOR_PIDS[@]}")
  b1=0; [ -n "$BROKER_PID" ] && b1=$(sum_ticks "$BROKER_PID")
  m1=$(metrics_snapshot)
  report "$scenario" "$WORK/$scenario.json" "$((s1 - s0))" "$((p1 - p0))" "$((b1 - b0))" \
    $(python3 -c "import sys; a=[float(x) for x in '$m1'.split()]; b=[float(x) for x in '$m0'.split()]; print(*[x - y for x, y in zip(a, b)])")

  for pid in "${SENDER_PIDS[@]}" "${PROCESSOR_PIDS[@]}"; do stop_pid "$pid"; done
  stop_pid "$MOCK_PID"
done

printf '\nsenders: %s x %s cores   processors: %s x %s cores   mock: %s cores (delay %s ms, response %s B)   load: %s cores\n' \
  "$SENDERS" "$SENDER_CPUS" "$PROCESSORS" "$PROCESSOR_CPUS" "$MOCK_CPUS" "$DELAY_MS" "$RESPONSE_BYTES" "$LOAD_CPUS"
printf 'connections: %s   duration: %s   request body: %s B   partitions: %s   linger: %s   broker: %s\n' \
  "$CONNS" "$DURATION" "$BODY_BYTES" "$PARTITIONS" "$LINGER" "$BROKERS"
