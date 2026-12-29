#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# End-to-end benchmark: oha -> policy engine -> mock backend, on one host.
#
#   scripts/bench.sh                      # all scenarios, 8 engine cores
#   SCENARIOS="direct passthrough" scripts/bench.sh
#   ENGINE_CPUS=0-3 LOAD_CPUS=8-19 scripts/bench.sh
#   SUMMARY_MD=out.md RESULTS_JSON=out.json scripts/bench.sh   # also write a report
#
# The three processes are pinned to disjoint cores so they do not steal CPU
# from each other. What to read from the output:
#
#   rps          what this core allocation sustained (not a ceiling for bigger boxes)
#   cpu_us/req   CPU-microseconds the *engine process* burned per request, split into
#                user (our code + hyper + tokio) and sys (the kernel: syscalls and, on
#                loopback, the whole TCP receive path). rps_per_core ~= 1e6 / cpu_us.
#   p50/p99      client-observed latency, including the mock backend's own time;
#                compare with the `direct` row to see what the engine adds.
#   overhead_us  mean of the engine's own `policy_overhead_seconds` over the run: time to
#                the response head minus the upstream's time to first byte.
#
# Requires: oha (cargo install oha), taskset, python3.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OHA="${OHA:-oha}"
DURATION="${DURATION:-8s}"
CONNS="${CONNS:-256}"
ENGINE_CPUS="${ENGINE_CPUS:-0-7}"
MOCK_CPUS="${MOCK_CPUS:-8-15}"
LOAD_CPUS="${LOAD_CPUS:-16-27}"
SCENARIOS="${SCENARIOS:-direct passthrough passthrough_nolog universal_stages enhance_cached enhance_nocache enhance_slow_llm}"
MOCK_PORT=18000
ENGINE_PORT=18080
ADMIN_PORT=19901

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

ENGINE_THREADS="$(count_cpus "$ENGINE_CPUS")"
MOCK_THREADS="$(count_cpus "$MOCK_CPUS")"
WORK="$(mktemp -d)"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
ENGINE_BIN="$TARGET_DIR/release/policy-engine"
MOCK_BIN="$TARGET_DIR/release/examples/mock_backend"
BODY='{"prompt":"a cat on a skateboard","num_inference_steps":12,"seed":7}'
PIDS=()

cleanup() {
  for pid in "${PIDS[@]:-}"; do [ -n "$pid" ] && kill "$pid" 2>/dev/null || true; done
  rm -rf "$WORK"
}
trap cleanup EXIT

echo "building release binaries..." >&2
(cd "$ROOT" && cargo build --release --bin policy-engine --example mock_backend 2>&1 | tail -1) >&2

start_mock() { # $1 = llm delay ms
  taskset -c "$MOCK_CPUS" "$MOCK_BIN" --listen "127.0.0.1:$MOCK_PORT" --threads "$MOCK_THREADS" --llm-delay-ms "$1" >/dev/null 2>&1 &
  MOCK_PID=$!
  PIDS+=("$MOCK_PID")
  for _ in $(seq 50); do curl -sf "127.0.0.1:$MOCK_PORT/health" >/dev/null && return 0; sleep 0.1; done
  echo "mock backend did not start" >&2
  exit 1
}

stop_pid() { kill "$1" 2>/dev/null || true; wait "$1" 2>/dev/null || true; }

# $1 name, $2 access-log yaml, $3 policies yaml, $4 extra llm settings
write_config() {
  cat >"$WORK/$1.yml" <<EOF
version: 1
server:
  listen: 127.0.0.1:$ENGINE_PORT
  admin_listen: 127.0.0.1:$ADMIN_PORT
  worker_threads: $ENGINE_THREADS
logging:
  level: warn
  access_log: $2
upstreams:
  media: { url: "http://127.0.0.1:$MOCK_PORT" }
default_upstream: media
llms:
  enhancer:
    url: "http://127.0.0.1:$MOCK_PORT/v1/chat/completions"
    model: bench
    timeout: 5s
    $4
policies: $3
EOF
}

# $1 = extra `with:` settings
enhance_policy() {
  printf '\n  - name: video-enhance\n    match: { method: POST, path: /v1/videos/generations, content_type: json }\n    request:\n      - stage: prompt_enhancer\n        with: { llm: enhancer, style: video%s }' "$1"
}

UNIVERSAL_POLICY='
  - name: universal
    request:  [ { stage: request_headers,  with: { set: { x-tenant: bench } } } ]
    response: [ { stage: response_headers, with: { set: { x-served-by: engine } } } ]'

case_config() {
  case "$1" in
    passthrough)       write_config "$1" "{ enabled: true, sample: 1.0 }" "[]" "max_concurrency: 64" ;;
    passthrough_nolog) write_config "$1" "{ enabled: false }" "[]" "max_concurrency: 64" ;;
    universal_stages)  write_config "$1" "{ enabled: false }" "$UNIVERSAL_POLICY" "max_concurrency: 64" ;;
    # Same prompt every time: one LLM call, then cache hits.
    enhance_cached)    write_config "$1" "{ enabled: false }" "$(enhance_policy "")" "max_concurrency: 64" ;;
    # Cache off: every request makes a real LLM call (the worst case).
    enhance_nocache | enhance_slow_llm)
      write_config "$1" "{ enabled: false }" "$(enhance_policy ", cache: { enabled: false }")" "max_concurrency: 8192
    queue_timeout: 5s" ;;
    *) echo "unknown scenario $1" >&2; exit 1 ;;
  esac
}

cpu_ticks() { awk '{print $14, $15}' "/proc/$1/stat"; } # utime stime

# Sum and count of policy_overhead_seconds over all routes: "<sum> <count>".
overhead_totals() {
  curl -sf "127.0.0.1:$ADMIN_PORT/metrics" | awk '
    /^policy_overhead_seconds_sum/   { s += $NF }
    /^policy_overhead_seconds_count/ { c += $NF }
    END { printf "%.9f %d\n", s, c }'
}

run_oha() { # $1 = duration, $2 = connections, remaining = oha args
  local dur="$1" conns="$2"
  shift 2
  taskset -c "$LOAD_CPUS" "$OHA" -z "$dur" -c "$conns" --no-tui --output-format json "$@" 2>/dev/null
}

printf '\n%-20s %10s %9s %9s %8s %10s %9s %9s %8s %11s\n' scenario rps p50_ms p99_ms ok% cpu_us/req user_us sys_us cores overhead_us
printf '%s\n' "---------------------------------------------------------------------------------------------------------------"

# name json user_ticks_delta sys_ticks_delta overhead_sum_delta overhead_count_delta
report() {
  python3 - "$@" "$WORK/results.jsonl" <<'PY'
import json, sys
name, path, uticks, sticks, osum, ocount, out = sys.argv[1:8]
ticks = int(uticks) + int(sticks)
d = json.load(open(path))
total = sum(d["statusCodeDistribution"].values())
ok = sum(v for k, v in d["statusCodeDistribution"].items() if k.startswith("2"))
rps = d["summary"]["requestsPerSec"]
p50 = d["latencyPercentiles"]["p50"] * 1e3
p99 = d["latencyPercentiles"]["p99"] * 1e3
secs = d["summary"]["total"]
nan = float("nan")
per_req = lambda t: t / 100.0 / total * 1e6 if total and t else nan
cores = ticks / 100.0 / secs if secs and ticks else nan
overhead = float(osum) / int(ocount) * 1e6 if int(ocount) else nan
print(f"{name:<20} {rps:>10.0f} {p50:>9.2f} {p99:>9.2f} {100*ok/max(total,1):>7.1f}% {per_req(ticks):>10.1f} {per_req(int(uticks)):>9.1f} {per_req(int(sticks)):>9.1f} {cores:>8.2f} {overhead:>11.1f}")
row = dict(scenario=name, rps=rps, p50_ms=p50, p99_ms=p99, ok_pct=100 * ok / max(total, 1),
           cpu_us_per_req=per_req(ticks), overhead_us=overhead)
with open(out, "a") as f:
    f.write(json.dumps({k: (None if v != v else v) for k, v in row.items()}) + "\n")
PY
}

for scenario in $SCENARIOS; do
  llm_delay=0
  [ "$scenario" = enhance_slow_llm ] && llm_delay=200
  start_mock "$llm_delay"

  conns="$CONNS"
  [ "$scenario" = enhance_slow_llm ] && conns=2000
  oha_args=(-m POST -H 'content-type: application/json')
  oha_args+=(-d "$BODY")

  if [ "$scenario" = direct ]; then
    url="http://127.0.0.1:$MOCK_PORT/v1/videos/generations"
    run_oha 2s "$conns" "${oha_args[@]}" "$url" >/dev/null || true
    run_oha "$DURATION" "$conns" "${oha_args[@]}" "$url" >"$WORK/$scenario.json"
    report "$scenario" "$WORK/$scenario.json" 0 0 0 0
    stop_pid "$MOCK_PID"
    continue
  fi

  case_config "$scenario"
  taskset -c "$ENGINE_CPUS" "$ENGINE_BIN" run -c "$WORK/$scenario.yml" >/dev/null 2>"$WORK/$scenario.err" &
  ENGINE_PID=$!
  PIDS+=("$ENGINE_PID")
  for _ in $(seq 50); do curl -sf "127.0.0.1:$ADMIN_PORT/healthz" >/dev/null && break; sleep 0.1; done

  url="http://127.0.0.1:$ENGINE_PORT/v1/videos/generations"
  run_oha 2s "$conns" "${oha_args[@]}" "$url" >/dev/null || true
  read -r os0 oc0 < <(overhead_totals)
  read -r u0 s0 < <(cpu_ticks "$ENGINE_PID")
  run_oha "$DURATION" "$conns" "${oha_args[@]}" "$url" >"$WORK/$scenario.json"
  read -r u1 s1 < <(cpu_ticks "$ENGINE_PID")
  read -r os1 oc1 < <(overhead_totals)
  report "$scenario" "$WORK/$scenario.json" "$((u1 - u0))" "$((s1 - s0))" \
    "$(python3 -c "print($os1 - $os0)")" "$((oc1 - oc0))"

  stop_pid "$ENGINE_PID"
  stop_pid "$MOCK_PID"
done

SETUP="engine cores: $ENGINE_CPUS ($ENGINE_THREADS threads)   mock: $MOCK_CPUS   load generator: $LOAD_CPUS   connections: $CONNS   duration: $DURATION"
printf '\n%s\n' "$SETUP"

python3 - "$WORK/results.jsonl" "$SETUP" "${SUMMARY_MD:-}" "${RESULTS_JSON:-}" <<'PY'
import json, sys
src, setup, md_path, json_path = sys.argv[1:5]
rows = [json.loads(l) for l in open(src)]
direct = next((r for r in rows if r["scenario"] == "direct"), None)
for r in rows:
    r["added_p50_ms"] = r["p50_ms"] - direct["p50_ms"] if direct and r is not direct else None
if json_path:
    json.dump({"setup": setup, "results": rows}, open(json_path, "w"), indent=2)
if md_path:
    f = lambda v, d: "" if v is None else f"{v:,.{d}f}"
    lines = [
        "## Policy engine overhead",
        "",
        "| scenario | req/s | p50 ms | +p50 ms vs direct | p99 ms | ok % | engine CPU µs/req | engine overhead µs (mean) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['scenario']}` | {f(r['rps'], 0)} | {f(r['p50_ms'], 2)} | {f(r['added_p50_ms'], 2)} "
            f"| {f(r['p99_ms'], 2)} | {f(r['ok_pct'], 1)} | {f(r['cpu_us_per_req'], 1)} | {f(r['overhead_us'], 1)} |"
        )
    lines += [
        "",
        setup,
        "",
        "`engine overhead` is the engine's own `policy_overhead_seconds`: time to the response head "
        "minus the upstream's time to first byte. `+p50` is what the client sees on top of going "
        "to the backend directly. Shared runners are noisy: compare rows, not runs.",
        "",
    ]
    open(md_path, "a").write("\n".join(lines))
PY
