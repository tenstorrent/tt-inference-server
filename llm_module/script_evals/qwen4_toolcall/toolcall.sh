#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC
#
# Qwen4 release tool-call test (script eval qwen4_toolcall): the OpenRouter tool-call harness (a toolcall_schema_fuzz
# smoke, the full fuzz and toolcall_formats, then the harness's gate) against the running server, through or_proxy.py,
# which stands in for OpenRouter's router (path mapping, OpenRouter-only routing fields dropped, Responses events
# patched to the fields OpenRouter's SDK requires).
#
# The harness is tt-shield's own 'openrouter-harness' test (tests/exabox/openrouter_harness: run.sh, gate.py,
# defaults.env, proxy.ts; the one tt-shield's exabox tests run for GLM / MiMo), called through its run.sh contract
# (TARGET, OUT, MODEL, OPENAI_API_KEY; verdict OUT/openrouter_harness.md). It is not part of this repository and is
# looked up in, first match wins:
#   OR_HARNESS_DIR
#   $TT_SHIELD_DIR/tests/exabox/openrouter_harness
#   $GITHUB_WORKSPACE/tests/exabox/openrouter_harness   (a tt-shield job: the workspace is the tt-shield checkout,
#                                                       tt-inference-server is checked out below it)
# and the task is NOT RUN (exit 3) when none has it.
#
# Env contract (ScriptEvalDriver): BASE_URL, API_KEY, MODEL, OUT_DIR (CACHE_DIR, LIMIT unused).
# Writes OUT_DIR/openrouter_harness.md (the gate's verdict table) and OUT_DIR/result.json; exit 0 when the harness ran.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${BASE_URL:?}" "${OUT_DIR:?}" "${MODEL:?}"
started=$(date -u +%Y-%m-%dT%H:%M:%SZ)
not_run() { echo "$1" > "$OUT_DIR/not_run.txt"; echo "toolcall: NOT RUN: $1"; exit 3; }

hdir=${OR_HARNESS_DIR:-}
[[ -z "$hdir" && -n "${TT_SHIELD_DIR:-}" ]] && hdir="$TT_SHIELD_DIR/tests/exabox/openrouter_harness"
if [[ -z "$hdir" && -n "${GITHUB_WORKSPACE:-}" && -f "$GITHUB_WORKSPACE/tests/exabox/openrouter_harness/run.sh" ]]; then
  hdir="$GITHUB_WORKSPACE/tests/exabox/openrouter_harness"
fi
[[ -n "$hdir" ]] || not_run "no OpenRouter harness: set OR_HARNESS_DIR or TT_SHIELD_DIR (or run in a tt-shield job)"
for f in run.sh gate.py defaults.env; do
  [[ -f "$hdir/$f" ]] || not_run "OpenRouter harness incomplete: $hdir/$f missing"
done
command -v curl >/dev/null || not_run "curl not found"

# the harness commit the Qwen4 parser / strict-mode gate used (its defaults.env says main); a full SHA
export OR_HARNESS_REF=${OR_HARNESS_REF:-0865a70f466b9e931d4bca51e31838608cfe4f1d}
# 1 epoch = smoke + 2668 fuzz + 135 formats (~1.2 h on 4 seats). The harness has no subset knob: LIMIT is ignored.
export OR_EPOCHS=${OR_EPOCHS:-1}
free_port() { python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
PROXY_PORT=${OR_ROUTER_PORT:-$(free_port)}
export OR_PROXY_PORT=${OR_PROXY_PORT:-$(free_port)}  # the harness's own rewrite proxy (fixed ports collide on hosts)
work=$(mktemp -d "${TMPDIR:-/tmp}/qwen4-toolcall.XXXXXX")
upstream=${BASE_URL%/}; upstream=${upstream%/v1}
UP_API_KEY="${API_KEY:-EMPTY}" UP_TIMEOUT=${UP_TIMEOUT:-1800} \
  python3 "$here/or_proxy.py" "$PROXY_PORT" "$upstream" "$OUT_DIR/or_proxy.jsonl" > "$OUT_DIR/or_proxy.out" 2>&1 &
pp=$!
trap 'kill $pp 2>/dev/null || true; rm -rf "$work"' EXIT
for _ in $(seq 1 30); do curl -fsS "http://127.0.0.1:$PROXY_PORT/v1/models" >/dev/null 2>&1 && break; sleep 1; done
curl -fsS "http://127.0.0.1:$PROXY_PORT/v1/models" >/dev/null || { echo "toolcall: or_proxy not answering"; exit 1; }

set -a; source "$hdir/defaults.env"; set +a
echo "toolcall: harness $hdir (ref $OR_HARNESS_REF, epochs $OR_EPOCHS)"
TARGET="http://127.0.0.1:$PROXY_PORT" OUT="$OUT_DIR" MODEL="$MODEL" OPENAI_API_KEY=EMPTY OR_WORK_DIR="$work/or" \
  bash "$hdir/run.sh"
hrc=$?
echo "toolcall: harness exit $hrc"
python3 "$here/summarize.py" --out "$OUT_DIR" --gate-rc "$hrc" --started "$started"  \
  || { echo "toolcall: no harness results to summarize"; exit 1; }
