#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# Starts two policy engines and the demo page. Stop everything with Ctrl-C.
#   live      engine with the real PUP.
#   pup-down  engine whose PUP address is dead, for the fallback and 503 cases.
set -euo pipefail

: "${MEDIA_SERVER_URL:?set MEDIA_SERVER_URL, e.g. http://127.0.0.1:8000}"
: "${PUP_URL:?set PUP_URL, e.g. http://pup-host:8100/v1/flux3/upsample}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="$HERE/../.."
BIN="${POLICY_ENGINE_BIN:-$ENGINE_DIR/target/debug/policy-engine}"
LIVE_PORT="${LIVE_PORT:-8080}"
DOWN_PORT="${DOWN_PORT:-8081}"
export PORT="${PORT:-8700}"

[ -x "$BIN" ] || { echo "no binary at $BIN; run 'cargo build' in $ENGINE_DIR" >&2; exit 1; }
cd "$ENGINE_DIR"

trap 'kill $(jobs -p) 2>/dev/null || true' EXIT INT TERM

export MEDIA_SERVER_URL
PUP_URL="$PUP_URL" POLICY_ENGINE_LISTEN="127.0.0.1:$LIVE_PORT" POLICY_ENGINE_ADMIN_LISTEN="127.0.0.1:$((LIVE_PORT + 1000))" \
  "$BIN" run -c config/policy-engine.yml &
# Port 9 (discard) refuses connections, so the PUP call fails at once.
PUP_URL="http://127.0.0.1:9/v1/flux3/upsample" POLICY_ENGINE_LISTEN="127.0.0.1:$DOWN_PORT" POLICY_ENGINE_ADMIN_LISTEN="127.0.0.1:$((DOWN_PORT + 1000))" \
  "$BIN" run -c config/policy-engine.yml &
sleep 2

ENGINES="live=http://127.0.0.1:$LIVE_PORT,pup-down=http://127.0.0.1:$DOWN_PORT" \
ENGINE_LABELS="live=Engine with real PUP (:$LIVE_PORT),pup-down=Engine with PUP down (:$DOWN_PORT)" \
  python3 "$HERE/server.py" &
# Waiting (not running python in the foreground) lets the trap fire on SIGTERM.
wait $!
