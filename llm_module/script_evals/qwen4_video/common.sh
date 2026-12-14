# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# Qwen4 video eval tasks: shared by videomme.sh and vgi.sh (sourced, not run).
# They run against the release's own server (already up, the row's args); nothing is re-served here.
# Env contract (set by tt-inference-server's script-eval driver):
#   BASE_URL   OpenAI-compatible base, e.g. http://127.0.0.1:8000/v1     API_KEY  bearer token (may be empty)
#   MODEL      served model name                                          OUT_DIR  this task's output dir (exists)
#   CACHE_DIR  persistent dir: client venv + datasets, made once per host and reused when the checksums verify
#   LIMIT      empty = the full set; N = only N questions (smoke runs)     HF_TOKEN gated datasets (never printed)
# Exit codes of the entry scripts: 0 = ran, OUT_DIR/result.json written (tt-inference-server grades it);
# 1 = infrastructure failure (no result); 3 = NOT RUN, prerequisite missing (reason in OUT_DIR/not_run.txt).
# Ported from the agentic-models release CI (ci/video/common.sh at bb347492).
VIDEO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
VGIBENCH_COMMIT=c7b4dc35cbd740bff86bc591ac230894a54d569f   # Seldon-Foundation/VGIBench
_cleanup=()
_on_exit() { local c; for c in "${_cleanup[@]}"; do eval "$c" || true; done; }
trap _on_exit EXIT

# check the env contract; CACHE = CACHE_DIR/video_ci, OUT = OUT_DIR
video_env() {
  local v
  for v in BASE_URL MODEL OUT_DIR CACHE_DIR; do
    [[ -n "${!v:-}" ]] || { echo "video: $v is not set"; return 1; }
  done
  [[ -z "${LIMIT:-}" || "$LIMIT" =~ ^[0-9]+$ ]] || { echo "video: LIMIT must be empty or an integer, got '$LIMIT'"; return 1; }
  OUT=$OUT_DIR; mkdir -p "$OUT"
  CACHE=$CACHE_DIR/video_ci; mkdir -p "$CACHE"
  export API_KEY=${API_KEY:-}
  STARTED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
}

# a venv for the clients (vgibench at its pinned commit + pandas/pyarrow/hf hub/httpx/openai), made once per host
video_venv() {
  VENV=$CACHE/venv-${VGIBENCH_COMMIT:0:8}
  [[ -f "$VENV/.ok" ]] && return 0
  rm -rf "$VENV" "$CACHE/vgibench_src.tmp"
  local src=$CACHE/vgibench_src
  if [[ ! -d "$src/.git" ]] || [[ "$(git -C "$src" rev-parse HEAD 2>/dev/null)" != "$VGIBENCH_COMMIT" ]]; then
    rm -rf "$src"
    git clone -q https://github.com/Seldon-Foundation/VGIBench "$CACHE/vgibench_src.tmp" &&
      git -C "$CACHE/vgibench_src.tmp" checkout -q "$VGIBENCH_COMMIT" && mv "$CACHE/vgibench_src.tmp" "$src" || return 1
  fi
  python3 -m venv "$VENV" && "$VENV/bin/pip" install -q -e "$src" pandas pyarrow huggingface_hub httpx openai || return 1
  "$VENV/bin/pip" freeze > "$VENV/freeze.txt"; touch "$VENV/.ok"
}

# the server answers on BASE_URL (/v1/models; the release started it)
video_server_ok() {
  curl -fsS -o /dev/null ${API_KEY:+-H "Authorization: Bearer $API_KEY"} "${BASE_URL%/}/models"
}

# a static file server for DIR on the docker bridge gateway (the server container's view of this host), on a free
# port (fixed ports collide on shared hosts); stopped at exit, also on failure. Sets MIRROR_URL.
video_mirror() {
  local dir=$1 ip p pid
  command -v docker >/dev/null 2>&1 || return 3
  ip=$(docker network inspect bridge -f '{{(index .IPAM.Config 0).Gateway}}' 2>/dev/null) || ip=""
  ip=${ip:-172.17.0.1}
  p=$(python3 -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')
  python3 -m http.server "$p" --bind "$ip" -d "$dir" >"$OUT/mirror.log" 2>&1 &
  pid=$!
  _cleanup+=("kill $pid 2>/dev/null")
  for _ in $(seq 1 30); do curl -fsS -o /dev/null "http://$ip:$p/" && break; sleep 1; done
  curl -fsS -o /dev/null "http://$ip:$p/" || return 1
  MIRROR_URL="http://$ip:$p"
  echo "video: mirror $MIRROR_URL -> $dir"
}

# NOT RUN: a one-line reason (the driver reports it) and a short markdown note; exit 3
video_not_run() {
  local title=$1 why=$2
  mkdir -p "$OUT_DIR"
  printf '%s\n' "$why" > "$OUT_DIR/not_run.txt"
  printf '## %s\n\n**NOT RUN**: %s\n' "$title" "$why" > "$OUT_DIR/not_run.md"
  echo "video: $title: not run: $why"
  exit 3
}

# infrastructure failure: no result; exit 1
video_fail() {
  echo "video: $1: FAILED: $2"
  exit 1
}
