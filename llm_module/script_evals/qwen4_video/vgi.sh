#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# Qwen4 eval task vgi_public: VGI-Bench public split, 439 questions over 315 videos (Seldon-Technologies/VGIBench
# dataset v1.0.1, harness Seldon-Foundation/VGIBench c7b4dc35), downscaled video set (the <id>_proxy_v2.mp4 proxy where
# it exists, else the original), conc 4, as workstream V2 ran it, against the release's own server.
# Videos: downloaded once per host into CACHE_DIR/video_ci/vgibench (~9 GiB), checked against
# vgi_public_v1.0.1_downscaled.sha256 every run, and served to the server container from a local mirror on the docker
# bridge gateway (free port; the client HEAD-checks the proxy first, so the mirror's 404s for videos without one are
# expected). LIMIT=N: the first N questions of public.jsonl (smoke runs; the full video set is still verified).
# Rule (graded by tt-inference-server from result.json): correct >= floor(n * ref * (1 - 0.10)), ref = TT's full-439
# baseline on the released row (provisional 0.433 = mean of 3 full-439 runs), plus the hard rules; REPORT-ONLY in RC2.2.
# Env contract and exit codes: common.sh.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$here/common.sh"
TITLE="VGI-Bench public 439 (video input, report-only)"
video_env || exit 1
command -v docker >/dev/null 2>&1 || video_not_run "$TITLE" "docker not available (the video mirror binds the docker bridge gateway)"
C=$CACHE/vgibench; D=$C/v1.0.1
PUB_SHA=19be14e6b87735f425a7d11e9e504b96382eafc2b84e23049ea02a2da35eff5b
setup() {
  video_venv || { echo "video: venv/vgibench install failed"; return 1; }
  mkdir -p "$D/data"
  if [[ "$(sha256sum "$D/data/public.jsonl" 2>/dev/null | cut -d' ' -f1)" != "$PUB_SHA" ]]; then
    "$VENV/bin/python" -I -c 'import sys; from huggingface_hub import hf_hub_download as h
for f in ("public.jsonl", "manifest.json", "videos.sha256"):
    h("Seldon-Technologies/VGIBench", f, repo_type="dataset", revision="v1.0.1", local_dir=sys.argv[1])' "$D/data" || return 1
    [[ "$(sha256sum "$D/data/public.jsonl" | cut -d' ' -f1)" == "$PUB_SHA" ]] || { echo "video: public.jsonl sha256 mismatch"; return 1; }
  fi
  (cd "$D/videos" 2>/dev/null && sha256sum -c --quiet -- "$here/vgi_public_v1.0.1_downscaled.sha256" >/dev/null 2>&1) && return 0
  echo "video: fetching VGI-Bench videos into $D/videos (once per host)"
  "$VENV/bin/python" -I "$here/vgi_fetch.py" "$D" | tail -20
  (cd "$D/videos" && sha256sum -c --quiet -- "$here/vgi_public_v1.0.1_downscaled.sha256") || { echo "video: checksum check failed"; return 1; }
}
t0=$(date +%s)
setup || video_fail "$TITLE" "dataset/videos could not be set up (see the log above)"
echo "video: VGI-Bench data verified (315 videos) in $(( $(date +%s) - t0 )) s"
video_server_ok || video_fail "$TITLE" "server not answering on $BASE_URL"
video_mirror "$D/videos"; mrc=$?
((mrc == 3)) && video_not_run "$TITLE" "docker not available for the video mirror"
((mrc == 0)) || video_fail "$TITLE" "video mirror did not start"
expected=${LIMIT:-439}; [[ "$expected" == 0 ]] && expected=439
t1=$(date +%s)
"$VENV/bin/python" -I "$here/vgi_stream_run.py" --data "$D/data/public.jsonl" --base-url "${BASE_URL%/}" --model "$MODEL" \
  --video-base-url "$MIRROR_URL" --conc 4 --limit "${LIMIT:-0}" --out "$OUT/vgi.json" > "$OUT/vgi_run.log" 2>&1
crc=$?; tail -3 "$OUT/vgi_run.log"
[[ -s "$OUT/vgi.json" ]] || video_fail "$TITLE" "client failed (rc $crc), no results"
(cd "$OUT" && "$VENV/bin/vgibench" score vgi.json --local-data "$D/data/public.jsonl") > "$OUT/vgi_score.txt" 2>&1 || true
"$VENV/bin/python" -I "$here/vgi_summ.py" "$OUT" "$D/data/public.jsonl" > "$OUT/vgi_summary.txt" 2>&1 || true
"$VENV/bin/python" -I "$here/video_report.py" vgi --out "$OUT" --data "$D/data/public.jsonl" --expected "$expected" \
  --wall $(( $(date +%s) - t1 )) --client-rc "$crc" --venv-freeze "$VENV/freeze.txt" --started-at "$STARTED_AT" \
  || video_fail "$TITLE" "report failed"
cat "$OUT/vgi_report.md"
exit 0
