#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# Qwen4 eval task videomme_short_card: Video-MME short, the 234 questions on the 78 short videos of chunks 01-05
# (lmms-lab/Video-MME @ ead1408f), model-card sampling (thinking, effort high, T 1, top_p .95, top_k 20, 32768 tokens),
# conc 4, video inline (data URL, so no mirror), as workstream V2 ran it, against the release's own server.
# Videos: downloaded once per host into CACHE_DIR/video_ci/videomme (the chunk zips are deleted after extraction),
# checked against videomme_short_chunks01-05.sha256 every run; data/ must hold exactly the listed videos
# (--present-only selects the questions by the videos on disk). The dataset is gated: HF_TOKEN is needed only when
# the cache does not verify. LIMIT=N: the first N of the client's seed-1234 shuffle (smoke runs).
# Rule (graded by tt-inference-server from result.json): PASS if correct >= floor(n * 0.855 * (1 - 0.05))
# (= 190 at n = 234; ref 0.855 = TT measured: RC2.1 gate 8c2f, 234 q card sampling, 12-13) and
# errors = empty = truncated = server 5xx = 0. Env contract and exit codes: common.sh.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$here/common.sh"
TITLE="Video-MME short 234, card mode (video input)"
REV=ead1408f75b618502df9a1d8e0950166bf0a2a0b
LIST=$here/videomme_short_chunks01-05.sha256
video_env || exit 1
C=$CACHE/videomme
cache_ok() {
  [[ -f "$C/videomme/test-00000-of-00001.parquet" ]] && (cd "$C/data" 2>/dev/null && sha256sum -c --quiet -- "$LIST" >/dev/null 2>&1)
}
t0=$(date +%s)
mkdir -p "$C/data"
have=0; cache_ok && have=1
((have)) || [[ -n "${HF_TOKEN:-}" ]] || video_not_run "$TITLE" "HF_TOKEN not set and no verified Video-MME cache under CACHE_DIR (gated dataset)"
video_venv || video_fail "$TITLE" "client venv install failed"
if ((!have)); then
  export HF_TOKEN
  echo "video: fetching Video-MME @ ${REV:0:8} short videos into $C (once per host)"
  "$VENV/bin/python" -I "$here/vmme_fetch.py" "$C" "$REV" "$LIST" 01 02 03 04 05 || video_fail "$TITLE" "download failed"
  (cd "$C/data" && sha256sum -c --quiet -- "$LIST") || video_fail "$TITLE" "checksum check failed"
fi
extra=$(comm -13 <(awk '{print $2}' "$LIST" | sort) <(ls "$C/data" | sort))
[[ -z "$extra" ]] || video_fail "$TITLE" "unlisted files in $C/data: $(echo $extra | head -c 200)"
echo "video: Video-MME data verified ($(wc -l < "$LIST") videos) in $(( $(date +%s) - t0 )) s"
video_server_ok || video_fail "$TITLE" "server not answering on $BASE_URL"
expected=${LIMIT:-234}; [[ "$expected" == 0 ]] && expected=234
t1=$(date +%s)
"$VENV/bin/python" -I "$here/videomme_eval.py" --url "$(b=${BASE_URL%/}; echo "${b%/v1}")" --model "$MODEL" \
  --root "$C" --durations short --present-only --n "${LIMIT:-0}" --conc 4 --card --stream --media data \
  --out "$OUT/vmme_short_card.jsonl" > "$OUT/vmme_run.log" 2>&1
crc=$?; tail -2 "$OUT/vmme_run.log"
[[ -s "$OUT/vmme_short_card.jsonl.summary.json" ]] || video_fail "$TITLE" "client failed (rc $crc), no summary"
"$VENV/bin/python" -I "$here/video_report.py" videomme --out "$OUT" --expected "$expected" --wall $(( $(date +%s) - t1 )) \
  --client-rc "$crc" --venv-freeze "$VENV/freeze.txt" --started-at "$STARTED_AT" || video_fail "$TITLE" "report failed"
cat "$OUT/videomme_report.md"
exit 0
