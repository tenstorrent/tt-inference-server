#!/bin/bash
# Copies the built image from docker into RKE2's containerd (the chart pulls localhost/... with IfNotPresent). 3-5 min.
set -o pipefail
source "$(dirname "$0")/env.sh"
say "IMPORT started: $IMG"
if docker save "$IMG" | $CTR images import --digests - > "$STATE/import.log" 2>&1 && $CTR images ls -q | grep -qx "$IMG"; then
  say "IMPORT OK"
else
  say "IMPORT FAILED, see $STATE/import.log"; exit 1
fi
