#!/bin/bash
# Downloads the FLUX.3 klein weights (gated: the Hugging Face account must have accepted the license) into the cache
# hostPath the chart mounts. Put a read token in ~/.hf-flux3-token (chmod 600); it is deleted after the download.
set -uo pipefail
source "$(dirname "$0")/env.sh"
T=$HOME/.hf-flux3-token
REPO_ID=black-forest-labs/flux-3-image-klein
[ -s "$T" ] || { say "WEIGHTS: put a Hugging Face read token in $T first"; exit 1; }
[ -x "$STATE/hf-venv/bin/python" ] || { python3 -m venv "$STATE/hf-venv" && "$STATE/hf-venv/bin/pip" -q install huggingface_hub; } \
  || { say "WEIGHTS FAILED: could not install huggingface_hub"; exit 1; }
sudo install -d -o 1000 -g 1000 -m 2775 "$CACHE" "$CACHE/huggingface" || { say "WEIGHTS FAILED: could not create $CACHE"; exit 1; }
say "WEIGHTS downloading $REPO_ID into $CACHE/huggingface"
# Same exclusions as tt-metal's weights_flux3_klein.py (the diffusers transformer is converted from the BFL checkpoint).
if HF_HOME=$CACHE/huggingface HF_TOKEN="$(tr -d '[:space:]' < "$T")" "$STATE/hf-venv/bin/python" - "$REPO_ID" <<'EOF' > "$STATE/weights.log" 2>&1
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], ignore_patterns=["transformer/*", "variants/*", "assets/*", "*.jpg"]))
EOF
then
  rm -f "$T"
  say "WEIGHTS OK: $(du -shL "$CACHE/huggingface" | cut -f1), token file deleted"
else
  say "WEIGHTS FAILED, see $STATE/weights.log"; exit 1
fi
