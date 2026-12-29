# Sourced by every script here. Override any of these in the environment.
KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$KIT/../../.." && pwd)                                  # tt-inference-server checkout
STATE=${STATE:-$HOME/flux3-klein-deploy}                            # logs, STATUS.txt, test images and outputs
METAL=${METAL:-5f74cf91ba663cebfbfcbe3a50909067d0bd288c}            # tt-metal tvardhineni/flux3-klein-wh-endpoint
TAG=${TAG:-flux3-klein-wh-${METAL:0:7}}
IMG=localhost/tt-media-inference-server:$TAG
CACHE=${CACHE:-/opt/cache/flux-3-image-klein-galaxy-tt_transformers} # the chart's default hostPath for this model
URL=${URL:-https://tt-flux3-klein-wh.ngrok.app}
AUTH=${AUTH:-$HOME/.flux3-klein-auth.yaml}
NS=flux3-klein
RELEASE=flux3-klein
DEPLOY=flux3-klein-tt-inference-server
CTR="sudo /var/lib/rancher/rke2/bin/ctr -a /run/k3s/containerd/containerd.sock -n k8s.io"
GEN="$URL/v1/generations/black-forest-labs/flux-3-image-klein?wait=true"
mkdir -p "$STATE"
S=$STATE/STATUS.txt
say() { echo "$(date -u '+%F %T') UTC  $*" | tee -a "$S"; }
api_key() { sed -nE 's/.*apiKey:\s*"([^"]+)".*/\1/p' "$AUTH"; }
