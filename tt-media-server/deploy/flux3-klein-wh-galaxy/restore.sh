#!/bin/bash
# (Re)starts the endpoint cleanly: scale 0, reset all 32 chips, helm upgrade --install with values.yaml + the auth file,
# scale 1, wait until ready. Use this for every restart: a server restart without the chip reset hangs the Galaxy.
# Ready in ~16-18 min (first ever start: up to ~2 h, it converts the weights and compiles every warmup shape).
source "$(dirname "$0")/env.sh"
[ -f "$AUTH" ] || { say "RESTORE: $AUTH missing (see auth.example.yaml)"; exit 1; }
say "RESTORE started: scale 0, chip reset, helm upgrade, scale 1"
if kubectl get deploy -n $NS $DEPLOY > /dev/null 2>&1; then
  kubectl -n $NS scale deploy $DEPLOY --replicas=0
  kubectl -n $NS wait --for=delete pod -l app.kubernetes.io/instance=$RELEASE --timeout=600s
fi
sudo env PATH="$PATH" tt-smi -glx_reset_auto > "$STATE/reset.log" 2>&1 || { say "RESTORE chip reset failed, see $STATE/reset.log"; exit 1; }
helm upgrade --install $RELEASE "$REPO/charts/tt-inference-server" -n $NS --create-namespace \
  -f "$KIT/values.yaml" -f "$AUTH" > "$STATE/helm.log" 2>&1 || { say "RESTORE helm upgrade failed, see $STATE/helm.log"; exit 1; }
kubectl -n $NS scale deploy $DEPLOY --replicas=1
sleep 60
for _ in $(seq 240); do
  P=$(kubectl get pod -n $NS -l app.kubernetes.io/instance=$RELEASE -o name | head -1)
  kubectl get pod -n $NS --no-headers | grep -q ' 1/1 ' && { say "RESTORE ready"; exit 0; }
  if kubectl logs -n $NS "$P" -c inference-server 2>/dev/null | grep -qE 'Out of Memory|will not become ready|TT_FATAL'; then
    kubectl logs -n $NS "$P" -c inference-server > "$STATE/restore-fail-server.log" 2>&1
    say "RESTORE startup failed, see $STATE/restore-fail-server.log"; exit 1
  fi
  sleep 30
done
say "RESTORE not ready after 2 h"; exit 1
