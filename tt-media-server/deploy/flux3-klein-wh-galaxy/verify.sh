#!/bin/bash
# The customer's curl through the public URL: 1K/2K/4K x (no reference, local reference as a data URI, https URL
# reference), twice = 18 requests. Each must return HTTP 200 and a JPEG. Needs make-refs.sh once.
source "$(dirname "$0")/env.sh"
KEY=$(api_key)
D=$STATE/verify
mkdir -p "$D"
URL_REF=https://raw.githubusercontent.com/ultralytics/assets/main/im/bus.jpg
B64=$(base64 -w0 "$STATE/refs/ref-1600.jpg") || { say "VERIFY: run make-refs.sh first"; exit 1; }
fail=0

go() { # round size ref
  case $3 in
    none)  printf '{"prompt": "a red fox standing in fresh snow at sunrise, photorealistic", "size": "%s", "seed": 1}' $2 ;;
    local) printf '{"prompt": "turn <ref_image_0> into a watercolor painting", "size": "%s", "seed": 1, "images": ["data:image/jpeg;base64,%s"]}' $2 "$B64" ;;
    url)   printf '{"prompt": "make <ref_image_0> a night scene with neon lights", "size": "%s", "seed": 1, "images": ["%s"]}' $2 $URL_REF ;;
  esac > "$D/req.json"
  out=$D/$1-$2-$3.jpg
  r=$(curl -sS -X POST "$GEN" -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
    -d @"$D/req.json" -o "$out" -w '%{http_code} %{time_total}' --max-time 600)
  kind=$(file -b "$out" | cut -d, -f1)
  say "VERIFY $1 $2 ref=$3: HTTP ${r% *}, ${r#* } s, $kind"
  [ "${r% *}" = 200 ] && [ "$kind" = "JPEG image data" ] || fail=1
}

say "VERIFY started against $URL"
for round in 1 2; do for size in 1K 2K 4K; do for ref in none local url; do go $round $size $ref; done; done; done
[ $fail = 0 ] && say "VERIFY all 18 passed" || { say "VERIFY had failures"; exit 1; }
