#!/bin/bash
# ./soak.sh SIZE COUNT: COUNT public requests at SIZE (1K/2K/4K) with large references (1600x1600, 2 MP, 4 MP in turn),
# stopping at the first failure. The cases that hung or ran out of memory before the fixes: run 4K 21 and 2K 30.
source "$(dirname "$0")/env.sh"
size=${1:?size}; count=${2:?count}
KEY=$(api_key)
D=$STATE/soak
mkdir -p "$D"
refs=(ref-1600.jpg ref-2mp.jpg ref-4mp.jpg)
out=$D/soak$size-results.txt
rm -f "$out"
say "SOAK$size started: $count public $size requests with large references"
for i in $(seq $count); do
  ref=${refs[$(( (i - 1) % 3 ))]}
  printf '{"prompt": "make <ref_image_0> look like an oil painting, variation %d", "size": "%s", "seed": %d, "images": ["data:image/jpeg;base64,%s"]}' \
    $i $size $i "$(base64 -w0 "$STATE/refs/$ref")" > "$D/req.json"
  r=$(curl -sS -X POST "$GEN" -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
    -d @"$D/req.json" -o "$D/out.jpg" -w '%{http_code} %{time_total}' --max-time 400)
  echo "$i $ref $r" >> "$out"
  [ "${r% *}" = 200 ] || { say "SOAK$size request $i ($ref) failed: $r"; exit 1; }
done
say "SOAK$size all $count passed (median $(awk '{print $4}' "$out" | sort -n | sed -n "$(( (count + 1) / 2 ))p") s)"
