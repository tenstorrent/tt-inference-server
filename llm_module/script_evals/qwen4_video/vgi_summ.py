# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# ruff: noqa: E401, E701, E702, E741  (vendored compact client, kept as ported)
# usage: vgi_summ.py OUT_DIR PUBLIC_JSONL  (the newest OUT_DIR/vgi*.json run): accuracy, errors, TTFT/latency/tokens
import json, sys, glob, statistics as st

O = sys.argv[1]
f = sorted(g for g in glob.glob(O + "/vgi*.json") if not g.endswith(".scores.json"))[-1]
d = json.load(open(f))
X = [json.loads(l) for l in open(f + ".extra.jsonl")]
D = {json.loads(l)["question_id"]: json.loads(l) for l in open(sys.argv[2])}


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


t = [x["ttft_s"] for x in X if x["ttft_s"]]
o = [x["output_tokens"] for x in X if x["output_tokens"]]
i = [r["input_tokens"] for r in d["records"] if r.get("input_tokens")]
lat = [x["latency_s"] for x in X]
print(
    f,
    "n",
    len(X),
    "acc",
    sum(
        r.get("parsed_answer") == D[r["question_id"]]["correct_answer"]
        for r in d["records"]
    )
    / len(D),
)
print(
    "errors",
    sum(1 for r in d["records"] if r["status"] == "error"),
    "unparsed",
    sum(
        1
        for r in d["records"]
        if r["status"] == "done" and r.get("parsed_answer") is None
    ),
    "empty",
    sum(1 for x in X if not x["error"] and x["content_len"] == 0),
    "truncated(len)",
    sum(1 for x in X if x.get("finish_reason") == "length"),
    "finish",
    {x.get("finish_reason") for x in X},
)
print(
    "TTFT p50 %.2f p90 %.2f max %.2f" % (q(t, 0.5), q(t, 0.9), max(t)),
    "latency p50 %.0f p90 %.0f max %.0f" % (q(lat, 0.5), q(lat, 0.9), max(lat)),
    "over600s",
    sum(l > 600 for l in lat),
)
print(
    "prompt mean %.0f max %d" % (st.mean(i), max(i)),
    "output mean %.0f p90 %d max %d" % (st.mean(o), q(o, 0.9), max(o)),
)
