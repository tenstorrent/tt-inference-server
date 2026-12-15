# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC
"""Qwen4 release preemption test (script eval qwen4_preempt); see preempt.sh for the contract.

usage: BASE_URL=http://HOST:PORT/v1 API_KEY=... python3 preempt_probe.py OUT_DIR

Grading data written to OUT_DIR/result.json (ScriptEvalDriver contract):
  n        = requests sent + 2 checks (preemption seen, /health 200 at the end)
  correct  = requests that returned 200 with no in-stream error and the full completion, plus checks that held
  counters = errors (request errors), http_5xx (HTTP or in-stream 5xx), empty (200 without tokens),
             truncated (users with fewer than DECODE tokens), engine_dead (/health not 200 at any sample after start),
             no_preemption (1 if vllm:num_preemptions never rose)
"""
import json
import os
import random
import re
import sys
import threading
import time

import requests

URL = os.environ["BASE_URL"].rstrip("/")
BASE = URL[:-3] if URL.endswith("/v1") else URL
KEY = os.environ.get("API_KEY") or ""
H = {"Authorization": "Bearer " + KEY} if KEY else {}
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
DEC = int(os.environ.get("PREEMPT_DECODE", 40000))
ROUNDS = int(os.environ.get("PREEMPT_ROUNDS", 2))
WAIT_S = float(os.environ.get("PREEMPT_WAIT_S", 900))
STARTED = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
fo = open(os.path.join(OUT, "preempt.jsonl"), "a")
LOCK = threading.Lock()


def rec(**k):
    k["t"] = time.strftime("%H:%M:%SZ", time.gmtime())
    with LOCK:
        fo.write(json.dumps(k) + "\n")
        fo.flush()
    print(json.dumps(k)[:300], flush=True)


def metrics_text():
    return requests.get(BASE + "/metrics", headers=H, timeout=15).text


def metric(text, name):
    vals = re.findall(rf"^{name}(?:{{[^}}]*}})? ([0-9.e+-]+)$", text, re.M)
    return sum(float(v) for v in vals) if vals else None


def metrics():
    try:
        m = metrics_text()
    except requests.RequestException as e:
        return {"err": type(e).__name__}
    p = metric(m, "vllm:num_preemptions_total")
    return {"preempt": p if p is not None else metric(m, "vllm:num_preemptions"),
            "running": metric(m, "vllm:num_requests_running"), "waiting": metric(m, "vllm:num_requests_waiting"),
            "kv": metric(m, "vllm:kv_cache_usage_perc")}


def health():
    try:
        return requests.get(BASE + "/health", headers=H, timeout=15).status_code
    except requests.RequestException as e:
        return type(e).__name__


def not_run(reason):
    open(os.path.join(OUT, "not_run.txt"), "w").write(reason + "\n")
    print("qwen4_preempt: NOT RUN:", reason)
    sys.exit(3)


models = requests.get(URL + "/models", headers=H, timeout=60).json()["data"][0]
MODEL = os.environ.get("MODEL") or models["id"]
try:
    mt = metrics_text()
except requests.RequestException as e:
    not_run(f"/metrics not reachable ({type(e).__name__})")
if metric(mt, "vllm:num_preemptions_total") is None and metric(mt, "vllm:num_preemptions") is None:
    not_run("/metrics has no vllm:num_preemptions counter")
# the device pool: vllm:cache_config_info's kv_cache_size_tokens label only. \b keeps vllm:kv_offload_config_info's
# cpu_kv_cache_size_tokens (the host tier, ~9.3M on RC2.3) out: matching it sized each user > max_model_len (all 400)
pool_m = re.search(r'^vllm:cache_config_info\{[^}]*\bkv_cache_size_tokens="(\d+)"', mt, re.M)
POOL = int(os.environ.get("PREEMPT_POOL") or (pool_m.group(1) if pool_m else 1546240))
MAXLEN = int(models.get("max_model_len") or 1048576)
PER = min(int(POOL * 0.239), MAXLEN - DEC - 4096)  # 4 x (PER + DEC) > POOL; 370K on the 4-seat or1m row (pool 1546240)
BIG = min(int(os.environ.get("PREEMPT_BIG", 1000000)), MAXLEN - 2048)

WORDS = ("harbor lantern granite tide ledger compass beacon gull rope anchor cedar storm north mast keel "
         "signal shoal pilot ember fathom drift quay weather slate brine cormorant").split()


def text(seed, nwords):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(nwords))


def ntokens(s):
    try:
        r = requests.post(BASE + "/tokenize", json={"model": MODEL, "prompt": s}, headers=H, timeout=600)
        return r.json().get("count") if r.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None


_c = ntokens(text(0, 20000))
RATIO = (_c / 20000) if _c else 1.33
rec(event="config", model=MODEL, pool=POOL, per_user=PER, decode=DEC, big=BIG, rounds=ROUNDS, tokens_per_word=round(RATIO, 3))


def prompt(seed, ntok, tail=""):
    return [{"role": "user", "content": f"[{seed}] " + text(seed, int(ntok / RATIO)) + tail + "\n\nContinue the log in the same words."}]


def stream(name, msgs, max_tokens, res):
    body = {"model": MODEL, "messages": msgs, "max_tokens": max_tokens, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time(); first = None; n = None; st = None; err = None; rid = None; tail = []; nchar = 0; s5 = False
    try:
        with requests.post(URL + "/chat/completions", json=body, headers=H, stream=True, timeout=(60, 3600)) as r:
            st = r.status_code
            if st != 200:
                err = r.text[:300]; s5 = st >= 500
            else:
                done = False
                for line in r.iter_lines():
                    if line.strip() == b"data: [DONE]":
                        done = True
                    if not line.startswith(b"data: {"):
                        continue
                    j = json.loads(line[6:])
                    rid = rid or j.get("id")
                    if j.get("error"):
                        err = json.dumps(j["error"])[:300]
                        s5 = s5 or str(j["error"].get("code", "")).startswith("5") or "InternalServerError" in err
                    for c in j.get("choices") or []:
                        d = c.get("delta") or {}
                        t = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                        if t:
                            if first is None:
                                first = time.time()
                            tail.append(t); nchar += len(t)
                            if len(tail) > 400:
                                tail[:] = ["".join(tail)[-600:]]
                    if j.get("usage"):
                        n = j["usage"].get("completion_tokens")
                        res.setdefault("prompt", j["usage"].get("prompt_tokens"))
                        res.setdefault("cached", (j["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"))
                if not done and not err:
                    err = "stream ended without [DONE]"
    except requests.RequestException as e:
        err = f"{type(e).__name__}: {e}"[:300]
    res.update(name=name, status=st, ttft_s=round(first - t0, 1) if first else None, e2e_s=round(time.time() - t0, 1),
               completion=n, err=err, http_5xx=s5, id=rid, chars=nchar, tail="".join(tail)[-300:])
    rec(event="request", **res)


HEALTH_BAD = []
stop = threading.Event()
P0 = metrics().get("preempt") or 0


def watch():
    while not stop.is_set():
        h = health(); m = metrics()
        if h != 200:
            HEALTH_BAD.append((time.strftime("%H:%M:%SZ", time.gmtime()), h))
        rec(event="metrics", health=h, **m)
        stop.wait(5)


threading.Thread(target=watch, daemon=True).start()
all_res = []
for rnd in range(1, ROUNDS + 1):
    rec(event="round_start", round=rnd)
    res = [dict(round=rnd, kind="user") for _ in range(4)]
    tail = "" if rnd == 1 else f" (round {rnd})"
    th = [threading.Thread(target=stream, args=(f"r{rnd}u{i}", prompt(100 + i, PER, tail), DEC, res[i])) for i in range(4)]
    for t in th:
        t.start(); time.sleep(2)
    t_wait = time.time()
    while time.time() - t_wait < WAIT_S:  # the big request arrives once the 4 users decode (or after WAIT_S)
        m = metrics()
        if m.get("running") == 4 and not m.get("waiting"):
            break
        time.sleep(5)
    big = dict(round=rnd, kind="big")
    tb = threading.Thread(target=stream, args=(f"r{rnd}big", prompt(900 + rnd, BIG), 64, big))
    tb.start()
    for t in th + [tb]:
        t.join()
    all_res += res + [big]
    rec(event="round_end", round=rnd, preempt_delta=(metrics().get("preempt") or 0) - P0, health=health())
    if health() != 200:
        break  # engine gone: later rounds cannot add information
stop.set(); time.sleep(1)
pdelta = (metrics().get("preempt") or 0) - P0
h_end = health()


def ok(r):
    if r.get("status") != 200 or r.get("err"):
        return False
    return (r.get("completion") or 0) >= (DEC if r["kind"] == "user" else 1)


counters = {
    "errors": sum(1 for r in all_res if r.get("status") != 200 or r.get("err")),
    "http_5xx": sum(1 for r in all_res if r.get("http_5xx")),
    "empty": sum(1 for r in all_res if r.get("status") == 200 and not r.get("err") and not r.get("completion")),
    "truncated": sum(1 for r in all_res if r["kind"] == "user" and r.get("status") == 200 and not r.get("err")
                     and 0 < (r.get("completion") or 0) < DEC),
    "engine_dead": int(bool(HEALTH_BAD) or h_end != 200),
    "no_preemption": int(pdelta <= 0),
}
n_expected = 5 * ROUNDS + 2
correct = sum(1 for r in all_res if ok(r)) + int(pdelta > 0) + int(h_end == 200)
lines = [f"| request | status | TTFT s | e2e s | completion | error |", "|---|---|---|---|---|---|"]
for r in all_res:
    lines.append(f"| {r['name']} | {r.get('status')} | {r.get('ttft_s')} | {r.get('e2e_s')} | {r.get('completion')} | {(r.get('err') or '')[:80]} |")
report = (f"preemptions during the test: {pdelta:g}; /health at the end: {h_end}; unhealthy samples: {len(HEALTH_BAD)}"
          f" (first {HEALTH_BAD[0] if HEALTH_BAD else '-'})\n\n" + "\n".join(lines))
result = {"n": n_expected, "correct": correct, "accuracy": correct / n_expected, **counters,
          "preempt_delta": pdelta, "health_after": h_end, "pool": POOL, "per_user": PER, "decode": DEC, "big": BIG,
          "rounds": ROUNDS, "started_at": STARTED, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "report_md": report, "details": [{k: r.get(k) for k in ("name", "status", "ttft_s", "e2e_s", "completion", "err", "id", "tail")} for r in all_res]}
json.dump(result, open(os.path.join(OUT, "result.json"), "w"), indent=1)
rec(event="summary", **{k: result[k] for k in ("n", "correct", "errors", "http_5xx", "empty", "truncated", "engine_dead", "no_preemption", "preempt_delta", "health_after")})
