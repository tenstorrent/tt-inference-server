# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent AI ULC
"""Qwen4 release preemption test (script eval qwen4_preempt); see preempt.sh for the contract.

usage: BASE_URL=http://HOST:PORT/v1 API_KEY=... python3 preempt_probe.py OUT_DIR

Grading data written to OUT_DIR/result.json (ScriptEvalDriver contract):
  n        = requests sent + 2 checks (preemption seen, /health 200 at the end)
  correct  = requests that returned 200 with no in-stream error and the full completion, plus checks that held
  counters = errors (request errors), http_5xx (HTTP or in-stream 5xx), empty (200 without tokens),
             truncated (users with fewer than DECODE tokens), engine_dead (/health not 200 at any sample after start),
             no_preemption (1 if vllm:num_preemptions never rose),
             design_error (requests the server rejected with a 4xx other than 429 = the task sized something wrong),
             throttled (429s: with 5 requests on a 4-seat row the overload gate must not fire, so this is a server finding)
Every prompt is sized with the server's /tokenize on the exact chat messages (same chat_template_kwargs as the
request) and checked before any load is sent: user prompt + DECODE and big prompt + 64 stay >= 1024 tokens under
max_model_len, 4 user prompts fit the pool (all 4 admitted) and 4 x (prompt + DECODE) overflows it (decode growth
must force a preemption). If a check cannot hold, or a 4xx comes back, the task exits 3 (NOT RUN) with the reason.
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
if not pool_m and not os.environ.get("PREEMPT_POOL"):
    not_run("device pool unknown: no kv_cache_size_tokens label on vllm:cache_config_info (set PREEMPT_POOL)")
POOL = int(os.environ.get("PREEMPT_POOL") or pool_m.group(1))
MAXLEN = int(models.get("max_model_len") or 1048576)
MARGIN = 4096
PER = min(int(POOL * 0.239), MAXLEN - DEC - MARGIN)  # 4 x PER < POOL < 4 x (PER + DEC); 370K on the or1m row (pool 1546240)
BIG = min(int(os.environ.get("PREEMPT_BIG", 1000000)), MAXLEN - 64 - MARGIN)
CTK = {"enable_thinking": False}

WORDS = ("harbor lantern granite tide ledger compass beacon gull rope anchor cedar storm north mast keel "
         "signal shoal pilot ember fathom drift quay weather slate brine cormorant").split()


def text(seed, nwords):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(nwords))


def ntok_msgs(msgs):
    """Exact prompt tokens of a chat request (chat template + generation prompt), from the server's /tokenize."""
    try:
        r = requests.post(BASE + "/tokenize", json={"model": MODEL, "messages": msgs, "add_generation_prompt": True,
                                                   "chat_template_kwargs": CTK}, headers=H, timeout=900)
        return r.json().get("count") if r.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None


def prompt_words(seed, nwords, tail=""):
    return [{"role": "user", "content": f"[{seed}] " + text(seed, nwords) + tail + "\n\nContinue the log in the same words."}]


_c = ntok_msgs(prompt_words(0, 20000))
if not _c:
    not_run("/tokenize (chat messages) not available: prompts cannot be sized exactly")
RATIO = _c / 20000


def prompt(seed, target, tail=""):
    """Messages whose exact token count is in (0.99 x target, target]; returns (messages, tokens)."""
    nw = int(target / RATIO); best = None
    for _ in range(6):
        msgs = prompt_words(seed, nw, tail); c = ntok_msgs(msgs)
        if c is None:
            not_run("/tokenize failed while sizing a prompt")
        if c <= target:
            best = (msgs, c)
            if c >= 0.99 * target:
                break
        nw = max(1, int(nw * target / c * (0.998 if c > target else 0.999)))
    if best is None:
        not_run(f"could not size a prompt under {target} tokens")
    return best


PROMPTS = {}
for rnd in range(1, ROUNDS + 1):
    tail = "" if rnd == 1 else f" (round {rnd})"
    for i in range(4):
        PROMPTS[(rnd, i)] = prompt(100 + i, PER, tail)
    PROMPTS[(rnd, "big")] = prompt(900 + rnd, BIG)
users = [c for k, (m, c) in PROMPTS.items() if k[1] != "big"]
bigs = [c for k, (m, c) in PROMPTS.items() if k[1] == "big"]
design = []
if max(users) + DEC > MAXLEN - MARGIN or max(bigs) + 64 > MAXLEN - MARGIN:
    design.append(f"prompt + max_tokens over max_model_len {MAXLEN} - {MARGIN}")
if 4 * max(users) > 0.98 * POOL:
    design.append(f"4 user prompts ({4 * max(users)}) do not fit 98 % of the pool ({POOL}): users would queue, no preemption")
if 4 * (min(users) + DEC) < 1.05 * POOL:
    design.append(f"4 x (prompt + decode) = {4 * (min(users) + DEC)} does not overflow the pool ({POOL}) by 5 %: no preemption forced")
rec(event="config", model=MODEL, pool=POOL, max_model_len=MAXLEN, per_user=PER, decode=DEC, big=BIG, rounds=ROUNDS,
    tokens_per_word=round(RATIO, 4), user_prompt_tokens=sorted(set(users)), big_prompt_tokens=bigs, design_problems=design)
if design:
    not_run("task design does not hold on this server: " + "; ".join(design))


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
    th = [threading.Thread(target=stream, args=(f"r{rnd}u{i}", PROMPTS[(rnd, i)][0], DEC, res[i])) for i in range(4)]
    for t in th:
        t.start(); time.sleep(2)
    t_wait = time.time()
    while time.time() - t_wait < WAIT_S:  # the big request arrives once the 4 users decode (or after WAIT_S)
        m = metrics()
        if m.get("running") == 4 and not m.get("waiting"):
            break
        time.sleep(5)
    big = dict(round=rnd, kind="big")
    tb = threading.Thread(target=stream, args=(f"r{rnd}big", PROMPTS[(rnd, "big")][0], 64, big))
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


is4xx = lambda r: isinstance(r.get("status"), int) and 400 <= r["status"] < 500 and r["status"] != 429
counters = {
    "errors": sum(1 for r in all_res if (r.get("status") != 200 or r.get("err")) and not is4xx(r) and r.get("status") != 429),
    "design_error": sum(1 for r in all_res if is4xx(r)),
    "throttled": sum(1 for r in all_res if r.get("status") == 429),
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
rec(event="summary", **{k: result[k] for k in ("n", "correct", "errors", "design_error", "throttled", "http_5xx", "empty", "truncated", "engine_dead", "no_preemption", "preempt_delta", "health_after")})
if counters["design_error"]:
    not_run(f"task design error: {counters['design_error']} request(s) rejected with 4xx (first: "
            + next((r.get("err") or "")[:200] for r in all_res if is4xx(r)) + "); result.json kept for inspection")
