# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""Video-MME (no subtitles) against an OpenAI-compatible server started with QWEN4_VISION=1 QWEN4_VIDEO=1 (workstream V2;
the Qwen4 release task runs the short set, all 234 questions of chunks 01-05, card sampling: see videomme.sh).

Data layout (lmms-lab/Video-MME on HF): ROOT/videomme/test-*.parquet (columns video_id, duration, domain, sub_category,
videoID, question_id, task_type, question, options ["A. ...", ...], answer "A".."D") and ROOT/data/<videoID>.mp4.
--make-fixture DIR writes a small synthetic set in the same layout (clips with known answers) to test the client and a
served video path without the dataset.

Prompt as lmms-eval videomme (no subtitles): video first, then "Select the best answer to the following multiple-choice
question based on the video. Respond with only the letter (A, B, C, or D) of the correct option.", the question, the
options one per line, and "The best answer is:" (--prompt direct). --prompt cot_c asks for reasoning and a final
"Answer: X" line (C's MMMU-Pro style; used with --card). Parsing as lmms-eval extract_characters_regex (strip answer
prefixes, first A-D letter); with cot_c the last "Answer: X" line wins. Unparsed counts as wrong and is reported.

Videos are served to the model over a local HTTP server (--media http, default; 127.0.0.1, the files are not copied)
or inline as data: URLs (--media data; large). Frame sampling is the server's (vLLM default fps 2, total pixel budget =
the checkpoint's video size limit); --mm-kwargs passes per-request mm_processor_kwargs (e.g. '{"fps": 1}').

  python videomme_eval.py --root DATASETS/Video-MME --durations short,medium --n 120 --card \
      --out results/videomme120.jsonl
"""

import argparse
import base64
import concurrent.futures as cf
import functools
import glob
import http.server
import json
import os
import random
import re
import threading
import time
import urllib.parse
import urllib.request

PRE = ("Select the best answer to the following multiple-choice question based on the video. "
       "Respond with only the letter (A, B, C, or D) of the correct option.")  # fmt: skip
POST = {
    "direct": "The best answer is:",
    "cot_c": "Think step by step, then give the final answer on the last line as 'Answer: X' where X is the option's letter.",
}
ANSWER_LINE_RE = re.compile(r"Answer:\s*\**\s*\(?([A-D])\b")
PREFIXES = ["The best answer is", "The correct answer is", "The answer is", "The answer", "The best option is",
            "The correct option is", "Best answer:", "Best option:", "Answer:", "Option:"]  # fmt: skip


def extract_letter(s):
    """lmms-eval videomme extract_characters_regex: strip answer prefixes; long answers without a letter -> None"""
    s = s.strip()
    for p in PREFIXES:
        s = s.replace(p, "")
    if len(s.split()) > 10 and not re.search("[ABCD]", s):
        return None
    m = re.search(r"[ABCD]", s)
    return m[0] if m else None


def load(root, durations):
    import pandas as pd

    fs = sorted(glob.glob(os.path.join(root, "videomme", "*.parquet")))
    assert fs, f"no parquet under {root}/videomme"
    df = pd.concat([pd.read_parquet(f) for f in fs])
    rows = [
        r for r in df.to_dict("records") if not durations or r["duration"] in durations
    ]
    rows.sort(key=lambda r: r["question_id"])
    for r in rows:
        r["options"] = list(r["options"])
    return rows


def build(r, prompt, media):
    text = "\n".join([PRE, r["question"], *r["options"], POST[prompt]])
    return [media(r["videoID"]), {"type": "text", "text": text}]


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def media_server(d, host="127.0.0.1"):
    """serve DIR (ephemeral port) from a daemon thread; returns the base URL. host other than 127.0.0.1 (a container
    server, e.g. the docker bridge 172.17.0.1): bind 0.0.0.0 and put host in the URLs"""
    srv = http.server.ThreadingHTTPServer(("127.0.0.1" if host == "127.0.0.1" else "0.0.0.0", 0),
                                          functools.partial(_Quiet, directory=d))  # fmt: skip
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://{host}:{srv.server_address[1]}"


def ask(url, model, content, a):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": a.max_tokens,
            "temperature": a.temperature}  # fmt: skip
    if a.top_p is not None:
        body["top_p"] = a.top_p
    if a.top_k is not None:
        body["top_k"] = a.top_k
    if a.thinking:
        if a.effort:
            body["chat_template_kwargs"] = {"reasoning_effort": a.effort}
    else:
        body["chat_template_kwargs"] = {
            "enable_thinking": False,
            "reasoning_effort": "off",
        }
    if a.mm_kwargs:
        body["mm_processor_kwargs"] = json.loads(a.mm_kwargs)
    if a.media_io_kwargs:  # loader side (frame sampling), e.g. '{"video": {"fps": 1}}'
        body["media_io_kwargs"] = json.loads(a.media_io_kwargs)
    if a.stream:
        body["stream"], body["stream_options"] = True, {"include_usage": True}
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {
            "Content-Type": "application/json",
            **(
                {"Authorization": "Bearer " + os.environ["API_KEY"]}
                if os.environ.get("API_KEY")
                else {}
            ),
        },
    )
    t0 = time.time()
    if not a.stream:
        with urllib.request.urlopen(req, timeout=a.timeout) as f:
            r = json.load(f)
        usage = dict(
            r.get("usage") or {}, finish_reason=r["choices"][0].get("finish_reason")
        )
        return r["choices"][0]["message"].get("content") or "", usage, time.time() - t0
    text, usage, ttft, fin = (
        [],
        {},
        None,
        None,
    )  # SSE: TTFT = first chunk with content or reasoning
    with urllib.request.urlopen(req, timeout=a.timeout) as f:
        for line in f:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get(
                "error"
            ):  # vLLM reports errors after the 200 header as a stream event
                raise RuntimeError(f"stream error: {json.dumps(ev['error'])[:300]}")
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                dl = ch.get("delta") or {}
                piece = dl.get("content") or ""
                if ttft is None and (
                    piece or dl.get("reasoning_content") or dl.get("reasoning")
                ):
                    ttft = time.time() - t0
                text.append(piece)
                fin = ch.get("finish_reason") or fin
    usage = dict(usage, finish_reason=fin, ttft_s=ttft)
    return "".join(text), usage, time.time() - t0


# ------------------------------------------------------------------------------------------------- synthetic fixture
def make_fixture(d):
    """6 clips x 1-2 questions with known answers, Video-MME layout (short: 20-60 s)"""
    import cv2
    import numpy as np
    import pandas as pd

    os.makedirs(os.path.join(d, "data"), exist_ok=True)
    os.makedirs(os.path.join(d, "videomme"), exist_ok=True)

    def write(name, frames, fps=2):
        h, w = frames[0].shape[:2]
        p = os.path.join(d, "data", name + ".mp4")
        vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for fr in frames:
            vw.write(fr[..., ::-1].copy())
        vw.release()

    COL = {
        "red": (220, 30, 30),
        "green": (30, 180, 30),
        "blue": (30, 30, 220),
        "yellow": (230, 220, 20),
    }
    rows, qn = [], 0

    def q(vid, question, opts, ans, task):
        nonlocal qn
        qn += 1
        rows.append(dict(video_id=f"{qn:03d}", duration="short", domain="Synthetic", sub_category="fixture",
                         url="", videoID=vid, question_id=f"{vid}-{qn}", task_type=task, question=question,
                         options=[f"{chr(65 + i)}. {o}" for i, o in enumerate(opts)], answer=ans))  # fmt: skip

    rng = random.Random(7)
    for k in range(4):  # color sequences
        seq = rng.sample(list(COL), 3)
        frames = [
            np.full((240, 320, 3), COL[c], np.uint8) for c in seq for _ in range(12)
        ]
        write(f"col{k}", frames)
        others = [c for c in COL if c not in seq]
        opts = [seq[0], seq[-1], others[0], seq[1]]
        q(
            f"col{k}",
            "What is the background color at the start of the video?",
            opts,
            "A",
            "Temporal Perception",
        )
        q(
            f"col{k}",
            "What is the background color at the end of the video?",
            opts,
            "B",
            "Temporal Perception",
        )
    for k, word in enumerate(["PELICAN", "HARBOR"]):  # needle word
        frames = []
        for i in range(120):
            fr = np.full((240, 320, 3), 90, np.uint8)
            if 70 <= i < 80:
                cv2.putText(
                    fr, word, (20, 135), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 0), 4
                )
            frames.append(fr)
        write(f"word{k}", frames)
        opts = ["PELICAN", "HARBOR", "CANYON", "ORCHID"]
        q(
            f"word{k}",
            "Which word appears briefly in the video?",
            opts,
            "AB"[k],
            "OCR Problems",
        )
    pd.DataFrame(rows).to_parquet(os.path.join(d, "videomme", "test-fixture.parquet"))
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root", default=os.environ.get("QWEN4_VIS_HOME", "") + "/datasets/Video-MME"
    )
    ap.add_argument(
        "--make-fixture",
        default=None,
        help="write a synthetic set in the Video-MME layout to DIR and exit",
    )
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None)
    ap.add_argument(
        "--durations",
        default="short,medium",
        help="comma list of short/medium/long; empty: all",
    )
    ap.add_argument(
        "--n",
        type=int,
        default=120,
        help="0: all; else the first n of a seed-1234 shuffle",
    )
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--prompt", default="direct", choices=sorted(POST))
    ap.add_argument(
        "--card",
        action="store_true",
        help="T 1, top_p .95, top_k 20, thinking, effort high, cot_c, 32768",
    )
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--effort", default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument(
        "--mm-kwargs", default=None, help="per-request mm_processor_kwargs JSON"
    )
    ap.add_argument(
        "--media-io-kwargs",
        default=None,
        help="per-request media_io_kwargs JSON (frame sampling)",
    )
    ap.add_argument("--media", default="http", choices=["http", "data"])
    ap.add_argument(
        "--media-host",
        default="127.0.0.1",
        help="host in media URLs (container server: 172.17.0.1)",
    )
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument(
        "--present-only",
        action="store_true",
        help="skip questions whose video file is missing",
    )
    ap.add_argument(
        "--stream",
        action="store_true",
        help="stream: records time to first token (ttft_s in usage)",
    )
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.make_fixture:
        print("fixture questions:", make_fixture(a.make_fixture))
        return
    assert a.out, "--out"
    if a.card:
        a.thinking, a.effort, a.temperature, a.top_p, a.top_k = (
            True,
            a.effort or "high",
            1.0,
            0.95,
            20,
        )
        a.prompt, a.max_tokens = "cot_c", max(a.max_tokens, 32768)
    durs = [x for x in a.durations.split(",") if x]
    rows = load(a.root, durs)
    vdir = os.path.join(a.root, "data")
    if a.present_only:  # only questions whose video is on disk (partial chunk download)
        n0 = len(rows)
        rows = [
            r for r in rows if os.path.exists(os.path.join(vdir, r["videoID"] + ".mp4"))
        ]
        print(f"present videos: {len(rows)} of {n0} questions", flush=True)
    if a.n:
        random.Random(1234).shuffle(rows)
        rows = rows[: a.n]
    if a.media == "http":
        base = media_server(vdir, a.media_host)

        def media(v):
            return {
                "type": "video_url",
                "video_url": {"url": f"{base}/{urllib.parse.quote(v)}.mp4"},
            }
    else:

        def media(v):
            b = open(os.path.join(vdir, v + ".mp4"), "rb").read()
            return {
                "type": "video_url",
                "video_url": {
                    "url": "data:video/mp4;base64," + base64.b64encode(b).decode()
                },
            }

    model = (
        a.model
        or json.load(urllib.request.urlopen(a.url + "/v1/models"))["data"][0]["id"]
    )

    def one(r):
        try:
            resp, usage, dt = ask(a.url, model, build(r, a.prompt, media), a)
            err = None
        except Exception as e:  # noqa: BLE001  (recorded per question, counted wrong)
            resp, usage, dt, err = "", {}, 0.0, repr(e)
            if hasattr(e, "code"):
                err = f"HTTP {e.code}: {e.read().decode()[:300]}"
        pred = None
        if a.prompt.startswith("cot"):
            m = ANSWER_LINE_RE.findall(resp)
            pred = m[-1] if m else None
        if pred is None:
            pred = extract_letter(resp)
        return dict(id=r["question_id"], video=r["videoID"], duration=r["duration"], task=r["task_type"],
                    answer=r["answer"], pred=pred, correct=pred == r["answer"], unparsed=pred is None,
                    response=resp, usage=usage, s=dt, err=err)  # fmt: skip

    t0, recs = time.time(), []
    with cf.ThreadPoolExecutor(a.conc) as ex, open(a.out, "w") as f:
        for rec in ex.map(one, rows):
            recs.append(rec)
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
            print(f"{rec['id']}: {'OK ' if rec['correct'] else 'BAD'} {rec['answer']!r} <- {rec['response'][-60:]!r}"
                  f" {rec['s']:.1f}s {rec['err'] or ''}", flush=True)  # fmt: skip
    n = len(recs)
    summ = dict(n=n, acc=sum(r["correct"] for r in recs) / max(n, 1), unparsed=sum(r["unparsed"] for r in recs),
                errors=sum(r["err"] is not None for r in recs), wall_s=time.time() - t0, model=model,
                durations=durs, prompt=a.prompt, thinking=a.thinking, effort=a.effort, temperature=a.temperature,
                top_p=a.top_p, top_k=a.top_k, max_tokens=a.max_tokens, mm_kwargs=a.mm_kwargs, media_io_kwargs=a.media_io_kwargs, conc=a.conc,
                truncated=sum((r["usage"] or {}).get("finish_reason") == "length" for r in recs),
                prompt_tokens_mean=sum((r["usage"] or {}).get("prompt_tokens", 0) for r in recs) / max(n, 1),
                empty=sum(not r["response"].strip() and r["err"] is None for r in recs))  # fmt: skip
    tt = sorted(
        r["usage"]["ttft_s"]
        for r in recs
        if (r["usage"] or {}).get("ttft_s") is not None
    )
    if tt:
        summ["ttft_s"] = dict(
            n=len(tt),
            p50=tt[len(tt) // 2],
            p90=tt[int(len(tt) * 0.9)],
            max=tt[-1],
            mean=sum(tt) / len(tt),
        )
    for key in ("duration", "task"):
        g = {}
        for r in recs:
            g.setdefault(r[key], []).append(r["correct"])
        summ["by_" + key] = {k: [sum(v), len(v)] for k, v in sorted(g.items())}
    json.dump(summ, open(a.out + ".summary.json", "w"), indent=1)
    print(
        json.dumps(
            {k: v for k, v in summ.items() if not k.startswith("by_")}, default=str
        )
    )


if __name__ == "__main__":
    main()
