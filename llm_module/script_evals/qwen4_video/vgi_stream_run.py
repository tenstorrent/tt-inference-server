# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# ruff: noqa: E401, E701, E702, E741  (vendored compact client, kept as ported)
"""VGIBench public-split runner with streaming, for TTFT. Uses vgibench's own build_prompt / parse_answer /
ResultsFile (score with `vgibench score`), and the same request as vgibench.run.ask_openai: one user message
[video_url, text], temperature=0, no max_tokens, no system prompt. Differences: stream=True (+ include_usage),
per-record ttft_s / video_url in a side file <out>.extra.jsonl. Downscaled proxy used where present (HEAD).
usage: vgi_stream_run.py --data DIR/public.jsonl --base-url http://127.0.0.1:8000/v1 --video-base-url URL --out F.json [--limit N (evenly spaced)]"""

import argparse, asyncio, json, os, time
from datetime import datetime, timezone
from pathlib import Path
import httpx
from openai import AsyncOpenAI
from vgibench import HARNESS_VERSION
from vgibench.prompts import build_prompt, parse_answer
from vgibench.data import load_jsonl
from vgibench.run import rewrite_video_url, downscaled_video_url
from vgibench.results_schema import ResultsFile, RunMeta, RunRecord, dump_results

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--base-url", required=True)
ap.add_argument("--video-base-url", required=True)
ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
ap.add_argument("--conc", type=int, default=4)
ap.add_argument("--timeout", type=float, default=3600)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--original", action="store_true")
ap.add_argument(
    "--limit",
    type=int,
    default=0,
    help="0: all; else N records evenly spaced over public.jsonl (smoke runs: the file is grouped by question family)",
)
a = ap.parse_args()
recs = load_jsonl(a.data)
# evenly spaced, not the first N: public.jsonl is grouped by question family, and its first ids are all one hard family
if a.limit:
    recs = [
        recs[int((i + 0.5) * len(recs) / a.limit)]
        for i in range(min(a.limit, len(recs)))
    ]
man = json.loads((a.data.parent / "manifest.json").read_text())
res = ResultsFile(
    meta=RunMeta(
        model=a.model,
        endpoint=a.base_url,
        split="public",
        dataset_version=man["dataset_version"],
        dataset_revision="v1.0.1",
        harness_version=HARNESS_VERSION,
        run_id=a.out.stem,
        started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        temperature=0.0,
        video_set="original" if a.original else "downscaled",
    ),
    records=[],
)
extra = open(str(a.out) + ".extra.jsonl", "w")
lock = asyncio.Lock()


async def pick(h, url):
    u = rewrite_video_url(url, a.video_base_url)
    if not a.original:
        c = rewrite_video_url(downscaled_video_url(url), a.video_base_url)
        if (await h.head(c)).status_code == 200:
            u = c
    return u


async def one(cl, h, r, sem):
    vu = await pick(h, r["video_url"])
    prompt = build_prompt(r, open_ended=False)
    async with sem:
        t0 = time.monotonic()
        ttft = None
        txt = []
        nrc = 0
        usage = None
        err = None
        fin = None
        try:
            st = await cl.chat.completions.create(
                model=a.model,
                temperature=0,
                stream=True,
                stream_options={"include_usage": True},
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "video_url", "video_url": {"url": vu}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            )
            async for ch in st:
                if ch.usage:
                    usage = ch.usage
                if not ch.choices:
                    continue
                d = ch.choices[0].delta
                if ch.choices[0].finish_reason:
                    fin = ch.choices[0].finish_reason
                rc = (
                    getattr(d, "reasoning_content", None)
                    or getattr(d, "reasoning", None)
                    or (d.model_extra or {}).get("reasoning_content")
                )
                if (d.content or rc) and ttft is None:
                    ttft = time.monotonic() - t0
                if d.content:
                    txt.append(d.content)
                if rc:
                    nrc += 1
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:500]
        lat = round(time.monotonic() - t0, 2)
    if err:
        rec = RunRecord(
            question_id=r["question_id"], status="error", error=err, latency_s=lat
        )
    else:
        text = "".join(txt)
        rec = RunRecord(
            question_id=r["question_id"],
            status="done",
            raw_response=text,
            parsed_answer=parse_answer(text, len(r["answers"])),
            latency_s=lat,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
        )
    async with lock:
        res.records.append(rec)
        res.records.sort(key=lambda x: x.question_id)
        dump_results(res, a.out)
        extra.write(
            json.dumps(
                {
                    "question_id": r["question_id"],
                    "video_url": vu,
                    "ttft_s": ttft,
                    "latency_s": lat,
                    "error": err,
                    "reasoning_chunks": nrc,
                    "finish_reason": fin,
                    "output_tokens": usage.completion_tokens if usage else None,
                    "content_len": len("".join(txt)),
                }
            )
            + "\n"
        )
        extra.flush()
        print(
            f"[{len(res.records)}/{len(recs)}] q{r['question_id']} {'ERR ' + err[:80] if err else 'ok'} ttft={ttft and round(ttft, 2)} lat={lat}",
            flush=True,
        )


async def main():
    sem = asyncio.Semaphore(a.conc)
    cl = AsyncOpenAI(
        base_url=a.base_url,
        api_key=os.environ.get("API_KEY", "none"),
        timeout=a.timeout,
        max_retries=0,
    )
    async with httpx.AsyncClient(timeout=30) as h:
        t0 = time.time()
        await asyncio.gather(*(one(cl, h, r, sem) for r in recs))
    print(json.dumps({"n": len(recs), "wall_s": round(time.time() - t0, 1)}))


asyncio.run(main())
