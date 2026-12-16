# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# ruff: noqa: E401, E701, E702, E741  (vendored compact client, kept as ported)
"""Download the VGIBench public downscaled set (proxy where it exists, else the sha256-checked original).
usage: vgi_fetch.py VGI_DIR   (reads VGI_DIR/data/{public.jsonl,videos.sha256}, writes VGI_DIR/videos/)
VGI_MIN_FREE_GB (default 20): stop downloading below this much free disk."""

import asyncio, hashlib, json, os, shutil, sys
from pathlib import Path
import httpx

D = Path(sys.argv[1])
out = D / "videos"
out.mkdir(exist_ok=True)
sha = dict(
    (l.split()[1], l.split()[0]) for l in open(D / "data/videos.sha256") if l.strip()
)
urls = sorted({json.loads(l)["video_url"] for l in open(D / "data/public.jsonl")})
MIN_FREE = float(os.environ.get("VGI_MIN_FREE_GB", "20")) * 1e9


async def one(c, u, s):
    name = u.rsplit("/", 1)[1]
    prox = name[:-4] + "_proxy_v2.mp4"
    async with s:
        for fn in (prox, name):
            dest = out / fn
            if dest.exists():
                return f"have {fn}"
            r = await c.head(
                f"https://cdn.seldon.global/{fn}", follow_redirects=True, timeout=60
            )
            if r.status_code != 200:
                continue
            if shutil.disk_usage(D).free < MIN_FREE:
                return f"STOP disk {fn}"
            h = hashlib.sha256()
            tmp = dest.with_suffix(".part")
            async with c.stream(
                "GET",
                f"https://cdn.seldon.global/{fn}",
                follow_redirects=True,
                timeout=900,
            ) as resp:
                resp.raise_for_status()
                with open(tmp, "wb") as f:
                    async for ch in resp.aiter_bytes(1 << 20):
                        f.write(ch)
                        h.update(ch)
            if fn in sha and sha[fn] != h.hexdigest():
                tmp.unlink()
                return f"SHA MISMATCH {fn}"
            tmp.replace(dest)
            return f"ok {fn}" + (" sha" if fn in sha else "")
        return f"MISSING {name}"


async def main():
    s = asyncio.Semaphore(6)
    async with httpx.AsyncClient() as c:
        res = await asyncio.gather(*(one(c, u, s) for u in urls))
    bad = [r for r in res if not r.startswith(("ok", "have"))]
    print(
        len(res),
        "videos;",
        sum(r.startswith("ok") for r in res),
        "downloaded;",
        len(bad),
        "problems",
    )
    print("\n".join(bad))
    return 1 if bad else 0


sys.exit(asyncio.run(main()))
