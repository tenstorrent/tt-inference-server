#!/usr/bin/env python3
"""Local demo of the live_stream handler. Python 3 standard library plus ffmpeg.

    cargo build            # once, in policy-engine/
    python3 examples/live-stream-demo/demo.py
    open http://127.0.0.1:8090

Against a real media server (e.g. MiniMax-H3 on a Galaxy), one --media per renderer:
    python3 examples/live-stream-demo/demo.py --media http://127.0.0.1:8000

Real:  the policy engine (target/debug/policy-engine) with the live_stream handler.
Mock:  two renderers (/v1/videos/generations... on :18200 and :18201, ffmpeg clips with
       the prompt drawn on them, ~17 s per clip like the real model), an image model
       (:18202, FLUX.3 klein shaped, ~2 s per picture) and the planner LLM
       (:8091, builds a beat from the character and the chat).

Continuity between clips (the page's mode switch restarts the engine with another one):
    chain     a clip starts from the last frame of the previous one (one renderer at a time)
    anchor    scout clips supply the frames two clips meet on (both renderers on one stream)
    keyframe  an image model makes the frames (--keyframes; real: --image-media URL)
The page on :8090 also proxies /v1/streams to the engine, so the browser has no CORS issue.
"""

import http.client
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # policy-engine/
ENGINE_BIN = os.environ.get(
    "ENGINE_BIN", os.path.join(ROOT, "target/debug/policy-engine")
)
UI_PORT, LLM_PORT, ENGINE_PORT, ADMIN_PORT = 8090, 8091, 8080, 9901
# Clips the page downloads are re-encoded to this bitrate when it is set: a
# renderer's clip is about 7 Mbit/s, more than a browser behind a slow link can
# fetch in real time.
SLIM = {"mbps": 0.0, "ffmpeg": "ffmpeg"}
CLIP_URL = re.compile(r"/v1/streams/[^/]+/clips/\d+\.mp4")
CLIPS_URL = re.compile(r"/v1/streams/[^/]+/clips")
# Re-encoded clips by path. Encoding starts when a clip shows up in the list,
# so the player finds it ready when it asks.
SLIM_CACHE = {}
SLIM_LOCK = threading.Lock()


def engine_get(path):
    conn = http.client.HTTPConnection("127.0.0.1", ENGINE_PORT, timeout=60)
    conn.request("GET", path)
    r = conn.getresponse()
    return r.status, r.read()


def slim_clip(path):
    """Re-encoded bytes of the clip at `path`, computed once."""
    with SLIM_LOCK:
        slot = SLIM_CACHE.get(path)
        mine = slot is None
        if mine:
            slot = SLIM_CACHE[path] = {"done": threading.Event(), "data": None}
            while len(SLIM_CACHE) > 24:
                SLIM_CACHE.pop(next(iter(SLIM_CACHE)))
    if mine:
        try:
            status, data = engine_get(path)
            slot["data"] = slim(data) if status == 200 else None
        except Exception:
            slot["data"] = None
        slot["done"].set()
        if slot["data"] is None:
            with SLIM_LOCK:
                SLIM_CACHE.pop(path, None)
    else:
        slot["done"].wait(120)
    return slot["data"]


def slim(data):
    # The ffmpeg wrapper on the cluster only sees TMPDIR.
    d = tempfile.mkdtemp(prefix="slim-", dir=os.environ.get("TMPDIR"))
    try:
        src, dst = os.path.join(d, "in.mp4"), os.path.join(d, "out.mp4")
        with open(src, "wb") as f:
            f.write(data)
        m = SLIM["mbps"]
        r = subprocess.run(
            [
                SLIM["ffmpeg"],
                "-y",
                "-loglevel",
                "error",
                "-i",
                src,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-b:v",
                f"{m}M",
                "-maxrate",
                f"{m}M",
                "-bufsize",
                f"{2 * m}M",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "64k",
                "-movflags",
                "+faststart",
                dst,
            ],
            capture_output=True,
            timeout=60,
        )
        if r.returncode != 0:
            return data
        with open(dst, "rb") as f:
            return f.read()
    except Exception:
        return data
    finally:
        shutil.rmtree(d, ignore_errors=True)


RENDER_PORTS = [18200, 18201]
KLEIN_PORT = 18202
KLEIN_PATH = "/v1/generations/black-forest-labs/flux-3-image-klein"
CLIP_SECONDS = 10
# Mock render time in seconds.
RENDER_SECONDS = float(os.environ.get("RENDER_SECONDS", "17"))

# Switches the page flips at run time.
MOCK = {
    "real": False,
    "llm_down": False,
    "fail_renderer": None,
    "render_seconds": RENDER_SECONDS,
    "image_down": False,
    "image_seconds": 2.0,
}
# What the page can switch to; filled in by main().
MODES = {"current": "independent", "available": []}
ENGINE = {"proc": None, "args": None, "urls": None, "image_url": None, "lock": None}
WORK = tempfile.mkdtemp(prefix="live-stream-demo-")
# Use OS-backed randomness for jitter.
RNG = random.SystemRandom()


def wrap(text, width=44, lines=6):
    words, out, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            out.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    out.append(cur)
    return "\n".join(out[:lines])


# ---------------------------------------------------------------- mock renderer
def json_line(obj):
    """JSON bytes on one line (json.dumps escapes CR and LF in strings)."""
    # Keep JSON round trips lossless without emitting HTML delimiters.
    return (
        json.dumps(obj)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .encode()
    )


class Renderer(BaseHTTPRequestHandler):
    media_type = "video/mp4"
    jobs = None  # per server class, set below
    port = 0

    def log_message(self, *a):
        pass

    def reply(self, code, body):
        is_media = isinstance(body, bytes)
        data = body if is_media else json_line(body)
        self.send_response(code)
        ctype = self.media_type if is_media else "application/json"
        self.send_header("content-type", ctype)
        self.send_header("x-content-type-options", "nosniff")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        n = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path.endswith("/cancel"):
            jid = self.path.split("/")[-2]
            if jid in self.jobs:
                job = self.jobs[jid]
                job["status"] = "cancelled"
                return self.reply(200, {"id": job["id"], "status": "cancelled"})
            return self.reply(404, {"detail": "not found"})
        jid = "job-" + uuid.uuid4().hex[:8]
        job = {
            "id": jid,
            "status": "queued",
            "prompt": body.get("prompt", ""),
            "file": None,
        }
        self.jobs[jid] = job
        threading.Thread(target=self.render, args=(job,), daemon=True).start()
        self.reply(202, {"id": jid, "status": "queued"})

    def render(self, job):
        job["status"] = "in_progress"
        time.sleep(max(0.0, MOCK["render_seconds"] * RNG.uniform(0.9, 1.1)))
        if job["status"] == "cancelled":
            return
        if MOCK["fail_renderer"] == self.port:
            job["status"] = "failed"
            return
        txt = os.path.join(WORK, job["id"] + ".txt")
        out = os.path.join(WORK, job["id"] + ".mp4")
        with open(txt, "w") as f:
            f.write(
                f"MOCK renderer :{self.port}  {job['id']}\n\n" + wrap(job["prompt"])
            )
        hue = RNG.randint(0, 359)
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=640x360:rate=15:duration={CLIP_SECONDS}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={RNG.choice([220, 330, 440])}:duration={CLIP_SECONDS}",
            "-vf",
            f"hue=h={hue},drawbox=x=0:y=0:w=640:h=170:color=black@0.7:t=fill,"
            f"drawtext=textfile={txt}:fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:"
            f"fontsize=17:fontcolor=white:x=12:y=10",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            "-movflags",
            "+faststart",
            out,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print("ffmpeg failed:", r.stderr[-300:], flush=True)
            job["status"] = "failed"
            return
        job["file"] = out
        job["status"] = "completed"

    def do_GET(self):
        parts = self.path.split("?")[0].rstrip("/").split("/")
        if parts[-2:] == ["videos", "jobs"]:
            return self.reply(
                200,
                [{"id": j["id"], "status": j["status"]} for j in self.jobs.values()],
            )
        jid = parts[-2] if parts[-1] == "download" else parts[-1]
        job = self.jobs.get(jid)
        if not job:
            return self.reply(404, {"detail": "Video job not found"})
        if parts[-1] == "download":
            if job["status"] != "completed":
                return self.reply(409, {"detail": "not completed"})
            with open(job["file"], "rb") as f:
                return self.reply(200, f.read())
        self.reply(200, {"id": job["id"], "status": job["status"]})


def make_renderer(port):
    cls = type(f"R{port}", (Renderer,), {"jobs": {}, "port": port})
    srv = ThreadingHTTPServer(("127.0.0.1", port), cls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()


class Klein(BaseHTTPRequestHandler):
    """Mock image model with the FLUX.3 klein routes: a job, its status, its picture."""

    jobs = {}
    count = 0

    def log_message(self, *a):
        pass

    media_type = "image/jpeg"

    def reply(self, code, body):
        is_media = isinstance(body, bytes)
        data = body if is_media else json_line(body)
        self.send_response(code)
        ctype = self.media_type if is_media else "application/json"
        self.send_header("content-type", ctype)
        self.send_header("x-content-type-options", "nosniff")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        n = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if MOCK["image_down"]:
            return self.reply(503, {"detail": "image model is down (simulated)"})
        Klein.count += 1
        jid = "img-" + uuid.uuid4().hex[:8]
        refs = len(body.get("images") or [])
        job = {
            "id": jid,
            "status": "queued",
            "prompt": body.get("prompt", ""),
            "n": Klein.count - 1,
            "refs": refs,
            "file": None,
        }
        self.jobs[jid] = job
        threading.Thread(target=self.render, args=(job,), daemon=True).start()
        self.reply(202, {"id": jid, "status": "queued"})

    def render(self, job):
        job["status"] = "in_progress"
        time.sleep(max(0.0, MOCK["image_seconds"] * RNG.uniform(0.9, 1.1)))
        txt = os.path.join(WORK, job["id"] + ".txt")
        out = os.path.join(WORK, job["id"] + ".jpg")
        with open(txt, "w") as f:
            f.write(
                f"image {job['n']}  ({job['refs']} reference image(s))\n\n"
                + wrap(job["prompt"])
            )
        hue = RNG.randint(0, 359)
        cmd = [
            "ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi",
            "-i", "testsrc2=size=640x360:rate=1:duration=1",
            "-vf",
            f"hue=h={hue},drawbox=x=0:y=0:w=640:h=170:color=black@0.7:t=fill,"
            f"drawtext=textfile={txt}:fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:"
            "fontsize=17:fontcolor=white:x=12:y=10",
            "-frames:v", "1", out,
        ]  # fmt: skip
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print("ffmpeg failed:", r.stderr[-300:], flush=True)
            job["status"] = "failed"
            return
        job["file"] = out
        job["status"] = "completed"

    def do_GET(self):
        parts = self.path.split("?")[0].rstrip("/").split("/")
        jid = parts[-3] if parts[-2:] == ["content", "0"] else parts[-1]
        job = self.jobs.get(jid)
        if not job:
            return self.reply(404, {"detail": "image job not found"})
        if parts[-2:] == ["content", "0"]:
            if job["status"] != "completed":
                return self.reply(409, {"detail": "not completed"})
            with open(job["file"], "rb") as f:
                return self.reply(200, f.read())
        self.reply(200, {"id": job["id"], "status": job["status"]})


def make_klein(port):
    cls = type(f"K{port}", (Klein,), {"jobs": {}})
    srv = ThreadingHTTPServer(("127.0.0.1", port), cls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()


# ---------------------------------------------------------------- mock planner LLM
ACTIONS = [
    "Seated at her desk, she reads the screen and smiles into it.",
    "She types for a moment with her eyes on the monitor, then reacts to what she sees.",
    "She leans toward the screen, squints at something and laughs.",
    "She adjusts her headphones and keeps looking at the computer.",
    "She nods at the screen as if reading the chat, then answers out loud.",
    "She takes a sip from a mug, her eyes back on the monitor.",
]


class LLM(BaseHTTPRequestHandler):
    step = 0

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("content-length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        if MOCK["llm_down"]:
            self.send_response(503)
            self.send_header("content-length", "0")
            self.end_headers()
            return
        user = req["messages"][-1]["content"]
        character = user.split("\n\n")[0].replace("Character:\n", "").strip()
        _, _, rest = user.partition("<chat>\n")
        chat, closed, _ = rest.partition("</chat>")
        if closed:
            wishes = " ".join(chat.split("\n")).strip()
            beat = f"{character}. The viewers ask: {wishes}. She reacts and does exactly that."
        else:
            LLM.step += 1
            beat = f"{character}. {ACTIONS[LLM.step % len(ACTIONS)]}"
        body = json_line(
            {
                "id": "mock",
                "object": "chat.completion",
                "model": req.get("model", "mock"),
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": beat},
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
        )
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("x-content-type-options", "nosniff")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


MEDIA_URLS = []


def media_jobs():
    """Job lists of every real media server (C++ and Python servers both answer /v1/videos/jobs)."""
    out = {}
    key = os.environ.get("OPENAI_API_KEY")
    for u in MEDIA_URLS:
        try:
            if urlsplit(u).scheme not in ("http", "https"):
                raise ValueError("only http(s) media URLs")
            h = {"Authorization": f"Bearer {key}"} if key else {}
            req = urllib.request.Request(u.rstrip("/") + "/v1/videos/jobs", headers=h)
            with urllib.request.urlopen(req, timeout=10) as r:
                jobs = json.loads(r.read())
            jobs = jobs.get("data", jobs) if isinstance(jobs, dict) else jobs
            out[u] = [
                {
                    "id": j.get("id"),
                    "status": j.get("status"),
                    "created_at": j.get("created_at"),
                }
                for j in jobs
            ]
        except (OSError, ValueError) as e:
            out[u] = {"error": str(e)}
    return out


# ---------------------------------------------------------------- UI server + proxy to the engine
class UI(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        data = json_line(obj)
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("x-content-type-options", "nosniff")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def handle_any(self):
        path = self.path.split("?")[0]
        if path == "/" or path == "/index.html":
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("content-type", "text/html; charset=utf-8")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/mock":  # GET state, POST changes
            if self.command == "POST":
                n = int(self.headers.get("content-length") or 0)
                MOCK.update(json.loads(self.rfile.read(n) or b"{}"))
            self.send_json(MOCK)
        elif path == "/mode":  # GET the modes, POST {"mode": ...} restarts the engine
            if self.command == "POST":
                n = int(self.headers.get("content-length") or 0)
                want = json.loads(self.rfile.read(n) or b"{}").get("mode")
                if want not in MODES["available"]:
                    return self.send_json(
                        {"detail": f"mode must be one of {MODES['available']}"}, 400
                    )
                try:
                    set_mode(want)
                except RuntimeError as e:
                    return self.send_json({"detail": str(e)}, 500)
            self.send_json(MODES)
        elif path == "/check/jobs":
            self.send_json(media_jobs())
        elif path.startswith("/v1/streams"):
            self.proxy()
        else:
            self.send_json({"detail": "not found"}, 404)

    do_GET = do_POST = do_DELETE = handle_any

    def proxy(self):
        n = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(n) if n else None
        target = urlsplit(self.path)
        if (
            not target.path.startswith("/v1/streams")
            or not self.path.isprintable()
            or " " in self.path
        ):
            return self.send_json({"detail": "bad path"}, 400)
        conn = http.client.HTTPConnection("127.0.0.1", ENGINE_PORT, timeout=60)
        hdrs = {"content-type": self.headers.get("content-type", "application/json")}
        try:
            conn.request(
                self.command,
                target.path + ("?" + target.query if target.query else ""),
                body=body,
                headers=hdrs,
            )
            r = conn.getresponse()
            data = r.read()
        except Exception as e:  # engine not up yet
            return self.send_json({"detail": f"engine unreachable: {e}"}, 502)
        if SLIM["mbps"] and r.status == 200 and self.command == "GET":
            if CLIP_URL.fullmatch(target.path):
                data = slim_clip(target.path) or data
            elif CLIPS_URL.fullmatch(target.path):
                try:
                    for c in json.loads(data).get("data", []):
                        if (
                            CLIP_URL.fullmatch(c.get("url", ""))
                            and c["url"] not in SLIM_CACHE
                        ):
                            threading.Thread(
                                target=slim_clip, args=(c["url"],), daemon=True
                            ).start()
                except ValueError:
                    pass
        self.send_response(r.status)
        media = r.getheader("content-type", "application/json")
        ctype = media.split(";", 1)[0].strip().lower()
        allowed = ("application/json", "video/mp4", "image/jpeg", "image/png")
        content_type = next(
            (t for t in allowed if t == ctype), "application/octet-stream"
        )
        self.send_header("content-type", content_type)
        self.send_header("x-content-type-options", "nosniff")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


# ---------------------------------------------------------------- engine
def check_ports(real):
    import socket

    ports = [UI_PORT, ENGINE_PORT, ADMIN_PORT] + (
        [] if real else [LLM_PORT, KLEIN_PORT] + RENDER_PORTS
    )
    busy = []
    for p in ports:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) == 0:
                busy.append(p)
    if busy:
        sys.exit(
            f"ports already in use: {busy}. Another copy of the demo (or a server) is running; "
            "stop it first, e.g. `pkill -x policy-engine; pkill -f live-stream-demo/demo[.]py`"
        )


def write_config(a, urls, mode, image_url=None):
    cfg = os.path.join(WORK, "cfg")
    shutil.rmtree(cfg, ignore_errors=True)
    os.makedirs(os.path.join(cfg, "policies"))
    names = [f"r{i}" for i in range(len(urls))]
    ups = "\n".join(
        f'  {n}: {{ url: "{u}", response_timeout: 5m }}' for n, u in zip(names, urls)
    )
    if mode == "keyframe":
        ups += f'\n  klein: {{ url: "{image_url}", response_timeout: 5m }}'
    frames = mode != "independent"
    mock_frames = frames and not MOCK["real"]
    llm_url = a.llm_url or (
        None if MOCK["real"] else f"http://127.0.0.1:{LLM_PORT}/v1/chat/completions"
    )
    llms = "llms: {}\n"
    if llm_url:
        key = f"    api_key_env: {a.llm_key_env}\n" if a.llm_key_env else ""
        llms = (
            f"llms:\n  enhancer:\n    url: {llm_url}\n    model: {a.llm_model}\n{key}"
            "    timeout: 20s\n    breaker: { failure_threshold: 100, cooldown: 1s }\n"
        )
    with open(os.path.join(cfg, "policy-engine.yml"), "w") as f:
        f.write(f"""version: 1
server:
  listen: 127.0.0.1:{ENGINE_PORT}
  admin_listen: 127.0.0.1:{ADMIN_PORT}
logging:
  level: info
  format: text
  access_log: {{ enabled: true, sample: 1.0 }}
upstreams:
{ups}
default_upstream: {names[0]}
{llms}policies_dir: policies
""")
    depth = a.queue_depth or (4 if not MOCK["real"] else 2 * len(urls))
    depth = max(depth, 4) if mode == "anchor" else depth
    bearer = a.bearer_env if MOCK["real"] else None
    with open(os.path.join(cfg, "policies/40-live-stream.yml"), "w") as f:
        f.write(f"""name: live-stream
description: demo
enabled: true
priority: 100
match:
  path: [/v1/streams, /v1/streams/**]
route:
  handler: live_stream
  with:
{"    llm: enhancer" if llm_url else ""}
    upstreams: [{", ".join(names)}]
    clip_seconds: {a.clip_seconds}
    queue_depth: {depth}
    job_timeout: {a.job_timeout}
    clip_ttl: 30m
    idle_timeout: 30m
    max_sessions: 4
    video_params: {json.dumps(json.loads(a.video_params))}
{f"    upstream_bearer_env: {bearer}" if bearer else ""}
{f"    generate_path: {a.generate_path}" if a.generate_path else ""}
{f"    job_path: {a.job_path}" if a.job_path else ""}
{f"    download_path: {a.download_path}" if a.download_path else ""}
{f"    chain_frames: true{chr(10)}    ffmpeg: {json.dumps(a.ffmpeg)}" if mode == "chain" else ""}
{f"    anchor_clip_seconds: {a.anchor_clip_seconds or 4}{chr(10)}    ffmpeg: {json.dumps(a.ffmpeg)}" if mode == "anchor" else ""}
{f"    keyframe_source: image{chr(10)}    image_upstream: klein{chr(10)}    ffmpeg: {json.dumps(a.ffmpeg)}{chr(10)}    image_path: {a.image_path}{chr(10)}    image_params: {json.dumps(json.loads(a.image_params))}{chr(10)}    image_max_refs: {a.image_max_refs}{chr(10)}    buffer_clips: {a.buffer_clips}{chr(10)}    max_keyframe_lead: {a.keyframe_lead}{chr(10)}    release_group: {a.release_group}{chr(10)}    planner_beats: {a.planner_beats}" if mode == "keyframe" else ""}
{f"    first_frame_path: {a.first_frame_path}" if a.first_frame_path and frames else ""}
{"    first_frame_path: /v1/videos/generations/i2v" if mock_frames and not a.first_frame_path else ""}
{"    first_frame_as_image_prompt: true" if (a.first_frame_image_prompt and frames) or mock_frames else ""}
""")
    return cfg


def parse_args(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        description="live_stream demo: mock by default, real with --media"
    )
    p.add_argument(
        "--media",
        action="append",
        default=[],
        metavar="URL",
        help="real media server, one per renderer (repeat for two); omit for the mock renderers",
    )
    p.add_argument("--clip-seconds", type=int, default=10)
    p.add_argument(
        "--video-params",
        default="{}",
        metavar="JSON",
        help='extra fields for every generation request, e.g. \'{"duration": 10, "aspect_ratio": "16:9"}\'',
    )
    p.add_argument(
        "--generate-path",
        help="job-creating path on the media server; default /v1/videos/generations. "
        "H3 on the generations API: /v1/generations/tenstorrent/minimax-h3-fl2va-lightx2v",
    )
    p.add_argument("--job-path", help="job status path with {id}, e.g. /v1/jobs/{id}")
    p.add_argument(
        "--download-path",
        help="finished video path with {id}, e.g. /v1/jobs/{id}/content/0",
    )
    p.add_argument(
        "--chain-frames",
        action="store_true",
        help="start each clip from the last frame of the previous one (same character; one clip at a time). "
        "Leave aspect_ratio out of --video-params: H3 follows the frame",
    )
    p.add_argument(
        "--anchor-clip-seconds",
        type=int,
        default=0,
        help="render one stream's clips on all renderers at once, each between two keyframes; "
        "scout clips of this length (at least 4 for H3) supply the keyframes. "
        "Needs --first-frame-image-prompt; replaces --chain-frames",
    )
    p.add_argument(
        "--keyframes",
        action="store_true",
        help="start in keyframe mode: an image model makes the frames clips start and end on. "
        "Mock: a mock image model; real: also pass --image-media",
    )
    p.add_argument(
        "--image-media",
        metavar="URL",
        help="real image model server (FLUX.3 klein) for keyframe mode",
    )
    p.add_argument(
        "--image-path",
        default=KLEIN_PATH,
        help="image-creating path on the image model server",
    )
    p.add_argument(
        "--image-max-refs",
        type=int,
        default=2,
        help="reference pictures per image request; the klein server takes 1",
    )
    p.add_argument(
        "--buffer-clips",
        type=int,
        default=1,
        help="finished clips kept ahead of playback",
    )
    p.add_argument(
        "--ui-mbps",
        type=float,
        default=0,
        help="re-encode the clips the page downloads to this many Mbit/s (a slow link to the page cannot play 7 Mbit/s in real time)",
    )
    p.add_argument(
        "--planner-beats",
        type=int,
        default=1,
        help="clips the planner LLM writes per call; chat discards the unused ones",
    )
    p.add_argument(
        "--release-group",
        type=int,
        default=1,
        help="clips sent to the player in groups of this many, once all of a group are ready",
    )
    p.add_argument(
        "--keyframe-lead",
        type=int,
        default=1,
        help="keyframe pairs allowed to wait for a free renderer; at least the renderer count keeps every renderer fed",
    )
    p.add_argument(
        "--image-params",
        default="{}",
        metavar="JSON",
        help='extra fields for every image request, e.g. \'{"size": "1K"}\'',
    )
    p.add_argument(
        "--first-frame-path",
        help="job-creating path for clips that start from a frame, e.g. /v1/videos/generations/i2v",
    )
    p.add_argument(
        "--first-frame-image-prompt",
        action="store_true",
        help="send the frame as image_prompts (C++ media server) instead of first_frame",
    )
    p.add_argument(
        "--ffmpeg",
        default="ffmpeg",
        help="ffmpeg binary for --chain-frames and --anchor-clip-seconds",
    )
    p.add_argument(
        "--queue-depth",
        type=int,
        default=0,
        help="default: 4 (mock) or 2 per renderer (real)",
    )
    p.add_argument("--job-timeout", default="15m")
    p.add_argument(
        "--bearer-env",
        default="OPENAI_API_KEY",
        help="env var with the media server's API key (real mode); the engine sends it as Bearer",
    )
    p.add_argument(
        "--llm-url",
        help="OpenAI-compatible /v1/chat/completions for the planner; real mode default: no LLM",
    )
    p.add_argument("--llm-model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--llm-key-env")
    p.add_argument("--ui-port", type=int, default=UI_PORT)
    p.add_argument(
        "--engine-port",
        type=int,
        default=ENGINE_PORT,
        help="where the policy engine listens",
    )
    p.add_argument("--admin-port", type=int, default=ADMIN_PORT)
    p.add_argument(
        "--host",
        default="127.0.0.1",
        help="UI bind address; use 0.0.0.0 to reach it without an ssh tunnel",
    )
    return p.parse_args(argv)


def start_engine(mode):
    """Write the policy for `mode` and run the engine on it."""
    a = ENGINE["args"]
    cfg = write_config(a, ENGINE["urls"], mode, ENGINE["image_url"])
    ENGINE["proc"] = subprocess.Popen(
        [ENGINE_BIN, "run", "-c", os.path.join(cfg, "policy-engine.yml")],
        stdout=open(os.path.join(WORK, "engine.log"), "a"),
        stderr=subprocess.STDOUT,
    )
    MODES["current"] = mode


def set_mode(mode):
    """Restart the engine in another mode. Running streams end: they live in the engine."""
    with ENGINE["lock"]:
        ENGINE["proc"].terminate()
        try:
            ENGINE["proc"].wait(timeout=10)
        except subprocess.TimeoutExpired:
            raise RuntimeError("the engine did not stop") from None
        start_engine(mode)
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                c = http.client.HTTPConnection("127.0.0.1", ENGINE_PORT, timeout=2)
                c.request("GET", "/v1/streams")
                if c.getresponse().status < 500:
                    return
            except OSError:
                time.sleep(0.2)
        raise RuntimeError("the engine did not come back")


def main():
    a = parse_args()
    MOCK["real"] = bool(a.media)
    MEDIA_URLS.extend(a.media)
    global UI_PORT, ENGINE_PORT, ADMIN_PORT
    UI_PORT, ENGINE_PORT, ADMIN_PORT = a.ui_port, a.engine_port, a.admin_port
    SLIM.update(mbps=a.ui_mbps, ffmpeg=a.ffmpeg)
    if a.queue_depth < 0 or a.clip_seconds < 1:
        sys.exit("bad --queue-depth / --clip-seconds")
    global CLIP_SECONDS
    CLIP_SECONDS = a.clip_seconds
    try:
        json.loads(a.video_params)
    except ValueError as e:
        sys.exit(f"--video-params is not valid JSON: {e}")
    if MOCK["real"] and a.bearer_env and not os.environ.get(a.bearer_env):
        print(
            f"note: ${a.bearer_env} is not set; requests go to the media server without a Bearer token"
        )
        a.bearer_env = None
    check_ports(MOCK["real"])
    if not os.path.exists(ENGINE_BIN):
        sys.exit(f"{ENGINE_BIN} not found: run `cargo build` in policy-engine/ first")
    if not MOCK["real"] and not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is needed for the mock renderers")
    try:
        json.loads(a.image_params)
    except ValueError as e:
        sys.exit(f"--image-params is not valid JSON: {e}")
    if MOCK["real"]:
        urls = [u.rstrip("/") for u in a.media]
        image_url = a.image_media.rstrip("/") if a.image_media else None
    else:
        for p in RENDER_PORTS:
            make_renderer(p)
        make_klein(KLEIN_PORT)
        llm = ThreadingHTTPServer(("127.0.0.1", LLM_PORT), LLM)
        threading.Thread(target=llm.serve_forever, daemon=True).start()
        urls = [f"http://127.0.0.1:{p}" for p in RENDER_PORTS]
        image_url = f"http://127.0.0.1:{KLEIN_PORT}"
    if a.keyframes and not image_url:
        sys.exit("--keyframes against a real media server needs --image-media URL")
    # chain and anchor need the frame routes; without them only independent clips run.
    frame_routes = not MOCK["real"] or bool(a.first_frame_path)
    start_mode = (
        "keyframe" if a.keyframes
        else "anchor" if a.anchor_clip_seconds
        else "chain" if a.chain_frames
        else "independent"
    )  # fmt: skip
    image_prompts = not MOCK["real"] or a.first_frame_image_prompt
    MODES["available"] = ["independent"]
    if frame_routes:
        MODES["available"].append("chain")
    if frame_routes and image_prompts and len(urls) > 1:
        MODES["available"].append("anchor")
    if frame_routes and image_prompts and image_url:
        MODES["available"].append("keyframe")
    ENGINE.update(args=a, urls=urls, image_url=image_url, lock=threading.Lock())
    start_engine(start_mode)
    print(
        f"mode: {'REAL media server(s): ' + ', '.join(urls) if MOCK['real'] else 'mock renderers + mock LLM'}"
    )
    print(f"engine log: {WORK}/engine.log")
    print(
        f"open http://{'127.0.0.1' if a.host == '0.0.0.0' else a.host}:{UI_PORT}   (Ctrl-C stops everything)",
        flush=True,
    )
    try:
        ThreadingHTTPServer((a.host, UI_PORT), UI).serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ENGINE["proc"].terminate()
        shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
