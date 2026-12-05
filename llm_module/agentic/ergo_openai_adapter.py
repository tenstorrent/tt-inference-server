# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""OpenAI-compatible proxy that adds Ergo's reasoning and tool-call parsing in front of the Dynamo frontend.

Dynamo 1.6.0 selects its reasoning and tool-call parsers by name, each with fixed markers, and none knows Ergo's
`<ctrl1>reasoning<ctrl2>content<ctrl3>{"name":..,"arguments":..}<ctrl4>` turn format. Its detokenizer also drops
special tokens by default, which erases those markers. This proxy forwards every request unchanged except
/v1/chat/completions, where it asks for `skip_special_tokens: false` and drops a forced `tool_choice` (Dynamo
jails forced tool choices in its own JSON format when no tool parser is set; Ergo's template ignores tool_choice).
The reply's text is then split into `reasoning_content`, `content` and OpenAI `tool_calls`, both for plain JSON
replies and for SSE streams, where a marker split across chunks is held back until it completes.

The generation prompt ends in `<ctrl1>`, so a reply starts inside the reasoning block, unless the request turned
thinking off (the prompt then also ends in `<ctrl2>`).

Agentic evals of a model spec with the `ergo_openai_adapter` metadata flag run it through `running()`, in a
subprocess of the eval: stdlib only, so any interpreter runs it. It listens on every interface and is advertised
at this host's address on the route to the frontend, because tau3's agent, user simulator and verifier call the
model from inside their trial containers or pods; terminus-2 calls it from the Harbor process.

usage: ergo_openai_adapter.py --upstream http://<frontend host>:8000 [--host 0.0.0.0] [--port 8100]
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import socket
import subprocess
import sys
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator
from urllib.parse import urlsplit

REASONING_OPEN = "<ctrl1>"
REASONING_CLOSE = "<ctrl2>"
TOOL_OPEN = "<ctrl3>"
TOOL_CLOSE = "<ctrl4>"
TURN_ENDS = ("<ctrl100>", "<eos>")
MARKERS = (REASONING_OPEN, REASONING_CLOSE, TOOL_OPEN, TOOL_CLOSE) + TURN_ENDS
FORCED_TOOL_CHOICES_KEPT = ("auto", "none")
UPSTREAM_TIMEOUT_S = 7200
HOP_HEADERS = {
    "connection",
    "keep-alive",
    "transfer-encoding",
    "content-length",
    "host",
    "content-encoding",
}


def _tool_call(raw: str) -> dict | None:
    """OpenAI tool call for the JSON between <ctrl3> and <ctrl4>, or None when it is not a call."""
    try:
        call = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
        return None
    arguments = call.get("arguments", {})
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False)
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {"name": call["name"], "arguments": arguments},
    }


class ErgoOutputParser:
    """Incremental splitter of one choice's raw text into reasoning, content and tool-call segments."""

    def __init__(self, thinking: bool):
        self.state = "reasoning" if thinking else "content"
        self.pending = ""
        self.tool_text = ""
        self.ended = False

    def feed(self, text: str) -> list[tuple[str, object]]:
        """Segments ("reasoning" | "content", str) or ("tool_call", dict) completed by this text."""
        segments = []
        if self.ended:
            return segments
        self.pending += text
        while True:
            hits = [(self.pending.find(m), m) for m in MARKERS if m in self.pending]
            if not hits:
                break
            at, marker = min(hits)
            self._emit(self.pending[:at], segments)
            self.pending = self.pending[at + len(marker) :]
            self._on_marker(marker, segments)
            if self.ended:
                self.pending = ""
                return segments
        hold = self.pending.rfind("<")
        if hold < 0 or not any(m.startswith(self.pending[hold:]) for m in MARKERS):
            hold = len(self.pending)
        self._emit(self.pending[:hold], segments)
        self.pending = self.pending[hold:]
        return segments

    def finish(self) -> list[tuple[str, object]]:
        """Flush held-back text and an unterminated tool call at the end of the reply."""
        segments = []
        self._emit(self.pending, segments)
        self.pending = ""
        if self.state == "tool":
            self._close_tool(segments)
        return segments

    def _emit(self, text: str, segments: list) -> None:
        if not text:
            return
        if self.state == "tool":
            self.tool_text += text
        else:
            segments.append((self.state, text))

    def _on_marker(self, marker: str, segments: list) -> None:
        if marker in TURN_ENDS:
            if self.state == "tool":
                self._close_tool(segments)
            self.ended = True
        elif marker == REASONING_OPEN and self.state != "tool":
            self.state = "reasoning"
        elif marker == REASONING_CLOSE and self.state != "tool":
            self.state = "content"
        elif marker == TOOL_OPEN and self.state != "tool":
            self.state, self.tool_text = "tool", ""
        elif marker == TOOL_CLOSE and self.state == "tool":
            self._close_tool(segments)
        else:
            self._emit(marker, segments)

    def _close_tool(self, segments: list) -> None:
        call = _tool_call(self.tool_text)
        segments.append(("tool_call", call) if call else ("content", self.tool_text))
        self.state, self.tool_text = "content", ""


def thinking_enabled(body: dict) -> bool:
    """Whether the rendered prompt leaves the reply inside the reasoning block."""
    for key in ("chat_template_kwargs", "chat_template_args"):
        if (body.get(key) or {}).get("enable_thinking") is False:
            return False
    return (body.get("thinking") or {}).get("type") != "disabled"


def prepare_request(body: dict) -> dict:
    """The chat request as sent upstream: special tokens kept, forced tool_choice dropped."""
    body = dict(body, skip_special_tokens=False)
    if "tool_choice" in body and body["tool_choice"] not in FORCED_TOOL_CHOICES_KEPT:
        del body["tool_choice"]
    return body


def parse_message(message: dict, thinking: bool) -> tuple[dict, bool]:
    """A non-streamed message split into reasoning, content and tool calls; also whether it called a tool."""
    parser = ErgoOutputParser(thinking)
    segments = parser.feed(message.get("content") or "") + parser.finish()
    reasoning = "".join(v for k, v in segments if k == "reasoning")
    content = "".join(v for k, v in segments if k == "content")
    calls = [v for k, v in segments if k == "tool_call"]
    message = dict(
        message,
        content=content or (None if calls else ""),
        reasoning_content=reasoning or None,
    )
    if calls:
        message["tool_calls"] = calls
    return message, bool(calls)


def parse_completion(reply: dict, thinking: bool) -> dict:
    """A non-streamed chat completion with every choice parsed."""
    choices = []
    for choice in reply.get("choices", []):
        message, called = parse_message(choice.get("message") or {}, thinking)
        choice = dict(choice, message=message)
        if called and choice.get("finish_reason") == "stop":
            choice["finish_reason"] = "tool_calls"
        choices.append(choice)
    return dict(reply, choices=choices)


class StreamParser:
    """Rewrites a chat completion SSE stream chunk by chunk."""

    def __init__(self, thinking: bool):
        self.thinking = thinking
        self.parsers: dict[int, ErgoOutputParser] = {}
        self.calls: dict[int, int] = {}

    def chunks(self, chunk: dict) -> list[dict]:
        """The chunks that replace one upstream chunk: one per segment, finish_reason on the last."""
        if not chunk.get("choices"):
            return [chunk]
        out = []
        for choice in chunk["choices"]:
            index = choice.get("index", 0)
            parser = self.parsers.setdefault(index, ErgoOutputParser(self.thinking))
            delta = dict(choice.get("delta") or {})
            text = delta.pop("content", None)
            if "reasoning_content" in delta and not delta["reasoning_content"]:
                del delta["reasoning_content"]
            finish = choice.get("finish_reason")
            segments = parser.feed(text or "") + (parser.finish() if finish else [])
            deltas = ([delta] if delta else []) + [
                self._delta(index, kind, value) for kind, value in segments
            ]
            if not deltas and finish is None and not choice.get("logprobs"):
                continue
            deltas = deltas or [{}]
            if finish == "stop" and self.calls.get(index):
                finish = "tool_calls"
            for n, d in enumerate(deltas):
                last = n == len(deltas) - 1
                out.append(
                    dict(
                        chunk,
                        choices=[
                            dict(
                                choice, delta=d, finish_reason=finish if last else None
                            )
                        ],
                    )
                )
        return out

    def _delta(self, index: int, kind: str, value: object) -> dict:
        if kind != "tool_call":
            return {"reasoning_content" if kind == "reasoning" else "content": value}
        position = self.calls.get(index, 0)
        self.calls[index] = position + 1
        return {"tool_calls": [dict(value, index=position)]}


class AdapterHandler(BaseHTTPRequestHandler):
    """Forwards to the upstream frontend; parses chat completions."""

    upstream = urlsplit("http://127.0.0.1:8000")

    def do_GET(self) -> None:
        self._forward(None)

    def do_POST(self) -> None:
        self._forward(self.rfile.read(int(self.headers.get("Content-Length") or 0)))

    def _forward(self, payload: bytes | None) -> None:
        chat = self.command == "POST" and self.path.split("?")[0].rstrip("/").endswith(
            "/chat/completions"
        )
        body = None
        if chat:
            try:
                body = json.loads(payload)
            except json.JSONDecodeError:
                chat = False
        if chat:
            payload = json.dumps(prepare_request(body)).encode()
        headers = {
            k: v
            for k, v in self.headers.items()
            if k.lower() not in HOP_HEADERS | {"accept-encoding"}
        }
        if payload is not None:
            headers["Content-Length"] = str(len(payload))
        connection = (
            http.client.HTTPSConnection
            if self.upstream.scheme == "https"
            else http.client.HTTPConnection
        )
        conn = connection(
            self.upstream.hostname, self.upstream.port, timeout=UPSTREAM_TIMEOUT_S
        )
        try:
            conn.request(self.command, self.path, body=payload, headers=headers)
            reply = conn.getresponse()
        except OSError as e:
            self._send(
                502,
                {"Content-Type": "application/json"},
                json.dumps({"error": {"message": str(e)}}).encode(),
            )
            return
        try:
            streamed = "text/event-stream" in (reply.getheader("Content-Type") or "")
            if chat and reply.status == 200 and streamed:
                self._relay_stream(reply, StreamParser(thinking_enabled(body)))
            elif chat and reply.status == 200:
                data = json.dumps(
                    parse_completion(json.loads(reply.read()), thinking_enabled(body))
                ).encode()
                self._send(200, dict(reply.getheaders()), data)
            else:
                self._send(reply.status, dict(reply.getheaders()), reply.read())
        finally:
            conn.close()

    def _send(self, status: int, headers: dict, data: bytes) -> None:
        self.send_response(status)
        for k, v in headers.items():
            if k.lower() not in HOP_HEADERS:
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _relay_stream(
        self, reply: http.client.HTTPResponse, stream: StreamParser
    ) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        for raw in reply:
            line = raw.decode("utf-8").rstrip("\r\n")
            if not line:
                continue
            try:
                chunk = json.loads(line[5:]) if line.startswith("data:") else None
            except json.JSONDecodeError:
                chunk = None
            if not isinstance(chunk, dict):
                self._write_line(line)
                if line.startswith("data:"):
                    self._write_line("")
                continue
            for out in stream.chunks(chunk):
                self._write_line("data: " + json.dumps(out, ensure_ascii=False))
                self._write_line("")

    def _write_line(self, line: str) -> None:
        self.wfile.write((line + "\n").encode("utf-8"))
        self.wfile.flush()

    def log_message(self, format: str, *args) -> None:
        pass


def serve(host: str, port: int, upstream: str) -> ThreadingHTTPServer:
    """The proxy server, bound but not yet serving."""
    handler = type("Handler", (AdapterHandler,), {"upstream": urlsplit(upstream)})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def main() -> None:
    """Serve until killed."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--upstream", required=True, help="Dynamo frontend base URL")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8100)
    a = ap.parse_args()
    server = serve(a.host, a.port, a.upstream)
    print(
        f"ergo adapter on http://{a.host}:{server.server_port} -> {a.upstream}",
        flush=True,
    )
    server.serve_forever()


def _route_address(upstream: str) -> str:
    """This host's address on the route to the upstream host."""
    target = urlsplit(upstream)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect((target.hostname, target.port or 80))
        return probe.getsockname()[0]


@contextlib.contextmanager
def running(upstream: str) -> Iterator[str]:
    """Runs the adapter in a subprocess on a free port; yields its base URL, stops it on exit."""
    proc = subprocess.Popen(
        [
            sys.executable,
            __file__,
            "--upstream",
            upstream,
            "--host",
            "0.0.0.0",
            "--port",
            "0",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        banner = proc.stdout.readline().split()
        if len(banner) < 4:
            raise RuntimeError(f"Ergo adapter exited before serving (rc={proc.poll()})")
        yield f"http://{_route_address(upstream)}:{urlsplit(banner[3]).port}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    main()
