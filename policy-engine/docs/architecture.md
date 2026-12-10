<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
-->

# Architecture and decisions

This is the record of the investigation done before building, and of the decisions that
followed. For usage see the [README](../README.md).

## 1. What was asked

A layer in front of the media server or the Dynamo frontend that can enforce security checks,
prompt sanitization, jailbreak defense, pre- and post-processing and logging. Version 1: intercept
video and image calls and enrich the prompt with an LLM. It must support streaming, be extremely
fast, avoid re-implementing the existing APIs, be generic ("anything can be done") through YAML
config + a filter class + pre/post-processors, and support both the upstream's own (custom) APIs
and APIs of its own.

## 2. What the repositories contain

**Media server** (`tt-media-server`, Python/FastAPI). Its image and video API is its own:
`POST /v1/images/generations|edits|image-to-image` (synchronous JSON, base64 results) and
`POST /v1/videos/generations[/i2v|/i2v/upload|/ref2va]` (an asynchronous job: `202` plus polling
under `/generations/{job_id}`, `/jobs`, `/download`, `/cancel`; or a file response in synchronous
mode). Request bodies are JSON with a `prompt` and, for image-to-video, up to ~40 MB of base64
(`MAX_BASE64_IMAGE_LEN`); `/i2v/upload` is multipart. Auth is `Authorization: Bearer <API_KEY>`.
It is **not** a Dynamo worker.

**Dynamo fork** (`tenstorrent/tt-dynamo`, a fork of `ai-dynamo/dynamo`). Rust. Its HTTP frontend (`lib/llm/src/http/service/`) already serves chat,
completions, responses, embeddings, audio, Anthropic messages, `POST /v1/images/generations|edits`,
`POST /v1/videos` (synchronous, OpenAI-style: `prompt`, `model`, `seconds`, `size`) and
`POST /v1/videos/stream` (a long-lived MJPEG `multipart/x-mixed-replace` stream). Both video and image
request types carry a `#[serde(flatten)] passthrough` map, so unknown fields are tolerated.

The two video APIs differ in shape (`/v1/videos` synchronous vs `/v1/videos/generations`
asynchronous job) but share the one field this project needs: a top-level `prompt`.

## 3. Using tt-dynamo as the API: how feasible is it?

Three ways to relate to it, in order of cost:

| Mode | Verdict |
|---|---|
| **A. Dynamo as an upstream** (the engine proxies to it) | **Done, nothing to re-implement.** The engine forwards what it does not understand as opaque HTTP and edits only the fields a policy names. Works identically for the media server, so the "custom API" case needs no special code. |
| **B. Engine embedded in Dynamo's frontend** (a `tower` layer on its axum router) | **Feasible, needs a small patch to tt-dynamo, deferred.** Dynamo's only public extension point, `FrontendRouteExtension` (`frontend_extension.rs`), adds *new static-path routes*; it cannot wrap existing ones, and the layer stack in `service_v2.rs` is internal. A ~10-line change (`HttpServiceConfigBuilder::add_inference_layer`) would allow it; it removes one local hop and gives typed access to requests, at the price of coupling to the fork's release cadence and working only for Dynamo (not the media server). The engine's core already speaks `http::Request/Response`; what remains is making the terminal (the proxy) pluggable. |
| **C. Reusing `dynamo-llm`'s handlers as the engine's API layer** | **Not recommended.** The handlers are bound to `service_v2::State`, `ModelManager`, etcd discovery and the distributed runtime; they cannot serve a request without workers registered. `dynamo-protocols` (tt-frontend-crates) is light but covers chat/completions/responses/Anthropic only; the image and video types live in `dynamo-llm`. |

Hence A. It satisfies "do not re-implement the APIs" completely, because the engine never
re-implements any of them, and it composes: one engine instance can front the media server for
video/image and the Dynamo frontend for chat (the example config does exactly that).

**"Both custom and my own APIs."** Custom (upstream) APIs: proxy routes, with `match` describing
which requests a policy touches. Your own APIs: `route.handler`, answered by the engine itself
(`POST /v1/prompts/enhance` ships as the example; see `examples/custom_plugin.rs` for
code-defined ones). Both are the same mechanism: a policy chooses a *terminal*.

## 4. Technology: Rust (hyper + tokio), as a library plus a binary

| Option | Why not / why |
|---|---|
| **Rust, hyper/tokio** (chosen) | No GC (predictable tail latency); the fastest mainstream HTTP stack together with C++; memory-safe, which matters for a component that parses hostile input and sits in the security path; same language and HTTP types (`http`, `hyper`, `axum`/`tower`-compatible) as Dynamo's frontend, which keeps in-process embedding (mode B) open and the toolchain identical (Rust 1.96.1, edition 2024); async streaming bodies with backpressure and cancellation on client disconnect come for free; no OpenSSL (rustls). |
| Pingora (Cloudflare's Rust proxy framework) | The strongest alternative: phase hooks that map well to stages, zero-downtime upgrades, load balancing. Rejected for v1 because it has its own HTTP stack (cannot be embedded as a `tower` layer), a heavier dependency tree, a lower-level API for composing synchronous "answer the request myself" handlers, and 0.x API churn. Revisit if connection-lifecycle features become the bottleneck; the pipeline core is transport-agnostic. |
| C++ (Drogon, like `cpp_server`) | Equally fast, same toolchain as `cpp_server`. Weaker for a security-path parser, and much slower to write config-driven composition, async outbound LLM calls and streaming wrappers in. |
| Go | Pleasant and fast enough for tens of thousands of req/s per box, but GC pauses hurt tail latency at this scale, it cannot be embedded in Dynamo, and it is not a language this repo or Dynamo uses (no Go toolchain here either). |
| Python / FastAPI | The media server's stack; single-digit thousands of req/s per core under the GIL. Out of the question for the stated scale. |
| Envoy `ext_proc` / Wasm / OpenResty | Great for L7 features, poor for "serve my own APIs", a gRPC hop per request for `ext_proc`, awkward for LLM callouts with streaming. Dynamo already uses `ext_proc` for its Kubernetes gateway integration (`deploy/inference-gateway`); an adapter that exposes the engine's pipeline over `ext_proc` is a possible follow-up, not a replacement. |

Hyper directly rather than axum: routes here are dynamic (config-driven), so axum's static
router and extractors buy nothing, and the per-request path stays minimal.

## 5. Would filter → pre-processor → post-processor cover everything?

Almost, and the gaps are what shaped the design. Added on top of the three pieces:

| Gap | Where it is handled |
|---|---|
| A stage must be able to **stop** a request, not only mutate it (deny, rate-limit, answer from cache) | `Action::{Continue, Deny, Respond}` |
| **Your own APIs**: some requests have no upstream | a policy's terminal is `proxy` *or* `handler` |
| **Streaming and cost**: buffering every body would kill throughput and memory | stages declare `request_body()` per request and `response_body()` (`Ignore`/`Chunks`); the engine buffers or streams accordingly; chunk hooks for SSE/MJPEG |
| **Failure semantics**: a security check must fail closed, an enhancer open | per-stage `on_error: continue|reject` with per-type defaults |
| **Composition** of "universal" and per-request-type policies | all matching policies apply; priority order in, reverse order out; first `route` wins |
| **Sharing data** between phases and into logs | `req.ext` (typed), `req.log(k, v)`, `req.response_headers` |
| **Scoped by content, not only by URL** | JSON-body predicates in `match`, evaluated only after the cheap checks pass (three-valued logic, so a GET is never buffered to evaluate one) |
| **Safe operation**: reload, observability, overload | atomic hot reload, metrics, structured access log, load shedding, buffering budget |
| **Parser differentials** (the filter and the upstream must agree on what a request *is*) | path normalization before matching and forwarding; refusing duplicate JSON keys |

Deliberately **not** in v1 (the seams exist): authentication and rate limiting (need shared state
for a fleet; local token bucket first), an `http_callout` stage for out-of-process checks in any
language (ML jailbreak classifiers, Llama Guard), WASM plugins, shadow mode (evaluate and log a
policy without enforcing it), multipart-aware prompt rewriting (enhancing `/i2v/upload` without
buffering the image), a façade stage that maps your own API shape onto the media server's and
Dynamo's (so clients see one video API), WebSocket upgrades, TLS termination, the `tower` and
`ext_proc` adapters, canary routing and mirroring. Retries are absent on purpose: job-creating
POSTs are not idempotent.

Mapping of the requested capabilities onto the model:

| Capability | Shape |
|---|---|
| Security checks | request stage, `on_error: reject`, returns `Deny` |
| Prompt sanitization | request stage that edits the body (the same JSON-splice primitive as the enhancer) |
| Jailbreak defense | request stage; rules first, later an LLM/classifier call through the same `LlmClient` the enhancer uses |
| Preprocess / postprocess | `request:` / `response:` stages |
| Logging | always on (access log + metrics); stages add fields |
| Prompt enhancement | `prompt_enhancer` (shipped) |

## 6. How it is built

```
src/
  config/        YAML schema (strict), units, loader (env expansion, policy dirs, validation)
  plugin.rs      Filter / Stage / Handler traits, contexts, Registry   ← the extension surface
  engine/        matcher (3-valued), snapshot (immutable built config), request pipeline
  http/          server, admin, client pool, body reading, response Tap, headers, path normalization
  llm/           OpenAI-compatible client: concurrency cap, circuit breaker, timeouts
  stages/        prompt_enhancer (+ enhancer core, prompts), pup, request/response headers
  handlers/      enhance (own API), pup_status, respond (static)
  json_pointer.rs  find/splice one JSON string without building a DOM
  observability/ access log, Prometheus metrics, logging setup
```

Request lifecycle: admit (shed beyond `max_inflight_requests`; the limit belongs to the
configuration snapshot, so a reload changes it) → normalize the path → evaluate `match` on headers
→ read the body only if a `match` predicate needs it → settle those matches (an undecidable body
predicate is refused with 400, never skipped) → request stages, each of which gets the body read
for it just before it runs, if it asks, under a size limit, an idle timeout, a total read deadline
and the global memory budget → terminal (proxy or handler) → response stages → the response leaves
through a `Tap` that streams frames unchanged (or through chunk hooks), enforces an idle timeout,
and writes the access log and metrics when the body *finishes* or is abandoned. Reading the body
lazily means a header-only stage that runs first (authentication, a deny list) can reject a request
before any of its body is held in memory.

Everything fallible happens when a configuration is built (compiling matchers, constructing
stages, resolving metric handles), into an immutable `Snapshot` swapped atomically on reload;
the per-request path follows `Arc`s.

## 7. Performance: what was learned

Details and numbers are in the README. The conclusions that drove design changes:

- The kernel dominates: ~28 µs of a ~39 µs/request on loopback. User-space work is ~11 µs, ~3 µs
  above a bare hyper forwarder, so the engine's own logic is not where time goes.
- A DOM round-trip of a 30 MB body costs 73 ms; locating and splicing costs 7 ms (0.4 µs for a
  typical request). Hence `json_pointer`.
- One multi-threaded process stops scaling around 4–8 cores (shared scheduler and counters).
  Four 2-thread processes behind `SO_REUSEPORT` beat one 8-thread process by 27%. Hence
  `server.reuse_port` and the advice to run many small instances.
- Memory per buffered body was 3.4× its size (buffer doubling plus the rewritten copy); assembling
  at exact size brought it to ~2.5×, and a global budget (`max_buffered_bytes`) bounds the total,
  shedding with 503 instead of risking an out-of-memory kill. The budget is charged for bytes
  received, not for lengths a client announces: reserving the announced (or, for chunked bodies,
  the maximum) size let a few idle connections starve everyone else.
- The enhancer's real cost is the LLM. Single-flight caching, a concurrency cap with a short
  queue, and a circuit breaker keep it from becoming the engine's problem.

Open optimizations, in expected order of value: a thread-per-core runtime with per-core client
pools (the `reuse_port` result suggests up to ~25% at 8 cores in one process), replacing
hyper-util's legacy client with a leaner pool, trimming per-request `Arc` clones and Prometheus
atomics on the hot path.

## 8. Roadmap

1. `http_callout` stage (call any HTTP service, apply its verdict) → ML jailbreak/PII classifiers.
2. Authentication and rate limiting stages; a shared-store variant for fleets.
3. Prompt sanitization stage (normalization, control/bidi characters, length) reusing the splice primitive.
4. Shadow mode per policy, for rolling out security policies safely.
5. Façade stage: one video/image API for clients, mapped onto the media server and Dynamo shapes.
6. Multipart-aware enhancement of `/i2v/upload`.
7. In-process mode: pluggable terminal, `tower::Layer` adapter, and the small tt-dynamo patch.
8. Thread-per-core runtime option.
