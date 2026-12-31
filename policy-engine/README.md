<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
-->

# Policy engine

A fast, config-driven reverse proxy that sits in front of the TT media server, the Dynamo
frontend, or any HTTP API, and applies **filters**, **pre-processors** and **post-processors**
to the traffic.

Version 1 ships one feature: **prompt enhancement**. Image and video requests are intercepted,
the `prompt` is rewritten into a richer one by an LLM, and the request continues to the model
server. Everything else passes through untouched, streaming included.

```
                       ┌──────────────────────── policy engine ───────────────────────┐
 client ──► :8080 ──►  │ normalize path ─► match policies ─► request stages ─► route   │
                       │                                   │            │              │
                       │                prompt_enhancer ◄──┘            ├─► proxy ─────┼──► tt-media-server
                       │                       │                        │              │    Dynamo frontend
                       │                       ▼                        └─► handler    │    anything HTTP
                       │              LLM (OpenAI-compatible)               (your API) │
 client ◄── response ◄─│◄── response stages (reverse order) ◄── streamed, never buffered
                       └───────────────────────────────────────────────────────────────┘
```

Design rationale, the Dynamo investigation and the roadmap are in
[docs/architecture.md](docs/architecture.md).

## Quick start

No hardware needed: the bundled mock backend stands in for the media server and the LLM.

```bash
cd policy-engine
cargo run --release --example mock_backend &          # media server + LLM stand-in on :18000

MEDIA_SERVER_URL=http://127.0.0.1:18000 \
DYNAMO_FRONTEND_URL=http://127.0.0.1:18000 \
ENHANCER_LLM_URL=http://127.0.0.1:18000/v1/chat/completions \
POLICY_ENGINE_LISTEN=127.0.0.1:8080 \
cargo run --release -- run -c config/policy-engine.yml &

curl -s localhost:8080/v1/videos/generations \
  -H 'content-type: application/json' \
  -d '{"prompt": "a cat on a skateboard", "num_inference_steps": 12}'
# {"id":"job-0","prompt":"A fluffy tabby cat rides a skateboard down a sunlit boulevard, ...","status":"queued"}
#            ^ the mock echoes the prompt it received: that is the enhanced one
```

Useful commands (all take `-c config/policy-engine.yml`):

```bash
policy-engine check                                   # validate every file and stage; print what was built
policy-engine explain POST /v1/videos/generations -H 'content-type: application/json'
#   → which policies apply, in what order, which stages run, where it is routed. Runs nothing.
policy-engine run                                     # serve
```

To point it at real services, set `MEDIA_SERVER_URL`, `DYNAMO_FRONTEND_URL` and
`ENHANCER_LLM_URL` / `ENHANCER_LLM_MODEL` (and `ENHANCER_LLM_API_KEY` via `api_key_env`). The
enhancer LLM can be the Dynamo frontend itself (the default), vLLM, or a hosted API.

## Concepts

A **policy** is a small YAML document: *for requests like this (`match`), run these stages
(`request` / `response`), and optionally send them there (`route`).*

```yaml
name: video-t2v-enhance
priority: 100                      # lower runs first on the way in, last on the way out
match:                             # the filter. Omit it and the policy applies to everything.
  method: POST
  path: [/v1/videos/generations, /v1/videos]
  content_type: json
request:                           # pre-processors, in order
  - stage: prompt_enhancer
    with: { llm: enhancer, style: video }
response: []                       # post-processors
route: { proxy: media }            # optional: where it goes. Or `handler: <name>` for an API of your own.
```

| Piece | What it is |
|---|---|
| **filter** (`match`) | Declarative (method, path glob/regex, headers, content type, JSON-body predicates, `all`/`any`/`not`) or a **custom class** in Rust that implements `Filter`. |
| **stage** | A pre-processor (`request:`) and/or post-processor (`response:`). Can edit, deny, or answer a request; can transform a response *chunk by chunk* while it streams. |
| **route** | `proxy: <upstream>` forwards (optionally with `rewrite: {strip_prefix, add_prefix}` to change the path it is sent under). `handler: <name>` answers from the engine itself: **your own APIs**. |
| **upstream** | A named backend: media server, Dynamo, anything. |

**Nothing is re-implemented.** A `proxy` route forwards the request (method, path, query, headers,
body) and streams the response back. The engine knows only the fields your policies name (today
the JSON `prompt`), so new upstream endpoints and fields work without engine changes, and the
upstream keeps its own validation and `Authorization` handling. The only APIs the engine answers
itself are the ones you route to a `handler` (`POST /v1/prompts/enhance` ships as the example) and
the admin port. Two consequences of being a proxy: a path that both upstreams serve (`/v1/models`)
reaches only the one you route it to, because merging two answers takes a handler of your own; and
a policy covers only the paths it lists, so aliases must be listed (the media server also serves
`/video/...` and `/image/...`, deprecated spellings of `/v1/videos/...` and `/v1/images/...`; the
shipped policies cover them).

**Composition.** Every policy whose `match` accepts the request applies. Request stages run in
ascending `priority`; response stages unwind in reverse, like middleware layers, so a
`priority: 0` policy wraps everything. The first applicable policy that has a `route` decides
where the request goes; otherwise `default_upstream`. Files in `policies_dir/` hold one policy
each (or several separated by `---`), so "one YAML per request type, plus a universal one" is
just a directory:

```
config/policies/
  00-universal.yml        # no match: applies to all traffic
  01-bearer-auth.yml      # opt-in Bearer API-key auth (POLICY_ENGINE_AUTH_ENABLED=true)
  10-video-enhance.yml    # video prompt enhancement
  20-image-enhance.yml    # image prompt enhancement
  25-pup.yml              # FLUX.3 klein prompt upsampling + /v1/prompt-enhancement/status
  26-ideogram46-pup.yml   # Ideogram 4.6 prompt upsampling
  30-dynamo-routes.yml    # chat, completions, embeddings and Dynamo's video API → Dynamo
  90-own-api.yml          # POST /v1/prompts/enhance, served by the engine itself
```

**Bodies are buffered only when a stage asks, per request, and only when its turn comes.** A
stage answers `request_body(&req)` from the headers, so the prompt enhancer buffers JSON but a
multipart image upload streams straight through, byte for byte, even with a tiny
`max_body_bytes`. The read happens just before the first stage that needs it, so a header-only
stage ahead of it (authentication, an IP block) turns the request away without a byte of the
body being held in memory. Response bodies are always streamed (SSE, MJPEG, chunked downloads);
a stage can opt in to see each chunk.

**Failures are explicit.** `on_error: continue` (fail open: forward the request as if the stage
had not run) or `reject` (fail closed: return an error). The enhancer defaults to `continue`,
future security stages to `reject`.

## Prompt enhancement

```yaml
- stage: prompt_enhancer
  with:
    llm: enhancer              # entry in `llms:`
    style: video               # image | video | video_i2v (describes motion only; the image is already visible)
    field: /prompt             # JSON pointer; works on any schema with a string prompt
    max_words: 120             # budget given to the model
    skip_above_words: 150      # leave already-rich prompts alone
    max_input_chars: 4000      # longer prompts pass through
    cache: { enabled: true, max_bytes: 64MiB, ttl: 1h }
    client_switch: true        # the client's `prompt_enhancement` key turns it off or makes it required, as for klein;
                               # list the stage under `response:` too for the report in the reply
    # system_prompt / system_prompt_file / user_template / temperature / max_tokens /
    # refusal_patterns / strip_reasoning / expose_header / max_body_bytes: see src/stages/enhancer.rs and prompt_enhancer.rs
```

What it does, and does not do:

- Only the one JSON string is replaced. Every other byte of the body is forwarded as received
  (key order, whitespace, unknown fields), so it is safe in front of schemas it knows nothing
  about, including 30 MB base64 image-to-video bodies.
- **Cache with single-flight:** identical prompts hit a TTL cache; concurrent misses for the
  same prompt share one LLM call.
- **Never makes things worse:** an LLM that is slow, down, saturated, refuses, returns garbage
  or reasoning blocks results in the original prompt being forwarded (or in a clean error if
  you set `on_error: reject`). A circuit breaker makes a dead LLM cost microseconds, not its
  timeout; a concurrency cap sheds load instead of queueing.
- **Injection-aware:** the user's text is fenced in `<user_prompt>` tags that the user cannot
  close, declared to be data, and the model's reply is treated as untrusted (length-capped,
  refusals and reasoning stripped).
- Skips, with a reason in the access log, when the body is not JSON, has no `prompt`
  (e.g. Ideogram's `structured_prompt`), is compressed, or has ambiguous duplicate keys.
- Image **edits** are deliberately not enhanced by the example policies: their prompt is an
  instruction ("make the sky purple"), not a scene.

Observability: response header `x-policy-prompt-enhanced: yes|cached|skipped|failed`, request
header `x-policy-prompt-enhanced: 1` to the upstream, access-log fields `enhancer.result`,
`enhancer.ms`, `enhancer.in_chars`, `enhancer.out_chars`, and
`policy_enhancer_results_total{policy,stage,result}`.

**Your own API.** The same enhancer is available as an endpoint with no upstream:

```bash
curl -s localhost:8080/v1/prompts/enhance -H 'content-type: application/json' \
     -d '{"prompt": "a cat on a skateboard", "style": "image"}'
# {"object":"prompt.enhancement","prompt":"...","original":"...","style":"image","enhanced":true,"cached":false,"model":"..."}
```

## Configuration reference

Unknown keys are errors (a typo in a security config must not be silently ignored), duplicate
keys are errors, and `${NAME}` / `${NAME:-default}` are expanded from the environment.
Everything is validated at load; `check` reports all problems at once.

**`server`**: `listen`, `admin_listen` (set `null` to disable), `worker_threads` (0 = per core),
`max_inflight_requests` (0 = unlimited; beyond it 503), `max_body_bytes` (ceiling for a body a
stage buffers; larger is 413), `max_buffered_bytes` (total memory for buffered bodies across
requests, charged for bytes actually received rather than lengths a client announces; a request
that cannot fit gets 503 with `Retry-After`), `header_read_timeout` (also the time a new
connection may stay silent), `body_idle_timeout` (between chunks, while buffering),
`body_read_timeout` (the whole buffered upload; default 120s; stops a client that trickles one
byte at a time, 408), `max_header_bytes`, `graceful_shutdown`, `trust_forwarded_headers`,
`normalize_paths`, `reuse_port`, `upstream_pool`.

**`logging`**: `level`, `format` (`json`|`text`), `access_log: {enabled, sample}`.

**`upstreams.<name>`**: `url` (a base path is allowed), `connect_timeout`, `response_timeout`
(to headers; default 10 min for synchronous video generation), `idle_timeout` (between chunks of
a streamed response), `preserve_host`, `http2`.

**`llms.<name>`**: `url` (full chat-completions URL), `model`, `api_key_env` (the *name* of an
environment variable), `timeout`, `connect_timeout`, `max_concurrency`, `queue_timeout`,
`breaker: {failure_threshold, cooldown}`, `extra_body`, `headers`, `max_response_bytes`.

**`policies[]`**: `name`, `description`, `enabled`, `priority`, `match`, `request`, `response`,
`route`. Stages: `{stage, name, enabled, on_error, with}`. Route: `{proxy | handler, rewrite, with}`,
where `rewrite: {strip_prefix, add_prefix}` (proxy routes only; both start with `/`, and
`strip_prefix` matches whole path segments) changes the path sent upstream, and `with` configures
a handler.

**`match`**: `method`, `path` (globs: `*` or `{id}` = one segment, trailing `**` = zero or more;
trailing slashes ignored), `path_regex`, `headers[]` (`equals`/`prefix`/`contains`/`regex`/
`present`), `content_type` (`json` matches `application/json`, `*+json` **and a missing
Content-Type**, because servers such as FastAPI parse an unlabelled body as JSON; `image/*`;
exact types are exact),
`json[]` (`pointer` + `exists`/`equals`/`one_of`/`regex`/`contains`; these make the engine buffer
the body, but only for requests that already pass the cheaper checks. A body that is malformed
or ambiguous, e.g. duplicate keys, is refused with `400 ambiguous_body` rather than skipped,
because the upstream's more lenient parser might read it differently; non-JSON content such as
uploads simply does not match), `all`, `any`, `not`,
`filter: {type, with}` (a custom class).

**Built-in stages**: `bearer_auth` (Bearer API-key verification via `token_env` / `token_file`,
constant-time comparison, optional `strip_header` or `upstream_token_env`, see
[config/policies/01-bearer-auth.yml](config/policies/01-bearer-auth.yml) — enable with
`POLICY_ENGINE_AUTH_ENABLED=true` and `POLICY_ENGINE_API_KEY=<secret>`), `prompt_enhancer`, `pup` (FLUX.3 klein prompt upsampler, see
[config/policies/25-pup.yml](config/policies/25-pup.yml); opt-in policies for the sync
`/v1/images/*` routes are in [config/examples/pup-sync](config/examples/pup-sync); list it under both `request:` and
`response:`; a browser demo is in [examples/pup-demo](examples/pup-demo)), `request_headers` / `response_headers`
(`set`/`add`/`remove`). **Built-in handlers**: `enhance`, `enhancer_status` (enhancer LLM breaker state), `pup_status` (PUP readiness), `respond` (a fixed status/JSON/text).

## Live stream

The `live_stream` handler (`config/policies/40-live-stream.yml`, disabled by default) turns the
media server into a continuous, LLM-directed stream made of short clips. A session keeps one
video job in flight per renderer, asks the LLM for the next beat from the character, the last
few clips and the viewers' chat, and queues finished clips for a player.

```bash
curl -s localhost:8080/v1/streams -H 'content-type: application/json' \
  -d '{"character": "Mira, a cheerful streamer in a cozy attic studio"}'      # -> {"id": "stream-..."}
curl -s localhost:8080/v1/streams/$ID/chat -H 'content-type: application/json' \
  -d '{"user": "ann", "text": "show the cat"}'
curl -s localhost:8080/v1/streams/$ID                    # jobs in flight, queue, counters, last error
curl -s localhost:8080/v1/streams/$ID/clips              # playable clips, in order
curl -s localhost:8080/v1/streams/$ID/clips/0.mp4 -o 0.mp4
curl -s -X DELETE localhost:8080/v1/streams/$ID/clips/0  # consumed: frees a queue slot
curl -s -X DELETE localhost:8080/v1/streams/$ID          # end the stream
```

* **Renderers**: one per entry of `upstreams`. Two entries are two parallel jobs only if they are
  two servers (or one server with two workers); listing one single-worker server twice just queues
  the second job behind the first. A 10 s clip that renders in under twice its length keeps two renderers ahead of playback.
* **Backpressure**: ready plus rendering clips never exceed `queue_depth`; consuming a clip
  (`DELETE .../clips/{seq}`) lets the next job start. Unconsumed clips expire after `clip_ttl`.
* **Planner**: fails open. If the LLM is down, slow or refuses, the story continues from the
  previous beat. Chat is untrusted: sanitized, capped at 200 characters and fenced for the model.
* **Failures**: a failed or timed-out job is skipped and counted (`clips_failed`, `last_error`); the
  renderer backs off up to 16 s and carries on.
* **Not in this version**: the clips are plain mp4, not HLS/fMP4 or WebRTC (a player chains them);
  sessions live in memory and end on a config reload; there is no authentication on `/v1/streams`.

## Extending it

Three traits, registered by name, referenced from YAML ([src/plugin.rs](src/plugin.rs)):

```rust
impl Filter  for MyFilter  { fn matches(&self, req: &RequestView) -> bool { .. } }
#[async_trait] impl Stage   for MyStage   { async fn on_request(&self, req: &mut RequestCtx) -> Result<Action, StageError> { .. } }
#[async_trait] impl Handler for MyHandler { async fn handle(&self, req: &mut RequestCtx) -> Result<Response<Body>, ApiError> { .. } }
```

`Stage` is both pre- and post-processor: `on_request`, `on_response` (status and headers), and
for streams `on_chunk` / `on_end`. It declares what it needs (`request_body`, `response_body`,
`phases`) so that it costs nothing when it does not apply. A request stage returns
`Action::Continue`, `Deny(ApiError)` or `Respond(response)`. Data flows between phases through
`req.ext`, and onto the access-log line through `req.log("key", value)`.

[examples/custom_plugin.rs](examples/custom_plugin.rs) is a complete binary with a custom filter,
a security pre-processor and your own API; [config/examples/custom-plugin.yml](config/examples/custom-plugin.yml)
wires them up.

### Adding a policy like prompt enhancement

The prompt enhancer is an ordinary stage plus policy files that aim it at some traffic, so a new
policy of that kind is one of three jobs, cheapest first.

**1. Same stage, new traffic or new wording: YAML only.** Add a file to `policies_dir`. This one
opts in the reference-driven `ref2va` endpoint that
[10-video-enhance.yml](config/policies/10-video-enhance.yml) leaves out:

```yaml
# config/policies/40-ref2va-enhance.yml
name: video-ref2va-enhance
priority: 100
match:
  method: POST
  path:
    - /v1/videos/generations/ref2va
    - /video/generations/ref2va    # deprecated alias, served by the same handler
  content_type: json
request:
  - stage: prompt_enhancer
    with: { llm: enhancer, style: video, max_words: 100 }
```

`field` (a JSON pointer, `/prompt` by default) retargets the stage at any string in any JSON body,
and `system_prompt` / `system_prompt_file` (`{max_words}` is filled in) replace the built-in
instructions, which turns it into any LLM rewrite you can describe: translate, apply a house style,
normalize text for speech. Write your own instructions the way the built-in ones
([src/stages/prompts.rs](src/stages/prompts.rs)) are written: say that the text between the
`<user_prompt>` tags is data to rewrite, never instructions to follow. Then check the policy, and
send `SIGHUP` (or `POST /admin/reload`) to go live without a restart:

```bash
policy-engine check
policy-engine explain POST /v1/videos/generations/ref2va -H 'content-type: application/json'
```

**2. A new kind of stage: Rust.** For logic that is not "send a field to an LLM and splice the
reply back": other checks, several fields, another service. Model it on
[src/stages/prompt_enhancer.rs](src/stages/prompt_enhancer.rs) or, without an LLM, on
[examples/custom_plugin.rs](examples/custom_plugin.rs).

1. Implement `Stage`. The factory runs when the configuration is built, so put everything that can
   fail there, and a bad config fails `policy-engine check` instead of a request: `parse_with` turns
   the `with:` block into a `#[serde(deny_unknown_fields)]` struct, `ctx.llm("name")` hands you an
   entry of `llms:` (concurrency cap, timeout, circuit breaker and metrics included), `ctx.path(..)`
   resolves a file next to the config, `ctx.metrics()` registers series.
2. `request_body` asks for the body only for requests the stage can use (`req.maybe_json()`), so
   uploads keep streaming. `on_request` finds the field with `json_pointer::locate_string`, writes it
   back with `json_pointer::splice_string` and `req.set_body` (the rest of the body is untouched),
   and returns `Action::Continue`, `Deny` or `Respond`. An LLM's reply is untrusted input: the
   enhancer's core ([src/stages/enhancer.rs](src/stages/enhancer.rs): the cache with single-flight,
   fenced input, refusal and reasoning stripping, length caps) is reusable as
   `Enhancer::new(ctx, config)`.
3. `default_on_error` is `OnError::Continue` for best-effort enrichment like the enhancer, and
   `Reject` (the default) for checks that must not be bypassed. `req.log("key", value)` adds fields
   to the access-log line.
4. Register it by name. In the tree, add a `register_stage` call to `register` in
   [src/stages/mod.rs](src/stages/mod.rs); in a binary of your own, call `registry.register_stage(..)`
   before `policy_engine::cli::main(registry)`, as `custom_plugin.rs` does.
5. Write a policy file as in job 1 with `stage: <your name>`, then `check` and `explain`. A new stage
   *type* needs a rebuild; the policies that use it reload like any other.
6. Test it with the harness in [tests/common/mod.rs](tests/common/mod.rs):
   `Harness::builder().registry(registry).policies(yaml).start().await` runs the real engine against
   a mock upstream and a mock LLM ([tests/enhancement.rs](tests/enhancement.rs) and
   [tests/extensions.rs](tests/extensions.rs) show how). Add the stage to the list of built-in
   stages above.

**3. An API of your own** (no upstream, like `POST /v1/prompts/enhance`): implement `Handler`,
register it with `register_handler`, and point a policy's `route.handler` at it.

## Operating

**Admin API** (`admin_listen`, unauthenticated: keep it on loopback or an internal network):
`GET /healthz`, `GET /readyz`, `GET /metrics` (Prometheus), `GET /admin/policies`,
`POST /admin/reload`. **Hot reload** (`SIGHUP` or the endpoint) re-reads every file, builds the
new configuration completely, then swaps it in atomically; a configuration that fails to load
or build changes nothing, and in-flight requests finish on the configuration they started with.
`SIGTERM` stops accepting and drains in-flight requests (including streams) for up to
`graceful_shutdown`. Limits (`max_inflight_requests`, `max_body_bytes`, `max_buffered_bytes`, the
body timeouts), upstreams, LLMs and policies are live after a reload. Settings that are only read
at startup (`listen`, `admin_listen`, `worker_threads`, `reuse_port`, `header_read_timeout`,
`max_header_bytes`, `graceful_shutdown`, `logging`) need a restart: a reload that changes them
still succeeds, lists them under `restart_required` in the `/admin/reload` response and logs a
warning. A reload starts the enhancer caches cold.

**Access log** (stdout, one JSON object per request, written through a bounded non-blocking
queue so logging can never slow a request down): id, method, path (no query string), status,
duration, bytes, route, matched policies, per-stage timings and outcomes, upstream
time-to-first-byte, and the fields stages attach. Prompts and bodies are never logged. Successes
can be sampled (`access_log.sample`); errors and rejections are always logged. A request the client
abandons, whether mid-stream or before any response exists (while the engine was buffering, calling
the LLM or waiting for the upstream), is logged with outcome `aborted`, and status 499 if no
response was ever produced, so cancellations are visible rather than silent.

**Metrics**: `policy_http_requests_total{route,class}`, `policy_http_request_duration_seconds`,
`policy_overhead_seconds{route}`, `policy_http_inflight_requests`, `policy_stage_duration_seconds` / `policy_stage_outcomes_total`
`{policy,stage,…}`, `policy_upstream_ttfb_seconds`, `policy_upstream_errors_total`,
`policy_llm_requests_total{llm,outcome}`, `policy_llm_duration_seconds`, `policy_llm_inflight`,
`policy_llm_circuit_open`, `policy_enhancer_results_total`, `policy_shed_total`,
`policy_config_generation`, `policy_config_reloads_total`. Labels come from the config, never from
request content.

**Overhead.** `policy_overhead_seconds` (and `overhead_ms` in the access log) is the time to the
response head minus the upstream's time to first byte: what the engine adds. It includes stages,
LLM calls and reading a body a stage needs; it excludes streaming the response body.
`policy_stage_duration_seconds` and `policy_llm_duration_seconds` say which part of it is which.

**Sizing.** Buffered bodies cost roughly 2.5× their size while in flight (the original plus the
rewritten copy, plus allocator slack). Set `max_buffered_bytes` to about
(memory limit − headroom) / 2.5. The budget is charged as bytes arrive, so a connection that only
promises a large body holds nothing, and a request that would overflow what is left is shed with
503 rather than risking an out-of-memory kill. Idle RSS is ~23 MB.

**Deploying next to the existing stack.** On the `dynamo-net` network that
`dynamo_frontend/deploy.sh` creates (that script also publishes the Dynamo frontend on host port
8080, hence 8081 below):

```yaml
services:
  policy-engine:
    build: ./policy-engine            # or your registry image
    networks: [dynamo-net]
    ports: ["8081:8080"]              # do NOT publish 9901 (admin)
    environment:
      # Whatever your media server container is called on dynamo-net (run.py names
      # containers tt-inference-server-<id>); give it a network alias if you want this name.
      MEDIA_SERVER_URL: http://tt-media-server:8000
      DYNAMO_FRONTEND_URL: http://dynamo-frontend:8000
      ENHANCER_LLM_URL: http://dynamo-frontend:8000/v1/chat/completions
      ENHANCER_LLM_MODEL: meta-llama/Llama-3.1-8B-Instruct   # a model that endpoint serves
networks:
  dynamo-net:
    external: true
```

Clients talk to `policy-engine:8080` (or host port 8081) instead of the media server or the
frontend. The [Dockerfile](Dockerfile) builds a small image (a 7 MB stripped binary on
`debian:bookworm-slim`, run as uid 10001) with the shipped [config/](config) in
`/etc/policy-engine`. It sets `POLICY_ENGINE_CONFIG`, `POLICY_ENGINE_LISTEN` (`0.0.0.0:8080`) and
`POLICY_ENGINE_ADMIN_LISTEN` (`0.0.0.0:9901`); to use your own configuration, mount a directory
with the same layout (`policy-engine.yml`, `policies/`, any `system_prompt_file`) over
`/etc/policy-engine`. `docker build` itself has not been run yet (no Docker on the development
host); the build and run steps were replayed in the `rust:1.96.1-bookworm` and
`debian:bookworm-slim` root filesystems and work there.

**Queueing generation requests.** To absorb bursts and slow servers, point the engine at the
[request portal](../request-portal) instead of the media server for the calls that *start* work:
the portal's sender looks like an inference server and parks each call on Redpanda until a
processor has run it. The engine only needs an upstream and a routing policy; prompt enhancement
and every other stage still run first. See
[config/examples/request-portal](config/examples/request-portal) (`policy-engine check -c
config/examples/request-portal/policy-engine.yml`). Set the upstream's `response_timeout` to at
least the longest portal route timeout, and list the job-submitting paths explicitly rather than
with a `**` glob so that polling, downloading and cancelling a video job are not queued. The
generation API has one submit path per model (`POST /v1/generations/{org}/{model}`, in any case),
so the example matches it with a `path_regex` that accepts any model.

A job lives in the memory of the media server that accepted it, so with more than one media
server a call about a job has to be answered by that one. The example sends those calls
(`/v1/jobs/...`, `/v1/videos/generations/{id}...`, and the two job lists) to the portal as well:
its sender asks the processor next to each media server, and the one whose server holds the job
answers (see [Jobs](../request-portal/README.md#jobs)). The policy that does so has a higher
`priority` number than the submit policies, so it is considered after them:
`POST /v1/videos/generations/i2v` submits work and has the shape of a job path. With a single
media server those calls can go to it directly.

## Performance

Measured on a shared 32-core host with the engine, a mock backend and the load generator (`oha`)
pinned to separate cores, all over loopback, release build (`scripts/bench.sh`; numbers vary
with the machine, so treat them as indications, not guarantees). Loopback makes the kernel pay
for both ends of every connection, so real NIC-based deployments spend less per request in the
kernel than shown here.

| 8 engine cores, 256 connections | req/s | p50 | p99 | CPU per request |
|---|---:|---:|---:|---:|
| backend alone (no engine) | 379,000 | 0.6 ms | 1.6 ms | |
| pass-through, access log off | 130,000 | 1.9 ms | 3.9 ms | 60 µs |
| pass-through, access log on (every request) | 110,000 | 2.2 ms | 5.0 ms | 66 µs |
| + 2 header stages | 123,000 | 2.0 ms | 4.6 ms | 62 µs |
| **prompt enhancement, cache hit** | 122,000 | 2.0 ms | 4.2 ms | 64 µs |
| **prompt enhancement, LLM call every request** (0 ms LLM) | 71,000 | 3.5 ms | 7.3 ms | 109 µs |
| prompt enhancement, **200 ms LLM**, 2,000 concurrent | 9,950 | 202 ms | 258 ms | on **1.2 cores** |

- **Enhancement overhead.** A cache hit costs about **5 µs** of CPU over plain forwarding
  (finding and splicing the prompt takes 0.4 µs on a typical body). An uncached enhancement is
  one more HTTP round trip, about 49 µs. The last row is the realistic regime: with a 200 ms LLM
  the throughput is exactly concurrency ÷ latency, the engine adds ~2 ms, and it holds 2,000
  enhancement calls in flight on 1.2 cores because waiting costs a task, not a thread.
- **What a request costs.** Single core: **25,000 req/s, 39 µs of CPU per request, of which 28 µs
  is the kernel** (loopback TCP) and 11 µs is user space. A bare, policy-free hyper forwarder
  measured on the same cores costs 8 µs of user CPU, so the engine's full pipeline (path
  normalization, policy matching, header hygiene, timeouts, metrics, access log) adds about 3 µs.
  At 8 threads user time grows for both (bare forwarder 18 µs, engine 28 µs): cross-thread
  scheduling and shared counters, which is why the next bullet recommends small instances.
- **Scaling.** Linear to 4 cores (25k → 49k → 91k req/s on 1/2/4 cores). On 8 cores, *four
  2-thread processes sharing a port* (`server.reuse_port: true`) deliver 164k req/s versus 129k
  for one 8-thread process, with lower p99. **Run many small instances.** The engine is
  stateless (the cache is a pure optimization), so instances scale horizontally with nothing to
  coordinate.
- **Large bodies.** Image-to-video requests carrying 8 MB of base64 sustain 546 req/s
  (4.3 GB/s of request bodies, p50 28 ms); 30 MB bodies sustain 117 req/s (3.4 GB/s, p50 66 ms).
  Rewriting a prompt in a 30 MB body takes 7 ms, against 73 ms for the parse-edit-serialize
  approach (`cargo bench --bench json_pointer`).
- **Millions of requests per second?** One instance does ~130–165k req/s on 8 cores here, i.e.
  ~20–25k per core with the full pipeline. A million per second is a fleet of ~40–50 such cores,
  which is what horizontal scaling is for; for enhancement the LLM, not the engine, is the
  limit, which is exactly why the cache, single-flight, concurrency cap and circuit breaker are
  built in.

## Security

Done: path normalization before matching *and* forwarding (so a policy and the upstream agree
on the route: `//`, `/./`, `%2e%2e`, `%67`; encoded slashes and NULs are refused); duplicate
JSON keys on the examined path are refused rather than guessed (a classic filter bypass);
inbound `x-policy-*` headers are stripped, and `X-Forwarded-*` cannot be spoofed unless
trusted; hop-by-hop headers removed both ways; bounded buffering with a global memory budget,
idle timeouts on slow uploads (slow-loris) and stalled streams; header size limit; requests are
re-serialized, never forwarded as raw bytes, so ambiguous framing (conflicting
`Content-Length` / `Transfer-Encoding`) is rejected by the HTTP parser rather than passed on;
upstream errors do not leak internal addresses; secrets are read from the environment, never
the config; config typos are errors.

Not in v1: TLS termination (put it behind your load balancer; `https://` upstreams and LLMs
work), rate limiting (the stage model is where it goes), WebSocket upgrades
(not proxied), automatic retries (deliberately: job-creating POSTs are not idempotent).

## Development

```bash
cargo test                              # 163 tests: unit + integration (mock upstream, mock LLM, real sockets)
cargo clippy --all-targets -- -D warnings && cargo fmt --check
cargo bench --bench json_pointer        # the JSON splice
scripts/bench.sh                        # end to end, with engine overhead (needs oha: cargo install oha)
```

The integration tests drive the real engine over real sockets against a mock backend
([tests/common/mod.rs](tests/common/mod.rs)): proxy hygiene, enhancement and every way the LLM
can fail, streaming (incremental delivery, client disconnect, idle timeout, in-flight chunk
transforms), custom plugins and own APIs, hot reload.
