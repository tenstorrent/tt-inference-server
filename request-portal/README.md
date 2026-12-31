<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
-->

# Request portal

The sender accepts HTTP requests from the [policy engine](../policy-engine). It
publishes each submission to a RabbitMQ quorum queue and keeps the HTTP request
open until the matching completion or timeout. Processors in different data
centers share the queue. Each pulls work when a compatible local inference
server has capacity.

```text
Policy engine → Sender → RabbitMQ task queue → Processor → Inference server
                  ↑                                │
                  └──── exclusive reply queue ─────┘
```

**Migration.** RabbitMQ is the only supported broker. Drain existing Kafka work
before upgrading. Use a fresh vhost and journal directory. See [AMQPS setup
and provisioning](RABBITMQ.md) and [architecture](docs/architecture.md).

For exhausted submissions, see [controlled dead-letter replay](DLQ_REPLAY.md).
The optional worker is disabled by default. Recovery requires a shared
[retry journal](RETRY_JOURNAL.md) and explicit upstream deduplication support.

## Quick start

### With Docker

Both examples require an isolated RabbitMQ vhost. Supply `REQUEST_PORTAL_AMQPS_URL`
through your environment. The default configuration uses server-authenticated TLS.
For private CAs or client certificates, mount the files and configure `rabbitmq.tls`
as in [the mTLS example](config/rabbitmq.yml). Compose starts two mock inference
servers and processors sharing a named journal volume. The broker runs separately.

```bash
cd request-portal
docker compose up --build -d

curl -s localhost:8090/v1/images/generations \
     -H 'content-type: application/json' -d '{"prompt": "a cat on a skateboard"}'
# The mock responds after about 200 ms.

curl -s localhost:8090/v1/images/generations -H 'x-priority: high' \
     -H 'content-type: application/json' -d '{"prompt": "urgent"}'      # the priority lane
curl -s localhost:9902/metrics | grep -E 'portal_sender_(overhead|queue|exec)_seconds_(sum|count)'

# a job lives on the server that accepted it; a call about it is answered by that server
id=$(curl -s localhost:8090/v1/generations/demo/video -H 'content-type: application/json' \
     -d '{"prompt": "a cat"}' | sed 's/.*"id":"\([^"]*\)".*/\1/')
curl -si localhost:8090/v1/jobs/$id | grep -iE '^HTTP|x-mock-replica'    # which server answered
curl -s  localhost:8090/v1/jobs                                         # both servers' jobs, joined
```

To use your own inference server, point the processor next to it at it with `MEDIA_SERVER_URL`
and drop the mock.

### Without Docker

Create a private writable directory at `processor.retry_journal_dir` first.
For a local run, set this to a temporary absolute path in the YAML file.

```bash
cd request-portal
export MEDIA_SERVER_URL=http://127.0.0.1:18000
cargo build --release
cargo run --release --example mock_inference -- --delay-ms 200 &   # a stand-in inference server on :18000

target/release/request-portal check                     # validate config/request-portal.yml
target/release/request-portal topics create
target/release/request-portal processor &
target/release/request-portal sender &                  # listens on :8090, admin on :9902

curl -s localhost:8090/v1/images/generations -H 'content-type: application/json' -d '{"prompt": "a cat"}'
target/release/request-portal explain POST /v1/images/generations -H 'x-priority: high'
#   → [0] image-priority  MATCHES ... topic: request-portal.image-priority
```

Useful commands (all take `-c config/request-portal.yml`, the default, or `REQUEST_PORTAL_CONFIG`):

```bash
request-portal check [--mode sender|processor|both] [--print]   # validate; print what it builds (secrets shown as <redacted>)
request-portal explain POST /v1/images/generations -H 'x-priority: high'   # which route, which topic; runs nothing
request-portal topics create        # declare exchange, queues and bindings
request-portal topics list          # passively check declarations and report ready counts
request-portal sender | processor [--topics request-portal.image,request-portal.image-priority]
```

## How a request flows

1. The sender chooses a route, records a pending UUID and publishes a request
   envelope with the original deadline. It waits for a publisher confirm.
2. Each server worker checks `GET /tt-liveness`, acquires a per-queue slot and
   pulls a single task. A busy worker leaves work available to other sites.
3. The processor validates the envelope, checks the deadline and journal, and
   forwards the HTTP call to its server. A `202` ends the submission while
   asynchronous generation continues on that server.
4. The processor publishes the completion with the sender's routing key.
   The sender matches the UUID to the waiting HTTP request. A broker confirm
   alone cannot establish that the caller received an answer.

The caller sees extra response headers: `x-portal-id`, `x-portal-queue-ms`, `x-portal-exec-ms`.

## Concepts

### Topics

`topics:` in the config is the list of queues a deployment supports. Routes can only point at
one of them, processors drain these, and `request-portal topics create` provisions them. The
shipped names (`request-portal.image`, `request-portal.image-priority`, `request-portal.video`)
share a prefix with the completions topic (`request-portal.completions`), so they are
distinct on a shared RabbitMQ cluster.
The short names below are `image`, `image-priority` and `video`.

```yaml
topics:
  request-portal.image:          { upstream: media, concurrency: 8,  max_message_bytes: 64MiB }
  request-portal.image-priority: { upstream: media, concurrency: 4,  max_message_bytes: 64MiB }
  request-portal.video:          { upstream: media, concurrency: 2,  max_message_bytes: 64MiB, request_timeout: 5m }
```

Size both the HTTP limits and `rabbitmq.max_message_size` for your workload.
The latter defaults to 16 MiB including framing. It must fit the broker limit.
A larger `max_message_bytes` on a route's topic cannot override either limit.

### Routes

The mapping from an API to a topic, first match wins, same vocabulary as the policy engine's
`match:` (method, path globs, header predicates):

```yaml
routes:
  - name: image-priority
    match: { method: POST, path: ['/v1/images/**', '/image/**'], headers: [{ name: x-priority, equals: high }] }
    topic: request-portal.image-priority
  - name: images
    match: { method: POST, path: ['/v1/images/**', '/image/**'] }
    topic: request-portal.image
  - name: videos
    match: { method: POST, path: ['/v1/videos/**', '/video/**'] }
    topic: request-portal.video
    timeout: 5m                # how long this route's callers wait for a result (the default, sender.request_timeout)
  # The generation API, POST /v1/generations/{org}/{model}: the model is the only thing that
  # says image or video, so the image models are listed (any case) and the rest are videos.
  - name: generations-image-priority
    match:
      method: POST
      path_regex: &image_models '(?i)^/v1/generations/(black-forest-labs/flux|ideogram-ai/ideogram|qwen/qwen-image)[^/]*/?$'
      headers: [{ name: x-priority, equals: high }]
    topic: request-portal.image-priority
  - name: generations-images
    match: { method: POST, path_regex: *image_models }
    topic: request-portal.image
  - name: generations-videos
    match: { method: POST, path_regex: '(?i)^/v1/generations/[^/]+/[^/]+/?$' }
    topic: request-portal.video
```

Path globs: `*` or `{id}` is one segment, a trailing `**` is zero or more; `path_regex` is a
[Rust regex](https://docs.rs/regex) on the path (start it with `(?i)` to ignore case, as the
media server does for `/v1/generations/` paths). (In a YAML flow list, quote a glob that contains
braces: `['/a/{id}/c']`.) A request no route accepts is answered `404` `no_route` and never
queued; there is no implicit default. `request-portal explain` shows the verdict of every route
for a request.

Only calls that *submit* work are routed: polling a job (`GET /v1/jobs/{id}`), downloading its
output and cancelling it are other paths, which are not queued (behind a backlog, a cancel would
arrive after the job it meant to stop). They are [job calls](#jobs). A route must not take them:
match the submit paths by name, not with `/v1/videos/**`. A new image model needs its family
added to the image regex, or its submits land on the video topic.

### Lanes

Each lane is a separate queue. The name `image-priority` carries no broker
priority. Workers rotate among eligible queues. For dedicated capacity, start
processors with `--topics` and give them the corresponding inference servers.
Use a unique sender and processor instance ID per running instance. A sender
binds its exclusive reply queue to `<completions.topic>:<sender ID>`.


### Jobs

For [RabbitMQ job routing](RABBITMQ.md#job-calls-and-heartbeats), cached single-job calls go
directly to the known processor. The broadcast flow below describes discovery.

An inference server keeps its jobs in its own memory. With more than one server, a call about a
job (status, download, cancel, delete) has to be answered by the server that accepted the job,
and nothing in front of the servers knows which one that is.

Assign each server to one processor. Configure its local pool with direct server URLs
in `upstreams.<name>.url` and `additional_urls` so each server can be queried individually.

```text
  caller ──► sender ──► jobs topic ──► every processor ──► its own inference server
     ▲                                        │   "do you have this job?"  (the probe)
     └──── the owner's answer ◄── completions ┘   then, on the owner only, the call itself
```

- A request that no `routes` entry takes and that matches a path under `jobs.routes` is a job
  call. Discovery uses `jobs.topic` to reach every processor.
- Each processor asks its server the route's `probe` (a read-only `GET`, e.g.
  `/v1/jobs/{job}`). `2xx` means the job is here: only then does the processor send the call
  itself, so **a cancel or a delete never reaches a server it is not for**. A status poll is its
  own probe and costs one call per server during discovery, one total on a cache hit.
- Each processor reports a verdict on the completions topic: `owner` (with the server's answer),
  `not_mine`, `denied` (the server answered `401`/`403`) or `unknown` (it could not say). The
  sender answers with the first `owner`, including a conditional GET's `304`.
  A denial is returned only if no owner answers before the wait ends.
- **"Not found" only when every server said so.** The sender answers `404` (a server's own) once
  every processor has said `not_mine`. If one is silent, said `unknown`, or went away within
  `jobs.departure_grace`, the job may be on that server: the answer is `503 owner_unknown` with
  `Retry-After: 2`.
- The sender learns processor IDs from heartbeats every `jobs.heartbeat`. A processor
  silent for `jobs.processor_timeout` is away. Discovery tracks new arrivals while waiting
  and checks membership again before accepting a negative answer.
- **For a fixed fleet**, set stable `processor.instance_id` values and list them on every
  sender under `jobs.expected_processors` (for example `[dc-east, dc-west]`). A missing
  ID keeps negative lookups at 503 and lists marked incomplete, even after a sender restart
  or expiry of the departure grace period. Update this list when retiring a processor.
  The default empty list uses heartbeat discovery alone. A restarted sender cannot detect
  a processor that has been offline since before startup in that mode.
- **Lists** (`GET /v1/jobs`) are answered by every server and the JSON arrays are joined, each
  item byte for byte. If a server cannot be asked, the list holds the jobs of the others and the
  response carries `x-portal-list-incomplete: <n>`, the number of servers missing from it. If
  none can be asked, the list fails (`503 servers_unavailable`). The sender charges the raw
  arrays in arrival order against `jobs.max_list_bytes` (64 MiB per call) before queuing
  replies. Arrays that do not fit count as missing. The merged body also fits this limit.
- Job calls do not take a topic's `concurrency` slots (they have `jobs.concurrency` of their
  own), so a poll is answered while the generation it asks about is running.

| Status | `error.code` | When |
|---|---|---|
| 503 | `owner_unknown` | not every server could say whether it holds the job (`Retry-After: 2`) |
| 503 | `no_processors` | no processor is there to ask |
| 503 | `servers_unavailable` | a list, and no server could be asked |
| 502 / 504 | `upstream_unreachable`, `upstream_timeout`, `response_too_large` | the owner was found, and its answer to the call itself did not arrive |
| 405 | `method_not_allowed` | a list path with a method other than `GET` |

Each processor can serve multiple local servers through `upstreams.<name>.additional_urls`.
Keep job IDs unique across servers. Successful polls cache the owning processor
and local server for 60 seconds. Status and downloads still come from the server.
See [the routing rules](RABBITMQ.md#job-calls-and-heartbeats) for cache misses,
timeouts and mutation safety. Downloads must fit in one completion. Use range
requests for larger files if the upstream supports them.

## Configuration

One YAML file serves both modes: `rabbitmq`, `topics`, `completions` and `logging` are shared;
`routes` and `sender` belong to the sender; `upstreams`, `processor` and the per-topic `upstream`,
`concurrency`, `request_timeout`, `retry` belong to the processor. A mode ignores what it does not
use, so one ConfigMap can be mounted into both. The annotated reference is
[config/request-portal.yml](config/request-portal.yml), the file the images ship.

`${NAME}` and `${NAME:-default}` are expanded from the environment; unknown keys are errors,
duplicate keys are errors, and everything is validated at load, reporting every problem at once
(`request-portal check`). Defaults, by section:

| Section | Keys (default) |
|---|---|
| `rabbitmq` | `url_env`, `exchange`, `max_message_size` (16MiB), `tls` (CA and optional client certificate and key) |
| `topics.<name>` | `max_message_bytes` (32MiB), `upstream`, `concurrency` (8), `request_timeout` (10m), `retry: {max_attempts (10), initial_backoff (200ms), max_backoff (10s), on_status ([429, 503]), on_connect_error (true)}` |
| `completions` | `topic` (`request-portal.completions`), `max_message_bytes` (64MiB) |
| `jobs` | optional; `topic` (`request-portal.jobs`), `max_message_bytes` (2MiB), `routes[]: {name, paths[] (each with one `{job}` segment), probe, lists[]}`; processor side: `upstream` (the server next to it), `concurrency` (16), `heartbeat` (1s); sender side: `timeout` (30s), `max_body_bytes` (1MiB), `processor_timeout` (5s), `departure_grace` (2m) |
| `routes[]` | `name`, `match: {method, path, path_regex, headers[] (equals / prefix / contains / regex / present)}`, `topic`, `timeout` |
| `upstreams.<name>` | `url` (a base path is allowed), `connect_timeout` (5s), `http2` (false), `max_idle_per_host` (256, raised to the topics' total concurrency), `idle_timeout` (60s), `headers` (set on every call, e.g. the processor's own `authorization`) |
| `sender` | `listen` (`0.0.0.0:8090`), `admin_listen` (`0.0.0.0:9902`, `null` disables), `instance_id`, `worker_threads` (0 = per core), `request_timeout` (5m), `max_body_bytes` (64MiB ceiling), `max_buffered_bytes` (1GiB: request bytes held in memory at once; beyond it 503), `max_inflight_requests` (100000, 0 = unlimited; beyond it 503), `max_header_bytes`, `header_read_timeout` (10s), `body_read_timeout` (120s), `graceful_shutdown` (30s), `reuse_port`, `expose_headers` (true), `drop_request_headers` (`[authorization]`: kept off the brokers, see Security), `startup_timeout` (60s) |
| `processor` | `queue_size_threshold` (0, inclusive), `dead_letter_topic`, `retry_journal_dir`, `admin_listen` (`0.0.0.0:9903`), `instance_id`, `worker_threads`, `graceful_shutdown` (60s), `max_response_bytes` (64MiB), `startup_timeout` |
| `dlq_replay` | See [recovery settings](DLQ_REPLAY.md#enablement). Automatic replay defaults to off. |
| `logging` | `level` (`info`; `RUST_LOG` overrides), `format` (`json` \| `text`) |

## The envelope

Each RabbitMQ message carries the original HTTP body as bytes after a length-prefixed
metadata block. The following portal headers travel inside that block.

| Task header | |
|---|---|
| `tt-v`, `tt-kind` | envelope version (`1`) and `request` |
| `tt-id` | the portal's id for the call (UUIDv7); also the record key |
| `tt-method`, `tt-path`, `tt-query` | the call: method, normalized path, raw query |
| `tt-route` | the route that chose the topic (diagnostic) |
| `tt-deadline` | unix ms after which nobody is waiting |
| `tt-reply-topic`, `tt-reply-to` | where the completion goes, and for which sender instance |
| `h-<name>` | one per HTTP request header value (repeated headers stay repeated), except those in `sender.drop_request_headers` (`authorization`) |

| Completion header | |
|---|---|
| `tt-v`, `tt-kind`, `tt-id`, `tt-reply-to` | `1`, `completion`, the request's id, the sender instance it is for |
| `tt-outcome` | `ok` (the inference server answered, whatever its status) or `upstream_unreachable`, `upstream_timeout`, `response_too_large`, `internal` |
| `tt-status` | the inference server's HTTP status (502/504 if there was none) |
| `tt-queue-ms`, `tt-exec-ms`, `tt-attempts`, `tt-processor`, `tt-detail` | time in the queue, time on the server (retries included), attempts, who ran it, reason on failure |
| `h-<name>` | an HTTP response header |

## Delivery semantics

Generation queues use individual manual acknowledgements. A channel failure
can redeliver an unacknowledged task, even if the upstream already accepted it.
A shared journal bounds HTTP attempts across restarts. It cannot guarantee
exactly-once execution. A retryable HTTP failure consumes the same budget as
a connection refusal. A timeout after dispatch can have an unknown outcome.

For an exhausted retry with a configured DLQ, the processor waits for a
confirmed metadata publication and saves the terminal state before ACK.
The [journal](RETRY_JOURNAL.md) and [replay guide](DLQ_REPLAY.md) describe
duplicate handling, deadlines and private storage.


| What went wrong | What the caller sees |
|---|---|
| No route for the request | `404`, `no_route` |
| Body over the route's limit | `413`, `body_too_large` (the sender reads and discards a moderately oversized upload so the client can receive this) |
| Path with an encoded slash, NUL | `400`, `invalid_path` |
| Brokers unreachable, queue full | `503`, `queue_unavailable` / `queue_full`, `Retry-After: 1` (`queue_unavailable` also when the brokers had not acknowledged the request by the route's timeout) |
| More than `max_inflight_requests` parked | `503`, `overloaded` |
| More than `max_buffered_bytes` of request bodies held | `503`, `overloaded`, `Retry-After: 1` (the body is discarded as it arrives, so the client can receive this) |
| The body did not arrive within `body_read_timeout` or the route's timeout | `408`, `body_timeout` |
| No result within the route's timeout | `504`, `timeout` (the task is skipped if it is still queued past its deadline) |
| The inference server unreachable after retries | `502`, `upstream_unreachable` |
| The inference server too slow | `504`, `upstream_timeout` |
| Response bigger than the limit | `502`, `response_too_large` |
| The inference server answered with an error | that error, verbatim |

The portal's errors use the OpenAI-style envelope (`{"error": {"message", "type", "code", "request_id"}}`),
like the policy engine's, and `request_id` is the `x-portal-id` the logs use.

## Operating

Provision durable queues with `topics create`. Monitor ready and unacknowledged
messages, disk alarms, dead letters and worker health. Run components under
supervision so that lost connections result in fresh channels and subscriptions.
Size each queue's concurrency for local HTTP calls plus pending confirmations.
See [worker behavior](RABBITMQ.md#pulling-generation-requests).

**Admin port** (unauthenticated: keep it on an internal network). `GET /healthz`, `GET /readyz`
(503 until the brokers and topics are there, and while they are unreachable), `GET /metrics`,
`GET /info`.

**Metrics.** Labels come from the config (routes, topics), never from request content.

| Metric | |
|---|---|
| `portal_sender_overhead_seconds{route}` | **what the portal adds**: request duration minus the time the inference server spent on it |
| `portal_sender_request_duration_seconds`, `_queue_seconds`, `_exec_seconds{route}` | the whole call; the wait in the topic; the time on the server |
| `portal_sender_requests_total{route,class}`, `_rejections_total{reason}` | answers by status class; answers the sender gave itself, by reason |
| `portal_sender_produce_seconds`, `_completion_lag_seconds` | time to get a request acknowledged; time a completion spent on the broker before the sender read it |
| `portal_sender_inflight_requests`, `_buffered_bytes`, `_completions_total{result}` | parked requests; request body bytes held in memory (limit `sender.max_buffered_bytes`); completions matched / unknown (caller gone) / foreign (another sender's) / invalid |
| `portal_sender_job_calls_total{route,result}` | job calls: `owner`, `not_found` (every server said no), `denied`, `unknown` (answered `503`: **the one to alert on**), `list`, `partial_list` |
| `portal_sender_processors` | processors that answer job calls and were heard from within `jobs.processor_timeout`: should equal the number of inference servers |
| `portal_processor_tasks_total{topic,result}` | `ok`, `upstream_unreachable`, `upstream_timeout`, `response_too_large`, `internal`, `expired`, `invalid`, `completion_lost` |
| `portal_processor_queue_seconds`, `_exec_seconds`, `_completion_seconds{topic}` | wait in the topic; time on the server; time to get the completion acknowledged |
| `portal_processor_inflight_tasks`, `_retries_total{topic,reason}`, `_upstream_responses_total{topic,class}` | running; retried (status / connect / completion); the server's answers by class |

See [replay metrics](DLQ_REPLAY.md#monitoring-and-verification) for publication,
skips and missing payloads. Benchmark with `scripts/bench.sh` against a dedicated
test vhost. Each run creates durable queues. Remove the test vhost afterwards.

## Using it with the policy engine

The portal sits *below* the policy engine: the engine's `route: { proxy: portal }` sends a call to
the sender, which answers it like any inference server. A complete example (the upstream, and a
policy for the calls that *start* work and one for the calls about a job that exists, which the
sender answers from the server that holds the job without queueing them) is in
[../policy-engine/config/examples/request-portal](../policy-engine/config/examples/request-portal):

```bash
cd policy-engine && cargo run -- check -c config/examples/request-portal/policy-engine.yml
```

Prompt enhancement and the other request stages still run first. Set the engine's upstream
`response_timeout` to at least the longest portal route timeout, since the sender holds the call
open until the result is ready. Asynchronous APIs (a video job that answers `202` with an id) work
with several media servers as long as the calls about the job come through the sender too: see
[Jobs](#jobs).

## Security

Keep the admin ports private. Restrict vhost permissions and protect data at rest.
The task and reply paths can carry prompts, credentials and binary media. The sender
drops `Authorization` by default. Configure other sensitive headers explicitly and
use service credentials on the processor. Only trusted publishers should have write
access to the exchange. See [recovery storage](DLQ_REPLAY.md#rabbitmq-recovery)
before enabling any replay paths.

## Development

Run the local suites from `request-portal/`. The RabbitMQ staging test is ignored by
default and requires a dedicated vhost and explicit authorization.

```sh
cargo fmt --check
cargo test --locked --all-targets
cargo clippy --locked --all-targets -- -D warnings
```

### Staging checks

See [opt-in staging checks](scripts/staging/README.md) for isolated RabbitMQ
scenarios, loopback media fixtures and the optional single-node Galaxy runner.
