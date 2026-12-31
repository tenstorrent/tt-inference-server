<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
-->

# Request portal

A durable request queue in front of inference servers. For **RabbitMQ** use [the AMQPS setup](RABBITMQ.md) and [example configuration](config/rabbitmq.yml). The Redpanda/Kafka deployment below remains supported.

It has two modes of one binary. The **sender** looks like an inference server: it takes an HTTP
request, gives it an id, wraps the original API call in an envelope and puts it on a Redpanda
topic, then holds the call open. A **processor** takes tasks off the topics and runs them on the
real inference server, then reports the result back on a completions topic. When the sender sees
the completion for an id it answers its caller with the result, exactly as the inference server
did. To whatever is above it (the [policy engine](../policy-engine), a load balancer, a client)
it is simply a slow inference server that never falls over.

```
                                                          ┌──────────── Redpanda ────────────┐
 client ─► policy engine ─► sender ─► route ─► envelope ──┼─► topic: image / image-priority /│
                              ▲        (topic by API)     │           video ...              │
                              │                           │              │ one consumer      │
                              │                           │              ▼ group per topic   │
                              └── response ◄── completion ◄─ completions ◄── processor ─► inference server
                                   (to the waiting call)    └──────────────────────────────────┘     (tt-media-server)
```

What a queue in front of an inference server buys, and what it costs:

- **Absorbs bursts and slow servers.** A request waits in a durable, visible queue instead of
  being refused or piling up in the server's memory. A busy server (429/503) is retried, a
  restarting one is waited for.
- **Lanes.** Different APIs, or different tenants, go to different topics (`image`,
  `image-priority`, `video`), each with its own capacity and processors, so a backlog in one
  never delays another.
- **Survives crashes.** A processor that dies mid-task loses nothing: another instance runs the
  task, unless its caller has already given up, in which case it is skipped.
- **Costs about a millisecond.** Measured against Redpanda: [0.6 ms added at low load, 1.4 ms
  (3%) against a 50 ms model, and 82,000 requests per second on 16 cores](#performance).

Design rationale, the options that were weighed and what a real broker taught are in
[docs/architecture.md](docs/architecture.md).

## Quick start

### With Docker

```bash
cd request-portal
docker compose up --build        # Redpanda, topics, a sender, two mock inference servers with a processor each

curl -s localhost:8090/v1/images/generations \
     -H 'content-type: application/json' -d '{"prompt": "a cat on a skateboard"}'
# the mock's answer, after ~200 ms: served from Redpanda, headers x-portal-id / -queue-ms / -exec-ms added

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

You need a broker. Any Redpanda or Kafka works; for example a throwaway Redpanda:

```bash
docker run -d --name redpanda -p 19092:19092 redpandadata/redpanda:v26.3.2 redpanda start \
  --mode dev-container --smp 1 --memory 1G --node-id 0 \
  --kafka-addr internal://0.0.0.0:9092,external://0.0.0.0:19092 \
  --advertise-kafka-addr internal://127.0.0.1:9092,external://localhost:19092
```

```bash
cd request-portal
export REQUEST_PORTAL_KAFKA_BROKERS=localhost:19092 MEDIA_SERVER_URL=http://127.0.0.1:18000
cargo build --release                                   # compiles librdkafka and OpenSSL once: a couple of minutes
cargo run --release --example mock_inference -- --delay-ms 200 &   # a stand-in inference server on :18000

target/release/request-portal check                     # validate config/request-portal.yml
target/release/request-portal topics create             # the topics, with the size limits the portal needs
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
request-portal topics create        # create the missing topics, leave existing ones alone
request-portal topics list          # which exist; exits 1 if one is missing or its message limit is too small
request-portal sender | processor [--topics request-portal.image,request-portal.image-priority]
```

## How a request flows

1. **Sender.** The path is normalized (`//`, `/./`, `%2e%2e` resolved; encoded slashes refused),
   the first matching [route](#routes) picks the topic, and the body is read, bounded by the
   topic's message limit. The call becomes an envelope with a fresh id (UUIDv7), the deadline
   (when the caller will have given up), and the reply address (a partition of the completions
   topic that this sender reads). It is registered, produced, and the HTTP call waits.
2. **Redpanda** holds the task, durably, in the route's topic.
3. **Processor.** One consumer group per topic. A task is read only when one of the topic's
   `concurrency` slots is free. If its deadline has passed it is skipped. Otherwise the original
   call is made on the inference server: same method, path, query, headers and body, except the
   caller's `Authorization`, which is not queued and is replaced by the processor's own (see
   [Security](#security)). A busy
   (429/503) or unreachable server is retried with backoff inside the remaining deadline.
4. **Completion.** Whatever the server answered, status and body and headers, is produced to the
   sender's partition of the completions topic, and only then is the task acknowledged.
5. **Sender again.** The completion wakes the waiting call, and the response is replayed as if
   the inference server had sent it. A `422` from the model is a `422` to the caller. Only
   failures of the portal itself (no route, queue unavailable, timeout, server unreachable)
   are answered with the portal's own error body.

The caller sees extra response headers: `x-portal-id`, `x-portal-queue-ms`, `x-portal-exec-ms`.

## Concepts

### Topics

`topics:` in the config is the list of queues a deployment supports. Routes can only point at
one of them, processors drain these, and `request-portal topics create` provisions them. The
shipped names (`request-portal.image`, `request-portal.image-priority`, `request-portal.video`)
share a prefix with the completions topic (`request-portal.completions`), so they are
recognizable, and cannot collide with another service's `image`, on a shared Kafka cluster;
this document calls them the `image`, `image-priority` and `video` lanes for short.

```yaml
topics:
  request-portal.image:          { partitions: 12, upstream: media, concurrency: 8,  max_message_bytes: 64MiB, retention: 1h }
  request-portal.image-priority: { partitions: 6,  upstream: media, concurrency: 4,  max_message_bytes: 64MiB }
  request-portal.video:          { partitions: 6,  upstream: media, concurrency: 2,  max_message_bytes: 64MiB, request_timeout: 5m }
```

`max_message_bytes` is the largest envelope the topic accepts, which makes it the limit of the
request body for routes that use it (a bigger topic carries bigger bodies; the sender derives
each route's body limit from its topic). 64MiB carries the largest request tt-media-server
accepts (64,000,000 characters of inline base64 media); a topic that does not say gets 32MiB.
`retention` is short on purpose: a task is only useful
until its caller gives up, and it bounds how long request bodies stay on the brokers.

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

Kafka has no message priorities, and a priority *within* a topic could not be honoured without
reading everything. A lane is a topic of its own: its own partitions, its own `concurrency`, its
own processors (`request-portal processor --topics request-portal.image-priority` dedicates an instance to one).
A header such as `x-priority: high` selects a lane by route; **set it in the policy engine, from
the tenant, and strip any client-supplied one**: the header is a trust boundary.

### Who runs a task

An envelope is one record in one partition of its topic (the partition follows from the request
id, so load spreads evenly), and within a consumer group every partition has exactly one owner at
a time. So **one processor runs each envelope**: the owner of its partition. The processors of a
topic share its partitions, which makes `partitions` the most that can work at once: create more
than you will have processors. Measured on Redpanda, two processors in one group ran 1,536 and
1,464 of 3,000 requests: 3,000 executions.

The group is `<processor.consumer_group>.<topic>` (`request-portal.request-portal.image` with the
shipped names: redundant to read, but a plain rule, and it keeps one deployment's groups apart
from another's on a shared cluster), so **every processor of a deployment must have
the same `consumer_group`** (the default does). A processor with another value is a second group,
and every group gets its own copy of every envelope: in the same test a third processor in a
different group ran all 3,000, so 3,000 requests cost 6,000 executions while every caller saw a
clean `200`. Nothing fails, so know the tell: `portal_sender_completions_total{result="unknown"}`
climbs with the request rate (normally it only counts completions for callers that gave up).

Partitions are balanced by number, not by capacity: processors with different `concurrency` or
hardware get equal shares of a topic. Keep the processors of a topic alike, or give a different
kind of machine a topic (a lane) of its own.

### Instances and the reply path

Each sender instance reads one partition of the completions topic, chosen from its instance id,
and puts it in every envelope; processors produce the completion to exactly that partition. No
coordination, no rebalancing. Instances that happen to share a partition skip each other's
completions (a header comparison), so give the completions topic many more partitions than there
will be senders (the default is 32). `sender.instance_id` (e.g. `${HOSTNAME}`) makes logs readable.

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

What it costs, and what it does not do:

- **A download is not streamed.** It travels as one completion: whole in memory on the processor
  and on the sender, and no larger than `processor.max_response_bytes` (64MiB) and the
  completions topic's message limit. A caller fetches a larger file in pieces with `Range`, which
  is passed to the owner. The bytes also sit on the brokers for the completions topic's
  retention.
- **One processor can serve a data center.** Set `upstreams.media.url` to the first local
  server and `upstreams.media.additional_urls` to a YAML list of the others. Use a separate
  config and unique processor ID per center. Servers share the upstream credentials and
  must have disjoint job IDs. Keep the same consumer group across centers. With no additional
  URLs the processor serves one server as before.
  With Kafka and `processor.queue_size_threshold` configured, the processor reserves a ready server
  via `GET /tt-liveness` before reading a generation task. A refused connection triggers
  a fresh capacity check within the original deadline. Omit the threshold for round-robin
  routing and failover to the next local server. With [RabbitMQ](RABBITMQ.md), each worker
  always checks capacity and retries on its own server. HTTP status retries stay on the same
  server with either broker. A timeout or connection loss after dispatch never triggers failover.
  The processor probes local servers concurrently, merges job lists and sends mutations only
  to a confirmed owner. A targeted poll can reuse a local server hint for 60 seconds.
  A broadcast always searches afresh. Set `jobs.owner_cache_capacity: 0` on all processes
  to disable both caches. Concurrency limits are per processor, so consider the number of
  local servers when sizing them. A processor outage affects all its local servers.
- **Status polls cache the owner, never the response.** After a successful poll, the sender
  remembers the processor for that route and job ID for 60 seconds. With Kafka, all processors still read
  the jobs topic, but only the named processor queries its server on a hit. A missing job,
  an uncertain result or a slow reply (up to `jobs.owner_poll_timeout`, default 250 ms after publish,
  capped at half the remaining budget)
  triggers fresh discovery within the original deadline. An authorization denial is final.
  A timeout alone preserves the hint. A `not_mine` or `unknown` answer evicts it.
  A departed processor loses its entries. Lists always use broadcast. Kafka downloads and
  mutations still use broadcast. RabbitMQ sends them to the cached processor
  first and rechecks ownership before execution. A targeted mutation timeout
  returns `504 job_outcome_unknown` without a second dispatch. Set `jobs.owner_cache_capacity: 0` to disable hints (default 16384
  entries per sender). At capacity new jobs use discovery until space becomes available.
  Concurrent cold polls for one key share discovery while capacity permits. Each caller
  still fetches its own status. If discovery yields no hint, waiters retry independently.
  Monitor `portal_sender_owner_cache_entries` and `portal_sender_owner_cache_events_total`
  by `event` (hit, miss, coalesced, fallback, eviction). Coalesced polls count as misses.
  Evictions include expired, invalidated and departed owners.
  Use unique processor IDs and globally unique job IDs within each route.
- **A call takes a round trip through the brokers**, like a queued request, not a direct hop.
- The caller's `authorization` is dropped by default (`sender.drop_request_headers`), so the
  server sees the processor's key on job calls too: nothing here checks that a job belongs to the
  caller who asks about it.
- One processor per server answers job calls. Two processors with `jobs` set in front of the same
  server would both run a cancel.
- A list is the join of the servers' own lists: a `limit` in the query applies to each server.

## Configuration

One YAML file serves both modes: `kafka`, `topics`, `completions` and `logging` are shared;
`routes` and `sender` belong to the sender; `upstreams`, `processor` and the per-topic `upstream`,
`concurrency`, `request_timeout`, `retry` belong to the processor. A mode ignores what it does not
use, so one ConfigMap can be mounted into both. The annotated reference is
[config/request-portal.yml](config/request-portal.yml), the file the images ship.

`${NAME}` and `${NAME:-default}` are expanded from the environment; unknown keys are errors,
duplicate keys are errors, and everything is validated at load, reporting every problem at once
(`request-portal check`). Defaults, by section:

| Section | Keys (default) |
|---|---|
| `kafka` | `brokers` (required), `client_id` (`request-portal`), `metadata_timeout` (10s), `extra` (raw librdkafka properties, win over everything), `security: {protocol: plaintext \| ssl \| sasl_plaintext \| sasl_ssl, sasl: {mechanism: PLAIN \| SCRAM-SHA-256 \| SCRAM-SHA-512, username_env, password_env}, tls: {ca_file, cert_file, key_file, verify_hostname (true)}}`. Credentials are read from the environment, never the file. |
| `kafka.producer` | `linger` (0ms), `compression` (none), `acks` (all), `idempotence` (true), `queue_max_messages` (200000), `queue_max_bytes` (1GiB), `delivery_timeout` (60s) |
| `kafka.consumer` | `session_timeout` (30s: how long a dead processor's tasks wait before another instance takes them, and what an outage of every broker longer than it adds to the recovery), `max_poll_interval` (60m) |
| `topics.<name>` | `partitions` (12), `replication_factor` (1), `retention` (1h), `max_message_bytes` (32MiB), `config` (more topic properties); processor side: `upstream`, `concurrency` (8), `request_timeout` (10m), `retry: {max_attempts (10), initial_backoff (200ms), max_backoff (10s), on_status ([429, 503]), on_connect_error (true)}` |
| `completions` | `topic` (`request-portal.completions`), `partitions` (32), `replication_factor` (1), `retention` (15m), `max_message_bytes` (64MiB) |
| `jobs` | optional; `topic` (`request-portal.jobs`), `partitions` (1), `replication_factor` (1), `retention` (5m), `max_message_bytes` (2MiB), `routes[]: {name, paths[] (each with one `{job}` segment), probe, lists[]}`; processor side: `upstream` (the server next to it), `concurrency` (16), `heartbeat` (1s); sender side: `timeout` (30s), `max_body_bytes` (1MiB), `processor_timeout` (5s), `departure_grace` (2m) |
| `routes[]` | `name`, `match: {method, path, path_regex, headers[] (equals / prefix / contains / regex / present)}`, `topic`, `timeout` |
| `upstreams.<name>` | `url` (a base path is allowed), `connect_timeout` (5s), `http2` (false), `max_idle_per_host` (256, raised to the topics' total concurrency), `idle_timeout` (60s), `headers` (set on every call, e.g. the processor's own `authorization`) |
| `sender` | `listen` (`0.0.0.0:8090`), `admin_listen` (`0.0.0.0:9902`, `null` disables), `instance_id`, `reply_partition`, `worker_threads` (0 = per core), `request_timeout` (5m), `max_body_bytes` (64MiB ceiling), `max_buffered_bytes` (1GiB: request bytes held in memory at once; beyond it 503), `max_inflight_requests` (100000, 0 = unlimited; beyond it 503), `max_header_bytes`, `header_read_timeout` (10s), `body_read_timeout` (120s), `graceful_shutdown` (30s), `reuse_port`, `expose_headers` (true), `drop_request_headers` (`[authorization]`: kept off the brokers, see Security), `startup_timeout` (60s) |
| `processor` | `queue_size_threshold` (optional, inclusive, 0 in the example), `admin_listen` (`0.0.0.0:9903`), `instance_id`, `consumer_group` (`request-portal`; groups are `<it>.<topic>`), `worker_threads`, `graceful_shutdown` (60s), `max_response_bytes` (64MiB ceiling; also bounded by the completions topic), `startup_timeout` |
| `logging` | `level` (`info`; `RUST_LOG` overrides), `format` (`json` \| `text`) |

## The envelope

One Kafka record per call. **The value is the HTTP body, byte for byte**: never parsed,
re-encoded or base64-wrapped, so a 30 MB image request costs a copy, and `rpk topic consume`
shows the JSON the client sent. Everything else is in record headers:

| Task header | |
|---|---|
| `tt-v`, `tt-kind` | envelope version (`1`) and `request` |
| `tt-id` | the portal's id for the call (UUIDv7); also the record key |
| `tt-method`, `tt-path`, `tt-query` | the call: method, normalized path, raw query |
| `tt-route` | the route that chose the topic (diagnostic) |
| `tt-deadline` | unix ms after which nobody is waiting |
| `tt-reply-topic`, `tt-reply-partition`, `tt-reply-to` | where the completion goes, and for which sender instance |
| `h-<name>` | one per HTTP request header value (repeated headers stay repeated), except those in `sender.drop_request_headers` (`authorization`) |

| Completion header | |
|---|---|
| `tt-v`, `tt-kind`, `tt-id`, `tt-reply-to` | `1`, `completion`, the request's id, the sender instance it is for |
| `tt-outcome` | `ok` (the inference server answered, whatever its status) or `upstream_unreachable`, `upstream_timeout`, `response_too_large`, `internal` |
| `tt-status` | the inference server's HTTP status (502/504 if there was none) |
| `tt-queue-ms`, `tt-exec-ms`, `tt-attempts`, `tt-processor`, `tt-detail` | time in the queue, time on the server (retries included), attempts, who ran it, reason on failure |
| `h-<name>` | an HTTP response header |

The value of a completion is the response body, again untouched. What it looks like on the broker:

```
$ rpk topic consume request-portal.image -n 1 --format 'key: %k\nheaders: %h{%k=%v ; }\nvalue: %v\n'
key: 01a27ab9-0389-7628-a88f-3f0da5ad9ae3
headers: tt-v=1 ; tt-kind=request ; tt-id=01a27ab9-... ; tt-method=POST ; tt-path=/v1/images/generations ;
         tt-route=images ; tt-deadline=1797355575145 ; tt-reply-topic=request-portal.completions ;
         tt-reply-partition=13 ; tt-reply-to=sender-102c1036 ; h-content-type=application/json ; h-x-tag=a ;
value: {"prompt":"a cat on a skateboard"}
```

## Delivery semantics

- **At-least-once.** A task is acknowledged, and its offset committed, only after its completion
  has been acknowledged by the broker, and only up to the oldest unfinished task (tasks finish out
  of order; a slow one holds back the commit, not the others). A processor killed mid-task loses
  nothing: the broker hands its partitions to another instance after `session_timeout`, which
  runs what was unfinished. The price is that a task can run twice (once, cut off, and once
  again) after a crash; a duplicate completion is dropped by the sender.
- **A completion the brokers do not take is retried**, with backoff, until the caller's deadline
  (`portal_processor_retries_total{reason="completion"}`), so a broker outage while a task runs
  costs the caller nothing it would not have lost anyway. Past the deadline the caller has had its
  `504`, and the task is let go and acknowledged (`completion_lost`, logged at error level):
  running it again could not get a result to anyone, and leaving it unacknowledged would hold
  back the offset commit for every task behind it. A completion refused as too large for the
  completions topic is replaced at once by a short `502 response_too_large`, rather than left to
  time out. A processor that is stopped (or dies) mid-retry acknowledges nothing, so the task
  runs again elsewhere.
- **Deadlines.** Every envelope says when its caller will have given up (`route.timeout`, or
  `sender.request_timeout`). A processor skips a task past its deadline, so a backlog that
  outlives its callers is drained without spending inference time on it. This needs clocks
  within a second or two (NTP). The sender counts the same deadline from the moment the request
  arrives: receiving the upload (`sender.body_read_timeout` at most), getting the record
  acknowledged by the brokers and waiting for the result all draw on it, so a stalled upload or
  unreachable brokers end in a `408` or `503` at the deadline, not minutes later, and the
  request's memory is released then.
- **Retries only where they cannot duplicate work.** Connection refused (nothing was sent) and
  429/503 (the server said "not now") are retried with exponential backoff and jitter (at most
  `max_backoff`), until the attempts or the deadline run out; at the end the server's last
  answer is relayed. A `Retry-After` is a floor on the wait and is honoured even when it is
  longer than `max_backoff` (the media server asks for 60s when its job queue is full): only the
  deadline bounds it, and a wait that would not fit before it is not made, the 429/503 being
  relayed instead. A timeout, or a connection lost mid-response, is never retried: the server
  may be halfway through a generation, and these calls are not idempotent.
- **Backpressure.** Tasks are read only when a slot is free, so an overloaded server slows its
  topic's consumption and the backlog stays in the broker. If the brokers cannot keep up, the
  sender answers `503 queue_full` (`Retry-After: 1`) instead of buffering without bound, and it
  holds at most `sender.max_buffered_bytes` of request bodies at once, answering `503 overloaded`
  beyond that.
- **Ordering** across requests is not guaranteed.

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

**Provisioning.** `request-portal topics create` creates the topics (partitions, retention,
`max.message.bytes`) and the completions topic, and leaves existing ones alone; `topics list`
verifies them and exits non-zero on a missing topic or a message limit too small for the
configured bodies. Both modes also wait at startup for their topics, then fail with that
instruction. Redpanda's default message limit is 1 MiB; a topic left at it rejects a base64 image.

**Sizing.**

- *Partitions:* at least the number of processor instances for the topic (a partition is the unit
  of sharing, so more of them also balances better). The completions topic: well over the number of
  sender instances.
- *`concurrency`* is how many tasks one processor runs at once for a topic. It reads the next
  envelope only when one of those slots is free, so everything else waits in Redpanda, where lanes
  and deadlines still apply. (librdkafka reads a little ahead, up to `max(64, 4 × concurrency)`
  records per partition and about twice the largest message limit in bytes; that only bounds
  memory, it takes nothing from other processors.) Set it to what the server behind that
  processor really runs in parallel, plus one or two to keep it fed. It is also **the ceiling on the
  topic's throughput**: `concurrency ÷ time per call` tasks a second, so the shipped 8 against a
  50 ms call is 160 req/s however fast everything else is. That is the backpressure working (8 is
  right for a model that does real work); raise it for anything fast (the benchmarks below use
  2,048-4,096). Without capacity checks, tt-media-server accepts up to `max_queue_size`
  (5,000) outstanding jobs before it answers 429, so it never pushes back and a priority request
  then waits behind everything already inside the server; a crash re-runs everything that was in
  flight; memory grows with it (`concurrency` × the request and response sizes). With capacity
  checks enabled, topics sharing an upstream share one submission reservation per server.
- *What it meters.* Only calls that last as long as the work does, like tt-media-server's
  `/v1/images/...` endpoints. Its video endpoints (unless it runs with `USE_ASYNC_VIDEO=false`)
  and its generation API (`POST /v1/generations/{org}/{model}`, the image models too) answer `202`
  with a job id at once and are polled at `/v1/jobs/{id}`: a task there ends when the job is
  *accepted*, so `concurrency` limits how many submissions are in flight, not how many videos
  render. The threshold controls how much new work enters the server's queue. The portal is a durable submit buffer
  and a retry buffer for those calls (a 429 or 503 is retried until the route's timeout, instead of
  failing the caller), not a meter of the devices; the shipped video lane's `request_timeout` and
  the routes' `timeout` are sized for that (5m: how long a submission may keep trying). Metering
  the devices would need the processor to keep its slot until the job is done, which means
  following the job protocol (poll, fetch, cancel): see
  [docs/architecture.md](docs/architecture.md#what-the-queue-does-and-does-not-meter). With the
  server in synchronous video mode a call lasts as long as the render: size `concurrency` to the
  devices and raise both timeouts to the longest render.
- *Large bodies* (base64 images). The sender holds a body in memory while it reads it and until
  the brokers have the record, and a processor holds, per running task, the request, the response
  and the producer's copy of the completion (0.7 GiB for eight 64 MB tasks). The response stays
  held until its completion is acknowledged, which is what lets a failed send be retried: during
  a broker outage that is until the brokers return or the caller's deadline passes, so
  `concurrency` × the response size is the most a processor holds for it. The sender's share is
  bounded by `sender.max_buffered_bytes` (1 GiB): charged as bytes arrive, returned when the
  brokers acknowledge the record (not while the request waits for its result), and a request that
  would exceed it gets `503 overloaded` with `Retry-After: 1`, its body discarded as it arrives so
  the client can receive that. Memory goes above the budget, though: a body that arrived in several
  chunks is assembled into a second copy, and the producer holds another (`queue_max_bytes`, 1 GiB,
  is what turns excess into `503 queue_full`). Eight 64 MB uploads at once, 0.5 GiB of bodies,
  peaked at 1.25 GiB: plan for about 2.5× the budget, 3× at worst, and set it to a third of the
  container's memory. The brokers keep every
  envelope for the topic's `retention`: 20 requests a second at 3 MB is 60 MB/s into the task topic,
  about 216 GB for each hour of retention before replication, so shorten `retention` on image topics
  to the longest route timeout plus the backlog you want to survive. And size `max_message_bytes`
  for the largest body you mean to accept: tt-media-server takes up to 64,000,000 characters of
  inline media per request (a 30 MB image is 40 MB as base64), which needs 64MiB, what the shipped
  lanes have (checked below). A topic that does not say gets 32MiB, and a body above its limit is
  answered `413` naming it.

**Failure and recovery.**

- *A processor dies.* Its tasks are taken over after `kafka.consumer.session_timeout` (30s by
  default; 6s is the brokers' minimum, which the test suite uses, measuring 9s from the kill to
  the caller's answer). A sender restart drops the requests parked in it (their callers see a
  closed connection), though their tasks still run and their completions are discarded. SIGTERM
  on a sender refuses new requests, lets the parked ones finish (`graceful_shutdown`) and then
  stops; on a processor it stops taking tasks, lets the running ones finish
  (`graceful_shutdown`), commits, and leaves the group, so a rolling update moves only the
  partitions that must move (cooperative-sticky assignment).
- *The brokers go away.* Nothing is lost and nobody has to restart anything: requests wait for
  the brokers (up to their deadline), `/readyz` answers 503 meanwhile, and the clients
  reconnect by themselves. Measured with 32 connections against a 50 ms model (about 600
  req/s), killing (SIGTERM) and restarting a single-node Redpanda in the middle of the load: for
  a 6 s outage, 38,302 of 38,302 requests succeeded, p50 52.8 ms, p99 56 ms, the slowest 6.2 s
  (the outage itself). Freezing the broker for 6 s (SIGSTOP): 20,576 of 20,576. An outage
  **longer than `session_timeout`** costs one more `session_timeout` after the brokers are
  back: the processors' group sessions have expired on their side, and the restarted broker
  still remembers the old members until their sessions expire too, so the group cannot
  rebalance before then (a 45 s outage: the first request was served 31 s after the broker came
  back with the default 30s, 13 s with `session_timeout: 12s`). That is every broker going down
  at once, as on a single-node cluster; a node leaving a healthy cluster is a leader change,
  not this. librdkafka reports an outage as one error per connection attempt, about twenty a
  second per consumer, so the portal logs each distinct message at most once every 10 s per
  client and says how many it swallowed (`"suppressed": 194`).
- *The brokers go away while a task finishes, or while a request arrives.* The result is not
  thrown away, and the caller is not held past its deadline. Measured against Redpanda with a
  producer `message.timeout.ms` of 2 s, killing the broker for about 7 s while a 4 s task ran:
  the call was answered `200` after 13.8 s, its completion having been retried 4 times and the
  task run once (before completions were retried, the same experiment ended in a `504` at the
  caller's 90 s deadline with `completion_lost` counted, although the inference had succeeded).
  With the broker frozen (SIGSTOP) when a request arrived and a 3 s route timeout: `503
  queue_unavailable` at 3.0 s (before, the call was still held after 30 s, bounded only by the
  producer's 60 s delivery timeout), and the records that reached the topic after the broker
  resumed were skipped as expired.
- *A Kafka client fails for good.* librdkafka's "fatal" errors (an idempotent producer that can
  no longer keep its guarantees, a consumer fenced by another with the same
  `group.instance.id`) leave the client unusable. The process then exits with an error and
  relies on its supervisor (Docker `restart:`, Kubernetes) to start a new one, instead of
  answering `/readyz` with 200 while a topic is not being consumed; whatever was in flight is
  redelivered. Static group membership (`group.instance.id` in `kafka.extra`) is not
  recommended for the same reason: in testing, a lone processor with a static id was fenced by
  *itself* after an outage longer than the session timeout.

**On separate machines.** The usual shape is senders next to the policy engine, processors next
to the inference servers, and the brokers apart. A sender and a processor never talk to each
other: the brokers are their only meeting point, so each side needs to reach the brokers (every
broker's *advertised* address, not just the bootstrap one: set Redpanda's `--advertise-kafka-addr`
to a name both machines resolve) and its own neighbour (the sender its callers, the processor its
inference server). What to get right:

- **The same `kafka`, `topics` and `completions` on both sides.** One file can serve both: each
  mode ignores what it does not use, and a file holding only a mode's own sections passes
  `check --mode` for it (a processor needs no routes, a sender no upstreams). Every mode expands
  `${VAR}` over the whole file, so a variable only one mode uses must be set, or given a default
  (`${VAR:-x}`), on the other's machine too. A topic the sender queues to that no processor
  drains only times out; a different `consumer_group` runs every task twice (see *Who runs a
  task*).
- **Clocks.** Deadlines are wall-clock times in the envelope. A processor whose clock is *s*
  seconds ahead sees every deadline *s* seconds early: each call's budget shrinks by *s*, and a
  task picked up with less than *s* left is skipped as `expired`. Behind, it runs tasks whose
  callers have gone. With minute-scale timeouts NTP-level skew is irrelevant; a clock off by
  minutes shows as a spike of `portal_processor_tasks_total{result="expired"}`.
- **Latency.** The numbers below are from one host over loopback. Across machines a request
  crosses the network about three round trips more (produce and acknowledge the task, deliver it,
  produce and acknowledge the completion, deliver it), plus the brokers' replication inside each
  acknowledge on a cluster (`acks=all`): tenths of a millisecond within a zone, milliseconds across
  zones. Not measured here.
- **Replication and security.** `replication_factor` defaults to 1, which is right for one node;
  set 3 on a cluster. The traffic now leaves the host: use TLS and SASL (`kafka.security`), and
  keep the sender and admin ports internal (neither has TLS or authentication).
- **Several senders** need a load balancer or Service in front, since the policy engine's upstream
  is one URL. Give each its own `instance_id` (the shipped `${HOSTNAME}` does) or leave it random:
  two senders with the same one still get the right answers, but each also reads the other's
  completions and drops them as `unknown`.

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

Consumer lag per topic is Redpanda's own (`rpk group describe request-portal.<topic>`).

**Logs.** JSON to stderr through a non-blocking queue. `info` is lifecycle; set
`RUST_LOG=request_portal=debug` for one line per request with its id, route, status and timings.

## Performance

Measured on one 32-core host over loopback (the kernel pays for both ends of every connection,
so a real network spends less per request than shown), against a **single-node Redpanda v26.3.2
on 8 cores** (fsync bypassed), with the sender on 8 cores, the processor on 8, the mock inference
server on 4 and the load generator ([oha](https://github.com/hatoo/oha)) on 4, all pinned apart
(`scripts/bench.sh`, release build, defaults as shipped except `concurrency: 4096` on the topic,
64-byte request, 256-byte response).
Numbers vary with the machine: read them as indications, not guarantees.

**What the portal adds.** The same load sent straight to the inference server and through
sender → Redpanda → processor, not saturated:

| inference server | connections | direct p50 | via portal p50 | added | via portal p99 | portal req/s |
|---|---:|---:|---:|---:|---:|---:|
| instant (0 ms) | 1 | 0.04 ms | 0.61 ms | **+0.6 ms** | 0.74 ms | 1,600 |
| instant | 16 | 0.10 ms | 1.46 ms | +1.4 ms | 2.05 ms | 10,800 |
| instant | 64 | 0.08 ms | 2.30 ms | +2.2 ms | 8.2 ms | 23,300 |
| 50 ms | 1 | 51.28 ms | 52.69 ms | **+1.4 ms** (2.7%) | 52.88 ms | 19 |
| 50 ms | 16 | 51.47 ms | 52.87 ms | +1.4 ms | 55.49 ms | 302 |
| 50 ms | 64 | 51.27 ms | 52.79 ms | +1.5 ms (3%) | 57.70 ms | 1,212 |

That is the whole path: parsing and routing, producing the task, the broker, the processor
picking it up, the call, producing the completion, the broker again, the reply. Against a model
that takes seconds, it is noise. The portal measures it itself, per request, in
`portal_sender_overhead_seconds`; the broker's two hops are
`portal_sender_queue_seconds` and `portal_sender_completion_lag_seconds`.

**How much it carries**, saturated (a closed loop, so latency here is queueing, not overhead):

| inference server | connections | direct req/s | via portal req/s | portal p50 | portal p99 |
|---|---:|---:|---:|---:|---:|
| 50 ms | 1,024 | 19,890 | **18,671** (94%) | 53.5 ms | 72.9 ms |
| 50 ms | 2,048 | 39,606 | 34,837 (88%) | 57.1 ms | 82.6 ms |
| 50 ms | 4,096 | 78,425 | 61,427 (78%) | 64.0 ms | 108 ms |
| instant | 1,024 | 205,817 | 67,379 | 14.0 ms | 35.2 ms |
| instant | 2,048 | 189,890 | **82,469** | 23.6 ms | 49.7 ms |

- **The 10,000 req/s bar** is cleared 1.9× over against a model that answers in 50 ms, at +2 ms
  at the median, and 8× over when the model is instant, all with 100% success.
- **What a request costs.** At saturation: **56 µs of sender CPU, 68 µs of processor CPU** and 34 µs
  of broker CPU per request. With 2 cores for the sender and 2 for the processor the pair
  sustained **29,600 req/s** (512 connections); with 4 + 4, 65,000; with 8 + 8, 82,000. None of the
  threads is the limit at that point (the busiest, the processor's librdkafka I/O thread, is at
  about 65% of a core): throughput follows concurrency until the cores run out.
- **Scale out, not up.** Senders and processors are stateless and share nothing but the broker:
  add instances (processors share a topic's partitions, each sender reads a partition of its
  own), and brokers (a cluster spreads partition leaders; this benchmark has one node).

**Large bodies** (the shape of an image call). A body is copied once into the producer and once out
of the consumer, never parsed. What the pair can carry is set by how fast the broker takes
multi-megabyte records, and on this shared single-node setup that varied by 2-3× between runs and
between a fresh and a used broker. At 1 MiB each way: 48-134 req/s on one connection (p50 7-20 ms,
direct 1.2 ms) and 141-406 on four (p50 9-31 ms). At **2.7 MB each way** (a 1024² PNG as base64):
roughly 35-100 req/s, p50 70-370 ms (straight to the mock: 1,679 req/s). That is the broker's
rate, not the portal's code: a bare librdkafka producer, with none of the portal's code, pushing
records of the same size into the same broker manages 85-170 a second at 2.7 MB (230-460 MB/s) with
the same spread, and every request needs two records (the task and its completion). It was neither
the disk (no better with the log on a page-cache-backed filesystem) nor the broker's memory (8×
more changed nothing), and I did not find what limits this one node, so measure image traffic on
your cluster before sizing for it. At the media server's **own maximum**, 64,000,000 characters of
inline base64 (a 64 MB body) answered with 60 MB, a request round-trips in 0.75-1.1 s, and eight at
once all succeed in 2.9 s (a body over the topic's limit gets its `413` in 40 ms). A GPU produces
far fewer images than the rates above, and the production lever is the same as for small
requests: more instances, a clustered broker.

**Tuning.** The defaults are the measured ones. `kafka.producer.linger` is `0ms`: 1 ms adds
about 2.2 ms per request at low load for no extra capacity (batches form under load anyway).
Both consumers set librdkafka's `fetch.queue.backoff.ms` to 10 (its default of 1000 stalls a
consumer for a second whenever a burst exceeds a small read-ahead: [the story](docs/architecture.md#6-what-the-real-broker-taught)).
Raw librdkafka properties go under `kafka.extra`.

Reproduce, with your own broker (give it cores of its own and set `BROKER_PID` to see its CPU):

```bash
BROKERS=127.0.0.1:9092 scripts/bench.sh                                  # direct vs portal, 256 connections
BROKERS=... DELAY_MS=50 CONNS=1024 scripts/bench.sh                      # a model that takes 50 ms
BROKERS=... SCENARIOS=portal SENDER_CPUS=8-9 PROCESSOR_CPUS=16-17 CONNS=512 scripts/bench.sh
BROKERS=... BODY_BYTES=1048576 RESPONSE_BYTES=1048576 CONNS=8 scripts/bench.sh   # image-sized
```

The output has p50/p99/p99.9, the portal's own overhead, the mean queue time, completion lag and
completion ack, and CPU per request for the sender, the processor and the broker.

**With the policy engine in front** (client → policy engine → sender → Redpanda → processor →
a 50 ms model, 256 connections, the shipped policies plus the example routing): 4,733 req/s at p50
53.0 ms, against 51.6 ms for the policy engine in front of the model alone, so the portal adds
the same ~1.4 ms in the chain as on its own, and the cancel and polling calls bypass it.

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

- **The brokers hold request bodies, so the caller's `Authorization` is not put on them.** An
  envelope contains the whole call for the topic's `retention` (an hour by default; the completions
  topic keeps 15 minutes), and a bearer token stored there is readable by anyone who can read the
  topic. `sender.drop_request_headers` therefore defaults to `[authorization]`, and the processor
  calls the inference server with its own credentials, set in `upstreams.<name>.headers`. Two
  consequences to decide on, both visible rather than silent. **A server that checks API keys
  (tt-media-server does unless `NO_AUTH` is set) answers `401` to every queued call until the
  processor has its key**, and **once it does, nothing in the portal path checks the caller's key**:
  the policy engine forwards `Authorization` to its upstream without validating it. So authenticate
  callers before the sender (a gateway, or network policy so that only the policy engine can reach
  it), or opt in to forwarding the caller's key with `drop_request_headers: []` and accept that it
  is stored on the brokers: use TLS and ACLs on the cluster, and keep retention short. Add
  `cookie` or `x-api-key` to the list if callers send credentials that way.
- **The sender has no authentication and no TLS**: it is an internal component, behind whatever
  authenticates the callers. Do not expose it, or the admin ports, to clients.
- **The `x-portal-*` response headers are the portal's own channel**: inbound ones are dropped on
  the way in and out, so neither a client nor an inference server can forge them.
- **Parser differentials are closed**: the path is normalized once, routed on, and put in the
  envelope, so the route and the inference server agree on what was asked. Envelopes are
  validated on the way out of Redpanda like any other untrusted input.
- Secrets (SASL credentials) come from the environment; the config holds only their names.

## Limitations

A client that hangs up does not cancel its queued task (it is skipped if its deadline passes
first). Responses are not streamed: `stream: true` bodies arrive whole, at the end. Fairness is
between lanes, not between tenants inside one. The configuration is read at startup. The whole
body travels in one message, so the topic's message limit is the request's size limit, and the
sender holds each body in memory while it reads and produces it (bounded by
`sender.max_buffered_bytes`, see Sizing). A job's output is downloaded whole, not streamed, and
every call about a job asks every inference server (see [Jobs](#jobs)). The list
of what was left out and why is in [docs/architecture.md](docs/architecture.md#7-deliberately-not-in-this-version).

## Development

```bash
cargo test                                   # unit tests + the integration tests on an in-process bus
cargo clippy --all-targets -- -D warnings && cargo fmt --check

# the same system against a real broker (these tests skip themselves without one):
REQUEST_PORTAL_TEST_BROKERS=127.0.0.1:19092 cargo test --test redpanda -- --nocapture

BROKERS=127.0.0.1:19092 scripts/bench.sh     # oha -> sender -> Redpanda -> processor -> mock
```

The integration tests drive the real sender and processor over real sockets against a
programmable mock inference server ([tests/common/mod.rs](tests/common/mod.rs)): fidelity of the
call, routing, path hygiene, every failure mapping, retries (`Retry-After` included), expiry,
per-topic concurrency, 3,000 concurrent requests each getting their own answer, two senders
sharing a reply partition, graceful shutdown, a priority lane overtaking a backlog, completions
retried until the caller's deadline, a stalled queue or upload answered at the route's timeout.
Two more files check what is shipped: `tests/shipped_config.rs` (the shipped config loads in
every mode and routes each of the media server's submit APIs, the generation API included, to
the topic it promises) and `tests/cli.rs` (`check` never prints a credential, run as the real
binary). The Redpanda tests add the envelope as
it is on the broker, 8 MiB bodies each way, work shared by the processors of a group, offsets
committed across a restart, a **SIGKILLed processor's task being run again by another**, a
processor fenced by a duplicate static member exiting instead of idling, topic provisioning, and
5,000 requests all coming back to the right caller.

`docker build` has not been run here (there is no Docker on the development host, as for the
policy engine). The build stage's steps were replayed with the pinned toolchain (the dependency
layer is compiled once; changing the code recompiles only this crate), and the runtime stage
was replayed in the real `debian:bookworm-slim` root filesystem: `apt-get install
ca-certificates`, the uid-10001 user, the stripped binary and the shipped config, running as that
user against Redpanda, request and priority lane included.

### Staging checks

See [opt-in staging checks](scripts/staging/README.md) for isolated broker scenarios,
loopback media fixtures, and the optional single-node Galaxy runner.
