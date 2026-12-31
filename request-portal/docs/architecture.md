<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
-->

# Architecture and decisions

The record of what was asked, the options weighed, what was chosen and why, and what was
learned when the result met a real broker. For usage see the [README](../README.md).

## 1. What was asked

A service that sits *below* the policy engine and pretends to be an inference server. In
**sender mode** it takes a request, gives it an id, wraps it in an envelope containing the
original API call and submits it to Redpanda. In **processor mode** it picks tasks up from
Redpanda, per topic, and executes them on an inference server. When the call is done, a
completion goes back to Redpanda per id; the sender, once it gets the completion, returns the
result to its caller as if it had been an inference server all along. The topics a deployment
supports come from config, and so does the mapping from an API (`/v1/images/generations`) to a
topic (`request-portal.image`, `request-portal.image-priority`). It has to sustain more than 10,000 requests per second
without adding noticeable overhead, and be shipped with tests, Docker images, and validated
against Redpanda.

## 2. Technology

### The service: Rust (hyper + tokio)

| Option | Verdict |
|---|---|
| **Rust, hyper/tokio** (chosen) | No garbage collector, so the tail latency at tens of thousands of requests per second is the allocator's and the kernel's, not a pause. `bytes::Bytes` makes "pass the body along" a reference-count increment. Memory-safe for a component that parses requests from the network. The same toolchain (1.96.1), HTTP types and conventions as the policy engine, which this sits under, and as the Dynamo frontend. |
| Go (franz-go) | The best non-JVM Kafka client, and perfectly fast enough. Rejected because the GC adds tail latency that Rust does not, because it would be the only Go service in a repository whose services are Rust, C++ and Python, and because the tuning knobs that mattered here (below) are librdkafka's. |
| C++ (librdkafka directly) | The same performance, and what `tt-media-server/cpp_server` uses for its Kafka work. Rejected for the cost of writing an async HTTP server, config validation and a test harness in it, against hyper/tokio's maturity. |
| Python / FastAPI | The media server's stack; thousands of requests per second per core under the GIL, an order of magnitude short. |
| A broker-side feature (Redpanda HTTP proxy, Wasm transforms) | The HTTP proxy puts a REST hop and a stateful HTTP session per consumer between the portal and the queue, for no capability a native client lacks; transforms cannot call an inference server. |

### The Kafka client: librdkafka, through the `rdkafka` crate

| Option | Verdict |
|---|---|
| **`rdkafka`** (chosen) | librdkafka is the reference non-JVM client, in wide use against both Kafka and Redpanda, and already a dependency of `cpp_server` in this repository. Batching, idempotent producer, compression (lz4/zstd/snappy/gzip), cooperative-sticky rebalancing, SASL/SCRAM and TLS, all mature. The costs: a C build (cmake; librdkafka, OpenSSL, zlib and zstd are compiled and linked statically, 1-2 minutes) and a 16 MiB stripped binary. The runtime image still needs only libc. |
| `rskafka` | Pure Rust and attractive, but it has no consumer groups: processors could not share a topic's partitions. |
| `kafka-protocol` + a client of our own | Re-implementing the group protocol, batching and retries is a project in itself, for no gain. |
| `samsa` and other pure-Rust clients | Young; none has librdkafka's production mileage at this rate. |

## 3. The envelope: record headers plus the untouched body

An envelope is one Kafka record. **The value is the HTTP body, byte for byte**; the id, method,
path, query, deadline, reply address and every HTTP header are record headers (`tt-*` for the
portal's fields, `h-<name>` for HTTP headers). The completion has the same shape: response
body as the value, status/outcome/timings/headers as record headers. The table of fields is at
the top of [src/envelope.rs](../src/envelope.rs) and in the README.

| Option | Why not |
|---|---|
| A JSON envelope with the body inside | The body would have to be base64-encoded (a third bigger, and an encode and a decode that touch every byte) or parsed and re-serialized to embed it raw. The workload carries bodies of up to ~40 MB of base64 image. The policy engine already rejected "parse, edit, serialize" for the same reason (a 30 MB body costs 73 ms that way, 7 ms spliced). |
| Protobuf / Avro with a schema | A schema to version and distribute, a copy into a message buffer on encode, and `rpk topic consume` shows binary. Wins for typed messages; this payload is an opaque blob plus a dozen strings. |
| A framed blob (length-prefixed header JSON + body) | Zero-copy like this, but opaque to every standard Kafka tool, and a bespoke framing to get right in every language that ever reads the topic. |
| **Record headers + raw value** (chosen) | The body is copied exactly once, into the producer's buffer (librdkafka's `COPY` flag) and once out on the other side. A 30 MB request costs a memcpy. `rpk topic consume` shows the JSON the client sent next to readable headers. Other languages need only a Kafka client. Adding a header is backwards compatible (readers ignore unknown ones); the version is `tt-v`. |

Malformed envelopes are rejected, never guessed at: a bad `h-` header name, a path that is not
a valid URI, an unknown version. A processor that cannot decode an envelope but can still read
its id and reply address answers it with a 502 instead of leaving the caller to time out.

## 4. Getting the answer back to the right sender

The hard part of request-reply over a log. Each completion must reach the one sender instance
holding that HTTP connection.

| Option | Why not |
|---|---|
| A reply topic per sender | Topic churn on every autoscale or deploy; brokers pay per topic. |
| One completions topic, every sender reads everything and filters | Read amplification of N; with multi-megabyte image responses that is real network. |
| One completions topic read through a consumer group | Partitions move between senders on every rebalance; an in-flight request pinned to a moved partition loses its answer. |
| **One partition of a shared topic per sender, chosen from the instance id** (chosen) | No coordination, no rebalancing, no topic churn. The sender reads *one* partition, assigned by hand, from its end offset (resolved before it takes its first request, so nothing can slip past). It stamps `tt-reply-partition` and `tt-reply-to` on every envelope; the processor produces the completion to exactly that partition. |

Two sender instances can hash to the same partition. That is harmless: each skips the other's
completions on a header comparison (`tt-reply-to`), without decoding the body, and the
metric `portal_sender_completions_total{result="foreign"}` shows how often. Giving the
completions topic many more partitions than there are senders makes it rare.

A sender registers the request in its table *before* producing it, so a completion can never
arrive for an id nobody is waiting for yet; the registration removes itself on every exit
(answered, timed out, client gone), so the table cannot leak.

## 5. Delivery semantics

**At-least-once, bounded.** A processor acknowledges a task, and so lets its offset be
committed, only after the completion has been acknowledged by the broker. Because tasks run
concurrently and finish out of order, the committed position only advances over a *contiguous
finished prefix* ([src/bus/offsets.rs](../src/bus/offsets.rs)): one slow task holds back the
commit, never the other tasks. A processor that is killed loses nothing; its unfinished tasks
(and the finished ones queued behind the oldest) run again on another instance. A task whose
caller has already given up is not rerun: every envelope carries `tt-deadline`, and a
processor skips what has expired. The remaining cost of a crash is therefore at most "a
duplicate of what was running", and a duplicate completion is dropped by the sender (nobody is
waiting for that id any more).

**A completion that does not get through is retried, until its caller has given up.** The
inference call has been paid for by then, so a broker outage or a full producer queue while a
task finishes must not throw the result away: the processor retries the send with backoff
(100 ms doubling to 5 s, with jitter) until the envelope's deadline
([src/processor/publish.rs](../src/processor/publish.rs)). Only then does it let the task go.
It *acknowledges* it rather than leaving it unacknowledged, for two reasons. The sender has
already answered the caller with a `504`, so running the task again would produce a result
nobody can receive (a redelivered task is skipped as expired anyway), and an unacknowledged task
pins the partition's commit frontier for as long as the process lives, so every task behind it
would be re-run after the next restart. A completion the brokers refuse as too large is the
one case where retrying is pointless; it is replaced at once by a short `502
response_too_large`, so the caller gets an error instead of a timeout. A processor that is
stopped mid-retry acknowledges nothing, and the task runs again elsewhere.

This is the right default for inference: running a generation twice after a crash is a waste;
*losing* it is a failed request. The test suite kills a real processor process (SIGKILL) with
a task running and checks that another one runs it and the caller gets exactly one answer.

**Retries only where they cannot duplicate work.** The processor retries a refused connection
(nothing was sent) and an explicit `429`/`503` (the server said "not now" before doing any
work), with exponential backoff and jitter (capped by `max_backoff`). A `Retry-After` is a floor
on the wait, and is not capped: the server knows when it will be ready, and the media server
asks for 30 to 60 seconds when it is not. The caller's deadline is what bounds the wait. A wait
that does not fit before it is not made and the 429/503 is relayed. It never retries after a
timeout or a connection lost mid-response: the server may be halfway through a generation, and
these POSTs are not idempotent. This is also what turns the queue into a shock absorber: a
busy inference server slows consumption and the backlog sits in the broker.

**Backpressure is structural.** A task is read only when one of the topic's `concurrency`
slots is free, so an overloaded inference server throttles the consumption of its topic
instead of accumulating requests in its own memory. The read-ahead inside librdkafka is
deliberately small too, but only to bound memory: partitions, not records, are what an instance
owns, so reading ahead takes nothing from the other instances of the group.

**The sender's memory is bounded in bytes, not only in requests.** `max_inflight_requests`
counts requests, and a few hundred 60 MB uploads would exhaust a machine long before it was
reached, so the sender also keeps a budget (`sender.max_buffered_bytes`, 1 GiB) for the request
bodies it holds, from the first byte read until the brokers acknowledge the record. The rules are
the policy engine's: the budget is charged for bytes *received*, never for a length the client
declared (a client that promises 64 MB and trickles a byte holds a byte), and a request that
would overspend it gets a 503 with `Retry-After`. Three choices are the portal's own. It is a
lock-free counter, not a semaphore, because releasing a semaphore's permits takes a mutex and this
runs for every request. A body that is turned away is *discarded as it arrives* rather than cut
off, for the reason the 413 path does it: a client still writing its upload when the server
answers and closes sees a broken pipe, not the answer. And the charge ends when the producer's
acknowledgement does, not when the response is sent, since a parked request holds no body: at
2 × 600 KiB in flight against a 1 MiB budget, both are accepted. What the budget does not count
is the second copy made while a multi-chunk body is assembled and the producer's own copy (the
latter bounded by `queue_max_bytes`): measured, 0.5 GiB of bodies peaked at 1.25 GiB, hence the
guidance to plan for about three times the budget.

**Priority is separate topics, not a field.** Kafka has no message priorities, and a priority
*within* a topic cannot be honoured without reading everything. `request-portal.image` and
`request-portal.image-priority`
are two queues with their own partitions, concurrency and processors, so a backlog in one
never delays the other (the test suite shows a priority request overtaking a five-deep normal
backlog). Which lane a request takes is a route, chosen by path and/or header.

### What the queue does and does not meter

Backpressure works on whatever a processor's slot is held for. For a call that lasts as long as
the work (tt-media-server's `/v1/images/...`), that is the work, and `concurrency` is how many
requests the server runs at once. Its video endpoints (unless it runs with `USE_ASYNC_VIDEO=false`)
and its generation API are *jobs* instead: they answer `202` with an id at once and render in
the server's own queue, polled at `/v1/jobs/{id}`. A submission releases its server reservation
at acceptance. The topic slot stays occupied through completion publication and acknowledgement.

With Kafka, setting `processor.queue_size_threshold` enables a `GET /tt-liveness` check before
taking a generation task. A server must report `model_ready: true` and a queue size at or below
the threshold. An empty Kafka poll releases the reservation before backoff. A connection refusal
requires a fresh reservation within the remaining request budget. Without the threshold, the
processor rotates through local servers and relies on HTTP responses for backpressure.
With [RabbitMQ](../RABBITMQ.md), each worker checks its own server before pulling work,
uses a default threshold of zero and keeps HTTP retries on that server.

So the video lane is a **durable submit buffer** (an accepted request survives a restart of the
sender, the brokers or the media server) and a **retry buffer** (a full job queue, or a model that
is still loading, is waited for up to the route's timeout instead of failing the caller). It is
not a meter of the devices, and its timeouts are sized for a submission (`request_timeout: 5m`,
and the routes' default of 5m), not for a render. A caller that has given up still has its task
queued until the deadline, so a long deadline on a call that returns in seconds only widens the
window in which abandoned submissions are made. A deployment that runs the media server in
synchronous video mode has the other case, a call that lasts as long as the render, and sizes
`concurrency` to the devices and the timeouts to the longest render.

Real backpressure for jobs would mean the processor keeping its slot until the job is done. That
is a different component: it has to follow the job protocol (poll the job, fetch its output,
cancel it when the caller goes), which differs per API, and it would make the portal part of the
media server's contract instead of a transparent front for it. It is left out (section 7).

## 6. What the real broker taught

The design above was unit- and integration-tested against an in-process bus first; running it
against Redpanda changed two defaults, killing the broker under load taught three more things,
and image-sized bodies a sixth.

1. **librdkafka's `fetch.queue.backoff.ms` defaults to 1000 ms.** When a consumer's local queue
   goes over `queued.min.messages`, librdkafka stops fetching that partition for a full second,
   even if the application drains the queue at once. With a deliberately small read-ahead on the
   processor and the library default on the completions reader, throughput was 73,000 req/s at
   1,024 connections and collapsed to 1,700 req/s with p50 at 1.0 s and p99 at 2.0 s at 2,048:
   latencies quantized to whole seconds, with the broker idle, the consumer-group lag at zero and
   the inference server taking 2 ms. Two metrics added for the occasion pinned it: the time a
   completion spends between being produced and being read by the sender
   (`portal_sender_completion_lag_seconds`) was 1.25 s, while the processor's ack of it took
   1.4 ms. Setting `fetch.queue.backoff.ms=10` on both consumers restored the ceiling:
   82,000 req/s at 2,048 connections. Both metrics stay, because "where did the time go" is
   the question an operator will ask.
2. **`linger.ms=1` costs 2.2 ms.** The producer's batching delay is paid four times per request
   in the worst case (task and completion, each waiting to fill a batch). Measured with one
   connection: 2.8 ms of added latency at `linger.ms=1`, 0.6 ms at `0`, with the same capacity at
   saturation (batches still form naturally while a request is in flight). The default is `0ms`.
3. **After an outage the errors are queued in front of the records.** librdkafka reports a broker
   outage as one error event per failed connection attempt, in the consumer's queue ahead of the
   real records. The first version paused 200 ms after each error, so a 6 s outage (about 70
   queued errors per consumer) became 14 s of draining while the records waited behind them: the
   slowest request took 20.2 s. A consumer loop now goes straight back to the queue after an
   error, and slows down (10 ms) only when 100 errors in a row arrive without a record between
   them, which is a broken consumer rather than a burst. The same outage then costs its own
   length: slowest request 6.2 s, all 38,302 requests answered.
4. **The same events flood the log**: a steady twenty a second per consumer, flat for the 75 s
   it was measured (librdkafka's reconnect backoff does not grow for a consumer with no usable
   broker), and a process has several clients. Warnings and errors from the clients, and from
   the consumer loops, now go through a throttle: the first occurrence of a message is logged,
   then at most one per 10 s with the count it swallowed. A 6 s outage wrote about 44 lines a
   second (sender) and 124 (processor); a 75 s one now writes about one and two.
5. **An outage longer than the session timeout costs one more session timeout.** librdkafka
   expires the consumer's group session on its own side after `session.timeout.ms` of failed
   heartbeats and rejoins as a new member; the restarted broker still has the old member and
   cannot rebalance until that one expires too. Measured: a 45 s outage, first request served
   31 s after the broker came back (30s timeout), 13 s (12s). Static membership
   (`group.instance.id`) would avoid the wait, and was tried: the consumer was then fenced by its
   own earlier identity, a fatal error that silently stopped one topic being consumed. Fatal client
   errors now end the process with an error, for the supervisor to restart, instead of leaving an
   instance that is "ready" and does nothing; static membership stays unsupported.
6. **At image sizes the broker's rate is the limit, and it is not steady.** With 2.7 MB records
   each way the pair did 28-99 req/s against 1,679 req/s straight to the mock, and a thread of the
   processor's librdkafka producer sat at ~97% of a core, which looked like the portal's own cost.
   A bare librdkafka producer without any portal code showed the same: 85-170 records a second
   into the same broker (230-460 MB/s), whether over 4 connections or 4 processes, and two records
   go through per request. The same bench run hours apart, or on a fresh and a used broker, differed
   by 2-3×. It was neither the disk (the same with the log on a page-cache-backed filesystem; a
   direct-I/O `dd` to the data directory gave 431 MB/s, which looked like the answer until that
   test) nor the broker's memory (8× more changed nothing), and a gdb-sampled stack of the hot
   thread showed ordinary producer work (CRC, `sendmsg`, `poll`). The cause on this one-node broker
   is not established; the practical reading is that bytes through Redpanda, not the portal's code,
   set the rate for images, and it has to be measured on the real cluster.

## 7. Deliberately not in this version

The seams exist for each; none was needed to meet the brief.

- **Cancellation.** A client that hangs up does not cancel its queued task (it is skipped only if
  its deadline passes first). A cancel record on the topic, honoured by a processor that
  aborts the upstream call, is the natural addition.
- **Streaming responses.** The processor reads the whole response; `stream: true` bodies arrive
  at the end, whole. Streaming through a queue would mean a chunked completion protocol.
- **Per-tenant fairness.** Lanes separate classes of work; they do not separate tenants within
  a lane.
- **Hot reload.** The config is read at startup (the sender and processor are stateless;
  rolling them is cheap, and parked requests are drained, not dropped).
- **A dead-letter topic.** An undecodable record is counted, logged, answered if its reply
  address survives, and committed past.
- **Claim-check for huge bodies.** Bodies travel in the message, which makes the message-size
  limit of the topic the limit of the request. Storing bodies in object storage and sending a
  reference would lift it at the price of another dependency.
- **Metering of job-based APIs.** See *What the queue does and does not meter*: holding a slot
  until a job is done needs the processor to speak each API's job protocol.
- **Remembering where a job is.** Every call about a job asks every server (section 9). A sender
  could remember the owner and address the call to its processor alone, at the price of a cache
  that has to be right when a server restarts.
- **Streaming a job's output.** A download travels as one completion, whole in memory and under
  the completions topic's message limit. Streaming it would need a chunked completion protocol
  (as streaming responses would) or a direct HTTP path to the owner.
- **TLS and authentication on the sender.** It is an internal component, behind whatever
  authenticates callers; put TLS and authentication there. This matters because the caller's
  `Authorization` is not queued by default (`sender.drop_request_headers`: it would sit on the
  brokers for the retention): the processor calls with its own key, so nothing in the portal path
  checks the caller's key. Verifying it on the sender and then dropping it is the natural
  addition.

## 8. Layout

```
src/
  config/        YAML schema (strict), units, loader (env expansion, validation of everything at once),
                 redaction (what `check` may print)
  routing.rs     the route table: method / path glob / path regex / header predicates -> topic, first match wins
  jobs.rs        the job routes: which paths are calls about a job, where the id is, the probe, the lists
  envelope.rs    the wire format: request, completion and presence <-> record headers + body
  bus/           the only layer that knows about Kafka
    mod.rs         Producer / Consumer / Bus traits
    kafka.rs       librdkafka implementation (producer, task consumers, completions reader, broadcast reader)
    memory.rs      in-process implementation with the same semantics, plus failure injection
    offsets.rs     in-order commits for out-of-order completions
    admin.rs       topic provisioning and verification
  sender/        HTTP server, route -> envelope -> produce -> wait -> replay; pending-request table; reply pump
                 (jobs.rs: a job call to every processor, the verdicts put together, who the processors are)
  processor/     per-topic consumers, concurrency slots, upstream client with retries, completions
                 (publish.rs: a completion is retried until its caller's deadline;
                 jobs.rs: answer job calls for the server next to it, say "I am here")
  http/          listener, admin endpoints, path normalization, header hygiene
  observability/ Prometheus metrics, logging
  cli.rs         sender | processor | check | explain | topics create|list
examples/mock_inference.rs   a stand-in inference server for benchmarks and `docker compose`
scripts/bench.sh             oha -> sender -> Redpanda -> processor -> mock, against the direct path
tests/                       memory-bus integration tests; shipped config and CLI tests; Redpanda tests (need a broker)
```

## 9. Jobs: every processor answers for its own server

The diagram below describes discovery. [RabbitMQ job routing](../RABBITMQ.md#job-calls-and-heartbeats)
also supports direct status, download, cancel and delete calls to a cached processor.
A targeted mutation timeout has an unknown outcome and must not trigger broadcast.


**The problem.** An inference server keeps a job in its own memory: the job table and the result
files die with the process. A call about a job has to be answered by the server that accepted it,
and with several servers behind one address nothing knows which one that is.

**The decision.** No new component and no shared state. One processor runs next to each
inference server, and a call about a job is asked of all of them over the bus that is already
there:

```text
  sender ──► jobs topic (read whole by every processor, no group)
                 │
     processor A ├─► probe A: 404  ──► verdict not_mine ─┐
     processor B ├─► probe B: 200  ──► the call ──► owner ├─► completions ──► sender
     processor C └─► probe C: 404  ──► verdict not_mine ─┘
```

- **The jobs topic is a broadcast.** Task topics are read through a consumer group, so a record
  goes to one processor. The jobs topic is read by every processor with `assign` at the end
  offset, the way a sender reads its completions partition: a record goes to all of them, and
  one that starts later does not replay old calls.
- **The probe decides, the call follows.** A processor first asks its server the route's
  read-only probe. Only a `2xx` there makes it send the call itself. So a call that changes a job
  reaches one server, the owner, although every processor saw it. A status poll is the probe.
- **Verdicts ride on completions.** A processor answers on the sender's completions partition
  with `tt-verdict`: `owner`, `not_mine`, `denied`, `unknown`, or `list`. The sender takes the
  first `owner`. During single-job discovery a denial waits for a possible owner elsewhere.
- **"Not found" needs every processor.** A `404` is passed on only when every processor that was
  there at publication or joined during discovery said `not_mine`, none of them went away since, none said
  `unknown`, and no processor left within `jobs.departure_grace`. Otherwise the answer is
  `503 owner_unknown`: the job may be on the server that did not answer. A wrong `404` makes a
  client drop a job that exists; a `503` makes it ask again.
- **Presence tells the sender who "every processor" is.** Each processor produces a small record
  to the jobs topic every `jobs.heartbeat`, and the senders read the topic for those. A
  processor produces its first one, and is already reading the topic, before it takes its first
  task. The sender waits two heartbeat intervals before allowing a 404. For fixed fleets,
  configure `jobs.expected_processors` with stable IDs so a processor that was already down
  when the sender started cannot be missed. Otherwise the sender only knows observed IDs.
- **Job calls have their own slots.** They do not draw on a topic's `concurrency`, or a poll
  would wait behind the generation it asks about.
- **Lists are joined, and say when they are incomplete.** Each server lists its own jobs; the
  sender caps incoming arrays at `jobs.max_list_bytes` per call and appends each item without
  re-encoding it. When a reply exceeds the remaining budget or a server cannot be asked, the
  caller still gets the jobs of the others, with `x-portal-list-incomplete` set to the number of
  servers left out. The body stays the API's plain array, so the header is the only mark.

**What it costs.** Discovery costs a broker round trip and one probe per server. A targeted
status poll uses a cached owner hint for up to `jobs.owner_poll_timeout` after publication,
bounded by half the remaining time. A timeout preserves the hint and triggers discovery. A download is one completion: whole in memory at both ends,
at most `processor.max_response_bytes`, and stored on the brokers for the retention of the
completions topic. `Range` is passed to the owner, so a larger file can be fetched in pieces.

### Alternatives that were rejected

- **A router in front of the servers** (a separate HTTP service that probes every server, caches
  the owner and streams the call through). It streams downloads and adds a fraction of a
  millisecond, but it is one more thing to deploy, and it needs to discover the servers by
  itself.
- **A shared job store inside the media server.** Every server would read and write job records
  and result files in one place. That changes the media server and adds a dependency to it.
- **Sticky routing by a hash of the job id.** The id is issued by the server after the submit
  was already placed, so it cannot choose the server.
