# RabbitMQ for Request Portal

Use [config/rabbitmq.yml](config/rabbitmq.yml) on every component. Choose one transport per deployment. Drain the old Kafka deployment separately before cutover. Use a fresh vhost and journal directory. A Kafka topic name can be reused as an exact routing key. No data, ACLs, offsets or certificates migrate automatically.

## Provisioning

Each task or dead-letter routing key must bind to exactly one queue. Processors compete on that queue. For job broadcasts, every subscriber binds its own exclusive queue to the same exact key, so each subscriber receives a copy.

If you already provisioned an exchange of type `topic`, choose a new `rabbitmq.exchange` name such as `request-portal.direct`. RabbitMQ cannot change the type in place. Drain outstanding requests and stop the old components before switching. Run `topics create` with the new name and restart all components with the same configuration. Existing queue names and routing keys can stay unchanged.

Ask the broker owner for an AMQPS hostname, vhost, CA chain and a service identity. Set REQUEST_PORTAL_AMQPS_URL through a secret manager, for example `amqps://USER:PASSWORD@HOST:5671/VHOST` with percent-encoded components. For certificate login use `amqps://HOST:5671/VHOST?auth_mechanism=external` only when the broker maps the certificate to an authorized account. TLS verifies the server hostname. Mount PEM client chain and unencrypted PKCS#8 private key read-only for mTLS. Omit both for server-only TLS. Reuse existing files only with broker owner approval and matching trust, identity and usage.

```sh
export REQUEST_PORTAL_CONFIG=config/rabbitmq.yml
request-portal check
request-portal topics create
request-portal topics list
request-portal processor
# Run in another process with the same configuration
request-portal sender
```

The provisioning identity needs configure, write and read access for declarations and bindings. Alternatively have the broker owner provision these. List passively checks existence and reports ready counts. Verify bindings and policies separately. Runtime users publish to the direct exchange, consume assigned queues and need permission to declare and bind exclusive temporary queues for replies and job broadcasts. Restrict publishing to trusted portal components. Use a dedicated exchange without alternate exchanges.

## Job calls and heartbeats

The example enables `jobs.topic: request-portal.jobs` for status, lists,
downloads, cancellation, deletion and processor heartbeats. Each subscriber
binds its own temporary queue to this exact key on the direct exchange.
Do not provision a shared task queue for this key. Job calls use push delivery
and a separate concurrency limit of 16 per processor. New video submissions,
including `i2v` and `ref2va`, still go to `request-portal.video`.

Each processor binds the **same exclusive queue** to a second key,
`<jobs.topic>:<processor.instance_id>`, before its first heartbeat. Use unique
processor IDs and keep the combined key within 255 bytes. For example, a
known owner in DC1 receives status, download, cancel and delete requests
on `request-portal.jobs:processor-dc1` if its instance ID is `processor-dc1`.
Discovery, lists and heartbeats still use the shared key. Upgrade processors
before senders so both bindings exist before targeted calls begin.

A successful status lookup populates the owner caches. For downloads,
cancellation and deletion the processor first probes ownership with a fresh
GET, even on a local cache hit. A negative or inconclusive probe permits
broadcast discovery because the requested operation has not been dispatched.
Authorization denial is final. The owner's response, including a failed
operation, is returned without repeating the operation.

Targeted status polls wait up to `jobs.owner_poll_timeout` (default 250 ms),
capped at half the remaining deadline. Downloads and mutations have the full
remaining time. A matching mandatory return (NO_ROUTE) triggers immediate
discovery. A download timeout returns 504 without a second transfer.
If a mutation reply never arrives, the Sender returns HTTP 504 `job_outcome_unknown`.
Check job status before retrying. There is no automatic broadcast on a
mutation timeout because the server may already have acted.

## Pulling generation requests

The sender publishes a persistent request to a shared quorum queue. Each data
center runs a processor with its own list of compatible media servers. Use
`--topics` to restrict it to the queues its local servers can handle.

Run one processor per data center. It starts one asynchronous worker per
local server URL across all configured pools. Each worker opens one channel
per assigned queue on the shared RabbitMQ connection. Size the broker's
channel limit accordingly. Use one canonical URL per server. Different DNS
aliases or independent processes can bypass this local coordination.

1. Skip queues already at their local concurrency limit. If all are full,
   recheck after a local handler finishes or after 50 ms.
2. Probe the worker's server with `GET /tt-liveness`. Require HTTP 200,
   `model_ready: true` and numeric `queue_size <= processor.queue_size_threshold`
   (default 0). Missing fields, invalid JSON, failures and timeouts (1 s)
   fail the check. Retry after 50 ms if the server cannot accept work.
3. Acquire a queue slot and issue one manual-ack `basic.get`. An empty
   result frees the slot immediately. Try the next eligible queue, reusing
   the probe for consecutive queues in the same pool. After an empty scan,
   back off from 10 ms to 250 ms. After a delivery, reset the backoff and
   start the next scan at the following queue. Queue names confer no priority.
4. Check the deadline and journal before dispatch. Each worker submits one
   HTTP request at a time, including retries. After HTTP returns, the worker
   can probe again while response publication and journal updates finish.
   A 202 can leave generation running on the server. Shutdown stops polling
   and drains started handlers. Closing a channel requeues unacknowledged work.

`topics.<name>.concurrency` caps outstanding work for one queue across all
workers in this processor. The slot stays occupied through completion handling
and the ACK attempt. With two ready servers and concurrency 4, at most two
HTTP submissions run concurrently. With concurrency 1, the second server
must wait for that queue or try a different queue. Higher limits allow
more pending completions. They do not increase the number of servers.

Readiness is a snapshot. External submissions can change it. Python reports
waiting tasks, while C++ video counts running work too (see #5827). A zero
threshold cannot guarantee idle hardware.

Task queues have no prefetch or registered push consumer. A zero subscription
count in `topics list` is expected. Distribution depends on which processor
pulls first. Replies, job broadcasts and the DLQ replay worker retain push
subscriptions. Kafka configurations continue rotating servers unless the
threshold is explicitly set.

### Validation

Run `cargo test --locked --test pipeline queue_admission` with loopback access.
For authorized staging, use two processors with distinct local pools. Keep
both busy and verify that messages remain ready. Free one server and check
that only its processor submits a job. Repeat across disconnects before ACK.
Measure idle probe traffic, time to first dispatch and throughput under load.
Every pull adds a broker round trip and idle backoff can increase latency.

## Delivery

* A durable direct exchange routes persistent tasks and plain JSON dead letters to same-named quorum queues. The processor explicitly publishes terminal metadata after its HTTP retry budget. Do not configure a broker dead-letter exchange forwarding raw requests to this queue. Set `rabbitmq.max_message_size` (default 16 MiB) no higher than the broker's `max_message_size` on every node. The limit applies to the entire encoded message, including framing. To carry larger media, raise both limits and check the HTTP body limits. Oversized submissions fail with 413 and oversized completions use a small 502 response. Configure storage alarms and reject-publish overflow. Provisioning sets x-delivery-limit to -1 to avoid losing tasks on repeated restarts. Monitor poison messages.
* Consumers on each durable queue compete regardless of Kafka group settings. Kafka partition, retention and replication settings do not provision RabbitMQ policies. Each sender binds an exclusive queue to `<completions>:<sender-instance>` (for example `request-portal.completions:sender-1`). Use unique live sender IDs and keep the combined key within 255 bytes. RabbitMQ requests omit `tt-reply-partition`. The processor routes by `tt-reply-to` and the sender correlates by request UUID. Only Kafka uses `sender.reply_partition` and `completions.partitions`. Drain outstanding requests and upgrade senders and processors together when switching from partition-based bindings. Job broadcasts bind one exclusive queue per subscriber. These transient messages can disappear when listeners leave. The wire format for non-DLQ messages is a four-byte big-endian metadata length, JSON array of key bytes, ordered header pairs and timestamp, then binary body.
* Wait for publisher confirms and reject returned mandatory publications. Acknowledge each source delivery separately after terminal processing. Connection loss requires supervised restart. Delivery tags are channel-scoped. Only request UUIDs identify failures across restarts. A crash between confirmation and journal commit can repeat the same dead letter. Deduplicate by request UUID. No exactly-once execution guarantee.
* Follow [journal storage requirements](RETRY_JOURNAL.md). Each confirmed failure also has an atomic UUID.letter metadata index for non-consuming inspection. Keep index and journal records until all corresponding redelivery and recovery windows have closed. Queue acknowledgement removes the original payload.

Before rollout verify mTLS, permissions, maximum media size, returned unroutable publications, quorum failover, cross-host locks, consumer restarts and transient replies against an isolated staging vhost.
