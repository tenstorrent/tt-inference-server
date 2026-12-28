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

## Pulling generation requests

The sender publishes a persistent request to a shared quorum queue. Each data
center runs a processor with its own list of compatible media servers. Use
`--topics` to restrict it to the queues its local servers can handle.

1. Wait for one local processing slot (`topics.<name>.concurrency`).
2. Probe unlocked servers in parallel with `GET /tt-liveness`. Require HTTP 200,
   `model_ready: true` and numeric `queue_size <= processor.queue_size_threshold`.
   The RabbitMQ threshold defaults to zero. A missing field, invalid JSON,
   failed request or timeout (1 second) cannot authorize a pull. If no server
   qualifies, wait 50 ms before rechecking. Other data centers can still pull.
3. Keep the first successful reservation and release the others. Call AMQP
   `basic.get` once with manual acknowledgement. An empty queue releases the
   reservation immediately. Idle polling backs off from 10 ms to 250 ms.
   Every new pull requires a fresh probe.
4. Check deadline and journal state before dispatch. Keep the reservation
   during HTTP retries on the chosen server. Release it when HTTP returns,
   including a 202 response for an asynchronous job. Complete the usual
   response, journal and dead-letter processing before acknowledging the task.
   Shutdown stops polling and drains started tasks. Unacknowledged deliveries
   become available again when the channel closes.

One reader per queue issues one get at a time. Different servers can handle
requests in parallel. For example, with concurrency 4 and two eligible servers,
at most two submissions to that pool can be active at once. Topics using the
same upstream share reservations inside a processor. Give each server one
owning processor and group its URLs under one upstream. The probe is a
snapshot. It cannot reserve hardware across independent processes or prevent
external submissions. Python reports waiting tasks, while C++ video counts
running work too (see #5827). A zero threshold cannot guarantee idle hardware.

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

* A durable direct exchange routes persistent tasks and plain JSON dead letters to same-named quorum queues. The processor explicitly publishes terminal metadata after its HTTP retry budget. Do not configure a broker dead-letter exchange forwarding raw requests to this queue. Set broker message limits high enough for media plus framing. Configure storage alarms and reject-publish overflow. Provisioning sets x-delivery-limit to -1 to avoid losing tasks on repeated restarts. Monitor poison messages.
* Consumers on each durable queue compete regardless of Kafka group settings. Kafka partition, retention and replication settings do not provision RabbitMQ policies. Each live reply listener has an exclusive queue bound to `<completions>:<partition>`. Job broadcasts bind one exclusive queue per subscriber. These transient messages can disappear when listeners leave. The wire format for non-DLQ messages is a four-byte big-endian metadata length, JSON array of key bytes, ordered header pairs and timestamp, then binary body.
* Wait for publisher confirms and reject returned mandatory publications. Acknowledge each source delivery separately after terminal processing. Connection loss requires supervised restart. Delivery tags are channel-scoped. Only request UUIDs identify failures across restarts. A crash between confirmation and journal commit can repeat the same dead letter. Deduplicate by request UUID. No exactly-once execution guarantee.
* Follow [journal storage requirements](RETRY_JOURNAL.md). Each confirmed failure also has an atomic UUID.letter metadata index for non-consuming inspection. Keep index and journal records until all corresponding redelivery and recovery windows have closed. Queue acknowledgement removes the original payload.

Before rollout verify mTLS, permissions, maximum media size, returned unroutable publications, quorum failover, cross-host locks, consumer restarts and transient replies against an isolated staging vhost.
