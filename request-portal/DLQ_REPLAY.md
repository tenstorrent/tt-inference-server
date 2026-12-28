<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
-->

# Controlled recovery of dead letters

Use replay to resubmit a failed asynchronous POST after a transient outage.
The original caller already received an error or timed out. A replay has no
waiting HTTP client. The operator retrieves the submission status and job ID
through the private journal and can then use the usual authenticated job API.

**Keep the path list empty until the upstream guarantees durable deduplication.**
Every destination for an allowed path must atomically claim the original
`x-portal-id`, reject a different payload for the same identity and return
the existing job ID on duplicates, including across sites and restarts.
An ordinary generation endpoint that creates a fresh job on every POST is
unsafe. This feature does not implement upstream idempotency. Confirm that the
caller permits recovery after an error and that the input is still authorized.
For unknown outcomes, reconcile with the owner before taking further action.

## Enablement

Upgrade all processors first. Drain pending work before any downgrade. Use
one private [shared journal](RETRY_JOURNAL.md) per deployment with reliable
cross-host file locks, atomic rename and durable file and directory sync.
All processors, workers and operators must see the same files, topic mapping,
path policy and budgets. Keep clocks synchronized. Do not mix versions that
interpret replay envelopes or journal states differently.

Merge these settings into the existing configuration. The example path stands
for a service that implements the contract above.

```yaml
processor:
  dead_letter_topic: request-portal.dead-letter
  retry_journal_dir: /shared/private/portal-retry
dlq_replay:
  enabled: false
  payload_dir: /shared/private/replay-payloads  # RabbitMQ only, omit for Kafka
  idempotent_paths: [/v1/generations/example/deduplicated]
  initial_backoff: 30s
  max_backoff: 5m
  max_replays: 3
  max_request_age: 30m
  concurrency: 2
  admin_listen: 127.0.0.1:9904
```

The path list authorizes manual replay and recording of eligible failures.
The switch enables the separate worker command. Running the processor never
starts a worker. For Kafka use an idempotent producer with all acknowledgements.
Restrict task and DLQ writes to trusted services. For Kafka grant the operator read access
to retained requests, metadata and watermarks, and task produce access only
where replay is authorized. The Kafka worker additionally needs group access.
Protect the admin endpoint and configuration. Use the existing TLS/SASL
settings and current processor credentials. Replay cannot reauthenticate the
original caller. Use service-owned inputs and isolate tenant namespaces.

## RabbitMQ recovery

Start with [the AMQPS example](config/rabbitmq.yml) and [queue provisioning](RABBITMQ.md).
Keep the task and DLQ queues in an isolated vhost. Workers compete for the
DLQ itself. An independent consumer can remove work before the worker sees it.
Use the CLI for non-consuming inspection.

The replay worker uses a push subscription to the metadata queue. Each
republished generation goes through the [same pull and capacity checks](RABBITMQ.md#pulling-generation-requests)
as an initial submission. An acknowledged republication can wait in the task
queue until a processor has capacity. The original deadline still applies.

A quorum queue discards acknowledged deliveries. The processor writes a
private UUID.request file for each eligible failure before publishing the
dead letter. It contains the validated request including the prompt. The
separate journal binds its SHA-256 digest to the failed UUID and source
routing key. The DLQ contains only metadata and uses the UUID as message ID.
Channel delivery tags never serve as offsets. With no paths enrolled the
processor saves no replay payloads. Older failures cannot be backfilled.

Provision payload_dir as a separate 0700 directory on encrypted shared
storage with the same service UID on each host. Files use mode 0600.
Encryption and cleanup are operator responsibilities. Keep all directories
private and protect backups. I/O errors during archival withhold source
acknowledgement. Purge request files and abandoned temporary copies after
the earlier of the original deadline and the root age limit. Account for
clock skew and coordinate cleanup with writers. Retain the journal and
metadata index through all redelivery windows. Missing files yield
`source_missing`. Changed bytes or mismatched identity yield
`source_mismatch`. Neither case permits a new dispatch.

List and inspect read the shared journal and UUID.letter index offline,
including failures already consumed by a worker. The index is a history,
independent of current queue depth. Dry-run validates the private copy
without a broker connection. For publication, workers and operators need
write access to the task exchange. Workers also need DLQ read permission.
A confirmed publish followed by a crash before the journal update can
produce duplicate messages. The durable reservation handles redelivery.

## Manual recovery

```sh
export REQUEST_PORTAL_CONFIG=/etc/request-portal.yml
request-portal check --mode processor
request-portal dlq list
request-portal dlq inspect --id "$ID"
request-portal dlq replay --id "$ID" --dry-run
request-portal dlq replay --id "$ID"
request-portal dlq inspect --id "$ID"
```

Each subcommand also accepts `-c FILE`. For Kafka, list streams retained metadata from a
snapshot of the single DLQ partition. Manual selection scans that log without
joining a group or committing offsets. Dry-run checks the current state and
source without reserving a successor, writing journal state or publishing.
It cannot predict subsequent retention, authorization or broker failures.

A `published` result contains the successor UUID and means the broker acknowledged
the new request. A repeated command for that failure reports `duplicate` and
the same UUID. Ineligible requests exit nonzero. Inspect the original ID to
follow the journal chain, including a pending reservation. If the child
exhausts its HTTP budget, use that child's ID for the next manual replay.
Repeating the original ID cannot allocate another child.

For a recovered 202, use the final entry's `processor` to locate the serving deployment and poll
`GET /v1/jobs/{job_id}` on the owning service or via an owner-aware gateway.
Use its normal authenticated download API when complete. A 202 only confirms
submission. The portal retains a bounded path-safe string from the response
field `id`. A missing ID, unknown outcome or unavailable owner needs operator
reconciliation. No response body, signed URL, credentials or prompt goes into
the journal, metrics or dead letter. No message goes to the old reply address.
Synchronous results and callbacks to the original client are outside this flow.

## Eligibility and retention

* Only exhausted pre-dispatch connection failures (502) and configured retry
  responses 429 and 503 qualify. The DLQ key, parsed failure metadata and
  durable `Failed` entry must agree. A legacy `Done` could describe a successful
  request. It remains inspectable through the DLQ but cannot authorize replay.
  Panics, unknown final attempts and permanent errors cannot authorize replay.
* Only exact allowlisted JSON POST paths are accepted. The body must be an
  object, with `async` true if present. Use only endpoints that default to
  asynchronous submission. Query strings and headers other than Content-Type,
  Accept, Accept-Encoding, User-Agent and X-Request-ID are rejected. This
  excludes Authorization, Cookie and API keys. Never put credentials in request
  bodies or the allowed headers. The worker does not resolve expired input URLs.
* The Kafka reader manually assigns the configured source topic, partition and
  offset. It checks the record key, envelope UUID, timestamp, deadline and
  replay marker. Missing offsets return `source_missing`. A different ID,
  malformed envelope or inconsistent source returns `source_mismatch`.
  There is no offset reset, payload reconstruction or fallback to a newer record.
* The original absolute request deadline and root age bound all cycles. A
  replay never extends either. With the sample five-minute sender timeout,
  that deadline normally wins over the thirty-minute age limit. Manual replay
  skips the worker's backoff, so observe the upstream's recovery guidance.
* On Kafka keep task records uncompacted and available through the recovery window.
  The supplied one-hour task retention and 24-hour DLQ retention differ.
  Monitor actual low watermarks, including size-based eviction. Keep journal
  entries and upstream deduplication records beyond all possible redelivery
  and recovery windows. Never reset these files or recreate a topic in place.
  The design trusts Kafka record immutability and access controls. Each
  successor republishes the request on its original protected task topic,
  starting a new retention interval for that copy. No extra payload store
  is required inside this window. Longer recovery would require separately
  authorized encrypted storage, retention rules and a new deadline policy.

## Worker and failure windows

Set `dlq_replay.enabled: true` and run `request-portal dlq worker -c FILE`.
RabbitMQ workers acknowledge deliveries individually after handling. On Kafka the dedicated group is `<processor.consumer_group>.dlq-replay.<dead_letter_topic>`.
A single partition has one active group owner. Additional instances provide
failover. Delayed records wait outside the concurrency limit. The worker
bounds outstanding metadata to 1,024 records. Backoff for cycle n starts
from the persisted failure time and is the smaller of `initial_backoff * 2^n`
and `max_backoff`, capped at expiry. The first failure has n = 0.

1. The processor stages failure metadata, obtains a DLQ receipt, persists
   `Failed` and acknowledges the input. A worker observing `Pending` waits
   for reconciliation. It can continue processing unrelated failures.
2. Under the parent journal lock, manual and automatic recovery reserve
   one successor UUID before publication. The task key and `tt-id` use that
   UUID. The `tt-replay-parent` header points to the failed request. The
   processor checks this reservation and sends the root UUID upstream as
   `x-portal-id`. The original journal and HTTP budget stay intact.
3. After broker acknowledgement the worker persists the receipt and acknowledges
   the DLQ delivery. A crash before publication reuses the reservation. A crash
   after sending but before the durable receipt can publish the same successor
   twice. Its shared journal serializes dispatch and suppresses terminal
   redelivery. An HTTP acceptance followed by a crash before result persistence
   can still require upstream deduplication or leave the result unknown.
   **Delivery is at least once. There is no exactly-once execution guarantee.**
4. A replay has a fresh per-topic HTTP budget. With unchanged settings,
   `retry.max_attempts * (1 + dlq_replay.max_replays)` bounds HTTP reservations
   across the whole chain, including the first request. For 10 attempts and
   three replays the limit is 40. Broker retries reuse the same identity.
   Ineligible records, expired work, missing sources and exhausted chains are
   acknowledged as terminal skips. Infrastructure errors retry with backoff.
   The Kafka group's contiguous commit watermark waits for earlier unfinished records.
5. Disconnects and rebalances can redeliver work. The journal lock and stable reservations
   coordinate old and new workers. SIGTERM or Ctrl-C stops intake, drains
   for `processor.graceful_shutdown`, cancels unfinished tasks and closes
   the consumer. Uncommitted work can return on the next assignment.

## Monitoring and verification

The worker exposes the existing admin endpoints including `/metrics` on
`dlq_replay.admin_listen` (null disables it). All replay series are unlabelled.

| Metric | Meaning |
| --- | --- |
| `portal_dlq_replay_attempts_total` | Broker send attempts |
| `portal_dlq_replay_success_total` | Confirmed republications, independent of job success |
| `portal_dlq_replay_failures_total` | Worker infrastructure failures, including retries |
| `portal_dlq_replay_skipped_total` | Other refused, expired or invalid inputs |
| `portal_dlq_replay_exhausted_total` | Replay limit reached |
| `portal_dlq_replay_duplicates_total` | Previously published successors |
| `portal_dlq_replay_source_missing_total` | Missing source records |
| `portal_dlq_replay_duration_seconds` | Active validation and publication time |
| `portal_dlq_replay_inflight` | Active replay operations |

Run local checks from `request-portal/` with no broker credentials.

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --lib --test replay --test cli --test memory_budget \
  --test pipeline --test resilience --test shipped_config
```

The ignored RabbitMQ test creates unique durable queues and an exchange in a
disposable vhost. It runs a synthetic HTTP server, verifies that another channel can pull a task while the processor is busy, closes that channel without ACK, consumes the original 503,
and verifies the recovered job ID after worker replay. Only with explicit
permission, set REQUEST_PORTAL_TEST_AMQPS_URL and REQUEST_PORTAL_TEST_AMQP_CA,
REQUEST_PORTAL_TEST_AMQP_CERT and REQUEST_PORTAL_TEST_AMQP_KEY to the staging
URI and PEM paths. Run the following and retire the disposable vhost afterward.

```sh
cargo test --locked --test replay staging_rabbitmq_recovery -- --ignored --exact
```

For Kafka staging, use the fixtures from [#5811](https://github.com/tenstorrent/tt-inference-server/pull/5811)
in a separate checkout. Install its Python dependencies and set its
`REQUEST_PORTAL_TEST_BROKERS` and TLS variables. The command below only checks
configuration. Append `--run` only with explicit authorization for a test cluster.
It provisions temporary topics, runs synthetic manual and worker recovery,
checks duplicate handling and job retrieval, then requests cleanup.

```sh
cargo build --locked
PYTHONPATH=/path/to/5811/request-portal/scripts/staging \
  python3 scripts/staging_replay.py --binary target/debug/request-portal
```

Validate real broker rebalances, SIGKILL around publication, cross-host
locking and the destination's deduplication contract separately before rollout.
