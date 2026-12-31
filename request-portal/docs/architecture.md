<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
-->

# Architecture and decisions

The policy engine sends HTTP requests to the sender. A single RabbitMQ direct
exchange carries generation submissions, completion messages, job operations,
heartbeats and dead letters. The sender chooses a routing key. It does not
need a list of processors to submit a new generation.

| Traffic | Binding | Delivery |
|---|---|---|
| Generation, including replay | One durable quorum queue per configured task key | A ready worker pulls one task with `basic.get` |
| Completion | Exclusive queue per sender, bound to `<completions.topic>:<sender ID>` | Push to the original sender |
| Job discovery, lists and heartbeats | Exclusive queues bound to `jobs.topic` | Push to each subscriber |
| Known job owner | Same processor queue also bound to `<jobs.topic>:<processor ID>` | Push to the named processor |
| Dead letter | Dedicated quorum queue bound to `processor.dead_letter_topic` | Competing replay workers use `basic.consume` |

## Request lifetime

The sender registers a pending UUID before publishing. The request carries its
HTTP body, routing metadata, absolute deadline and reply address. The processor
returns a completion using the same UUID. A sender disconnect removes its
exclusive queue and pending calls cannot move to another sender. A publisher
confirm indicates broker acceptance. It cannot prove HTTP execution or delivery
of the result to the original caller.

Generation workers share a connection and use separate channels for their
queues. One Tokio worker per server URL checks `GET /tt-liveness` and requires
`model_ready` and `queue_size <= queue_size_threshold`. It only pulls when
a queue slot is free. An empty pull immediately returns that slot. Different
workers can make progress independently. Workers rotate among eligible queues.

A worker serializes HTTP dispatches to its server, including retries. Once HTTP
finishes it can check capacity again while the task retains its concurrency
slot through publication and acknowledgement. For an asynchronous generation,
`202 Accepted` and the job ID complete the submission. Rendering can continue
afterwards. The server's readiness report determines when more work can start.

## Failure boundaries

The processor acknowledges a delivery using its channel-local tag. An interrupted
channel can cause redelivery even after the server accepted the operation.
The [shared journal](../RETRY_JOURNAL.md) reserves attempts by task UUID
before HTTP dispatch and records terminal states. It does not make upstream
execution atomic with message acknowledgement.

The processor explicitly publishes failure metadata to the DLQ. Broker forwarding
of the entire task would also copy prompts and headers. A replayable payload
therefore has separate, restricted storage. [Controlled recovery](../DLQ_REPLAY.md)
validates the payload and reserves a successor UUID under the failed task's
lock. Each successor follows the normal generation path and preserves the root
identifier sent upstream. The journal receives its result because the original
HTTP request has already ended. Automatic recovery requires explicit enrollment
and durable upstream deduplication.

## Job ownership

The sender tracks live processors via heartbeat messages. It caches the
processor for a job, and each processor caches the local server. Each lookup
still obtains current status from the server. Unknown ownership triggers
discovery on the shared key. An owner can answer even if a peer is missing.
A missing or uncertain reply prevents a definitive negative result.

Job operations have a separate concurrency budget. A cached owner can receive
a targeted operation, with an ownership probe before a mutation. A timeout
after dispatching a cancellation or deletion can mean the operation succeeded.
The sender avoids broadcasting a second mutation in that case.
See [job routing](../RABBITMQ.md#job-calls-and-heartbeats) for fallback rules.

## Code map

- `src/bus/rabbit.rs` declares bindings, encodes messages and handles confirms and ACKs.
- `src/bus/memory.rs` simulates routing and failures for local tests.
- `src/routing.rs`, `src/jobs.rs` and `src/envelope.rs` define the routes and wire contracts.
- `src/sender/` owns pending HTTP calls, job discovery and completion matching.
- `src/processor/pull.rs` schedules work. `upstream.rs` implements HTTP dispatch and retry.
- `src/processor/journal.rs` and `replay.rs` implement recovery.
- `src/cli.rs` exposes the service, configuration, provisioning and recovery commands.
