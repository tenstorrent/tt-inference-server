# Shared retry journal for #5802

For [RabbitMQ](RABBITMQ.md) the journal is required with a DLQ. Offset reconciliation below applies only to Kafka.

Enable this optional processor setting only on a deployment with durable shared storage. Provision a private directory first. All processors serving the same requests need read and write access to the same files, cross-host exclusive file locking, atomic rename and file and directory sync. Use a different directory for each deployment. Keep the directory inaccessible to untrusted writers. An empty local directory on each host defeats failover protection.

```yaml
processor:
  dead_letter_topic: dedicated-test-dead
  retry_journal_dir: /shared/private/portal-retry
```

On Unix, run all processors and recovery tools sharing this directory under the **same effective filesystem UID**, including across hosts and for Kafka deployments. Journal state and `.letter` files are created with mode `0600`. Shared directory group access alone is insufficient. Before upgrading, stop all writers and verify ownership and read/write access to existing state, lock, temporary and index files under that UID. Correct mismatched ownership before restarting. A permission error stalls recovery and withholds the source acknowledgement.

The per-topic `retry.max_attempts` limits HTTP dispatches including the initial request. The processor locks the request UUID, saves the next reservation before sending HTTP and resumes the count on redelivery. Each new UUID starts with zero used slots. Broker publication retries do not consume HTTP attempts. Omitting the setting keeps the previous per-delivery behavior.

The journal contains counts, pending DLQ metadata and terminal markers. Payloads, prompts and HTTP headers are excluded. If journal I/O fails, handling waits instead of spending an unrecorded attempt or committing the source. Monitor I/O and inode consumption. A durable file and a lock file remain per UUID. For isolated runs remove the directory only after all processors have stopped and redelivery is no longer possible. Production deployments need an explicit retention and compaction policy.

## Recovering a pending dead letter

Use the dedicated single-partition, uncompacted DLQ created by the portal, with the default idempotent producer and all replicas acknowledging writes. The processor needs permission to read the DLQ and query its offsets as well as publish to it. Keep the topic and its history for the maximum expected recovery time. Do not delete and recreate it or mix old and new writers during recovery.

The processor holds the per-request lock throughout these steps.

1. Save Pending with the metadata and a null cursor. The first send has not started.
2. Read the end of partition 0 and persist that offset in Pending before submitting the record.
3. On acknowledgement, save Done and then acknowledge the source. If the processor dies before Done, the next owner reads from the saved offset to a snapshot of the end. A matching request key and identical metadata prove the write is present. The processor can save Done without publishing again. If the full range contains no match, it can send the missing record.

The recovery reader uses manual assignment without committing offsets. Timeouts, conflicting metadata, gaps or lost history block the source acknowledgement and trigger another check. Investigate the processor warning and restore access or reconcile missing history before resuming. Older Pending entries without a cursor require history from offset zero. Drain these entries before upgrading if retention has already removed that history.

When [replay](DLQ_REPLAY.md) is configured, eligible failures use a terminal
`Failed` marker in place of `Done`. It records one successor reservation per
failure. Replayed submissions use `Recovered` for the response status and
optional job ID. Each terminal state suppresses HTTP dispatch on redelivery.
Upgrade all processors before enabling this feature. Older builds cannot
read these new states.

## Remaining limits

This handles a kill after broker acknowledgement and before Done. A write still in flight when its producer disappears can become visible after the new owner's snapshot. The check and send are separate operations. Strict exactly-once publication under ambiguous broker outcomes would require fencing and an atomic broker protocol. Deployments without a shared journal retain at-least-once behavior.

A crash after reserving but before dispatch can consume one slot without sending HTTP. Exhaustion with an unknown last response reports `attempt_outcome_unknown`. Recovery of pending DLQ metadata cannot reconstruct a lost HTTP completion. Separate sites without shared storage require a replicated state store.

## Handler panics

For a valid request with a configured dead-letter topic, a caught handler panic is terminal. Replaying an HTTP call after an unknown outcome could start another generation. If exhaustion metadata is already available, the processor publishes that record unchanged. Otherwise it publishes a metadata-only record with reason `processor_panic`, synthetic status 502 and the attempt count. The status describes the failure inside the processor. The caller may time out if completion publication panicked.

Both modes wait for the broker to accept the dead letter before acknowledging the source. With the journal enabled the processor also saves Pending before publication and Done after acknowledgement. A runtime abort, losing power or killing the process is outside this panic handler. The crash windows described above still apply.
