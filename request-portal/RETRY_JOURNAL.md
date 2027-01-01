# Shared retry journal for #5802

A configured [RabbitMQ](RABBITMQ.md) dead-letter queue requires the journal.

Enable this optional processor setting only on a deployment with durable shared storage. Provision a private directory first. All processors serving the same requests need read and write access to the same files, cross-host exclusive file locking, atomic rename and file and directory sync. Use a different directory for each deployment. Keep the directory inaccessible to untrusted writers. An empty local directory on each host defeats failover protection.

```yaml
processor:
  dead_letter_topic: dedicated-test-dead
  retry_journal_dir: /shared/private/portal-retry
```

On Unix, run all processors and recovery tools sharing this directory under the **same effective filesystem UID**, including across hosts. Journal state and `.letter` files are created with mode `0600`. Shared directory group access alone is insufficient. Before upgrading, stop all writers and verify ownership and read/write access to existing state, lock, temporary and index files under that UID. Correct mismatched ownership before restarting. A permission error stalls recovery and withholds the source acknowledgement.

The per-topic `retry.max_attempts` limits HTTP dispatches including the initial request. The processor locks the request UUID, saves the next reservation before sending HTTP and resumes the count on redelivery. Each new UUID starts with zero used slots. Broker publication retries do not consume HTTP attempts. Omitting the setting keeps the previous per-delivery behavior.

The journal contains counts, pending DLQ metadata and terminal markers. Payloads, prompts and HTTP headers are excluded. If journal I/O fails, handling waits instead of spending an unrecorded attempt or acknowledging the source. Monitor I/O and inode consumption. A durable file and a lock file remain per UUID. For isolated runs remove the directory only after all processors have stopped and redelivery is no longer possible. Production deployments need an explicit retention and compaction policy.

## Recovering a pending dead letter

1. The processor saves `Pending` with the metadata and timestamp under the request lock.
2. It publishes the metadata to the DLQ and waits for RabbitMQ to confirm the publication.
3. It writes the `.letter` index entry and saves the terminal journal state (`Done` or `Failed`).
4. It acknowledges the original task on the channel that delivered it.

If the process dies after publication but before the terminal save, redelivery resumes from
`Pending`. The processor publishes the same metadata again without repeating HTTP dispatch.
A duplicate DLQ entry is possible because the broker confirm and the journal update are
separate operations. Replay uses the failed request UUID and durable successor reservation
to coordinate duplicate entries. See [controlled replay](DLQ_REPLAY.md).

## Remaining limits

A crash after reserving but before dispatch can consume one slot without sending HTTP. Exhaustion with an unknown last response reports `attempt_outcome_unknown`. Recovery of pending DLQ metadata cannot reconstruct a lost HTTP completion. Separate sites without shared storage require a replicated state store.

## Handler panics

For a valid request with a configured dead-letter topic, a caught handler panic is terminal. Replaying an HTTP call after an unknown outcome could start another generation. If exhaustion metadata is already available, the processor publishes that record unchanged. Otherwise it publishes a metadata-only record with reason `processor_panic`, synthetic status 502 and the attempt count. The status describes the failure inside the processor. The caller may time out if completion publication panicked.

The same publication and acknowledgement order applies. A runtime abort, losing power or killing the process is outside this panic handler. The crash windows described above still apply.
