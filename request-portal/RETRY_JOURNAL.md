# Shared retry journal for #5802

Enable this optional processor setting only on a deployment with durable shared storage. Provision a private directory first. All processors serving the same requests need read and write access to the same files, cross-host exclusive file locking, atomic rename and file and directory sync. Use a different directory for each deployment. Keep the directory inaccessible to untrusted writers. An empty local directory on each host defeats failover protection.

```yaml
processor:
  dead_letter_topic: dedicated-test-dead
  retry_journal_dir: /shared/private/portal-retry
```

The per-topic `retry.max_attempts` limits HTTP dispatches including the initial request. The processor locks the request UUID, saves the next reservation before sending HTTP and resumes the count on redelivery. Each new UUID starts with zero used slots. Broker publication retries do not consume HTTP attempts. Omitting the setting keeps the previous per-delivery behavior.

The journal contains counts, pending DLQ metadata and terminal markers. Payloads, prompts and HTTP headers are excluded. If journal I/O fails, handling waits instead of spending an unrecorded attempt or committing the source. Monitor I/O and inode consumption. A durable file and a lock file remain per UUID. For isolated runs remove the directory only after all processors have stopped and redelivery is no longer possible. Production deployments need an explicit retention and compaction policy.

## Failure windows

A crash after reserving but before dispatch can consume one slot without sending HTTP. Exhaustion with an unknown last response reports `attempt_outcome_unknown`. Replaying a pending failure resumes the DLQ write. A completed marker suppresses further writes. Kafka acknowledgement and saving the completed marker are separate writes. A crash in between may duplicate a DLQ record. Recovery of pending DLQ metadata does not reconstruct a lost HTTP completion. There is no guarantee of exactly-once inference or exactly-once publication. Use a transactional broker outbox or equivalent atomic publish and offset protocol for strict terminal deduplication. Separate sites without shared storage require a replicated state store.

## Handler panics

For a valid request with a configured dead-letter topic, a caught handler panic is terminal. Replaying an HTTP call after an unknown outcome could start another generation. If exhaustion metadata is already available, the processor publishes that record unchanged. Otherwise it publishes a metadata-only record with reason `processor_panic`, synthetic status 502 and the attempt count. The status describes the failure inside the processor. The caller may time out if completion publication panicked.

Both modes wait for the broker to accept the dead letter before acknowledging the source. With the journal enabled the processor also saves Pending before publication and Done after acknowledgement. A runtime abort, losing power or killing the process is outside this panic handler. The crash windows described above still apply.
