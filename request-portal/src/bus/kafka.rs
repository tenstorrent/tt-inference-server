// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The Kafka implementation of the bus, on librdkafka. Redpanda speaks the
//! Kafka protocol, so this is the Redpanda implementation too.
//!
//! What the settings below are for, because they are the part most worth
//! understanding when tuning:
//!
//! - **Producer**: idempotent, `acks=all`, a short `linger.ms` (the price of
//!   batching, paid twice per request), topic auto-creation off so a typo in a
//!   topic name fails loudly instead of conjuring a topic with 1 MiB limits.
//! - **Task consumers**: a group per topic with the cooperative-sticky
//!   assignor (a rolling restart moves only the partitions that must move),
//!   auto-commit of *explicitly stored* offsets (see [`OffsetTracker`]), a small
//!   read-ahead (it bounds memory and what is fetched again when a partition
//!   moves; the partitions an instance owns are its own however much it has
//!   read), and a long `max.poll.interval.ms` because one task may run for
//!   minutes.
//! - **Completion consumer**: no group membership at all. It is assigned one
//!   partition at its *current end offset, resolved before the sender takes its
//!   first request*, so no completion can slip past between producing a request
//!   and starting to listen.

use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use rdkafka::client::ClientContext;
use rdkafka::config::{ClientConfig, RDKafkaLogLevel};
use rdkafka::consumer::{
    BaseConsumer, CommitMode, Consumer as _, ConsumerContext, Rebalance, StreamConsumer,
};
use rdkafka::error::{KafkaError, RDKafkaErrorCode};
use rdkafka::message::{Header, Headers as _, Message, OwnedHeaders, Timestamp};
use rdkafka::producer::{FutureProducer, FutureRecord, Producer as _};
use rdkafka::topic_partition_list::{Offset, TopicPartitionList};
use rdkafka::util::Timeout;
use tokio::sync::watch;

use super::offsets::OffsetTracker;
use super::{
    Bus, BusError, Consumer, Delivery, Headers, OutRecord, Producer, RecvError, SendError,
};
use crate::config::Config;
use crate::config::loader::ENVELOPE_HEADROOM;
use crate::config::model::KafkaConfig;
use crate::observability::logging::Throttle;

/// What a client is for; selects its properties and names it in the broker's
/// logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Producer,
    Tasks,
    Completions,
    Admin,
}

impl Role {
    fn as_str(self) -> &'static str {
        match self {
            Self::Producer => "producer",
            Self::Tasks => "tasks",
            Self::Completions => "completions",
            Self::Admin => "admin",
        }
    }
}

/// The largest record any topic of this deployment may carry, with room for
/// the envelope's headers. Client-side size limits are derived from it.
pub fn max_record_bytes(config: &Config) -> u64 {
    config
        .topics
        .values()
        .map(|t| t.max_message_bytes.0)
        .chain([config.completions.max_message_bytes.0])
        .chain(config.jobs.iter().map(|j| j.max_message_bytes.0))
        .max()
        .unwrap_or(1 << 20)
        + ENVELOPE_HEADROOM
}

/// librdkafka properties common to every client: where the brokers are, who
/// we are, how we authenticate. `kafka.extra` is applied last and wins.
pub fn client_config(
    k: &KafkaConfig,
    role: Role,
    instance: &str,
    max_record_bytes: u64,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<ClientConfig, BusError> {
    let mut c = ClientConfig::new();
    c.set("bootstrap.servers", k.brokers.trim());
    c.set(
        "client.id",
        format!("{}-{}-{instance}", k.client_id, role.as_str()),
    );
    c.set("socket.nagle.disable", "true");
    c.set("socket.keepalive.enable", "true");
    // Brokers close idle connections; librdkafka reconnects on demand and the
    // default would log every one of them as a warning.
    c.set("log.connection.close", "false");
    c.set("allow.auto.create.topics", "false");
    c.set("statistics.interval.ms", "0");
    c.set("message.max.bytes", max_record_bytes.to_string());
    c.set_log_level(RDKafkaLogLevel::Warning);

    let s = &k.security;
    c.set("security.protocol", s.protocol.as_librdkafka());
    if let Some(sasl) = &s.sasl {
        let read = |name: &str| {
            env(name).filter(|v| !v.is_empty()).ok_or_else(|| {
                BusError::new(format!(
                    "environment variable {name} (kafka.security.sasl) is not set"
                ))
            })
        };
        c.set("sasl.mechanism", sasl.mechanism.as_librdkafka());
        c.set("sasl.username", read(&sasl.username_env)?);
        c.set("sasl.password", read(&sasl.password_env)?);
    }
    if let Some(p) = &s.tls.ca_file {
        c.set("ssl.ca.location", p.to_string_lossy());
    }
    if let Some(p) = &s.tls.cert_file {
        c.set("ssl.certificate.location", p.to_string_lossy());
    }
    if let Some(p) = &s.tls.key_file {
        c.set("ssl.key.location", p.to_string_lossy());
    }
    if !s.tls.verify_hostname {
        c.set("ssl.endpoint.identification.algorithm", "none");
    }

    match role {
        Role::Producer => {
            let p = &k.producer;
            c.set("linger.ms", p.linger.0.as_millis().to_string());
            c.set("compression.type", p.compression.as_librdkafka());
            c.set("acks", p.acks.as_librdkafka());
            c.set("enable.idempotence", p.idempotence.to_string());
            c.set(
                "queue.buffering.max.messages",
                p.queue_max_messages.to_string(),
            );
            c.set(
                "queue.buffering.max.kbytes",
                (p.queue_max_bytes.0 / 1024).max(1).to_string(),
            );
            c.set(
                "message.timeout.ms",
                p.delivery_timeout.0.as_millis().to_string(),
            );
        }
        Role::Tasks | Role::Completions => {
            // A message larger than this makes the fetch fail and retry larger.
            c.set("fetch.message.max.bytes", max_record_bytes.to_string());
            c.set(
                "fetch.max.bytes",
                max_record_bytes.max(50 * 1024 * 1024).to_string(),
            );
            c.set(
                "receive.message.max.bytes",
                (max_record_bytes.max(50 * 1024 * 1024) + 1024 * 1024).to_string(),
            );
            c.set("enable.partition.eof", "false");
            c.set(
                "session.timeout.ms",
                k.consumer.session_timeout.0.as_millis().to_string(),
            );
            c.set(
                "max.poll.interval.ms",
                k.consumer.max_poll_interval.0.as_millis().to_string(),
            );
        }
        Role::Admin => {}
    }

    for (key, value) in &k.extra {
        c.set(key, value);
    }
    Ok(c)
}

fn task_consumer_config(
    k: &KafkaConfig,
    instance: &str,
    max_record_bytes: u64,
    group: &str,
    prefetch: usize,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<ClientConfig, BusError> {
    let mut c = client_config(k, Role::Tasks, instance, max_record_bytes, env)?;
    c.set("group.id", group);
    // Offsets are stored by hand once a task is finished, and committed
    // periodically in the background: finished work is not redone after a
    // restart, unfinished work is.
    c.set("enable.auto.commit", "true");
    c.set("auto.commit.interval.ms", "1000");
    c.set("enable.auto.offset.store", "false");
    c.set("auto.offset.reset", "earliest");
    c.set("partition.assignment.strategy", "cooperative-sticky");
    // Read ahead a little, not a hundred thousand records. A partition belongs
    // to one instance of the group, so reading ahead takes nothing from the
    // others; it costs memory, and is fetched again if the partition moves.
    c.set(
        "queued.min.messages",
        (prefetch.saturating_mul(4)).clamp(64, 100_000).to_string(),
    );
    c.set(
        "queued.max.messages.kbytes",
        ((max_record_bytes / 1024) * 2).max(32 * 1024).to_string(),
    );
    // When the local queue is above the threshold above, librdkafka postpones
    // the next fetch for this long: 1000 ms by default, i.e. a stall of a
    // whole second whenever a burst exceeds a small read-ahead. Re-check soon.
    c.set("fetch.queue.backoff.ms", "10");
    for (key, value) in &k.extra {
        c.set(key, value);
    }
    Ok(c)
}

fn completions_consumer_config(
    k: &KafkaConfig,
    instance: &str,
    max_record_bytes: u64,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<ClientConfig, BusError> {
    let mut c = client_config(k, Role::Completions, instance, max_record_bytes, env)?;
    // librdkafka insists on a group id even when partitions are assigned by
    // hand; nothing is ever committed under it.
    c.set(
        "group.id",
        format!("{}.completions.{instance}", k.client_id),
    );
    c.set("enable.auto.commit", "false");
    c.set("enable.auto.offset.store", "false");
    c.set("auto.offset.reset", "latest");
    // This reader drains its queue as fast as records arrive, so there is no
    // reason to throttle its read-ahead (and the fetch backoff below makes sure
    // that a burst never leaves completions waiting on the broker).
    c.set("fetch.queue.backoff.ms", "10");
    for (key, value) in &k.extra {
        c.set(key, value);
    }
    Ok(c)
}

/// Latches the first error a client reports as unrecoverable. librdkafka calls
/// these "fatal": a static group member fenced by another instance, an
/// idempotent producer that can no longer guarantee ordering. The client is
/// unusable from then on, and a process that keeps answering `/readyz` with 200
/// while one of its clients is dead is worse than one that restarts, so the
/// binary watches this and exits; everything in flight is redelivered by design.
pub struct Fatal {
    reason: watch::Sender<Option<String>>,
}

impl Default for Fatal {
    fn default() -> Self {
        Self {
            reason: watch::Sender::new(None),
        }
    }
}

impl Fatal {
    /// Record `reason` unless an earlier one is already recorded.
    pub fn trip(&self, reason: impl Into<String>) {
        self.reason.send_if_modified(|current| {
            let first = current.is_none();
            if first {
                *current = Some(reason.into());
            }
            first
        });
    }

    pub fn reason(&self) -> Option<String> {
        self.reason.borrow().clone()
    }

    /// Resolves with the reason once a client has failed fatally.
    pub async fn tripped(&self) -> String {
        let mut rx = self.reason.subscribe();
        let reason = match rx.wait_for(Option::is_some).await {
            Ok(current) => current.clone(),
            Err(_) => None,
        };
        match reason {
            Some(reason) => reason,
            // The sender lives in `self`, so the wait cannot end any other way.
            None => std::future::pending().await,
        }
    }
}

/// Forwards librdkafka's own log to `tracing`, tracks whether the brokers are
/// reachable, and keeps the offset tracker in step with partition moves.
///
/// Warnings and errors go through a [`Throttle`]: with the brokers down,
/// librdkafka raises the same connection failure about twenty times a second
/// per client, both as a log line and as an error event.
pub struct PortalContext {
    role: Role,
    healthy: Arc<AtomicBool>,
    fatal: Arc<Fatal>,
    tracker: Option<Arc<OffsetTracker>>,
    noise: Throttle,
}

impl PortalContext {
    fn new(
        role: Role,
        healthy: Arc<AtomicBool>,
        fatal: Arc<Fatal>,
        tracker: Option<Arc<OffsetTracker>>,
    ) -> Self {
        Self {
            role,
            healthy,
            fatal,
            tracker,
            noise: Throttle::default(),
        }
    }
}

impl ClientContext for PortalContext {
    fn log(&self, level: RDKafkaLogLevel, fac: &str, message: &str) {
        let role = self.role.as_str();
        // Every unrecoverable condition, whatever the client or the cause, is
        // logged by librdkafka under this facility.
        if fac == "FATAL" {
            self.fatal.trip(format!("{role}: {message}"));
        }
        match level {
            RDKafkaLogLevel::Emerg
            | RDKafkaLogLevel::Alert
            | RDKafkaLogLevel::Critical
            | RDKafkaLogLevel::Error => {
                if let Some(suppressed) = self.noise.admit(message, Instant::now()) {
                    tracing::error!(target: "librdkafka", role, fac, suppressed, "{message}")
                }
            }
            RDKafkaLogLevel::Warning => {
                if let Some(suppressed) = self.noise.admit(message, Instant::now()) {
                    tracing::warn!(target: "librdkafka", role, fac, suppressed, "{message}")
                }
            }
            RDKafkaLogLevel::Notice | RDKafkaLogLevel::Info => {
                tracing::info!(target: "librdkafka", role, fac, "{message}")
            }
            RDKafkaLogLevel::Debug => tracing::debug!(target: "librdkafka", role, fac, "{message}"),
        }
    }

    fn error(&self, error: KafkaError, reason: &str) {
        if matches!(error, KafkaError::Global(RDKafkaErrorCode::AllBrokersDown)) {
            self.healthy.store(false, Ordering::Relaxed);
        }
        let key = format!("{error} {reason}");
        if let Some(suppressed) = self.noise.admit(&key, Instant::now()) {
            tracing::warn!(role = self.role.as_str(), %error, reason, suppressed, "kafka client error");
        }
    }
}

impl ConsumerContext for PortalContext {
    fn post_rebalance(&self, _consumer: &BaseConsumer<Self>, rebalance: &Rebalance<'_>) {
        let (what, tpl) = match rebalance {
            Rebalance::Assign(tpl) => ("assigned", tpl),
            Rebalance::Revoke(tpl) => ("revoked", tpl),
            Rebalance::Error(e) => {
                tracing::warn!(error = %e, "kafka rebalance error");
                return;
            }
        };
        for e in tpl.elements() {
            if let Some(tracker) = &self.tracker {
                tracker.reset(e.partition());
            }
            tracing::info!(
                topic = e.topic(),
                partition = e.partition(),
                "partition {what}"
            );
        }
    }
}

type Stream = StreamConsumer<PortalContext>;

pub struct KafkaBus {
    kafka: KafkaConfig,
    instance: String,
    max_record_bytes: u64,
    probe_topic: String,
    healthy: Arc<AtomicBool>,
    fatal: Arc<Fatal>,
    producer: Arc<KafkaProducer>,
}

impl KafkaBus {
    /// Manual assignment, bounded by the watermarks at the start of the read.
    /// A scan streams metadata through the callback, never buffers a whole log.
    pub(crate) async fn history(
        &self,
        topic: String,
        partition: i32,
        exact: Option<i64>,
        mut visit: impl FnMut(Delivery) + Send + 'static,
    ) -> Result<(), BusError> {
        let mut cc = completions_consumer_config(
            &self.kafka,
            &self.instance,
            self.max_record_bytes,
            &Self::env(),
        )?;
        cc.set("enable.auto.commit", "false")
            .set("enable.auto.offset.store", "false")
            .set("allow.auto.create.topics", "false")
            .set("auto.offset.reset", "error")
            .set("isolation.level", "read_committed");
        let timeout = self.metadata_timeout();
        tokio::task::spawn_blocking(move || {
            let reader: BaseConsumer = cc.create().map_err(BusError::new)?;
            let (low, high) = reader
                .fetch_watermarks(&topic, partition, timeout)
                .map_err(BusError::new)?;
            let mut cursor = exact.unwrap_or(low);
            if cursor < low || cursor >= high {
                return Ok(());
            }
            let mut tpl = TopicPartitionList::new();
            tpl.add_partition_offset(&topic, partition, Offset::Offset(cursor))
                .map_err(BusError::new)?;
            reader.assign(&tpl).map_err(BusError::new)?;
            while cursor < high {
                let m = reader
                    .poll(timeout)
                    .ok_or_else(|| BusError::new("history read timed out"))?
                    .map_err(BusError::new)?;
                if m.topic() != topic || m.partition() != partition || m.offset() != cursor {
                    if exact.is_some() {
                        return Ok(());
                    }
                    return Err(BusError::new("gap in retained dead-letter history"));
                }
                visit(to_delivery(&m));
                if exact.is_some() {
                    break;
                }
                cursor += 1;
            }
            Ok(())
        })
        .await
        .map_err(BusError::new)?
    }

    pub fn connect(config: &Config, instance: &str) -> Result<Arc<Self>, BusError> {
        let max = max_record_bytes(config);
        let healthy = Arc::new(AtomicBool::new(true));
        let fatal = Arc::new(Fatal::default());
        let env = |n: &str| std::env::var(n).ok();
        let cc = client_config(&config.kafka, Role::Producer, instance, max, &env)?;
        let ctx = PortalContext::new(Role::Producer, healthy.clone(), fatal.clone(), None);
        let inner: FutureProducer<PortalContext> = cc
            .create_with_context(ctx)
            .map_err(|e| BusError::new(format!("creating the Kafka producer: {e}")))?;
        Ok(Arc::new(Self {
            kafka: config.kafka.clone(),
            instance: instance.to_string(),
            max_record_bytes: max,
            probe_topic: config.completions.topic.clone(),
            healthy: healthy.clone(),
            fatal,
            producer: Arc::new(KafkaProducer { inner, healthy }),
        }))
    }

    /// Trips when any client of this bus fails in a way it cannot recover from.
    pub fn fatal(&self) -> Arc<Fatal> {
        self.fatal.clone()
    }

    /// Check the brokers every few seconds so readiness follows reality:
    /// librdkafka reports "all brokers down" but never "back up".
    pub fn spawn_health_probe(
        self: &Arc<Self>,
        mut shutdown: watch::Receiver<bool>,
    ) -> tokio::task::JoinHandle<()> {
        let bus = self.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(5)) => {}
                    _ = shutdown.changed() => return,
                }
                let b = bus.clone();
                let ok = tokio::task::spawn_blocking(move || {
                    b.producer
                        .inner
                        .client()
                        .fetch_metadata(Some(&b.probe_topic), Duration::from_secs(3))
                        .is_ok()
                })
                .await
                .unwrap_or(false);
                if ok != bus.healthy.swap(ok, Ordering::Relaxed) {
                    if ok {
                        tracing::info!("kafka brokers reachable again");
                    } else {
                        tracing::warn!("kafka brokers unreachable");
                    }
                }
            }
        })
    }

    fn metadata_timeout(&self) -> Duration {
        self.kafka.metadata_timeout.0
    }

    fn env() -> impl Fn(&str) -> Option<String> {
        |n: &str| std::env::var(n).ok()
    }
}

struct KafkaProducer {
    inner: FutureProducer<PortalContext>,
    healthy: Arc<AtomicBool>,
}

fn map_send_error(e: KafkaError) -> SendError {
    match e {
        KafkaError::MessageProduction(RDKafkaErrorCode::QueueFull) => SendError::QueueFull,
        KafkaError::MessageProduction(RDKafkaErrorCode::MessageSizeTooLarge) => SendError::TooLarge,
        other => SendError::Failed(other.to_string()),
    }
}

#[async_trait]
impl Producer for KafkaProducer {
    async fn send(&self, rec: OutRecord) -> Result<(), SendError> {
        let mut headers = OwnedHeaders::new_with_capacity(rec.headers.len());
        for (key, value) in rec.headers.iter() {
            headers = headers.insert(Header {
                key,
                value: Some(&value[..]),
            });
        }
        let mut record = FutureRecord::<[u8], [u8]>::to(&rec.topic)
            .key(&rec.key[..])
            .payload(&rec.payload[..])
            .headers(headers)
            .timestamp(rec.timestamp_ms);
        if let Some(p) = rec.partition {
            record = record.partition(p);
        }
        // The payload was copied into the producer's queue: the caller's
        // buffers are free as soon as `send_result` returns, but the borrow
        // lives until the end of this function, so drop the heavy part first.
        match self.inner.send_result(record) {
            Ok(delivery) => {
                drop(rec);
                match delivery.await {
                    Ok(Ok(_)) => {
                        if !self.healthy.load(Ordering::Relaxed) {
                            self.healthy.store(true, Ordering::Relaxed);
                        }
                        Ok(())
                    }
                    Ok(Err((e, _))) => Err(map_send_error(e)),
                    Err(_) => Err(SendError::Failed("the producer was shut down".into())),
                }
            }
            Err((e, _)) => Err(map_send_error(e)),
        }
    }

    fn healthy(&self) -> bool {
        self.healthy.load(Ordering::Relaxed)
    }

    async fn flush(&self, timeout: Duration) {
        let producer = self.inner.clone();
        let _ = tokio::task::spawn_blocking(move || {
            if let Err(e) = producer.flush(Timeout::After(timeout)) {
                tracing::warn!(error = %e, "flushing the Kafka producer");
            }
        })
        .await;
    }
}

struct KafkaConsumer {
    inner: Arc<Stream>,
    topic: String,
    /// Present for task consumers, which commit; absent for the completions
    /// reader, which never does.
    tracker: Option<Arc<OffsetTracker>>,
}

fn to_delivery(m: &rdkafka::message::BorrowedMessage<'_>) -> Delivery {
    let headers = m
        .headers()
        .map(|hs| {
            let mut out = Headers::with_capacity(hs.count());
            for i in 0..hs.count() {
                let h = hs.get(i);
                out.push(
                    Cow::Owned(h.key.to_string()),
                    Bytes::copy_from_slice(h.value.unwrap_or_default()),
                );
            }
            out
        })
        .unwrap_or_default();
    Delivery {
        partition: m.partition(),
        offset: m.offset(),
        timestamp_ms: match m.timestamp() {
            Timestamp::CreateTime(ms) | Timestamp::LogAppendTime(ms) => Some(ms),
            Timestamp::NotAvailable => None,
        },
        key: m.key().map(Bytes::copy_from_slice),
        headers,
        payload: m.payload().map(Bytes::copy_from_slice).unwrap_or_default(),
    }
}

#[async_trait]
impl Consumer for KafkaConsumer {
    async fn recv(&self) -> Result<Delivery, RecvError> {
        match self.inner.recv().await {
            Ok(m) => {
                let d = to_delivery(&m);
                if let Some(t) = &self.tracker {
                    t.begin(d.partition, d.offset);
                }
                Ok(d)
            }
            Err(e) => Err(RecvError::Transient(e.to_string())),
        }
    }

    async fn ack(&self, partition: i32, offset: i64) {
        let Some(tracker) = &self.tracker else { return };
        if let Some(done_through) = tracker.complete(partition, offset)
            && let Err(e) = self
                .inner
                .store_offset(&self.topic, partition, done_through)
        {
            // The partition moved to another instance in the meantime; that
            // instance will redo what is not committed.
            tracing::debug!(topic = %self.topic, partition, error = %e, "offset not stored");
        }
    }

    async fn close(&self) {
        let consumer = self.inner.clone();
        let commits = self.tracker.is_some();
        let _ = tokio::task::spawn_blocking(move || {
            if commits
                && let Err(e) = consumer.commit_consumer_state(CommitMode::Sync)
                && !matches!(e, KafkaError::ConsumerCommit(RDKafkaErrorCode::NoOffset))
            {
                tracing::warn!(error = %e, "final offset commit");
            }
            consumer.unsubscribe();
        })
        .await;
    }
}

#[async_trait]
impl Bus for KafkaBus {
    async fn read_at(
        &self,
        topic: &str,
        partition: i32,
        offset: i64,
    ) -> Result<Option<Delivery>, BusError> {
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        self.history(topic.into(), partition, Some(offset), move |d| {
            let _ = tx.try_send(d);
        })
        .await?;
        Ok(rx.recv().await)
    }

    async fn probe_dead_letter(
        &self,
        record: &OutRecord,
        from: Option<i64>,
    ) -> Result<super::DeadLetterProbe, BusError> {
        use super::DeadLetterProbe;
        let producer = self.producer.clone();
        let record = record.clone();
        let timeout = self.metadata_timeout();
        // Create a reader only for an uncertain send. Never join a group,
        // store offsets, or use a reset policy that could silently skip data.
        let reader = if from.is_some() {
            let mut cc = completions_consumer_config(
                &self.kafka,
                &self.instance,
                self.max_record_bytes,
                &Self::env(),
            )?;
            cc.set("enable.auto.commit", "false")
                .set("enable.auto.offset.store", "false")
                .set("allow.auto.create.topics", "false")
                .set("auto.offset.reset", "error")
                .set("isolation.level", "read_committed");
            Some(cc)
        } else {
            None
        };
        tokio::task::spawn_blocking(move || {
            let topic = record.topic.as_ref();
            let (low, high) = producer
                .inner
                .client()
                .fetch_watermarks(topic, 0, timeout)
                .map_err(BusError::new)?;
            let mut cursor = from.unwrap_or(high);
            if low < 0 || cursor < low || cursor > high {
                return Err(BusError::new(format!(
                    "DLQ history unavailable for {topic}[0] from {cursor} (retained {low}..{high})"
                )));
            }
            if cursor == high {
                return Ok(DeadLetterProbe::Absent { next: high });
            }
            let consumer: BaseConsumer = reader
                .ok_or_else(|| BusError::new("missing DLQ reader"))?
                .create()
                .map_err(BusError::new)?;
            let mut tpl = TopicPartitionList::new();
            tpl.add_partition_offset(topic, 0, Offset::Offset(cursor))
                .map_err(BusError::new)?;
            consumer.assign(&tpl).map_err(BusError::new)?;
            // The portal provisions an uncompacted, non-transactional DLQ.
            // A gap, timeout or rebalance is not proof that a key is missing.
            while cursor < high {
                let message = consumer
                    .poll(timeout)
                    .ok_or_else(|| BusError::new("DLQ read timed out"))?
                    .map_err(BusError::new)?;
                if message.offset() != cursor {
                    return Err(BusError::new("incomplete DLQ history"));
                }
                if message.key() == Some(record.key.as_ref()) {
                    if message.payload() != Some(record.payload.as_ref()) {
                        return Err(BusError::new("conflicting dead-letter metadata"));
                    }
                    return Ok(DeadLetterProbe::Present);
                }
                cursor += 1;
            }
            Ok(DeadLetterProbe::Absent { next: high })
        })
        .await
        .map_err(BusError::new)?
    }

    fn producer(&self) -> Arc<dyn Producer> {
        self.producer.clone()
    }

    async fn tasks(
        &self,
        topic: &str,
        group: &str,
        prefetch: usize,
    ) -> Result<Arc<dyn Consumer>, BusError> {
        let tracker = Arc::new(OffsetTracker::default());
        let cc = task_consumer_config(
            &self.kafka,
            &self.instance,
            self.max_record_bytes,
            group,
            prefetch,
            &Self::env(),
        )?;
        let ctx = PortalContext::new(
            Role::Tasks,
            self.healthy.clone(),
            self.fatal.clone(),
            Some(tracker.clone()),
        );
        let consumer: Stream = cc
            .create_with_context(ctx)
            .map_err(|e| BusError::new(format!("creating the consumer for {topic}: {e}")))?;
        consumer
            .subscribe(&[topic])
            .map_err(|e| BusError::new(format!("subscribing to {topic}: {e}")))?;
        Ok(Arc::new(KafkaConsumer {
            inner: Arc::new(consumer),
            topic: topic.to_string(),
            tracker: Some(tracker),
        }))
    }

    async fn completions(
        &self,
        reply: &crate::envelope::ReplyAddress,
    ) -> Result<Arc<dyn Consumer>, BusError> {
        let partition = reply
            .partition
            .ok_or_else(|| BusError::new("missing Kafka reply partition"))?;
        self.tail(&reply.topic, vec![partition]).await
    }

    async fn broadcast(&self, topic: &str) -> Result<Arc<dyn Consumer>, BusError> {
        let partitions = self.partition_count(topic).await?;
        self.tail(topic, (0..partitions as i32).collect()).await
    }

    async fn partition_count(&self, topic: &str) -> Result<usize, BusError> {
        let b = self.producer.clone();
        let topic_owned = topic.to_string();
        let timeout = self.metadata_timeout();
        let md = tokio::task::spawn_blocking(move || {
            b.inner.client().fetch_metadata(Some(&topic_owned), timeout)
        })
        .await
        .map_err(BusError::new)?
        .map_err(|e| BusError::new(format!("fetching metadata for {topic}: {e}")))?;
        let t = md
            .topics()
            .iter()
            .find(|t| t.name() == topic)
            .ok_or_else(|| BusError::new(format!("topic {topic} does not exist")))?;
        if t.error().is_some() {
            return Err(BusError::new(format!("topic {topic} does not exist")));
        }
        Ok(t.partitions().len())
    }

    async fn missing_topics(&self, topics: &[String]) -> Result<Vec<String>, BusError> {
        let mut missing = Vec::new();
        for topic in topics {
            match self.partition_count(topic).await {
                Ok(_) => {}
                Err(e) if e.0.contains("does not exist") => missing.push(topic.clone()),
                Err(e) => return Err(e),
            }
        }
        Ok(missing)
    }
}

impl KafkaBus {
    /// A reader of `partitions` of `topic` that starts at their current ends
    /// and belongs to no group.
    async fn tail(&self, topic: &str, partitions: Vec<i32>) -> Result<Arc<dyn Consumer>, BusError> {
        let cc = completions_consumer_config(
            &self.kafka,
            &self.instance,
            self.max_record_bytes,
            &Self::env(),
        )?;
        let ctx = PortalContext::new(
            Role::Completions,
            self.healthy.clone(),
            self.fatal.clone(),
            None,
        );
        let consumer: Stream = cc
            .create_with_context(ctx)
            .map_err(|e| BusError::new(format!("creating the completions consumer: {e}")))?;

        // Resolve the end offsets now: "latest" is resolved lazily by librdkafka,
        // and a record produced in between would be skipped.
        let timeout = self.metadata_timeout();
        let consumer = Arc::new(consumer);
        let mut tpl = TopicPartitionList::new();
        for partition in partitions {
            let topic_owned = topic.to_string();
            let c = consumer.clone();
            let high = tokio::task::spawn_blocking(move || {
                c.fetch_watermarks(&topic_owned, partition, timeout)
                    .map(|(_, high)| high)
            })
            .await
            .map_err(BusError::new)?
            .map_err(|e| {
                BusError::new(format!(
                    "reading the end of {topic}[{partition}] (does the topic exist, with that partition?): {e}"
                ))
            })?;
            tpl.add_partition_offset(topic, partition, Offset::Offset(high))
                .map_err(BusError::new)?;
        }
        consumer
            .assign(&tpl)
            .map_err(|e| BusError::new(format!("assigning {topic}: {e}")))?;
        Ok(Arc::new(KafkaConsumer {
            inner: consumer,
            topic: topic.to_string(),
            tracker: None,
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::config::loader::parse_with_env;
    use crate::config::{Mode, model::Config};

    fn config(kafka: &str) -> Config {
        let yaml = format!(
            "version: 1\nkafka: {kafka}\ntopics: {{ image: {{ upstream: m }} }}\nroutes: [{{ topic: image }}]\nupstreams: {{ m: {{ url: 'http://h:1' }} }}\n"
        );
        parse_with_env(&yaml, std::path::Path::new("t"), Mode::Both, &|_| None).unwrap()
    }

    /// Raw values: `config_map()` masks secrets such as `sasl.password`.
    fn props(c: &ClientConfig) -> BTreeMap<String, String> {
        c.config_map()
            .keys()
            .map(|k| (k.to_string(), c.get(k).unwrap_or_default().to_string()))
            .collect()
    }

    fn no_env(_: &str) -> Option<String> {
        None
    }

    #[test]
    fn the_producer_is_idempotent_and_never_creates_topics() {
        let c = config("{ brokers: 'rp:9092' }");
        let p = props(&client_config(&c.kafka, Role::Producer, "i1", 1 << 20, &no_env).unwrap());
        assert_eq!(p["bootstrap.servers"], "rp:9092");
        assert_eq!(p["client.id"], "request-portal-producer-i1");
        assert_eq!(p["enable.idempotence"], "true");
        assert_eq!(p["acks"], "all");
        assert_eq!(p["linger.ms"], "0");
        assert_eq!(p["allow.auto.create.topics"], "false");
        assert_eq!(p["security.protocol"], "plaintext");
    }

    #[test]
    fn task_consumers_store_offsets_by_hand_and_share_a_group() {
        let c = config("{ brokers: 'rp:9092' }");
        let p = props(
            &task_consumer_config(&c.kafka, "i1", 1 << 20, "request-portal.image", 8, &no_env)
                .unwrap(),
        );
        assert_eq!(p["group.id"], "request-portal.image");
        assert_eq!(p["enable.auto.offset.store"], "false");
        assert_eq!(p["enable.auto.commit"], "true");
        assert_eq!(p["auto.offset.reset"], "earliest");
        assert_eq!(p["partition.assignment.strategy"], "cooperative-sticky");
        assert_eq!(
            p["queued.min.messages"], "64",
            "a small read-ahead, floor 64"
        );
        assert_eq!(
            p["fetch.queue.backoff.ms"], "10",
            "librdkafka's 1000 ms default stalls a consumer for a second after a burst"
        );
        let big =
            props(&task_consumer_config(&c.kafka, "i1", 1 << 20, "g", 1000, &no_env).unwrap());
        assert_eq!(big["queued.min.messages"], "4000");
    }

    #[test]
    fn the_completions_reader_never_commits_and_starts_at_the_end() {
        let c = config("{ brokers: 'rp:9092' }");
        let p =
            props(&completions_consumer_config(&c.kafka, "sender-a", 1 << 20, &no_env).unwrap());
        assert_eq!(p["enable.auto.commit"], "false");
        assert_eq!(p["auto.offset.reset"], "latest");
        assert_eq!(p["group.id"], "request-portal.completions.sender-a");
        assert_eq!(p["fetch.queue.backoff.ms"], "10");
    }

    #[test]
    fn message_size_limits_follow_the_topics() {
        let c = config("{ brokers: 'rp:9092' }");
        let max = max_record_bytes(&c);
        assert_eq!(
            max,
            64 * 1024 * 1024 + ENVELOPE_HEADROOM,
            "the completions topic is the largest by default"
        );
        let p = props(&client_config(&c.kafka, Role::Tasks, "i", max, &no_env).unwrap());
        assert_eq!(p["message.max.bytes"], max.to_string());
        assert_eq!(p["fetch.message.max.bytes"], max.to_string());
        assert!(
            p["receive.message.max.bytes"].parse::<u64>().unwrap()
                > p["fetch.max.bytes"].parse::<u64>().unwrap()
        );
    }

    #[test]
    fn sasl_credentials_come_from_the_environment() {
        let c = config(
            "{ brokers: 'rp:9092', security: { protocol: sasl_ssl, sasl: { mechanism: SCRAM-SHA-256, username_env: RP_USER, password_env: RP_PASS }, tls: { ca_file: /etc/ca.pem, verify_hostname: false } } }",
        );
        let env = |n: &str| match n {
            "RP_USER" => Some("portal".to_string()),
            "RP_PASS" => Some("s3cret".to_string()),
            _ => None,
        };
        let p = props(&client_config(&c.kafka, Role::Producer, "i", 1 << 20, &env).unwrap());
        assert_eq!(p["security.protocol"], "sasl_ssl");
        assert_eq!(p["sasl.mechanism"], "SCRAM-SHA-256");
        assert_eq!(p["sasl.username"], "portal");
        assert_eq!(p["sasl.password"], "s3cret");
        assert_eq!(p["ssl.ca.location"], "/etc/ca.pem");
        assert_eq!(p["ssl.endpoint.identification.algorithm"], "none");

        let err = client_config(&c.kafka, Role::Producer, "i", 1 << 20, &no_env).unwrap_err();
        assert!(
            err.0.contains("RP_USER") && err.0.contains("is not set"),
            "{err}"
        );
    }

    #[test]
    fn extra_properties_win_over_everything() {
        let c = config(
            "{ brokers: 'rp:9092', extra: { linger.ms: '20', 'socket.send.buffer.bytes': '1048576' } }",
        );
        let p = props(&client_config(&c.kafka, Role::Producer, "i", 1 << 20, &no_env).unwrap());
        assert_eq!(p["linger.ms"], "20");
        assert_eq!(p["socket.send.buffer.bytes"], "1048576");
        let t = props(&task_consumer_config(&c.kafka, "i", 1 << 20, "g", 8, &no_env).unwrap());
        assert_eq!(t["socket.send.buffer.bytes"], "1048576");
    }

    #[test]
    fn send_errors_are_classified() {
        assert!(matches!(
            map_send_error(KafkaError::MessageProduction(RDKafkaErrorCode::QueueFull)),
            SendError::QueueFull
        ));
        assert!(matches!(
            map_send_error(KafkaError::MessageProduction(
                RDKafkaErrorCode::MessageSizeTooLarge
            )),
            SendError::TooLarge
        ));
        assert!(matches!(
            map_send_error(KafkaError::MessageProduction(
                RDKafkaErrorCode::UnknownTopicOrPartition
            )),
            SendError::Failed(_)
        ));
    }

    #[tokio::test]
    async fn the_fatal_latch_keeps_the_first_reason_and_wakes_waiters() {
        let fatal = Arc::new(Fatal::default());
        assert!(fatal.reason().is_none());
        let waiter = tokio::spawn({
            let fatal = fatal.clone();
            async move { fatal.tripped().await }
        });
        tokio::task::yield_now().await;
        assert!(!waiter.is_finished(), "nothing has failed yet");

        fatal.trip("first");
        fatal.trip("second");
        assert_eq!(waiter.await.unwrap(), "first");
        assert_eq!(fatal.reason().as_deref(), Some("first"));
        // Late waiters see it too.
        assert_eq!(fatal.tripped().await, "first");
    }

    #[test]
    fn only_librdkafkas_fatal_facility_trips_the_latch_not_an_outage() {
        let fatal = Arc::new(Fatal::default());
        let ctx = PortalContext::new(Role::Tasks, Arc::default(), fatal.clone(), None);
        ctx.log(
            RDKafkaLogLevel::Error,
            "FAIL",
            "Connect to ipv4#10.0.0.1:9092 failed: Connection refused",
        );
        ctx.error(
            KafkaError::Global(RDKafkaErrorCode::AllBrokersDown),
            "1/1 brokers are down",
        );
        assert!(fatal.reason().is_none(), "an outage is recoverable");

        ctx.log(
            RDKafkaLogLevel::Emerg,
            "FATAL",
            "Fatal error: Broker: Static consumer fenced by other consumer with same group.instance.id",
        );
        let reason = fatal.reason().expect("tripped");
        assert!(
            reason.starts_with("tasks: ") && reason.contains("fenced"),
            "{reason}"
        );
    }
}
