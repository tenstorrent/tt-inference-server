// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Message transport for RabbitMQ, Kafka and local tests.
//!
//! The sender and the processor talk to these traits only. [`kafka`] is the
//! real thing (librdkafka, so Redpanda and Apache Kafka alike); [`memory`] is
//! an in-process stand-in with the same delivery semantics that lets the whole
//! request path be tested without a broker, with failures injected on demand.
//!
//! Everything on the bus is a [`Record`]: a key, Kafka-style headers and a
//! value. The [`envelope`](crate::envelope) module decides what goes in them.

pub mod admin;
pub mod kafka;
pub mod memory;
pub mod offsets;
pub mod rabbit;

use std::borrow::Cow;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;

/// Kafka record headers: ordered, and a key may repeat.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Headers(Vec<(Cow<'static, str>, Bytes)>);

impl Headers {
    pub fn with_capacity(n: usize) -> Self {
        Self(Vec::with_capacity(n))
    }

    pub fn push(&mut self, key: impl Into<Cow<'static, str>>, value: impl Into<Bytes>) {
        self.0.push((key.into(), value.into()));
    }

    /// The first value under `key`.
    pub fn get(&self, key: &str) -> Option<&Bytes> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(|v| std::str::from_utf8(v).ok())
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Bytes)> {
        self.0.iter().map(|(k, v)| (k.as_ref(), v))
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// A record to publish.
#[derive(Debug, Clone)]
pub struct OutRecord {
    pub topic: Arc<str>,
    /// `None` lets the partitioner spread records by key.
    pub partition: Option<i32>,
    pub key: Bytes,
    pub headers: Headers,
    pub payload: Bytes,
    /// Creation time, milliseconds since the epoch.
    pub timestamp_ms: i64,
}

/// A record received.
#[derive(Debug, Clone)]
pub struct Delivery {
    pub partition: i32,
    pub offset: i64,
    pub timestamp_ms: Option<i64>,
    pub key: Option<Bytes>,
    pub headers: Headers,
    pub payload: Bytes,
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum SendError {
    /// The client-side queue is full: the brokers are not keeping up.
    #[error("the producer queue is full")]
    QueueFull,
    /// The broker explicitly returned this mandatory publication.
    #[error("no queue is bound to this routing key")]
    Unroutable,
    #[error("the message is larger than the broker or client allows")]
    TooLarge,
    #[error("{0}")]
    Failed(String),
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum RecvError {
    /// Worth logging and retrying: a broker hiccup, not the end of the stream.
    #[error("{0}")]
    Transient(String),
    #[error("the consumer is closed")]
    Closed,
}

#[derive(Debug, Clone, thiserror::Error)]
#[error("{0}")]
pub struct BusError(pub String);

impl BusError {
    pub fn new(msg: impl std::fmt::Display) -> Self {
        Self(msg.to_string())
    }
}

#[async_trait]
pub trait Producer: Send + Sync + 'static {
    /// Queue the record and wait for the broker's acknowledgement.
    async fn send(&self, record: OutRecord) -> Result<(), SendError>;

    /// Whether the brokers are reachable, as far as is known.
    fn healthy(&self) -> bool;

    /// Wait (bounded) for everything queued to be delivered; for shutdown.
    async fn flush(&self, timeout: Duration);
}

#[async_trait]
pub trait Consumer: Send + Sync + 'static {
    /// The next record. Safe to cancel: a record is never lost to a dropped
    /// call.
    async fn recv(&self) -> Result<Delivery, RecvError>;

    /// Check for an already buffered record without parking a server
    /// reservation on an idle topic. Only valid for cancel-safe recv().
    /// AMQP overrides this to await a definitive reply to basic.get.
    async fn poll_task(&self) -> Result<Option<Delivery>, RecvError> {
        use futures_util::FutureExt;
        self.recv().now_or_never().transpose()
    }

    /// The record at `offset` is fully handled. Offsets are committed in
    /// order: the committed position only advances past a record once it and
    /// everything before it has been acknowledged, so a record handled out of
    /// order never causes an earlier unfinished one to be skipped.
    async fn ack(&self, partition: i32, offset: i64);

    /// Commit what was acknowledged and leave the group.
    async fn close(&self);
}

/// A snapshot of the dedicated, single-partition dead-letter log.
#[derive(Debug, PartialEq, Eq)]
pub enum DeadLetterProbe {
    Present,
    Absent { next: i64 },
}

#[async_trait]
pub trait Bus: Send + Sync + 'static {
    fn producer(&self) -> Arc<dyn Producer>;

    /// Exact retained record, without touching a consumer group's position.
    async fn read_at(
        &self,
        topic: &str,
        partition: i32,
        offset: i64,
    ) -> Result<Option<Delivery>, BusError>;
    /// Quorum queues cannot be searched by offset after acknowledgement.
    fn retained_log(&self) -> bool {
        true
    }

    /// With no cursor, capture the end before the first publication. On
    /// recovery, verify the complete range from the stored cursor to that end.
    /// An incomplete read must return an error, never Absent.
    async fn probe_dead_letter(
        &self,
        record: &OutRecord,
        from: Option<i64>,
    ) -> Result<DeadLetterProbe, BusError>;

    /// Join consumer group `group` on a task topic: its partitions are shared
    /// among the group's members, and each record goes to exactly one of them.
    /// `prefetch` limits read-ahead for subscriptions. RabbitMQ generation
    /// readers use individual pulls and ignore this hint.
    async fn tasks(
        &self,
        topic: &str,
        group: &str,
        prefetch: usize,
    ) -> Result<Arc<dyn Consumer>, BusError>;

    /// Subscribe before sending requests. RabbitMQ binds the instance key;
    /// Kafka tails the selected partition outside a consumer group.
    async fn completions(
        &self,
        reply: &crate::envelope::ReplyAddress,
    ) -> Result<Arc<dyn Consumer>, BusError>;

    /// Read every partition of a topic from its current end and outside any
    /// group: each reader sees every record sent from now on, so a record
    /// reaches all of them rather than one.
    async fn broadcast(&self, topic: &str) -> Result<Arc<dyn Consumer>, BusError>;

    /// Processors receive discovery broadcasts and their own status polls.
    /// Kafka carries both on one topic and filters by the poll owner header.
    async fn job_calls(&self, topic: &str, _instance: &str) -> Result<Arc<dyn Consumer>, BusError> {
        self.broadcast(topic).await
    }

    async fn partition_count(&self, topic: &str) -> Result<usize, BusError>;

    /// Which of `topics` do not exist.
    async fn missing_topics(&self, topics: &[String]) -> Result<Vec<String>, BusError>;
}

/// One transport per process. A failed AMQP channel invalidates delivery
/// tags, so restart under supervision instead of reusing them on reconnect.
pub async fn connect(
    config: &crate::config::Config,
    instance: &str,
    stop: tokio::sync::watch::Receiver<bool>,
) -> anyhow::Result<(Arc<dyn Bus>, Arc<kafka::Fatal>, tokio::task::JoinHandle<()>)> {
    if config.rabbitmq.is_some() {
        let bus = rabbit::RabbitBus::connect(config).await?;
        let fatal = bus.fatal.clone();
        let probe = bus.clone().monitor(stop);
        Ok((bus, fatal, probe))
    } else {
        let bus = kafka::KafkaBus::connect(config, instance)?;
        let fatal = bus.fatal();
        let probe = bus.spawn_health_probe(stop);
        Ok((bus, fatal, probe))
    }
}
