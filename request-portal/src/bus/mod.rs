// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! RabbitMQ transport and an in-process test double.
pub mod memory;
pub mod rabbit;

use std::borrow::Cow;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use tokio::sync::watch;

/// Ordered record headers. A key may repeat.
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
    pub key: Bytes,
    pub headers: Headers,
    pub payload: Bytes,
    /// Creation time, milliseconds since the epoch.
    pub timestamp_ms: i64,
}

/// A record received.
#[derive(Debug, Clone)]
pub struct Delivery {
    pub delivery_tag: u64,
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

    /// Acknowledge a single delivery on its original channel.
    async fn ack(&self, delivery_tag: u64);

    /// Close this subscription and requeue outstanding deliveries.
    async fn close(&self);
}

#[async_trait]
pub trait Bus: Send + Sync + 'static {
    fn producer(&self) -> Arc<dyn Producer>;

    /// Competing consumers share the same task queue.
    /// `prefetch` limits read-ahead for subscriptions. RabbitMQ generation
    /// readers use individual pulls and ignore this hint.
    async fn tasks(&self, topic: &str, prefetch: usize) -> Result<Arc<dyn Consumer>, BusError>;

    /// Bind the sender reply key before publishing requests.
    async fn completions(
        &self,
        reply: &crate::envelope::ReplyAddress,
    ) -> Result<Arc<dyn Consumer>, BusError>;

    /// Bind an exclusive queue to the shared routing key.
    async fn broadcast(&self, topic: &str) -> Result<Arc<dyn Consumer>, BusError>;

    /// Processors receive discovery broadcasts and their own status polls.
    async fn job_calls(&self, topic: &str, instance: &str) -> Result<Arc<dyn Consumer>, BusError>;
    /// Which of `topics` do not exist.
    async fn missing_topics(&self, topics: &[String]) -> Result<Vec<String>, BusError>;
}

/// One transport per process. A failed AMQP channel invalidates delivery
/// tags, so restart under supervision instead of reusing them on reconnect.
pub async fn connect(
    config: &crate::config::Config,
    stop: tokio::sync::watch::Receiver<bool>,
) -> anyhow::Result<(Arc<dyn Bus>, Arc<Fatal>, tokio::task::JoinHandle<()>)> {
    let bus = rabbit::RabbitBus::connect(config).await?;
    let fatal = bus.fatal.clone();
    let probe = bus.clone().monitor(stop);
    Ok((bus, fatal, probe))
}

/// First terminal channel or connection failure, shared by all tasks.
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
