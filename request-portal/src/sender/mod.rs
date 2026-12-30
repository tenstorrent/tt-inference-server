// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Sender mode: looks like an inference server to whatever is above it (the
//! policy engine, a load balancer, a client), and parks every request on a
//! topic instead of running it.
//!
//! ```text
//!   caller ──HTTP──► route ──► envelope ──produce──► topic (image, video, ...)
//!     ▲                                                    │ a processor runs it
//!     └────── response ◄── pending[id] ◄── completions ◄───┘ on the inference server
//! ```
//!
//! The request is registered *before* it is produced and the HTTP call stays
//! open until its completion arrives, so to the caller the portal is a slow
//! inference server, nothing more. RabbitMQ uses a sender-specific reply key.
//! Kafka senders include the partition they read in every envelope.

pub mod budget;
pub mod handler;
pub mod jobs;
pub mod pending;

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use anyhow::Context;
use http::HeaderName;
use tokio::sync::watch;

use crate::bus::{Bus, Consumer, Delivery, Producer, RecvError};
use crate::config::Config;
use crate::envelope::{Completion, Presence, ReplyAddress};
use crate::lifecycle::{ErrorPacer, now_ms, wait_for_topics, wait_stop};
use crate::observability::logging::Throttle;
use crate::observability::metrics::{CompletionResult, Metrics, SenderMetrics};
use crate::routing::RouteTable;
use budget::BufferBudget;
use jobs::Jobs;
use pending::Pending;

/// The sender's limits and switches, resolved from the config.
#[derive(Debug, Clone)]
pub struct Options {
    pub rabbitmq: bool,
    pub request_timeout: Duration,
    pub max_body_bytes: usize,
    /// Memory for request bodies held at once; see [`BufferBudget`].
    pub max_buffered_bytes: usize,
    /// 0 = unlimited.
    pub max_inflight: usize,
    pub body_read_timeout: Duration,
    pub expose_headers: bool,
    pub drop_headers: Vec<HeaderName>,
}

impl Options {
    pub fn from_config(config: &Config) -> Self {
        let s = &config.sender;
        Self {
            rabbitmq: config.rabbitmq.is_some(),
            request_timeout: s.request_timeout.0,
            max_body_bytes: s.max_body_bytes.as_usize(),
            max_buffered_bytes: s.max_buffered_bytes.as_usize(),
            max_inflight: s.max_inflight_requests,
            body_read_timeout: s.body_read_timeout.0,
            expose_headers: s.expose_headers,
            drop_headers: s
                .drop_request_headers
                .iter()
                .filter_map(|h| HeaderName::try_from(h.as_str()).ok())
                .collect(),
        }
    }
}

pub struct Sender {
    pub(crate) opts: Options,
    pub(crate) routes: RouteTable,
    pub(crate) metrics: SenderMetrics,
    pub(crate) budget: BufferBudget,
    pub(crate) producer: Arc<dyn Producer>,
    pub(crate) pending: Arc<Pending>,
    pub(crate) reply: ReplyAddress,
    pub(crate) draining: AtomicBool,
    pub(crate) jobs: Option<Jobs>,
}

impl Sender {
    pub fn new(
        opts: Options,
        routes: RouteTable,
        metrics: SenderMetrics,
        producer: Arc<dyn Producer>,
        reply: ReplyAddress,
    ) -> Self {
        Self {
            budget: BufferBudget::new(opts.max_buffered_bytes, metrics.buffered.clone()),
            opts,
            routes,
            metrics,
            producer,
            pending: Pending::new(),
            reply,
            draining: AtomicBool::new(false),
            jobs: None,
        }
    }

    /// Also take calls about jobs that exist.
    pub fn with_jobs(mut self, jobs: Jobs) -> Self {
        self.jobs = Some(jobs);
        self
    }

    pub fn reply(&self) -> &ReplyAddress {
        &self.reply
    }

    pub fn routes(&self) -> &RouteTable {
        &self.routes
    }

    pub fn parked(&self) -> usize {
        self.pending.len() + self.jobs.as_ref().map_or(0, Jobs::waiting)
    }

    pub fn healthy(&self) -> bool {
        self.producer.healthy()
    }

    /// Wake every parked request with "shutting down"; for the end of shutdown,
    /// after the grace period.
    pub fn close(&self) {
        self.pending.close();
        if let Some(jobs) = &self.jobs {
            jobs.close();
        }
    }

    /// Stop taking new requests; the ones parked keep their completions coming.
    pub fn start_draining(&self) {
        self.draining
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// A record from the completions topic: hand it to the request waiting for it.
    pub fn on_completion(&self, d: Delivery) {
        // Another sender instance may share this partition (instance ids hash
        // to partitions, and collisions are harmless): skip its completions
        // without decoding the body.
        match Completion::addressee(&d) {
            Some(to) if to == &*self.reply.instance => {}
            Some(_) => return self.metrics.completion(CompletionResult::Foreign),
            None => {
                tracing::warn!(
                    partition = d.partition,
                    offset = d.offset,
                    "completion without an addressee"
                );
                return self.metrics.completion(CompletionResult::Invalid);
            }
        }
        match Completion::from_delivery(&d) {
            Ok(c) => {
                if let Some(ts) = d.timestamp_ms {
                    self.metrics
                        .completion_lag
                        .observe((now_ms() - ts).max(0) as f64 / 1000.0);
                }
                let delivered = match (&self.jobs, c.verdict) {
                    (Some(jobs), Some(_)) => jobs.on_answer(c),
                    _ => self.pending.complete(c),
                };
                let result = if delivered {
                    CompletionResult::Matched
                } else {
                    CompletionResult::Unknown
                };
                self.metrics.completion(result);
            }
            Err(e) => {
                tracing::warn!(error = %e, partition = d.partition, offset = d.offset, "discarding an invalid completion");
                self.metrics.completion(CompletionResult::Invalid);
            }
        }
    }
}

/// Which partition of the completions topic an instance reads: FNV-1a of its
/// id. Two instances may land on the same one; each then reads the other's
/// completions and skips them by the `tt-reply-to` header, which costs a
/// header comparison, not a decode.
pub fn reply_partition_for(instance: &str, partitions: usize) -> i32 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in instance.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    (h % partitions.max(1) as u64) as i32
}

pub struct Started {
    pub sender: Arc<Sender>,
    pub completions: Arc<dyn Consumer>,
    /// The jobs topic, read for the processors' presence; for
    /// [`pump_presence`]. `None` without a `jobs` section.
    pub presence: Option<Arc<dyn Consumer>>,
}

/// Wait for the brokers and topics, pick the reply partition, start reading it.
///
/// The returned sender is ready to take requests: its completion reader is
/// already positioned at the end of its partition, so nothing a request
/// produces from now on can be missed.
pub async fn start(
    config: &Config,
    bus: &dyn Bus,
    metrics: &Metrics,
    instance: &str,
) -> anyhow::Result<Started> {
    let routes = RouteTable::build(&config.routes, &config.topics)
        .map_err(|p| anyhow::anyhow!("invalid routes:\n  - {}", p.join("\n  - ")))?;

    let mut needed: Vec<String> = routes
        .routes()
        .iter()
        .map(|r| r.topic.to_string())
        .collect();
    needed.sort();
    needed.dedup();
    needed.push(config.completions.topic.clone());
    let jobs =
        match &config.jobs {
            Some(j) => {
                needed.push(j.topic.clone());
                Some(Jobs::new(j, metrics).map_err(|p| {
                    anyhow::anyhow!("invalid job routes:\n  - {}", p.join("\n  - "))
                })?)
            }
            None => None,
        };
    wait_for_topics(bus, &needed, config.sender.startup_timeout.0)
        .await
        .context("the brokers are not ready")?;

    let partition = if config.rabbitmq.is_some() {
        None
    } else {
        let partitions = bus
            .partition_count(&config.completions.topic)
            .await
            .context("reading the completions topic")?;
        Some(match config.sender.reply_partition {
            Some(p) if (p as usize) < partitions => p as i32,
            Some(p) => anyhow::bail!(
                "sender.reply_partition {p} does not exist: {} has {partitions} partitions",
                config.completions.topic
            ),
            None => reply_partition_for(instance, partitions),
        })
    };
    let reply = ReplyAddress {
        topic: config.completions.topic.as_str().into(),
        partition,
        instance: instance.into(),
    };
    let completions = bus
        .completions(&reply)
        .await
        .context("starting the completions reader")?;

    let presence = match &jobs {
        Some(j) => Some(
            bus.broadcast(&j.topic)
                .await
                .context("starting the reader of the jobs topic")?,
        ),
        None => None,
    };

    // Job routes take the metric slots after the queue routes'.
    let mut names: Vec<&str> = routes.routes().iter().map(|r| &*r.name).collect();
    if let Some(j) = &jobs {
        names.extend(j.table.routes().iter().map(|r| &*r.name));
    }
    let sender_metrics = SenderMetrics::new(metrics, &names);
    if let Some(p) = partition {
        metrics.set_reply_partition(p);
    }
    let mut sender = Sender::new(
        Options::from_config(config),
        routes,
        sender_metrics,
        bus.producer(),
        reply,
    );
    if let Some(jobs) = jobs {
        sender = sender.with_jobs(jobs);
    }
    let sender = Arc::new(sender);
    tracing::info!(
        instance,
        completions = %config.completions.topic,

        routes = sender.routes.routes().len(),
        "sender started"
    );
    Ok(Started {
        sender,
        completions,
        presence,
    })
}

/// Read the jobs topic for the processors' presence until told to stop, and
/// notice the ones that fall silent.
pub async fn pump_presence(
    sender: Arc<Sender>,
    consumer: Arc<dyn Consumer>,
    shutdown: watch::Receiver<bool>,
) {
    let Some(jobs) = &sender.jobs else { return };
    let stopped = wait_stop(shutdown);
    tokio::pin!(stopped);
    jobs.start_listening();
    let mut sweep = tokio::time::interval(jobs.sweep_interval());
    let mut pacer = ErrorPacer::default();
    loop {
        tokio::select! {
            received = consumer.recv() => match received {
                Ok(d) => {
                    pacer.reset();
                    if let Some(live) = jobs.on_record(Presence::from_delivery(&d)) {
                        sender.metrics.processors.set(live as i64);
                    }
                }
                Err(RecvError::Transient(e)) => {
                    tracing::warn!(error = %e, "reading the jobs topic");
                    let pause = pacer.record();
                    if !pause.is_zero() {
                        tokio::time::sleep(pause).await;
                    }
                }
                Err(RecvError::Closed) => break,
            },
            _ = sweep.tick() => sender.metrics.processors.set(jobs.sweep() as i64),
            _ = &mut stopped => break,
        }
    }
    consumer.close().await;
}

/// Read the completions topic until told to stop.
pub async fn pump(
    sender: Arc<Sender>,
    consumer: Arc<dyn Consumer>,
    shutdown: watch::Receiver<bool>,
) {
    let stopped = wait_stop(shutdown);
    tokio::pin!(stopped);
    let mut pacer = ErrorPacer::default();
    let noise = Throttle::default();
    loop {
        tokio::select! {
            received = consumer.recv() => match received {
                Ok(d) => {
                    pacer.reset();
                    sender.on_completion(d);
                }
                Err(RecvError::Transient(e)) => {
                    if let Some(suppressed) = noise.admit(&e, Instant::now()) {
                        tracing::warn!(error = %e, suppressed, "reading completions");
                    }
                    let pause = pacer.record();
                    if !pause.is_zero() {
                        tokio::time::sleep(pause).await;
                    }
                }
                Err(RecvError::Closed) => break,
            },
            _ = &mut stopped => break,
        }
    }
    consumer.close().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reply_partition_is_stable_and_in_range() {
        for instance in ["sender-0", "sender-1", "pod-abc123", "x"] {
            let p = reply_partition_for(instance, 32);
            assert!((0..32).contains(&p));
            assert_eq!(
                p,
                reply_partition_for(instance, 32),
                "the same instance always reads the same partition"
            );
        }
        assert_eq!(reply_partition_for("anything", 1), 0);
        assert_eq!(
            reply_partition_for("anything", 0),
            0,
            "a bad partition count does not panic"
        );
    }

    #[test]
    fn instances_spread_over_the_partitions() {
        let mut hits = [0u32; 16];
        for i in 0..1600 {
            hits[reply_partition_for(&format!("sender-{i}"), 16) as usize] += 1;
        }
        assert!(hits.iter().all(|h| *h > 50), "reasonably even: {hits:?}");
    }
}
