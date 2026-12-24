// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Processor mode: takes tasks off the topics and runs them on the inference
//! server, then reports back on the completions topic.
//!
//! ```text
//!   topic ──► consumer (one group per topic) ──► slot free? ──► run on the
//!                                                   │           inference server
//!   completions ◄── completion (id, status, body) ◄─┘                 │
//!        ▲                                                            │
//!        └─── offset committed in order, only after this is sent ◄────┘
//! ```
//!
//! **Backpressure is the point of the queue.** A task is read only when one of
//! the topic's `concurrency` slots is free. With `queue_size_threshold`, the
//! processor reserves a ready server at or below the threshold before
//! reading one task. All topics sharing the upstream share its reservations.
//!
//! **At-least-once.** An offset is committed only after the task's completion
//! has been acknowledged by the broker, and only up to the oldest unfinished
//! task. A processor that dies loses nothing: its unfinished tasks run again
//! elsewhere, unless the caller has given up by then, in which case they are
//! skipped (see `tt-deadline`).
//!
//! A completion the brokers do not take is retried (see [`publish`]) until the
//! caller's deadline. Only then is the task let go: the caller has been
//! answered with a timeout, so running the task again would produce a result
//! that nobody can receive, and leaving it unacknowledged would hold back the
//! offset commit for every task after it.

pub mod jobs;
pub mod publish;
pub mod upstream;

use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use futures_util::FutureExt;
use tokio::sync::{Semaphore, watch};
use tokio::task::JoinSet;

use crate::bus::{Bus, Consumer, Delivery, Producer, RecvError};
use crate::config::Config;
use crate::config::loader::ENVELOPE_HEADROOM;
use crate::config::model::RetryConfig;
use crate::envelope::{Completion, Outcome, RequestEnvelope};
use crate::lifecycle::{ErrorPacer, now_ms, wait_for_topics, wait_stop};
use crate::observability::logging::Throttle;
use crate::observability::metrics::{
    GaugeGuard, Metrics, ProcessorMetrics, TaskResult, TopicHandles,
};
use upstream::{Dispatch, Pool};

use publish::publish;
struct Shared {
    instance: String,
    producer: Arc<dyn Producer>,
    max_response_bytes: usize,
}

struct TopicRuntime {
    name: String,
    group: String,
    concurrency: usize,
    request_timeout: Duration,
    retry: RetryConfig,
    queue_size_threshold: Option<u64>,
    upstream: Arc<Pool>,
    handles: Arc<TopicHandles>,
}

pub struct Processor {
    shared: Arc<Shared>,
    topics: Vec<Arc<TopicRuntime>>,
    jobs: Option<Arc<jobs::JobsRuntime>>,
    bus: Arc<dyn Bus>,
    graceful: Duration,
    consuming: Arc<AtomicUsize>,
}

impl Processor {
    /// Build the processor for the topics it serves: all of the config's, or
    /// just `only` (to dedicate an instance to one lane, such as
    /// `image-priority`).
    pub async fn start(
        config: &Config,
        bus: Arc<dyn Bus>,
        metrics: &Metrics,
        instance: &str,
        only: Option<&[String]>,
    ) -> anyhow::Result<Self> {
        let served: Vec<&String> = match only {
            None => config.topics.keys().collect(),
            Some(names) => {
                let mut out = Vec::new();
                for n in names {
                    match config.topics.get_key_value(n) {
                        Some((k, _)) => out.push(k),
                        None => bail!(
                            "topic {n:?} is not listed under `topics` (defined: {})",
                            config.topics.keys().cloned().collect::<Vec<_>>().join(", ")
                        ),
                    }
                }
                out
            }
        };
        if served.is_empty() {
            bail!("no topics to serve");
        }

        let mut upstreams: HashMap<&str, Arc<Pool>> = HashMap::new();
        let mut names: Vec<&str> = served.iter().map(|s| s.as_str()).collect();
        if let Some(j) = &config.jobs {
            names.push(&j.topic);
        }
        let processor_metrics = ProcessorMetrics::new(metrics, &names);
        // Calls running at once on one upstream, so its idle pool can hold a
        // connection for each of them: a pool smaller than the concurrency
        // closes and reopens connections under steady load.
        let mut peak_calls: HashMap<&str, usize> = HashMap::new();
        for name in &served {
            let t = &config.topics[*name];
            if let Some(u) = t.upstream.as_deref() {
                *peak_calls.entry(u).or_default() += t.concurrency;
            }
        }
        if let Some(j) = &config.jobs
            && let Some(u) = j.upstream.as_deref()
        {
            *peak_calls.entry(u).or_default() += j.concurrency;
        }
        let mut topics = Vec::new();
        for name in &served {
            let t = &config.topics[*name];
            let upstream_name = t
                .upstream
                .as_deref()
                .with_context(|| format!("topics.{name}.upstream is not set"))?;
            let upstream = match upstreams.get(upstream_name) {
                Some(u) => u.clone(),
                None => {
                    let mut cfg = config
                        .upstreams
                        .get(upstream_name)
                        .with_context(|| format!("upstreams.{upstream_name} is not defined"))?
                        .clone();
                    cfg.max_idle_per_host = cfg
                        .max_idle_per_host
                        .max(peak_calls.get(upstream_name).copied().unwrap_or(0));
                    let u = Arc::new(
                        Pool::new(&cfg).with_context(|| format!("upstreams.{upstream_name}"))?,
                    );
                    upstreams.insert(upstream_name, u.clone());
                    u
                }
            };
            topics.push(Arc::new(TopicRuntime {
                name: (*name).clone(),
                group: format!("{}.{name}", config.processor.consumer_group),
                concurrency: t.concurrency,
                request_timeout: t.request_timeout.0,
                retry: t.retry.clone(),
                queue_size_threshold: config.processor.queue_size_threshold,
                upstream,
                handles: processor_metrics.topics[name.as_str()].clone(),
            }));
        }

        let jobs = match &config.jobs {
            None => None,
            Some(j) => {
                let name = j.upstream.as_deref().context("jobs.upstream is not set")?;
                let upstream = match upstreams.get(name) {
                    Some(u) => u.clone(),
                    None => {
                        let mut cfg = config
                            .upstreams
                            .get(name)
                            .with_context(|| format!("upstreams.{name} is not defined"))?
                            .clone();
                        cfg.max_idle_per_host = cfg.max_idle_per_host.max(j.concurrency);
                        Arc::new(Pool::new(&cfg).with_context(|| format!("upstreams.{name}"))?)
                    }
                };
                Some(Arc::new(jobs::JobsRuntime {
                    topic: j.topic.as_str().into(),
                    hints: jobs::LocalOwners::new(j.owner_cache_capacity),
                    upstream,
                    concurrency: j.concurrency,
                    heartbeat: j.heartbeat.0,
                    handles: processor_metrics.topics[j.topic.as_str()].clone(),
                    once: RetryConfig {
                        max_attempts: 1,
                        ..RetryConfig::default()
                    },
                }))
            }
        };

        let mut wanted: Vec<String> = served.iter().map(|s| (*s).clone()).collect();
        wanted.extend(config.jobs.iter().map(|j| j.topic.clone()));
        wait_for_topics(bus.as_ref(), &wanted, config.processor.startup_timeout.0)
            .await
            .context("the brokers are not ready")?;

        Ok(Self {
            shared: Arc::new(Shared {
                instance: instance.to_string(),
                producer: bus.producer(),
                // The completions topic's message limit is the real ceiling.
                max_response_bytes: config.processor.max_response_bytes.as_usize().min(
                    config
                        .completions
                        .max_message_bytes
                        .as_usize()
                        .saturating_sub(ENVELOPE_HEADROOM as usize),
                ),
            }),
            topics,
            jobs,
            bus,
            graceful: config.processor.graceful_shutdown.0,
            consuming: Arc::new(AtomicUsize::new(0)),
        })
    }

    pub fn topic_names(&self) -> Vec<&str> {
        self.topics.iter().map(|t| t.name.as_str()).collect()
    }

    pub fn ready(&self) -> Result<(), String> {
        let up = self.consuming.load(Ordering::Relaxed);
        let all = self.topics.len() + usize::from(self.jobs.is_some());
        if up < all {
            return Err(format!("consuming {up} of {all} topics"));
        }
        if !self.shared.producer.healthy() {
            return Err("the brokers are unreachable".into());
        }
        Ok(())
    }

    /// Consume every topic until `shutdown`, then let running tasks finish.
    pub async fn run(&self, shutdown: watch::Receiver<bool>) -> anyhow::Result<()> {
        let mut workers = JoinSet::new();
        let mut heartbeat = None;
        if let Some(j) = &self.jobs {
            // Listening before it says so, and saying so before it takes a
            // task: a sender must know of this processor before a job can
            // exist on its server.
            let consumer = self
                .bus
                .broadcast(&j.topic)
                .await
                .with_context(|| format!("reading {}", j.topic))?;
            self.shared
                .producer
                .send(j.presence(&self.shared))
                .await
                .context("announcing this processor on the jobs topic")?;
            heartbeat = Some(tokio::spawn(jobs::heartbeat(
                j.clone(),
                self.shared.clone(),
                shutdown.clone(),
            )));
            workers.spawn(jobs::run(
                j.clone(),
                self.shared.clone(),
                consumer,
                self.graceful,
                self.consuming.clone(),
                shutdown.clone(),
            ));
        }
        for t in &self.topics {
            workers.spawn(run_topic(
                t.clone(),
                self.shared.clone(),
                self.bus.clone(),
                self.graceful,
                self.consuming.clone(),
                shutdown.clone(),
            ));
        }
        while let Some(joined) = workers.join_next().await {
            joined.context("a topic worker panicked")??;
        }
        if let Some(h) = heartbeat {
            let _ = h.await;
        }
        self.shared.producer.flush(Duration::from_secs(10)).await;
        Ok(())
    }
}

async fn run_topic(
    topic: Arc<TopicRuntime>,
    shared: Arc<Shared>,
    bus: Arc<dyn Bus>,
    graceful: Duration,
    consuming: Arc<AtomicUsize>,
    shutdown: watch::Receiver<bool>,
) -> anyhow::Result<()> {
    let consumer = bus
        .tasks(&topic.name, &topic.group, topic.concurrency)
        .await
        .with_context(|| format!("consuming {}", topic.name))?;
    consuming.fetch_add(1, Ordering::Relaxed);
    tracing::info!(
        topic = %topic.name,
        group = %topic.group,
        concurrency = topic.concurrency,
        "consuming"
    );

    let slots = Arc::new(Semaphore::new(topic.concurrency));
    let stopped = wait_stop(shutdown);
    tokio::pin!(stopped);
    let mut pacer = ErrorPacer::default();
    let noise = Throttle::default();
    loop {
        // A slot first, then a task: never read more than can be run.
        let permit = tokio::select! {
            p = slots.clone().acquire_owned() => p.expect("the semaphore is never closed"),
            _ = &mut stopped => break,
        };
        let delivery = tokio::select! {
            r = topic.upstream.receive(consumer.as_ref(), topic.queue_size_threshold) => r,
            _ = &mut stopped => break,
        };
        match delivery {
            Ok((d, dispatch)) => {
                pacer.reset();
                let (topic, shared, consumer) = (topic.clone(), shared.clone(), consumer.clone());
                tokio::spawn(async move {
                    run_task(&topic, &shared, consumer, d, dispatch).await;
                    drop(permit);
                });
            }
            Err(RecvError::Transient(e)) => {
                if let Some(suppressed) = noise.admit(&e, Instant::now()) {
                    tracing::warn!(topic = %topic.name, error = %e, suppressed, "reading tasks");
                }
                let pause = pacer.record();
                if !pause.is_zero() {
                    tokio::time::sleep(pause).await;
                }
            }
            Err(RecvError::Closed) => break,
        }
    }

    tracing::info!(topic = %topic.name, "no longer taking tasks; waiting for the running ones");
    match tokio::time::timeout(graceful, slots.acquire_many(topic.concurrency as u32)).await {
        Ok(_) => {}
        Err(_) => {
            let running = topic.concurrency - slots.available_permits();
            tracing::warn!(
                topic = %topic.name,
                running,
                "tasks still running at the end of the grace period; they are not acknowledged and will be run again"
            );
        }
    }
    consumer.close().await;
    consuming.fetch_sub(1, Ordering::Relaxed);
    Ok(())
}

/// Run one task and acknowledge it. Acknowledging is unconditional: whatever
/// happened (even a panic, or a completion that could not be delivered before
/// the caller's deadline), the task is finished from the queue's point of view,
/// because running it again would not turn out differently. The only tasks
/// that are *not* acknowledged are those cut off by a shutdown or a crash,
/// which is exactly when running them again is right.
async fn run_task(
    topic: &TopicRuntime,
    shared: &Shared,
    consumer: Arc<dyn Consumer>,
    d: Delivery,
    dispatch: Dispatch,
) {
    let _inflight = GaugeGuard::new(&topic.handles.inflight);
    let (partition, offset) = (d.partition, d.offset);
    if AssertUnwindSafe(handle(topic, shared, d, dispatch))
        .catch_unwind()
        .await
        .is_err()
    {
        tracing::error!(topic = %topic.name, partition, offset, "a task panicked; dropping it");
        topic.handles.result(TaskResult::Internal).inc();
    }
    consumer.ack(partition, offset);
}

async fn handle(topic: &TopicRuntime, shared: &Shared, d: Delivery, dispatch: Dispatch) {
    let picked_ms = now_ms();
    let env = match RequestEnvelope::from_delivery(&d) {
        Ok(env) => env,
        Err(e) => {
            topic.handles.result(TaskResult::Invalid).inc();
            tracing::warn!(topic = %topic.name, partition = d.partition, offset = d.offset, error = %e, "discarding an invalid envelope");
            // If the caller can still be reached, tell it now rather than let it time out.
            if let Some((id, reply)) = RequestEnvelope::salvage_reply(&d) {
                let completion = Completion {
                    id,
                    reply_to: reply.instance.to_string(),
                    outcome: Outcome::Internal,
                    status: 502,
                    headers: Vec::new(),
                    body: bytes::Bytes::new(),
                    queue_ms: None,
                    exec_ms: None,
                    attempts: 0,
                    processor: shared.instance.clone(),
                    detail: Some(format!("the queued request is not a valid envelope: {e}")),
                    verdict: None,
                };
                let _ = shared
                    .producer
                    .send(completion.to_record(&reply, now_ms()))
                    .await;
            }
            return;
        }
    };

    let queue_ms = d.timestamp_ms.map(|ts| (picked_ms - ts).max(0) as u64);
    if let Some(ms) = queue_ms {
        topic.handles.queue.observe(ms as f64 / 1000.0);
    }

    // Nobody is waiting for a request past its deadline: the sender has
    // already answered the caller with a timeout. Running it would only spend
    // inference time on a result that goes nowhere.
    let remaining_ms = env.deadline_ms - picked_ms;
    if remaining_ms <= 0 {
        topic.handles.result(TaskResult::Expired).inc();
        tracing::debug!(id = %env.id, topic = %topic.name, late_ms = -remaining_ms, "skipping a request whose caller has gone");
        return;
    }
    let budget = topic
        .request_timeout
        .min(Duration::from_millis(remaining_ms as u64));

    let started = Instant::now();
    let result = topic.upstream.servers[dispatch.index]
        .execute(
            &env,
            &topic.retry,
            budget,
            shared.max_response_bytes,
            &topic.handles,
        )
        .await;
    drop(dispatch);
    let exec = started.elapsed();
    topic.handles.exec.observe(exec.as_secs_f64());

    let exec_ms = Some(exec.as_millis() as u64);
    let attempts = result.attempts;
    let completion = Completion {
        id: env.id,
        reply_to: env.reply.instance.to_string(),
        outcome: result.outcome,
        status: result.status,
        headers: result.headers,
        body: result.body,
        queue_ms,
        exec_ms,
        attempts,
        processor: shared.instance.clone(),
        detail: result.detail,
        verdict: None,
    };
    // The caller waits until the envelope's deadline; past it, nobody needs
    // the completion any more.
    let patience = Duration::from_millis((env.deadline_ms - now_ms()).max(0) as u64);
    let completion_sent = Instant::now();
    let published = publish(
        shared.producer.as_ref(),
        completion,
        &env.reply,
        patience,
        &topic.handles.retries_completion,
        || Completion {
            id: env.id,
            reply_to: env.reply.instance.to_string(),
            outcome: Outcome::ResponseTooLarge,
            status: 502,
            headers: Vec::new(),
            body: bytes::Bytes::new(),
            queue_ms,
            exec_ms,
            attempts,
            processor: shared.instance.clone(),
            detail: Some("the response does not fit in a message on the completions topic".into()),
            verdict: None,
        },
    )
    .await;
    match published {
        Ok(outcome) => {
            topic
                .handles
                .completion
                .observe(completion_sent.elapsed().as_secs_f64());
            topic
                .handles
                .result(TaskResult::from_outcome(outcome))
                .inc();
            tracing::debug!(id = %env.id, topic = %topic.name, outcome = outcome.as_str(), exec_ms = exec.as_millis() as u64, "task done");
        }
        Err(e) => {
            topic.handles.result(TaskResult::CompletionLost).inc();
            tracing::error!(id = %env.id, topic = %topic.name, error = %e, "the task ran but its completion could not be delivered; giving it up");
        }
    }
}
