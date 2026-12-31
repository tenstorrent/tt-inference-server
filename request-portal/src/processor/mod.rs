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
//! the topic's `concurrency` slots is free, so an overloaded inference server
//! slows the consumption of its topic and the backlog sits in the broker,
//! durable and visible, rather than in the server's own memory.
//!
//! RabbitMQ generation queues use basic.get after a successful capacity probe.
//! Only the DLQ worker and transient subscriptions use basic.consume.
//!
//! **At-least-once.** On Kafka, an offset is committed only after the task's completion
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
//!
//! When configured, an exhausted retry also requires a dead-letter receipt.
//! Its publication is independent of how long the sender waits for a reply.

mod journal;
pub mod replay;
use journal::{Journal, State};
pub mod jobs;
pub mod publish;
mod pull;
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

use crate::bus::{Bus, Consumer, Delivery, Headers, OutRecord, Producer, RecvError};
use crate::config::Config;
use crate::config::loader::ENVELOPE_HEADROOM;
use crate::config::model::RetryConfig;
use crate::envelope::{Completion, Outcome, RequestEnvelope};
use crate::lifecycle::{ErrorPacer, now_ms, wait_for_topics, wait_stop};
use crate::observability::logging::Throttle;
use crate::observability::metrics::{
    GaugeGuard, Metrics, ProcessorMetrics, TaskResult, TopicHandles,
};
use upstream::Pool;

use publish::publish;
struct Shared {
    bus: Arc<dyn Bus>,
    instance: String,
    producer: Arc<dyn Producer>,
    max_response_bytes: usize,
    dead_letter_topic: Option<Arc<str>>,
    journal: Option<std::path::PathBuf>,
    replay: crate::config::model::ReplayConfig,
}

struct TopicRuntime {
    name: String,
    group: String,
    concurrency: usize,
    request_timeout: Duration,
    retry: RetryConfig,
    upstream: Arc<Pool>,
    queue_size_threshold: Option<u64>,
    handles: Arc<TopicHandles>,
}

impl TopicRuntime {
    /// Kafka keeps one reader per topic to preserve group and offset ownership.
    async fn receive(
        &self,
        consumer: &dyn Consumer,
    ) -> Result<(Delivery, Option<upstream::Assignment>), RecvError> {
        let Some(limit) = self.queue_size_threshold else {
            return Ok((consumer.recv().await?, None));
        };
        let mut idle = Duration::from_millis(10);
        loop {
            let Some(server) = self.upstream.reserve(limit).await else {
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            };
            if let Some(d) = consumer.poll_task().await? {
                return Ok((d, Some(server)));
            }
            // A quiet queue must not monopolize a shared server. Always
            // recheck liveness after an empty pull, even when it was fast.
            drop(server);
            tokio::time::sleep(idle).await;
            idle = (idle * 2).min(Duration::from_millis(250));
        }
    }
}

pub struct Processor {
    shared: Arc<Shared>,
    topics: Vec<Arc<TopicRuntime>>,
    rabbitmq: bool,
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
        replay::validate_storage(config)?;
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
                queue_size_threshold: config
                    .processor
                    .queue_size_threshold
                    .or(config.rabbitmq.as_ref().map(|_| 0)),
                request_timeout: t.request_timeout.0,
                retry: t.retry.clone(),
                upstream,
                handles: processor_metrics.topics[name.as_str()].clone(),
            }));
        }

        if let Some(dir) = &config.processor.retry_journal_dir {
            anyhow::ensure!(
                tokio::fs::metadata(dir).await?.is_dir(),
                "retry journal must be a directory"
            );
        }
        let mut wanted: Vec<String> = served.iter().map(|s| (*s).clone()).collect();
        if let Some(dlq) = &config.processor.dead_letter_topic {
            wanted.push(dlq.clone());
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

        wanted.extend(config.jobs.iter().map(|j| j.topic.clone()));
        wait_for_topics(bus.as_ref(), &wanted, config.processor.startup_timeout.0)
            .await
            .context("the brokers are not ready")?;

        Ok(Self {
            shared: Arc::new(Shared {
                bus: bus.clone(),
                instance: instance.to_string(),
                producer: bus.producer(),
                journal: config.processor.retry_journal_dir.clone(),
                replay: config.dlq_replay.clone(),
                dead_letter_topic: config.processor.dead_letter_topic.as_deref().map(Arc::from),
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
            rabbitmq: config.rabbitmq.is_some(),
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
                .job_calls(&j.topic, &self.shared.instance)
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
        if self.rabbitmq {
            workers.spawn(pull::run(
                self.topics.clone(),
                self.shared.clone(),
                self.graceful,
                self.consuming.clone(),
                shutdown.clone(),
            ));
        } else {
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

    let mut running = JoinSet::new();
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
            biased;
            _ = &mut stopped => break,
            r = topic.receive(consumer.as_ref()) => r,
        };
        match delivery {
            Ok((d, reservation)) => {
                pacer.reset();
                let (topic, shared, consumer) = (topic.clone(), shared.clone(), consumer.clone());
                while running.try_join_next().is_some() {}
                running.spawn(async move {
                    run_task(&topic, &shared, consumer, d, reservation).await;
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
    // Stop outstanding DLQ sends before leaving the group. No late ack after close.
    running.shutdown().await;
    consumer.close().await;
    consuming.fetch_sub(1, Ordering::Relaxed);
    Ok(())
}

/// A failed publication must not advance the task offset. Shutdown can
/// interrupt a pending dead letter after the normal grace period.
async fn run_task(
    topic: &TopicRuntime,
    shared: &Shared,
    consumer: Arc<dyn Consumer>,
    d: Delivery,
    assignment: Option<upstream::Assignment>,
) {
    let _inflight = GaugeGuard::new(&topic.handles.inflight);
    let (partition, offset) = (d.partition, d.offset);
    let journal = if let Some(dir) = &shared.journal {
        match RequestEnvelope::from_delivery(&d) {
            Ok(env) => Some(Journal::open(dir.clone(), env.id).await),
            Err(_) => None,
        }
    } else {
        None
    };
    // Replays have no HTTP waiter. Never fall through to ordinary dispatch
    // or completion publication without a durable parent reservation.
    let chain = if replay::marked(&d) {
        let (Some(dir), Ok(env)) = (&shared.journal, RequestEnvelope::from_delivery(&d)) else {
            tracing::error!(partition, offset, "invalid replay or missing journal");
            consumer.ack(partition, offset).await;
            return;
        };
        loop {
            match replay::lineage(dir, &d, &env, &topic.name).await {
                Ok(chain) => break Some(chain),
                Err(e) if e.downcast_ref::<std::io::Error>().is_some() => {
                    tokio::time::sleep(Duration::from_secs(1)).await
                }
                Err(_) => {
                    tracing::error!(partition, offset, "invalid replay reservation");
                    consumer.ack(partition, offset).await;
                    return;
                }
            }
        }
    } else {
        None
    };
    if let Some(j) = &journal {
        if let Some((record, from)) = j.pending() {
            // No HTTP work remains. Keep the queue permit and journal lock,
            // but let the server worker serve other lanes during DLQ retries.
            drop(assignment);
            let terminal = replay::terminal(&shared.replay, &d, &record, chain, Some(j)).await;
            publish_dead_letter(shared, Some(j), record, from).await;
            j.save(terminal).await;
            consumer.ack(partition, offset).await;
            return;
        }
        if !matches!(j.state, State::Running(_)) {
            consumer.ack(partition, offset).await;
            return;
        }
    }
    // Keep terminal metadata outside the unwind boundary. A completion
    // panic must not discard an exhausted reply or retry an ambiguous POST.
    let mut progress = Progress {
        journal: journal.as_ref(),
        chain,
        ..Default::default()
    };
    if AssertUnwindSafe(handle(topic, shared, &d, &mut progress, assignment))
        .catch_unwind()
        .await
        .is_err()
    {
        topic.handles.result(TaskResult::Internal).inc();
        tracing::error!(topic=%topic.name,partition,offset,"task panicked; treating as terminal");
        if progress.dead_letter.is_none()
            && let Some(dlq) = &shared.dead_letter_topic
            && let Some((id, _)) = RequestEnvelope::salvage_reply(&d)
        {
            progress
                .stage(dlq, id, &topic.name, &d, "processor_panic", 502)
                .await;
        }
    }
    if let Some(record) = progress.dead_letter {
        progress.terminal = Some(
            replay::terminal(
                &shared.replay,
                &d,
                &record,
                progress.chain,
                journal.as_ref(),
            )
            .await,
        );
        publish_dead_letter(shared, journal.as_ref(), record, None).await;
    }
    if let Some(j) = &journal {
        j.save(progress.terminal.unwrap_or(State::Done)).await;
    }
    consumer.ack(partition, offset).await;
}

/// Retry only the small metadata record, independently of the HTTP deadline.
/// Keep the slot occupied while the broker is down to bound pending work.
async fn publish_dead_letter(
    shared: &Shared,
    journal: Option<&Journal>,
    mut record: OutRecord,
    mut from: Option<i64>,
) {
    let mut delay = Duration::from_millis(100);
    loop {
        if let Some(j) = journal
            && shared.bus.retained_log()
        {
            use crate::bus::DeadLetterProbe;
            // The request lock spans reconciliation, publication and Done.
            // Save a lower bound BEFORE sending, not a receipt after sending.
            record.partition = Some(0);
            match shared.bus.probe_dead_letter(&record, from).await {
                Ok(DeadLetterProbe::Present) => return,
                Ok(DeadLetterProbe::Absent { next }) => {
                    if from != Some(next) {
                        j.save(State::Pending {
                            topic: record.topic.to_string(),
                            metadata: String::from_utf8(record.payload.to_vec())
                                .expect("DLQ metadata is JSON"),
                            timestamp_ms: record.timestamp_ms,
                            scan_from: Some(next),
                        })
                        .await;
                        from = Some(next);
                    }
                }
                Err(error) => {
                    tracing::warn!(topic=%record.topic, %error, "cannot verify dead letter; withholding source ack");
                    retry_delay(&mut delay).await;
                    continue;
                }
            }
        }
        match shared.producer.send(record.clone()).await {
            Ok(()) => {
                if let Some(j) = journal
                    && !shared.bus.retained_log()
                {
                    j.index(record.payload.to_vec()).await;
                }
                return;
            }
            Err(error) => {
                tracing::warn!(topic = %record.topic, %error, "retrying dead letter");
                retry_delay(&mut delay).await;
            }
        }
    }
}

async fn retry_delay(delay: &mut Duration) {
    tokio::time::sleep(delay.mul_f64(0.8 + fastrand::f64() * 0.4)).await;
    *delay = (*delay * 2).min(Duration::from_secs(5));
}

#[derive(Default)]
struct Progress<'a> {
    chain: Option<replay::Chain>,
    terminal: Option<State>,
    journal: Option<&'a Journal>,
    attempts: u32,
    dead_letter: Option<OutRecord>,
}

impl Progress<'_> {
    async fn stage(
        &mut self,
        dlq: &Arc<str>,
        id: uuid::Uuid,
        source: &str,
        d: &Delivery,
        reason: &str,
        status: u16,
    ) {
        let mut failure = serde_json::json!({
            "id": id.to_string(),
            "source_topic": source,
            "reason": reason,
            "status": status,
            "attempts": self.attempts,
        });
        if d.partition == crate::bus::rabbit::AMQP_DELIVERY {
            // Delivery tags belong to a single channel. They are never durable IDs.
            failure["source_kind"] = "rabbitmq".into();
        } else {
            failure["partition"] = d.partition.into();
            failure["offset"] = d.offset.into();
        }
        let metadata = failure.to_string();
        let timestamp_ms = now_ms();
        if let Some(j) = self.journal {
            j.save(State::Pending {
                topic: dlq.to_string(),
                metadata: metadata.clone(),
                scan_from: None,
                timestamp_ms,
            })
            .await;
        }
        self.dead_letter = Some(OutRecord {
            topic: dlq.clone(),
            partition: None,
            key: id.to_string().into(),
            headers: Headers::default(),
            payload: metadata.into(),
            timestamp_ms,
        });
    }
}

async fn handle(
    topic: &TopicRuntime,
    shared: &Shared,
    d: &Delivery,
    progress: &mut Progress<'_>,
    assignment: Option<upstream::Assignment>,
) {
    let picked_ms = now_ms();
    let env = match RequestEnvelope::from_delivery(d) {
        Ok(env) => env,
        Err(e) => {
            topic.handles.result(TaskResult::Invalid).inc();
            tracing::warn!(topic = %topic.name, partition = d.partition, offset = d.offset, error = %e, "discarding an invalid envelope");
            // If the caller can still be reached, tell it now rather than let it time out.
            if let Some((id, reply)) = RequestEnvelope::salvage_reply(d) {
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
        drop(assignment);
        // A crash after the last reservation can outlive the caller.
        // Preserve the unknown outcome without dispatching an expired job.
        if let Some(State::Running(used)) = progress.journal.map(|j| &j.state)
            && *used >= topic.retry.max_attempts
            && let Some(dlq) = &shared.dead_letter_topic
        {
            progress.attempts = *used;
            progress
                .stage(dlq, env.id, &topic.name, d, "attempt_outcome_unknown", 502)
                .await;
        } else if progress.chain.is_some() {
            progress.terminal = Some(State::ReplayExpired);
        }
        topic.handles.result(TaskResult::Expired).inc();
        tracing::debug!(id = %env.id, topic = %topic.name, late_ms = -remaining_ms, "skipping a request whose caller has gone");
        return;
    }
    let budget = topic
        .request_timeout
        .min(Duration::from_millis(remaining_ms as u64));

    let mut upstream_env;
    let dispatch = if let Some(chain) = &progress.chain {
        if !replay::allowed(&env, &shared.replay) || chain.cycle > shared.replay.max_replays {
            progress.terminal = Some(State::ReplayRejected);
            return;
        }
        if !chain.valid(&shared.replay) {
            progress.terminal = Some(State::ReplayExpired);
            return;
        }
        upstream_env = env.clone();
        upstream_env.id = chain.root;
        &upstream_env
    } else {
        &env
    };
    let started = Instant::now();
    let result = upstream::Upstream::execute_with_journal(
        topic.upstream.candidates(assignment.as_ref()),
        dispatch,
        &topic.retry,
        budget,
        shared.max_response_bytes,
        &topic.handles,
        progress,
    )
    .await;
    drop(assignment);
    let exec = started.elapsed();
    topic.handles.exec.observe(exec.as_secs_f64());

    let exec_ms = Some(exec.as_millis() as u64);
    let attempts = result.attempts;
    progress.attempts = attempts;
    if let (Some((reason, status)), Some(dlq)) = (result.exhausted, &shared.dead_letter_topic) {
        progress
            .stage(dlq, env.id, &topic.name, d, reason, status)
            .await;
    }
    if progress.chain.is_some() {
        progress.terminal = Some(replay::result(&shared.instance, &result));
        topic
            .handles
            .result(TaskResult::from_outcome(result.outcome))
            .inc();
        return;
    }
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

#[cfg(test)]
mod rabbit_tests {
    use super::*;
    #[tokio::test]
    async fn dead_letter_index_excludes_transport_tags_and_private_data() {
        let dir = tempfile::tempdir().unwrap();
        let id = uuid::Uuid::now_v7();
        let journal = Journal::open(dir.path().to_owned(), id).await;
        let mut progress = Progress {
            journal: Some(&journal),
            attempts: 3,
            ..Default::default()
        };
        let mut headers = crate::bus::Headers::default();
        headers.push("authorization", "secret");
        let d = crate::bus::rabbit::decode(
            crate::bus::rabbit::encode(id.to_string().as_bytes(), &headers, 1, b"private"),
            1234,
        )
        .unwrap();
        progress
            .stage(&"failures".into(), id, "jobs", &d, "http_status", 503)
            .await;
        let data = progress.dead_letter.unwrap().payload;
        journal.index(data.to_vec()).await;
        let bytes = std::fs::read(dir.path().join(format!("{id}.letter"))).unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&bytes).unwrap(),
            serde_json::json!({"source_kind":"rabbitmq","source_topic":"jobs","id":id.to_string(),"attempts":3,"status":503,"reason":"http_status"})
        );
    }
}
