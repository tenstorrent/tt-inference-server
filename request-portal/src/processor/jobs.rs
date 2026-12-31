// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Calls about a job that exists, on the processor.
//!
//! Discovery reaches every processor. RabbitMQ delivers a targeted job call
//! to the owner's queue only. Kafka readers filter polls by processor ID.
//! A call for one job is preceded by the route's probe, a read-only
//! request that tells whether this server holds the job; only the server that
//! does is sent the call itself, so a cancel or a delete never reaches a
//! server it is not for. Every processor reports a [`Verdict`], and the sender
//! puts them together.
//!
//! Job calls do not take a task topic's slots: a status poll must not wait
//! behind the generation it asks about.
//!
//! The processor also says on the same topic, every `jobs.heartbeat`, that it
//! is there. That is how a sender knows whose answers to wait for.

use futures_util::stream::{FuturesUnordered, StreamExt};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::Method;
use tokio::sync::{Semaphore, watch};

use super::publish::publish;
use super::upstream::{Call, CallResult, Dispatch, Pool};
use super::{Shared, TopicHandles};
use crate::bus::{Consumer, Delivery, RecvError};
use crate::config::model::RetryConfig;
use crate::envelope::{Completion, JobCall, Outcome, Presence, RequestEnvelope, Verdict};
use crate::lifecycle::{ErrorPacer, now_ms, wait_stop};
use crate::observability::metrics::{GaugeGuard, TaskResult};

/// The most that is sent back of an answer that is not the owner's: a "not
/// found" or a refusal, which are small.
const KEEP_MAX: usize = 64 * 1024;

pub(super) struct JobsRuntime {
    pub topic: Arc<str>,
    pub upstream: Arc<Pool>,
    pub hints: LocalOwners,
    pub concurrency: usize,
    pub heartbeat: Duration,
    pub handles: Arc<TopicHandles>,
    /// One attempt: the sender is waiting on every processor, and a caller
    /// that polls will ask again.
    pub once: RetryConfig,
}

impl JobsRuntime {
    pub fn presence(&self, shared: &Shared) -> crate::bus::OutRecord {
        Presence {
            processor: shared.instance.clone(),
        }
        .to_record(self.topic.clone(), now_ms())
    }
}

/// Say "I am here" until told to stop.
pub(super) async fn heartbeat(
    jobs: Arc<JobsRuntime>,
    shared: Arc<Shared>,
    shutdown: watch::Receiver<bool>,
) {
    let stopped = wait_stop(shutdown);
    tokio::pin!(stopped);
    let mut beat = tokio::time::interval(jobs.heartbeat);
    beat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = beat.tick() => {
                if let Err(e) = shared.producer.send(jobs.presence(&shared)).await {
                    tracing::warn!(error = %e, "could not announce this processor on the jobs topic");
                }
            }
            _ = &mut stopped => break,
        }
    }
}

/// Answer job calls until told to stop.
pub(super) async fn run(
    jobs: Arc<JobsRuntime>,
    shared: Arc<Shared>,
    consumer: Arc<dyn Consumer>,
    graceful: Duration,
    consuming: Arc<AtomicUsize>,
    shutdown: watch::Receiver<bool>,
) -> anyhow::Result<()> {
    consuming.fetch_add(1, Ordering::Relaxed);
    tracing::info!(topic = %jobs.topic, concurrency = jobs.concurrency, "answering job calls");
    let slots = Arc::new(Semaphore::new(jobs.concurrency));
    let stopped = wait_stop(shutdown);
    tokio::pin!(stopped);
    let mut pacer = ErrorPacer::default();
    loop {
        let delivery = tokio::select! {
            r = consumer.recv() => r,
            _ = &mut stopped => break,
        };
        match delivery {
            Ok(d) => {
                pacer.reset();
                // The topic also carries every processor's presence.
                if !RequestEnvelope::is_request(&d) {
                    continue;
                }
                // Filter before taking a concurrency slot or calling the upstream.
                if d.headers
                    .get_str(crate::envelope::key::POLL_OWNER)
                    .is_some_and(|owner| owner != shared.instance.as_str())
                {
                    continue;
                }
                let permit = tokio::select! {
                    p = slots.clone().acquire_owned() => p.expect("the semaphore is never closed"),
                    _ = &mut stopped => break,
                };
                let (jobs, shared) = (jobs.clone(), shared.clone());
                tokio::spawn(async move {
                    let _inflight = GaugeGuard::new(&jobs.handles.inflight);
                    handle(&jobs, &shared, d).await;
                    drop(permit);
                });
            }
            Err(RecvError::Transient(e)) => {
                tracing::warn!(topic = %jobs.topic, error = %e, "reading job calls");
                let pause = pacer.record();
                if !pause.is_zero() {
                    tokio::time::sleep(pause).await;
                }
            }
            Err(RecvError::Closed) => break,
        }
    }
    // Each handler holds its slot until it publishes the completion.
    if tokio::time::timeout(graceful, slots.acquire_many(jobs.concurrency as u32))
        .await
        .is_err()
    {
        let running = jobs.concurrency - slots.available_permits();
        tracing::warn!(topic = %jobs.topic, running, "job calls still running at the end of the grace period");
    }
    consumer.close().await;
    consuming.fetch_sub(1, Ordering::Relaxed);
    Ok(())
}

/// What a server's answer to "do you hold this job" means.
fn verdict_of(result: &CallResult) -> Verdict {
    if result.outcome != Outcome::Ok {
        return Verdict::Unknown;
    }
    match result.status {
        200..=299 => Verdict::Owner,
        404 => Verdict::NotMine,
        401 | 403 => Verdict::Denied,
        _ => Verdict::Unknown,
    }
}

/// The probe for a call: the same caller, asking only whether the job is here.
fn probe_of(env: &RequestEnvelope, path: String) -> RequestEnvelope {
    RequestEnvelope {
        method: Method::GET,
        path,
        query: None,
        // The probe has no body, and must not be answered with a part of
        // something or with "not modified".
        headers: env
            .headers
            .iter()
            .filter(|(name, _)| {
                let name = name.as_str();
                !(name.starts_with("content-") || name.starts_with("if-") || name == "range")
            })
            .cloned()
            .collect(),
        body: Bytes::new(),
        job: None,
        ..env.clone()
    }
}

type Key = (String, String);

pub(super) struct LocalOwners {
    entries: Mutex<HashMap<Key, (usize, Instant)>>,
    capacity: usize,
}

impl LocalOwners {
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: Mutex::default(),
            capacity,
        }
    }

    fn get(&self, key: &Key) -> Option<usize> {
        self.entries
            .lock()
            .unwrap()
            .get(key)
            .filter(|(_, at)| at.elapsed() < Duration::from_secs(60))
            .map(|(index, _)| *index)
    }

    fn put(&self, key: Key, index: usize) {
        if self.capacity == 0 {
            return;
        }
        let mut map = self.entries.lock().unwrap();
        if map.len() >= self.capacity && !map.contains_key(&key) {
            // Evict a single hint. A miss always permits rediscovery.
            if let Some(old) = map.keys().next().cloned() {
                map.remove(&old);
            }
        }
        map.insert(key, (index, Instant::now()));
    }
}

impl JobsRuntime {
    async fn ask(&self, index: usize, env: &RequestEnvelope, shared: &Shared) -> CallResult {
        let left = Duration::from_millis((env.deadline_ms - now_ms()).max(0) as u64);
        self.upstream
            .execute(
                Dispatch::Owner(index),
                env,
                Call {
                    retry: &self.once,
                    budget: left,
                    max_response_bytes: shared.max_response_bytes,
                    metrics: &self.handles,
                },
                &mut super::Progress::default(),
            )
            .await
    }

    async fn resolve(
        &self,
        env: &RequestEnvelope,
        call: JobCall,
        shared: &Shared,
        targeted: bool,
    ) -> (CallResult, Verdict) {
        let count = self.upstream.servers.len();
        let path = match call {
            JobCall::List => {
                let results =
                    futures_util::future::join_all((0..count).map(|i| self.ask(i, env, shared)))
                        .await;
                return merge_lists(results, shared.max_response_bytes);
            }
            JobCall::One { probe } => probe,
        };
        let probe = path.map(|p| probe_of(env, p));
        let request = probe.as_ref().unwrap_or(env);
        // Replay redirects and conditional/range replies only for a direct
        // status poll. A separate probe must confirm ownership before a mutation.
        let classify = |r: &CallResult| {
            if probe.is_none()
                && r.outcome == Outcome::Ok
                && matches!(r.status, 300..=399 | 412 | 416)
            {
                Verdict::Owner
            } else {
                verdict_of(r)
            }
        };
        // Use the status path as the lookup key even for /cancel and
        // /download. A cached server still has to pass the read-only probe.
        let cacheable = count > 1 && request.method == Method::GET && self.hints.capacity > 0;
        let key = cacheable.then(|| {
            (
                env.route.clone().unwrap_or_default(),
                request.path.trim_end_matches('/').to_owned(),
            )
        });
        // A targeted miss triggers fresh discovery without either hint.
        let local = if targeted {
            key.as_ref().and_then(|key| self.hints.get(key))
        } else {
            None
        };
        if let Some(i) = local.or_else(|| (count == 1).then_some(0)) {
            let r = self.ask(i, request, shared).await;
            let v = classify(&r);
            if let Some(key) = &key
                && !matches!(v, Verdict::Owner | Verdict::Denied)
            {
                self.hints.entries.lock().unwrap().remove(key);
            }
            return if v == Verdict::Owner && probe.is_some() {
                (self.ask(i, env, shared).await, v)
            } else {
                (r, v)
            };
        }
        let mut pending: FuturesUnordered<_> = (0..count)
            .map(|i| async move { (i, self.ask(i, request, shared).await) })
            .collect();
        let mut denied = None;
        let mut fallback = None;
        while let Some((i, r)) = pending.next().await {
            let v = classify(&r);
            match v {
                Verdict::Owner => {
                    if probe.is_none()
                        && let Some(key) = key
                    {
                        self.hints.put(key, i);
                    }
                    if probe.is_some() {
                        drop(pending);
                        return (self.ask(i, env, shared).await, v);
                    }
                    return (r, v);
                }
                // A different local server may still own the job.
                Verdict::Denied => denied = Some((r, v)),
                Verdict::Unknown => fallback = Some((r, v)),
                _ if fallback.is_none() => fallback = Some((r, v)),
                _ => {}
            }
        }
        denied
            .or(fallback)
            .expect("pool always contains at least the primary URL")
    }
}

fn merge_lists(mut results: Vec<CallResult>, limit: usize) -> (CallResult, Verdict) {
    if results.len() == 1 {
        let r = results.pop().unwrap();
        let v = match verdict_of(&r) {
            Verdict::Owner if r.status == 200 => Verdict::List,
            Verdict::Owner => Verdict::Unknown,
            other => other,
        };
        return (r, v);
    }
    // Preserve authorization and uncertainty across the data center.
    let mut items = Vec::new();
    let mut missing = 0usize;
    let mut ok = None;
    for (i, r) in results.iter().enumerate() {
        match verdict_of(r) {
            Verdict::Denied => return (results.swap_remove(i), Verdict::Denied),
            Verdict::Owner if r.status == 200 => {
                let Ok(mut list) =
                    serde_json::from_slice::<Vec<Box<serde_json::value::RawValue>>>(&r.body)
                else {
                    return (results.swap_remove(i), Verdict::Unknown);
                };
                items.append(&mut list);
                ok = Some(i);
            }
            Verdict::NotMine => {}
            _ => missing += 1,
        }
    }
    let Some(i) = ok else {
        return (
            results.pop().unwrap(),
            if missing == 0 {
                Verdict::NotMine
            } else {
                Verdict::Unknown
            },
        );
    };
    let mut r = results.swap_remove(i);
    r.headers.clear();
    if missing > 0 {
        r.headers.push((
            http::HeaderName::from_static("x-portal-list-incomplete"),
            http::HeaderValue::from(missing),
        ));
    }
    if items.iter().map(|v| v.get().len() + 1).sum::<usize>() + 1 > limit {
        return (r, Verdict::Unknown);
    }
    r.body = serde_json::to_vec(&items).expect("valid raw JSON").into();
    (r, Verdict::List)
}

async fn handle(jobs: &JobsRuntime, shared: &Shared, d: Delivery) {
    let picked_ms = now_ms();
    let env = match RequestEnvelope::from_delivery(&d) {
        Ok(env) => env,
        Err(e) => {
            jobs.handles.result(TaskResult::Invalid).inc();
            tracing::warn!(topic = %jobs.topic, offset = d.offset, error = %e, "discarding an invalid job call");
            return;
        }
    };
    let Some(call) = env.job.clone() else {
        jobs.handles.result(TaskResult::Invalid).inc();
        tracing::warn!(id = %env.id, topic = %jobs.topic, "a request on the jobs topic is not a job call; discarding it");
        return;
    };
    let remaining_ms = env.deadline_ms - picked_ms;
    if remaining_ms <= 0 {
        jobs.handles.result(TaskResult::Expired).inc();
        return;
    }
    let started = Instant::now();
    let targeted = d
        .headers
        .get_str(crate::envelope::key::POLL_OWNER)
        .is_some();
    let (mut result, verdict) = jobs.resolve(&env, call, shared, targeted).await;
    let exec = started.elapsed();
    jobs.handles.exec.observe(exec.as_secs_f64());

    // Only the owner's answer, or a list, is worth its size.
    if !matches!(verdict, Verdict::Owner | Verdict::List) && result.body.len() > KEEP_MAX {
        result.body = Bytes::new();
        result.headers.clear();
    }
    tracing::debug!(id = %env.id, verdict = verdict.as_str(), status = result.status, "job call answered");

    let attempts = result.attempts;
    let exec_ms = Some(exec.as_millis() as u64);
    let completion = Completion {
        id: env.id,
        reply_to: env.reply.instance.to_string(),
        outcome: result.outcome,
        status: result.status,
        headers: result.headers,
        body: result.body,
        queue_ms: None,
        exec_ms,
        attempts,
        processor: shared.instance.clone(),
        detail: result.detail,
        verdict: Some(verdict),
    };
    let patience = Duration::from_millis((env.deadline_ms - now_ms()).max(0) as u64);
    let published = publish(
        shared.producer.as_ref(),
        completion,
        &env.reply,
        patience,
        &jobs.handles.retries_completion,
        || Completion {
            id: env.id,
            reply_to: env.reply.instance.to_string(),
            outcome: Outcome::ResponseTooLarge,
            status: 502,
            headers: Vec::new(),
            body: Bytes::new(),
            queue_ms: None,
            exec_ms,
            attempts,
            processor: shared.instance.clone(),
            detail: Some("the response does not fit in a message on the completions topic".into()),
            verdict: Some(verdict),
        },
    )
    .await;
    match published {
        Ok(outcome) => jobs.handles.result(TaskResult::from_outcome(outcome)).inc(),
        Err(e) => {
            jobs.handles.result(TaskResult::CompletionLost).inc();
            tracing::error!(id = %env.id, error = %e, "a job call was answered but the answer could not be delivered");
        }
    }
}
