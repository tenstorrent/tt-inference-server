// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Calls about a job that exists, on the processor.
//!
//! The jobs topic is read whole by every processor: a call about a job
//! reaches all of them, and each asks the one inference server it stands in
//! front of. A call for one job is preceded by the route's probe, a read-only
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

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::Method;
use tokio::sync::{Semaphore, watch};

use super::publish::publish;
use super::upstream::{CallResult, Upstream};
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
    pub upstream: Arc<Upstream>,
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
    let budget = Duration::from_millis(remaining_ms as u64);
    let started = Instant::now();
    let ask = |env: RequestEnvelope, left: Duration| async move {
        jobs.upstream
            .execute(
                &env,
                &jobs.once,
                left,
                shared.max_response_bytes,
                &jobs.handles,
            )
            .await
    };

    let (mut result, verdict) = match call {
        JobCall::List => {
            let result = ask(env.clone(), budget).await;
            let verdict = match verdict_of(&result) {
                Verdict::Owner if result.status == 200 => Verdict::List,
                Verdict::Owner => Verdict::Unknown,
                other => other,
            };
            (result, verdict)
        }
        JobCall::One { probe: None } => {
            let result = ask(env.clone(), budget).await;
            // When the GET is its own probe, replay redirects and responses to
            // conditional or range requests. Transport failures remain unknown.
            let replay = matches!(result.status, 300..=399 | 412 | 416);
            let verdict = if result.outcome == Outcome::Ok && replay {
                Verdict::Owner
            } else {
                verdict_of(&result)
            };
            (result, verdict)
        }
        JobCall::One { probe: Some(path) } => {
            let probed = ask(probe_of(&env, path), budget).await;
            match verdict_of(&probed) {
                Verdict::Owner => {
                    let left = budget.saturating_sub(started.elapsed());
                    (ask(env.clone(), left).await, Verdict::Owner)
                }
                other => (probed, other),
            }
        }
    };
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
