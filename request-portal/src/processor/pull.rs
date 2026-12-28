// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! RabbitMQ generation scheduling. Only the worker owning an endpoint can
//! submit to it. A worker never has more than one HTTP submission in progress.
use super::{Shared, TopicRuntime, run_task, upstream::Assignment};
use crate::bus::{Consumer, RecvError};
use crate::lifecycle::wait_stop;
use anyhow::{Context, Result, bail};
use futures_util::stream::{FuturesUnordered, StreamExt};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio::sync::{Semaphore, oneshot, watch};
use tokio::task::JoinSet;

struct Lane {
    topic: Arc<TopicRuntime>,
    index: usize,
    slots: Arc<Semaphore>,
    reader: Arc<dyn Consumer>,
}

pub(super) async fn run(
    topics: Vec<Arc<TopicRuntime>>,
    shared: Arc<Shared>,
    graceful: Duration,
    consuming: Arc<AtomicUsize>,
    shutdown: watch::Receiver<bool>,
) -> Result<()> {
    let mut endpoints = BTreeMap::new();
    for topic in &topics {
        // All servers pulling from this queue share one concurrency budget.
        let slots = Arc::new(Semaphore::new(topic.concurrency));
        for (index, server) in topic.upstream.servers.iter().enumerate() {
            // Each channel owns its delivery tags and has no prefetch.
            let reader = shared
                .bus
                .tasks(&topic.name, &topic.group, 0)
                .await
                .with_context(|| format!("opening pull channel for {}", topic.name))?;
            endpoints
                .entry(server.endpoint())
                .or_insert_with(Vec::new)
                .push(Lane {
                    topic: topic.clone(),
                    index,
                    slots: slots.clone(),
                    reader,
                });
        }
    }
    tracing::info!(
        servers = endpoints.len(),
        queues = topics.len(),
        "starting RabbitMQ generation workers"
    );
    let mut workers = JoinSet::new();
    for (offset, mut lanes) in endpoints.into_values().enumerate() {
        // Stagger starting queues across servers, then rotate after each hit.
        let start = offset % lanes.len();
        lanes.rotate_left(start);
        workers.spawn(worker(lanes, shared.clone(), graceful, shutdown.clone()));
    }
    consuming.fetch_add(topics.len(), Ordering::Relaxed);
    while let Some(joined) = workers.join_next().await {
        joined.context("generation worker panicked")??;
    }
    consuming.fetch_sub(topics.len(), Ordering::Relaxed);
    Ok(())
}

async fn worker(
    lanes: Vec<Lane>,
    shared: Arc<Shared>,
    graceful: Duration,
    shutdown: watch::Receiver<bool>,
) -> Result<()> {
    let mut running = JoinSet::new();
    let result = tokio::select! {
        biased;
        _ = wait_stop(shutdown) => Ok(()),
        result = serve(&lanes, &shared, &mut running) => result,
    };
    // Do not cancel a get and resume using the same channel. Close after
    // draining all handlers so any in-flight, unacknowledged task returns.
    let drain = async {
        while let Some(done) = running.join_next().await {
            done?;
        }
        Ok::<_, tokio::task::JoinError>(())
    };
    let drained = tokio::time::timeout(graceful, drain).await;
    running.shutdown().await;
    for lane in lanes {
        lane.reader.close().await;
    }
    match drained {
        Ok(done) => done?,
        Err(_) => tracing::warn!("generation worker exceeded shutdown grace period"),
    }
    result
}

async fn serve(lanes: &[Lane], shared: &Arc<Shared>, running: &mut JoinSet<()>) -> Result<()> {
    let mut cursor = 0;
    let mut idle = Duration::from_millis(10);
    'scan: loop {
        while let Some(done) = running.try_join_next() {
            done?;
        }
        let mut probed: Option<&super::upstream::Upstream> = None;
        let mut ready = false;
        let mut empty = false;
        for offset in 0..lanes.len() {
            let current = (cursor + offset) % lanes.len();
            let lane = &lanes[current];
            if lane.slots.available_permits() == 0 {
                continue;
            }
            let server = &lane.topic.upstream.servers[lane.index];
            // Reuse a probe only within this scan and for identical client
            // settings. Different pools may use different credentials.
            if !probed.is_some_and(|last| std::ptr::eq(server, last)) {
                let limit = lane
                    .topic
                    .queue_size_threshold
                    .context("missing admission limit")?;
                ready = server.accepts_job(limit).await;
                probed = Some(server);
            }
            if !ready {
                continue;
            }
            // Never tie up a queue slot while waiting for a busy server.
            let Ok(permit) = lane.slots.clone().try_acquire_owned() else {
                continue;
            };
            let delivery = match lane.reader.poll_task().await {
                Ok(Some(d)) => d,
                Ok(None) => {
                    empty = true;
                    continue;
                }
                Err(RecvError::Transient(error)) => {
                    tracing::warn!(topic=%lane.topic.name,%error,"RabbitMQ pull failed");
                    continue;
                }
                Err(RecvError::Closed) => bail!("pull channel closed for {}", lane.topic.name),
            };
            cursor = (current + 1) % lanes.len();
            idle = Duration::from_millis(10);
            let (release, released) = oneshot::channel();
            let assignment = Assignment::Worker {
                index: lane.index,
                _done: release,
            };
            let (topic, consumer, shared) =
                (lane.topic.clone(), lane.reader.clone(), shared.clone());
            running.spawn(async move {
                run_task(&topic, &shared, consumer, delivery, Some(assignment)).await;
                drop(permit);
            });
            // Only this worker may choose the next request for this server.
            // Keep publishing the previous response in parallel.
            let _ = released.await;
            continue 'scan;
        }
        if probed.is_none() {
            // All queues are capped. Wake as soon as any handler finishes,
            // then check server readiness before claiming a slot for a get.
            let mut available = lanes
                .iter()
                .map(|lane| lane.slots.acquire())
                .collect::<FuturesUnordered<_>>();
            drop(available.next().await);
        } else if empty {
            tokio::time::sleep(idle).await;
            idle = (idle * 2).min(Duration::from_millis(250));
        } else {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}
