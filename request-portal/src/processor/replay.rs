// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Controlled replay. One durable successor per failed dispatch cycle.
//! Neither the dead letter nor the journal contains a request or response body.
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use crate::bus::rabbit;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use super::journal::{Journal, State};
use crate::bus::{Bus, Delivery};
use crate::config::{Config, model::ReplayConfig};
use crate::envelope::{ReplyAddress, RequestEnvelope};
use crate::lifecycle::now_ms;

const PARENT: &str = "tt-replay-parent";
const SINK: &str = "dlq-replay";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Letter {
    pub id: Uuid,
    source_topic: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    partition: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    offset: Option<i64>,
    reason: String,
    status: u16,
    attempts: u32,
}

impl Letter {
    pub fn parse(d: &Delivery, config: &Config) -> Option<Self> {
        let l: Self = serde_json::from_slice(&d.payload).ok()?;
        let t = config.topics.get(&l.source_topic)?;
        (d.key.as_deref() == Some(l.id.to_string().as_bytes())
            && match (
                config.rabbitmq.is_some(),
                l.source_kind.as_deref(),
                l.partition,
                l.offset,
            ) {
                (true, Some("rabbitmq"), None, None) => true,
                (false, None, Some(p), Some(o)) => p >= 0 && (p as u32) < t.partitions && o >= 0,
                _ => false,
            }
            && matches!(
                l.reason.as_str(),
                "connect_error" | "http_status" | "processor_panic" | "attempt_outcome_unknown"
            ))
        .then_some(l)
    }

    pub(crate) async fn indexed(config: &Config, id: Uuid) -> Result<Self> {
        let dir = config
            .processor
            .retry_journal_dir
            .as_ref()
            .context("missing journal")?;
        let data = tokio::fs::read(dir.join(format!("{id}.letter")))
            .await
            .context("cannot read dead-letter index")?;
        let d = Delivery {
            key: Some(id.to_string().into()),
            payload: data.into(),
            headers: Default::default(),
            timestamp_ms: None,
            partition: rabbit::AMQP_DELIVERY,
            offset: 0,
        };
        Self::parse(&d, config).context("invalid dead-letter index")
    }

    fn transient(&self) -> bool {
        self.attempts > 0
            && matches!(
                (self.reason.as_str(), self.status),
                ("connect_error", 502) | ("http_status", 429 | 503)
            )
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub(super) struct Chain {
    pub root: Uuid,
    created_ms: i64,
    deadline_ms: i64,
    pub(super) cycle: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub(super) struct Failure {
    letter: Letter,
    chain: Chain,
    failed_ms: i64,
    next: Option<Uuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    digest: Option<[u8; 32]>,
    published: bool,
}

impl Chain {
    pub(super) fn valid(&self, cfg: &ReplayConfig) -> bool {
        let now = now_ms();
        self.cycle <= cfg.max_replays
            && self.created_ms <= now
            && self.deadline_ms > now
            && now.saturating_sub(self.created_ms) < cfg.max_request_age.0.as_millis() as i64
    }
}

pub(super) fn allowed(env: &RequestEnvelope, cfg: &ReplayConfig) -> bool {
    env.job.is_none()
        && env.method == http::Method::POST
        && cfg.idempotent_paths.contains(&env.path)
        && env.query.is_none()
        && env.headers.iter().all(|(name, _)| {
            matches!(
                name.as_str(),
                "content-type" | "accept" | "accept-encoding" | "user-agent" | "x-request-id"
            )
        })
        && env.headers.iter().any(|(name, value)| {
            name == "content-type"
                && value.to_str().is_ok_and(|s| {
                    s.split(';')
                        .next()
                        .is_some_and(|v| v.trim().eq_ignore_ascii_case("application/json"))
                })
        })
        && serde_json::from_slice::<serde_json::Value>(&env.body)
            .is_ok_and(|v| v.is_object() && v.get("async").is_none_or(|a| a == true))
}

pub(crate) fn validate_storage(config: &Config) -> Result<()> {
    if config.rabbitmq.is_some() && !config.dlq_replay.idempotent_paths.is_empty() {
        let dir = config
            .dlq_replay
            .payload_dir
            .as_deref()
            .context("missing payload directory")?;
        let meta = std::fs::symlink_metadata(dir)?;
        ensure!(meta.is_dir(), "payload_dir must be a directory");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            ensure!(
                meta.permissions().mode() & 0o077 == 0,
                "payload_dir must be private (0700)"
            );
        }
        let journal = config
            .processor
            .retry_journal_dir
            .as_deref()
            .context("missing journal")?;
        let payload = dir.canonicalize()?;
        let journal = journal.canonicalize()?;
        ensure!(
            !payload.starts_with(&journal) && !journal.starts_with(payload),
            "journal and payload directories must be separate"
        );
    }
    Ok(())
}

pub(super) async fn terminal(
    cfg: &ReplayConfig,
    d: &Delivery,
    record: &crate::bus::OutRecord,
    replay: Option<Chain>,
    journal: Option<&Journal>,
) -> State {
    if cfg.idempotent_paths.is_empty() {
        return State::Done;
    }
    let (Ok(env), Some(created_ms), Ok(letter)) = (
        RequestEnvelope::from_delivery(d),
        d.timestamp_ms,
        serde_json::from_slice::<Letter>(&record.payload),
    ) else {
        return State::Done;
    };
    if !allowed(&env, cfg) || !letter.transient() {
        return State::Done;
    }
    let chain = replay.unwrap_or(Chain {
        root: env.id,
        created_ms,
        deadline_ms: env.deadline_ms,
        cycle: 0,
    });
    let digest = if letter.source_kind.as_deref() == Some("rabbitmq")
        && chain.cycle < cfg.max_replays
        && chain.valid(cfg)
    {
        let (Some(dir), Some(j)) = (&cfg.payload_dir, journal) else {
            return State::Done;
        };
        if env.id != letter.id || d.key.as_deref() != Some(env.id.to_string().as_bytes()) {
            return State::Done;
        }
        // Rebuild from validated fields to discard unknown wire headers.
        let mut source = env.into_record(letter.source_topic.as_str().into(), created_ms);
        if let Some(parent) = d.headers.get(PARENT) {
            source.headers.push(PARENT, parent.clone());
        }
        let data = rabbit::encode(&source.key, &source.headers, created_ms, &source.payload);
        let hash = Sha256::digest(&data).into();
        j.write(dir.clone(), ".request", data).await;
        Some(hash)
    } else {
        None
    };
    State::Failed(Failure {
        letter,
        chain,
        digest,
        failed_ms: record.timestamp_ms,
        next: None,
        published: false,
    })
}

async fn read(dir: &Path, id: Uuid) -> Result<Option<State>> {
    match tokio::fs::read(dir.join(id.to_string())).await {
        Ok(data) => Ok(Some(
            serde_json::from_slice(&data).context("invalid journal state")?,
        )),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

// A reserved successor may already be delivered before the publisher has
// saved its acknowledgement. Never acquire the parent's lock from a child.
pub(super) async fn lineage(
    dir: &Path,
    d: &Delivery,
    env: &RequestEnvelope,
    topic: &str,
) -> Result<Chain> {
    let parent: Uuid = d
        .headers
        .get_str(PARENT)
        .context("missing replay parent")?
        .parse()?;
    let Some(State::Failed(f)) = read(dir, parent).await? else {
        anyhow::bail!("missing replay reservation")
    };
    ensure!(
        f.next == Some(env.id)
            && f.letter.source_topic == topic
            && f.letter.id == parent
            && env.deadline_ms == f.chain.deadline_ms
            && d.key.as_deref() == Some(env.id.to_string().as_bytes())
            && env.reply.instance.as_ref() == SINK,
        "unreserved replay"
    );
    Ok(Chain {
        cycle: f.chain.cycle + 1,
        ..f.chain
    })
}

pub(super) fn marked(d: &Delivery) -> bool {
    d.headers.get(PARENT).is_some()
        || (d.headers.get_str(crate::envelope::key::REPLY_TO) == Some(SINK)
            && d.headers.get_str(crate::envelope::key::REPLY_TOPIC) == Some("dlq-replay.unused"))
}

pub(super) fn result(processor: &str, response: &super::upstream::CallResult) -> State {
    let status = response.status;
    #[derive(Deserialize)]
    struct Job {
        id: String,
    }
    let job_id = (200..300)
        .contains(&status)
        .then(|| serde_json::from_slice::<Job>(&response.body).ok())
        .flatten()
        .map(|j| j.id)
        .filter(|s| {
            !s.is_empty()
                && s.len() <= 128
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
                && s != "."
                && s != ".."
        });
    State::Recovered {
        processor: processor.into(),
        outcome: response.outcome.as_str().into(),
        status,
        job_id,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    Eligible,
    Published(Uuid),
    Duplicate(Uuid),
    Exhausted,
    Ineligible,
    Expired,
    TooLarge,
    SourceMissing,
    SourceMismatch,
    Unverified,
}

pub struct Replay {
    pub config: Config,
    pub bus: Arc<dyn Bus>,
    pub metrics: crate::observability::metrics::ReplayMetrics,
}

impl Replay {
    fn dir(&self) -> Result<&Path> {
        self.config
            .processor
            .retry_journal_dir
            .as_deref()
            .context("replay requires processor.retry_journal_dir")
    }

    pub async fn inspect(&self, id: Uuid) -> Result<serde_json::Value> {
        Self::inspect_journal(self.dir()?, id).await
    }

    pub(crate) async fn inspect_journal(dir: &Path, id: Uuid) -> Result<serde_json::Value> {
        let mut attempts = Vec::new();
        let mut current = id;
        for _ in 0..=100 {
            match read(dir, current).await? {
                Some(State::Failed(f)) => {
                    attempts.push(serde_json::json!({
                        "id": current, "root": f.chain.root, "cycle": f.chain.cycle,
                        "failure": f.letter, "next": f.next, "broker_ack": f.published,
                        "deadline_ms": f.chain.deadline_ms, "failed_ms": f.failed_ms
                    }));
                    let Some(next) = f.next else { break };
                    current = next;
                }
                Some(State::Recovered {
                    processor,
                    outcome,
                    status,
                    job_id,
                }) => {
                    attempts.push(serde_json::json!({
                        "id": current, "submission_status": status, "job_id": job_id,
                        "processor":processor, "outcome":outcome
                    }));
                    break;
                }
                other => {
                    let state = match other {
                        Some(State::Done) => "terminal_unverified",
                        Some(State::ReplayExpired) => "expired",
                        Some(State::ReplayRejected) => "policy_rejected",
                        Some(State::Pending { .. }) => "dlq_pending",
                        Some(State::Running(_)) => "dispatch_reserved",
                        _ => "unobserved",
                    };
                    attempts.push(serde_json::json!({"id":current,"state":state}));
                    break;
                }
            }
        }
        Ok(serde_json::Value::Array(attempts))
    }

    async fn check(&self, letter: &Letter, automatic: bool) -> Result<Result<Failure, Decision>> {
        if !letter.transient() {
            return Ok(Err(Decision::Ineligible));
        }
        let state = read(self.dir()?, letter.id).await?;
        if automatic && matches!(state, Some(State::Pending { .. })) {
            anyhow::bail!("processor has not finalized the dead letter");
        }
        let Some(State::Failed(f)) = state else {
            return Ok(Err(Decision::Unverified));
        };
        if &f.letter != letter {
            return Ok(Err(Decision::SourceMismatch));
        }
        if let Some(next) = f.next
            && f.published
        {
            return Ok(Err(Decision::Duplicate(next)));
        }
        if f.chain.cycle >= self.config.dlq_replay.max_replays {
            return Ok(Err(Decision::Exhausted));
        }
        Ok(Ok(f))
    }

    pub async fn replay(&self, letter: &Letter, dry_run: bool) -> Result<Decision> {
        let f = match self.check(letter, false).await? {
            Ok(f) => f,
            Err(d) => return Ok(d),
        };
        if !f.chain.valid(&self.config.dlq_replay) {
            return Ok(Decision::Expired);
        }
        let d = match (
            self.config.rabbitmq.is_some(),
            letter.source_kind.as_deref(),
            letter.partition,
            letter.offset,
        ) {
            (true, Some("rabbitmq"), None, None) => {
                let dir = self
                    .config
                    .dlq_replay
                    .payload_dir
                    .as_deref()
                    .context("missing payload_dir")?;
                let data = match tokio::fs::read(dir.join(format!("{}.request", letter.id))).await {
                    Ok(data) => data,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        return Ok(Decision::SourceMissing);
                    }
                    Err(e) => return Err(e.into()),
                };
                if f.digest != Some(Sha256::digest(&data).into()) {
                    return Ok(Decision::SourceMismatch);
                }
                let Some(d) = rabbit::decode(data, 0) else {
                    return Ok(Decision::SourceMismatch);
                };
                d
            }
            (false, None, Some(p), Some(o)) => {
                let Some(d) = self.bus.read_at(&letter.source_topic, p, o).await? else {
                    return Ok(Decision::SourceMissing);
                };
                if d.partition != p || d.offset != o {
                    return Ok(Decision::SourceMismatch);
                }
                d
            }
            _ => return Ok(Decision::SourceMismatch),
        };
        let Ok(mut env) = RequestEnvelope::from_delivery(&d) else {
            return Ok(Decision::SourceMismatch);
        };
        if env.id != letter.id
            || env.deadline_ms != f.chain.deadline_ms
            || d.key.as_deref() != Some(letter.id.to_string().as_bytes())
            || d.timestamp_ms.is_none()
            || (f.chain.cycle == 0
                && (d.timestamp_ms != Some(f.chain.created_ms) || f.chain.root != env.id))
            || marked(&d) != (f.chain.cycle > 0)
        {
            return Ok(Decision::SourceMismatch);
        }
        let cfg = &self.config.dlq_replay;
        if !allowed(&env, cfg) {
            return Ok(Decision::Ineligible);
        }
        if !f.chain.valid(cfg) {
            return Ok(Decision::Expired);
        }
        if dry_run {
            return Ok(Decision::Eligible);
        }
        // Recheck under the processor's stable per-ID lock, after the slow read.
        let j = tokio::time::timeout(
            Duration::from_secs(2),
            Journal::open(self.dir()?.to_owned(), letter.id),
        )
        .await
        .context("journal busy")?;
        let State::Failed(mut locked) = j.state.clone() else {
            return Ok(Decision::Unverified);
        };
        ensure!(
            locked.letter == f.letter && locked.chain == f.chain && locked.digest == f.digest,
            "journal changed"
        );
        if let Some(next) = locked.next
            && locked.published
        {
            return Ok(Decision::Duplicate(next));
        }
        let next = *locked.next.get_or_insert_with(Uuid::now_v7);
        j.save(State::Failed(locked.clone())).await;
        if !f.chain.valid(cfg) {
            return Ok(Decision::Expired);
        }
        env.id = next;
        env.reply = ReplyAddress {
            topic: "dlq-replay.unused".into(),
            partition: self.config.rabbitmq.is_none().then_some(0),
            instance: SINK.into(),
        };
        let mut record = env.into_record(letter.source_topic.as_str().into(), now_ms());
        record.headers.push(PARENT, letter.id.to_string());
        self.metrics.attempts.inc();
        match self.bus.producer().send(record).await {
            Ok(()) => {}
            Err(crate::bus::SendError::TooLarge) => return Ok(Decision::TooLarge),
            Err(e) => return Err(e).context("replay publication unconfirmed"),
        }
        locked.published = true;
        j.save(State::Failed(locked)).await;
        Ok(Decision::Published(next))
    }
}

impl Replay {
    pub fn new(
        config: Config,
        bus: Arc<dyn Bus>,
        metrics: &crate::observability::metrics::Metrics,
    ) -> Self {
        Self {
            config,
            bus,
            metrics: crate::observability::metrics::ReplayMetrics::new(metrics),
        }
    }

    pub fn topic(&self) -> Result<&str> {
        self.config
            .processor
            .dead_letter_topic
            .as_deref()
            .context("processor.dead_letter_topic is required")
    }

    fn delay(&self, f: &Failure) -> Duration {
        let cfg = &self.config.dlq_replay;
        let delay = (cfg
            .initial_backoff
            .0
            .saturating_mul(1u32 << f.chain.cycle.min(31)))
        .min(cfg.max_backoff.0);
        let due = f
            .failed_ms
            .saturating_add(delay.as_millis() as i64)
            .min(f.chain.deadline_ms)
            .min(
                f.chain
                    .created_ms
                    .saturating_add(cfg.max_request_age.0.as_millis() as i64),
            );
        Duration::from_millis(due.saturating_sub(now_ms()).max(0) as u64).min(delay)
    }

    async fn process(&self, l: &Letter, slots: &tokio::sync::Semaphore) -> Result<Decision> {
        // Sleep outside the HTTP/Kafka work limit. The failure timestamp is
        // durable so a restart never starts a fresh backoff window.
        let f = match self.check(l, true).await? {
            Ok(f) => f,
            Err(d) => return Ok(d),
        };
        tokio::time::sleep(self.delay(&f)).await;
        let _slot = slots.acquire().await?;
        let _inflight = crate::observability::metrics::GaugeGuard::new(&self.metrics.inflight);
        let _timer = self.metrics.duration.start_timer();
        self.replay(l, false).await
    }

    async fn work(&self, l: &Letter, slots: &tokio::sync::Semaphore) {
        let mut pause = Duration::from_millis(250);
        loop {
            match self.process(l, slots).await {
                Ok(d) => {
                    match d {
                        Decision::Published(_) => self.metrics.success.inc(),
                        Decision::Duplicate(_) => self.metrics.duplicates.inc(),
                        Decision::SourceMissing => self.metrics.source_missing.inc(),
                        Decision::Exhausted => self.metrics.exhausted.inc(),
                        _ => self.metrics.skipped.inc(),
                    }
                    tracing::info!(id=%l.id,decision=?d,"DLQ replay decision");
                    return;
                }
                Err(_) => {
                    self.metrics.failures.inc();
                    tracing::warn!(id=%l.id,"retrying replay after infrastructure error");
                    tokio::time::sleep(pause).await;
                    pause = pause
                        .saturating_mul(2)
                        .min(self.config.dlq_replay.max_backoff.0);
                }
            }
        }
    }

    pub async fn worker(self: Arc<Self>, stop: tokio::sync::watch::Receiver<bool>) -> Result<()> {
        use crate::bus::RecvError;
        use tokio::task::JoinSet;
        let cfg = &self.config.dlq_replay;
        ensure!(cfg.enabled, "automatic replay is disabled");
        ensure!(self.dir()?.is_dir(), "missing journal directory");
        let topic = self.topic()?;
        let group = format!(
            "{}.dlq-replay.{topic}",
            self.config.processor.consumer_group
        );
        let consumer = self
            .bus
            .tasks(
                topic,
                &group,
                if self.bus.retained_log() {
                    cfg.concurrency
                } else {
                    1024
                },
            )
            .await?;
        let slots = Arc::new(tokio::sync::Semaphore::new(cfg.concurrency));
        let mut tasks = JoinSet::new();
        let shutdown = crate::lifecycle::wait_stop(stop);
        tokio::pin!(shutdown);
        // Only small, parsed metadata waits for the backoff timer. Bound even
        // that queue while allowing unrelated records to finish out of order.
        loop {
            tokio::select! {
                _ = &mut shutdown => break,
                Some(done) = tasks.join_next(), if !tasks.is_empty() => { done?; }
                d = consumer.recv(), if tasks.len() < 1024 => {
                    let d = match d {
                        Ok(d) => d,
                        Err(RecvError::Closed) => break,
                        Err(RecvError::Transient(_)) => {
                            self.metrics.failures.inc();
                            tokio::time::sleep(Duration::from_millis(250)).await;
                            continue;
                        }
                    };
                    let (p, o) = (d.partition, d.offset);
                    let Some(l) = Letter::parse(&d, &self.config) else {
                        self.metrics.skipped.inc();
                        consumer.ack(p, o).await;
                        continue;
                    };
                    let (service, limit, receiver) = (self.clone(), slots.clone(), consumer.clone());
                    tasks.spawn(async move {
                        service.work(&l, &limit).await;
                        receiver.ack(p, o).await;
                    });
                }
            }
        }
        let drain = async {
            while let Some(result) = tasks.join_next().await {
                result?;
            }
            Ok::<_, tokio::task::JoinError>(())
        };
        if let Ok(r) = tokio::time::timeout(self.config.processor.graceful_shutdown.0, drain).await
        {
            r?;
        }
        tasks.shutdown().await;
        consumer.close().await;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
