// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Job discovery on the sender. A cached RabbitMQ status poll goes directly
//! to the known processor before falling back to this broadcast path.
//!
//! ```text
//!   caller ──► job route ──► envelope ──produce──► jobs topic ──► every processor
//!     ▲                                                              │ asks its own
//!     └── the owner's answer, or 404 once every ◄── completions ◄────┘ inference server
//!         processor said "not mine"
//! ```
//!
//! An inference server keeps a job in its own memory, so only the server that
//! accepted a job can answer for it. Repeated status polls try that processor
//! first. During discovery each processor asks the server it stands in
//! front of and reports a [`Verdict`]. The first `owner` is the answer.
//!
//! **"Not found" needs every processor.** A `404` is passed on only when every
//! processor that was there when the call went out has said `not_mine`, and
//! none has gone away within `jobs.departure_grace`. Otherwise the job may be
//! on the server that did not answer, and the caller gets `503 owner_unknown`
//! with `Retry-After` instead. To know who "every processor" is, the sender
//! reads the processors' presence from the same topic.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use bytes::{BufMut, Bytes, BytesMut};
use dashmap::DashMap;
use http::request::Parts;
use http::{HeaderValue, Method, Response, StatusCode, header};
use hyper::body::Incoming;
use serde_json::value::RawValue;
use tokio::sync::{mpsc, watch};
use uuid::Uuid;

use super::Sender;
use super::handler::{Rejected, reject};
use crate::config::model::JobsConfig;
use crate::envelope::{Completion, JobCall, Outcome, Presence, RequestEnvelope, Verdict};
use crate::error::{ApiError, Body};
use crate::http::headers::request_for_envelope;
use crate::jobs::{Hit, JobRoute, JobRouteTable};
use crate::lifecycle::now_ms;
use crate::observability::metrics::{JobResult, Metrics, OwnerMetrics, Rejection};

/// No inference server issues job ids anywhere near this long.
const MAX_JOB_ID_BYTES: usize = 128;

/// Seconds a caller should wait before retrying when a server could not be
/// asked: long enough for a restart to be noticed, short enough for a poll loop.
const RETRY_AFTER_SECS: u32 = 2;

/// On a job list that lacks the jobs of servers that could not be asked: how
/// many. The body stays the API's plain array, so a header is the only place
/// left to say it.
const LIST_INCOMPLETE: &str = "x-portal-list-incomplete";

type PollKey = (Arc<str>, String);
const OWNER_TTL: Duration = Duration::from_secs(60);

#[cfg(test)]
mod poll_tests;

#[cfg(test)]
mod owner_tests {
    use super::*;

    #[test]
    fn hints_are_bounded_scoped_and_expire() {
        let jobs = Jobs::new(
            &JobsConfig {
                owner_cache_capacity: 1,
                ..Default::default()
            },
            &Metrics::new("test"),
        )
        .unwrap();
        let key: PollKey = ("jobs".into(), "42".into());
        let other: PollKey = ("videos".into(), "42".into());
        jobs.on_record(Some(Presence {
            processor: "a".into(),
        }));
        jobs.remember(key.clone(), "a");
        jobs.remember(other.clone(), "a");
        assert_eq!(jobs.owner(&key).as_deref(), Some("a"));
        assert!(jobs.owner(&other).is_none());
        jobs.roster.lock().unwrap().owners.get_mut(&key).unwrap().1 -= OWNER_TTL;
        assert!(jobs.owner(&key).is_none());
        jobs.sweep();
        jobs.remember(other.clone(), "a");
        assert_eq!(jobs.owner(&other).as_deref(), Some("a"));
    }

    #[test]
    fn departed_processor_does_not_recover_old_hints_on_rejoin() {
        let jobs = Jobs::new(&JobsConfig::default(), &Metrics::new("test")).unwrap();
        let key: PollKey = ("jobs".into(), "42".into());
        let presence = Presence {
            processor: "a".into(),
        };
        jobs.on_record(Some(presence.clone()));
        jobs.remember(key.clone(), "a");
        *jobs.roster.lock().unwrap().live.get_mut("a").unwrap() -=
            jobs.processor_timeout + Duration::from_secs(1);
        jobs.sweep();
        jobs.on_record(Some(presence));
        assert!(jobs.owner(&key).is_none());
    }
}

#[derive(Default)]
struct Roster {
    flights: HashMap<PollKey, watch::Sender<()>>,
    owners: HashMap<PollKey, (Arc<str>, Instant)>,
    /// When each processor was last heard from.
    live: HashMap<Arc<str>, Instant>,
    /// When each processor that fell silent was noticed.
    departed: HashMap<Arc<str>, Instant>,
}

// Drop the channel on every exit, including cancellation. Followers only
// reuse a processor name. Each request still gets its own authorization and body.
struct Discovery<'a>(&'a Jobs, PollKey);
impl Drop for Discovery<'_> {
    fn drop(&mut self) {
        self.0.roster.lock().unwrap().flights.remove(&self.1);
    }
}

pub struct Jobs {
    closed: AtomicBool,
    cache: OwnerMetrics,
    pub(crate) table: JobRouteTable,
    pub(crate) topic: Arc<str>,
    timeout: Duration,
    max_body_bytes: usize,
    processor_timeout: Duration,
    departure_grace: Duration,
    /// Before this the sender has not listened long enough to have heard from
    /// every processor, so it cannot say that nobody has a job.
    settled_at: OnceLock<Instant>,
    settle_window: Duration,
    roster: Mutex<Roster>,
    owner_cache_capacity: usize,
    expected_processors: Vec<String>,
    owner_poll_timeout: Duration,
    max_list_bytes: usize,
    /// Bumped whenever a processor appears or falls silent.
    roster_version: watch::Sender<u64>,
    waiting: DashMap<Uuid, Inbox>,
}

struct Inbox {
    tx: mpsc::UnboundedSender<Completion>,
    list_bytes_left: usize,
}

/// Removes a call from the waiting set however it ends.
struct Waiting<'a> {
    jobs: &'a Jobs,
    id: Uuid,
    rx: mpsc::UnboundedReceiver<Completion>,
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.jobs.waiting.remove(&self.id);
    }
}

impl Jobs {
    pub fn new(config: &JobsConfig, metrics: &Metrics) -> Result<Self, Vec<String>> {
        Ok(Self {
            cache: OwnerMetrics::new(metrics),
            closed: AtomicBool::new(false),
            table: JobRouteTable::build(&config.routes)?,
            topic: config.topic.as_str().into(),
            timeout: config.timeout.0,
            max_body_bytes: config.max_body_bytes.as_usize(),
            processor_timeout: config.processor_timeout.0,
            departure_grace: config.departure_grace.0,
            settled_at: OnceLock::new(),
            settle_window: config.heartbeat.0 * 2,
            roster: Mutex::default(),
            owner_cache_capacity: config.owner_cache_capacity,
            expected_processors: config.expected_processors.clone(),
            owner_poll_timeout: config.owner_poll_timeout.0,
            max_list_bytes: config.max_list_bytes.as_usize(),
            roster_version: watch::Sender::new(0),
            waiting: DashMap::new(),
        })
    }

    /// How often [`Jobs::sweep`] should run.
    pub fn sweep_interval(&self) -> Duration {
        (self.processor_timeout / 4).clamp(Duration::from_millis(20), Duration::from_secs(1))
    }

    /// A record from the jobs topic. Only presence matters here; the calls on
    /// it are for the processors.
    pub fn on_record(&self, presence: Option<Presence>) -> Option<usize> {
        let who: Arc<str> = presence?.processor.into();
        let mut roster = self.roster.lock().unwrap();
        let new = roster.live.insert(who.clone(), Instant::now()).is_none();
        if new {
            roster.departed.remove(&who);
            self.roster_version.send_modify(|v| *v += 1);
        }
        Some(roster.live.len())
    }

    /// Move the processors that fell silent out of the live set, and forget
    /// the ones that left longer ago than the grace time. Returns how many
    /// are live.
    pub fn sweep(&self) -> usize {
        let now = Instant::now();
        let mut roster = self.roster.lock().unwrap();
        let silent: Vec<Arc<str>> = roster
            .live
            .iter()
            .filter(|(_, seen)| now.duration_since(**seen) > self.processor_timeout)
            .map(|(who, _)| who.clone())
            .collect();
        for who in &silent {
            roster.live.remove(who);
            roster.departed.insert(who.clone(), now);
            tracing::warn!(processor = %who, "a processor that answers job calls fell silent");
        }
        roster
            .departed
            .retain(|_, at| now.duration_since(*at) <= self.departure_grace);
        let Roster { live, owners, .. } = &mut *roster;
        let before = owners.len();
        owners.retain(|_, (who, at)| live.contains_key(who) && at.elapsed() < OWNER_TTL);
        self.cache.eviction.inc_by((before - owners.len()) as u64);
        self.cache.size.set(owners.len() as i64);
        if !silent.is_empty() {
            self.roster_version.send_modify(|v| *v += 1);
        }
        roster.live.len()
    }

    fn owner(&self, key: &PollKey) -> Option<Arc<str>> {
        Self::lookup(&self.roster.lock().unwrap(), key)
    }

    fn lookup(roster: &Roster, key: &PollKey) -> Option<Arc<str>> {
        let (who, at) = roster.owners.get(key)?;
        (at.elapsed() < OWNER_TTL && roster.live.contains_key(who)).then(|| who.clone())
    }

    async fn discover(
        &self,
        key: &PollKey,
        budget: Duration,
    ) -> Result<(Option<Arc<str>>, Option<Discovery<'_>>), Rejected> {
        let mut done = {
            let mut roster = self.roster.lock().unwrap();
            if let Some(owner) = Self::lookup(&roster, key) {
                self.cache.hit.inc();
                return Ok((Some(owner), None));
            }
            self.cache.miss.inc();
            if let Some(tx) = roster.flights.get(key) {
                self.cache.coalesced.inc();
                tx.subscribe()
            } else if roster.flights.len() < self.owner_cache_capacity {
                roster.flights.insert(key.clone(), watch::Sender::new(()));
                return Ok((None, Some(Discovery(self, key.clone()))));
            } else {
                return Ok((None, None));
            }
        };
        // Closed means the leader finished. No hint means we must ask independently.
        let _ = tokio::time::timeout(budget, done.changed())
            .await
            .map_err(|_| owner_unknown())?;
        Ok((self.owner(key), None))
    }

    fn remember(&self, key: PollKey, who: &str) {
        let mut roster = self.roster.lock().unwrap();
        if roster.live.contains_key(who)
            && (roster.owners.len() < self.owner_cache_capacity || roster.owners.contains_key(&key))
        {
            roster.owners.insert(key, (who.into(), Instant::now()));
            self.cache.size.set(roster.owners.len() as i64);
        }
    }

    fn forget_owner(&self, key: &PollKey, owner: &str) {
        let mut roster = self.roster.lock().unwrap();
        if roster
            .owners
            .get(key)
            .is_some_and(|(who, _)| who.as_ref() == owner)
        {
            roster.owners.remove(key);
            self.cache.eviction.inc();
            self.cache.size.set(roster.owners.len() as i64);
        }
    }

    fn live(&self) -> Vec<Arc<str>> {
        self.roster.lock().unwrap().live.keys().cloned().collect()
    }

    fn awaiting_answers(&self, answered: &HashSet<String>) -> bool {
        self.roster
            .lock()
            .unwrap()
            .live
            .keys()
            .any(|id| !answered.contains(id.as_ref()))
    }

    /// Time spent connecting to the broker does not count as listening.
    pub(super) fn start_listening(&self) {
        self.settled_at
            .get_or_init(|| Instant::now() + self.settle_window);
    }

    fn everyone_is_settled(&self) -> bool {
        self.settled_at
            .get()
            .is_some_and(|at| Instant::now() >= *at)
    }

    /// Whether every server that could hold a job can be asked right now.
    fn everyone_is_known(&self, answered: &HashSet<String>) -> bool {
        // Check membership and coverage together, including joins since publication.
        let roster = self.roster.lock().unwrap();
        self.everyone_is_settled()
            && roster.departed.is_empty()
            && self
                .expected_processors
                .iter()
                .all(|id| roster.live.contains_key(id.as_str()))
            && roster.live.keys().all(|id| answered.contains(id.as_ref()))
    }

    fn register(&self, id: Uuid) -> Waiting<'_> {
        let (tx, rx) = mpsc::unbounded_channel();
        self.waiting.insert(
            id,
            Inbox {
                tx,
                list_bytes_left: self.max_list_bytes,
            },
        );
        Waiting { jobs: self, id, rx }
    }

    /// Hand a processor's answer to the call waiting for it. `false` if nobody
    /// is: the call was already answered, or the caller gave up.
    pub fn on_answer(&self, mut completion: Completion) -> bool {
        let Some(mut inbox) = self.waiting.get_mut(&completion.id) else {
            return false;
        };
        // Charge before enqueueing. A burst of replies can arrive while the
        // caller is still waiting for the broker to acknowledge publication.
        if completion.verdict == Some(Verdict::List) && completion.outcome == Outcome::Ok {
            if let Some(left) = inbox.list_bytes_left.checked_sub(completion.body.len()) {
                inbox.list_bytes_left = left;
            } else {
                completion.body = Bytes::new();
                completion.outcome = Outcome::ResponseTooLarge;
            }
        }
        inbox.tx.send(completion).is_ok()
    }

    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    /// Wake every waiting call with "shutting down".
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.waiting.clear();
    }
}

/// What the processors said about one call.
#[derive(Default)]
struct Tally {
    answered: HashSet<String>,
    not_mine: Option<Completion>,
    denied: Option<Completion>,
    unknown: usize,
    lists: Vec<Bytes>,
}

/// Append borrowed JSON elements one at a time, keeping each job byte-for-byte
/// without building a second collection of parsed items.
struct AppendJobs<'a>(&'a mut BytesMut);

impl<'de> serde::de::Visitor<'de> for AppendJobs<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a JSON array of jobs")
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while let Some(item) = seq.next_element::<&RawValue>()? {
            if self.0.len() > 1 {
                self.0.put_u8(b',');
            }
            self.0.put_slice(item.get().as_bytes());
        }
        Ok(())
    }
}

fn trim_trailing_slash(path: &str) -> &str {
    if path.len() > 1 {
        path.strip_suffix('/').unwrap_or(path)
    } else {
        path
    }
}

fn shutting_down() -> Rejected {
    reject(
        Rejection::Shutdown,
        ApiError::unavailable("shutting_down", "the sender is shutting down"),
    )
}

fn owner_unknown() -> Rejected {
    reject(
        Rejection::OwnerUnknown,
        ApiError::unavailable(
            "owner_unknown",
            "not every server could say whether it holds the job; retry shortly",
        )
        .with_retry_after(RETRY_AFTER_SECS),
    )
}

impl Sender {
    /// Try the known processor first. A separate correlation ID keeps
    /// late replies from counting toward a subsequent broadcast's 404 quorum.
    async fn call_owner(
        &self,
        jobs: &Jobs,
        envelope: &RequestEnvelope,
        key: &PollKey,
        owner: &str,
        remaining: Duration,
    ) -> Result<Option<Completion>, Rejected> {
        let mut targeted = envelope.clone();
        targeted.id = Uuid::now_v7();
        let mut waiting = jobs.register(targeted.id);
        if jobs.closed.load(Ordering::Acquire) {
            return Err(shutting_down());
        }
        let mut record = targeted.into_record(jobs.topic.clone(), now_ms());
        record.headers.push(
            crate::envelope::key::POLL_OWNER,
            Bytes::copy_from_slice(owner.as_bytes()),
        );
        let started = Instant::now();
        match self
            .produce(record, waiting.id, &jobs.topic, remaining)
            .await
        {
            Err(crate::bus::SendError::Unroutable) => {
                jobs.forget_owner(key, owner);
                return Ok(None);
            }
            Err(e) => return Err(e.into()),
            Ok(()) => {}
        }
        let left = remaining.saturating_sub(started.elapsed());
        // Only status polls reserve time for a second lookup. Never race
        // an in-flight download or mutation with a broadcast.
        let status_poll = envelope.method == Method::GET
            && matches!(envelope.job, Some(JobCall::One { probe: None }));
        let wait = if status_poll {
            (left / 2).min(jobs.owner_poll_timeout)
        } else {
            left
        };
        match tokio::time::timeout(wait, waiting.rx.recv()).await {
            Ok(None) => Err(shutting_down()),
            Ok(Some(c))
                if c.processor == owner
                    && matches!(c.verdict, Some(Verdict::Owner | Verdict::Denied)) =>
            {
                Ok(Some(c))
            }
            Ok(Some(c))
                if c.processor == owner
                    && matches!(c.verdict, Some(Verdict::NotMine | Verdict::Unknown)) =>
            {
                // For a probed operation both verdicts come from the GET
                // before dispatch. Once dispatched, even a failed operation
                // returns Owner and its actual outcome.
                jobs.forget_owner(key, owner);
                Ok(None)
            }
            _ if envelope.method != Method::GET => Err(reject(
                Rejection::Timeout,
                ApiError::new(
                    StatusCode::GATEWAY_TIMEOUT,
                    "job_outcome_unknown",
                    "job operation may have run; check job status before retrying",
                ),
            )),
            _ if !status_poll => Err(reject(
                Rejection::Timeout,
                ApiError::new(
                    StatusCode::GATEWAY_TIMEOUT,
                    "timeout",
                    "job download timed out",
                ),
            )),
            // A timeout says nothing about ownership. Keep the hint until
            // discovery replaces it, the processor leaves or the TTL expires.
            _ => Ok(None),
        }
    }

    /// Route eligible calls to a cached owner or discover the job.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn job_call(
        &self,
        jobs: &Jobs,
        hit: Hit<'_>,
        parts: &Parts,
        body: Incoming,
        path: &str,
        id: Uuid,
        started: Instant,
        received_ms: i64,
    ) -> Result<Response<Body>, Rejected> {
        let route = hit.route();
        let mut poll_key = None;
        let mut operation_key = None;
        let call = match hit {
            Hit::List(_) if parts.method != Method::GET => {
                let mut response = ApiError::new(
                    StatusCode::METHOD_NOT_ALLOWED,
                    "method_not_allowed",
                    "a job list can only be read",
                )
                .to_response(&id.to_string());
                response
                    .headers_mut()
                    .insert(header::ALLOW, HeaderValue::from_static("GET"));
                return Ok(response);
            }
            Hit::List(_) => JobCall::List,
            Hit::Job(_, job) if job.len() > MAX_JOB_ID_BYTES => {
                return Err(reject(
                    Rejection::NoRoute,
                    ApiError::not_found("no job has an id that long"),
                ));
            }
            Hit::Job(route, job) => {
                let probe = route.probe_path(job);
                let is_the_probe =
                    parts.method == Method::GET && trim_trailing_slash(path) == probe;
                if jobs.owner_cache_capacity > 0 {
                    let key = (route.name.clone(), job.to_string());
                    if is_the_probe {
                        poll_key = Some(key);
                    } else if self.opts.rabbitmq {
                        operation_key = Some(key);
                    }
                }
                JobCall::One {
                    probe: (!is_the_probe).then_some(probe),
                }
            }
        };
        let is_list = call == JobCall::List;

        let remaining = || jobs.timeout.saturating_sub(started.elapsed());
        let (body, buffered) = self
            .read_body(
                &parts.headers,
                body,
                jobs.max_body_bytes,
                &jobs.topic,
                remaining(),
            )
            .await?;

        let mut expected = jobs.live();
        if expected.is_empty() {
            return Err(reject(
                Rejection::NoProcessors,
                ApiError::unavailable(
                    "no_processors",
                    "no processor is there to ask its server about jobs; retry shortly",
                )
                .with_retry_after(RETRY_AFTER_SECS),
            ));
        }

        let envelope = RequestEnvelope {
            id,
            method: parts.method.clone(),
            path: path.to_string(),
            query: parts.uri.query().map(str::to_string),
            route: Some(route.name.to_string()),
            deadline_ms: received_ms + jobs.timeout.as_millis() as i64,
            reply: self.reply.clone(),
            headers: request_for_envelope(&parts.headers, &self.opts.drop_headers),
            body,
            job: Some(call),
        };
        let _discovery;
        if let Some(key) = poll_key.as_ref().or(operation_key.as_ref()) {
            // Only status polls share in-flight discovery. An operation can
            // reuse an existing hint but never waits behind another action.
            let (hint, guard) = if poll_key.is_some() {
                jobs.discover(key, remaining()).await?
            } else {
                let owner = jobs.owner(key);
                if owner.is_some() {
                    jobs.cache.hit.inc();
                } else {
                    jobs.cache.miss.inc();
                }
                (owner, None)
            };
            _discovery = guard;
            if jobs.closed.load(Ordering::Acquire) {
                return Err(shutting_down());
            }
            if remaining().is_zero() {
                return Err(owner_unknown());
            }
            if let Some(owner) = hint {
                if let Some(c) = self
                    .call_owner(jobs, &envelope, key, &owner, remaining())
                    .await?
                {
                    if c.verdict == Some(Verdict::Denied) {
                        self.metrics.job_call(&route.name, JobResult::Denied);
                        return Ok(self.replay(c, id));
                    }
                    if parts.method == Method::DELETE && (200..300).contains(&c.status) {
                        jobs.forget_owner(key, &owner);
                    }
                    self.metrics.job_call(&route.name, JobResult::Owner);
                    return self.owners_answer(c, id);
                }
                jobs.cache.fallback.inc();
            }
            expected = jobs.live();
            if expected.is_empty() || remaining().is_zero() {
                return Err(owner_unknown());
            }
        }
        let record = envelope.into_record(jobs.topic.clone(), now_ms());

        // Registered before it is produced: no answer can beat us here.
        let mut waiting = jobs.register(id);
        if jobs.closed.load(Ordering::Acquire) {
            return Err(shutting_down());
        }
        let mut roster = jobs.roster_version.subscribe();
        let sent = self.produce(record, id, &jobs.topic, remaining()).await;
        drop(buffered);
        sent?;

        let mut tally = Tally::default();
        loop {
            if !jobs.awaiting_answers(&tally.answered) {
                break;
            }
            tokio::select! {
                answer = waiting.rx.recv() => {
                    let Some(c) = answer else {
                        return Err(shutting_down());
                    };
                    if tally.answered.contains(&c.processor) {
                        continue;
                    }
                    match c.verdict {
                        Some(Verdict::Owner) => {
                            if let Some(key) = poll_key {
                                jobs.remember(key, &c.processor);
                            }
                            self.metrics.job_call(&route.name, JobResult::Owner);
                            return self.owners_answer(c, id);
                        }
                        Some(Verdict::Denied) if is_list => {
                            self.metrics.job_call(&route.name, JobResult::Denied);
                            return Ok(self.replay(c, id));
                        }
                        Some(Verdict::Denied) => {
                            // A different server may still own this job.
                            tally.answered.insert(c.processor.clone());
                            tally.denied.get_or_insert(c);
                        }
                        Some(Verdict::NotMine) => {
                            tally.answered.insert(c.processor.clone());
                            tally.not_mine.get_or_insert(c);
                        }
                        Some(Verdict::List) if c.outcome == Outcome::Ok => {
                            tally.answered.insert(c.processor.clone());
                            if let Some((_,value))=c.headers.iter().find(|(k,_)|k==LIST_INCOMPLETE){
                                let missing=value.to_str().ok().and_then(|v|v.parse::<u32>().ok()).unwrap_or(1);
                                tally.unknown=tally.unknown.saturating_add(missing as usize);
                            }
                            tally.lists.push(c.body);
                        }
                        // A ResponseTooLarge fallback keeps the list verdict but has no JSON body.
                        Some(Verdict::List | Verdict::Unknown) | None => {
                            tally.answered.insert(c.processor.clone());
                            tally.unknown += 1;
                        }
                    }
                }
                _ = roster.changed() => {}
                _ = tokio::time::sleep(remaining()) => break,
            }
        }

        let silent = expected
            .iter()
            .filter(|who| !tally.answered.contains(&***who))
            .count();
        if is_list {
            return self.joined_list(jobs, route, tally, silent, id);
        }
        if let Some(c) = tally.denied {
            self.metrics.job_call(&route.name, JobResult::Denied);
            return Ok(self.replay(c, id));
        }
        match tally.not_mine {
            Some(not_found)
                if silent == 0 && tally.unknown == 0 && jobs.everyone_is_known(&tally.answered) =>
            {
                self.metrics.job_call(&route.name, JobResult::NotFound);
                Ok(self.replay(not_found, id))
            }
            _ => {
                tracing::debug!(%id, route = %route.name, silent, unknown = tally.unknown, "a job's owner is unknown");
                self.metrics.job_call(&route.name, JobResult::Unknown);
                Err(owner_unknown())
            }
        }
    }

    /// The owner's completion: its server's answer, or why there is none.
    fn owners_answer(&self, c: Completion, id: Uuid) -> Result<Response<Body>, Rejected> {
        match Rejection::from_outcome(c.outcome) {
            None => Ok(self.replay(c, id)),
            Some(reason) => Err(reject(reason, Self::upstream_failure(&c))),
        }
    }

    /// Every server's list in one array, each item byte for byte.
    fn joined_list(
        &self,
        jobs: &Jobs,
        route: &JobRoute,
        tally: Tally,
        silent: usize,
        id: Uuid,
    ) -> Result<Response<Body>, Rejected> {
        let missing = silent + tally.unknown;
        let missing = if missing == 0 && !jobs.everyone_is_known(&tally.answered) {
            1
        } else {
            missing
        };
        if tally.lists.is_empty() {
            return match tally.not_mine {
                // No server serves this list.
                Some(not_found) if missing == 0 => Ok(self.replay(not_found, id)),
                _ => {
                    self.metrics.job_call(&route.name, JobResult::Unknown);
                    Err(reject(
                        Rejection::OwnerUnknown,
                        ApiError::unavailable(
                            "servers_unavailable",
                            "no server could be asked for its jobs; retry shortly",
                        )
                        .with_retry_after(RETRY_AFTER_SECS),
                    ))
                }
            };
        }
        // Removing the array brackets saves more than each extra separator.
        let size = tally.lists.iter().map(Bytes::len).sum();
        let mut joined = BytesMut::with_capacity(size);
        joined.put_u8(b'[');
        for list in tally.lists {
            let mut json = serde_json::Deserializer::from_slice(&list);
            serde::Deserializer::deserialize_seq(&mut json, AppendJobs(&mut joined))
                .and_then(|()| json.end())
                .map_err(|_| {
                    reject(
                        Rejection::Internal,
                        ApiError::new(
                            StatusCode::BAD_GATEWAY,
                            "bad_list",
                            "a server's job list is not a JSON array",
                        ),
                    )
                })?;
        }
        joined.put_u8(b']');

        let mut response = Response::new(Body::new(joined.freeze()));
        response.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        if missing > 0 {
            response
                .headers_mut()
                .insert(LIST_INCOMPLETE, HeaderValue::from(missing));
            self.metrics.job_call(&route.name, JobResult::PartialList);
        } else {
            self.metrics.job_call(&route.name, JobResult::List);
        }
        Ok(response)
    }
}
