// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The `pup` stage: rewrites the prompt of image requests with the PUP prompt
//! upsampler (a VLM service: short prompt plus optional reference images in,
//! long caption out) before they reach the model server, and reports what it
//! did in the response.
//!
//! The client steers it with a `pup` object in the request body:
//!
//! * `pup.enabled` (default `true`): `false` forwards the prompt untouched.
//! * `pup.required` (default `false`): when PUP cannot be applied, `false`
//!   forwards the original prompt; `true` answers 503 if the upsampler is down
//!   and 422 if it can never apply to this request (prompt over
//!   `skip_above_words`, or the upsampler refused it).
//!
//! `pup.enabled: false` with `pup.required: true` contradicts itself and is a
//! 400 before anything is called. The `pup` key never reaches the upstream.
//!
//! A successful JSON response gets `original_prompt`, `upsampled_prompt` and
//! `pup: {applied, reason}` added at the top level.
//!
//! Readiness: stages naming the same `url` share one record of its calls.
//! After `breaker.failure_threshold` failed calls in a row the circuit opens
//! and PUP is skipped at once for `breaker.cooldown`, so a dead upsampler
//! does not slow fallback traffic. A 429 means the upsampler is up but full:
//! that request falls back, but the circuit stays closed. The `pup_status`
//! handler reports the state: `unknown` (no call yet), `ready`, `degraded`
//! (slow, busy, or failing below the threshold) or `unavailable` (circuit open).
//!
//! Job phases (`async_jobs: true`): a request that needs the upsampler is
//! answered 202 at once with an engine job id, and PUP plus the upstream
//! submit run in the background. `GET /v1/jobs/{id}` reports the `phase`:
//! `pup_waiting` (all `max_concurrent` slots busy), `pup_running`,
//! `pup_validating` (caption checked, upstream submit in flight), then
//! `image_queued`, from which the upstream's own job record is served under
//! the engine id. With `pup.required`, a PUP failure fails the job. When
//! `max_concurrent + max_waiting` jobs are already before the upstream, a new
//! one is handled like a busy upsampler, synchronously.
//!
//! An engine job id is only known to this process, for `job_ttl`, and only to
//! a client sending the same `Authorization` as the submit. Once the upstream
//! has the job, every call on the engine id (record, output, cancel, delete)
//! goes to the upstream job; before that only the record can be read and the
//! rest is a 409, so a job cannot be cancelled while it is in PUP.

use std::collections::HashMap;
use std::hash::{BuildHasher, RandomState};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use bytes::Bytes;
use http::{HeaderMap, HeaderValue, Method, Request, Response, StatusCode, Uri, header};
use http_body_util::{BodyExt, Limited};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::Semaphore;

use crate::body::{Body, full};
use crate::config::{BreakerConfig, Dur, OnError, PoolConfig, parse_http_url};
use crate::error::ApiError;
use crate::http::client::{ClientCache, HyperClient};
use crate::json_pointer::Pointer;
use crate::llm::breaker::Breaker;
use crate::plugin::{
    Action, BodyNeed, BuildCtx, Phases, RequestCtx, ResponseBodyMode, ResponseCtx, Stage,
    StageError, parse_with,
};

const PUP_HEADER: &str = "x-policy-pup";
const MAX_UPSAMPLER_REPLY: usize = 1 << 20;
/// A response larger than this is passed through unchanged rather than buffered.
const MAX_REWRITTEN_RESPONSE: usize = 1 << 20;
const JOBS_PREFIX: &str = "/v1/jobs/";
/// Budget for the background submit to the upstream, which only enqueues.
const SUBMIT_TIMEOUT: Duration = Duration::from_secs(30);

const REASON_DISABLED: &str = "pup disabled by request";
const REASON_UNAVAILABLE: &str = "pup service unavailable";
const REASON_BUSY: &str = "pup service busy";
const REASON_REJECTED: &str = "pup service rejected the request";
const REASON_NO_PROMPT: &str = "no prompt to upsample";
const REASON_IMAGES: &str = "reference image format not supported by pup";
const REASON_DETAILED: &str = "prompt already detailed";
const REASON_TOO_LONG: &str = "prompt too long for pup";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Settings {
    /// Full URL of the upsampler endpoint, e.g. `http://host:8100/v1/flux3/upsample`.
    url: Option<String>,
    /// JSON pointer of the prompt in the request body.
    field: String,
    /// JSON pointer of the reference images (a list) in the request body.
    images_field: String,
    /// Whole call, connect to last byte. The upsampler queues requests for up
    /// to 60 s before it answers 503, so a shorter budget gives up first.
    timeout: Dur,
    connect_timeout: Dur,
    /// Report the outcome in an `x-policy-pup` response header.
    expose_header: bool,
    /// Largest request body this stage will buffer; the server-wide ceiling if unset.
    max_body_bytes: Option<crate::config::Size>,
    /// Prompts with more words than this skip the upsampler: it rewrites every
    /// prompt to a caption of a few hundred words, so a longer one loses detail.
    skip_above_words: Option<usize>,
    breaker: BreakerConfig,
    /// A successful call slower than this marks the upsampler degraded.
    degraded_after: Dur,
    /// Answer 202 at once and run PUP and the upstream submit in the background.
    async_jobs: bool,
    /// Base URL of the model server, for the background submit.
    upstream: Option<String>,
    /// Background PUP calls in flight; the rest wait in `pup_waiting`.
    max_concurrent: usize,
    /// Jobs allowed in `pup_waiting`. Each holds its whole request body.
    max_waiting: usize,
    job_ttl: Dur,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            url: None,
            field: "/prompt".into(),
            images_field: "/images".into(),
            timeout: Dur(Duration::from_secs(30)),
            connect_timeout: Dur(Duration::from_secs(2)),
            expose_header: true,
            max_body_bytes: None,
            skip_above_words: None,
            breaker: BreakerConfig::default(),
            degraded_after: Dur(Duration::from_secs(5)),
            async_jobs: false,
            upstream: None,
            max_concurrent: 4,
            max_waiting: 32,
            job_ttl: Dur(Duration::from_secs(3600)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Readiness {
    Unknown = 0,
    Ready = 1,
    Degraded = 2,
    Unavailable = 3,
}

impl Readiness {
    pub fn as_str(self) -> &'static str {
        match self {
            Readiness::Unknown => "unknown",
            Readiness::Ready => "ready",
            Readiness::Degraded => "degraded",
            Readiness::Unavailable => "unavailable",
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Readiness::Ready,
            2 => Readiness::Degraded,
            _ => Readiness::Unknown,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    PupWaiting,
    PupRunning,
    PupValidating,
    ImageQueued,
}

impl Phase {
    fn as_str(self) -> &'static str {
        match self {
            Phase::PupWaiting => "pup_waiting",
            Phase::PupRunning => "pup_running",
            Phase::PupValidating => "pup_validating",
            Phase::ImageQueued => "image_queued",
        }
    }
}

/// A background job. Until the upstream accepts it the engine serves its record.
struct Job {
    born: Instant,
    created_at: u64,
    phase: Phase,
    outcome: Outcome,
    upstream_id: Option<String>,
    error: Option<Value>,
    /// The submit's `Authorization`, keyed; the engine does not check keys itself.
    auth: Option<u64>,
}

impl Job {
    /// Waiting for or inside PUP, or submitting to the upstream.
    fn before_upstream(&self) -> bool {
        self.error.is_none() && self.upstream_id.is_none()
    }

    fn record(&self, id: &str) -> Value {
        let mut v = json!({
            "id": id,
            "status": if self.error.is_some() { "failed" } else { "queued" },
            "phase": self.phase.as_str(),
            "created_at": self.created_at,
            "original_prompt": self.outcome.original,
            "upsampled_prompt": self.outcome.upsampled,
            "pup": {"applied": self.outcome.applied, "reason": self.outcome.reason},
        });
        if let Some(e) = &self.error {
            v["error"] = e.clone();
        }
        v
    }
}

/// One upsampler as seen by every stage that names its URL.
struct Upsampler {
    /// The settings it was built with; a reload that changes them starts afresh.
    key: (u32, Duration, usize),
    breaker: Breaker,
    last: AtomicU8,
    last_ms: AtomicU64,
    answered: AtomicU64,
    failed: AtomicU64,
    busy: AtomicU64,
    skipped_open: AtomicU64,
    skipped_queue_full: AtomicU64,
    slots: Semaphore,
    jobs: Mutex<HashMap<String, Job>>,
}

impl Upsampler {
    fn readiness(&self) -> Readiness {
        if self.breaker.is_open() {
            Readiness::Unavailable
        } else {
            Readiness::from_u8(self.last.load(Ordering::Relaxed))
        }
    }

    /// Any reply counts as up, a refusal or a 429 included; only `Unavailable`
    /// trips the breaker.
    fn record(
        &self,
        result: &Result<String, Failure>,
        elapsed: Duration,
        degraded_after: Duration,
    ) {
        self.last_ms
            .store(elapsed.as_millis() as u64, Ordering::Relaxed);
        let state = if matches!(result, Err(Failure::Unavailable)) {
            self.failed.fetch_add(1, Ordering::Relaxed);
            self.breaker.record_failure();
            Readiness::Degraded
        } else if matches!(result, Err(Failure::Busy)) {
            self.busy.fetch_add(1, Ordering::Relaxed);
            self.breaker.record_success();
            Readiness::Degraded
        } else {
            self.answered.fetch_add(1, Ordering::Relaxed);
            self.breaker.record_success();
            if elapsed > degraded_after {
                Readiness::Degraded
            } else {
                Readiness::Ready
            }
        };
        self.last.store(state as u8, Ordering::Relaxed);
    }
}

fn registry() -> &'static Mutex<HashMap<String, Arc<Upsampler>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<String, Arc<Upsampler>>>> = OnceLock::new();
    REGISTRY.get_or_init(Default::default)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn shared_upsampler(url: &str, breaker: &BreakerConfig, max_concurrent: usize) -> Arc<Upsampler> {
    let key = (
        breaker.failure_threshold,
        breaker.cooldown.0,
        max_concurrent,
    );
    let mut map = lock(registry());
    if let Some(u) = map.get(url)
        && u.key == key
    {
        return u.clone();
    }
    let u = Arc::new(Upsampler {
        key,
        breaker: Breaker::new(breaker),
        last: AtomicU8::new(Readiness::Unknown as u8),
        last_ms: AtomicU64::new(0),
        answered: AtomicU64::new(0),
        failed: AtomicU64::new(0),
        busy: AtomicU64::new(0),
        skipped_open: AtomicU64::new(0),
        skipped_queue_full: AtomicU64::new(0),
        slots: Semaphore::new(max_concurrent),
        jobs: Mutex::new(HashMap::new()),
    });
    map.insert(url.to_string(), u.clone());
    u
}

/// The readiness report for the upsampler at `url`, as `pup_status` serves it.
pub fn status(url: &str) -> Value {
    let Some(u) = lock(registry()).get(url).cloned() else {
        return json!({"state": Readiness::Unknown.as_str()});
    };
    let answered = u.answered.load(Ordering::Relaxed);
    let failed = u.failed.load(Ordering::Relaxed);
    let busy = u.busy.load(Ordering::Relaxed);
    let in_pup = lock(&u.jobs)
        .values()
        .filter(|j| j.before_upstream())
        .count();
    json!({
        "state": u.readiness().as_str(),
        "breaker_open": u.breaker.is_open(),
        "last_call_ms": (answered + failed + busy > 0).then(|| u.last_ms.load(Ordering::Relaxed)),
        "calls": {
            "answered": answered,
            "failed": failed,
            "busy": busy,
            "skipped_breaker_open": u.skipped_open.load(Ordering::Relaxed),
            "skipped_queue_full": u.skipped_queue_full.load(Ordering::Relaxed),
        },
        "jobs_before_upstream": in_pup,
    })
}

/// The client's `Authorization`, hashed with a per-process key so the job
/// store does not hold the key itself.
fn auth_key(headers: &HeaderMap) -> Option<u64> {
    static HASHER: OnceLock<RandomState> = OnceLock::new();
    let value = headers.get(header::AUTHORIZATION)?;
    Some(
        HASHER
            .get_or_init(RandomState::new)
            .hash_one(value.as_bytes()),
    )
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn json_reply(status: StatusCode, value: &Value) -> Response<Body> {
    let mut resp = Response::new(full(serde_json::to_vec(value).unwrap_or_default()));
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    resp
}

/// What the request phase decided, handed to the response phase.
#[derive(Debug, Clone)]
struct Outcome {
    original: Option<String>,
    upsampled: Option<String>,
    applied: bool,
    reason: Option<&'static str>,
}

impl Outcome {
    fn not_applied(original: Option<String>, reason: &'static str) -> Self {
        Self {
            original,
            upsampled: None,
            applied: false,
            reason: Some(reason),
        }
    }
}

/// Response body being collected so the report can be added to it.
#[derive(Clone)]
struct Collecting(Vec<u8>);

/// The engine id of a background job whose upstream record is being served.
#[derive(Clone)]
struct JobView(String);

#[derive(Debug, PartialEq, Eq)]
struct Options {
    enabled: bool,
    required: bool,
}

/// Reads the client's `pup` value. Every error is a 400; a contradiction has
/// its own code so a client can tell it from a malformed value.
fn parse_options(value: Option<&Value>) -> Result<Options, ApiError> {
    let (enabled, required) = match value {
        None => (true, false),
        Some(Value::Bool(b)) => (*b, false),
        Some(Value::Object(map)) => {
            if let Some(k) = map.keys().find(|k| *k != "enabled" && *k != "required") {
                return Err(ApiError::bad_request(format!("unknown field pup.{k}")));
            }
            let flag = |name: &str, default: bool| match map.get(name) {
                None => Ok(default),
                Some(Value::Bool(b)) => Ok(*b),
                Some(_) => Err(ApiError::bad_request(format!(
                    "pup.{name} must be a boolean"
                ))),
            };
            (flag("enabled", true)?, flag("required", false)?)
        }
        Some(_) => {
            return Err(ApiError::bad_request("pup must be a boolean or an object"));
        }
    };
    if !enabled && required {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "pup_conflicting_options",
            "pup.required cannot be true when pup.enabled is false",
        ));
    }
    Ok(Options { enabled, required })
}

/// The reference images as data URLs, which is what the upsampler takes.
/// `Err` when one is in a shape this stage cannot hand over.
fn reference_images(root: &Value, pointer: &str) -> Result<Vec<String>, ()> {
    let items = match root.pointer(pointer) {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(items)) => items,
        Some(_) => return Err(()),
    };
    items
        .iter()
        .map(|item| match item {
            Value::String(s) => Ok(s.clone()),
            Value::Object(o) => {
                if let Some(Value::String(url)) = o.get("url")
                    && url.starts_with("data:")
                {
                    return Ok(url.clone());
                }
                match o.get("b64").or_else(|| o.get("b64_json")) {
                    Some(Value::String(b64)) => Ok(format!("data:image/png;base64,{b64}")),
                    _ => Err(()),
                }
            }
            _ => Err(()),
        })
        .collect()
}

/// Why PUP was not applied to a request that asked for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Failure {
    /// Down or slow: a retry may work.
    Unavailable,
    /// Up but full (a 429, or this engine's job queue is full): a retry may work.
    Busy,
    /// The upsampler refused the request.
    Rejected,
    /// Over the upsampler's context window.
    TooLong,
    /// Over `skip_above_words`; the upsampler is not called.
    Detailed,
    /// A reference image this stage cannot hand over.
    Images,
}

impl Failure {
    fn reason(self) -> &'static str {
        match self {
            Failure::Unavailable => REASON_UNAVAILABLE,
            Failure::Busy => REASON_BUSY,
            Failure::Rejected => REASON_REJECTED,
            Failure::TooLong => REASON_TOO_LONG,
            Failure::Detailed => REASON_DETAILED,
            Failure::Images => REASON_IMAGES,
        }
    }

    fn header(self) -> &'static str {
        match self {
            Failure::Unavailable | Failure::Busy => "unavailable",
            Failure::Detailed => "skipped",
            Failure::Rejected | Failure::TooLong | Failure::Images => "rejected",
        }
    }

    /// The error for a request with `pup.required`.
    fn refusal(self) -> ApiError {
        let reason = self.reason();
        if matches!(self, Failure::Unavailable | Failure::Busy) {
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "pup_unavailable",
                format!("pup.required is true and the prompt upsampler failed: {reason}"),
            )
            .with_retry_after(1)
        } else {
            ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "pup_not_applicable",
                format!("pup.required is true but pup cannot be applied: {reason}"),
            )
        }
    }
}

/// Adds the report to a JSON object response. `None` leaves the response alone.
fn annotate_response(body: &[u8], outcome: &Outcome, job: Option<&JobView>) -> Option<Vec<u8>> {
    let mut root: Value = serde_json::from_slice(body).ok()?;
    let obj = root.as_object_mut()?;
    if let Some(JobView(id)) = job {
        obj.insert("id".into(), json!(id));
        obj.insert("phase".into(), json!(Phase::ImageQueued.as_str()));
    }
    obj.insert("original_prompt".into(), json!(outcome.original));
    obj.insert("upsampled_prompt".into(), json!(outcome.upsampled));
    obj.insert(
        "pup".into(),
        json!({"applied": outcome.applied, "reason": outcome.reason}),
    );
    serde_json::to_vec(&root).ok()
}

/// What a PUP call needs; shared with background jobs.
struct Core {
    uri: Uri,
    timeout: Duration,
    degraded_after: Duration,
    client: HyperClient,
    health: Arc<Upsampler>,
}

pub struct PupStage {
    core: Arc<Core>,
    field: String,
    images_field: String,
    expose_header: bool,
    max_body_bytes: Option<usize>,
    skip_above_words: Option<usize>,
    jobs: Option<JobSettings>,
}

struct JobSettings {
    /// Upstream base URL, without a trailing slash.
    upstream: String,
    ttl: Duration,
    /// Jobs allowed before the upstream at once: running plus waiting.
    capacity: usize,
}

impl PupStage {
    pub fn build(_ctx: &BuildCtx<'_>, with: &Value) -> anyhow::Result<Self> {
        let settings: Settings = parse_with(with)?;
        let url = settings
            .url
            .ok_or_else(|| anyhow::anyhow!("`url` is required"))?;
        let uri = parse_http_url(&url).map_err(anyhow::Error::msg)?;
        Pointer::parse(&settings.field)?;
        Pointer::parse(&settings.images_field)?;
        if settings.max_concurrent == 0 {
            anyhow::bail!("`max_concurrent` must be at least 1");
        }
        let jobs = if settings.async_jobs {
            let upstream = settings
                .upstream
                .ok_or_else(|| anyhow::anyhow!("`upstream` is required with `async_jobs`"))?;
            parse_http_url(&upstream).map_err(anyhow::Error::msg)?;
            Some(JobSettings {
                upstream: upstream.trim_end_matches('/').to_string(),
                ttl: settings.job_ttl.0,
                capacity: settings.max_concurrent + settings.max_waiting,
            })
        } else {
            None
        };
        let client =
            ClientCache::default().get(settings.connect_timeout.0, false, &PoolConfig::default());
        Ok(Self {
            core: Arc::new(Core {
                uri,
                timeout: settings.timeout.0,
                degraded_after: settings.degraded_after.0,
                client,
                health: shared_upsampler(&url, &settings.breaker, settings.max_concurrent),
            }),
            field: settings.field,
            images_field: settings.images_field,
            expose_header: settings.expose_header,
            max_body_bytes: settings.max_body_bytes.map(crate::config::Size::as_usize),
            skip_above_words: settings.skip_above_words,
            jobs,
        })
    }

    fn finish(
        &self,
        req: &mut RequestCtx,
        header: &'static str,
        outcome: Outcome,
    ) -> Result<Action, StageError> {
        req.log("pup.result", header);
        if let Some(r) = outcome.reason {
            req.log("pup.reason", r);
        }
        if self.expose_header {
            req.response_headers
                .insert(PUP_HEADER, HeaderValue::from_static(header));
        }
        req.ext.insert(outcome);
        Ok(Action::Continue)
    }
}

impl Core {
    /// One PUP call, counted for readiness. `on_reply` runs once the upsampler
    /// has answered, before the caption is checked.
    async fn upsample(
        &self,
        prompt: &str,
        images: &[String],
        on_reply: impl FnOnce(),
    ) -> Result<String, Failure> {
        if !self.health.breaker.allow() {
            self.health.skipped_open.fetch_add(1, Ordering::Relaxed);
            return Err(Failure::Unavailable);
        }
        let started = Instant::now();
        let result = self.call(prompt, images).await;
        on_reply();
        let result = result.and_then(|caption| match caption.trim() {
            "" => Err(Failure::Unavailable),
            c => Ok(c.to_string()),
        });
        self.health
            .record(&result, started.elapsed(), self.degraded_after);
        result
    }

    async fn call(&self, prompt: &str, images: &[String]) -> Result<String, Failure> {
        let mut payload = json!({ "prompt": prompt });
        if !images.is_empty() {
            payload["images"] = json!(images);
        }
        let body = serde_json::to_vec(&payload).map_err(|_| Failure::Unavailable)?;
        let req = Request::builder()
            .method(Method::POST)
            .uri(self.uri.clone())
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::ACCEPT, "application/json")
            .body(full(body))
            .map_err(|_| Failure::Unavailable)?;

        let call = async {
            let resp = self
                .client
                .request(req)
                .await
                .map_err(|_| Failure::Unavailable)?;
            let status = resp.status();
            let bytes = Limited::new(resp.into_body(), MAX_UPSAMPLER_REPLY)
                .collect()
                .await
                .map_err(|_| Failure::Unavailable)?
                .to_bytes();
            if status == StatusCode::TOO_MANY_REQUESTS {
                return Err(Failure::Busy);
            }
            if status.is_server_error() {
                return Err(Failure::Unavailable);
            }
            if !status.is_success() {
                let over_context =
                    std::str::from_utf8(&bytes).is_ok_and(|b| b.contains("context_length"));
                return Err(if over_context {
                    Failure::TooLong
                } else {
                    Failure::Rejected
                });
            }
            let reply: Value = serde_json::from_slice(&bytes).map_err(|_| Failure::Unavailable)?;
            reply
                .get("caption")
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or(Failure::Unavailable)
        };
        tokio::time::timeout(self.timeout, call)
            .await
            .unwrap_or(Err(Failure::Unavailable))
    }

    fn set_phase(&self, id: &str, phase: Phase) {
        if let Some(job) = lock(&self.health.jobs).get_mut(id) {
            job.phase = phase;
        }
    }

    /// The background half of an async job: PUP, then the upstream submit.
    async fn run_job(self: Arc<Self>, work: JobWork) {
        let JobWork {
            id,
            required,
            field,
            mut root,
            prompt,
            images,
            target,
            headers,
        } = work;
        let result = {
            let _slot = self.health.slots.acquire().await;
            self.set_phase(&id, Phase::PupRunning);
            self.upsample(&prompt, &images, || {
                self.set_phase(&id, Phase::PupValidating)
            })
            .await
        };
        let outcome = match result {
            Ok(caption) => {
                if let Some(slot) = root.pointer_mut(&field) {
                    *slot = Value::String(caption.clone());
                }
                Outcome {
                    original: Some(prompt),
                    upsampled: Some(caption),
                    applied: true,
                    reason: None,
                }
            }
            Err(failure) if required => {
                let e = failure.refusal();
                if let Some(job) = lock(&self.health.jobs).get_mut(&id) {
                    job.error = Some(json!({"code": e.code, "message": e.message}));
                }
                return;
            }
            Err(failure) => Outcome::not_applied(Some(prompt), failure.reason()),
        };
        if let Some(job) = lock(&self.health.jobs).get_mut(&id) {
            job.outcome = outcome;
            job.phase = Phase::PupValidating;
        }

        let submitted = self.submit(&target, headers, &root).await;
        let mut jobs = lock(&self.health.jobs);
        let Some(job) = jobs.get_mut(&id) else {
            return;
        };
        match submitted {
            Ok(upstream_id) => {
                job.upstream_id = Some(upstream_id);
                job.phase = Phase::ImageQueued;
            }
            Err(error) => job.error = Some(error),
        }
    }

    /// Posts the job to the upstream; `Ok` is the upstream job id.
    async fn submit(
        &self,
        target: &str,
        headers: HeaderMap,
        root: &Value,
    ) -> Result<String, Value> {
        let unavailable = |detail: String| json!({"code": "upstream_unavailable", "message": format!("model server submit failed: {detail}")});
        let mut builder = Request::builder()
            .method(Method::POST)
            .uri(target)
            .header(header::CONTENT_TYPE, "application/json");
        for (name, value) in &headers {
            builder = builder.header(name, value);
        }
        let req = builder
            .body(full(serde_json::to_vec(root).unwrap_or_default()))
            .map_err(|e| unavailable(e.to_string()))?;
        let call = async {
            let resp = self.client.request(req).await.map_err(|e| e.to_string())?;
            let status = resp.status();
            let bytes = Limited::new(resp.into_body(), MAX_UPSAMPLER_REPLY)
                .collect()
                .await
                .map_err(|e| e.to_string())?
                .to_bytes();
            Ok::<_, String>((status, bytes))
        };
        let (status, bytes) = tokio::time::timeout(SUBMIT_TIMEOUT, call)
            .await
            .unwrap_or_else(|_| Err("timed out".into()))
            .map_err(unavailable)?;
        let reply: Option<Value> = serde_json::from_slice(&bytes).ok();
        if status.is_success() {
            return reply
                .as_ref()
                .and_then(|v| v.get("id")?.as_str())
                .map(str::to_string)
                .ok_or_else(|| {
                    json!({"code": "upstream_error", "message": "the model server reply has no job id"})
                });
        }
        let message = reply
            .as_ref()
            .and_then(|v| {
                v.pointer("/error/message")
                    .or_else(|| v.get("detail"))
                    .or_else(|| v.get("error"))
            })
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| String::from_utf8_lossy(&bytes).chars().take(300).collect());
        Err(json!({"code": "upstream_error", "status": status.as_u16(), "message": message}))
    }
}

/// Everything the background half of a job needs from the request.
struct JobWork {
    id: String,
    required: bool,
    field: String,
    root: Value,
    prompt: String,
    images: Vec<String>,
    target: String,
    headers: HeaderMap,
}

#[async_trait]
impl Stage for PupStage {
    fn phases(&self) -> Phases {
        Phases::BOTH
    }

    // A failing upsampler is handled inside the stage, by `pup.required`.
    fn default_on_error(&self) -> OnError {
        OnError::Continue
    }

    fn request_body(&self, req: &RequestCtx) -> BodyNeed {
        if req.maybe_json() && !req.headers.contains_key(header::CONTENT_ENCODING) {
            BodyNeed::Buffered {
                max_bytes: self.max_body_bytes,
            }
        } else {
            BodyNeed::None
        }
    }

    fn response_body(&self, resp: &ResponseCtx) -> ResponseBodyMode {
        if resp.ext.get::<Collecting>().is_some() {
            ResponseBodyMode::Chunks {
                preserves_length: false,
            }
        } else {
            ResponseBodyMode::Ignore
        }
    }

    async fn on_request(&self, req: &mut RequestCtx) -> Result<Action, StageError> {
        if req.uri.path().starts_with(JOBS_PREFIX) {
            return Ok(match &self.jobs {
                Some(_) => self.lookup_job(req),
                None => Action::Continue,
            });
        }
        let Some(bytes) = req.body().cloned() else {
            return Ok(Action::Continue);
        };
        let Ok(mut root) = serde_json::from_slice::<Value>(&bytes) else {
            return Ok(Action::Continue);
        };
        let Some(obj) = root.as_object_mut() else {
            return Ok(Action::Continue);
        };

        let options = match parse_options(obj.get("pup")) {
            Ok(o) => o,
            Err(error) => return Ok(Action::Deny(error)),
        };
        let had_pup = obj.remove("pup").is_some();

        let original = match root.pointer(&self.field) {
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
            _ => None,
        };
        let (header, outcome) = if !options.enabled {
            ("disabled", Outcome::not_applied(original, REASON_DISABLED))
        } else if original.is_none() {
            ("skipped", Outcome::not_applied(original, REASON_NO_PROMPT))
        } else {
            let prompt = original.as_deref().unwrap_or_default();
            if self
                .skip_above_words
                .is_some_and(|max| prompt.split_whitespace().count() > max)
            {
                return self.refuse_or_forward(
                    req,
                    &options,
                    Failure::Detailed,
                    &mut root,
                    original,
                );
            }
            let images = match reference_images(&root, &self.images_field) {
                Ok(images) => images,
                Err(()) => {
                    return self.refuse_or_forward(
                        req,
                        &options,
                        Failure::Images,
                        &mut root,
                        original,
                    );
                }
            };
            // An open circuit fails at once, so the answer stays synchronous.
            if let Some(jobs) = &self.jobs
                && !self.core.health.breaker.is_open()
            {
                let prompt = prompt.to_string();
                return match self.start_job(req, jobs, &options, root, prompt, images) {
                    Ok(action) => Ok(action),
                    Err(mut root) => {
                        self.core
                            .health
                            .skipped_queue_full
                            .fetch_add(1, Ordering::Relaxed);
                        self.refuse_or_forward(req, &options, Failure::Busy, &mut root, original)
                    }
                };
            }
            let started = Instant::now();
            let result = self.core.upsample(prompt, &images, || {}).await;
            req.log("pup.ms", started.elapsed().as_secs_f64() * 1e3);
            match result {
                Ok(caption) => {
                    if let Some(slot) = root.pointer_mut(&self.field) {
                        *slot = Value::String(caption.clone());
                    }
                    req.set_body(Bytes::from(serde_json::to_vec(&root).unwrap_or_default()));
                    return self.finish(
                        req,
                        "applied",
                        Outcome {
                            original,
                            upsampled: Some(caption),
                            applied: true,
                            reason: None,
                        },
                    );
                }
                Err(failure) => {
                    return self.refuse_or_forward(req, &options, failure, &mut root, original);
                }
            }
        };
        if had_pup {
            req.set_body(Bytes::from(serde_json::to_vec(&root).unwrap_or_default()));
        }
        self.finish(req, header, outcome)
    }

    async fn on_response(&self, resp: &mut ResponseCtx) -> Result<(), StageError> {
        let json = matches!(resp.media_type().as_deref(),
            Some(m) if m == "application/json" || m.ends_with("+json"));
        if json && resp.status.is_success() && resp.request.ext.get::<Outcome>().is_some() {
            resp.ext.insert(Collecting(Vec::new()));
        }
        Ok(())
    }

    fn on_chunk(&self, resp: &mut ResponseCtx, chunk: Bytes) -> Result<Bytes, StageError> {
        let Some(Collecting(buf)) = resp.ext.get_mut::<Collecting>() else {
            return Ok(chunk);
        };
        if buf.len() + chunk.len() > MAX_REWRITTEN_RESPONSE {
            let mut all = std::mem::take(buf);
            all.extend_from_slice(&chunk);
            resp.ext.remove::<Collecting>();
            return Ok(Bytes::from(all));
        }
        buf.extend_from_slice(&chunk);
        Ok(Bytes::new())
    }

    fn on_end(&self, resp: &mut ResponseCtx) -> Result<Option<Bytes>, StageError> {
        let Some(Collecting(buf)) = resp.ext.remove::<Collecting>() else {
            return Ok(None);
        };
        let outcome = resp.request.ext.get::<Outcome>();
        let job = resp.request.ext.get::<JobView>();
        let rewritten = outcome.and_then(|o| annotate_response(&buf, o, job));
        Ok(Some(Bytes::from(rewritten.unwrap_or(buf))))
    }
}

impl PupStage {
    /// PUP was not applied: `pup.required` decides between an error and the original prompt.
    fn refuse_or_forward(
        &self,
        req: &mut RequestCtx,
        options: &Options,
        failure: Failure,
        root: &mut Value,
        original: Option<String>,
    ) -> Result<Action, StageError> {
        let reason = failure.reason();
        if options.required {
            req.log("pup.result", "failed");
            req.log("pup.reason", reason);
            return Ok(Action::Deny(failure.refusal()));
        }
        req.set_body(Bytes::from(serde_json::to_vec(root).unwrap_or_default()));
        self.finish(
            req,
            failure.header(),
            Outcome::not_applied(original, reason),
        )
    }

    /// Registers a background job and answers 202 with its record. `Err`
    /// hands the body back when the queue is full.
    fn start_job(
        &self,
        req: &mut RequestCtx,
        jobs: &JobSettings,
        options: &Options,
        root: Value,
        prompt: String,
        images: Vec<String>,
    ) -> Result<Action, Value> {
        let id = uuid::Uuid::new_v4().to_string();
        let auth = auth_key(&req.headers);
        let job = Job {
            born: Instant::now(),
            created_at: unix_now(),
            phase: Phase::PupWaiting,
            outcome: Outcome {
                original: Some(prompt.clone()),
                upsampled: None,
                applied: false,
                reason: None,
            },
            upstream_id: None,
            error: None,
            auth,
        };
        let record = job.record(&id);
        {
            let mut map = lock(&self.core.health.jobs);
            map.retain(|_, j| j.born.elapsed() < jobs.ttl);
            if map.values().filter(|j| j.before_upstream()).count() >= jobs.capacity {
                return Err(root);
            }
            map.insert(id.clone(), job);
        }
        let mut headers = HeaderMap::new();
        if let Some(auth) = req.headers.get(header::AUTHORIZATION) {
            headers.insert(header::AUTHORIZATION, auth.clone());
        }
        if let Ok(v) = HeaderValue::from_str(&req.id) {
            headers.insert("x-request-id", v);
        }
        let path = req.uri.path_and_query().map_or("/", |p| p.as_str());
        let work = JobWork {
            id: id.clone(),
            required: options.required,
            field: self.field.clone(),
            root,
            prompt,
            images,
            target: format!("{}{path}", jobs.upstream),
            headers,
        };
        tokio::spawn(self.core.clone().run_job(work));

        req.log("pup.result", "pending");
        req.log("pup.job", id);
        if self.expose_header {
            req.response_headers
                .insert(PUP_HEADER, HeaderValue::from_static("pending"));
        }
        Ok(Action::Respond(json_reply(StatusCode::ACCEPTED, &record)))
    }

    /// Maps `/v1/jobs/{id}/...` of a background job to the upstream job, and
    /// serves its record until there is one; other ids, and a client with
    /// another `Authorization`, pass through untouched.
    fn lookup_job(&self, req: &mut RequestCtx) -> Action {
        let path = req.uri.path().to_string();
        let Some(rest) = path.strip_prefix(JOBS_PREFIX) else {
            return Action::Continue;
        };
        let (id, tail) = rest
            .split_once('/')
            .map_or((rest, None), |(i, t)| (i, Some(t)));
        let jobs = lock(&self.core.health.jobs);
        let Some(job) = jobs.get(id).filter(|j| j.auth == auth_key(&req.headers)) else {
            return Action::Continue;
        };
        let record_read = req.method == Method::GET && tail.is_none();
        let Some(upstream_id) = &job.upstream_id else {
            if !record_read {
                return Action::Deny(ApiError::new(
                    StatusCode::CONFLICT,
                    "job_not_ready",
                    format!("job {id} is not at the model server yet"),
                ));
            }
            return Action::Respond(json_reply(StatusCode::OK, &job.record(id)));
        };
        let mut target = format!("{JOBS_PREFIX}{upstream_id}");
        if let Some(t) = tail {
            target.push('/');
            target.push_str(t);
        }
        if let Some(q) = req.uri.query() {
            target.push('?');
            target.push_str(q);
        }
        let outcome = job.outcome.clone();
        drop(jobs);
        if let Ok(uri) = target.parse() {
            req.uri = uri;
        }
        if record_read {
            req.ext.insert(outcome);
            req.ext.insert(JobView(id.to_string()));
        }
        Action::Continue
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(v: Value) -> Result<Options, ApiError> {
        parse_options(Some(&v))
    }

    #[test]
    fn absent_pup_means_enabled_and_not_required() {
        assert_eq!(
            parse_options(None).unwrap(),
            Options {
                enabled: true,
                required: false
            }
        );
    }

    #[test]
    fn object_fields_default_independently() {
        assert_eq!(
            opts(json!({"required": true})).unwrap(),
            Options {
                enabled: true,
                required: true
            }
        );
        assert_eq!(
            opts(json!({"enabled": false})).unwrap(),
            Options {
                enabled: false,
                required: false
            }
        );
    }

    #[test]
    fn a_bare_boolean_sets_enabled() {
        assert!(!opts(json!(false)).unwrap().enabled);
        assert!(opts(json!(true)).unwrap().enabled);
    }

    #[test]
    fn disabled_and_required_contradict() {
        let e = opts(json!({"enabled": false, "required": true})).unwrap_err();
        assert_eq!(e.status, StatusCode::BAD_REQUEST);
        assert_eq!(e.code, "pup_conflicting_options");
        assert_eq!(
            e.message,
            "pup.required cannot be true when pup.enabled is false"
        );
    }

    #[test]
    fn malformed_pup_is_rejected() {
        assert!(opts(json!("yes")).is_err());
        assert!(opts(json!(1)).is_err());
        assert!(opts(json!(null)).is_err());
        assert!(opts(json!({"enabled": "no"})).is_err());
        assert!(opts(json!({"required": 1})).is_err());
        let e = opts(json!({"provider": "x"})).unwrap_err();
        assert_eq!(e.code, "invalid_request");
        assert_eq!(e.message, "unknown field pup.provider");
    }

    #[test]
    fn images_become_data_urls() {
        let root = json!({"images": [
            "data:image/png;base64,AAA",
            {"url": "data:image/jpeg;base64,BBB"},
            {"b64": "CCC"},
        ]});
        assert_eq!(
            reference_images(&root, "/images").unwrap(),
            vec![
                "data:image/png;base64,AAA",
                "data:image/jpeg;base64,BBB",
                "data:image/png;base64,CCC"
            ]
        );
        assert!(reference_images(&json!({}), "/images").unwrap().is_empty());
        assert!(
            reference_images(&json!({"images": null}), "/images")
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn unsupported_image_shapes_fail() {
        assert!(reference_images(&json!({"images": "x"}), "/images").is_err());
        assert!(reference_images(&json!({"images": [1]}), "/images").is_err());
        assert!(
            reference_images(&json!({"images": [{"url": "http://x/y.png"}]}), "/images").is_err()
        );
    }

    #[test]
    fn response_gets_both_prompts_and_the_report() {
        let outcome = Outcome {
            original: Some("a cat".into()),
            upsampled: Some("A long caption".into()),
            applied: true,
            reason: None,
        };
        let out = annotate_response(br#"{"id":"j1","status":"queued"}"#, &outcome, None).unwrap();
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["id"], "j1");
        assert_eq!(v["original_prompt"], "a cat");
        assert_eq!(v["upsampled_prompt"], "A long caption");
        assert_eq!(v["pup"], json!({"applied": true, "reason": null}));
    }

    #[test]
    fn a_fallback_reports_null_upsampled_prompt_and_the_reason() {
        let outcome = Outcome {
            original: Some("a cat".into()),
            upsampled: None,
            applied: false,
            reason: Some(REASON_UNAVAILABLE),
        };
        let out = annotate_response(br#"{"id":"j1"}"#, &outcome, None).unwrap();
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["upsampled_prompt"], Value::Null);
        assert_eq!(
            v["pup"],
            json!({"applied": false, "reason": "pup service unavailable"})
        );
    }

    #[test]
    fn non_object_responses_are_left_alone() {
        let outcome = Outcome {
            original: None,
            upsampled: None,
            applied: false,
            reason: None,
        };
        assert!(annotate_response(b"[1,2]", &outcome, None).is_none());
        assert!(annotate_response(b"not json", &outcome, None).is_none());
    }
}
