// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The `pup` stage: rewrites the prompt of image requests with the PUP prompt
//! upsampler (a VLM service: short prompt plus optional reference images in,
//! long caption out) before they reach the model server, and reports what it
//! did in the response.
//!
//! The client steers it with a `prompt_enhancement` object in the request body:
//!
//! * `prompt_enhancement.enabled` (default `true`): `false` forwards the prompt
//!   untouched.
//! * `prompt_enhancement.required` (default `false`): when PUP cannot be
//!   applied, `false` forwards the original prompt; `true` answers 503 if the
//!   upsampler is down and 422 if it can never apply to this request (no
//!   prompt, prompt over `skip_above_words`, or the upsampler refused it).
//!
//! `prompt_enhancement.enabled: false` with `prompt_enhancement.required: true`
//! contradicts itself and is a 400 before anything is called. The
//! `prompt_enhancement` key never reaches the upstream: a body sent with
//! `Content-Encoding` cannot be read and is refused with 415.
//!
//! A successful JSON response gets `original_prompt`, `enhanced_prompt` and
//! `prompt_enhancement: {applied, reason}` added at the top level.
//!
//! Optional settings adapt the stage to a model without naming the model:
//!
//! * `forward_fields`: more request fields sent to the upsampler, each under its
//!   pointer's last token (`/aspect_ratio` -> `aspect_ratio`).
//! * `skip_if_json`: a prompt that is already a JSON object is not upsampled
//!   (a structured caption); with `prompt_enhancement.required` that is a 422.
//! * `reject_fields`: request fields that are a 400, e.g. a model API's own
//!   enhancer switch, so `prompt_enhancement` is the only one.
//! * `set_upstream`: fields written into every request forwarded upstream,
//!   e.g. to turn the model server's own enhancer off.
//!
//! Readiness: stages naming the same `url` share one record of its calls.
//! After `breaker.failure_threshold` failed calls in a row the circuit opens
//! and PUP is skipped at once for `breaker.cooldown`, so a dead upsampler
//! does not slow fallback traffic. A 429 means the upsampler is up but full:
//! that request falls back, but the circuit stays closed. The `pup_status`
//! handler reports the state: `unknown` (no call yet), `ready`, `degraded`
//! (slow, busy, or failing below the threshold) or `unavailable` (circuit open).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use http::{HeaderValue, Method, Request, StatusCode, Uri, header};
use http_body_util::{BodyExt, Limited};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::body::full;
use crate::config::{BreakerConfig, Dur, OnError, PoolConfig, parse_http_url};
use crate::error::ApiError;
use crate::http::client::{ClientCache, HyperClient};
use crate::json_pointer::Pointer;
use crate::llm::breaker::Breaker;
use crate::plugin::{
    Action, BodyNeed, BuildCtx, Phases, RequestCtx, ResponseBodyMode, ResponseCtx, Stage,
    StageError, parse_with,
};

const PUP_HEADER: &str = "x-policy-prompt-enhanced";
const MAX_UPSAMPLER_REPLY: usize = 1 << 20;
/// A response larger than this is passed through unchanged rather than buffered.
const MAX_REWRITTEN_RESPONSE: usize = 1 << 20;

pub(crate) const REASON_DISABLED: &str = "prompt enhancement disabled by request";
const REASON_UNAVAILABLE: &str = "prompt enhancer unavailable";
const REASON_BUSY: &str = "prompt enhancer busy";
const REASON_REJECTED: &str = "prompt enhancer rejected the request";
const REASON_NO_PROMPT: &str = "no prompt to upsample";
const REASON_IMAGES: &str = "reference image format not supported by the prompt enhancer";
const REASON_DETAILED: &str = "prompt already detailed";
const REASON_TOO_LONG: &str = "prompt too long for the prompt enhancer";
const REASON_STRUCTURED: &str = "prompt is already structured";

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
    /// Report the outcome in an `x-policy-prompt-enhanced` response header.
    expose_header: bool,
    /// Largest request body this stage will buffer; the server-wide ceiling if unset.
    max_body_bytes: Option<crate::config::Size>,
    /// Prompts with more words than this skip the upsampler: it rewrites every
    /// prompt to a caption of a few hundred words, so a longer one loses detail.
    skip_above_words: Option<usize>,
    /// JSON pointers of request fields to send to the upsampler as well.
    forward_fields: Vec<String>,
    /// Leave a prompt that is already a JSON object alone.
    skip_if_json: bool,
    /// JSON pointers of request fields that make the request a 400.
    reject_fields: Vec<String>,
    /// JSON pointer -> value, written into the request forwarded upstream.
    set_upstream: serde_json::Map<String, Value>,
    breaker: BreakerConfig,
    /// A successful call slower than this marks the upsampler degraded.
    degraded_after: Dur,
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
            forward_fields: Vec::new(),
            skip_if_json: false,
            reject_fields: Vec::new(),
            set_upstream: serde_json::Map::new(),
            breaker: BreakerConfig::default(),
            degraded_after: Dur(Duration::from_secs(5)),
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

/// One upsampler as seen by every stage that names its URL.
struct Upsampler {
    /// The settings it was built with; a reload that changes them starts afresh.
    key: (u32, Duration),
    breaker: Breaker,
    last: AtomicU8,
    last_ms: AtomicU64,
    answered: AtomicU64,
    failed: AtomicU64,
    busy: AtomicU64,
    skipped_open: AtomicU64,
}

impl Upsampler {
    fn readiness(&self) -> Readiness {
        if self.breaker.is_open() {
            Readiness::Unavailable
        } else {
            Readiness::from_u8(self.last.load(Ordering::Relaxed))
        }
    }

    /// A refusal (400, 413, 422) or a 429 counts as up; only `Unavailable` (no
    /// reply, a 5xx, or another error status) trips the breaker.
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

fn shared_upsampler(url: &str, breaker: &BreakerConfig) -> Arc<Upsampler> {
    let key = (breaker.failure_threshold, breaker.cooldown.0);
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
    json!({
        "state": u.readiness().as_str(),
        "breaker_open": u.breaker.is_open(),
        "last_call_ms": (answered + failed + busy > 0).then(|| u.last_ms.load(Ordering::Relaxed)),
        "calls": {
            "answered": answered,
            "failed": failed,
            "busy": busy,
            "skipped_breaker_open": u.skipped_open.load(Ordering::Relaxed),
        },
    })
}

/// What the request phase decided, handed to the response phase.
#[derive(Debug, Clone)]
pub(crate) struct Outcome {
    pub(crate) original: Option<String>,
    pub(crate) upsampled: Option<String>,
    pub(crate) applied: bool,
    pub(crate) reason: Option<&'static str>,
}

impl Outcome {
    pub(crate) fn not_applied(original: Option<String>, reason: &'static str) -> Self {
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

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Options {
    pub(crate) enabled: bool,
    pub(crate) required: bool,
}

/// Reads the client's `prompt_enhancement` value. Every error is a 400; a
/// contradiction has its own code so a client can tell it from a malformed
/// value.
pub(crate) fn parse_options(value: Option<&Value>) -> Result<Options, ApiError> {
    let (enabled, required) = match value {
        None => (true, false),
        Some(Value::Bool(b)) => (*b, false),
        Some(Value::Object(map)) => {
            if let Some(k) = map.keys().find(|k| *k != "enabled" && *k != "required") {
                return Err(ApiError::bad_request(format!(
                    "unknown field prompt_enhancement.{k}"
                )));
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
            return Err(ApiError::bad_request(
                "prompt_enhancement must be a boolean or an object",
            ));
        }
    };
    if !enabled && required {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "prompt_enhancement_conflicting_options",
            "prompt_enhancement.required cannot be true when prompt_enhancement.enabled is false",
        ));
    }
    Ok(Options { enabled, required })
}

/// A bare base64 image as a data URL, its media type read from the magic bytes.
fn data_url(b64: &str) -> String {
    let mime = if b64.starts_with("/9j/") {
        "image/jpeg"
    } else if b64.starts_with("UklGR") {
        "image/webp"
    } else {
        "image/png"
    };
    format!("data:{mime};base64,{b64}")
}

fn is_json_object(prompt: &str) -> bool {
    prompt.trim_start().starts_with('{')
        && serde_json::from_str::<Value>(prompt).is_ok_and(|v| v.is_object())
}

/// Writes `value` at `pointer`, creating objects on the way. `false` when a
/// step on the way is not an object.
fn set_pointer(root: &mut Value, pointer: &str, value: Value) -> bool {
    let tokens: Vec<String> = pointer
        .split('/')
        .skip(1)
        .map(|t| t.replace("~1", "/").replace("~0", "~"))
        .collect();
    let Some((last, path)) = tokens.split_last() else {
        return false;
    };
    let mut node = root;
    for token in path {
        let Some(obj) = node.as_object_mut() else {
            return false;
        };
        node = obj.entry(token.clone()).or_insert_with(|| json!({}));
    }
    match node.as_object_mut() {
        Some(obj) => {
            obj.insert(last.clone(), value);
            true
        }
        None => false,
    }
}

/// The reference images as data URLs, which is what the upsampler takes.
/// `Err` when one is in a shape this stage cannot hand over.
fn reference_images(root: &Value, pointer: &str) -> Result<Vec<String>, ()> {
    let items = match root.pointer(pointer) {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(items)) => items,
        // The OpenAI-style sync routes (/v1/images/image-to-image, /edits) send one image as a
        // string: a data URL or bare base64.
        Some(Value::String(s)) if s.is_empty() => return Ok(Vec::new()),
        Some(Value::String(s)) if s.starts_with("data:") => return Ok(vec![s.clone()]),
        Some(Value::String(s)) if s.contains("://") => return Err(()),
        Some(Value::String(s)) => return Ok(vec![data_url(s)]),
        Some(_) => return Err(()),
    };
    items
        .iter()
        .map(|item| match item {
            Value::String(s) if s.starts_with("data:") => Ok(s.clone()),
            Value::Object(o) => {
                if let Some(Value::String(url)) = o.get("url")
                    && url.starts_with("data:")
                {
                    return Ok(url.clone());
                }
                match o.get("b64").or_else(|| o.get("b64_json")) {
                    Some(Value::String(b64)) => Ok(data_url(b64)),
                    _ => Err(()),
                }
            }
            _ => Err(()),
        })
        .collect()
}

/// Why PUP was not applied to a request that asked for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Failure {
    /// Down or slow: a retry may work.
    Unavailable,
    /// Up but full (a 429): a retry may work.
    Busy,
    /// The upsampler refused the request.
    Rejected,
    /// Over the upsampler's context window.
    TooLong,
    /// Over `skip_above_words`; the upsampler is not called.
    Detailed,
    /// A reference image this stage cannot hand over.
    Images,
    /// Already a JSON object and `skip_if_json` is on; the upsampler is not called.
    Structured,
    /// No prompt in the request; the upsampler is not called.
    NoPrompt,
}

impl Failure {
    pub(crate) fn reason(self) -> &'static str {
        match self {
            Failure::Unavailable => REASON_UNAVAILABLE,
            Failure::Busy => REASON_BUSY,
            Failure::Rejected => REASON_REJECTED,
            Failure::TooLong => REASON_TOO_LONG,
            Failure::Detailed => REASON_DETAILED,
            Failure::Images => REASON_IMAGES,
            Failure::Structured => REASON_STRUCTURED,
            Failure::NoPrompt => REASON_NO_PROMPT,
        }
    }

    fn header(self) -> &'static str {
        match self {
            Failure::Unavailable | Failure::Busy => "unavailable",
            Failure::Detailed | Failure::Structured | Failure::NoPrompt => "skipped",
            Failure::Rejected | Failure::TooLong | Failure::Images => "rejected",
        }
    }

    /// The error for a request with `prompt_enhancement.required`.
    pub(crate) fn refusal(self) -> ApiError {
        let reason = self.reason();
        if matches!(self, Failure::Unavailable | Failure::Busy) {
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "prompt_enhancement_unavailable",
                format!(
                    "prompt_enhancement.required is true and the prompt enhancer failed: {reason}"
                ),
            )
            .with_retry_after(1)
        } else {
            ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "prompt_enhancement_not_applicable",
                format!("prompt_enhancement.required is true but it cannot be applied: {reason}"),
            )
        }
    }
}

/// Adds the report to a JSON object response. `None` leaves the response alone.
fn annotate_response(body: &[u8], outcome: &Outcome) -> Option<Vec<u8>> {
    let mut root: Value = serde_json::from_slice(body).ok()?;
    let obj = root.as_object_mut()?;
    obj.insert("original_prompt".into(), json!(outcome.original));
    obj.insert("enhanced_prompt".into(), json!(outcome.upsampled));
    obj.insert(
        "prompt_enhancement".into(),
        json!({"applied": outcome.applied, "reason": outcome.reason}),
    );
    serde_json::to_vec(&root).ok()
}

/// What a PUP call needs.
struct Core {
    uri: Uri,
    timeout: Duration,
    degraded_after: Duration,
    client: HyperClient,
    health: Arc<Upsampler>,
}

pub struct PupStage {
    core: Core,
    field: String,
    images_field: String,
    expose_header: bool,
    max_body_bytes: Option<usize>,
    skip_above_words: Option<usize>,
    /// (pointer, name in the upsampler call)
    forward_fields: Vec<(String, String)>,
    skip_if_json: bool,
    reject_fields: Vec<String>,
    set_upstream: Vec<(String, Value)>,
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
        let mut forward_fields = Vec::new();
        for pointer in settings.forward_fields {
            Pointer::parse(&pointer)?;
            let name = pointer.rsplit('/').next().unwrap_or_default().to_string();
            if name.is_empty() || name == "prompt" || name == "images" {
                anyhow::bail!("forward_fields: `{pointer}` cannot be sent to the upsampler");
            }
            forward_fields.push((pointer, name));
        }
        for pointer in settings
            .reject_fields
            .iter()
            .chain(settings.set_upstream.keys())
        {
            Pointer::parse(pointer)?;
            if pointer.is_empty() {
                anyhow::bail!("`{pointer}`: the whole body cannot be rejected or replaced");
            }
        }
        if settings.set_upstream.contains_key(&settings.field) {
            anyhow::bail!(
                "set_upstream cannot write the prompt field `{}`",
                settings.field
            );
        }
        let client =
            ClientCache::default().get(settings.connect_timeout.0, false, &PoolConfig::default());
        Ok(Self {
            core: Core {
                uri,
                timeout: settings.timeout.0,
                degraded_after: settings.degraded_after.0,
                client,
                health: shared_upsampler(&url, &settings.breaker),
            },
            field: settings.field,
            images_field: settings.images_field,
            expose_header: settings.expose_header,
            max_body_bytes: settings.max_body_bytes.map(crate::config::Size::as_usize),
            skip_above_words: settings.skip_above_words,
            forward_fields,
            skip_if_json: settings.skip_if_json,
            reject_fields: settings.reject_fields,
            set_upstream: settings.set_upstream.into_iter().collect(),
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
    /// One PUP call, counted for readiness.
    async fn upsample(
        &self,
        prompt: &str,
        images: &[String],
        forward_fields: &[(String, String)],
        root: &Value,
    ) -> Result<String, Failure> {
        if !self.health.breaker.allow() {
            self.health.skipped_open.fetch_add(1, Ordering::Relaxed);
            return Err(Failure::Unavailable);
        }
        let started = Instant::now();
        let result = self
            .call(prompt, images, forward_fields, root)
            .await
            .and_then(|caption| match caption.trim() {
                "" => Err(Failure::Unavailable),
                c => Ok(c.to_string()),
            });
        self.health
            .record(&result, started.elapsed(), self.degraded_after);
        result
    }

    async fn call(
        &self,
        prompt: &str,
        images: &[String],
        forward_fields: &[(String, String)],
        root: &Value,
    ) -> Result<String, Failure> {
        let mut payload = json!({ "prompt": prompt });
        if !images.is_empty() {
            payload["images"] = json!(images);
        }
        for (pointer, name) in forward_fields {
            if let Some(v) = root.pointer(pointer).filter(|v| !v.is_null()) {
                payload[name.as_str()] = v.clone();
            }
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
            // Only these say the request itself is wrong. Any other error (auth, a
            // wrong URL, a timeout) is the service's problem: a retry may work.
            let refused = matches!(
                status,
                StatusCode::BAD_REQUEST
                    | StatusCode::PAYLOAD_TOO_LARGE
                    | StatusCode::UNPROCESSABLE_ENTITY
            );
            if !status.is_success() && !refused {
                return Err(Failure::Unavailable);
            }
            if refused {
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
}

#[async_trait]
impl Stage for PupStage {
    fn phases(&self) -> Phases {
        Phases::BOTH
    }

    // A failing upsampler is handled inside the stage, by `prompt_enhancement.required`.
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

    fn response_body(&self) -> ResponseBodyMode {
        ResponseBodyMode::Chunks {
            preserves_length: false,
        }
    }

    async fn on_request(&self, req: &mut RequestCtx) -> Result<Action, StageError> {
        let Some(bytes) = req.body().cloned() else {
            // An encoded body cannot be read, so `prompt_enhancement.required` cannot be honoured
            // and the `prompt_enhancement` key would reach the upstream.
            if req.headers.contains_key(header::CONTENT_ENCODING) {
                return Ok(Action::Deny(ApiError::new(
                    StatusCode::UNSUPPORTED_MEDIA_TYPE,
                    "prompt_enhancement_unsupported_encoding",
                    "send the request body without Content-Encoding",
                )));
            }
            return Ok(Action::Continue);
        };
        let Ok(mut root) = serde_json::from_slice::<Value>(&bytes) else {
            return Ok(Action::Continue);
        };
        let Some(obj) = root.as_object_mut() else {
            return Ok(Action::Continue);
        };

        let options = match parse_options(obj.get("prompt_enhancement")) {
            Ok(o) => o,
            Err(error) => return Ok(Action::Deny(error)),
        };
        if let Some(pointer) = self
            .reject_fields
            .iter()
            .find(|p| root.pointer(p).is_some())
        {
            let name = pointer.trim_start_matches('/');
            return Ok(Action::Deny(ApiError::bad_request(format!(
                "`{name}` is not accepted here; use `prompt_enhancement` to turn prompt enhancement on or off"
            ))));
        }
        let Some(obj) = root.as_object_mut() else {
            return Ok(Action::Continue);
        };
        let mut had_pup = obj.remove("prompt_enhancement").is_some();
        for (pointer, value) in &self.set_upstream {
            had_pup |= set_pointer(&mut root, pointer, value.clone());
        }

        let original = match root.pointer(&self.field) {
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
            _ => None,
        };
        let (header, outcome) = if !options.enabled {
            ("disabled", Outcome::not_applied(original, REASON_DISABLED))
        } else if original.is_none() {
            return self.refuse_or_forward(req, &options, Failure::NoPrompt, &mut root, original);
        } else {
            let prompt = original.as_deref().unwrap_or_default();
            if self.skip_if_json && is_json_object(prompt) {
                return self.refuse_or_forward(
                    req,
                    &options,
                    Failure::Structured,
                    &mut root,
                    original,
                );
            }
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
            let started = Instant::now();
            let result = self
                .core
                .upsample(prompt, &images, &self.forward_fields, &root)
                .await;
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
        report_start(resp);
        Ok(())
    }

    fn on_chunk(&self, resp: &mut ResponseCtx, chunk: Bytes) -> Result<Bytes, StageError> {
        Ok(report_chunk(resp, chunk))
    }

    fn on_end(&self, resp: &mut ResponseCtx) -> Result<Option<Bytes>, StageError> {
        Ok(report_end(resp))
    }
}

/// Response phase of a stage that left an [`Outcome`]: starts collecting a
/// successful JSON response so the report can be added at the end.
pub(crate) fn report_start(resp: &mut ResponseCtx) {
    let json = matches!(resp.media_type().as_deref(),
        Some(m) if m == "application/json" || m.ends_with("+json"));
    if json && resp.status.is_success() && resp.request.ext.get::<Outcome>().is_some() {
        resp.ext.insert(Collecting(Vec::new()));
    }
}

pub(crate) fn report_chunk(resp: &mut ResponseCtx, chunk: Bytes) -> Bytes {
    let Some(Collecting(buf)) = resp.ext.get_mut::<Collecting>() else {
        return chunk;
    };
    if buf.len() + chunk.len() > MAX_REWRITTEN_RESPONSE {
        let mut all = std::mem::take(buf);
        all.extend_from_slice(&chunk);
        resp.ext.remove::<Collecting>();
        return Bytes::from(all);
    }
    buf.extend_from_slice(&chunk);
    Bytes::new()
}

pub(crate) fn report_end(resp: &mut ResponseCtx) -> Option<Bytes> {
    let Collecting(buf) = resp.ext.remove::<Collecting>()?;
    let outcome = resp.request.ext.get::<Outcome>();
    let rewritten = outcome.and_then(|o| annotate_response(&buf, o));
    Some(Bytes::from(rewritten.unwrap_or(buf)))
}

impl PupStage {
    /// PUP was not applied: `prompt_enhancement.required` decides between an error and the original
    /// prompt.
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
        assert_eq!(e.code, "prompt_enhancement_conflicting_options");
        assert_eq!(
            e.message,
            "prompt_enhancement.required cannot be true when prompt_enhancement.enabled is false"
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
        assert_eq!(e.message, "unknown field prompt_enhancement.provider");
    }

    #[test]
    fn json_prompts_are_recognised() {
        assert!(is_json_object(r#" {"high_level_description":"x"}"#));
        assert!(!is_json_object("{not json"));
        assert!(!is_json_object("a cat"));
        assert!(!is_json_object("[1]"));
    }

    #[test]
    fn set_pointer_writes_and_creates() {
        let mut v = json!({"a": 1});
        assert!(set_pointer(&mut v, "/magic_prompt", json!("off")));
        assert!(set_pointer(&mut v, "/x/y", json!(2)));
        assert_eq!(v, json!({"a": 1, "magic_prompt": "off", "x": {"y": 2}}));
        assert!(!set_pointer(&mut v, "/a/b", json!(3)));
        assert!(!set_pointer(&mut v, "", json!(3)));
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
    fn a_single_image_string_is_one_reference() {
        assert_eq!(
            reference_images(&json!({"image": "/9j/AAA"}), "/image").unwrap(),
            vec!["data:image/jpeg;base64,/9j/AAA"]
        );
        assert_eq!(
            reference_images(&json!({"image": "iVBORw0K"}), "/image").unwrap(),
            vec!["data:image/png;base64,iVBORw0K"]
        );
        assert_eq!(
            reference_images(&json!({"image": "data:image/webp;base64,UklGR"}), "/image").unwrap(),
            vec!["data:image/webp;base64,UklGR"]
        );
        assert!(
            reference_images(&json!({"image": ""}), "/image")
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn unsupported_image_shapes_fail() {
        assert!(reference_images(&json!({"image": "http://x/y.png"}), "/image").is_err());
        assert!(reference_images(&json!({"images": [1]}), "/images").is_err());
        assert!(
            reference_images(&json!({"images": [{"url": "http://x/y.png"}]}), "/images").is_err()
        );
        assert!(reference_images(&json!({"images": ["https://x/y.png"]}), "/images").is_err());
    }

    #[test]
    fn response_gets_both_prompts_and_the_report() {
        let outcome = Outcome {
            original: Some("a cat".into()),
            upsampled: Some("A long caption".into()),
            applied: true,
            reason: None,
        };
        let out = annotate_response(br#"{"id":"j1","status":"queued"}"#, &outcome).unwrap();
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["id"], "j1");
        assert_eq!(v["original_prompt"], "a cat");
        assert_eq!(v["enhanced_prompt"], "A long caption");
        assert_eq!(
            v["prompt_enhancement"],
            json!({"applied": true, "reason": null})
        );
    }

    #[test]
    fn a_fallback_reports_null_enhanced_prompt_and_the_reason() {
        let outcome = Outcome {
            original: Some("a cat".into()),
            upsampled: None,
            applied: false,
            reason: Some(REASON_UNAVAILABLE),
        };
        let out = annotate_response(br#"{"id":"j1"}"#, &outcome).unwrap();
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["enhanced_prompt"], Value::Null);
        assert_eq!(
            v["prompt_enhancement"],
            json!({"applied": false, "reason": "prompt enhancer unavailable"})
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
        assert!(annotate_response(b"[1,2]", &outcome).is_none());
        assert!(annotate_response(b"not json", &outcome).is_none());
    }
}
