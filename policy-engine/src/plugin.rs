// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The extension surface. Three small traits cover everything the engine does:
//!
//! * [`Filter`]  – *does this policy apply to this request?*
//! * [`Stage`]   – a pre-processor (`on_request`) and/or post-processor
//!   (`on_response`, plus `on_chunk`/`on_end` for streamed bodies).
//! * [`Handler`] – answers a request itself: an API of the engine's own rather
//!   than a proxied one.
//!
//! Implementations are registered by name in a [`Registry`] and referenced from
//! YAML, so a new check is one struct plus one `register_*` call.
//!
//! Performance contract: a stage that does not need the body says so
//! ([`BodyNeed::None`]) and the engine streams the body straight through
//! without copying it; only stages that ask for [`BodyNeed::Buffered`] cause
//! buffering, and only for the requests they ask about.

use std::borrow::Cow;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context;
use async_trait::async_trait;
use bytes::Bytes;
use http::{
    Extensions, HeaderMap, HeaderValue, Method, Response, StatusCode, Uri, Version, header,
};
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::body::{Body, full};
use crate::config::OnError;
use crate::engine::snapshot::Upstream;
use crate::error::ApiError;
use crate::llm::LlmClient;
use crate::observability::metrics::Metrics;

/// A value attached to the request's access-log line.
#[derive(Debug, Clone, PartialEq)]
pub enum LogValue {
    Str(Cow<'static, str>),
    Int(i64),
    Float(f64),
    Bool(bool),
}

impl From<&'static str> for LogValue {
    fn from(v: &'static str) -> Self {
        LogValue::Str(Cow::Borrowed(v))
    }
}
impl From<String> for LogValue {
    fn from(v: String) -> Self {
        LogValue::Str(Cow::Owned(v))
    }
}
impl From<bool> for LogValue {
    fn from(v: bool) -> Self {
        LogValue::Bool(v)
    }
}
impl From<f64> for LogValue {
    fn from(v: f64) -> Self {
        LogValue::Float(v)
    }
}
macro_rules! log_int {
    ($($t:ty),*) => {$(impl From<$t> for LogValue { fn from(v: $t) -> Self { LogValue::Int(v as i64) } })*};
}
log_int!(i32, i64, u32, u64, usize);

pub(crate) enum BodyState {
    Stream(Body),
    Buffered(Bytes),
    Taken,
}

/// The request as stages see it. Headers and URI are mutable; the body is
/// available only when a stage asked for it ([`BodyNeed::Buffered`]).
pub struct RequestCtx {
    /// `x-request-id`: the client's if it sent a sane one, else generated.
    pub id: Arc<str>,
    pub method: Method,
    /// Path (normalized if `server.normalize_paths`) and query as forwarded.
    pub uri: Uri,
    pub version: Version,
    pub headers: HeaderMap,
    pub peer: SocketAddr,
    /// Typed scratch space for passing data between stages (and into the
    /// response phase via [`ResponseCtx::request`]).
    pub ext: Extensions,
    /// Headers the engine adds to the final response, whatever produced it.
    /// Lets a request-phase stage annotate the reply without a response stage.
    pub response_headers: HeaderMap,
    pub(crate) body: BodyState,
    pub(crate) log: Vec<(&'static str, LogValue)>,
}

impl RequestCtx {
    pub(crate) fn new(
        id: Arc<str>,
        method: Method,
        uri: Uri,
        version: Version,
        headers: HeaderMap,
        peer: SocketAddr,
        body: Body,
    ) -> Self {
        Self {
            id,
            method,
            uri,
            version,
            headers,
            peer,
            ext: Extensions::new(),
            response_headers: HeaderMap::new(),
            body: BodyState::Stream(body),
            log: Vec::new(),
        }
    }

    pub fn path(&self) -> &str {
        self.uri.path()
    }

    pub fn query(&self) -> Option<&str> {
        self.uri.query()
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|v| v.to_str().ok())
    }

    /// The media type without parameters, lower-cased: `application/json`.
    pub fn media_type(&self) -> Option<String> {
        media_type(&self.headers)
    }

    pub fn is_json(&self) -> bool {
        is_json_media_type(self.media_type().as_deref())
    }

    /// Could an upstream read this body as JSON? True for a JSON content type
    /// **and when there is no `Content-Type` at all**: FastAPI, for one, parses
    /// an unlabelled body as JSON, so a check that insists on the header can be
    /// bypassed by leaving it out. Security stages should use this, not
    /// [`RequestCtx::is_json`].
    pub fn maybe_json(&self) -> bool {
        maybe_json(&self.headers)
    }

    /// The buffered body, if a stage asked for buffering.
    pub fn body(&self) -> Option<&Bytes> {
        match &self.body {
            BodyState::Buffered(b) => Some(b),
            _ => None,
        }
    }

    /// Replace the body and keep `Content-Length` truthful.
    pub fn set_body(&mut self, body: Bytes) {
        self.headers.remove(header::TRANSFER_ENCODING);
        self.headers
            .insert(header::CONTENT_LENGTH, HeaderValue::from(body.len()));
        self.body = BodyState::Buffered(body);
    }

    /// Add `key=value` to this request's access-log line.
    pub fn log(&mut self, key: &'static str, value: impl Into<LogValue>) {
        self.log.push((key, value.into()));
    }

    /// Install a body the engine just read, leaving headers as the client sent them.
    pub(crate) fn set_buffered(&mut self, body: Bytes) {
        self.body = BodyState::Buffered(body);
    }

    pub(crate) fn take_body(&mut self) -> Body {
        match std::mem::replace(&mut self.body, BodyState::Taken) {
            BodyState::Stream(b) => b,
            BodyState::Buffered(b) => full(b),
            BodyState::Taken => crate::body::empty(),
        }
    }
}

pub(crate) fn media_type(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get(header::CONTENT_TYPE)?.to_str().ok()?;
    Some(
        raw.split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase(),
    )
}

pub(crate) fn is_json_media_type(media: Option<&str>) -> bool {
    matches!(media, Some(m) if m == "application/json" || m.ends_with("+json"))
}

/// See [`RequestCtx::maybe_json`].
pub(crate) fn maybe_json(headers: &HeaderMap) -> bool {
    match headers.get(header::CONTENT_TYPE) {
        None => true,
        Some(_) => is_json_media_type(media_type(headers).as_deref()),
    }
}

/// What a request stage left behind for the response phase.
pub struct RequestInfo {
    pub id: Arc<str>,
    pub method: Method,
    pub uri: Uri,
    pub peer: SocketAddr,
    pub ext: Extensions,
}

/// The response as post-processing stages see it. Status and headers are
/// mutable until the response head is sent; afterwards only [`Stage::on_chunk`]
/// and [`Stage::on_end`] run, with `ext` as per-response state.
pub struct ResponseCtx {
    pub request: RequestInfo,
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub ext: Extensions,
    pub(crate) log: Vec<(&'static str, LogValue)>,
}

impl ResponseCtx {
    pub fn log(&mut self, key: &'static str, value: impl Into<LogValue>) {
        self.log.push((key, value.into()));
    }

    pub fn media_type(&self) -> Option<String> {
        media_type(&self.headers)
    }
}

/// How much of the request body a stage needs for *this* request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodyNeed {
    /// Headers only; the body streams through untouched.
    None,
    /// The whole body, up to `max_bytes` (or the server-wide ceiling).
    Buffered { max_bytes: Option<usize> },
}

/// How a stage wants to see the response body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseBodyMode {
    /// Leave the body alone: zero-copy streaming.
    Ignore,
    /// Receive each chunk as it flows by ([`Stage::on_chunk`]). Set
    /// `preserves_length` only if chunks keep their size; otherwise the
    /// engine drops `Content-Length` and uses chunked transfer.
    Chunks { preserves_length: bool },
}

/// What a request stage decides.
pub enum Action {
    Continue,
    /// Refuse with this error (rendered as the standard JSON envelope).
    Deny(ApiError),
    /// Answer with this exact response; the upstream is never called.
    Respond(Response<Body>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    BadRequest,
    Unavailable,
    Timeout,
    Internal,
}

/// A stage *failing* (as opposed to deciding to deny). Whether this fails the
/// request or is skipped is the stage's `on_error` setting.
#[derive(Debug, Clone)]
pub struct StageError {
    pub kind: ErrorKind,
    pub message: String,
}

impl StageError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::BadRequest,
            message: message.into(),
        }
    }
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Unavailable,
            message: message.into(),
        }
    }
    pub fn timeout(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Timeout,
            message: message.into(),
        }
    }
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Internal,
            message: message.into(),
        }
    }

    pub(crate) fn to_api(&self, stage: &str) -> ApiError {
        let (status, code) = match self.kind {
            ErrorKind::BadRequest => (StatusCode::BAD_REQUEST, "invalid_request"),
            ErrorKind::Unavailable => (StatusCode::SERVICE_UNAVAILABLE, "policy_unavailable"),
            ErrorKind::Timeout => (StatusCode::GATEWAY_TIMEOUT, "policy_timeout"),
            ErrorKind::Internal => (StatusCode::INTERNAL_SERVER_ERROR, "policy_error"),
        };
        let mut e = ApiError::new(
            status,
            code,
            format!("policy stage `{stage}` failed: {}", self.message),
        );
        if self.kind == ErrorKind::Unavailable {
            e.retry_after_secs = Some(1);
        }
        e
    }
}

impl std::fmt::Display for StageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}

impl std::error::Error for StageError {}

impl From<anyhow::Error> for StageError {
    fn from(e: anyhow::Error) -> Self {
        StageError::internal(format!("{e:#}"))
    }
}

/// Read-only request metadata a [`Filter`] decides on.
pub struct RequestView<'a> {
    pub method: &'a Method,
    pub path: &'a str,
    pub query: Option<&'a str>,
    pub headers: &'a HeaderMap,
    pub peer: SocketAddr,
    /// Present only if the filter said [`Filter::needs_body`] and the body
    /// could be buffered.
    pub body: Option<&'a Bytes>,
}

/// Decides whether a policy applies. Keep it cheap and non-blocking: it runs
/// for every request.
pub trait Filter: Send + Sync + 'static {
    fn matches(&self, req: &RequestView<'_>) -> bool;

    /// Return `true` if the decision depends on the body. The engine then
    /// buffers it (for requests that reach this filter) and calls `matches`
    /// again with `body` set.
    fn needs_body(&self) -> bool {
        false
    }
}

/// Which phases a stage implements. Listing a stage in a phase it does not
/// implement is a configuration error rather than a silent no-op.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Phases {
    pub request: bool,
    pub response: bool,
}

impl Phases {
    pub const BOTH: Phases = Phases {
        request: true,
        response: true,
    };
    pub const REQUEST: Phases = Phases {
        request: true,
        response: false,
    };
    pub const RESPONSE: Phases = Phases {
        request: false,
        response: true,
    };
}

/// A pre-/post-processor. Every method has a no-op default, so a stage
/// implements only the phases it cares about.
#[async_trait]
pub trait Stage: Send + Sync + 'static {
    /// The phases this stage implements. Defaults to both.
    fn phases(&self) -> Phases {
        Phases::BOTH
    }

    /// Whether this stage needs the request body for this particular request.
    /// Inspect headers (content type, length) here so uploads you cannot use
    /// stay streamed.
    fn request_body(&self, _req: &RequestCtx) -> BodyNeed {
        BodyNeed::None
    }

    fn response_body(&self) -> ResponseBodyMode {
        ResponseBodyMode::Ignore
    }

    /// Used when the YAML does not set `on_error`. Security stages should fail
    /// closed (`Reject`, the default); best-effort enrichment should fail open.
    fn default_on_error(&self) -> OnError {
        OnError::Reject
    }

    /// Pre-process. Mutate `req`, deny it, or answer it outright.
    async fn on_request(&self, _req: &mut RequestCtx) -> Result<Action, StageError> {
        Ok(Action::Continue)
    }

    /// Post-process the response head (status, headers).
    async fn on_response(&self, _resp: &mut ResponseCtx) -> Result<(), StageError> {
        Ok(())
    }

    /// Post-process one body chunk (only if [`Stage::response_body`] is
    /// [`ResponseBodyMode::Chunks`]). Runs inline on the streaming path:
    /// keep it fast and non-blocking.
    fn on_chunk(&self, _resp: &mut ResponseCtx, chunk: Bytes) -> Result<Bytes, StageError> {
        Ok(chunk)
    }

    /// Called once when the body ends; may emit trailing bytes.
    fn on_end(&self, _resp: &mut ResponseCtx) -> Result<Option<Bytes>, StageError> {
        Ok(None)
    }
}

/// Answers requests itself: this is how the engine serves APIs of its own.
#[async_trait]
pub trait Handler: Send + Sync + 'static {
    /// Defaults to buffering the body (up to the server ceiling).
    fn request_body(&self, _req: &RequestCtx) -> BodyNeed {
        BodyNeed::Buffered { max_bytes: None }
    }

    async fn handle(&self, req: &mut RequestCtx) -> Result<Response<Body>, ApiError>;
}

/// What factories get while a configuration is being built.
pub struct BuildCtx<'a> {
    /// The policy being built, for error messages.
    pub policy: &'a str,
    /// Label of the stage, filter or handler being built (metrics, errors).
    pub name: &'a str,
    pub base_dir: &'a Path,
    pub(crate) llms: &'a HashMap<String, Arc<LlmClient>>,
    pub(crate) upstreams: &'a HashMap<String, Arc<Upstream>>,
    pub(crate) metrics: &'a Metrics,
    pub(crate) require_secrets: bool,
}

impl<'a> BuildCtx<'a> {
    pub(crate) fn new(
        policy: &'a str,
        name: &'a str,
        base_dir: &'a Path,
        llms: &'a HashMap<String, Arc<LlmClient>>,
        upstreams: &'a HashMap<String, Arc<Upstream>>,
        metrics: &'a Metrics,
        require_secrets: bool,
    ) -> Self {
        Self {
            policy,
            name,
            base_dir,
            llms,
            upstreams,
            metrics,
            require_secrets,
        }
    }

    /// Whether missing secret environment variables / files must fail the
    /// build. `true` during `run` and reload; `false` during `check` and
    /// `explain` so configs can be validated without secrets present.
    pub fn require_secrets(&self) -> bool {
        self.require_secrets
    }

    /// The engine's metrics; register custom series through it.
    pub fn metrics(&self) -> &Metrics {
        self.metrics
    }

    /// A named entry of the top-level `llms:` section.
    pub fn llm(&self, name: &str) -> anyhow::Result<Arc<LlmClient>> {
        self.llms.get(name).cloned().ok_or_else(|| {
            let known: Vec<_> = self.llms.keys().map(String::as_str).collect();
            anyhow::anyhow!("unknown llm {name:?} (defined: {})", known.join(", "))
        })
    }

    /// A named entry of the top-level `upstreams:` section, for handlers that
    /// call a model server themselves (see the `live_stream` handler).
    pub fn upstream(&self, name: &str) -> anyhow::Result<Arc<Upstream>> {
        self.upstreams.get(name).cloned().ok_or_else(|| {
            let known: Vec<_> = self.upstreams.keys().map(String::as_str).collect();
            anyhow::anyhow!("unknown upstream {name:?} (defined: {})", known.join(", "))
        })
    }

    /// Resolve a path from the config relative to the config file.
    pub fn path(&self, p: &str) -> PathBuf {
        let p = Path::new(p);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.base_dir.join(p)
        }
    }
}

/// Run `f` with a throwaway build context (no LLMs); for unit tests.
#[cfg(test)]
pub(crate) fn with_test_ctx<R>(f: impl FnOnce(&BuildCtx<'_>) -> R) -> R {
    let llms = HashMap::new();
    let upstreams = HashMap::new();
    let metrics = Metrics::new();
    f(&BuildCtx::new(
        "test",
        "test",
        Path::new("."),
        &llms,
        &upstreams,
        &metrics,
        true,
    ))
}

/// Parse a stage's `with:` block into a typed struct. An absent block is `{}`.
pub fn parse_with<T: DeserializeOwned>(with: &Value) -> anyhow::Result<T> {
    let value = if with.is_null() {
        Value::Object(Default::default())
    } else {
        with.clone()
    };
    serde_json::from_value(value).context("invalid `with:` settings")
}

pub type FilterFactory =
    Arc<dyn Fn(&BuildCtx<'_>, &Value) -> anyhow::Result<Arc<dyn Filter>> + Send + Sync>;
pub type StageFactory =
    Arc<dyn Fn(&BuildCtx<'_>, &Value) -> anyhow::Result<Arc<dyn Stage>> + Send + Sync>;
pub type HandlerFactory =
    Arc<dyn Fn(&BuildCtx<'_>, &Value) -> anyhow::Result<Arc<dyn Handler>> + Send + Sync>;

/// Name → factory tables the YAML resolves against.
#[derive(Clone, Default)]
pub struct Registry {
    pub(crate) filters: HashMap<String, FilterFactory>,
    pub(crate) stages: HashMap<String, StageFactory>,
    pub(crate) handlers: HashMap<String, HandlerFactory>,
}

impl Registry {
    /// Empty. Use [`Registry::with_builtins`] unless you want none of the
    /// bundled stages and handlers.
    pub fn new() -> Self {
        Self::default()
    }

    /// The bundled stages (`prompt_enhancer`, `headers`) and handlers
    /// (`enhance`, `respond`).
    pub fn with_builtins() -> Self {
        let mut r = Self::new();
        crate::stages::register(&mut r);
        crate::handlers::register(&mut r);
        r
    }

    pub fn register_filter<F>(&mut self, name: &str, factory: F) -> &mut Self
    where
        F: Fn(&BuildCtx<'_>, &Value) -> anyhow::Result<Arc<dyn Filter>> + Send + Sync + 'static,
    {
        self.filters.insert(name.to_string(), Arc::new(factory));
        self
    }

    pub fn register_stage<F>(&mut self, name: &str, factory: F) -> &mut Self
    where
        F: Fn(&BuildCtx<'_>, &Value) -> anyhow::Result<Arc<dyn Stage>> + Send + Sync + 'static,
    {
        self.stages.insert(name.to_string(), Arc::new(factory));
        self
    }

    pub fn register_handler<F>(&mut self, name: &str, factory: F) -> &mut Self
    where
        F: Fn(&BuildCtx<'_>, &Value) -> anyhow::Result<Arc<dyn Handler>> + Send + Sync + 'static,
    {
        self.handlers.insert(name.to_string(), Arc::new(factory));
        self
    }

    pub fn stage_names(&self) -> Vec<&str> {
        let mut v: Vec<_> = self.stages.keys().map(String::as_str).collect();
        v.sort_unstable();
        v
    }

    pub fn handler_names(&self) -> Vec<&str> {
        let mut v: Vec<_> = self.handlers.keys().map(String::as_str).collect();
        v.sort_unstable();
        v
    }

    pub fn filter_names(&self) -> Vec<&str> {
        let mut v: Vec<_> = self.filters.keys().map(String::as_str).collect();
        v.sort_unstable();
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_type_strips_parameters_and_case() {
        let mut h = HeaderMap::new();
        h.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("Application/JSON; charset=utf-8"),
        );
        assert_eq!(media_type(&h).as_deref(), Some("application/json"));
        assert!(is_json_media_type(media_type(&h).as_deref()));
        h.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/vnd.api+json"),
        );
        assert!(is_json_media_type(media_type(&h).as_deref()));
        h.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("multipart/form-data; boundary=x"),
        );
        assert!(!is_json_media_type(media_type(&h).as_deref()));
    }

    #[test]
    fn parse_with_treats_null_as_empty_object() {
        #[derive(serde::Deserialize, Default)]
        #[serde(default)]
        struct S {
            n: u32,
        }
        assert_eq!(parse_with::<S>(&Value::Null).unwrap().n, 0);
        assert_eq!(parse_with::<S>(&serde_json::json!({"n": 3})).unwrap().n, 3);
        assert!(parse_with::<S>(&serde_json::json!("nope")).is_err());
    }
}
