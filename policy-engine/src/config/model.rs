// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The YAML schema. Every struct rejects unknown keys: in a policy engine a
//! silently ignored typo (`on_eror: reject`) is a hole, so config mistakes are
//! loud and fail the load instead.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::units::{Dur, Size};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Config {
    /// Schema version; only `1` exists.
    pub version: u32,
    pub server: ServerConfig,
    pub logging: LoggingConfig,
    pub upstreams: BTreeMap<String, UpstreamConfig>,
    /// Where requests go when no policy names a `route`.
    pub default_upstream: Option<String>,
    pub llms: BTreeMap<String, LlmConfig>,
    /// Directories (or single files) of policy documents, relative to this
    /// file. `*.yml` / `*.yaml` are loaded in file-name order; a file may hold
    /// several `---` separated policies.
    pub policies_dir: OneOrMany<String>,
    pub policies: Vec<PolicyConfig>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            version: 1,
            server: ServerConfig::default(),
            logging: LoggingConfig::default(),
            upstreams: BTreeMap::new(),
            default_upstream: None,
            llms: BTreeMap::new(),
            policies_dir: OneOrMany::Many(Vec::new()),
            policies: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OneOrMany<T> {
    One(T),
    Many(Vec<T>),
}

impl<T> OneOrMany<T> {
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        match self {
            OneOrMany::One(v) => std::slice::from_ref(v).iter(),
            OneOrMany::Many(v) => v.iter(),
        }
    }

    pub fn is_empty(&self) -> bool {
        matches!(self, OneOrMany::Many(v) if v.is_empty())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ServerConfig {
    /// Data-plane listener.
    pub listen: String,
    /// Health, metrics and reload. Keep on loopback or an internal network:
    /// it is not authenticated. `null` disables it.
    pub admin_listen: Option<String>,
    /// Tokio worker threads; 0 = one per core.
    pub worker_threads: usize,
    /// Requests in flight before new ones get 503 (0 = unlimited).
    pub max_inflight_requests: usize,
    pub header_read_timeout: Dur,
    /// Longest silence tolerated while reading a request body the engine
    /// buffers. Applies between chunks, so slow-but-steady uploads succeed.
    pub body_idle_timeout: Dur,
    /// Total time allowed to receive a body the engine buffers. The idle
    /// timeout alone would let a client trickle one byte every few seconds
    /// forever; this bounds the whole upload.
    pub body_read_timeout: Dur,
    pub max_header_bytes: Size,
    /// Ceiling for bodies a stage asks to buffer. Streamed bodies are not
    /// subject to it.
    pub max_body_bytes: Size,
    /// Memory the engine will devote to request bodies it buffers, summed over
    /// all requests in flight. A request that would exceed it gets 503 instead
    /// of risking an out-of-memory kill. Must be at least `max_body_bytes`.
    pub max_buffered_bytes: Size,
    pub graceful_shutdown: Dur,
    /// Believe `X-Forwarded-*` from clients. Off unless a trusted LB is in
    /// front; otherwise clients could spoof their address.
    pub trust_forwarded_headers: bool,
    /// Resolve `.`/`..`, merge `//` and decode unreserved escapes before
    /// matching *and* forwarding, so filters and upstream see the same path.
    pub normalize_paths: bool,
    /// `SO_REUSEPORT` on the data-plane listener, so several engine processes
    /// on one host can share a port and the kernel spreads connections across
    /// them. Many small processes scale better than one process with many
    /// threads (no shared scheduler or counters); give each its own
    /// `admin_listen`.
    pub reuse_port: bool,
    pub upstream_pool: PoolConfig,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen: "0.0.0.0:8080".into(),
            admin_listen: Some("127.0.0.1:9901".into()),
            worker_threads: 0,
            max_inflight_requests: 0,
            header_read_timeout: Dur::secs(10),
            body_idle_timeout: Dur::secs(30),
            body_read_timeout: Dur::secs(120),
            max_header_bytes: Size::kib(64),
            max_body_bytes: Size::mib(64),
            max_buffered_bytes: Size::mib(1024),
            graceful_shutdown: Dur::secs(30),
            trust_forwarded_headers: false,
            normalize_paths: true,
            reuse_port: false,
            upstream_pool: PoolConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct PoolConfig {
    pub max_idle_per_host: usize,
    pub idle_timeout: Dur,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            max_idle_per_host: 512,
            idle_timeout: Dur::secs(90),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum LogFormat {
    #[default]
    Json,
    Text,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct LoggingConfig {
    /// `tracing` filter directive. `RUST_LOG` overrides it.
    pub level: String,
    pub format: LogFormat,
    pub access_log: AccessLogConfig,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            level: "info".into(),
            format: LogFormat::Json,
            access_log: AccessLogConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct AccessLogConfig {
    pub enabled: bool,
    /// Fraction of *successful* requests logged (0.0–1.0). Rejections, errors
    /// and 4xx/5xx are always logged.
    pub sample: f64,
}

impl Default for AccessLogConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            sample: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UpstreamConfig {
    /// `http(s)://host[:port][/base/path]`. A base path is prepended to every
    /// forwarded path.
    pub url: String,
    #[serde(default = "default_connect_timeout")]
    pub connect_timeout: Dur,
    /// Time to wait for response *headers*. Synchronous video generation can
    /// take minutes, hence the generous default.
    #[serde(default = "default_response_timeout")]
    pub response_timeout: Dur,
    /// Longest silence tolerated between body chunks of a streamed response.
    #[serde(default = "default_idle_timeout")]
    pub idle_timeout: Dur,
    /// Forward the client's `Host` instead of the upstream's.
    #[serde(default)]
    pub preserve_host: bool,
    /// HTTP/2 to this upstream (prior knowledge over http, ALPN over https).
    #[serde(default)]
    pub http2: bool,
}

fn default_connect_timeout() -> Dur {
    Dur::secs(3)
}
fn default_response_timeout() -> Dur {
    Dur::secs(600)
}
fn default_idle_timeout() -> Dur {
    Dur::secs(600)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmConfig {
    /// Full URL of an OpenAI-compatible `/v1/chat/completions` endpoint. The
    /// Dynamo frontend, vLLM, or a hosted API all qualify.
    pub url: String,
    pub model: String,
    /// Name of the environment variable holding the bearer token. The token
    /// itself never lives in the config file.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Whole-call budget, connect to last byte.
    #[serde(default = "default_llm_timeout")]
    pub timeout: Dur,
    #[serde(default = "default_llm_connect_timeout")]
    pub connect_timeout: Dur,
    /// Concurrent calls to this endpoint. Beyond it, callers queue briefly
    /// (`queue_timeout`) and then fail fast instead of piling up.
    #[serde(default = "default_llm_concurrency")]
    pub max_concurrency: usize,
    #[serde(default = "default_llm_queue_timeout")]
    pub queue_timeout: Dur,
    #[serde(default)]
    pub breaker: BreakerConfig,
    /// Merged into every request body, e.g. `{"chat_template_kwargs":
    /// {"enable_thinking": false}}` to turn off reasoning on Qwen3-style models.
    #[serde(default)]
    pub extra_body: serde_json::Map<String, Value>,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    #[serde(default = "default_llm_max_response")]
    pub max_response_bytes: Size,
}

fn default_llm_timeout() -> Dur {
    Dur::secs(10)
}
fn default_llm_connect_timeout() -> Dur {
    Dur::secs(2)
}
fn default_llm_concurrency() -> usize {
    64
}
fn default_llm_queue_timeout() -> Dur {
    Dur::millis(250)
}
fn default_llm_max_response() -> Size {
    Size::mib(1)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct BreakerConfig {
    /// Consecutive failures that open the circuit. 0 disables the breaker.
    pub failure_threshold: u32,
    /// How long the circuit stays open before one probe call is let through.
    pub cooldown: Dur,
}

impl Default for BreakerConfig {
    fn default() -> Self {
        Self {
            failure_threshold: 5,
            cooldown: Dur::secs(10),
        }
    }
}

/// One policy = "for requests like *this* (`match`), run *these* stages
/// (`request`/`response`) and optionally send them *there* (`route`)".
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PolicyConfig {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default = "yes")]
    pub enabled: bool,
    /// Lower runs first on the way in and last on the way out.
    #[serde(default = "default_priority")]
    pub priority: i32,
    /// Omitted = universal: applies to every request.
    #[serde(default, rename = "match")]
    pub matcher: MatchConfig,
    #[serde(default)]
    pub request: Vec<StageConfig>,
    #[serde(default)]
    pub response: Vec<StageConfig>,
    #[serde(default)]
    pub route: Option<RouteConfig>,
}

fn yes() -> bool {
    true
}
fn default_priority() -> i32 {
    100
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageConfig {
    /// Registered stage type, e.g. `prompt_enhancer`.
    pub stage: String,
    /// Label for logs and metrics; defaults to the type.
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default = "yes")]
    pub enabled: bool,
    /// What to do when the stage itself fails (not when it denies a request on
    /// purpose). Each stage type has a sensible default.
    #[serde(default)]
    pub on_error: Option<OnError>,
    /// Stage-specific settings.
    #[serde(default)]
    pub with: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OnError {
    /// Fail open: carry on as if the stage had not run.
    Continue,
    /// Fail closed: answer the client with an error.
    Reject,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteConfig {
    /// Forward to this upstream…
    #[serde(default)]
    pub proxy: Option<String>,
    /// …or answer from a registered handler (an API of the engine's own).
    #[serde(default)]
    pub handler: Option<String>,
    #[serde(default)]
    pub rewrite: Option<RewriteConfig>,
    /// Handler-specific settings.
    #[serde(default)]
    pub with: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct RewriteConfig {
    #[serde(default)]
    pub strip_prefix: Option<String>,
    #[serde(default)]
    pub add_prefix: Option<String>,
}

/// Declarative request filter. All specified conditions must hold; `any` is an
/// OR group. An empty `match` matches everything.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct MatchConfig {
    #[serde(default)]
    pub method: Option<OneOrMany<String>>,
    /// Glob patterns: `*` = one path segment, `**` = the rest, `{id}` = one
    /// segment (named for readability only). Trailing slashes are ignored.
    #[serde(default)]
    pub path: Option<OneOrMany<String>>,
    #[serde(default)]
    pub path_regex: Option<String>,
    #[serde(default)]
    pub headers: Vec<HeaderMatch>,
    /// Media types without parameters, e.g. `application/json`. `*/*` suffix
    /// wildcards like `image/*` are supported.
    #[serde(default)]
    pub content_type: Option<OneOrMany<String>>,
    /// Predicates on the JSON body. They make the engine buffer the body.
    #[serde(default)]
    pub json: Vec<JsonMatch>,
    #[serde(default)]
    pub all: Vec<MatchConfig>,
    #[serde(default)]
    pub any: Vec<MatchConfig>,
    #[serde(default)]
    pub not: Option<Box<MatchConfig>>,
    /// A custom filter class registered in code.
    #[serde(default)]
    pub filter: Option<FilterConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeaderMatch {
    pub name: String,
    #[serde(default)]
    pub equals: Option<String>,
    #[serde(default)]
    pub prefix: Option<String>,
    #[serde(default)]
    pub contains: Option<String>,
    #[serde(default)]
    pub regex: Option<String>,
    #[serde(default)]
    pub present: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JsonMatch {
    /// RFC 6901 pointer, e.g. `/model`.
    pub pointer: String,
    #[serde(default)]
    pub exists: Option<bool>,
    #[serde(default)]
    pub equals: Option<Value>,
    #[serde(default)]
    pub one_of: Option<Vec<Value>>,
    #[serde(default)]
    pub regex: Option<String>,
    #[serde(default)]
    pub contains: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FilterConfig {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub with: Value,
}
