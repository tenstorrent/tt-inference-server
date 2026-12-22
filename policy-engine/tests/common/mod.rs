// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Shared integration-test harness: a mock upstream + mock OpenAI-compatible
//! LLM on one port, the real engine on another, and a small HTTP client.
#![allow(dead_code)]

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::stream;
use http::{HeaderMap, HeaderName, HeaderValue, Method, Request, Response, StatusCode};
use http_body_util::combinators::UnsyncBoxBody;
use http_body_util::{BodyExt, Full, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::service::service_fn;
use hyper_util::client::legacy::Client;
use hyper_util::rt::{TokioExecutor, TokioIo};
use policy_engine::Registry;
use policy_engine::config::{AccessLogConfig, LogFormat, load_path};
use policy_engine::engine::Engine;
use policy_engine::engine::snapshot::BuildOptions;
use policy_engine::http::server::{self, ServeOptions};
use policy_engine::observability::access_log::{AccessLog, MemorySink};
use tokio::net::TcpListener;
use tokio::sync::watch;

// ───────────────────────────── mock upstream + LLM ─────────────────────────────

pub type MockBody = UnsyncBoxBody<Bytes, std::io::Error>;

#[derive(Debug, Clone)]
pub struct Recorded {
    pub method: Method,
    pub target: String,
    pub headers: HeaderMap,
    pub body: Bytes,
}

impl Recorded {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|v| v.to_str().ok())
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body).expect("recorded body is JSON")
    }
}

#[derive(Clone, Debug)]
pub enum LlmReply {
    /// `ENHANCED[<the user's prompt>]`
    Enhance,
    Text(String),
    /// Sent as the response body verbatim (for malformed-reply tests).
    Raw(String),
}

#[derive(Clone, Debug)]
pub struct LlmBehavior {
    pub delay: Duration,
    pub status: u16,
    pub reply: LlmReply,
}

impl Default for LlmBehavior {
    fn default() -> Self {
        Self {
            delay: Duration::ZERO,
            status: 200,
            reply: LlmReply::Enhance,
        }
    }
}

#[derive(Clone, Debug)]
pub enum PupReply {
    Caption(String),
    /// `UPSAMPLED[<the prompt>]`
    Upsample,
    /// Sent as the response body verbatim (for malformed-reply tests).
    Raw(String),
}

#[derive(Clone, Debug)]
pub struct PupBehavior {
    pub delay: Duration,
    pub status: u16,
    pub reply: PupReply,
}

impl Default for PupBehavior {
    fn default() -> Self {
        Self {
            delay: Duration::ZERO,
            status: 200,
            reply: PupReply::Upsample,
        }
    }
}

#[derive(Default)]
pub struct MockState {
    pub requests: std::sync::Mutex<Vec<Recorded>>,
    pub llm_requests: std::sync::Mutex<Vec<Recorded>>,
    pub llm_calls: AtomicUsize,
    pub llm: std::sync::Mutex<LlmBehavior>,
    pub pup_requests: std::sync::Mutex<Vec<Recorded>>,
    pub pup: std::sync::Mutex<PupBehavior>,
    /// Set when a streaming response body was dropped before it finished.
    pub stream_cancelled: AtomicBool,
    /// Video-job mock under `/mockvideo/generations` (see `live_stream` tests).
    pub jobs: std::sync::Mutex<std::collections::HashMap<String, Instant>>,
    /// How long a mock job takes to finish, in ms.
    pub job_ms: AtomicUsize,
    /// Highest number of mock jobs that were rendering at the same moment.
    pub peak_jobs: AtomicUsize,
    /// While set, mock jobs finish as `failed`.
    pub jobs_fail: AtomicBool,
    /// Image-job mock under `/mockimage` (same shape as the FLUX.3 klein routes);
    /// picture N is the bytes of a JPEG header followed by `img-N`.
    pub images: std::sync::Mutex<std::collections::HashMap<String, Instant>>,
    /// How long a mock image job takes, in ms.
    pub image_ms: AtomicUsize,
    /// While set, every image request answers 503.
    pub images_down: AtomicBool,
    /// While set, finished images are served as text instead of a picture.
    pub images_bad: AtomicBool,
}

impl MockState {
    pub fn set_llm(&self, behavior: LlmBehavior) {
        *self.llm.lock().unwrap() = behavior;
    }

    pub fn set_pup(&self, behavior: PupBehavior) {
        *self.pup.lock().unwrap() = behavior;
    }

    pub fn pup_call_count(&self) -> usize {
        self.pup_requests.lock().unwrap().len()
    }

    pub fn last_pup(&self) -> Recorded {
        self.pup_requests
            .lock()
            .unwrap()
            .last()
            .cloned()
            .expect("no PUP request was recorded")
    }

    pub fn upstream_requests(&self) -> Vec<Recorded> {
        self.requests.lock().unwrap().clone()
    }

    pub fn last_upstream(&self) -> Recorded {
        self.requests
            .lock()
            .unwrap()
            .last()
            .cloned()
            .expect("no upstream request was recorded")
    }

    pub fn llm_call_count(&self) -> usize {
        self.llm_calls.load(Ordering::SeqCst)
    }

    pub fn last_llm(&self) -> Recorded {
        self.llm_requests
            .lock()
            .unwrap()
            .last()
            .cloned()
            .expect("no LLM request was recorded")
    }
}

#[derive(Clone)]
pub struct Mock {
    pub addr: SocketAddr,
    pub state: Arc<MockState>,
}

pub fn text_response(status: u16, body: impl Into<Bytes>) -> Response<MockBody> {
    let mut resp = Response::new(
        Full::new(body.into())
            .map_err(|n| match n {})
            .boxed_unsync(),
    );
    *resp.status_mut() = StatusCode::from_u16(status).unwrap();
    resp
}

fn json_response(status: u16, value: serde_json::Value) -> Response<MockBody> {
    let mut resp = text_response(status, serde_json::to_vec(&value).unwrap());
    resp.headers_mut()
        .insert("content-type", HeaderValue::from_static("application/json"));
    resp
}

fn query_param(target: &str, key: &str) -> Option<String> {
    let q = target.split_once('?')?.1;
    q.split('&')
        .find_map(|kv| kv.strip_prefix(&format!("{key}=")).map(str::to_string))
}

/// Flags the mock when its response body is dropped before the stream ended.
struct CancelGuard {
    state: Arc<MockState>,
    finished: bool,
}

impl CancelGuard {
    fn finish(&mut self) {
        self.finished = true;
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.state.stream_cancelled.store(true, Ordering::SeqCst);
        }
    }
}

fn streaming_response(
    state: Arc<MockState>,
    content_type: &'static str,
    chunks: usize,
    delay: Duration,
    make: impl Fn(usize) -> Bytes + Send + 'static,
    stall_after: Option<usize>,
) -> Response<MockBody> {
    let guard = CancelGuard {
        state,
        finished: false,
    };
    let frames = stream::unfold(
        (0usize, guard, make),
        move |(i, mut guard, make)| async move {
            if i >= chunks {
                guard.finish();
                return None;
            }
            if stall_after == Some(i) {
                tokio::time::sleep(Duration::from_secs(3600)).await;
            }
            if i > 0 {
                tokio::time::sleep(delay).await;
            }
            let frame: Result<Frame<Bytes>, std::io::Error> = Ok(Frame::data(make(i)));
            Some((frame, (i + 1, guard, make)))
        },
    );
    let mut resp = Response::new(StreamBody::new(frames).boxed_unsync());
    resp.headers_mut()
        .insert("content-type", HeaderValue::from_static(content_type));
    resp
}

async fn mock_handle(
    state: Arc<MockState>,
    req: Request<Incoming>,
) -> Result<Response<MockBody>, Infallible> {
    let (parts, body) = req.into_parts();
    let target = parts
        .uri
        .path_and_query()
        .map(|p| p.as_str().to_string())
        .unwrap_or_default();
    let path = parts.uri.path().to_string();

    // Streaming endpoints do not need the request body.
    match path.as_str() {
        "/sse" => {
            let n: usize = query_param(&target, "n")
                .and_then(|v| v.parse().ok())
                .unwrap_or(5);
            let ms: u64 = query_param(&target, "ms")
                .and_then(|v| v.parse().ok())
                .unwrap_or(100);
            return Ok(streaming_response(
                state,
                "text/event-stream",
                n,
                Duration::from_millis(ms),
                |i| Bytes::from(format!("data: event-{i}\n\n")),
                None,
            ));
        }
        "/stream" => {
            let chunks: usize = query_param(&target, "chunks")
                .and_then(|v| v.parse().ok())
                .unwrap_or(10);
            let size: usize = query_param(&target, "size")
                .and_then(|v| v.parse().ok())
                .unwrap_or(1024);
            let ms: u64 = query_param(&target, "ms")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            return Ok(streaming_response(
                state,
                "application/octet-stream",
                chunks,
                Duration::from_millis(ms),
                move |i| Bytes::from(vec![b'a' + (i % 26) as u8; size]),
                None,
            ));
        }
        "/forever" => {
            return Ok(streaming_response(
                state,
                "text/event-stream",
                usize::MAX,
                Duration::from_millis(50),
                |i| Bytes::from(format!("data: {i}\n\n")),
                None,
            ));
        }
        "/stall" => {
            // One chunk, then silence.
            return Ok(streaming_response(
                state,
                "application/octet-stream",
                10,
                Duration::from_millis(10),
                |_| Bytes::from_static(b"first"),
                Some(1),
            ));
        }
        "/hang" => {
            tokio::time::sleep(Duration::from_secs(3600)).await;
            return Ok(text_response(200, "late"));
        }
        _ => {}
    }

    let body = body
        .collect()
        .await
        .map(|c| c.to_bytes())
        .unwrap_or_default();
    let recorded = Recorded {
        method: parts.method.clone(),
        target: target.clone(),
        headers: parts.headers.clone(),
        body,
    };

    if path == "/v1/flux3/upsample" {
        state.pup_requests.lock().unwrap().push(recorded.clone());
        let behavior = state.pup.lock().unwrap().clone();
        if !behavior.delay.is_zero() {
            tokio::time::sleep(behavior.delay).await;
        }
        let request: serde_json::Value = serde_json::from_slice(&recorded.body).unwrap_or_default();
        let caption = match &behavior.reply {
            PupReply::Caption(c) => c.clone(),
            PupReply::Upsample => format!(
                "UPSAMPLED[{}]",
                request["prompt"].as_str().unwrap_or_default()
            ),
            PupReply::Raw(raw) => return Ok(text_response(behavior.status, raw.clone())),
        };
        if behavior.status != 200 {
            return Ok(json_response(
                behavior.status,
                serde_json::json!({"error": "mock failure"}),
            ));
        }
        return Ok(json_response(200, serde_json::json!({"caption": caption})));
    }

    if path == "/v1/chat/completions" {
        state.llm_calls.fetch_add(1, Ordering::SeqCst);
        state.llm_requests.lock().unwrap().push(recorded.clone());
        let behavior = state.llm.lock().unwrap().clone();
        if !behavior.delay.is_zero() {
            tokio::time::sleep(behavior.delay).await;
        }
        let request: serde_json::Value = serde_json::from_slice(&recorded.body).unwrap_or_default();
        let content = match &behavior.reply {
            LlmReply::Enhance => {
                let user = request["messages"][1]["content"]
                    .as_str()
                    .unwrap_or_default();
                let prompt = user
                    .split_once("<user_prompt>\n")
                    .and_then(|(_, rest)| rest.rsplit_once("\n</user_prompt>"))
                    .map(|(p, _)| p)
                    .unwrap_or(user);
                format!("ENHANCED[{prompt}]")
            }
            LlmReply::Text(t) => t.clone(),
            LlmReply::Raw(raw) => return Ok(text_response(behavior.status, raw.clone())),
        };
        if behavior.status != 200 {
            return Ok(json_response(
                behavior.status,
                serde_json::json!({"error": {"message": "mock failure"}}),
            ));
        }
        return Ok(json_response(
            200,
            serde_json::json!({
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "model": request["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }),
        ));
    }

    state.requests.lock().unwrap().push(recorded.clone());

    if let Some(rest) = path.strip_prefix("/mockimage/") {
        if state.images_down.load(Ordering::SeqCst) {
            return Ok(text_response(503, "image model down"));
        }
        let delay = Duration::from_millis(state.image_ms.load(Ordering::SeqCst) as u64);
        if rest == "generations" && parts.method == Method::POST {
            let mut images = state.images.lock().unwrap();
            let id = format!("img-{}", images.len());
            images.insert(id.clone(), Instant::now());
            return Ok(json_response(
                202,
                serde_json::json!({"id": id, "status": "queued"}),
            ));
        }
        let rest = rest.strip_prefix("jobs/").unwrap_or(rest);
        let (id, tail) = rest.split_once('/').unwrap_or((rest, ""));
        let started = state.images.lock().unwrap().get(id).copied();
        let Some(started) = started else {
            return Ok(text_response(404, "no such image job"));
        };
        let done = started.elapsed() >= delay;
        return Ok(match tail {
            "" => {
                let status = if done { "completed" } else { "in_progress" };
                json_response(200, serde_json::json!({"id": id, "status": status}))
            }
            "content/0" if done => {
                let mut bytes = vec![0xFF, 0xD8, 0xFF];
                bytes.extend_from_slice(id.as_bytes());
                let mut r = text_response(200, bytes);
                let kind = if state.images_bad.load(Ordering::SeqCst) {
                    "text/plain"
                } else {
                    "image/jpeg"
                };
                r.headers_mut()
                    .insert("content-type", HeaderValue::from_static(kind));
                r
            }
            _ => text_response(409, "not completed"),
        });
    }

    if let Some(rest) = path.strip_prefix("/mockvideo/generations") {
        let delay = Duration::from_millis(state.job_ms.load(Ordering::SeqCst) as u64);
        let rest = rest.trim_matches('/');
        if (rest.is_empty() || rest == "i2v") && parts.method == Method::POST {
            let mut jobs = state.jobs.lock().unwrap();
            let id = format!("job-{}", jobs.len());
            jobs.insert(id.clone(), Instant::now());
            let running = jobs.values().filter(|t| t.elapsed() < delay).count();
            state.peak_jobs.fetch_max(running, Ordering::SeqCst);
            return Ok(json_response(
                202,
                serde_json::json!({"id": id, "status": "queued"}),
            ));
        }
        let (id, tail) = rest.split_once('/').unwrap_or((rest, ""));
        let started = state.jobs.lock().unwrap().get(id).copied();
        let Some(started) = started else {
            return Ok(text_response(404, "no such job"));
        };
        let done = started.elapsed() >= delay;
        return Ok(match tail {
            "" => {
                let status = match (done, state.jobs_fail.load(Ordering::SeqCst)) {
                    (false, _) => "in_progress",
                    (true, true) => "failed",
                    (true, false) => "completed",
                };
                json_response(200, serde_json::json!({"id": id, "status": status}))
            }
            "download" if done => {
                let mut r = text_response(200, format!("MP4DATA-{id}"));
                r.headers_mut()
                    .insert("content-type", HeaderValue::from_static("video/mp4"));
                r
            }
            "cancel" => json_response(200, serde_json::json!({"id": id, "status": "cancelled"})),
            _ => text_response(409, "not completed"),
        });
    }

    if let Some(code) = path
        .strip_prefix("/status/")
        .and_then(|c| c.parse::<u16>().ok())
    {
        return Ok(text_response(code, format!("status {code}")));
    }
    if path == "/slow" {
        let ms: u64 = query_param(&target, "ms")
            .and_then(|v| v.parse().ok())
            .unwrap_or(500);
        tokio::time::sleep(Duration::from_millis(ms)).await;
    }
    if path == "/hop" {
        // Hop-by-hop response headers the proxy must not relay.
        let mut resp = text_response(200, "hop");
        resp.headers_mut()
            .insert("keep-alive", HeaderValue::from_static("timeout=5"));
        resp.headers_mut()
            .insert("x-secret-hop", HeaderValue::from_static("leak"));
        resp.headers_mut()
            .insert("connection", HeaderValue::from_static("x-secret-hop"));
        resp.headers_mut().insert(
            "x-policy-prompt-enhanced",
            HeaderValue::from_static("forged-by-upstream"),
        );
        resp.headers_mut()
            .insert("x-custom", HeaderValue::from_static("kept"));
        return Ok(resp);
    }

    let mut resp = json_response(
        200,
        serde_json::json!({
            "ok": true,
            "method": recorded.method.as_str(),
            "target": recorded.target,
            "body_len": recorded.body.len(),
        }),
    );
    resp.headers_mut()
        .insert("x-upstream", HeaderValue::from_static("mock"));
    Ok(resp)
}

pub async fn start_mock() -> Mock {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::new(MockState::default());
    let shared = state.clone();
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                continue;
            };
            let state = shared.clone();
            tokio::spawn(async move {
                let svc = service_fn(move |req| mock_handle(state.clone(), req));
                let _ = hyper::server::conn::http1::Builder::new()
                    .serve_connection(TokioIo::new(stream), svc)
                    .await;
            });
        }
    });
    Mock { addr, state }
}

// ───────────────────────────────── harness ─────────────────────────────────────

#[derive(Default)]
pub struct HarnessBuilder {
    server: String,
    upstream: String,
    llm: String,
    top: String,
    policies: String,
    registry: Option<Registry>,
    unreachable_upstream: bool,
    no_default_upstream: bool,
    files: Vec<(String, String)>,
}

fn indent(block: &str, spaces: usize) -> String {
    block
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| format!("{}{l}\n", " ".repeat(spaces)))
        .collect()
}

impl HarnessBuilder {
    /// Extra lines under `server:`.
    pub fn server(mut self, yaml: &str) -> Self {
        self.server = yaml.to_string();
        self
    }
    /// Extra lines under `upstreams.media:`.
    pub fn upstream(mut self, yaml: &str) -> Self {
        self.upstream = yaml.to_string();
        self
    }
    /// Extra lines under `llms.enhancer:`.
    pub fn llm(mut self, yaml: &str) -> Self {
        self.llm = yaml.to_string();
        self
    }
    /// Extra top-level keys.
    pub fn top(mut self, yaml: &str) -> Self {
        self.top = yaml.to_string();
        self
    }
    /// A `policies:` block (with its header).
    pub fn policies(mut self, yaml: &str) -> Self {
        self.policies = yaml.to_string();
        self
    }
    pub fn registry(mut self, registry: Registry) -> Self {
        self.registry = Some(registry);
        self
    }
    /// Point `upstreams.media` at a port nothing listens on.
    pub fn dead_upstream(mut self) -> Self {
        self.unreachable_upstream = true;
        self
    }
    /// A file to create (relative to the config directory) before the engine starts.
    pub fn file(mut self, path: &str, content: &str) -> Self {
        self.files.push((path.to_string(), content.to_string()));
        self
    }
    /// Leave `default_upstream` unset, so only policies can route.
    pub fn no_default_upstream(mut self) -> Self {
        self.no_default_upstream = true;
        self
    }

    pub fn config_text(&self, mock: SocketAddr) -> String {
        let upstream_addr = if self.unreachable_upstream {
            "127.0.0.1:9".to_string()
        } else {
            mock.to_string()
        };
        format!(
            "server:\n  listen: 127.0.0.1:0\n  admin_listen: null\n{server}\
             upstreams:\n  media:\n    url: http://{upstream_addr}\n{upstream}\
             {default_upstream}\
             llms:\n  enhancer:\n    url: http://{mock}/v1/chat/completions\n    model: test-model\n{llm}\
             {top}\n{policies}\n",
            default_upstream = if self.no_default_upstream {
                ""
            } else {
                "default_upstream: media\n"
            },
            server = indent(&self.server, 2),
            upstream = indent(&self.upstream, 4),
            llm = indent(&self.llm, 4),
            top = self.top,
            policies = self.policies.replace("MOCK_ADDR", &mock.to_string()),
        )
    }

    pub async fn start(self) -> Harness {
        let mock = start_mock().await;
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("policy-engine.yml");
        std::fs::write(&config_path, self.config_text(mock.addr)).unwrap();
        for (rel, content) in &self.files {
            let path = dir.path().join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, content).unwrap();
        }

        let sink = Arc::new(MemorySink::default());
        let access = AccessLog::new(&AccessLogConfig::default(), &LogFormat::Json, sink.clone());
        let loaded =
            load_path(&config_path).unwrap_or_else(|e| panic!("test config rejected: {e}"));
        let max_header = loaded.config.server.max_header_bytes.as_usize();
        let header_timeout = loaded.config.server.header_read_timeout.0;
        let registry = self.registry.unwrap_or_else(Registry::with_builtins);
        let engine = Engine::new(
            loaded,
            Some(config_path.clone()),
            registry,
            access,
            BuildOptions::default(),
        )
        .unwrap_or_else(|e| panic!("test config failed to build: {e}"));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (stop, stopped) = watch::channel(false);
        let serving = engine.clone();
        tokio::spawn(async move {
            let mut rx = stopped;
            let _ = server::serve(
                serving,
                listener,
                ServeOptions {
                    header_read_timeout: header_timeout,
                    max_header_bytes: max_header,
                    graceful_shutdown: Duration::from_secs(1),
                },
                async move {
                    let _ = rx.wait_for(|s| *s).await;
                },
            )
            .await;
        });

        Harness {
            addr,
            engine,
            log: sink,
            mock,
            config_path,
            _dir: dir,
            _stop: stop,
        }
    }
}

pub struct Harness {
    pub addr: SocketAddr,
    pub engine: Arc<Engine>,
    pub log: Arc<MemorySink>,
    pub mock: Mock,
    pub config_path: std::path::PathBuf,
    _dir: tempfile::TempDir,
    _stop: watch::Sender<bool>,
}

impl Harness {
    pub fn builder() -> HarnessBuilder {
        HarnessBuilder::default()
    }

    /// Default config plus the given `policies:` block.
    pub async fn with_policies(policies: &str) -> Harness {
        Self::builder().policies(policies).start().await
    }

    pub async fn request(
        &self,
        method: &str,
        target: &str,
        headers: &[(&str, &str)],
        body: impl Into<Bytes>,
    ) -> Resp {
        call(self.addr, method, target, headers, body).await
    }

    pub async fn get(&self, target: &str) -> Resp {
        self.request("GET", target, &[], Bytes::new()).await
    }

    pub async fn post_json(&self, target: &str, body: &str) -> Resp {
        self.request(
            "POST",
            target,
            &[("content-type", "application/json")],
            body.to_string(),
        )
        .await
    }

    /// The access-log lines written so far, parsed.
    pub fn access_lines(&self) -> Vec<serde_json::Value> {
        self.log
            .lines()
            .iter()
            .map(|l| serde_json::from_str(l).expect("access log line is JSON"))
            .collect()
    }

    /// Wait for `n` access-log lines (they are written when the response body ends).
    pub async fn wait_for_access_lines(&self, n: usize) -> Vec<serde_json::Value> {
        for _ in 0..100 {
            let lines = self.access_lines();
            if lines.len() >= n {
                return lines;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("expected {n} access log lines, got {:?}", self.log.lines());
    }

    pub fn rewrite_config(&self, text: &str) {
        std::fs::write(&self.config_path, text).unwrap();
    }
}

// ─────────────────────────────────── client ───────────────────────────────────

pub struct Resp {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Bytes,
}

impl Resp {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|v| v.to_str().ok())
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "body is not JSON ({e}): {:?}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }

    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

fn build_request(
    addr: SocketAddr,
    method: &str,
    target: &str,
    headers: &[(&str, &str)],
    body: Bytes,
) -> Request<Full<Bytes>> {
    let mut builder = Request::builder()
        .method(method)
        .uri(format!("http://{addr}{target}"));
    for (k, v) in headers {
        builder = builder.header(
            HeaderName::try_from(*k).unwrap(),
            HeaderValue::from_str(v).unwrap(),
        );
    }
    builder.body(Full::new(body)).unwrap()
}

pub async fn call(
    addr: SocketAddr,
    method: &str,
    target: &str,
    headers: &[(&str, &str)],
    body: impl Into<Bytes>,
) -> Resp {
    let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();
    let resp = client
        .request(build_request(addr, method, target, headers, body.into()))
        .await
        .unwrap_or_else(|e| panic!("{method} {target} failed: {e}"));
    let (parts, body) = resp.into_parts();
    let body = body
        .collect()
        .await
        .map(|c| c.to_bytes())
        .unwrap_or_default();
    Resp {
        status: parts.status,
        headers: parts.headers,
        body,
    }
}

/// Send a request and hand back the live body so a test can watch chunks arrive.
pub async fn call_streaming(
    addr: SocketAddr,
    method: &str,
    target: &str,
    headers: &[(&str, &str)],
) -> (StatusCode, HeaderMap, Incoming) {
    let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();
    let resp = client
        .request(build_request(addr, method, target, headers, Bytes::new()))
        .await
        .unwrap_or_else(|e| panic!("{method} {target} failed: {e}"));
    let (parts, body) = resp.into_parts();
    (parts.status, parts.headers, body)
}

/// Read data chunks with the time each arrived, relative to `start`.
pub async fn timed_chunks(mut body: Incoming, start: Instant) -> Vec<(Duration, Bytes)> {
    let mut out = Vec::new();
    while let Some(frame) = body.frame().await {
        match frame {
            Ok(f) => {
                if let Ok(data) = f.into_data() {
                    out.push((start.elapsed(), data));
                }
            }
            Err(_) => break,
        }
    }
    out
}

/// A T2V request body in the media server's shape.
pub fn t2v(prompt: &str) -> String {
    serde_json::json!({"prompt": prompt, "num_inference_steps": 12, "seed": 7}).to_string()
}

/// The standard video-enhancement policy; `extra_with` is appended inside `with: {…}`.
pub fn video_policy(extra_with: &str) -> String {
    format!(
        r#"
policies:
  - name: video-enhance
    match:
      method: POST
      path: [/v1/videos/generations, /v1/videos/generations/i2v, /v1/videos]
      content_type: json
    request:
      - stage: prompt_enhancer
        with: {{ llm: enhancer, style: video {extra_with} }}
"#
    )
}
