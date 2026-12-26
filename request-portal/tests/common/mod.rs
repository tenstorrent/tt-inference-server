// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Test harness: the real sender and the real processor on an in-process bus,
//! talking over real sockets to a programmable mock inference server.
//!
//! ```ignore
//! let h = Harness::builder().topics("{ image: { upstream: mock } }").start().await;
//! let r = h.post("/v1/images/generations", r#"{"prompt":"cat"}"#).await;
//! ```
//!
//! The mock inference server answers through a closure, so a test says what
//! the server does (`Answer::ok(..)`, `.status(503)`, `.delay(..)`) and then
//! looks at what it was sent (`mock.seen()`).

#![allow(dead_code)]

use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use bytes::Bytes;
use http::{HeaderMap, HeaderName, HeaderValue, Method, Request, StatusCode};
use http_body::Frame;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto;
use request_portal::bus::Bus;
use request_portal::bus::memory::MemoryBus;
use request_portal::config::Mode;
use request_portal::config::loader::parse_with_env;
use request_portal::config::model::Config;
use request_portal::http::server::{self, ServeOptions};
use request_portal::lifecycle::wait_stop;
use request_portal::observability::metrics::Metrics;
use request_portal::processor::Processor;
use request_portal::sender::{self, Sender, Started};
use tokio::net::TcpListener;
use tokio::sync::{Notify, watch};
use tokio::task::JoinHandle;

// ------------------------------------------------------ mock inference server

/// What the mock inference server was asked.
#[derive(Debug, Clone)]
pub struct Seen {
    pub method: Method,
    /// Path and query, as received.
    pub target: String,
    pub headers: HeaderMap,
    pub body: Bytes,
}

/// What it answers.
#[derive(Debug, Clone)]
pub struct Answer {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Bytes,
    pub delay: Duration,
}

impl Answer {
    pub fn ok(body: impl Into<Bytes>) -> Self {
        Self::status(200, body)
    }

    pub fn status(status: u16, body: impl Into<Bytes>) -> Self {
        Self {
            status,
            headers: vec![("content-type".into(), "application/json".into())],
            body: body.into(),
            delay: Duration::ZERO,
        }
    }

    pub fn delay(mut self, d: Duration) -> Self {
        self.delay = d;
        self
    }

    pub fn header(mut self, k: &str, v: &str) -> Self {
        self.headers.push((k.into(), v.into()));
        self
    }
}

type Script = dyn Fn(&Seen) -> Answer + Send + Sync;

pub struct MockInference {
    pub addr: SocketAddr,
    pub calls: Arc<AtomicUsize>,
    pub max_concurrent: Arc<AtomicUsize>,
    seen: Arc<Mutex<Vec<Seen>>>,
    task: JoinHandle<()>,
}

impl MockInference {
    pub async fn start<F>(script: F) -> Self
    where
        F: Fn(&Seen) -> Answer + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let script: Arc<Script> = Arc::new(script);
        let calls = Arc::new(AtomicUsize::new(0));
        let current = Arc::new(AtomicUsize::new(0));
        let max_concurrent = Arc::new(AtomicUsize::new(0));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let task = {
            let (calls, current, max, seen) = (
                calls.clone(),
                current.clone(),
                max_concurrent.clone(),
                seen.clone(),
            );
            tokio::spawn(async move {
                loop {
                    let Ok((stream, _)) = listener.accept().await else {
                        return;
                    };
                    let (script, calls, current, max, seen) = (
                        script.clone(),
                        calls.clone(),
                        current.clone(),
                        max.clone(),
                        seen.clone(),
                    );
                    tokio::spawn(async move {
                        let service = service_fn(move |req: Request<Incoming>| {
                            let (script, calls, current, max, seen) = (
                                script.clone(),
                                calls.clone(),
                                current.clone(),
                                max.clone(),
                                seen.clone(),
                            );
                            async move {
                                let (parts, body) = req.into_parts();
                                let body = body
                                    .collect()
                                    .await
                                    .map(|b| b.to_bytes())
                                    .unwrap_or_default();
                                let request = Seen {
                                    method: parts.method,
                                    target: parts
                                        .uri
                                        .path_and_query()
                                        .map(|p| p.to_string())
                                        .unwrap_or_default(),
                                    headers: parts.headers,
                                    body,
                                };
                                calls.fetch_add(1, Ordering::SeqCst);
                                let now = current.fetch_add(1, Ordering::SeqCst) + 1;
                                max.fetch_max(now, Ordering::SeqCst);
                                let answer = script(&request);
                                seen.lock().unwrap().push(request);
                                if !answer.delay.is_zero() {
                                    tokio::time::sleep(answer.delay).await;
                                }
                                current.fetch_sub(1, Ordering::SeqCst);
                                let mut resp = http::Response::new(Full::new(answer.body));
                                *resp.status_mut() = StatusCode::from_u16(answer.status).unwrap();
                                for (k, v) in answer.headers {
                                    resp.headers_mut().append(
                                        HeaderName::try_from(k).unwrap(),
                                        HeaderValue::try_from(v).unwrap(),
                                    );
                                }
                                Ok::<_, std::convert::Infallible>(resp)
                            }
                        });
                        let _ = auto::Builder::new(TokioExecutor::new())
                            .serve_connection(TokioIo::new(stream), service)
                            .await;
                    });
                }
            })
        };
        Self {
            addr,
            calls,
            max_concurrent,
            seen,
            task,
        }
    }

    /// Echoes the request body back.
    pub async fn echo() -> Self {
        Self::start(|req| Answer::ok(req.body.clone())).await
    }

    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }

    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl Drop for MockInference {
    fn drop(&mut self) {
        self.task.abort();
    }
}

// ------------------------------------------- mock generations job server

/// One job accepted by [`MockJobServer`]. Execution continues even if the
/// processor HTTP connection drops.
#[derive(Debug, Clone)]
pub struct AcceptedJob {
    pub job_id: String,
    pub portal_id: String,
    completed: Arc<AtomicBool>,
}

impl AcceptedJob {
    pub fn completed(&self) -> bool {
        self.completed.load(Ordering::SeqCst)
    }
}

/// A stand-in for the generations API: each POST is accepted as a new job
/// with its own UUID, and the HTTP call returns 202 without waiting for the
/// simulated execution to finish.
///
/// The first accepted job can hold its 202 until [`MockJobServer::release`],
/// so a test can kill a processor after the job exists and before the portal
/// sees the submit response. Execution of that first job can be held
/// separately until [`MockJobServer::release_execution`], so the accept
/// window stays open even if processor startup is slow.
pub struct MockJobServer {
    pub addr: SocketAddr,
    jobs: Arc<Mutex<Vec<AcceptedJob>>>,
    hold_first: bool,
    hold_first_execution: bool,
    release: Arc<Notify>,
    execution_release: Arc<Notify>,
    task: JoinHandle<()>,
}

impl MockJobServer {
    pub async fn start(execution: Duration, hold_first: bool, hold_first_execution: bool) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let jobs = Arc::new(Mutex::new(Vec::new()));
        let release = Arc::new(Notify::new());
        let execution_release = Arc::new(Notify::new());
        let task = {
            let (jobs, release, execution_release) =
                (jobs.clone(), release.clone(), execution_release.clone());
            tokio::spawn(async move {
                loop {
                    let Ok((stream, _)) = listener.accept().await else {
                        return;
                    };
                    let (jobs, release, execution_release) =
                        (jobs.clone(), release.clone(), execution_release.clone());
                    tokio::spawn(async move {
                        let service = service_fn(move |req: Request<Incoming>| {
                            let (jobs, release, execution_release) =
                                (jobs.clone(), release.clone(), execution_release.clone());
                            async move {
                                let (parts, body) = req.into_parts();
                                let _ = body.collect().await;
                                if parts.method != Method::POST {
                                    let mut resp =
                                        http::Response::new(Full::new(Bytes::from_static(b"{}")));
                                    *resp.status_mut() = StatusCode::NOT_FOUND;
                                    return Ok::<_, std::convert::Infallible>(resp);
                                }
                                let portal_id = parts
                                    .headers
                                    .get("x-portal-id")
                                    .and_then(|v| v.to_str().ok())
                                    .unwrap_or_default()
                                    .to_string();
                                let completed = Arc::new(AtomicBool::new(false));
                                let job = AcceptedJob {
                                    job_id: uuid::Uuid::now_v7().to_string(),
                                    portal_id,
                                    completed: completed.clone(),
                                };
                                let first = {
                                    let mut held = jobs.lock().unwrap();
                                    held.push(job.clone());
                                    held.len() == 1
                                };
                                tokio::spawn({
                                    let completed = completed.clone();
                                    let execution_release = execution_release.clone();
                                    async move {
                                        if hold_first_execution && first {
                                            execution_release.notified().await;
                                        }
                                        tokio::time::sleep(execution).await;
                                        completed.store(true, Ordering::SeqCst);
                                    }
                                });
                                if hold_first && first {
                                    // notify_one stores a permit, so release()
                                    // before this wait still unblocks the handler.
                                    release.notified().await;
                                }
                                let payload = serde_json::json!({
                                    "id": job.job_id,
                                    "status": "queued",
                                    "portal_id": job.portal_id,
                                });
                                let mut resp = http::Response::new(Full::new(Bytes::from(
                                    serde_json::to_vec(&payload).unwrap(),
                                )));
                                *resp.status_mut() = StatusCode::ACCEPTED;
                                resp.headers_mut().insert(
                                    http::header::CONTENT_TYPE,
                                    HeaderValue::from_static("application/json"),
                                );
                                Ok(resp)
                            }
                        });
                        let _ = auto::Builder::new(TokioExecutor::new())
                            .serve_connection(TokioIo::new(stream), service)
                            .await;
                    });
                }
            })
        };
        Self {
            addr,
            jobs,
            hold_first,
            hold_first_execution,
            release,
            execution_release,
            task,
        }
    }

    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn jobs(&self) -> Vec<AcceptedJob> {
        self.jobs.lock().unwrap().clone()
    }

    pub fn release(&self) {
        if self.hold_first {
            self.release.notify_one();
        }
    }

    pub fn release_execution(&self) {
        if self.hold_first_execution {
            self.execution_release.notify_one();
        }
    }
}

impl Drop for MockJobServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

// ------------------------------------------------------------- http client

#[derive(Debug)]
pub struct Reply {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Bytes,
}

impl Reply {
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("not JSON ({e}): {}", self.text()))
    }

    pub fn header(&self, name: &str) -> &str {
        self.headers
            .get(name)
            .unwrap_or_else(|| panic!("no {name} header in {:?}", self.headers))
            .to_str()
            .unwrap()
    }
}

fn client() -> &'static Client<HttpConnector, Full<Bytes>> {
    static C: OnceLock<Client<HttpConnector, Full<Bytes>>> = OnceLock::new();
    C.get_or_init(|| Client::builder(TokioExecutor::new()).build_http())
}

pub async fn send(
    base: &str,
    method: &str,
    target: &str,
    headers: &[(&str, &str)],
    body: impl Into<Bytes>,
) -> Reply {
    let mut req = Request::builder()
        .method(method)
        .uri(format!("{base}{target}"))
        .body(Full::new(body.into()))
        .unwrap();
    for (k, v) in headers {
        req.headers_mut().append(
            HeaderName::try_from(*k).unwrap(),
            HeaderValue::try_from(*v).unwrap(),
        );
    }
    let resp = tokio::time::timeout(Duration::from_secs(30), client().request(req))
        .await
        .expect("the request hung")
        .expect("the request failed");
    let (parts, body) = resp.into_parts();
    Reply {
        status: parts.status,
        headers: parts.headers,
        body: body.collect().await.unwrap().to_bytes(),
    }
}

// ------------------------------------------------------ uploads fed by hand

/// A request body the test feeds piece by piece.
struct Pieces(tokio::sync::mpsc::Receiver<Bytes>);

impl http_body::Body for Pieces {
    type Data = Bytes;
    type Error = std::convert::Infallible;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        self.0
            .poll_recv(cx)
            .map(|piece| piece.map(|b| Ok(Frame::data(b))))
    }
}

/// A request whose body the test sends in pieces, so it can look at what the
/// sender does while an upload is half-way. Without a declared length the body
/// goes out chunked.
pub struct Upload {
    pieces: Option<tokio::sync::mpsc::Sender<Bytes>>,
    reply: JoinHandle<Reply>,
}

/// Start a `POST` to `target`. `declared` is the `Content-Length` to announce.
pub fn upload(base: &str, target: &str, declared: Option<usize>) -> Upload {
    let (pieces, rx) = tokio::sync::mpsc::channel(64);
    let mut req = Request::builder()
        .method("POST")
        .uri(format!("{base}{target}"))
        .header("content-type", "application/json");
    if let Some(n) = declared {
        req = req.header("content-length", n);
    }
    let req = req.body(Pieces(rx)).unwrap();
    // A client of its own: its own connection, not one from a shared pool.
    let client = Client::builder(TokioExecutor::new()).build_http::<Pieces>();
    let reply = tokio::spawn(async move {
        let resp = tokio::time::timeout(Duration::from_secs(30), client.request(req))
            .await
            .expect("the upload hung")
            .expect("the upload failed");
        let (parts, body) = resp.into_parts();
        Reply {
            status: parts.status,
            headers: parts.headers,
            body: body.collect().await.unwrap().to_bytes(),
        }
    });
    Upload {
        pieces: Some(pieces),
        reply,
    }
}

impl Upload {
    /// The next piece of the body.
    pub async fn send(&self, piece: impl Into<Bytes>) {
        self.pieces
            .as_ref()
            .expect("the body is finished")
            .send(piece.into())
            .await
            .expect("the upload is no longer being sent");
    }

    /// End the body and wait for the answer.
    pub async fn finish(mut self) -> Reply {
        self.pieces.take();
        self.reply.await.unwrap()
    }

    /// The client goes away in the middle of the body.
    pub fn abandon(self) {
        self.reply.abort();
    }
}

// ------------------------------------------------------------------ harness

pub struct HarnessBuilder {
    topics: String,
    routes: String,
    upstreams: String,
    sender: String,
    processor: String,
    completions: String,
    processors: usize,
    mock: Option<MockInference>,
}

impl HarnessBuilder {
    /// The value of `topics:` (flow-style YAML).
    pub fn topics(mut self, v: &str) -> Self {
        self.topics = v.into();
        self
    }

    pub fn routes(mut self, v: &str) -> Self {
        self.routes = v.into();
        self
    }

    /// `{mock}` is replaced by the mock inference server's URL.
    pub fn upstreams(mut self, v: &str) -> Self {
        self.upstreams = v.into();
        self
    }

    pub fn sender(mut self, v: &str) -> Self {
        self.sender = v.into();
        self
    }

    pub fn processor(mut self, v: &str) -> Self {
        self.processor = v.into();
        self
    }

    pub fn completions(mut self, v: &str) -> Self {
        self.completions = v.into();
        self
    }

    /// Processor instances started with the harness (0 = none: start them later).
    pub fn processors(mut self, n: usize) -> Self {
        self.processors = n;
        self
    }

    pub fn mock(mut self, m: MockInference) -> Self {
        self.mock = Some(m);
        self
    }

    pub async fn start(self) -> Harness {
        let mock = match self.mock {
            Some(m) => m,
            None => MockInference::echo().await,
        };
        let yaml = format!(
            "version: 1\nkafka: {{ brokers: 'memory:0' }}\ncompletions: {}\ntopics: {}\nroutes: {}\nupstreams: {}\nsender: {}\nprocessor: {}\n",
            self.completions,
            self.topics,
            self.routes,
            self.upstreams.replace("{mock}", &mock.url()),
            self.sender,
            self.processor,
        );
        let config = parse_with_env(&yaml, Path::new("test.yml"), Mode::Both, &|_| None)
            .unwrap_or_else(|e| panic!("bad test config: {e}\n{yaml}"));
        Harness::boot(config, mock, self.processors).await
    }
}

pub struct Harness {
    pub config: Config,
    pub bus: MemoryBus,
    pub metrics: Metrics,
    pub sender: Arc<Sender>,
    pub base: String,
    pub mock: MockInference,
    stop_accept: watch::Sender<bool>,
    stop_pump: watch::Sender<bool>,
    stop_processors: watch::Sender<bool>,
    server: Option<JoinHandle<std::io::Result<()>>>,
    pump: Option<JoinHandle<()>>,
    processors: Vec<JoinHandle<anyhow::Result<()>>>,
    started_processors: usize,
    extra_tasks: Vec<JoinHandle<()>>,
    extra_stops: Vec<watch::Sender<bool>>,
}

/// A second sender on the same bus.
pub struct ExtraSender {
    pub base: String,
    pub sender: Arc<Sender>,
    pub metrics: Metrics,
}

impl Harness {
    pub fn builder() -> HarnessBuilder {
        HarnessBuilder {
            topics: "{ image: { upstream: mock, concurrency: 16 } }".into(),
            routes: "[ { topic: image } ]".into(),
            upstreams: "{ mock: { url: '{mock}' } }".into(),
            sender: "{ request_timeout: 10s, admin_listen: null }".into(),
            processor: "{ admin_listen: null, graceful_shutdown: 5s }".into(),
            completions: "{ partitions: 4 }".into(),
            processors: 1,
            mock: None,
        }
    }

    async fn boot(config: Config, mock: MockInference, processors: usize) -> Self {
        let bus = MemoryBus::new(
            &config.completions.topic,
            config.completions.partitions as usize,
        );
        let metrics = Metrics::new("test");
        let Started {
            sender,
            completions,
            presence,
        } = sender::start(&config, &bus, &metrics, "test-sender")
            .await
            .unwrap();

        let (stop_pump, pump_rx) = watch::channel(false);
        let presence = presence
            .map(|p| tokio::spawn(sender::pump_presence(sender.clone(), p, pump_rx.clone())));
        let pump = tokio::spawn(sender::pump(sender.clone(), completions, pump_rx));

        let listener = server::bind("127.0.0.1:0".parse().unwrap(), false).unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (stop_accept, accept_rx) = watch::channel(false);
        let server = tokio::spawn(server::serve(
            sender.clone(),
            listener,
            ServeOptions {
                header_read_timeout: Duration::from_secs(5),
                max_header_bytes: 64 * 1024,
                graceful_shutdown: Duration::from_secs(5),
            },
            wait_stop(accept_rx),
        ));

        let (stop_processors, _) = watch::channel(false);
        let mut h = Self {
            config,
            bus,
            metrics,
            sender,
            base,
            mock,
            stop_accept,
            stop_pump,
            stop_processors,
            server: Some(server),
            pump: Some(pump),
            processors: Vec::new(),
            started_processors: 0,
            extra_tasks: presence.into_iter().collect(),
            extra_stops: Vec::new(),
        };
        for _ in 0..processors {
            h.start_processor(None).await;
        }
        h
    }

    /// Start another sender instance on the same bus and config.
    pub async fn add_sender(&mut self, instance: &str) -> ExtraSender {
        let metrics = Metrics::new("test");
        let Started {
            sender,
            completions,
            presence,
        } = sender::start(&self.config, &self.bus, &metrics, instance)
            .await
            .unwrap();
        let (stop, rx) = watch::channel(false);
        if let Some(p) = presence {
            self.extra_tasks.push(tokio::spawn(sender::pump_presence(
                sender.clone(),
                p,
                rx.clone(),
            )));
        }
        self.extra_tasks.push(tokio::spawn(sender::pump(
            sender.clone(),
            completions,
            rx.clone(),
        )));
        let listener = server::bind("127.0.0.1:0".parse().unwrap(), false).unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let serving = sender.clone();
        self.extra_tasks.push(tokio::spawn(async move {
            let _ = server::serve(
                serving,
                listener,
                ServeOptions {
                    header_read_timeout: Duration::from_secs(5),
                    max_header_bytes: 64 * 1024,
                    graceful_shutdown: Duration::from_secs(1),
                },
                wait_stop(rx),
            )
            .await;
        }));
        self.extra_stops.push(stop);
        ExtraSender {
            base,
            sender,
            metrics,
        }
    }

    /// Start another processor instance, optionally limited to some topics.
    pub async fn start_processor(&mut self, only: Option<&[String]>) {
        self.started_processors += 1;
        let name = format!("test-processor-{}", self.started_processors);
        let bus: Arc<dyn Bus> = Arc::new(self.bus.clone());
        let processor = Arc::new(
            Processor::start(&self.config, bus, &self.metrics, &name, only)
                .await
                .unwrap(),
        );
        let rx = self.stop_processors.subscribe();
        self.processors
            .push(tokio::spawn(async move { processor.run(rx).await }));
    }

    pub async fn request(
        &self,
        method: &str,
        target: &str,
        headers: &[(&str, &str)],
        body: impl Into<Bytes>,
    ) -> Reply {
        send(&self.base, method, target, headers, body).await
    }

    pub async fn post(&self, target: &str, body: impl Into<Bytes>) -> Reply {
        self.request(
            "POST",
            target,
            &[("content-type", "application/json")],
            body,
        )
        .await
    }

    /// Stop taking requests and wait for the parked ones, as SIGTERM does.
    pub async fn shutdown_sender(&mut self) {
        self.sender.start_draining();
        let _ = self.stop_accept.send(true);
        if let Some(s) = self.server.take() {
            let _ = s.await;
        }
        self.sender.close();
        let _ = self.stop_pump.send(true);
        if let Some(p) = self.pump.take() {
            let _ = p.await;
        }
    }

    /// Stop the processors and wait for them to finish what they run.
    pub async fn shutdown_processors(&mut self) {
        let _ = self.stop_processors.send(true);
        for p in self.processors.drain(..) {
            p.await.unwrap().unwrap();
        }
    }

    pub fn metrics_text(&self) -> String {
        self.metrics.render()
    }

    /// The value of a metric line, e.g. `metric("portal_sender_rejections_total{reason=\"no_route\"}")`.
    pub fn metric(&self, series: &str) -> Option<f64> {
        self.metrics_text()
            .lines()
            .find_map(|l| l.strip_prefix(series)?.trim().parse().ok())
    }

    /// Wait until `cond` holds, or fail the test.
    pub async fn eventually(&self, what: &str, cond: impl Fn(&Self) -> bool) {
        for _ in 0..400 {
            if cond(self) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("timed out waiting for: {what}\n{}", self.metrics_text());
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        let _ = self.stop_accept.send(true);
        let _ = self.stop_pump.send(true);
        let _ = self.stop_processors.send(true);
        for s in &self.extra_stops {
            let _ = s.send(true);
        }
        for p in &self.processors {
            p.abort();
        }
        for t in &self.extra_tasks {
            t.abort();
        }
    }
}
