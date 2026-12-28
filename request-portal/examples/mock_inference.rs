// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! A stand-in inference server for benchmarks, demos and docker compose.
//!
//! ```text
//! cargo run --release --example mock_inference -- --listen 127.0.0.1:18000 --delay-ms 50
//! ```
//!
//! Any `POST` is answered with a JSON body after `--delay-ms`; the body is
//! padded to `--response-bytes` so image-sized results can be simulated.
//! `GET /health` answers at once. It echoes what it received in
//! `x-mock-path`, `x-mock-received-bytes` and `x-mock-content-type`.
//!
//! With `--jobs` it also has a job API, shaped after the `/v1/jobs` API of
//! tt-media-server: `POST /v1/generations/{org}/{model}` answers `202` with a
//! job that completes after `--delay-ms`, and the job is then read, listed,
//! downloaded, cancelled and deleted under `/v1/jobs`. The jobs live in this
//! process's memory, like the real server's: with two of these, a call about a
//! job has to be answered by the one that accepted it.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use clap::Parser;
use http::{HeaderValue, Method, Request, Response, StatusCode, header};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto;
use serde_json::{Value, json};
use tokio::net::{TcpListener, TcpSocket};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "127.0.0.1:18000")]
    listen: SocketAddr,
    /// How long each POST takes, simulating inference.
    #[arg(long, default_value_t = 0)]
    delay_ms: u64,
    /// Size of the response body.
    #[arg(long, default_value_t = 256)]
    response_bytes: usize,
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// Serve the job API: submits answer 202 with a job, kept in memory.
    #[arg(long)]
    jobs: bool,
}

struct State {
    polls: std::sync::atomic::AtomicU64,
    delay: Duration,
    body: Bytes,
    /// `Some` with `--jobs`.
    jobs: Option<Mutex<BTreeMap<String, Job>>>,
}

struct Job {
    model: String,
    created_at: u64,
    /// When it turns from `in_progress` to `completed`.
    done_at: SystemTime,
    cancelled: bool,
}

impl Job {
    fn status(&self) -> &'static str {
        if self.cancelled {
            "cancelled"
        } else if SystemTime::now() >= self.done_at {
            "completed"
        } else {
            "in_progress"
        }
    }

    fn json(&self, id: &str) -> Value {
        let mut job = json!({
            "id": id,
            "model": self.model,
            "status": self.status(),
            "created_at": self.created_at,
        });
        if self.status() == "completed" {
            job["outputs"] = json!([{
                "type": "video",
                "url": format!("v1/jobs/{id}/content/0"),
                "content_type": "video/mp4",
            }]);
        }
        job
    }
}

fn reply(
    status: StatusCode,
    content_type: &'static str,
    body: impl Into<Bytes>,
) -> Response<Full<Bytes>> {
    let mut resp = Response::new(Full::new(body.into()));
    *resp.status_mut() = status;
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp
}

fn json_reply(status: StatusCode, value: Value) -> Response<Full<Bytes>> {
    reply(status, "application/json", value.to_string())
}

fn job_error(status: StatusCode, message: &str) -> Response<Full<Bytes>> {
    json_reply(
        status,
        json!({
            "detail": message,
            "error": { "message": message, "type": "invalid_request_error", "param": null, "code": null },
        }),
    )
}

/// A single `bytes=a-b` range, as the real server honours; anything else is
/// answered with the whole file.
fn byte_range(headers: &http::HeaderMap, len: usize) -> Option<(usize, usize)> {
    let (from, to) = headers
        .get(header::RANGE)?
        .to_str()
        .ok()?
        .strip_prefix("bytes=")?
        .split_once('-')?;
    let from: usize = from.parse().ok()?;
    let to = to
        .parse::<usize>()
        .unwrap_or(usize::MAX)
        .min(len.checked_sub(1)?);
    (from <= to).then_some((from, to))
}

/// The job API. `None`: not a job call.
fn job_api(state: &State, req: &Request<Incoming>) -> Option<Response<Full<Bytes>>> {
    let jobs = state.jobs.as_ref()?;
    let path = req.uri().path().trim_matches('/').to_string();
    let segments: Vec<&str> = path.split('/').collect();
    let mut jobs = jobs.lock().unwrap_or_else(|e| e.into_inner());
    let not_found = || job_error(StatusCode::NOT_FOUND, "Job not found");
    Some(match (req.method().as_str(), segments.as_slice()) {
        ("POST", ["v1", "generations", org, model]) => {
            let id = uuid::Uuid::now_v7().to_string();
            let now = SystemTime::now();
            let job = Job {
                model: format!("{org}/{model}"),
                created_at: now
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0),
                done_at: now + state.delay,
                cancelled: false,
            };
            let body = job.json(&id);
            jobs.insert(id, job);
            json_reply(StatusCode::ACCEPTED, body)
        }
        ("GET", ["v1", "jobs"]) => json_reply(
            StatusCode::OK,
            Value::Array(jobs.iter().map(|(id, job)| job.json(id)).collect()),
        ),
        ("GET", ["v1", "jobs", id]) => match jobs.get(*id) {
            Some(job) => json_reply(StatusCode::OK, job.json(id)),
            None => not_found(),
        },
        ("POST", ["v1", "jobs", id, "cancel"]) => match jobs.get_mut(*id) {
            Some(job) => {
                job.cancelled |= job.status() == "in_progress";
                json_reply(StatusCode::OK, job.json(id))
            }
            None => not_found(),
        },
        ("DELETE", ["v1", "jobs", id]) => match jobs.get(*id).map(Job::status) {
            None => not_found(),
            Some("in_progress") => job_error(StatusCode::CONFLICT, "Job is still active"),
            Some(_) => {
                jobs.remove(*id);
                json_reply(
                    StatusCode::OK,
                    json!({ "id": id, "object": "video", "deleted": true }),
                )
            }
        },
        ("GET", ["v1", "jobs", id, "content", index]) => match jobs.get(*id).map(Job::status) {
            None => not_found(),
            Some(_) if *index != "0" => job_error(StatusCode::NOT_FOUND, "Job has 1 outputs"),
            Some("completed") => {
                let file = &state.body;
                let mut resp = match byte_range(req.headers(), file.len()) {
                    Some((from, to)) => {
                        let mut resp = reply(
                            StatusCode::PARTIAL_CONTENT,
                            "video/mp4",
                            file.slice(from..=to),
                        );
                        if let Ok(v) =
                            HeaderValue::from_str(&format!("bytes {from}-{to}/{}", file.len()))
                        {
                            resp.headers_mut().insert(header::CONTENT_RANGE, v);
                        }
                        resp
                    }
                    None => reply(StatusCode::OK, "video/mp4", file.clone()),
                };
                resp.headers_mut()
                    .insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
                resp
            }
            Some(status) => job_error(
                StatusCode::CONFLICT,
                &format!("Video job is not completed (status: {status})"),
            ),
        },
        _ => return None,
    })
}

async fn handle(state: Arc<State>, req: Request<Incoming>) -> Response<Full<Bytes>> {
    let path = req.uri().path().to_string();
    if req.method() == Method::GET && path == "/tt-liveness" {
        return Response::new(Full::new(Bytes::from_static(
            br#"{"model_ready":true,"queue_size":0}"#,
        )));
    }
    if req.method() == Method::GET && path == "/health" {
        return Response::new(Full::new(Bytes::from_static(b"ok")));
    }
    if req.method() == Method::GET && state.jobs.is_some() {
        if path == "/mock/status-polls" {
            return Response::new(Full::new(Bytes::from(
                state
                    .polls
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .to_string(),
            )));
        }
        if path.starts_with("/v1/jobs/") {
            state
                .polls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    if let Some(mut resp) = job_api(&state, &req) {
        // Which of several mocks answered: the job is on that one only.
        if let Some(v) = std::env::var("HOSTNAME")
            .ok()
            .and_then(|h| HeaderValue::from_str(&h).ok())
        {
            resp.headers_mut().insert("x-mock-replica", v);
        }
        return resp;
    }
    let content_type = req.headers().get(header::CONTENT_TYPE).cloned();
    let received = match req.into_body().collect().await {
        Ok(b) => b.to_bytes().len(),
        Err(_) => {
            let mut r = Response::new(Full::new(Bytes::new()));
            *r.status_mut() = StatusCode::BAD_REQUEST;
            return r;
        }
    };
    if !state.delay.is_zero() {
        tokio::time::sleep(state.delay).await;
    }
    let mut resp = Response::new(Full::new(state.body.clone()));
    let h = resp.headers_mut();
    h.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    if let Ok(v) = HeaderValue::from_str(&path) {
        h.insert("x-mock-path", v);
    }
    h.insert("x-mock-received-bytes", HeaderValue::from(received));
    if let Some(ct) = content_type {
        h.insert("x-mock-content-type", ct);
    }
    resp
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let mut rt = tokio::runtime::Builder::new_multi_thread();
    rt.enable_all();
    if args.threads > 0 {
        rt.worker_threads(args.threads);
    }
    rt.build()?.block_on(async move {
        // {"images":["AAAA..."],"generation_time":0.0}, padded to the wanted size.
        let overhead = br#"{"images":[""],"generation_time":0.0}"#.len();
        let pad = args.response_bytes.saturating_sub(overhead);
        let body = Bytes::from(format!(
            r#"{{"images":["{}"],"generation_time":0.0}}"#,
            "A".repeat(pad)
        ));
        let state = Arc::new(State {
            polls: Default::default(),
            delay: Duration::from_millis(args.delay_ms),
            body,
            jobs: args.jobs.then(Mutex::default),
        });

        let socket = TcpSocket::new_v4()?;
        socket.set_reuseaddr(true)?;
        socket.bind(args.listen)?;
        let listener: TcpListener = socket.listen(4096)?;
        eprintln!(
            "mock inference listening on {} (delay {} ms, response {} bytes{})",
            args.listen,
            args.delay_ms,
            args.response_bytes,
            if args.jobs { ", job API" } else { "" }
        );
        let builder = auto::Builder::new(TokioExecutor::new());
        loop {
            let (stream, _) = listener.accept().await?;
            let _ = stream.set_nodelay(true);
            let (state, builder) = (state.clone(), builder.clone());
            tokio::spawn(async move {
                let service = service_fn(move |req| {
                    let state = state.clone();
                    async move { Ok::<_, Infallible>(handle(state, req).await) }
                });
                let _ = builder
                    .serve_connection(TokioIo::new(stream), service)
                    .await;
            });
        }
    })
}
