// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! A small, fast stand-in for the media server, the Dynamo frontend and an
//! OpenAI-compatible LLM, for demos and benchmarks without hardware.
//!
//! ```text
//! cargo run --release --example mock_backend -- --listen 127.0.0.1:18000
//!
//!   POST /v1/videos/generations | /v1/videos/generations/i2v | /v1/videos
//!        /v1/images/generations | /v1/images/edits   → 202 {"id":"job-…","status":"queued", "prompt": <what it received>}
//!   POST /v1/chat/completions                        → a canned "enhanced" prompt (after --llm-delay-ms)
//!   GET  /sse?n=5&ms=100                             → a Server-Sent-Events stream
//!   GET  /health                                     → 200
//! ```
//!
//! It echoes the prompt it received so you can *see* what the policy engine
//! did to a request: `curl` the engine, look at `"prompt"` in the reply.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use bytes::Bytes;
use clap::Parser;
use futures_util::stream;
use http::{HeaderValue, Method, Request, Response, StatusCode};
use http_body_util::combinators::UnsyncBoxBody;
use http_body_util::{BodyExt, Full, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use tokio::net::TcpListener;

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "127.0.0.1:18000")]
    listen: SocketAddr,
    /// Artificial latency of /v1/chat/completions, to model a real LLM.
    #[arg(long, default_value_t = 0)]
    llm_delay_ms: u64,
    #[arg(long, default_value_t = 0)]
    threads: usize,
}

type Out = UnsyncBoxBody<Bytes, std::io::Error>;

fn full(status: StatusCode, content_type: &'static str, body: impl Into<Bytes>) -> Response<Out> {
    let mut resp = Response::new(
        Full::new(body.into())
            .map_err(|n| match n {})
            .boxed_unsync(),
    );
    *resp.status_mut() = status;
    resp.headers_mut()
        .insert("content-type", HeaderValue::from_static(content_type));
    resp
}

/// Cheap prompt extraction: this mock must stay far faster than the engine.
fn prompt_of(body: &[u8]) -> String {
    serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v["prompt"].as_str().map(str::to_string))
        .unwrap_or_default()
}

fn query(target: &str, key: &str, default: u64) -> u64 {
    target
        .split_once('?')
        .and_then(|(_, q)| {
            q.split('&')
                .find_map(|kv| kv.strip_prefix(&format!("{key}=")))
        })
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

static JOBS: AtomicU64 = AtomicU64::new(0);

async fn handle(delay: Duration, req: Request<Incoming>) -> Result<Response<Out>, Infallible> {
    let (parts, body) = req.into_parts();
    let target = parts
        .uri
        .path_and_query()
        .map_or("", |p| p.as_str())
        .to_string();
    let path = parts.uri.path();

    let resp = match (&parts.method, path) {
        (&Method::GET, "/health") => full(StatusCode::OK, "text/plain", "ok"),
        (&Method::GET, "/sse") => {
            let n = query(&target, "n", 5) as usize;
            let ms = query(&target, "ms", 100);
            let events = stream::unfold(0usize, move |i| async move {
                if i >= n {
                    return None;
                }
                if i > 0 {
                    tokio::time::sleep(Duration::from_millis(ms)).await;
                }
                let frame: Result<Frame<Bytes>, std::io::Error> =
                    Ok(Frame::data(Bytes::from(format!("data: event-{i}\n\n"))));
                Some((frame, i + 1))
            });
            let mut r = Response::new(StreamBody::new(events).boxed_unsync());
            r.headers_mut().insert(
                "content-type",
                HeaderValue::from_static("text/event-stream"),
            );
            r
        }
        (&Method::POST, "/v1/chat/completions") => {
            let _ = body.collect().await;
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            full(
                StatusCode::OK,
                "application/json",
                r#"{"id":"mock","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"A fluffy tabby cat rides a skateboard down a sunlit boulevard, golden hour light, shallow depth of field, the camera tracks smoothly alongside as leaves drift past."},"finish_reason":"stop"}],"usage":{"prompt_tokens":120,"completion_tokens":32}}"#,
            )
        }
        (
            &Method::POST,
            "/v1/videos/generations"
            | "/v1/videos/generations/i2v"
            | "/v1/videos"
            | "/v1/images/generations"
            | "/v1/images/edits",
        ) => {
            let bytes = body
                .collect()
                .await
                .map(|c| c.to_bytes())
                .unwrap_or_default();
            let prompt = prompt_of(&bytes);
            let id = JOBS.fetch_add(1, Ordering::Relaxed);
            let payload = serde_json::json!({"id": format!("job-{id}"), "status": "queued", "prompt": prompt});
            full(
                StatusCode::ACCEPTED,
                "application/json",
                serde_json::to_vec(&payload).unwrap_or_default(),
            )
        }
        _ => {
            let _ = body.collect().await;
            full(StatusCode::NOT_FOUND, "text/plain", "not found")
        }
    };
    Ok(resp)
}

fn main() -> std::io::Result<()> {
    let args = Args::parse();
    let mut rt = tokio::runtime::Builder::new_multi_thread();
    rt.enable_all();
    if args.threads > 0 {
        rt.worker_threads(args.threads);
    }
    rt.build()?.block_on(async move {
        let listener = TcpListener::bind(args.listen).await?;
        eprintln!("mock backend listening on {}", args.listen);
        let delay = Duration::from_millis(args.llm_delay_ms);
        loop {
            let (stream, _) = listener.accept().await?;
            let _ = stream.set_nodelay(true);
            tokio::spawn(async move {
                let svc = service_fn(move |req| handle(delay, req));
                let _ = hyper::server::conn::http1::Builder::new()
                    .serve_connection(TokioIo::new(stream), svc)
                    .await;
            });
        }
    })
}
