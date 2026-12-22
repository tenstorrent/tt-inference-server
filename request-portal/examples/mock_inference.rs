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

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use clap::Parser;
use http::{HeaderValue, Method, Request, Response, StatusCode, header};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto;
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
}

struct State {
    delay: Duration,
    body: Bytes,
}

async fn handle(state: Arc<State>, req: Request<Incoming>) -> Response<Full<Bytes>> {
    let path = req.uri().path().to_string();
    if req.method() == Method::GET && path == "/health" {
        return Response::new(Full::new(Bytes::from_static(b"ok")));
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
            delay: Duration::from_millis(args.delay_ms),
            body,
        });

        let socket = TcpSocket::new_v4()?;
        socket.set_reuseaddr(true)?;
        socket.bind(args.listen)?;
        let listener: TcpListener = socket.listen(4096)?;
        eprintln!(
            "mock inference listening on {} (delay {} ms, response {} bytes)",
            args.listen, args.delay_ms, args.response_bytes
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
