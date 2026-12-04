// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The admin listener: liveness, readiness, metrics, and hot reload. It is a
//! separate port because it is unauthenticated; bind it to loopback or an
//! internal network only.
//!
//! | endpoint              | purpose                                          |
//! |-----------------------|--------------------------------------------------|
//! | `GET /healthz`        | process is up                                    |
//! | `GET /readyz`         | a configuration is loaded and serving            |
//! | `GET /metrics`        | Prometheus exposition                            |
//! | `GET /admin/policies` | the active policies, in execution order          |
//! | `POST /admin/reload`  | re-read the config; atomic, keeps old on error   |

use std::convert::Infallible;
use std::future::Future;
use std::pin::pin;
use std::sync::Arc;

use bytes::Bytes;
use http::{HeaderValue, Method, Request, Response, StatusCode, header};
use http_body_util::Full;
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use serde_json::json;
use tokio::net::TcpListener;

use crate::config::ConfigError;
use crate::engine::Engine;

pub async fn serve(engine: Arc<Engine>, listener: TcpListener, shutdown: impl Future<Output = ()>) {
    let mut shutdown = pin!(shutdown);
    loop {
        tokio::select! {
            accepted = listener.accept() => {
                let Ok((stream, _)) = accepted else { continue };
                let engine = engine.clone();
                tokio::spawn(async move {
                    let service = service_fn(move |req| {
                        let engine = engine.clone();
                        async move { Ok::<_, Infallible>(route(&engine, req).await) }
                    });
                    let conn = hyper::server::conn::http1::Builder::new()
                        .timer(TokioTimer::new())
                        .header_read_timeout(std::time::Duration::from_secs(10))
                        .serve_connection(TokioIo::new(stream), service);
                    let _ = conn.await;
                });
            }
            _ = &mut shutdown => break,
        }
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

fn json_reply(status: StatusCode, value: serde_json::Value) -> Response<Full<Bytes>> {
    reply(
        status,
        "application/json",
        serde_json::to_vec(&value).unwrap_or_default(),
    )
}

async fn route(engine: &Arc<Engine>, req: Request<Incoming>) -> Response<Full<Bytes>> {
    match (req.method(), req.uri().path()) {
        (&Method::GET, "/healthz") => reply(StatusCode::OK, "text/plain", "ok\n"),
        (&Method::GET, "/readyz") => json_reply(
            StatusCode::OK,
            json!({"status": "ready", "generation": engine.snapshot().generation}),
        ),
        (&Method::GET, "/metrics") => reply(
            StatusCode::OK,
            "text/plain; version=0.0.4; charset=utf-8",
            engine.metrics().render(),
        ),
        (&Method::GET, "/admin/policies") => json_reply(StatusCode::OK, engine.describe()),
        (&Method::POST, "/admin/reload") => match engine.reload().await {
            Ok(summary) => {
                tracing::info!(
                    generation = summary.generation,
                    policies = summary.policies,
                    "configuration reloaded"
                );
                json_reply(StatusCode::OK, json!(summary))
            }
            Err(e) => {
                tracing::error!(error = %e, "configuration reload rejected; keeping the running configuration");
                let status = match e {
                    ConfigError::Io { .. } => StatusCode::INTERNAL_SERVER_ERROR,
                    _ => StatusCode::UNPROCESSABLE_ENTITY,
                };
                json_reply(
                    status,
                    json!({"status": "rejected", "error": e.to_string()}),
                )
            }
        },
        _ => json_reply(StatusCode::NOT_FOUND, json!({"error": "not found"})),
    }
}
