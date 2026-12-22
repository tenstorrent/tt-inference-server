// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The admin listener of either mode: liveness, readiness, metrics. It is a
//! separate port because it is unauthenticated; bind it to loopback or an
//! internal network only.
//!
//! | endpoint       | purpose                                                  |
//! |----------------|----------------------------------------------------------|
//! | `GET /healthz` | the process is up                                        |
//! | `GET /readyz`  | the brokers are reachable and the mode is fully started  |
//! | `GET /metrics` | Prometheus exposition                                    |
//! | `GET /info`    | what this instance is (mode, ids, topics, routes)        |

use std::net::SocketAddr;
use std::sync::Arc;

use bytes::Bytes;
use http::{HeaderValue, Method, Request, Response, StatusCode, header};
use http_body_util::Full;
use hyper::body::Incoming;
use serde_json::{Value, json};

use super::server::Handler;
use crate::error::Body;
use crate::observability::metrics::Metrics;

type Ready = dyn Fn() -> Result<(), String> + Send + Sync;

#[derive(Clone)]
pub struct Admin {
    inner: Arc<Inner>,
}

struct Inner {
    metrics: Metrics,
    ready: Box<Ready>,
    info: Value,
}

impl Admin {
    pub fn new(
        metrics: Metrics,
        ready: impl Fn() -> Result<(), String> + Send + Sync + 'static,
        info: Value,
    ) -> Self {
        Self {
            inner: Arc::new(Inner {
                metrics,
                ready: Box::new(ready),
                info,
            }),
        }
    }
}

fn reply(status: StatusCode, content_type: &'static str, body: impl Into<Bytes>) -> Response<Body> {
    let mut resp = Response::new(Full::new(body.into()));
    *resp.status_mut() = status;
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp
}

fn json_reply(status: StatusCode, value: Value) -> Response<Body> {
    reply(
        status,
        "application/json",
        serde_json::to_vec(&value).unwrap_or_default(),
    )
}

impl Handler for Admin {
    async fn handle(&self, req: Request<Incoming>, _peer: SocketAddr) -> Response<Body> {
        match (req.method(), req.uri().path()) {
            (&Method::GET, "/healthz") => reply(StatusCode::OK, "text/plain", "ok\n"),
            (&Method::GET, "/readyz") => match (self.inner.ready)() {
                Ok(()) => json_reply(StatusCode::OK, json!({"status": "ready"})),
                Err(why) => json_reply(
                    StatusCode::SERVICE_UNAVAILABLE,
                    json!({"status": "not ready", "reason": why}),
                ),
            },
            (&Method::GET, "/metrics") => reply(
                StatusCode::OK,
                "text/plain; version=0.0.4; charset=utf-8",
                self.inner.metrics.render(),
            ),
            (&Method::GET, "/info") => json_reply(StatusCode::OK, self.inner.info.clone()),
            _ => json_reply(StatusCode::NOT_FOUND, json!({"error": "not found"})),
        }
    }
}
