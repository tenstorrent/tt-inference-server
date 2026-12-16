// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! `enhancer_status`: whether the LLM a `prompt_enhancer` stage calls is
//! taking requests, read from its circuit breaker: `available` or
//! `unavailable` (circuit open).
//!
//! Always 200: an enhancer outage must not make the engine look unready, since
//! requests without `prompt_enhancement.required` still go through with the
//! original prompt.

use std::sync::Arc;

use async_trait::async_trait;
use http::{HeaderValue, Response, header};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::body::{Body, full};
use crate::error::ApiError;
use crate::llm::LlmClient;
use crate::plugin::{BodyNeed, BuildCtx, Handler, RequestCtx, parse_with};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EnhancerStatusConfig {
    /// The same `llm` the `prompt_enhancer` stage is given.
    llm: String,
}

pub struct EnhancerStatusHandler {
    llm: Arc<LlmClient>,
}

impl EnhancerStatusHandler {
    pub fn build(ctx: &BuildCtx<'_>, with: &Value) -> anyhow::Result<Self> {
        let cfg: EnhancerStatusConfig = parse_with(with)?;
        Ok(Self {
            llm: ctx.llm(&cfg.llm)?,
        })
    }
}

#[async_trait]
impl Handler for EnhancerStatusHandler {
    fn request_body(&self, _req: &RequestCtx) -> BodyNeed {
        BodyNeed::None
    }

    async fn handle(&self, _req: &mut RequestCtx) -> Result<Response<Body>, ApiError> {
        let open = self.llm.circuit_open();
        let status = json!({
            "state": if open { "unavailable" } else { "available" },
            "breaker_open": open,
            "llm": self.llm.name(),
            "model": self.llm.model(),
        });
        let mut resp = Response::new(full(serde_json::to_vec(&status).unwrap_or_default()));
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        Ok(resp)
    }
}
