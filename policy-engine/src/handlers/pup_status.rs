// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! `pup_status`: readiness of the upsampler a `pup` stage calls.
//!
//! Always 200: a PUP outage must not make the engine look unready, since
//! requests without `prompt_enhancement.required` still go through with the
//! original prompt.

use async_trait::async_trait;
use http::{HeaderValue, Response, header};
use serde::Deserialize;
use serde_json::Value;

use crate::body::{Body, full};
use crate::error::ApiError;
use crate::plugin::{BodyNeed, BuildCtx, Handler, RequestCtx, parse_with};
use crate::stages::pup;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PupStatusConfig {
    /// The same `url` the `pup` stage is given.
    url: String,
}

pub struct PupStatusHandler {
    url: String,
}

impl PupStatusHandler {
    pub fn build(_ctx: &BuildCtx<'_>, with: &Value) -> anyhow::Result<Self> {
        let cfg: PupStatusConfig = parse_with(with)?;
        Ok(Self { url: cfg.url })
    }
}

#[async_trait]
impl Handler for PupStatusHandler {
    fn request_body(&self, _req: &RequestCtx) -> BodyNeed {
        BodyNeed::None
    }

    async fn handle(&self, _req: &mut RequestCtx) -> Result<Response<Body>, ApiError> {
        let body = serde_json::to_vec(&pup::status(&self.url)).unwrap_or_default();
        let mut resp = Response::new(full(body));
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        Ok(resp)
    }
}
