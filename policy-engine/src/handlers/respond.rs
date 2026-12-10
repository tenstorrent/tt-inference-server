// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! `respond`: a fixed response, for stubs, info endpoints and tests.

use std::collections::BTreeMap;

use anyhow::{Context, bail};
use async_trait::async_trait;
use bytes::Bytes;
use http::{HeaderName, HeaderValue, Response, StatusCode, header};
use serde::Deserialize;
use serde_json::Value;

use crate::body::{Body, full};
use crate::error::ApiError;
use crate::plugin::{BodyNeed, BuildCtx, Handler, RequestCtx, parse_with};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct RespondConfig {
    status: u16,
    headers: BTreeMap<String, String>,
    /// A JSON document (sets `content-type: application/json`)…
    json: Option<Value>,
    /// …or raw text.
    body: Option<String>,
    content_type: Option<String>,
}

impl Default for RespondConfig {
    fn default() -> Self {
        Self {
            status: 200,
            headers: BTreeMap::new(),
            json: None,
            body: None,
            content_type: None,
        }
    }
}

pub struct RespondHandler {
    status: StatusCode,
    headers: Vec<(HeaderName, HeaderValue)>,
    body: Bytes,
}

impl RespondHandler {
    pub fn build(_ctx: &BuildCtx<'_>, with: &Value) -> anyhow::Result<Self> {
        let cfg: RespondConfig = parse_with(with)?;
        let status = StatusCode::from_u16(cfg.status)
            .with_context(|| format!("invalid status {}", cfg.status))?;
        let mut headers = Vec::new();
        for (k, v) in &cfg.headers {
            headers.push((
                HeaderName::try_from(k.as_str())
                    .with_context(|| format!("invalid header name {k:?}"))?,
                HeaderValue::try_from(v.as_str())
                    .with_context(|| format!("invalid value for header {k:?}"))?,
            ));
        }
        let (body, default_type) = match (cfg.json, cfg.body) {
            (Some(_), Some(_)) => bail!("set only one of `json` and `body`"),
            (Some(j), None) => (
                Bytes::from(serde_json::to_vec(&j)?),
                Some("application/json"),
            ),
            (None, Some(b)) => (Bytes::from(b), Some("text/plain; charset=utf-8")),
            (None, None) => (Bytes::new(), None),
        };
        if let Some(t) = cfg.content_type.as_deref().or(default_type) {
            headers.push((
                header::CONTENT_TYPE,
                HeaderValue::try_from(t).context("invalid content_type")?,
            ));
        }
        Ok(Self {
            status,
            headers,
            body,
        })
    }
}

#[async_trait]
impl Handler for RespondHandler {
    fn request_body(&self, _req: &RequestCtx) -> BodyNeed {
        BodyNeed::None
    }

    async fn handle(&self, _req: &mut RequestCtx) -> Result<Response<Body>, ApiError> {
        let mut resp = Response::new(full(self.body.clone()));
        *resp.status_mut() = self.status;
        for (k, v) in &self.headers {
            resp.headers_mut().insert(k.clone(), v.clone());
        }
        Ok(resp)
    }
}
