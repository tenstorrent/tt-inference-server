// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! `enhance`: an API of the engine's own. Where the `prompt_enhancer` stage
//! rewrites requests that are *on their way* to a model server, this handler
//! exposes the same enhancement as an endpoint, with no upstream at all:
//!
//! ```text
//! POST /v1/prompts/enhance   {"prompt": "a cat on a skateboard", "style": "video"}
//! → {"object":"prompt.enhancement","prompt":"…","original":"…","enhanced":true,…}
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use http::{HeaderValue, Method, Response, StatusCode, header};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::body::{Body, full};
use crate::error::ApiError;
use crate::llm::LlmError;
use crate::plugin::{BodyNeed, BuildCtx, Handler, RequestCtx, parse_with};
use crate::stages::enhancer::{EnhanceError, Enhancer, EnhancerConfig, Outcome};
use crate::stages::prompt_enhancer::split_with;
use crate::stages::prompts;

/// A prompt is short; refuse anything that is plainly not one.
const MAX_REQUEST_BYTES: usize = 256 * 1024;

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct HandlerSettings {
    /// Styles callers may ask for; defaults to the configured `style`.
    styles: Vec<String>,
    default_style: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EnhanceRequest {
    prompt: String,
    #[serde(default)]
    style: Option<String>,
}

pub struct EnhanceHandler {
    by_style: HashMap<String, Arc<Enhancer>>,
    default_style: String,
}

impl EnhanceHandler {
    pub fn build(ctx: &BuildCtx<'_>, with: &Value) -> anyhow::Result<Self> {
        let (own, rest) = split_with(with, &["styles", "default_style"]);
        let settings: HandlerSettings = parse_with(&own)?;
        let base: EnhancerConfig = parse_with(&rest)?;
        let custom_prompt = base.system_prompt.is_some() || base.system_prompt_file.is_some();

        let styles = if custom_prompt {
            anyhow::ensure!(
                settings.styles.is_empty(),
                "`styles` cannot be combined with a custom system prompt"
            );
            vec![base.style.clone()]
        } else if settings.styles.is_empty() {
            vec![base.style.clone()]
        } else {
            settings.styles.clone()
        };

        let mut by_style = HashMap::new();
        for style in &styles {
            if !custom_prompt {
                anyhow::ensure!(
                    prompts::STYLES.contains(&style.as_str()),
                    "unknown style {style:?} (built-in: {})",
                    prompts::STYLES.join(", ")
                );
            }
            let mut cfg = base.clone();
            cfg.style = style.clone();
            by_style.insert(style.clone(), Arc::new(Enhancer::new(ctx, cfg)?));
        }
        let default_style = settings.default_style.unwrap_or_else(|| styles[0].clone());
        anyhow::ensure!(
            by_style.contains_key(&default_style),
            "default_style {default_style:?} is not among the served styles"
        );
        Ok(Self {
            by_style,
            default_style,
        })
    }

    fn json_response(status: StatusCode, value: Value) -> Response<Body> {
        let mut resp = Response::new(full(serde_json::to_vec(&value).unwrap_or_default()));
        *resp.status_mut() = status;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        resp
    }
}

fn api_error(e: &EnhanceError) -> ApiError {
    match e {
        EnhanceError::Llm(LlmError::Timeout(_)) => ApiError::new(
            StatusCode::GATEWAY_TIMEOUT,
            "enhancement_timeout",
            e.to_string(),
        ),
        EnhanceError::Llm(LlmError::Saturated(_) | LlmError::CircuitOpen) => ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "enhancement_unavailable",
            e.to_string(),
        )
        .with_retry_after(1),
        EnhanceError::Llm(_) => {
            ApiError::new(StatusCode::BAD_GATEWAY, "enhancement_failed", e.to_string())
        }
        EnhanceError::Unusable(_) => ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "enhancement_refused",
            e.to_string(),
        ),
    }
}

#[async_trait]
impl Handler for EnhanceHandler {
    fn request_body(&self, _req: &RequestCtx) -> BodyNeed {
        BodyNeed::Buffered {
            max_bytes: Some(MAX_REQUEST_BYTES),
        }
    }

    async fn handle(&self, req: &mut RequestCtx) -> Result<Response<Body>, ApiError> {
        if req.method != Method::POST {
            let mut resp = ApiError::new(
                StatusCode::METHOD_NOT_ALLOWED,
                "method_not_allowed",
                "use POST",
            )
            .to_response(&req.id);
            resp.headers_mut()
                .insert(header::ALLOW, HeaderValue::from_static("POST"));
            return Ok(resp);
        }
        let body = req
            .body()
            .ok_or_else(|| ApiError::bad_request("a JSON body is required"))?;
        let parsed: EnhanceRequest = serde_json::from_slice(body)
            .map_err(|e| ApiError::bad_request(format!("invalid request body: {e}")))?;

        let style = parsed.style.unwrap_or_else(|| self.default_style.clone());
        let Some(enhancer) = self.by_style.get(&style) else {
            let mut allowed: Vec<_> = self.by_style.keys().map(String::as_str).collect();
            allowed.sort_unstable();
            return Err(ApiError::bad_request(format!(
                "unknown style {style:?}; available: {}",
                allowed.join(", ")
            )));
        };

        match enhancer.enhance(&parsed.prompt).await {
            Ok(Outcome::Enhanced { text, cached }) => {
                req.log("enhancer.result", if cached { "cached" } else { "fresh" });
                Ok(Self::json_response(
                    StatusCode::OK,
                    json!({
                        "object": "prompt.enhancement",
                        "prompt": &*text,
                        "original": parsed.prompt,
                        "style": style,
                        "enhanced": true,
                        "cached": cached,
                        "model": enhancer.model(),
                    }),
                ))
            }
            Ok(Outcome::Skipped(reason)) => {
                req.log("enhancer.result", "skipped");
                req.log("enhancer.reason", reason);
                Ok(Self::json_response(
                    StatusCode::OK,
                    json!({
                        "object": "prompt.enhancement",
                        "prompt": parsed.prompt,
                        "original": parsed.prompt,
                        "style": style,
                        "enhanced": false,
                        "skipped": reason,
                        "cached": false,
                        "model": enhancer.model(),
                    }),
                ))
            }
            Err(e) => {
                req.log("enhancer.result", "failed");
                Err(api_error(&e))
            }
        }
    }
}
