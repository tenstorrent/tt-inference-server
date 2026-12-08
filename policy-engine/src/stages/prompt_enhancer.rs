// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The `prompt_enhancer` stage: rewrites the prompt of image and video
//! requests with an LLM before they reach the model server.
//!
//! Only the one JSON string field is replaced; every other byte of the body is
//! forwarded as received, so it is safe in front of schemas the engine knows
//! nothing about (media server job requests, Dynamo `/v1/videos`, …).
//!
//! It skips, rather than fails, whenever it cannot or should not act: not a
//! JSON body, no `prompt`, compressed body, empty or already long prompt. A
//! failing LLM is governed by `on_error`, which defaults to `continue`
//! (forward the original prompt).

use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use http::HeaderValue;
use serde::Deserialize;
use serde_json::Value;

use super::enhancer::{Enhancer, EnhancerConfig, Outcome};
use crate::config::{OnError, Size};
use crate::json_pointer::{self, JsonError, Pointer, StringLookup};
use crate::plugin::{
    Action, BodyNeed, BuildCtx, Phases, RequestCtx, Stage, StageError, parse_with,
};

const ENHANCED_HEADER: &str = "x-policy-prompt-enhanced";

/// Settings that belong to the stage rather than to the enhancement itself.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct StageSettings {
    /// JSON pointer of the prompt in the request body.
    field: String,
    /// Report what happened in an `x-policy-prompt-enhanced` response header
    /// (`yes`, `cached`, `skipped`, `failed`).
    expose_header: bool,
    /// Largest body this stage will buffer; the server-wide ceiling if unset.
    max_body_bytes: Option<Size>,
}

impl Default for StageSettings {
    fn default() -> Self {
        Self {
            field: "/prompt".into(),
            expose_header: true,
            max_body_bytes: None,
        }
    }
}

/// Split `with:` into the stage's own keys and the remainder, which belongs to
/// [`EnhancerConfig`]. Both halves are parsed strictly, so typos still fail.
pub(crate) fn split_with(with: &Value, own_keys: &[&str]) -> (Value, Value) {
    let Some(map) = with.as_object() else {
        return (Value::Null, with.clone());
    };
    let (mut own, mut rest) = (serde_json::Map::new(), serde_json::Map::new());
    for (k, v) in map {
        if own_keys.contains(&k.as_str()) {
            own.insert(k.clone(), v.clone());
        } else {
            rest.insert(k.clone(), v.clone());
        }
    }
    (Value::Object(own), Value::Object(rest))
}

pub struct PromptEnhancerStage {
    enhancer: Arc<Enhancer>,
    field: Pointer,
    expose_header: bool,
    max_body_bytes: Option<usize>,
}

impl PromptEnhancerStage {
    pub fn build(ctx: &BuildCtx<'_>, with: &Value) -> anyhow::Result<Self> {
        let (own, rest) = split_with(with, &["field", "expose_header", "max_body_bytes"]);
        let settings: StageSettings = parse_with(&own)?;
        let cfg: EnhancerConfig = parse_with(&rest)?;
        Ok(Self {
            enhancer: Arc::new(Enhancer::new(ctx, cfg)?),
            field: Pointer::parse(&settings.field)?,
            expose_header: settings.expose_header,
            max_body_bytes: settings.max_body_bytes.map(Size::as_usize),
        })
    }

    fn annotate(
        &self,
        req: &mut RequestCtx,
        result: &'static str,
        header: &'static str,
        reason: Option<&'static str>,
    ) {
        req.log("enhancer.result", result);
        if let Some(r) = reason {
            req.log("enhancer.reason", r);
        }
        if self.expose_header {
            req.response_headers
                .insert(ENHANCED_HEADER, HeaderValue::from_static(header));
        }
    }
}

#[async_trait]
impl Stage for PromptEnhancerStage {
    fn phases(&self) -> Phases {
        Phases::REQUEST
    }

    fn default_on_error(&self) -> OnError {
        OnError::Continue
    }

    fn request_body(&self, req: &RequestCtx) -> BodyNeed {
        // Uploads (multipart) and compressed bodies are left streaming.
        if req.maybe_json() && !req.headers.contains_key(http::header::CONTENT_ENCODING) {
            BodyNeed::Buffered {
                max_bytes: self.max_body_bytes,
            }
        } else {
            BodyNeed::None
        }
    }

    async fn on_request(&self, req: &mut RequestCtx) -> Result<Action, StageError> {
        let Some(body) = req.body().cloned() else {
            self.annotate(req, "skipped", "skipped", Some("not_json"));
            return Ok(Action::Continue);
        };
        let field = match json_pointer::locate_string(&body, &self.field) {
            Ok(StringLookup::Found(f)) => f,
            Ok(StringLookup::Missing) => {
                self.annotate(req, "skipped", "skipped", Some("no_prompt"));
                return Ok(Action::Continue);
            }
            Ok(StringLookup::NotString) => {
                self.annotate(req, "skipped", "skipped", Some("prompt_not_string"));
                return Ok(Action::Continue);
            }
            Err(JsonError::DuplicateKey(_)) => {
                self.annotate(req, "skipped", "skipped", Some("ambiguous_body"));
                return Ok(Action::Continue);
            }
            Err(_) => {
                self.annotate(req, "skipped", "skipped", Some("invalid_json"));
                return Ok(Action::Continue);
            }
        };

        let started = Instant::now();
        let outcome = self.enhancer.enhance(&field.value).await;
        req.log("enhancer.ms", started.elapsed().as_secs_f64() * 1e3);

        match outcome {
            Ok(Outcome::Enhanced { text, cached }) => {
                req.log("enhancer.in_chars", field.value.chars().count());
                req.log("enhancer.out_chars", text.chars().count());
                req.set_body(json_pointer::splice_string(&body, &field, &text));
                req.headers
                    .insert(ENHANCED_HEADER, HeaderValue::from_static("1"));
                if cached {
                    self.annotate(req, "cached", "cached", None);
                } else {
                    self.annotate(req, "fresh", "yes", None);
                }
                Ok(Action::Continue)
            }
            Ok(Outcome::Skipped(reason)) => {
                self.annotate(req, "skipped", "skipped", Some(reason));
                Ok(Action::Continue)
            }
            Err(e) => {
                self.annotate(req, "failed", "failed", None);
                req.log("enhancer.error", e.to_string());
                Err(e.into())
            }
        }
    }
}
