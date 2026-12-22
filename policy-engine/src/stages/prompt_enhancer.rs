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
//!
//! With `client_switch: true` the client steers it with a `prompt_enhancement`
//! key, as for the `pup` stage: `"prompt_enhancement": false` turns it off,
//! `"prompt_enhancement": {"required": true}` makes a failure a 503 (LLM down)
//! or 422 (cannot apply) instead of the original prompt. The key is removed
//! before the request goes upstream, and a successful JSON response gains
//! `original_prompt`, `enhanced_prompt` and `prompt_enhancement: {applied,
//! reason}`; list the stage under `response:` as well for that.

use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use bytes::Bytes;
use http::{HeaderValue, StatusCode};
use serde::Deserialize;
use serde_json::Value;

use super::enhancer::{EnhanceError, Enhancer, EnhancerConfig, Outcome};
use super::pup;
use crate::config::{OnError, Size};
use crate::error::ApiError;
use crate::json_pointer::{self, JsonError, Pointer, StringLookup};
use crate::llm::LlmError;
use crate::plugin::{
    Action, BodyNeed, BuildCtx, Phases, RequestCtx, ResponseBodyMode, ResponseCtx, Stage,
    StageError, parse_with,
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
    /// Let the client steer the stage with a `prompt_enhancement` key (see the module docs).
    client_switch: bool,
}

impl Default for StageSettings {
    fn default() -> Self {
        Self {
            field: "/prompt".into(),
            expose_header: true,
            max_body_bytes: None,
            client_switch: false,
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
    client_switch: bool,
}

impl PromptEnhancerStage {
    pub fn build(ctx: &BuildCtx<'_>, with: &Value) -> anyhow::Result<Self> {
        let (own, rest) = split_with(
            with,
            &["field", "expose_header", "max_body_bytes", "client_switch"],
        );
        let settings: StageSettings = parse_with(&own)?;
        let cfg: EnhancerConfig = parse_with(&rest)?;
        Ok(Self {
            enhancer: Arc::new(Enhancer::new(ctx, cfg)?),
            field: Pointer::parse(&settings.field)?,
            expose_header: settings.expose_header,
            max_body_bytes: settings.max_body_bytes.map(Size::as_usize),
            client_switch: settings.client_switch,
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
        if self.client_switch {
            Phases::BOTH
        } else {
            Phases::REQUEST
        }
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

    fn response_body(&self) -> ResponseBodyMode {
        if self.client_switch {
            ResponseBodyMode::Chunks {
                preserves_length: false,
            }
        } else {
            ResponseBodyMode::Ignore
        }
    }

    async fn on_response(&self, resp: &mut ResponseCtx) -> Result<(), StageError> {
        if self.client_switch {
            pup::report_start(resp);
        }
        Ok(())
    }

    fn on_chunk(&self, resp: &mut ResponseCtx, chunk: Bytes) -> Result<Bytes, StageError> {
        Ok(pup::report_chunk(resp, chunk))
    }

    fn on_end(&self, resp: &mut ResponseCtx) -> Result<Option<Bytes>, StageError> {
        Ok(pup::report_end(resp))
    }

    async fn on_request(&self, req: &mut RequestCtx) -> Result<Action, StageError> {
        if self.client_switch {
            return self.on_request_switched(req).await;
        }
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

/// A 503 tells the client to retry, so only an outage or a full LLM gets one. A refusal or
/// an unusable reply comes back the same on every retry: it is a 422.
fn failure_of(e: &EnhanceError) -> pup::Failure {
    match e {
        EnhanceError::Llm(LlmError::Saturated(_))
        | EnhanceError::Llm(LlmError::Status { status: 429, .. }) => pup::Failure::Busy,
        EnhanceError::Llm(LlmError::Status {
            status: 400 | 413 | 422,
            snippet,
        }) => {
            if snippet.contains("context_length") {
                pup::Failure::TooLong
            } else {
                pup::Failure::Rejected
            }
        }
        EnhanceError::Unusable(_) => pup::Failure::Rejected,
        EnhanceError::Llm(_) => pup::Failure::Unavailable,
    }
}

impl PromptEnhancerStage {
    /// `on_request` when the client steers the stage with `prompt_enhancement`.
    async fn on_request_switched(&self, req: &mut RequestCtx) -> Result<Action, StageError> {
        let Some(bytes) = req.body().cloned() else {
            // An encoded body cannot be read, so `prompt_enhancement.required` cannot be honoured
            // and the `prompt_enhancement` key would reach the upstream.
            if req.headers.contains_key(http::header::CONTENT_ENCODING) {
                return Ok(Action::Deny(ApiError::new(
                    StatusCode::UNSUPPORTED_MEDIA_TYPE,
                    "prompt_enhancement_unsupported_encoding",
                    "send the request body without Content-Encoding",
                )));
            }
            self.annotate(req, "skipped", "skipped", Some("not_json"));
            return Ok(Action::Continue);
        };
        let Ok(mut root) = serde_json::from_slice::<Value>(&bytes) else {
            self.annotate(req, "skipped", "skipped", Some("invalid_json"));
            return Ok(Action::Continue);
        };
        let Some(obj) = root.as_object_mut() else {
            self.annotate(req, "skipped", "skipped", Some("not_json"));
            return Ok(Action::Continue);
        };
        let options = match pup::parse_options(obj.get("prompt_enhancement")) {
            Ok(o) => o,
            Err(error) => return Ok(Action::Deny(error)),
        };
        let body = if obj.remove("prompt_enhancement").is_some() {
            let body = Bytes::from(serde_json::to_vec(&root).unwrap_or_default());
            req.set_body(body.clone());
            body
        } else {
            bytes
        };

        let field = match json_pointer::locate_string(&body, &self.field) {
            Ok(StringLookup::Found(f)) if !f.value.trim().is_empty() => Some(f),
            _ => None,
        };
        let original = field.as_ref().map(|f| f.value.clone());
        if !options.enabled {
            self.annotate(req, "skipped", "disabled", Some("disabled"));
            req.ext
                .insert(pup::Outcome::not_applied(original, pup::REASON_DISABLED));
            return Ok(Action::Continue);
        }
        let Some(field) = field else {
            return self.refuse_or_forward(req, &options, pup::Failure::NoPrompt, None, None);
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
                req.ext.insert(pup::Outcome {
                    original,
                    upsampled: Some(text.to_string()),
                    applied: true,
                    reason: None,
                });
                Ok(Action::Continue)
            }
            Ok(Outcome::Skipped(reason)) => {
                let failure = match reason {
                    "too_long" => pup::Failure::TooLong,
                    "already_rich" => pup::Failure::Detailed,
                    _ => pup::Failure::NoPrompt,
                };
                self.refuse_or_forward(req, &options, failure, Some(reason), original)
            }
            Err(e) => {
                let failure = failure_of(&e);
                if options.required {
                    req.log("enhancer.error", e.to_string());
                    return self.refuse_or_forward(req, &options, failure, None, original);
                }
                self.annotate(req, "failed", "failed", None);
                req.log("enhancer.error", e.to_string());
                req.ext
                    .insert(pup::Outcome::not_applied(original, failure.reason()));
                // `on_error` decides, as without the switch.
                Err(e.into())
            }
        }
    }

    /// Not enhanced: `prompt_enhancement.required` decides between an error and the original
    /// prompt.
    fn refuse_or_forward(
        &self,
        req: &mut RequestCtx,
        options: &pup::Options,
        failure: pup::Failure,
        skip_reason: Option<&'static str>,
        original: Option<String>,
    ) -> Result<Action, StageError> {
        if options.required {
            self.annotate(req, "failed", "failed", Some(failure.reason()));
            return Ok(Action::Deny(failure.refusal()));
        }
        self.annotate(req, "skipped", "skipped", skip_reason.or(Some("no_prompt")));
        req.ext
            .insert(pup::Outcome::not_applied(original, failure.reason()));
        Ok(Action::Continue)
    }
}
