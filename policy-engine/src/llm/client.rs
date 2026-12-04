// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! A minimal OpenAI-compatible chat client: the one place the engine calls an
//! LLM. It is deliberately defensive, because every caller sits on a request's
//! critical path:
//!
//! * a concurrency cap with a short queue, so a slow model sheds load instead
//!   of stacking up goroutine-equivalents,
//! * a circuit breaker, so a dead model costs microseconds, not its timeout,
//! * a hard whole-call timeout and a response size cap.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context;
use http::{HeaderName, HeaderValue, Method, Request, Uri, header};
use http_body_util::{BodyExt, Limited};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError};

use super::breaker::Breaker;
use crate::body::full;
use crate::config::LlmConfig;
use crate::http::client::HyperClient;
use crate::observability::metrics::{GaugeGuard, LlmMetrics, LlmOutcome};

#[derive(Debug, Clone, Default)]
pub struct ChatParams {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

#[derive(Debug, Clone)]
pub struct ChatReply {
    pub content: String,
    /// `stop`, `length`, …
    pub finish_reason: Option<String>,
    pub usage: Usage,
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum LlmError {
    #[error("circuit breaker open")]
    CircuitOpen,
    #[error("saturated: {0} calls already in flight")]
    Saturated(usize),
    #[error("timed out after {0:?}")]
    Timeout(Duration),
    #[error("transport error: {0}")]
    Transport(String),
    #[error("HTTP {status}: {snippet}")]
    Status { status: u16, snippet: String },
    #[error("unusable response: {0}")]
    BadResponse(String),
}

impl LlmError {
    fn outcome(&self) -> LlmOutcome {
        match self {
            LlmError::CircuitOpen => LlmOutcome::CircuitOpen,
            LlmError::Saturated(_) => LlmOutcome::Saturated,
            LlmError::Timeout(_) => LlmOutcome::Timeout,
            LlmError::Transport(_) => LlmOutcome::Transport,
            LlmError::Status { .. } => LlmOutcome::Status,
            LlmError::BadResponse(_) => LlmOutcome::BadResponse,
        }
    }
}

pub struct LlmClient {
    name: Arc<str>,
    uri: Uri,
    model: String,
    headers: Vec<(HeaderName, HeaderValue)>,
    timeout: Duration,
    queue_timeout: Duration,
    max_concurrency: usize,
    max_response: usize,
    extra_body: serde_json::Map<String, Value>,
    client: HyperClient,
    permits: Arc<Semaphore>,
    breaker: Breaker,
    metrics: LlmMetrics,
}

impl LlmClient {
    /// `api_key` is the already-resolved bearer token (from `api_key_env`).
    pub fn new(
        name: &str,
        cfg: &LlmConfig,
        api_key: Option<String>,
        client: HyperClient,
        metrics: LlmMetrics,
    ) -> anyhow::Result<Self> {
        let uri = crate::config::parse_http_url(&cfg.url).map_err(anyhow::Error::msg)?;
        let mut headers = Vec::new();
        for (k, v) in &cfg.headers {
            headers.push((
                HeaderName::try_from(k.as_str())
                    .with_context(|| format!("invalid header name {k:?}"))?,
                HeaderValue::try_from(v.as_str())
                    .with_context(|| format!("invalid value for header {k:?}"))?,
            ));
        }
        if let Some(key) = api_key {
            let mut v = HeaderValue::try_from(format!("Bearer {key}"))
                .context("API key is not a valid header value")?;
            v.set_sensitive(true);
            headers.push((header::AUTHORIZATION, v));
        }
        Ok(Self {
            name: name.into(),
            uri,
            model: cfg.model.clone(),
            headers,
            timeout: cfg.timeout.0,
            queue_timeout: cfg.queue_timeout.0,
            max_concurrency: cfg.max_concurrency,
            max_response: cfg.max_response_bytes.as_usize(),
            extra_body: cfg.extra_body.clone(),
            client,
            permits: Arc::new(Semaphore::new(cfg.max_concurrency)),
            breaker: Breaker::new(&cfg.breaker),
            metrics,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn circuit_open(&self) -> bool {
        self.breaker.is_open()
    }

    /// One system + one user message in, the assistant's text out.
    pub async fn chat(
        &self,
        system: &str,
        user: &str,
        params: &ChatParams,
    ) -> Result<ChatReply, LlmError> {
        if !self.breaker.allow() {
            self.metrics.circuit_open.set(1);
            self.metrics.record(LlmOutcome::CircuitOpen, None);
            return Err(LlmError::CircuitOpen);
        }
        self.metrics.circuit_open.set(0);

        let _permit = match self.acquire().await {
            Ok(p) => p,
            Err(e) => {
                self.metrics.record(LlmOutcome::Saturated, None);
                return Err(e);
            }
        };
        let _inflight = GaugeGuard::new(&self.metrics.inflight);

        let started = Instant::now();
        let result = match tokio::time::timeout(self.timeout, self.call(system, user, params)).await
        {
            Ok(r) => r,
            Err(_) => Err(LlmError::Timeout(self.timeout)),
        };
        let secs = started.elapsed().as_secs_f64();
        match &result {
            Ok(_) => {
                self.breaker.record_success();
                self.metrics.record(LlmOutcome::Ok, Some(secs));
            }
            Err(e) => {
                self.breaker.record_failure();
                self.metrics.record(e.outcome(), Some(secs));
            }
        }
        result
    }

    async fn acquire(&self) -> Result<OwnedSemaphorePermit, LlmError> {
        match self.permits.clone().try_acquire_owned() {
            Ok(p) => Ok(p),
            Err(TryAcquireError::Closed) => Err(LlmError::Saturated(self.max_concurrency)),
            Err(TryAcquireError::NoPermits) => {
                match tokio::time::timeout(self.queue_timeout, self.permits.clone().acquire_owned())
                    .await
                {
                    Ok(Ok(p)) => Ok(p),
                    _ => Err(LlmError::Saturated(self.max_concurrency)),
                }
            }
        }
    }

    async fn call(
        &self,
        system: &str,
        user: &str,
        params: &ChatParams,
    ) -> Result<ChatReply, LlmError> {
        let mut payload = json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": false,
        });
        let obj = payload.as_object_mut().expect("object literal");
        if let Some(t) = params.temperature {
            obj.insert("temperature".into(), json!(t));
        }
        if let Some(p) = params.top_p {
            obj.insert("top_p".into(), json!(p));
        }
        if let Some(m) = params.max_tokens {
            obj.insert("max_tokens".into(), json!(m));
        }
        for (k, v) in &self.extra_body {
            obj.insert(k.clone(), v.clone());
        }
        let body = serde_json::to_vec(&payload)
            .map_err(|e| LlmError::BadResponse(format!("cannot encode request: {e}")))?;

        let mut req = Request::builder()
            .method(Method::POST)
            .uri(self.uri.clone())
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::ACCEPT, "application/json")
            .body(full(body))
            .map_err(|e| LlmError::Transport(format!("cannot build request: {e}")))?;
        for (k, v) in &self.headers {
            req.headers_mut().insert(k.clone(), v.clone());
        }

        let resp = self
            .client
            .request(req)
            .await
            .map_err(|e| LlmError::Transport(e.to_string()))?;
        let status = resp.status();
        let bytes = Limited::new(resp.into_body(), self.max_response)
            .collect()
            .await
            .map_err(|e| LlmError::Transport(format!("reading response: {e}")))?
            .to_bytes();

        if !status.is_success() {
            let snippet: String = String::from_utf8_lossy(&bytes[..bytes.len().min(200)])
                .chars()
                .map(|c| if c.is_control() { ' ' } else { c })
                .collect();
            return Err(LlmError::Status {
                status: status.as_u16(),
                snippet,
            });
        }
        parse_reply(&bytes)
    }
}

#[derive(Deserialize)]
struct Completion {
    #[serde(default)]
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    message: Option<Message>,
    /// Legacy completions shape.
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct Message {
    #[serde(default)]
    content: Option<Value>,
}

fn parse_reply(bytes: &[u8]) -> Result<ChatReply, LlmError> {
    let completion: Completion = serde_json::from_slice(bytes)
        .map_err(|e| LlmError::BadResponse(format!("not a chat completion: {e}")))?;
    let choice = completion
        .choices
        .into_iter()
        .next()
        .ok_or_else(|| LlmError::BadResponse("no choices".into()))?;
    let content = match choice.message.and_then(|m| m.content) {
        Some(Value::String(s)) => s,
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => choice.text.unwrap_or_default(),
    };
    if content.trim().is_empty() {
        return Err(LlmError::BadResponse("empty content".into()));
    }
    Ok(ChatReply {
        content,
        finish_reason: choice.finish_reason,
        usage: completion.usage.unwrap_or_default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_chat_and_legacy_shapes() {
        let chat = br#"{"choices":[{"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1}}"#;
        let r = parse_reply(chat).unwrap();
        assert_eq!(r.content, "hello");
        assert_eq!(r.finish_reason.as_deref(), Some("stop"));
        assert_eq!(r.usage.completion_tokens, 1);

        let legacy = br#"{"choices":[{"text":"legacy"}]}"#;
        assert_eq!(parse_reply(legacy).unwrap().content, "legacy");

        let parts = br#"{"choices":[{"message":{"content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}}]}"#;
        assert_eq!(parse_reply(parts).unwrap().content, "ab");
    }

    #[test]
    fn rejects_unusable_replies() {
        for bad in [
            &b"not json"[..],
            br#"{"choices":[]}"#,
            br#"{"choices":[{"message":{"content":"   "}}]}"#,
            br#"{"choices":[{"message":{"content":null}}]}"#,
            br#"{"error":"boom"}"#,
        ] {
            assert!(
                matches!(parse_reply(bad), Err(LlmError::BadResponse(_))),
                "{:?}",
                String::from_utf8_lossy(bad)
            );
        }
    }
}
