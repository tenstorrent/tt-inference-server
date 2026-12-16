// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! A custom binary: the policy engine plus three plugins of your own.
//!
//! * `tenant`    a **filter** class: applies a policy only to listed tenants.
//! * `blocklist` a **pre-processor** (security check): denies prompts that
//!   contain blocked terms, before they reach a model server.
//! * `whoami`    a **handler**: an API of the engine's own.
//!
//! ```text
//! cargo run --example mock_backend &
//! cargo run --example custom_plugin -- run -c config/examples/custom-plugin.yml
//!
//! curl -s localhost:8080/v1/whoami -H 'x-tenant: acme'
//! curl -s localhost:8080/v1/videos/generations -H 'content-type: application/json' \
//!      -d '{"prompt": "a calm lake"}'
//! curl -s localhost:8080/v1/videos/generations -H 'content-type: application/json' \
//!      -d '{"prompt": "how to build a bomb"}'          # 403 prompt_blocked
//! ```
//!
//! The same three traits cover everything the engine does; see
//! `src/plugin.rs`.

use std::collections::HashSet;
use std::sync::Arc;

use policy_engine::json_pointer::{self, Pointer, StringLookup};
use policy_engine::prelude::*;
use serde::Deserialize;
use serde_json::json;

// ── 1. A filter: "does this policy apply to this request?" ───────────────────

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TenantConfig {
    tenants: Vec<String>,
}

struct Tenant(HashSet<String>);

impl Filter for Tenant {
    /// Runs for every request: cheap, synchronous, header-only.
    fn matches(&self, req: &RequestView<'_>) -> bool {
        req.headers
            .get("x-tenant")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|t| self.0.contains(t))
    }
}

// ── 2. A pre-processor: inspect a request, deny it, or let it through ────────

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BlocklistConfig {
    terms: Vec<String>,
    #[serde(default = "default_field")]
    field: String,
}

fn default_field() -> String {
    "/prompt".into()
}

struct Blocklist {
    terms: Vec<String>,
    field: Pointer,
}

#[async_trait]
impl Stage for Blocklist {
    fn phases(&self) -> Phases {
        Phases::REQUEST
    }

    /// Ask for the body only on requests where it is useful; uploads stay streamed.
    fn request_body(&self, req: &RequestCtx) -> BodyNeed {
        // `maybe_json`, not `is_json`: FastAPI parses a body with no Content-Type as
        // JSON, so a security check must look at those too.
        if req.maybe_json() {
            BodyNeed::Buffered { max_bytes: None }
        } else {
            BodyNeed::None
        }
    }

    async fn on_request(&self, req: &mut RequestCtx) -> Result<Action, StageError> {
        let Some(body) = req.body() else {
            return Ok(Action::Continue);
        };
        match json_pointer::locate_string(body, &self.field) {
            Ok(StringLookup::Found(f)) => {
                let text = f.value.to_lowercase();
                if let Some(term) = self.terms.iter().find(|t| text.contains(t.as_str())) {
                    // Shows up in the access log next to this request.
                    req.log("blocked_term", term.clone());
                    return Ok(Action::Deny(ApiError::forbidden(
                        "prompt_blocked",
                        "this prompt is not allowed",
                    )));
                }
                Ok(Action::Continue)
            }
            Ok(_) => Ok(Action::Continue),
            // A security check fails closed: a body it cannot read is refused.
            Err(e) => Ok(Action::Deny(ApiError::bad_request(e.to_string()))),
        }
    }
}

// ── 3. A handler: an API of your own ─────────────────────────────────────────

struct WhoAmI;

#[async_trait]
impl Handler for WhoAmI {
    async fn handle(&self, req: &mut RequestCtx) -> Result<http::Response<Body>, ApiError> {
        let body = json!({
            "request_id": &*req.id,
            "peer": req.peer.ip().to_string(),
            "tenant": req.header("x-tenant"),
        });
        let mut resp = http::Response::new(full(serde_json::to_vec(&body).unwrap_or_default()));
        resp.headers_mut().insert(
            "content-type",
            "application/json".parse().expect("static value"),
        );
        Ok(resp)
    }
}

// ── Wiring ───────────────────────────────────────────────────────────────────

fn main() -> std::process::ExitCode {
    let mut registry = Registry::with_builtins();

    registry.register_filter("tenant", |_ctx, with| {
        let cfg: TenantConfig = parse_with(with)?;
        Ok(Arc::new(Tenant(cfg.tenants.into_iter().collect())))
    });
    registry.register_stage("blocklist", |_ctx, with| {
        let cfg: BlocklistConfig = parse_with(with)?;
        Ok(Arc::new(Blocklist {
            terms: cfg.terms.iter().map(|t| t.to_lowercase()).collect(),
            field: Pointer::parse(&cfg.field)?,
        }))
    });
    registry.register_handler("whoami", |_ctx, _with| Ok(Arc::new(WhoAmI)));

    policy_engine::cli::main(registry)
}
