// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! A config-driven policy engine that sits in front of model servers (the TT
//! media server, the Dynamo frontend, anything that speaks HTTP) and applies
//! filters, pre-processors and post-processors to the traffic.
//!
//! * Operators write YAML *policies*: which requests (`match`), what to do to
//!   them (`request` / `response` stages), where they go (`route`).
//! * Developers extend it with three small traits ([`plugin::Filter`],
//!   [`plugin::Stage`], [`plugin::Handler`]) registered by name in a
//!   [`plugin::Registry`].
//! * The shipped feature is [`stages::prompt_enhancer`]: rewrite image/video
//!   prompts with an LLM on the way to the model server.
//!
//! See the crate's `README.md` for configuration and `docs/architecture.md`
//! for the design.

pub mod body;
pub mod cli;
pub mod config;
pub mod engine;
pub mod error;
pub mod handlers;
pub mod http;
pub mod json_pointer;
pub mod llm;
pub mod observability;
pub mod plugin;
pub mod stages;

pub use engine::Engine;
pub use plugin::Registry;

/// Everything a plugin author usually needs.
pub mod prelude {
    pub use async_trait::async_trait;
    pub use bytes::Bytes;

    pub use crate::body::{Body, empty, full};
    pub use crate::config::OnError;
    pub use crate::error::ApiError;
    pub use crate::llm::{ChatParams, LlmClient};
    pub use crate::plugin::{
        Action, BodyNeed, BuildCtx, Filter, Handler, Phases, Registry, RequestCtx, RequestView,
        ResponseBodyMode, ResponseCtx, Stage, StageError, parse_with,
    };
}
