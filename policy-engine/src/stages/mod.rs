// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Built-in stages.

pub mod bearer_auth;
pub mod enhancer;
pub mod headers;
pub mod prompt_enhancer;
pub mod prompts;
pub mod pup;

use std::sync::Arc;

use crate::plugin::Registry;

pub fn register(registry: &mut Registry) {
    registry
        .register_stage("bearer_auth", |ctx, with| {
            Ok(Arc::new(bearer_auth::BearerAuthStage::build(ctx, with)?))
        })
        .register_stage("prompt_enhancer", |ctx, with| {
            Ok(Arc::new(prompt_enhancer::PromptEnhancerStage::build(
                ctx, with,
            )?))
        })
        .register_stage("pup", |ctx, with| {
            Ok(Arc::new(pup::PupStage::build(ctx, with)?))
        })
        .register_stage("request_headers", |ctx, with| {
            Ok(Arc::new(headers::RequestHeaders::build(ctx, with)?))
        })
        .register_stage("response_headers", |ctx, with| {
            Ok(Arc::new(headers::ResponseHeaders::build(ctx, with)?))
        });
}
