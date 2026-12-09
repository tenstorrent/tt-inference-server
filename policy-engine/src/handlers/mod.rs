// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Built-in handlers: APIs the engine serves itself.

pub mod enhance;
pub mod live_stream;
pub mod respond;

use std::sync::Arc;

use crate::plugin::Registry;

pub fn register(registry: &mut Registry) {
    registry
        .register_handler("enhance", |ctx, with| {
            Ok(Arc::new(enhance::EnhanceHandler::build(ctx, with)?))
        })
        .register_handler("live_stream", |ctx, with| {
            Ok(Arc::new(live_stream::LiveStreamHandler::build(ctx, with)?))
        })
        .register_handler("respond", |ctx, with| {
            Ok(Arc::new(respond::RespondHandler::build(ctx, with)?))
        });
}
