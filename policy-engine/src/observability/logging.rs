// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Process-level logging setup.
//!
//! Diagnostics go through `tracing` to stderr; the per-request access log is a
//! separate structured stream on stdout (see [`super::access_log`]). Both write
//! through bounded non-blocking queues, so logging can drop lines under extreme
//! pressure but can never slow a request down.

use std::sync::Arc;

use tracing_appender::non_blocking::WorkerGuard;
use tracing_subscriber::EnvFilter;

use super::access_log::{AccessLog, NonBlockingSink};
use crate::config::{LogFormat, LoggingConfig};

/// Keep alive for the life of the process: dropping flushes the queues.
pub struct LogGuards(#[allow(dead_code)] Vec<WorkerGuard>);

pub fn init(cfg: &LoggingConfig) -> (AccessLog, LogGuards) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(&cfg.level));
    let (writer, app_guard) = tracing_appender::non_blocking(std::io::stderr());
    let builder = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(writer)
        .with_ansi(false)
        .with_target(false);
    // `try_init`: a second call (tests, embedding) must not panic.
    let _ = match cfg.format {
        LogFormat::Json => builder.json().flatten_event(true).try_init(),
        LogFormat::Text => builder.try_init(),
    };

    let (sink, access_guard) = NonBlockingSink::stdout();
    (
        AccessLog::new(&cfg.access_log, &cfg.format, Arc::new(sink)),
        LogGuards(vec![app_guard, access_guard]),
    )
}
