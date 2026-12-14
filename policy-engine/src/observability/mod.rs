// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Observability: Prometheus metrics ([`metrics`]), the access log
//! ([`access_log`]) and process logging setup ([`logging`]).

pub mod access_log;
pub mod logging;
pub mod metrics;
