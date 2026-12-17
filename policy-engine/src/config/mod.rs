// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Configuration: the YAML schema ([`model`]), scalar units ([`units`]) and the
//! loader ([`loader`]).

pub mod loader;
pub mod model;
pub mod units;

pub use loader::{ConfigError, Loaded, load_path, parse_http_url, parse_str};
pub use model::*;
pub use units::{Dur, Size};
