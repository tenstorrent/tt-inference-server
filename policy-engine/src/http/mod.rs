// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! HTTP plumbing: the listener, the admin API, and the building blocks the
//! engine forwards with.

pub mod admin;
pub mod body_read;
pub mod client;
pub mod headers;
pub mod path;
pub mod server;
pub mod tap;
