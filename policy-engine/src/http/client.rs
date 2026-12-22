// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Outbound HTTP: one pooled hyper client per distinct connection profile.
//! Pools survive config reloads because clients are cached by profile, so a
//! reload does not force every upstream to re-handshake.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;

use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::{TokioExecutor, TokioTimer};

use crate::body::Body;
use crate::config::PoolConfig;

#[cfg(feature = "tls")]
pub type Connector = hyper_rustls::HttpsConnector<HttpConnector>;
#[cfg(not(feature = "tls"))]
pub type Connector = HttpConnector;

pub type HyperClient = Client<Connector, Body>;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ClientKey {
    pub connect_timeout: Duration,
    pub http2: bool,
    pub max_idle_per_host: usize,
    pub idle_timeout: Duration,
}

#[derive(Default)]
pub struct ClientCache {
    clients: Mutex<HashMap<ClientKey, HyperClient>>,
}

impl ClientCache {
    pub fn get(&self, connect_timeout: Duration, http2: bool, pool: &PoolConfig) -> HyperClient {
        let key = ClientKey {
            connect_timeout,
            http2,
            max_idle_per_host: pool.max_idle_per_host,
            idle_timeout: pool.idle_timeout.0,
        };
        let mut clients = self.clients.lock().unwrap_or_else(|e| e.into_inner());
        clients
            .entry(key.clone())
            .or_insert_with(|| build(&key))
            .clone()
    }
}

fn build(key: &ClientKey) -> HyperClient {
    let mut http = HttpConnector::new();
    http.enforce_http(false);
    http.set_nodelay(true);
    http.set_connect_timeout(Some(key.connect_timeout));
    http.set_keepalive(Some(Duration::from_secs(60)));

    #[cfg(feature = "tls")]
    let connector = hyper_rustls::HttpsConnectorBuilder::new()
        .with_webpki_roots()
        .https_or_http()
        .enable_http1()
        .enable_http2()
        .wrap_connector(http);
    #[cfg(not(feature = "tls"))]
    let connector = http;

    let mut builder = Client::builder(TokioExecutor::new());
    builder
        .pool_timer(TokioTimer::new())
        .pool_idle_timeout(key.idle_timeout)
        .pool_max_idle_per_host(key.max_idle_per_host);
    if key.http2 {
        builder.http2_only(true);
    }
    builder.build(connector)
}
