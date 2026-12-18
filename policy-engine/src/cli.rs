// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The command line. It lives in the library so a binary with custom plugins
//! is a few lines: register them, then call [`main`].
//!
//! ```no_run
//! fn main() -> std::process::ExitCode {
//!     let mut registry = policy_engine::Registry::with_builtins();
//!     // registry.register_stage("my_check", |ctx, with| ...);
//!     policy_engine::cli::main(registry)
//! }
//! ```

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use anyhow::{Context, bail};
use clap::{Parser, Subcommand};
use http::{HeaderMap, HeaderName, HeaderValue, Method};
use tokio::sync::watch;

use crate::config::load_path;
use crate::engine::Engine;
use crate::engine::matcher::Tri;
use crate::engine::snapshot::{BuildOptions, Snapshot};
use crate::http::client::ClientCache;
use crate::http::server::{self, ServeOptions};
use crate::http::{admin, path};
use crate::observability::logging;
use crate::observability::metrics::Metrics;
use crate::plugin::{Registry, RequestView};

#[derive(Parser)]
#[command(
    name = "policy-engine",
    version,
    about = "Config-driven policy engine for image/video/LLM APIs"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Serve: proxy requests through the configured policies.
    Run {
        #[arg(
            short,
            long,
            env = "POLICY_ENGINE_CONFIG",
            default_value = "config/policy-engine.yml"
        )]
        config: PathBuf,
    },
    /// Validate a configuration (every file, every stage) and print what it builds.
    Check {
        #[arg(
            short,
            long,
            env = "POLICY_ENGINE_CONFIG",
            default_value = "config/policy-engine.yml"
        )]
        config: PathBuf,
        /// Also print the effective configuration, defaults included.
        #[arg(long)]
        print: bool,
    },
    /// Show which policies would apply to a request, and what would run.
    Explain {
        #[arg(
            short,
            long,
            env = "POLICY_ENGINE_CONFIG",
            default_value = "config/policy-engine.yml"
        )]
        config: PathBuf,
        /// HTTP method, e.g. POST.
        method: String,
        /// Request path (a query string is allowed).
        path: String,
        /// `Name: value`; repeatable.
        #[arg(short = 'H', long = "header")]
        headers: Vec<String>,
        /// A file holding the request body, for policies with `json:` predicates.
        #[arg(long)]
        body: Option<PathBuf>,
    },
}

/// Parse the command line and run it with the given plugin `registry`.
pub fn main(registry: Registry) -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Run { config } => run(config, registry),
        Command::Check { config, print } => check(config, print, registry),
        Command::Explain {
            config,
            method,
            path,
            headers,
            body,
        } => explain(config, method, path, headers, body, registry),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn run(config_path: PathBuf, registry: Registry) -> anyhow::Result<()> {
    let loaded = load_path(&config_path)?;
    let (access, _log_guards) = logging::init(&loaded.config.logging);

    let mut rt = tokio::runtime::Builder::new_multi_thread();
    rt.enable_all().thread_name("policy-engine");
    if loaded.config.server.worker_threads > 0 {
        rt.worker_threads(loaded.config.server.worker_threads);
    }
    let rt = rt.build().context("starting the async runtime")?;
    rt.block_on(serve_forever(loaded, config_path, registry, access))
}

async fn serve_forever(
    loaded: crate::config::Loaded,
    config_path: PathBuf,
    registry: Registry,
    access: crate::observability::access_log::AccessLog,
) -> anyhow::Result<()> {
    let server_cfg = loaded.config.server.clone();
    let engine = Engine::new(
        loaded,
        Some(config_path),
        registry,
        access,
        BuildOptions::default(),
    )?;

    let listen: SocketAddr = server_cfg.listen.parse().context("server.listen")?;
    let listener =
        server::bind(listen, server_cfg.reuse_port).with_context(|| format!("binding {listen}"))?;
    tracing::info!(listen = %listener.local_addr()?, policies = engine.snapshot().policies.len(), "policy engine listening");

    let (stop_tx, stop_rx) = watch::channel(false);
    let stopped = |mut rx: watch::Receiver<bool>| async move {
        let _ = rx.wait_for(|stop| *stop).await;
    };

    let admin_task = match &server_cfg.admin_listen {
        Some(addr) => {
            let addr: SocketAddr = addr.parse().context("server.admin_listen")?;
            let l = server::bind(addr, false)
                .with_context(|| format!("binding admin listener {addr}"))?;
            tracing::info!(listen = %addr, "admin listening (health, metrics, reload)");
            Some(tokio::spawn(admin::serve(
                engine.clone(),
                l,
                stopped(stop_rx.clone()),
            )))
        }
        None => None,
    };

    #[cfg(unix)]
    let reload_task = {
        use tokio::signal::unix::{SignalKind, signal};
        let engine = engine.clone();
        let mut hup = signal(SignalKind::hangup()).context("installing the SIGHUP handler")?;
        tokio::spawn(async move {
            while hup.recv().await.is_some() {
                match engine.reload().await {
                    Ok(s) => tracing::info!(
                        generation = s.generation,
                        policies = s.policies,
                        "configuration reloaded (SIGHUP)"
                    ),
                    Err(e) => {
                        tracing::error!(error = %e, "reload rejected; keeping the running configuration")
                    }
                }
            }
        })
    };

    let data_plane = tokio::spawn(server::serve(
        engine.clone(),
        listener,
        ServeOptions {
            header_read_timeout: server_cfg.header_read_timeout.0,
            max_header_bytes: server_cfg.max_header_bytes.as_usize(),
            graceful_shutdown: server_cfg.graceful_shutdown.0,
        },
        stopped(stop_rx.clone()),
    ));

    wait_for_termination().await;
    tracing::info!("shutdown signal received; draining");
    let _ = stop_tx.send(true);
    data_plane.await.context("data plane task")??;
    if let Some(t) = admin_task {
        let _ = t.await;
    }
    #[cfg(unix)]
    reload_task.abort();
    Ok(())
}

async fn wait_for_termination() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut term = signal(SignalKind::terminate()).expect("SIGTERM handler");
        tokio::select! {
            _ = term.recv() => {}
            _ = tokio::signal::ctrl_c() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

fn build_snapshot(
    config: &Path,
    registry: &Registry,
) -> anyhow::Result<(crate::config::Loaded, Snapshot)> {
    let loaded = load_path(config)?;
    let snapshot = Snapshot::build(
        &loaded,
        registry,
        &Metrics::new(),
        &ClientCache::default(),
        1,
        &BuildOptions {
            require_secrets: false,
        },
    )?;
    Ok((loaded, snapshot))
}

fn check(config: PathBuf, print: bool, registry: Registry) -> anyhow::Result<()> {
    let (loaded, snapshot) = build_snapshot(&config, &registry)?;
    println!(
        "OK: {} policies, {} upstreams, {} llms from {} file(s)",
        snapshot.policies.len(),
        loaded.config.upstreams.len(),
        loaded.config.llms.len(),
        loaded.files.len()
    );
    println!("{}", serde_json::to_string_pretty(&snapshot.describe())?);
    if print {
        println!("---\n{}", serde_yaml_ng::to_string(&loaded.config)?);
    }
    Ok(())
}

fn explain(
    config: PathBuf,
    method: String,
    request_path: String,
    headers: Vec<String>,
    body: Option<PathBuf>,
    registry: Registry,
) -> anyhow::Result<()> {
    let (loaded, snapshot) = build_snapshot(&config, &registry)?;
    let method =
        Method::from_bytes(method.to_ascii_uppercase().as_bytes()).context("invalid method")?;
    let (raw_path, query) = match request_path.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (request_path.as_str(), None),
    };
    let normalized = if loaded.config.server.normalize_paths {
        path::normalize(raw_path)
            .map_err(|e| anyhow::anyhow!("the engine would refuse this path: {e}"))?
    } else {
        raw_path.into()
    };

    let mut header_map = HeaderMap::new();
    for h in &headers {
        let Some((name, value)) = h.split_once(':') else {
            bail!("header {h:?} must look like `Name: value`");
        };
        header_map.append(
            HeaderName::try_from(name.trim())?,
            HeaderValue::try_from(value.trim())?,
        );
    }
    let body_bytes = body
        .map(|p| std::fs::read(&p).with_context(|| format!("reading {}", p.display())))
        .transpose()?
        .map(bytes::Bytes::from);

    let view = RequestView {
        method: &method,
        path: &normalized,
        query,
        headers: &header_map,
        peer: "127.0.0.1:0".parse().expect("static address"),
        body: body_bytes.as_ref(),
    };
    let e = snapshot.explain(&view);

    println!(
        "{method} {normalized}{}",
        query.map(|q| format!("?{q}")).unwrap_or_default()
    );
    println!("\npolicies (execution order):");
    for (name, priority, verdict) in &e.policies {
        let v = match verdict {
            Tri::Yes => "APPLIES",
            Tri::No => "no",
            Tri::NeedsBody => "needs the body to decide (pass --body)",
            Tri::Ambiguous => "AMBIGUOUS body: the engine would answer 400",
        };
        println!("  [{priority:>4}] {name:<32} {v}");
    }
    println!("\nroute: {}", e.route.as_deref().unwrap_or("none -> 404"));
    println!("\nrequest stages:");
    for s in &e.request_stages {
        println!("  {s}");
    }
    println!("\nresponse stages:");
    for s in &e.response_stages {
        println!("  {s}");
    }
    Ok(())
}

/// Used by tests and embedders that want an engine without the CLI.
pub fn engine_from_config(
    config: &std::path::Path,
    registry: Registry,
) -> anyhow::Result<Arc<Engine>> {
    let loaded = load_path(config)?;
    let (access, _guards) = logging::init(&loaded.config.logging);
    std::mem::forget(_guards);
    Ok(Engine::new(
        loaded,
        Some(config.to_path_buf()),
        registry,
        access,
        BuildOptions::default(),
    )?)
}
