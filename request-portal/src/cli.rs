// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The command line.
//!
//! ```text
//! request-portal sender    -c config.yml          # HTTP in, queue, result out
//! request-portal processor -c config.yml          # queue in, inference server, completion out
//! request-portal check     -c config.yml          # validate, print what it builds
//! request-portal explain   POST /v1/images/generations -H 'x-priority: high'
//! request-portal topics create|list -c config.yml # provision / verify the topics
//! ```

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use anyhow::{Context, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use http::{HeaderMap, HeaderName, HeaderValue, Method};
use tokio::sync::watch;

use crate::bus::admin::{self, Status};
use crate::bus::rabbit::RabbitBus;
use crate::bus::{Bus, kafka::KafkaBus};
use crate::config::model::Config;
use crate::config::{Mode, load_path, redact};
use crate::http::admin::Admin;
use crate::http::path;
use crate::http::server::{self, ServeOptions};
use crate::lifecycle::{random_instance_id, wait_stop};
use crate::observability::logging;
use crate::observability::metrics::Metrics;
use crate::processor::Processor;
use crate::routing::RouteTable;
use crate::sender::{self, Sender, Started};

#[derive(Args)]
struct ConfigArg {
    #[arg(
        short,
        long,
        env = "REQUEST_PORTAL_CONFIG",
        default_value = "config/request-portal.yml"
    )]
    config: PathBuf,
}

#[derive(Parser)]
#[command(
    name = "request-portal",
    version,
    about = "A durable request queue in front of inference servers, on RabbitMQ or Kafka"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum CheckMode {
    Sender,
    Processor,
    Both,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect and recover dead letters.
    Dlq {
        #[arg(
            short,
            long,
            global = true,
            env = "REQUEST_PORTAL_CONFIG",
            default_value = "config/request-portal.yml"
        )]
        config: PathBuf,
        #[command(subcommand)]
        command: DlqCommand,
    },
    /// Sender mode: look like an inference server, queue every request, answer with its result.
    Sender {
        #[command(flatten)]
        config: ConfigArg,
    },
    /// Processor mode: run queued requests on the inference server and report back.
    Processor {
        #[command(flatten)]
        config: ConfigArg,
        /// Serve only these topics (comma-separated), e.g. to dedicate an
        /// instance to `image-priority`. Default: every topic in the config.
        #[arg(long, env = "REQUEST_PORTAL_TOPICS", value_delimiter = ',')]
        topics: Vec<String>,
    },
    /// Validate a configuration and print what it builds.
    Check {
        #[command(flatten)]
        config: ConfigArg,
        /// Which mode's requirements to check.
        #[arg(long, value_enum, default_value = "both")]
        mode: CheckMode,
        /// Also print the effective configuration, defaults included. Values
        /// that can be secrets (upstream headers, credentials in URLs, Kafka
        /// properties such as passwords) are shown as `<redacted>`.
        #[arg(long)]
        print: bool,
    },
    /// Show which route (and so which topic) a request would take.
    Explain {
        #[command(flatten)]
        config: ConfigArg,
        /// HTTP method, e.g. POST.
        method: String,
        /// Request path (a query string is allowed).
        path: String,
        /// `Name: value`; repeatable.
        #[arg(short = 'H', long = "header")]
        headers: Vec<String>,
    },
    /// Create or verify the topics the configuration lists.
    Topics {
        #[command(subcommand)]
        command: TopicsCommand,
    },
}

#[derive(Subcommand)]
enum TopicsCommand {
    /// Create the missing topics (and the completions topic); leave existing ones alone.
    Create {
        #[command(flatten)]
        config: ConfigArg,
    },
    /// Report which topics exist. Exits non-zero if one is missing or its
    /// message-size limit is too small for the configured bodies.
    List {
        #[command(flatten)]
        config: ConfigArg,
    },
}

#[derive(Subcommand)]
enum DlqCommand {
    /// Stream retained failure metadata, one JSON object per line.
    List,
    /// Show the replay chain and any recovered submission ID.
    Inspect {
        #[arg(long)]
        id: uuid::Uuid,
    },
    /// Publish one eligible successor, or check without changing state.
    Replay {
        #[arg(long)]
        id: uuid::Uuid,
        #[arg(long)]
        dry_run: bool,
    },
    /// Run the dedicated opt-in consumer.
    Worker,
}

fn dlq(path: PathBuf, command: DlqCommand) -> anyhow::Result<()> {
    use crate::processor::replay::{Decision, Letter, Replay};
    let cfg = load_path(&path, Mode::Processor)?;
    let _log = logging::init(&cfg.logging);
    if matches!(command, DlqCommand::Worker) && !cfg.dlq_replay.enabled {
        bail!("automatic replay is disabled");
    }
    runtime(cfg.processor.worker_threads, "dlq-replay")?.block_on(async move {
        if let DlqCommand::Inspect { id } = command
            && let Some(dir) = cfg.processor.retry_journal_dir.as_deref()
        {
            let chain = Replay::inspect_journal(dir, id).await?;
            if chain[0]["state"] != "unobserved" && chain[0]["state"] != "terminal_unverified" {
                println!("{chain}");
                return Ok(());
            }
        }
        let metrics = Metrics::new("dlq-replay");
        let topic = cfg
            .processor
            .dead_letter_topic
            .clone()
            .context("missing dead_letter_topic")?;
        let instance = random_instance_id("replay");
        let (id, dry) = match command {
            DlqCommand::Worker => {
                crate::processor::replay::validate_storage(&cfg)?;
                let (tx, rx) = watch::channel(false);
                let (bus, fatal, _probe) = crate::bus::connect(&cfg, &instance, rx.clone()).await?;
                anyhow::ensure!(
                    bus.partition_count(&topic).await? == 1,
                    "expected one DLQ partition"
                );
                let producer = bus.producer();
                let service = Arc::new(Replay::new(cfg, bus, &metrics));
                let ready = move || {
                    if producer.healthy() {
                        Ok(())
                    } else {
                        Err("broker unavailable".to_owned())
                    }
                };
                let _admin = spawn_admin(
                    &service.config.dlq_replay.admin_listen,
                    Admin::new(metrics, ready, serde_json::json!({"mode":"dlq-replay"})),
                    rx.clone(),
                )?;
                let worker = service.worker(rx);
                tokio::pin!(worker);
                tokio::select! {
                    result=&mut worker=>return result,
                    reason=fatal.tripped()=>return Err(fatal_exit(reason)),
                    _=wait_for_termination()=>{tx.send_replace(true);}
                }
                return worker.await;
            }
            DlqCommand::List if cfg.rabbitmq.is_some() => {
                let dir = cfg
                    .processor
                    .retry_journal_dir
                    .as_ref()
                    .context("missing journal")?;
                let mut entries = tokio::fs::read_dir(dir).await?;
                while let Some(entry) = entries.next_entry().await? {
                    if let Some(id) = entry
                        .file_name()
                        .to_str()
                        .and_then(|s| s.strip_suffix(".letter"))
                        .and_then(|s| s.parse().ok())
                    {
                        let letter = Letter::indexed(&cfg, id).await?;
                        println!("{}", serde_json::json!(letter));
                    }
                }
                return Ok(());
            }
            DlqCommand::List => {
                let kafka = KafkaBus::connect(&cfg, &instance)?;
                anyhow::ensure!(
                    kafka.partition_count(&topic).await? == 1,
                    "expected one DLQ partition"
                );
                kafka
                    .history(topic, 0, None, move |d| {
                        if let Some(l) = Letter::parse(&d, &cfg) {
                            println!("{}", serde_json::json!(l));
                        } else {
                            eprintln!("invalid dead letter at offset {}", d.offset);
                        }
                    })
                    .await?;
                return Ok(());
            }
            DlqCommand::Inspect { id } => (id, None),
            DlqCommand::Replay { id, dry_run } => (id, Some(dry_run)),
        };
        let (letter, bus): (Letter, Arc<dyn Bus>) = if cfg.rabbitmq.is_some() {
            let letter = Letter::indexed(&cfg, id).await?;
            if dry.is_none() {
                println!("{}", serde_json::json!(letter));
                return Ok(());
            }
            crate::processor::replay::validate_storage(&cfg)?;
            let bus: Arc<dyn Bus> = if dry == Some(true) {
                // Offline validation must have no publishing capability.
                Arc::new(crate::bus::memory::MemoryBus::new(
                    &cfg.completions.topic,
                    1,
                ))
            } else {
                RabbitBus::connect(&cfg).await?
            };
            (letter, bus)
        } else {
            let kafka = KafkaBus::connect(&cfg, &instance)?;
            anyhow::ensure!(
                kafka.partition_count(&topic).await? == 1,
                "expected one DLQ partition"
            );
            let (tx, mut rx) = tokio::sync::mpsc::channel(1);
            let config = cfg.clone();
            kafka
                .history(topic, 0, None, move |d| {
                    if let Some(l) = Letter::parse(&d, &config)
                        && l.id == id
                    {
                        let _ = tx.try_send(l);
                    }
                })
                .await?;
            let letter = rx
                .recv()
                .await
                .context("no retained dead letter for this ID")?;
            (letter, kafka)
        };
        let service = Replay::new(cfg, bus, &metrics);
        if let Some(dry_run) = dry {
            let decision = service.replay(&letter, dry_run).await?;
            println!("{}", serde_json::json!({"id":id,"decision":decision}));
            if !matches!(
                decision,
                Decision::Eligible | Decision::Published(_) | Decision::Duplicate(_)
            ) {
                bail!("request is not eligible for replay");
            }
        } else {
            println!("{}", serde_json::json!(letter));
        }
        Ok(())
    })
}

pub fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Dlq { config, command } => dlq(config, command),
        Command::Sender { config } => run_sender(config.config),
        Command::Processor { config, topics } => run_processor(config.config, topics),
        Command::Check {
            config,
            mode,
            print,
        } => check(config.config, mode, print),
        Command::Explain {
            config,
            method,
            path,
            headers,
        } => explain(config.config, method, path, headers),
        Command::Topics { command } => match command {
            TopicsCommand::Create { config } => topics(config.config, true),
            TopicsCommand::List { config } => topics(config.config, false),
        },
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn runtime(worker_threads: usize, name: &str) -> anyhow::Result<tokio::runtime::Runtime> {
    let mut rt = tokio::runtime::Builder::new_multi_thread();
    rt.enable_all().thread_name(name);
    if worker_threads > 0 {
        rt.worker_threads(worker_threads);
    }
    rt.build().context("starting the async runtime")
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

/// A Kafka client failed in a way it cannot recover from. Leave with an error
/// so that the supervisor restarts this instance, rather than keep answering
/// `/readyz` with 200 while one of its clients is dead.
fn fatal_exit(reason: String) -> anyhow::Error {
    tracing::error!(%reason, "a broker client failed unrecoverably; exiting so that this instance is restarted");
    anyhow::anyhow!("fatal broker client error: {reason}")
}

/// Serve the admin endpoints until `stop`. `None` disables them.
fn spawn_admin(
    addr: &Option<String>,
    admin: Admin,
    stop: watch::Receiver<bool>,
) -> anyhow::Result<Option<tokio::task::JoinHandle<()>>> {
    let Some(addr) = addr else { return Ok(None) };
    let addr: SocketAddr = addr.parse().context("admin_listen")?;
    let listener =
        server::bind(addr, false).with_context(|| format!("binding the admin listener {addr}"))?;
    tracing::info!(listen = %addr, "admin listening (healthz, readyz, metrics, info)");
    Ok(Some(tokio::spawn(async move {
        let _ = server::serve(admin, listener, ServeOptions::admin(), wait_stop(stop)).await;
    })))
}

// ------------------------------------------------------------------ sender --

fn run_sender(config_path: PathBuf) -> anyhow::Result<()> {
    let config = load_path(&config_path, Mode::Sender)?;
    let _log = logging::init(&config.logging);
    let instance = config
        .sender
        .instance_id
        .clone()
        .unwrap_or_else(|| random_instance_id("sender"));
    runtime(config.sender.worker_threads, "portal-sender")?.block_on(sender_main(config, instance))
}

async fn sender_main(config: Config, instance: String) -> anyhow::Result<()> {
    let metrics = Metrics::new("sender");
    let (probe_stop, probe_rx) = watch::channel(false);
    let (bus, fatal, probe) = crate::bus::connect(&config, &instance, probe_rx).await?;

    // The admin port comes up first so an instance that is still waiting for
    // its topics answers /healthz and says why it is not ready.
    let running: Arc<OnceLock<Arc<Sender>>> = Arc::default();
    let ready = {
        let running = running.clone();
        move || match running.get() {
            None => Err("starting: waiting for the brokers and topics".to_string()),
            Some(s) if !s.healthy() => Err("the brokers are unreachable".to_string()),
            Some(_) => Ok(()),
        }
    };
    let info = serde_json::json!({
        "mode": "sender",
        "instance": instance,
        "version": env!("CARGO_PKG_VERSION"),
        "routes": config.routes.iter().enumerate().map(|(i, r)| serde_json::json!({
            "name": r.name.clone().unwrap_or_else(|| format!("route-{i}")),
            "topic": r.topic,
        })).collect::<Vec<_>>(),
        "completions_topic": config.completions.topic,
        "job_routes": config.jobs.iter().flat_map(|j| &j.routes).map(|r| &r.name).collect::<Vec<_>>(),
    });
    let (admin_stop, admin_rx) = watch::channel(false);
    let admin = spawn_admin(
        &config.sender.admin_listen,
        Admin::new(metrics.clone(), ready, info),
        admin_rx,
    )?;

    let Started {
        sender,
        completions,
        presence,
    } = sender::start(&config, bus.as_ref(), &metrics, &instance).await?;
    let _ = running.set(sender.clone());

    let (pump_stop, pump_rx) = watch::channel(false);
    let presence =
        presence.map(|p| tokio::spawn(sender::pump_presence(sender.clone(), p, pump_rx.clone())));
    let pump = tokio::spawn(sender::pump(sender.clone(), completions, pump_rx));

    let listen: SocketAddr = config.sender.listen.parse().context("sender.listen")?;
    let listener = server::bind(listen, config.sender.reuse_port)
        .with_context(|| format!("binding {listen}"))?;
    tracing::info!(listen = %listener.local_addr()?, instance = %instance, "request portal sender listening");
    let (accept_stop, accept_rx) = watch::channel(false);
    let data_plane = tokio::spawn(server::serve(
        sender.clone(),
        listener,
        ServeOptions {
            header_read_timeout: config.sender.header_read_timeout.0,
            max_header_bytes: config.sender.max_header_bytes.as_usize(),
            graceful_shutdown: config.sender.graceful_shutdown.0,
        },
        wait_stop(accept_rx),
    ));

    tokio::select! {
        _ = wait_for_termination() => {}
        reason = fatal.tripped() => return Err(fatal_exit(reason)),
    }
    tracing::info!(
        parked = sender.parked(),
        "shutdown signal received; draining"
    );
    // New requests are refused, parked ones keep receiving their completions,
    // and only when they are done does the completions reader stop.
    sender.start_draining();
    let _ = accept_stop.send(true);
    data_plane.await.context("data plane task")??;
    sender.close();
    let _ = pump_stop.send(true);
    let _ = pump.await;
    if let Some(p) = presence {
        let _ = p.await;
    }
    bus.producer().flush(Duration::from_secs(10)).await;
    let _ = probe_stop.send(true);
    let _ = probe.await;
    let _ = admin_stop.send(true);
    if let Some(a) = admin {
        let _ = a.await;
    }
    Ok(())
}

// --------------------------------------------------------------- processor --

fn run_processor(config_path: PathBuf, topics: Vec<String>) -> anyhow::Result<()> {
    let config = load_path(&config_path, Mode::Processor)?;
    let _log = logging::init(&config.logging);
    let instance = config
        .processor
        .instance_id
        .clone()
        .unwrap_or_else(|| random_instance_id("processor"));
    let only = (!topics.is_empty()).then_some(topics);
    runtime(config.processor.worker_threads, "portal-processor")?
        .block_on(processor_main(config, instance, only))
}

async fn processor_main(
    config: Config,
    instance: String,
    only: Option<Vec<String>>,
) -> anyhow::Result<()> {
    let metrics = Metrics::new("processor");
    let (probe_stop, probe_rx) = watch::channel(false);
    let (bus, fatal, probe) = crate::bus::connect(&config, &instance, probe_rx).await?;

    let running: Arc<OnceLock<Arc<Processor>>> = Arc::default();
    let ready = {
        let running = running.clone();
        move || match running.get() {
            None => Err("starting: waiting for the brokers and topics".to_string()),
            Some(p) => p.ready(),
        }
    };
    let info = serde_json::json!({
        "mode": "processor",
        "instance": instance,
        "version": env!("CARGO_PKG_VERSION"),
        "consumer_group": config.processor.consumer_group,
    });
    let (admin_stop, admin_rx) = watch::channel(false);
    let admin = spawn_admin(
        &config.processor.admin_listen,
        Admin::new(metrics.clone(), ready, info),
        admin_rx,
    )?;

    let processor = Arc::new(
        Processor::start(&config, bus.clone(), &metrics, &instance, only.as_deref()).await?,
    );
    let _ = running.set(processor.clone());
    tracing::info!(instance = %instance, topics = ?processor.topic_names(), "request portal processor started");

    let (stop, stop_rx) = watch::channel(false);
    let mut run = tokio::spawn({
        let processor = processor.clone();
        async move { processor.run(stop_rx).await }
    });
    let result = tokio::select! {
        _ = wait_for_termination() => {
            tracing::info!("shutdown signal received; finishing the running tasks");
            let _ = stop.send(true);
            run.await.context("processor task")?
        }
        finished = &mut run => finished.context("processor task")?,
        reason = fatal.tripped() => return Err(fatal_exit(reason)),
    };
    let _ = probe_stop.send(true);
    let _ = probe.await;
    let _ = admin_stop.send(true);
    if let Some(a) = admin {
        let _ = a.await;
    }
    result
}

// ------------------------------------------------------ check, explain, topics

fn check(config_path: PathBuf, mode: CheckMode, print: bool) -> anyhow::Result<()> {
    let mode = match mode {
        CheckMode::Sender => Mode::Sender,
        CheckMode::Processor => Mode::Processor,
        CheckMode::Both => Mode::Both,
    };
    // Validated as loaded; printed redacted, since it has every `${ENV}` expanded.
    let config = redact::redacted(&load_path(&config_path, mode)?);
    println!(
        "OK: {} topics, {} routes, {} upstreams",
        config.topics.len(),
        config.routes.len(),
        config.upstreams.len()
    );
    println!("\ntopics:");
    let width = config
        .topics
        .keys()
        .chain(std::iter::once(&config.completions.topic))
        .map(String::len)
        .max()
        .unwrap_or(0)
        .max(20);
    if let Some(r) = &config.rabbitmq {
        println!("  RabbitMQ direct exchange {}", r.exchange);
        println!(
            "  Generation pull (basic.get) when model_ready and queue_size <= {}",
            config.processor.queue_size_threshold.unwrap_or(0)
        );
        for (name, t) in &config.topics {
            println!(
                "  {name:<width$} quorum queue  concurrency {}",
                t.concurrency
            );
        }
        if let Some(q) = &config.processor.dead_letter_topic {
            println!("  {q:<width$} quorum queue (dead letters)");
        }
        println!("  {} exclusive reply queues", config.completions.topic);
    } else {
        for (name, t) in &config.topics {
            println!(
                "  {name:<width$} {:>3} partitions  max message {:>10} B  upstream {:<10} concurrency {}",
                t.partitions,
                t.max_message_bytes.0,
                t.upstream.as_deref().unwrap_or("-"),
                t.concurrency
            );
        }
        println!(
            "  {:<width$} {:>3} partitions  max message {:>10} B  (completions: one partition per sender)",
            config.completions.topic,
            config.completions.partitions,
            config.completions.max_message_bytes.0
        );
    }
    if !config.routes.is_empty() {
        println!("\nroutes (first match wins):");
        for (i, r) in config.routes.iter().enumerate() {
            println!(
                "  [{i}] {:<28} -> {:<width$} {}",
                r.name.clone().unwrap_or_else(|| format!("route-{i}")),
                r.topic,
                serde_json::to_string(&r.matcher)?
            );
        }
    }
    if let Some(j) = &config.jobs {
        println!(
            "\njob routes (a call no route above takes; asked of every processor on {}):",
            j.topic
        );
        for r in &j.routes {
            println!(
                "  {:<28} probe {}  paths {}  lists {}",
                r.name,
                r.probe,
                r.paths.join(" "),
                r.lists.join(" ")
            );
        }
    }
    if print {
        println!("---\n{}", serde_yaml_ng::to_string(&config)?);
    }
    Ok(())
}

fn explain(
    config_path: PathBuf,
    method: String,
    request_path: String,
    headers: Vec<String>,
) -> anyhow::Result<()> {
    let config = load_path(&config_path, Mode::Sender)?;
    let routes = RouteTable::build(&config.routes, &config.topics)
        .map_err(|p| anyhow::anyhow!("invalid routes:\n  - {}", p.join("\n  - ")))?;
    let method =
        Method::from_bytes(method.to_ascii_uppercase().as_bytes()).context("invalid method")?;
    let (raw_path, query) = match request_path.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (request_path.as_str(), None),
    };
    let normalized = path::normalize(raw_path)
        .map_err(|e| anyhow::anyhow!("the sender would refuse this path: {e}"))?;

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

    println!(
        "{method} {normalized}{}",
        query.map(|q| format!("?{q}")).unwrap_or_default()
    );
    println!("\nroutes (first match wins):");
    let mut chosen = None;
    for (route, hit) in routes.explain(&method, &normalized, &header_map) {
        let verdict = match (hit, chosen.is_some()) {
            (true, false) => {
                chosen = Some(route);
                "MATCHES"
            }
            (true, true) => "matches (shadowed by an earlier route)",
            (false, _) => "no",
        };
        println!("  [{}] {:<28} {verdict}", route.index, route.name);
    }
    match chosen {
        Some(r) => println!(
            "\ntopic: {}   (waits up to {}s for the result)",
            r.topic,
            r.timeout
                .unwrap_or(config.sender.request_timeout.0)
                .as_secs()
        ),
        None => {
            let jobs = config
                .jobs
                .as_ref()
                .map(|j| crate::jobs::JobRouteTable::build(&j.routes))
                .transpose()
                .map_err(|p| anyhow::anyhow!("invalid job routes:\n  - {}", p.join("\n  - ")))?;
            match jobs.as_ref().and_then(|t| t.find(&normalized)) {
                Some(crate::jobs::Hit::Job(route, job)) => println!(
                    "\ntopic: none\njob route: {} (job {job}) -> every processor asks its server {}, the owner answers",
                    route.name,
                    route.probe_path(job)
                ),
                Some(crate::jobs::Hit::List(route)) => println!(
                    "\ntopic: none\njob route: {} (a list) -> every processor's server is asked, the lists are joined",
                    route.name
                ),
                None => println!("\ntopic: none -> the sender answers 404"),
            }
        }
    }
    Ok(())
}

fn topics(config_path: PathBuf, create: bool) -> anyhow::Result<()> {
    let config = load_path(&config_path, Mode::Admin)?;
    let specs = admin::topic_specs(&config);
    let rt = runtime(1, "portal-admin")?;
    if config.rabbitmq.is_some() {
        return rt.block_on(async { RabbitBus::connect(&config).await?.topology(create).await });
    }
    let reports = rt.block_on(async {
        if create {
            admin::create_missing(&config, &specs).await
        } else {
            admin::inspect(&config, &specs).await
        }
    })?;

    let mut problems = 0;
    for r in &reports {
        let (status, partitions) = match &r.status {
            Status::Created => ("created".to_string(), r.spec.partitions as usize),
            Status::Exists { partitions, .. } => ("exists".to_string(), *partitions),
            Status::Missing => ("MISSING".to_string(), 0),
        };
        print!("{:<30} {status:<8} {partitions:>3} partitions", r.spec.name);
        if let Some(w) = r.warning() {
            print!("   WARNING: {w}");
            problems += 1;
        }
        if r.status == Status::Missing {
            problems += 1;
        }
        println!();
    }
    if problems > 0 {
        bail!(
            "{problems} problem(s){}",
            if create {
                ""
            } else {
                "; `request-portal topics create` fixes missing topics"
            }
        );
    }
    Ok(())
}
