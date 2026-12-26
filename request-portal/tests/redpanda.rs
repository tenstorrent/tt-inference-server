// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The same system against a real Redpanda (or Kafka) broker.
//!
//! These tests need a broker and skip themselves without one:
//!
//! ```text
//! REQUEST_PORTAL_TEST_BROKERS=127.0.0.1:9092 cargo test --test redpanda -- --nocapture
//! ```
//!
//! For a broker that wants mutual TLS, also set `REQUEST_PORTAL_TEST_TLS_CA`,
//! `REQUEST_PORTAL_TEST_TLS_CERT` and `REQUEST_PORTAL_TEST_TLS_KEY` to PEM files.
//!
//! Every test creates topics with a name of its own and deletes them at the end,
//! so they can share a broker with each other and with anything else running on
//! it. A processor that must die for real (SIGKILL, no goodbye to the broker) is
//! the actual binary in a child process.

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use common::{Answer, MockInference, MockJobServer, send};
use http::StatusCode;
use rdkafka::admin::{AdminClient, AdminOptions, NewTopic, TopicReplication};
use rdkafka::client::DefaultClientContext;
use rdkafka::config::ClientConfig;
use rdkafka::consumer::{Consumer as _, StreamConsumer};
use rdkafka::message::{Headers as _, Message};
use request_portal::bus::Bus;
use request_portal::bus::admin::{self, Status};
use request_portal::bus::kafka::KafkaBus;
use request_portal::config::Mode;
use request_portal::config::loader::parse_with_env;
use request_portal::config::model::Config;
use request_portal::http::server::{self, ServeOptions};
use request_portal::lifecycle::wait_stop;
use request_portal::observability::metrics::Metrics;
use request_portal::processor::Processor;
use request_portal::sender::{self, Sender, Started};
use tokio::sync::watch;
use tokio::task::{JoinHandle, JoinSet};

fn brokers() -> Option<String> {
    std::env::var("REQUEST_PORTAL_TEST_BROKERS")
        .ok()
        .filter(|s| !s.trim().is_empty())
}

/// CA, client certificate and client key, when the broker wants mutual TLS.
fn tls() -> Option<[String; 3]> {
    let var = |name: &str| std::env::var(name).ok().filter(|s| !s.trim().is_empty());
    Some([
        var("REQUEST_PORTAL_TEST_TLS_CA")?,
        var("REQUEST_PORTAL_TEST_TLS_CERT")?,
        var("REQUEST_PORTAL_TEST_TLS_KEY")?,
    ])
}

/// The `security` entry of the `kafka:` mapping, ready to append to it.
fn security_yaml() -> String {
    match tls() {
        Some([ca, cert, key]) => format!(
            ", security: {{ protocol: ssl, tls: {{ ca_file: '{ca}', cert_file: '{cert}', key_file: '{key}' }} }}"
        ),
        None => String::new(),
    }
}

/// A client of our own, outside the portal, that reaches the same broker.
fn client_config(brokers: &str) -> ClientConfig {
    let mut c = ClientConfig::new();
    c.set("bootstrap.servers", brokers);
    if let Some([ca, cert, key]) = tls() {
        c.set("security.protocol", "ssl")
            .set("ssl.ca.location", ca)
            .set("ssl.certificate.location", cert)
            .set("ssl.key.location", key);
    }
    c
}

macro_rules! require_broker {
    () => {
        match brokers() {
            Some(b) => b,
            None => {
                eprintln!(
                    "SKIPPED {}: set REQUEST_PORTAL_TEST_BROKERS (for example 127.0.0.1:9092) to run the Redpanda tests",
                    module_path!()
                );
                return;
            }
        }
    };
}

struct Builder {
    brokers: String,
    topics: String,
    routes: String,
    sender: String,
    processor: String,
    completions: String,
    kafka_extra: String,
    processors: usize,
    mock: Option<MockInference>,
    mock_url: Option<String>,
}

/// A deployment on the broker: topics, one sender, some processors, a mock inference server.
struct Rp {
    brokers: String,
    prefix: String,
    yaml: String,
    config: Config,
    bus: Arc<KafkaBus>,
    sender: Arc<Sender>,
    base: String,
    mock: MockInference,
    stop_accept: watch::Sender<bool>,
    stop_pump: watch::Sender<bool>,
    stop_processors: watch::Sender<bool>,
    processors: Vec<JoinHandle<anyhow::Result<()>>>,
    started: usize,
}

impl Rp {
    fn builder(brokers: String) -> Builder {
        Builder {
            brokers,
            topics: "{ {p}-image: { partitions: 6, upstream: mock, concurrency: 16 } }".into(),
            routes: "[ { name: all, topic: '{p}-image' } ]".into(),
            sender: "{ request_timeout: 60s, admin_listen: null }".into(),
            processor: "{ admin_listen: null, graceful_shutdown: 10s }".into(),
            completions: "{ topic: '{p}-completions', partitions: 8 }".into(),
            kafka_extra: String::new(),
            processors: 1,
            mock: None,
            mock_url: None,
        }
    }
}

impl Builder {
    fn topics(mut self, v: &str) -> Self {
        self.topics = v.into();
        self
    }

    fn sender(mut self, v: &str) -> Self {
        self.sender = v.into();
        self
    }

    fn processors(mut self, n: usize) -> Self {
        self.processors = n;
        self
    }

    /// Raw YAML appended to the `kafka:` mapping, for example `, extra: { ... }`.
    fn kafka_extra(mut self, yaml: &str) -> Self {
        self.kafka_extra = yaml.into();
        self
    }

    fn mock(mut self, m: MockInference) -> Self {
        self.mock = Some(m);
        self
    }

    /// Point the processor at a server other than [`MockInference`].
    fn mock_url(mut self, url: String) -> Self {
        self.mock_url = Some(url);
        self
    }

    async fn start(self) -> Rp {
        let prefix = format!("rp{}", &uuid::Uuid::now_v7().simple().to_string()[20..28]);
        let mock = match self.mock {
            Some(m) => m,
            None => MockInference::echo().await,
        };
        let sub = |s: &str| s.replace("{p}", &prefix);
        let yaml = format!(
            "version: 1\nkafka: {{ brokers: '{}', consumer: {{ session_timeout: 6s }}{}{} }}\ncompletions: {}\ntopics: {}\nroutes: {}\nupstreams: {{ mock: {{ url: '{}' }} }}\nsender: {}\nprocessor: {}\nlogging: {{ level: warn }}\n",
            self.brokers,
            security_yaml(),
            self.kafka_extra,
            sub(&self.completions),
            sub(&self.topics),
            sub(&self.routes),
            self.mock_url.clone().unwrap_or_else(|| mock.url()),
            sub(&self.sender),
            sub(&self.processor),
        );
        let config = parse_with_env(&yaml, std::path::Path::new("rp.yml"), Mode::Both, &|_| None)
            .unwrap_or_else(|e| panic!("bad test config: {e}"));

        let created = admin::create_missing(&config, &admin::topic_specs(&config))
            .await
            .expect("creating topics");
        assert!(
            created.iter().all(|r| r.status == Status::Created),
            "{created:?}"
        );

        let bus = KafkaBus::connect(&config, "test-sender").expect("connecting to the broker");
        let metrics = Metrics::new("test");
        let Started {
            sender,
            completions,
            ..
        } = sender::start(&config, bus.as_ref(), &metrics, "test-sender")
            .await
            .unwrap();
        let (stop_pump, pump_rx) = watch::channel(false);
        tokio::spawn(sender::pump(sender.clone(), completions, pump_rx));
        let listener = server::bind("127.0.0.1:0".parse().unwrap(), false).unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (stop_accept, accept_rx) = watch::channel(false);
        // Both run until their stop flag is set (when the `Rp` is dropped).
        tokio::spawn(server::serve(
            sender.clone(),
            listener,
            ServeOptions {
                header_read_timeout: Duration::from_secs(5),
                max_header_bytes: 64 * 1024,
                graceful_shutdown: Duration::from_secs(10),
            },
            wait_stop(accept_rx),
        ));
        let (stop_processors, _) = watch::channel(false);
        let mut rp = Rp {
            brokers: self.brokers,
            prefix,
            yaml,
            config,
            bus,
            sender,
            base,
            mock,
            stop_accept,
            stop_pump,
            stop_processors,
            processors: Vec::new(),
            started: 0,
        };
        for _ in 0..self.processors {
            rp.start_processor().await;
        }
        rp
    }
}

impl Rp {
    /// Another in-process processor instance, with metrics of its own.
    async fn start_processor(&mut self) -> Metrics {
        self.started += 1;
        let metrics = Metrics::new("test");
        let bus: Arc<dyn Bus> = self.bus.clone();
        let processor = Arc::new(
            Processor::start(
                &self.config,
                bus,
                &metrics,
                &format!("test-processor-{}", self.started),
                None,
            )
            .await
            .unwrap(),
        );
        let rx = self.stop_processors.subscribe();
        self.processors
            .push(tokio::spawn(async move { processor.run(rx).await }));
        metrics
    }

    /// Stop the in-process processors gracefully (running tasks finish, offsets are committed).
    async fn stop_processors(&mut self) {
        let _ = self.stop_processors.send(true);
        for p in self.processors.drain(..) {
            p.await.unwrap().unwrap();
        }
        self.stop_processors = watch::channel(false).0;
    }

    fn topic(&self, name: &str) -> String {
        format!("{}-{name}", self.prefix)
    }

    async fn post(&self, body: impl Into<Bytes>) -> common::Reply {
        send(
            &self.base,
            "POST",
            "/v1/images/generations",
            &[("content-type", "application/json")],
            body.into(),
        )
        .await
    }
}

impl Drop for Rp {
    fn drop(&mut self) {
        let _ = self.stop_accept.send(true);
        let _ = self.stop_pump.send(true);
        let _ = self.stop_processors.send(true);
        for p in &self.processors {
            p.abort();
        }
        let brokers = self.brokers.clone();
        let topics: Vec<String> = admin::topic_specs(&self.config)
            .into_iter()
            .map(|s| s.name)
            .collect();
        // Best effort, on a thread of its own: Drop cannot await.
        let _ = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async {
                let admin = admin_client(&brokers);
                let names: Vec<&str> = topics.iter().map(String::as_str).collect();
                let _ = admin.delete_topics(&names, &AdminOptions::new()).await;
            });
        })
        .join();
    }
}

fn admin_client(brokers: &str) -> AdminClient<DefaultClientContext> {
    client_config(brokers).create().unwrap()
}

/// What is on a topic, read from the start by a consumer that is not ours.
async fn peek(brokers: &str, topic: &str, want: usize) -> Vec<(Vec<(String, Vec<u8>)>, Vec<u8>)> {
    let consumer: StreamConsumer = client_config(brokers)
        .set("group.id", format!("peek-{}", uuid::Uuid::now_v7()))
        .set("auto.offset.reset", "earliest")
        .set("enable.auto.commit", "false")
        .set("fetch.message.max.bytes", "67108864")
        .create()
        .unwrap();
    consumer.subscribe(&[topic]).unwrap();
    let mut out = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(20);
    while out.len() < want && Instant::now() < deadline {
        if let Ok(Ok(m)) = tokio::time::timeout(Duration::from_secs(2), consumer.recv()).await {
            let headers = m
                .headers()
                .map(|hs| {
                    (0..hs.count())
                        .map(|i| {
                            let h = hs.get(i);
                            (h.key.to_string(), h.value.unwrap_or_default().to_vec())
                        })
                        .collect()
                })
                .unwrap_or_default();
            out.push((headers, m.payload().unwrap_or_default().to_vec()));
        }
    }
    out
}

fn header<'a>(headers: &'a [(String, Vec<u8>)], key: &str) -> &'a str {
    headers
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| std::str::from_utf8(v).unwrap())
        .unwrap_or_else(|| panic!("no {key} header"))
}

// ------------------------------------------------------------------- tests --

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_request_round_trips_through_redpanda_and_the_envelope_is_what_we_document() {
    let brokers = require_broker!();
    let mock =
        MockInference::start(|req| Answer::ok(req.body.clone()).header("x-generation-time", "1.5"))
            .await;
    let rp = Rp::builder(brokers.clone()).mock(mock).start().await;

    let r = send(
        &rp.base,
        "POST",
        "/v1/images/generations?n=2",
        &[
            ("content-type", "application/json"),
            ("authorization", "Bearer k"),
            ("x-tag", "a"),
            ("x-tag", "b"),
        ],
        r#"{"prompt":"a cat"}"#,
    )
    .await;

    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(r.text(), r#"{"prompt":"a cat"}"#);
    assert_eq!(r.header("x-generation-time"), "1.5");
    let seen = &rp.mock.seen()[0];
    assert_eq!(seen.target, "/v1/images/generations?n=2");
    assert!(
        !seen.headers.contains_key("authorization"),
        "the caller's key is not forwarded by default"
    );
    assert_eq!(seen.headers.get_all("x-tag").iter().count(), 2);

    // What is actually on the topic: the body verbatim as the value, everything else in headers.
    let on_topic = peek(&brokers, &rp.topic("image"), 1).await;
    assert_eq!(on_topic.len(), 1);
    let (headers, value) = &on_topic[0];
    assert_eq!(
        value, br#"{"prompt":"a cat"}"#,
        "the record value is the request body, untouched"
    );
    assert_eq!(header(headers, "tt-v"), "1");
    assert_eq!(header(headers, "tt-kind"), "request");
    assert_eq!(header(headers, "tt-id"), r.header("x-portal-id"));
    assert_eq!(header(headers, "tt-method"), "POST");
    assert_eq!(header(headers, "tt-path"), "/v1/images/generations");
    assert_eq!(header(headers, "tt-query"), "n=2");
    assert_eq!(header(headers, "tt-route"), "all");
    assert_eq!(header(headers, "h-content-type"), "application/json");
    assert_eq!(
        header(headers, "tt-reply-topic"),
        rp.config.completions.topic
    );
    assert_eq!(header(headers, "tt-reply-to"), "test-sender");
    assert_eq!(headers.iter().filter(|(k, _)| k == "h-x-tag").count(), 2);
    assert!(
        headers.iter().all(|(k, _)| k != "h-authorization"),
        "the caller's key never reaches the topic, where it would sit for the retention"
    );

    let done = peek(&brokers, &rp.config.completions.topic, 1).await;
    assert_eq!(header(&done[0].0, "tt-kind"), "completion");
    assert_eq!(header(&done[0].0, "tt-outcome"), "ok");
    assert_eq!(header(&done[0].0, "tt-status"), "200");
    assert_eq!(done[0].1, br#"{"prompt":"a cat"}"#.to_vec());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bodies_far_beyond_the_brokers_default_limit_travel_in_both_directions() {
    let brokers = require_broker!();
    let rp = Rp::builder(brokers).start().await;

    // 8 MiB of every byte value, in and (echoed) back out: the broker's default
    // message limit is 1 MiB, so this only works because the topics were
    // created with the limit the config asks for.
    let body: Vec<u8> = (0..=255u8).cycle().take(8 * 1024 * 1024).collect();
    let started = Instant::now();
    let r = send(
        &rp.base,
        "POST",
        "/upload",
        &[("content-type", "application/octet-stream")],
        body.clone(),
    )
    .await;

    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_eq!(r.body.len(), body.len());
    assert!(r.body == body, "the echoed body differs");
    eprintln!("8 MiB each way through Redpanda: {:?}", started.elapsed());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_body_over_the_topics_limit_is_refused_by_the_sender_before_the_broker_sees_it() {
    let brokers = require_broker!();
    let rp = Rp::builder(brokers)
        .topics("{ {p}-image: { partitions: 2, upstream: mock, max_message_bytes: 2MiB } }")
        .start()
        .await;

    let r = rp.post(vec![b'a'; 3 * 1024 * 1024]).await;

    assert_eq!(r.status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(r.json()["error"]["code"], "body_too_large");
    assert_eq!(rp.mock.calls(), 0);
    assert_eq!(
        rp.post(vec![b'a'; 1024 * 1024]).await.status,
        StatusCode::OK,
        "within the limit is fine"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_processors_of_a_group_share_a_topics_partitions() {
    let brokers = require_broker!();
    let mock =
        MockInference::start(|req| Answer::ok(req.body.clone()).delay(Duration::from_millis(10)))
            .await;
    let mut rp = Rp::builder(brokers).mock(mock).processors(1).start().await;
    let second = rp.start_processor().await;

    // The group needs a moment to settle; keep the load on until both are working.
    let done = |m: &Metrics| -> f64 {
        m.render()
            .lines()
            .find_map(|l| {
                l.split_once(' ')
                    .filter(|(k, _)| k.contains("tasks_total") && k.contains(r#"result="ok""#))
                    .and_then(|(_, v)| v.parse().ok())
            })
            .unwrap_or(0.0)
    };
    let mut sent = 0;
    let started = Instant::now();
    while done(&second) == 0.0 && started.elapsed() < Duration::from_secs(60) {
        let mut set = JoinSet::new();
        for i in 0..60 {
            let base = rp.base.clone();
            set.spawn(async move {
                send(&base, "POST", "/x", &[], format!("warm-{i}"))
                    .await
                    .status
            });
        }
        while let Some(s) = set.join_next().await {
            assert_eq!(s.unwrap(), StatusCode::OK);
            sent += 1;
        }
    }
    assert!(
        done(&second) > 0.0,
        "the second processor never got a partition"
    );
    eprintln!(
        "both processors working after {sent} requests, {:?}",
        started.elapsed()
    );

    // Now every request is answered correctly with work spread over both.
    let mut set = JoinSet::new();
    for i in 0..300 {
        let base = rp.base.clone();
        set.spawn(async move {
            let body = format!("body-{i}");
            let r = send(&base, "POST", "/x", &[], body.clone()).await;
            r.status == StatusCode::OK && r.text() == body
        });
    }
    while let Some(ok) = set.join_next().await {
        assert!(ok.unwrap());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_finished_task_is_not_run_again_after_the_processor_restarts() {
    let brokers = require_broker!();
    let mut rp = Rp::builder(brokers).start().await;
    for i in 0..20 {
        assert_eq!(rp.post(format!("{i}")).await.status, StatusCode::OK);
    }
    assert_eq!(rp.mock.calls(), 20);

    // A graceful stop commits what was acknowledged and leaves the group.
    rp.stop_processors().await;
    rp.start_processor().await;
    tokio::time::sleep(Duration::from_secs(8)).await;

    assert_eq!(
        rp.mock.calls(),
        20,
        "the replacement re-read finished tasks: offsets were not committed"
    );
    assert_eq!(
        rp.post("after").await.status,
        StatusCode::OK,
        "and it works"
    );
    assert_eq!(rp.mock.calls(), 21);
}

/// The processor as a real process, to be killed for real.
struct ChildProcessor {
    child: std::process::Child,
    _config: tempfile::NamedTempFile,
}

impl ChildProcessor {
    fn spawn(rp: &Rp) -> Self {
        use std::io::Write;
        let mut file = tempfile::Builder::new().suffix(".yml").tempfile().unwrap();
        file.write_all(rp.yaml.as_bytes()).unwrap();
        let child = std::process::Command::new(env!("CARGO_BIN_EXE_request-portal"))
            .args(["processor", "-c"])
            .arg(file.path())
            .env("RUST_LOG", "warn")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::inherit())
            .spawn()
            .expect("starting the processor binary");
        Self {
            child,
            _config: file,
        }
    }

    /// SIGKILL: no shutdown, no leaving the group, nothing committed.
    fn kill(&mut self) {
        self.child.kill().unwrap();
        let _ = self.child.wait();
    }

    /// How the process ended, if it ends on its own within `timeout`.
    async fn exited(&mut self, timeout: Duration) -> Option<std::process::ExitStatus> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return Some(status);
            }
            if Instant::now() >= deadline {
                return None;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
}

impl Drop for ChildProcessor {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_task_running_when_its_processor_is_killed_is_run_again_by_another() {
    let brokers = require_broker!();
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let seen = calls.clone();
    let mock = MockInference::start(move |_| {
        if seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
            Answer::ok("from the processor that died").delay(Duration::from_secs(20))
        } else {
            Answer::ok("from the survivor")
        }
    })
    .await;
    // One partition, so exactly one processor owns the task.
    let mut rp = Rp::builder(brokers)
        .topics("{ {p}-image: { partitions: 1, upstream: mock, concurrency: 4 } }")
        .mock(mock)
        .processors(0)
        .start()
        .await;

    let mut doomed = ChildProcessor::spawn(&rp);
    let base = rp.base.clone();
    let caller = tokio::spawn(async move { send(&base, "POST", "/x", &[], "job").await });
    let started = Instant::now();
    while rp.mock.calls() == 0 {
        assert!(
            started.elapsed() < Duration::from_secs(60),
            "the child processor never picked the task up"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // The survivor joins, the first processor dies mid-task. The broker notices
    // after the session timeout (6s here) and gives the partition to the survivor,
    // which starts from the last committed offset: before the unfinished task.
    rp.start_processor().await;
    doomed.kill();

    let r = caller.await.unwrap();
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(
        r.text(),
        "from the survivor",
        "the caller got the re-run's answer"
    );
    assert_eq!(
        rp.mock.calls(),
        2,
        "at-least-once: ran twice, answered once"
    );
    eprintln!(
        "recovered from a killed processor in {:?}",
        started.elapsed()
    );
}

/// Kill the processor after the mock has accepted a generation job, then let
/// another processor redeliver the same portal request.
///
/// When `wait_until_complete` is false, J1's execution stays held until after
/// SIGKILL so a slow runner cannot turn the accept window into the completed
/// window. When it is true, J1 is allowed to finish before the kill.
async fn kill_after_job_event(
    brokers: String,
    wait_until_complete: bool,
) -> (common::Reply, MockJobServer) {
    let hold_execution = !wait_until_complete;
    let jobs = MockJobServer::start(Duration::from_millis(400), true, hold_execution).await;
    let mut rp = Rp::builder(brokers)
        .topics("{ {p}-image: { partitions: 1, upstream: mock, concurrency: 4 } }")
        .mock_url(jobs.url())
        .processors(0)
        .start()
        .await;

    let mut doomed = ChildProcessor::spawn(&rp);
    let base = rp.base.clone();
    let caller = tokio::spawn(async move {
        send(
            &base,
            "POST",
            "/v1/generations/lightricks/ltx-2.3-fast",
            &[("content-type", "application/json")],
            r#"{"prompt":"a cat"}"#,
        )
        .await
    });

    let started = Instant::now();
    loop {
        let accepted = jobs.jobs();
        if let Some(job) = accepted.first()
            && (!wait_until_complete || job.completed())
        {
            break;
        }
        assert!(
            started.elapsed() < Duration::from_secs(60),
            "the mock never accepted the generation job"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    rp.start_processor().await;
    doomed.kill();
    if wait_until_complete {
        assert!(
            jobs.jobs()[0].completed(),
            "the first job finished before the processor was killed"
        );
    } else {
        assert!(
            !jobs.jobs()[0].completed(),
            "the first job was still unfinished when the processor was killed"
        );
        jobs.release_execution();
    }
    jobs.release();

    let reply = caller.await.unwrap();
    (reply, jobs)
}

fn assert_duplicate_generation_jobs(reply: &common::Reply, jobs: &MockJobServer) {
    assert_eq!(reply.status, StatusCode::ACCEPTED);
    let accepted = jobs.jobs();
    assert_eq!(
        accepted.len(),
        2,
        "redelivery currently accepts a second generation job: {accepted:?}"
    );
    assert_eq!(
        accepted[0].portal_id, accepted[1].portal_id,
        "Kafka redelivery preserves x-portal-id"
    );
    assert_ne!(
        accepted[0].job_id, accepted[1].job_id,
        "the media server mints a new job id for the redelivered submit"
    );
    assert_eq!(
        reply.json()["id"],
        accepted[1].job_id,
        "the caller receives the survivor's job, not the first accepted job"
    );
    assert_eq!(reply.header("x-portal-id"), accepted[0].portal_id);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_generation_submit_creates_one_job_when_the_processor_stays_up() {
    let brokers = require_broker!();
    let jobs = MockJobServer::start(Duration::from_millis(50), false, false).await;
    let rp = Rp::builder(brokers)
        .topics("{ {p}-image: { partitions: 1, upstream: mock, concurrency: 4 } }")
        .mock_url(jobs.url())
        .start()
        .await;

    let reply = send(
        &rp.base,
        "POST",
        "/v1/generations/lightricks/ltx-2.3-fast",
        &[("content-type", "application/json")],
        r#"{"prompt":"a cat"}"#,
    )
    .await;

    assert_eq!(reply.status, StatusCode::ACCEPTED);
    let accepted = jobs.jobs();
    assert_eq!(accepted.len(), 1, "a healthy submit creates one job");
    assert_eq!(reply.json()["id"], accepted[0].job_id);
    assert_eq!(reply.header("x-portal-id"), accepted[0].portal_id);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn killing_the_processor_after_job_accept_creates_a_second_generation_job() {
    let brokers = require_broker!();
    let (reply, jobs) = kill_after_job_event(brokers, false).await;
    // Current at-least-once behaviour, tracked by #5803: the first job keeps
    // running, and redelivery submits again because the media server does not
    // reuse x-portal-id. The desired rule is one job per portal request.
    assert_duplicate_generation_jobs(&reply, &jobs);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn killing_the_processor_after_job_completion_still_creates_a_second_generation_job() {
    let brokers = require_broker!();
    let (reply, jobs) = kill_after_job_event(brokers, true).await;
    assert!(
        jobs.jobs()[0].completed(),
        "the first job finished before the processor was killed"
    );
    // Same gap as the accept window: a completed job is not reused on
    // redelivery. #5803 asks that this start no second generation.
    assert_duplicate_generation_jobs(&reply, &jobs);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_processor_fenced_by_a_duplicate_static_member_exits_instead_of_idling() {
    let brokers = require_broker!();
    let mut rp = Rp::builder(brokers)
        .topics("{ {p}-image: { partitions: 2, upstream: mock, concurrency: 4 } }")
        .kafka_extra(", extra: { group.instance.id: duplicate }")
        .processors(0)
        .start()
        .await;

    let mut first = ChildProcessor::spawn(&rp);
    assert_eq!(
        rp.post("a").await.status,
        StatusCode::OK,
        "the first processor is a working member"
    );

    // The same static id: the broker hands the membership to the newcomer and
    // fences the first. librdkafka calls that fatal; a processor that merely
    // logged it would stay "ready" and consume nothing, for ever.
    rp.start_processor().await;
    let status = first
        .exited(Duration::from_secs(60))
        .await
        .expect("the fenced processor is still running");
    assert!(
        !status.success(),
        "it must fail, so that a supervisor restarts it: {status}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn senders_sharing_a_reply_partition_on_the_broker_still_get_only_their_own_answers() {
    let brokers = require_broker!();
    let rp = Rp::builder(brokers)
        .sender("{ request_timeout: 60s, admin_listen: null, reply_partition: 3 }")
        .start()
        .await;

    // A second sender on the same bus and partition.
    let metrics_b = Metrics::new("test");
    let bus_b = KafkaBus::connect(&rp.config, "sender-b").unwrap();
    let Started {
        sender: sender_b,
        completions,
        ..
    } = sender::start(&rp.config, bus_b.as_ref(), &metrics_b, "sender-b")
        .await
        .unwrap();
    assert_eq!(sender_b.reply().partition, rp.sender.reply().partition);
    let (stop_b, rx_b) = watch::channel(false);
    let pump_b = tokio::spawn(sender::pump(sender_b.clone(), completions, rx_b.clone()));
    let listener = server::bind("127.0.0.1:0".parse().unwrap(), false).unwrap();
    let base_b = format!("http://{}", listener.local_addr().unwrap());
    let serve_b = tokio::spawn(server::serve(
        sender_b.clone(),
        listener,
        ServeOptions {
            header_read_timeout: Duration::from_secs(5),
            max_header_bytes: 65536,
            graceful_shutdown: Duration::from_secs(5),
        },
        wait_stop(rx_b),
    ));

    let mut set = JoinSet::new();
    for i in 0..200 {
        let base = if i % 2 == 0 {
            rp.base.clone()
        } else {
            base_b.clone()
        };
        set.spawn(async move {
            let body = format!("body-{i}");
            let r = send(&base, "POST", "/x", &[], body.clone()).await;
            r.status == StatusCode::OK && r.text() == body
        });
    }
    while let Some(ok) = set.join_next().await {
        assert!(ok.unwrap(), "an answer reached the wrong caller");
    }
    assert!(
        metrics_b
            .render()
            .contains(r#"portal_sender_completions_total{result="foreign"}"#)
    );

    let _ = stop_b.send(true);
    let _ = serve_b.await;
    let _ = pump_b.await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn provisioning_is_idempotent_and_flags_a_topic_whose_message_limit_is_too_small() {
    let brokers = require_broker!();
    let prefix = format!("rp{}", &uuid::Uuid::now_v7().simple().to_string()[20..28]);
    let security = security_yaml();
    let yaml = format!(
        "version: 1\nkafka: {{ brokers: '{brokers}'{security} }}\ncompletions: {{ topic: '{prefix}-done', partitions: 3, max_message_bytes: 16MiB }}\ntopics: {{ {prefix}-a: {{ partitions: 2, max_message_bytes: 8MiB }} }}\n"
    );
    let config = parse_with_env(&yaml, std::path::Path::new("t"), Mode::Admin, &|_| None).unwrap();
    let specs = admin::topic_specs(&config);

    let first = admin::create_missing(&config, &specs).await.unwrap();
    assert!(
        first.iter().all(|r| r.status == Status::Created),
        "{first:?}"
    );
    let again = admin::create_missing(&config, &specs).await.unwrap();
    for r in &again {
        let Status::Exists {
            partitions,
            max_message_bytes,
        } = &r.status
        else {
            panic!("{r:?}")
        };
        assert_eq!(*partitions as u32, r.spec.partitions);
        assert_eq!(
            max_message_bytes.map(|b| b.to_string()),
            Some(r.spec.config["max.message.bytes"].clone())
        );
        assert!(r.warning().is_none());
    }

    // A topic someone created by hand with the broker defaults: 1 MiB.
    let hand = format!("{prefix}-hand");
    let client = admin_client(&brokers);
    client
        .create_topics(
            [&NewTopic::new(&hand, 1, TopicReplication::Fixed(1))],
            &AdminOptions::new(),
        )
        .await
        .unwrap();
    let mut wants = specs[0].clone();
    wants.name = hand.clone();
    let report = admin::inspect(&config, &[wants]).await.unwrap();
    let warning = report[0]
        .warning()
        .expect("a 1 MiB topic cannot carry 8 MiB bodies");
    assert!(
        warning.contains("large bodies will be rejected"),
        "{warning}"
    );

    let all: Vec<String> = specs.iter().map(|s| s.name.clone()).chain([hand]).collect();
    let names: Vec<&str> = all.iter().map(String::as_str).collect();
    let _ = client.delete_topics(&names, &AdminOptions::new()).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_missing_topic_stops_the_sender_at_startup_and_says_what_to_do() {
    let brokers = require_broker!();
    let prefix = format!("rp{}", &uuid::Uuid::now_v7().simple().to_string()[20..28]);
    let security = security_yaml();
    let yaml = format!(
        "version: 1\nkafka: {{ brokers: '{brokers}'{security} }}\ncompletions: {{ topic: '{prefix}-done' }}\ntopics: {{ {prefix}-a: {{}} }}\nroutes: [{{ topic: '{prefix}-a' }}]\nsender: {{ startup_timeout: 3s, admin_listen: null }}\n"
    );
    let config = parse_with_env(&yaml, std::path::Path::new("t"), Mode::Sender, &|_| None).unwrap();
    let bus = KafkaBus::connect(&config, "test").unwrap();

    let err = match sender::start(&config, bus.as_ref(), &Metrics::new("test"), "test").await {
        Ok(_) => panic!("started without its topics"),
        Err(e) => format!("{e:#}"),
    };

    assert!(
        err.contains(&format!("{prefix}-a")) && err.contains("topics create"),
        "{err}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn thousands_of_requests_through_redpanda_all_come_back_to_the_right_caller() {
    let brokers = require_broker!();
    const N: usize = 5000;
    let rp = Rp::builder(brokers)
        .topics("{ {p}-image: { partitions: 6, upstream: mock, concurrency: 128 } }")
        .processors(2)
        .start()
        .await;

    let window = Arc::new(tokio::sync::Semaphore::new(256));
    let started = Instant::now();
    let mut set = JoinSet::new();
    for i in 0..N {
        let (base, window) = (rp.base.clone(), window.clone());
        set.spawn(async move {
            let _slot = window.acquire().await.unwrap();
            let body = format!("request-{i}-{}", "x".repeat(i % 211));
            let r = send(&base, "POST", "/x", &[], body.clone()).await;
            r.status == StatusCode::OK && r.text() == body
        });
    }
    let mut wrong = 0;
    while let Some(ok) = set.join_next().await {
        wrong += usize::from(!ok.unwrap());
    }
    let took = started.elapsed();
    eprintln!(
        "{N} requests in {took:?} ({:.0} req/s, debug build, 256 in flight)",
        N as f64 / took.as_secs_f64()
    );

    assert_eq!(wrong, 0);
    assert_eq!(rp.mock.calls(), N, "each ran exactly once");
    assert_eq!(rp.sender.parked(), 0);
}

/// Job calls on a real broker: the jobs topic is read whole by every
/// processor, so a call reaches both, and the one whose server has the job
/// answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_job_call_reaches_every_processor_and_the_owner_answers() {
    let brokers = require_broker!();
    let prefix = format!("rp{}", &uuid::Uuid::now_v7().simple().to_string()[20..28]);
    let server = |name: &'static str| {
        MockInference::start(move |req| {
            if req.target == "/v1/jobs" {
                Answer::ok(format!(r#"[{{"id":"job-{name}"}}]"#))
            } else if req.target == format!("/v1/jobs/job-{name}") {
                Answer::ok(format!(r#"{{"id":"job-{name}","server":"{name}"}}"#))
            } else {
                Answer::status(404, r#"{"detail":"Job not found"}"#)
            }
        })
    };
    let servers = [server("a").await, server("b").await];
    let config = |upstream: &str| {
        let yaml = format!(
            "version: 1
kafka: {{ brokers: '{brokers}', consumer: {{ session_timeout: 6s }}{} }}
completions: {{ topic: '{prefix}-completions', partitions: 4 }}
topics: {{ {prefix}-video: {{ partitions: 2, upstream: mock }} }}
routes: [ {{ match: {{ method: POST }}, topic: '{prefix}-video' }} ]
upstreams: {{ mock: {{ url: '{upstream}' }} }}
sender: {{ request_timeout: 30s, admin_listen: null }}
processor: {{ admin_listen: null, graceful_shutdown: 5s }}
logging: {{ level: warn }}
jobs:
  topic: '{prefix}-jobs'
  partitions: 2
  upstream: mock
  heartbeat: 200ms
  processor_timeout: 3s
  timeout: 15s
  routes:
    - name: jobs
      paths: ['/v1/jobs/{{job}}']
      probe: '/v1/jobs/{{job}}'
      lists: ['/v1/jobs']
",
            security_yaml()
        );
        parse_with_env(&yaml, std::path::Path::new("rp.yml"), Mode::Both, &|_| None)
            .unwrap_or_else(|e| panic!("bad test config: {e}"))
    };
    let sender_config = config("http://127.0.0.1:9");
    let created = admin::create_missing(&sender_config, &admin::topic_specs(&sender_config))
        .await
        .expect("creating topics");
    assert!(
        created.iter().all(|r| r.status == Status::Created),
        "{created:?}"
    );

    let bus = KafkaBus::connect(&sender_config, "test-sender").expect("connecting to the broker");
    let metrics = Metrics::new("test");
    let Started {
        sender,
        completions,
        presence,
    } = sender::start(&sender_config, bus.as_ref(), &metrics, "test-sender")
        .await
        .unwrap();
    let (stop, rx) = watch::channel(false);
    tokio::spawn(sender::pump(sender.clone(), completions, rx.clone()));
    tokio::spawn(sender::pump_presence(
        sender.clone(),
        presence.expect("the config has a jobs section"),
        rx.clone(),
    ));
    let listener = server::bind("127.0.0.1:0".parse().unwrap(), false).unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(server::serve(
        sender.clone(),
        listener,
        ServeOptions {
            header_read_timeout: Duration::from_secs(5),
            max_header_bytes: 64 * 1024,
            graceful_shutdown: Duration::from_secs(5),
        },
        wait_stop(rx.clone()),
    ));
    let mut processors = Vec::new();
    for (i, server) in servers.iter().enumerate() {
        let name = format!("test-processor-{i}");
        let processor_config = config(&server.url());
        let bus: Arc<dyn Bus> =
            KafkaBus::connect(&processor_config, &name).expect("connecting to the broker");
        let processor =
            Processor::start(&processor_config, bus, &Metrics::new("test"), &name, None)
                .await
                .unwrap();
        let rx = rx.clone();
        processors.push(tokio::spawn(async move { processor.run(rx).await }));
    }
    let heard = || {
        metrics
            .render()
            .lines()
            .any(|l| l.trim() == "portal_sender_processors 2")
    };
    for _ in 0..300 {
        if heard() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(heard(), "the sender never heard from both processors");
    tokio::time::sleep(Duration::from_millis(500)).await;

    let get = |target: &'static str| {
        let base = base.clone();
        async move { send(&base, "GET", target, &[], Bytes::new()).await }
    };
    for name in ["a", "b", "a", "b"] {
        let r = get(if name == "a" {
            "/v1/jobs/job-a"
        } else {
            "/v1/jobs/job-b"
        })
        .await;
        assert_eq!(r.status, StatusCode::OK, "{}", r.text());
        assert_eq!(r.json()["server"], name);
    }
    let r = get("/v1/jobs/nope").await;
    assert_eq!(r.status, StatusCode::NOT_FOUND, "{}", r.text());
    assert_eq!(r.json()["detail"], "Job not found");
    let r = get("/v1/jobs").await;
    assert_eq!(r.json().as_array().unwrap().len(), 2, "{}", r.text());
    assert!(r.headers.get("x-portal-list-incomplete").is_none());

    let _ = stop.send(true);
    for p in processors {
        p.await.unwrap().unwrap();
    }
}
