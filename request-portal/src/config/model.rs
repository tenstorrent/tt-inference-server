// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The YAML schema. Strict by construction: unknown keys are errors, so a typo
//! in a timeout or a route cannot be silently ignored.
//!
//! One file serves both modes. `kafka`, `topics`, `completions` and `logging`
//! are shared; `routes` and `sender` belong to the sender; `upstreams` and
//! `processor` (plus the per-topic `upstream`, `concurrency`, ...) belong to
//! the processor. A mode ignores what it does not use.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::units::{Dur, Size};

pub const SUPPORTED_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OneOrMany<T> {
    One(T),
    Many(Vec<T>),
}

impl<T> OneOrMany<T> {
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        match self {
            Self::One(one) => std::slice::from_ref(one).iter(),
            Self::Many(many) => many.iter(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub version: u32,
    #[serde(default)]
    pub kafka: KafkaConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rabbitmq: Option<RabbitConfig>,
    /// Every queue this deployment knows about. A route can only point at a
    /// topic listed here, and a processor only drains topics listed here.
    pub topics: BTreeMap<String, TopicConfig>,
    #[serde(default)]
    pub completions: CompletionsConfig,
    #[serde(default)]
    pub routes: Vec<RouteConfig>,
    /// Calls about jobs that exist. Without it the sender has no job routes
    /// and the processor answers no job calls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jobs: Option<JobsConfig>,
    #[serde(default)]
    pub upstreams: BTreeMap<String, UpstreamConfig>,
    #[serde(default)]
    pub sender: SenderConfig,
    #[serde(default)]
    pub processor: ProcessorConfig,
    #[serde(default)]
    pub logging: LoggingConfig,
    #[serde(default)]
    pub dlq_replay: ReplayConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ReplayConfig {
    pub payload_dir: Option<PathBuf>,
    pub enabled: bool,
    /// Exact POST paths whose upstream durably deduplicates x-portal-id.
    pub idempotent_paths: Vec<String>,
    pub initial_backoff: Dur,
    pub max_backoff: Dur,
    pub max_replays: u32,
    pub max_request_age: Dur,
    pub concurrency: usize,
    pub admin_listen: Option<String>,
}

impl Default for ReplayConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            payload_dir: None,
            idempotent_paths: Vec::new(),
            initial_backoff: Dur::secs(30),
            max_backoff: Dur::mins(5),
            max_replays: 3,
            max_request_age: Dur::mins(30),
            concurrency: 2,
            admin_listen: Some("127.0.0.1:9904".into()),
        }
    }
}

// ---------------------------------------------------------------- kafka ----

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KafkaConfig {
    /// `host:port[,host:port...]` bootstrap servers (Redpanda or Kafka).
    pub brokers: String,
    #[serde(default = "default_client_id")]
    pub client_id: String,
    #[serde(default)]
    pub security: SecurityConfig,
    #[serde(default)]
    pub producer: ProducerConfig,
    #[serde(default)]
    pub consumer: ConsumerConfig,
    /// How long topic and partition lookups at startup may take.
    #[serde(default = "default_metadata_timeout")]
    pub metadata_timeout: Dur,
    /// Raw librdkafka properties applied to every client, for anything this
    /// schema does not cover. They win over the settings above.
    #[serde(default)]
    pub extra: BTreeMap<String, String>,
}

impl Default for KafkaConfig {
    fn default() -> Self {
        Self {
            brokers: String::new(),
            client_id: default_client_id(),
            security: Default::default(),
            producer: Default::default(),
            consumer: Default::default(),
            metadata_timeout: default_metadata_timeout(),
            extra: Default::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RabbitConfig {
    /// Environment variable holding the AMQPS URI, including vhost and authentication.
    pub url_env: String,
    pub exchange: String,
    /// Maximum AMQP payload, including portal framing.
    #[serde(default = "default_rabbit_message_size")]
    pub max_message_size: Size,
    #[serde(default)]
    pub tls: TlsConfig,
}

fn default_rabbit_message_size() -> Size {
    Size::mib(16)
}

fn default_client_id() -> String {
    "request-portal".into()
}

fn default_metadata_timeout() -> Dur {
    Dur::secs(10)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SecurityProtocol {
    #[default]
    Plaintext,
    Ssl,
    SaslPlaintext,
    SaslSsl,
}

impl SecurityProtocol {
    pub fn as_librdkafka(self) -> &'static str {
        match self {
            Self::Plaintext => "plaintext",
            Self::Ssl => "ssl",
            Self::SaslPlaintext => "sasl_plaintext",
            Self::SaslSsl => "sasl_ssl",
        }
    }

    pub fn uses_sasl(self) -> bool {
        matches!(self, Self::SaslPlaintext | Self::SaslSsl)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SecurityConfig {
    pub protocol: SecurityProtocol,
    pub sasl: Option<SaslConfig>,
    pub tls: TlsConfig,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SaslMechanism {
    #[serde(rename = "PLAIN")]
    Plain,
    #[serde(rename = "SCRAM-SHA-256")]
    ScramSha256,
    #[serde(rename = "SCRAM-SHA-512")]
    ScramSha512,
}

impl SaslMechanism {
    pub fn as_librdkafka(self) -> &'static str {
        match self {
            Self::Plain => "PLAIN",
            Self::ScramSha256 => "SCRAM-SHA-256",
            Self::ScramSha512 => "SCRAM-SHA-512",
        }
    }
}

/// Credentials are read from the environment, never from the file: the names
/// of the variables are what the config holds.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SaslConfig {
    pub mechanism: SaslMechanism,
    pub username_env: String,
    pub password_env: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TlsConfig {
    /// PEM bundle of the CA that signed the brokers' certificates. Unset uses
    /// the system store.
    pub ca_file: Option<PathBuf>,
    /// Client certificate and key, for mutual TLS.
    pub cert_file: Option<PathBuf>,
    pub key_file: Option<PathBuf>,
    pub verify_hostname: bool,
}

impl Default for TlsConfig {
    fn default() -> Self {
        Self {
            ca_file: None,
            cert_file: None,
            key_file: None,
            verify_hostname: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Compression {
    #[default]
    None,
    Lz4,
    Zstd,
    Snappy,
    Gzip,
}

impl Compression {
    pub fn as_librdkafka(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Lz4 => "lz4",
            Self::Zstd => "zstd",
            Self::Snappy => "snappy",
            Self::Gzip => "gzip",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Acks {
    #[default]
    All,
    Leader,
    None,
}

impl Acks {
    pub fn as_librdkafka(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Leader => "1",
            Self::None => "0",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProducerConfig {
    /// How long the producer waits to fill a batch before sending. `0ms`
    /// sends at once, and batches still form naturally while a request is in
    /// flight, so throughput is unaffected; every millisecond added here is
    /// added to every request twice (task and completion) for fewer, larger
    /// broker requests. Measured: 0ms adds about 0.6 ms per request, 1ms about
    /// 2.8 ms, with the same capacity at saturation.
    pub linger: Dur,
    pub compression: Compression,
    pub acks: Acks,
    /// Exactly-once-in-order delivery per partition despite retries. Needs
    /// `acks: all`.
    pub idempotence: bool,
    /// Messages the client may hold before `send` fails with "queue full",
    /// which the sender turns into a 503.
    pub queue_max_messages: u32,
    pub queue_max_bytes: Size,
    /// Total time a message may spend being delivered, retries included.
    pub delivery_timeout: Dur,
}

impl Default for ProducerConfig {
    fn default() -> Self {
        Self {
            linger: Dur::millis(0),
            compression: Compression::None,
            acks: Acks::All,
            idempotence: true,
            queue_max_messages: 200_000,
            queue_max_bytes: Size::mib(1024),
            delivery_timeout: Dur::secs(60),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConsumerConfig {
    /// A processor that stops heartbeating for this long loses its partitions.
    pub session_timeout: Dur,
    /// Longest a processor may go without asking for the next task. Tasks run
    /// concurrently and polling continues while they do, but a processor with
    /// every slot busy on a long generation does not poll.
    pub max_poll_interval: Dur,
}

impl Default for ConsumerConfig {
    fn default() -> Self {
        Self {
            session_timeout: Dur::secs(30),
            max_poll_interval: Dur::mins(60),
        }
    }
}

// --------------------------------------------------------------- topics ----

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TopicConfig {
    // Provisioning (`request-portal topics create`).
    pub partitions: u32,
    pub replication_factor: u16,
    /// How long a task is kept. Tasks are only useful until the caller gives
    /// up, so this is short by default; it also bounds how long request
    /// bodies (and any `Authorization` header in them) stay on the brokers.
    pub retention: Dur,
    /// Largest envelope the topic accepts: the request body plus headers.
    pub max_message_bytes: Size,
    /// Further topic-level properties, e.g. `min.insync.replicas: "2"`.
    pub config: BTreeMap<String, String>,

    // Draining (processor mode).
    /// Name of an entry in `upstreams`.
    pub upstream: Option<String>,
    /// Tasks executed at once by one processor instance for this topic.
    pub concurrency: usize,
    /// Longest one task may run on the inference server, retries included.
    /// The request's own deadline caps it further.
    pub request_timeout: Dur,
    pub retry: RetryConfig,
}

impl Default for TopicConfig {
    fn default() -> Self {
        Self {
            partitions: 12,
            replication_factor: 1,
            retention: Dur::mins(60),
            max_message_bytes: Size::mib(32),
            config: BTreeMap::new(),
            upstream: None,
            concurrency: 8,
            request_timeout: Dur::mins(10),
            retry: RetryConfig::default(),
        }
    }
}

/// Retries cover the cases where the inference server says "not now" or is not
/// there yet, so the queue can absorb a busy or restarting server. A request
/// that may already have started executing (a read timeout, a reset
/// mid-response) is never retried: the calls are not idempotent.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RetryConfig {
    /// Attempts in total, the first included.
    pub max_attempts: u32,
    pub initial_backoff: Dur,
    pub max_backoff: Dur,
    /// Statuses worth another attempt. A `Retry-After` header is honoured as
    /// a floor on the wait, even beyond `max_backoff`; only the caller's
    /// deadline bounds it.
    pub on_status: Vec<u16>,
    /// Connection refused / unreachable / connect timeout: nothing was sent.
    pub on_connect_error: bool,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_attempts: 10,
            initial_backoff: Dur::millis(200),
            max_backoff: Dur::secs(10),
            on_status: vec![429, 503],
            on_connect_error: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CompletionsConfig {
    /// The topic processors answer on. Each sender instance reads one
    /// partition of it, so give it at least as many partitions as there will
    /// be sender instances (more is better: it makes collisions rare).
    pub topic: String,
    pub partitions: u32,
    pub replication_factor: u16,
    pub retention: Dur,
    pub max_message_bytes: Size,
    pub config: BTreeMap<String, String>,
}

impl Default for CompletionsConfig {
    fn default() -> Self {
        Self {
            topic: "request-portal.completions".into(),
            partitions: 32,
            replication_factor: 1,
            retention: Dur::mins(15),
            max_message_bytes: Size::mib(64),
            config: BTreeMap::new(),
        }
    }
}

// ----------------------------------------------------------------- jobs ----

/// Calls about a job that already exists: status, download, cancel, delete,
/// list. An inference server keeps its jobs in its own memory, so the sender
/// sends such a call to every processor, each asks the inference server next
/// to it, and the one that holds the job answers.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct JobsConfig {
    /// The topic job calls travel on. Every processor reads all of it, and
    /// every sender reads it for the processors' presence.
    pub topic: String,
    pub partitions: u32,
    pub replication_factor: u16,
    pub retention: Dur,
    pub max_message_bytes: Size,
    pub config: BTreeMap<String, String>,
    /// Processor: the inference server this processor stands in front of, the
    /// only one it answers job calls for.
    pub upstream: Option<String>,
    /// Processor: job calls run at once. They do not take a topic's slots, so
    /// a status poll never waits behind a generation.
    pub concurrency: usize,
    /// Processor: how often it says that it is there.
    pub heartbeat: Dur,
    /// Sender: how long a job call waits for the processors' answers.
    pub timeout: Dur,
    /// Sender: the largest body of a job call.
    pub max_body_bytes: Size,
    /// Sender: a processor that has said nothing for this long is away.
    pub processor_timeout: Dur,
    /// Sender: how long after a processor went away a job nobody has is
    /// answered `503` rather than `404`: it may have been on that server.
    pub departure_grace: Dur,
    /// Sender: stable processor IDs required for an authoritative negative result.
    pub expected_processors: Vec<String>,
    /// Sender: maximum wait for a targeted poll before discovery.
    pub owner_poll_timeout: Dur,
    /// Sender: combined byte budget for job list responses.
    pub max_list_bytes: Size,
    /// Maximum live status-poll hints per sender. Zero disables caching.
    pub owner_cache_capacity: usize,
    pub routes: Vec<JobRouteConfig>,
}

impl Default for JobsConfig {
    fn default() -> Self {
        Self {
            topic: "request-portal.jobs".into(),
            partitions: 1,
            replication_factor: 1,
            retention: Dur::mins(5),
            max_message_bytes: Size::mib(2),
            config: BTreeMap::new(),
            upstream: None,
            concurrency: 16,
            heartbeat: Dur::secs(1),
            timeout: Dur::secs(30),
            max_body_bytes: Size::mib(1),
            processor_timeout: Dur::secs(5),
            departure_grace: Dur::mins(2),
            expected_processors: Vec::new(),
            owner_poll_timeout: Dur::millis(250),
            max_list_bytes: Size::mib(64),
            owner_cache_capacity: 16_384,
            routes: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobRouteConfig {
    pub name: String,
    /// Path patterns of calls about one job. Each has exactly one `{job}`
    /// segment, the job id; `*` is one more segment, a trailing `**` the rest.
    pub paths: Vec<String>,
    /// A read-only path that answers 2xx on the server that holds the job and
    /// 404 on the others, e.g. `/v1/jobs/{job}`.
    pub probe: String,
    /// Literal paths that list jobs. Every server is asked and the JSON
    /// arrays are joined. Checked before `paths`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lists: Vec<String>,
}

// --------------------------------------------------------------- routes ----

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, rename = "match")]
    pub matcher: MatchConfig,
    /// A key of `topics`.
    pub topic: String,
    /// How long the sender waits for the completion; overrides
    /// `sender.request_timeout` for this route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout: Option<Dur>,
}

/// Same vocabulary as the policy engine's `match:`, minus the parts that need
/// the body. Every present condition must hold.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MatchConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub method: Option<OneOrMany<String>>,
    /// Globs: `*` or `{id}` = one segment, a trailing `**` = zero or more.
    /// Trailing slashes are ignored.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<OneOrMany<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path_regex: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub headers: Vec<HeaderMatch>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeaderMatch {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub equals: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contains: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub present: Option<bool>,
}

// ------------------------------------------------------------ upstreams ----

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UpstreamConfig {
    /// Other media servers in this processor's data center, sharing the same settings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub additional_urls: Vec<String>,
    /// Base URL of the inference server; a base path is allowed.
    pub url: String,
    #[serde(default = "default_connect_timeout")]
    pub connect_timeout: Dur,
    #[serde(default)]
    pub http2: bool,
    /// Idle connections kept per upstream. Raised at startup to the total
    /// `concurrency` of the topics that use it, so steady load reuses connections.
    #[serde(default = "default_max_idle")]
    pub max_idle_per_host: usize,
    #[serde(default = "default_idle_timeout")]
    pub idle_timeout: Dur,
    /// Set on every request to this upstream, replacing the envelope's value.
    /// The place for the processor's own credentials, e.g.
    /// `authorization: "Bearer ${MEDIA_API_KEY}"`.
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
}

fn default_connect_timeout() -> Dur {
    Dur::secs(5)
}

fn default_max_idle() -> usize {
    256
}

fn default_idle_timeout() -> Dur {
    Dur::secs(60)
}

// ---------------------------------------------------------------- sender ----

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SenderConfig {
    pub listen: String,
    /// Health, readiness and metrics. Unauthenticated: keep it internal.
    /// `null` disables it.
    pub admin_listen: Option<String>,
    /// Names this sender among its peers. Defaults to a random id; set it
    /// (e.g. `${HOSTNAME}`) for readable logs and a stable reply partition.
    pub instance_id: Option<String>,
    /// Pin the completions partition this sender reads instead of deriving it
    /// from the instance id.
    pub reply_partition: Option<u32>,
    pub worker_threads: usize,
    /// How long a caller waits for the completion before getting a 504.
    pub request_timeout: Dur,
    /// A ceiling for request bodies. Each route is also limited by what its
    /// topic accepts per message (`max_message_bytes`, less the envelope's
    /// headers), whichever is smaller.
    pub max_body_bytes: Size,
    /// Memory the sender will devote to request bodies it holds, summed over
    /// all requests in flight: from the first byte read until the brokers
    /// acknowledge the record. Charged as bytes arrive. A request that would
    /// exceed it gets a 503 instead of risking an out-of-memory kill. Must be
    /// at least `max_body_bytes`. Memory use goes above it: a body assembled
    /// from several chunks briefly exists twice, and the producer holds a copy
    /// of its own (bounded by `kafka.producer.queue_max_bytes`), so plan for up
    /// to three times this.
    pub max_buffered_bytes: Size,
    /// Requests parked at once, i.e. waiting for a completion. Beyond it the
    /// sender answers 503. 0 = unlimited.
    pub max_inflight_requests: usize,
    pub max_header_bytes: Size,
    pub header_read_timeout: Dur,
    /// The whole body of one request must arrive within this long.
    pub body_read_timeout: Dur,
    pub graceful_shutdown: Dur,
    pub reuse_port: bool,
    /// Add `x-portal-id`, `x-portal-queue-ms` and `x-portal-exec-ms` to
    /// responses.
    pub expose_headers: bool,
    /// Request headers kept out of the envelope (case-insensitive). The
    /// default keeps the caller's `Authorization` off the brokers, where it
    /// would sit for the topic's retention: the processor calls the inference
    /// server with its own credentials instead (`upstreams.<name>.headers`).
    /// `[]` forwards every header, the caller's key included.
    pub drop_request_headers: Vec<String>,
    /// How long to wait for the brokers at startup before giving up.
    pub startup_timeout: Dur,
}

impl Default for SenderConfig {
    fn default() -> Self {
        Self {
            listen: "0.0.0.0:8090".into(),
            admin_listen: Some("0.0.0.0:9902".into()),
            instance_id: None,
            reply_partition: None,
            worker_threads: 0,
            request_timeout: Dur::mins(5),
            max_body_bytes: Size::mib(64),
            max_buffered_bytes: Size::mib(1024),
            max_inflight_requests: 100_000,
            max_header_bytes: Size::kib(64),
            header_read_timeout: Dur::secs(10),
            body_read_timeout: Dur::secs(120),
            graceful_shutdown: Dur::secs(30),
            reuse_port: false,
            expose_headers: true,
            drop_request_headers: vec!["authorization".into()],
            startup_timeout: Dur::secs(60),
        }
    }
}

// ------------------------------------------------------------- processor ----

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProcessorConfig {
    /// Inclusive /tt-liveness limit before fetching a generation request.
    /// Defaults to zero for RabbitMQ. Kafka probes only when configured.
    pub queue_size_threshold: Option<u64>,
    /// Optional metadata topic for requests that exhaust upstream retries.
    pub dead_letter_topic: Option<String>,
    /// Dedicated, durable directory shared by all processors of this deployment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry_journal_dir: Option<std::path::PathBuf>,
    pub admin_listen: Option<String>,
    pub instance_id: Option<String>,
    /// Consumer groups are `<consumer_group>.<topic>`, one per topic, so
    /// each topic's processors share its partitions independently.
    pub consumer_group: String,
    pub worker_threads: usize,
    /// How long to let running tasks finish after SIGTERM. Tasks that do not
    /// finish are not acknowledged and run again elsewhere.
    pub graceful_shutdown: Dur,
    /// Largest response body the processor ships back, and never more than the
    /// completions topic carries. Bigger responses become a 502
    /// `response_too_large`.
    pub max_response_bytes: Size,
    pub startup_timeout: Dur,
}

impl Default for ProcessorConfig {
    fn default() -> Self {
        Self {
            queue_size_threshold: None,
            dead_letter_topic: None,
            retry_journal_dir: None,
            admin_listen: Some("0.0.0.0:9903".into()),
            instance_id: None,
            consumer_group: "request-portal".into(),
            worker_threads: 0,
            graceful_shutdown: Dur::secs(60),
            max_response_bytes: Size::mib(64),
            startup_timeout: Dur::secs(60),
        }
    }
}

// --------------------------------------------------------------- logging ----

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum LogFormat {
    #[default]
    Json,
    Text,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoggingConfig {
    /// An `EnvFilter` directive; `RUST_LOG` overrides it.
    pub level: String,
    pub format: LogFormat,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            level: "info".into(),
            format: LogFormat::Json,
        }
    }
}
