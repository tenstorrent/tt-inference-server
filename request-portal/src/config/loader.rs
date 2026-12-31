// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Loading: YAML text → [`Config`], with `${ENV}` expansion and structural
//! validation that reports *every* problem at once.

use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use http::{HeaderName, HeaderValue, Uri};
use serde::Deserialize;

use super::model::{Config, SUPPORTED_VERSION, SecurityProtocol};
use crate::routing::RouteTable;

/// Room a request's envelope headers need on top of its body, when deriving
/// how large a body a topic can carry from its message-size limit.
pub const ENVELOPE_HEADROOM: u64 = 64 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("cannot read {}: {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{}: {message}", path.display())]
    Parse { path: PathBuf, message: String },
    #[error("invalid configuration:\n{}", .0.iter().map(|m| format!("  - {m}")).collect::<Vec<_>>().join("\n"))]
    Invalid(Vec<String>),
}

/// What the process is going to run; decides which parts of the file must be
/// complete. A sender-only file does not need `upstreams`, a processor-only
/// file does not need `routes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Sender,
    Processor,
    Both,
    /// Neither: only what topic provisioning needs.
    Admin,
}

impl Mode {
    fn sender(self) -> bool {
        matches!(self, Self::Sender | Self::Both)
    }

    fn processor(self) -> bool {
        matches!(self, Self::Processor | Self::Both)
    }
}

pub fn load_path(path: &Path, mode: Mode) -> Result<Config, ConfigError> {
    load_path_with_env(path, mode, &|name| std::env::var(name).ok())
}

pub fn load_path_with_env(
    path: &Path,
    mode: Mode,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Config, ConfigError> {
    let text = fs::read_to_string(path).map_err(|source| ConfigError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    parse_with_env(&text, path, mode, env)
}

/// Parse a config held in memory (tests).
pub fn parse_str(yaml: &str, mode: Mode) -> Result<Config, ConfigError> {
    parse_with_env(yaml, Path::new("<inline>"), mode, &|name| {
        std::env::var(name).ok()
    })
}

pub fn parse_with_env(
    text: &str,
    path: &Path,
    mode: Mode,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Config, ConfigError> {
    let parse_err = |message: String| ConfigError::Parse {
        path: path.to_path_buf(),
        message,
    };
    let expanded = expand_env(text, env).map_err(parse_err)?;
    reject_duplicate_keys(&expanded).map_err(parse_err)?;
    let config: Config =
        serde_yaml_ng::from_str(&expanded).map_err(|e| parse_err(e.to_string()))?;
    validate(&config, mode)?;
    Ok(config)
}

/// Typed structs reject duplicate keys, but map-typed sections (`topics`,
/// `upstreams`, `extra`) would silently keep the last one: merging two snippets
/// could re-point a topic without a word. A generic-`Value` pass rejects
/// duplicates at every level, with the path and line of the offender.
fn reject_duplicate_keys(text: &str) -> Result<(), String> {
    for doc in serde_yaml_ng::Deserializer::from_str(text) {
        serde_yaml_ng::Value::deserialize(doc).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Expand `${NAME}` and `${NAME:-default}`; `$${` is a literal `${`. Comment
/// lines are left alone. A variable that is unset and has no default is an
/// error rather than an empty string, which would silently change meaning.
pub fn expand_env(text: &str, env: &dyn Fn(&str) -> Option<String>) -> Result<String, String> {
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        if line.trim_start().starts_with('#') || !line.contains("${") {
            out.push_str(line);
            continue;
        }
        let mut rest = line;
        while let Some(pos) = rest.find("${") {
            if pos > 0 && rest.as_bytes()[pos - 1] == b'$' {
                out.push_str(&rest[..pos - 1]);
                out.push_str("${");
                rest = &rest[pos + 2..];
                continue;
            }
            out.push_str(&rest[..pos]);
            let after = &rest[pos + 2..];
            let end = after
                .find('}')
                .ok_or_else(|| format!("unterminated ${{…}} in line: {}", line.trim_end()))?;
            let expr = &after[..end];
            let (name, default) = match expr.split_once(":-") {
                Some((n, d)) => (n, Some(d)),
                None => (expr, None),
            };
            if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                return Err(format!(
                    "invalid environment variable name {name:?} in ${{{expr}}}"
                ));
            }
            match env(name)
                .filter(|v| !v.is_empty())
                .or_else(|| default.map(str::to_string))
            {
                Some(v) => out.push_str(&v),
                None => {
                    return Err(format!(
                        "environment variable {name} is not set (use ${{{name}:-default}} to give it a default)"
                    ));
                }
            }
            rest = &after[end + 1..];
        }
        out.push_str(rest);
    }
    Ok(out)
}

/// A Kafka topic name: 1-249 of `[A-Za-z0-9._-]`, and not `.` or `..`.
pub fn valid_topic_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 249
        && name != "."
        && name != ".."
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Instance ids and group names end up in Kafka headers, group ids and log
/// lines, so keep them boring.
fn valid_identifier(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
}

pub fn validate(c: &Config, mode: Mode) -> Result<(), ConfigError> {
    let mut p: Vec<String> = Vec::new();

    if c.version != SUPPORTED_VERSION {
        p.push(format!(
            "version: {} is not supported (this build reads version {SUPPORTED_VERSION})",
            c.version
        ));
    }

    if let Some(r) = &c.rabbitmq {
        if c.processor.dead_letter_topic.is_some() && c.processor.retry_journal_dir.is_none() {
            p.push("RabbitMQ DLQ requires processor.retry_journal_dir".into());
        }
        if !c.kafka.brokers.is_empty() {
            p.push("configure either rabbitmq or kafka, never both".into());
        }
        if r.max_message_size.0 == 0 || r.max_message_size.0 > 536_870_912 {
            p.push("rabbitmq.max_message_size must be between 1 byte and 512 MiB".into());
        }
        if !valid_topic_name(&r.exchange) || r.exchange.starts_with("amq.") {
            p.push("rabbitmq.exchange must be a non-reserved name".into());
        }
        if r.url_env.is_empty()
            || !r
                .url_env
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            p.push("rabbitmq.url_env must name an environment variable".into());
        }
        if !r.tls.verify_hostname || r.tls.cert_file.is_some() != r.tls.key_file.is_some() {
            p.push(
                "rabbitmq requires hostname verification and paired TLS certificate and key".into(),
            );
        }
        if c.topics
            .keys()
            .chain(c.processor.dead_letter_topic.iter())
            .any(|q| q.starts_with("amq."))
        {
            p.push("RabbitMQ queue names cannot start with amq.".into());
        }
    } else {
        validate_kafka(c, &mut p);
    }
    validate_topics(c, &mut p);
    validate_jobs(c, mode, &mut p);

    if tracing_subscriber::EnvFilter::try_new(&c.logging.level).is_err() {
        p.push(format!(
            "logging.level: {:?} is not a valid filter (try `info` or `request_portal=debug,info`)",
            c.logging.level
        ));
    }

    if mode.sender() {
        validate_sender(c, &mut p);
    }
    if mode.processor() {
        validate_processor(c, &mut p);
    }

    if p.is_empty() {
        Ok(())
    } else {
        Err(ConfigError::Invalid(p))
    }
}

fn validate_kafka(c: &Config, p: &mut Vec<String>) {
    let k = &c.kafka;
    if k.brokers.split(',').all(|b| b.trim().is_empty()) {
        p.push("kafka.brokers: at least one `host:port` is required".into());
    }
    if k.client_id.trim().is_empty() {
        p.push("kafka.client_id must not be empty".into());
    }

    let s = &k.security;
    match (s.protocol.uses_sasl(), &s.sasl) {
        (true, None) => p.push(format!(
            "kafka.security: protocol {} needs a `sasl:` block",
            s.protocol.as_librdkafka()
        )),
        (false, Some(_)) => p.push(format!(
            "kafka.security: `sasl:` is set but protocol is {}, so it would be ignored \
             (use sasl_plaintext or sasl_ssl)",
            s.protocol.as_librdkafka()
        )),
        _ => {}
    }
    if let Some(sasl) = &s.sasl {
        for (field, value) in [
            ("username_env", &sasl.username_env),
            ("password_env", &sasl.password_env),
        ] {
            if value.is_empty() || !value.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                p.push(format!(
                    "kafka.security.sasl.{field}: must be the NAME of an environment variable, got {value:?}"
                ));
            }
        }
    }
    let uses_tls = matches!(
        s.protocol,
        SecurityProtocol::Ssl | SecurityProtocol::SaslSsl
    );
    if !uses_tls
        && (s.tls.ca_file.is_some() || s.tls.cert_file.is_some() || s.tls.key_file.is_some())
    {
        p.push(format!(
            "kafka.security.tls: files are set but protocol is {}, so TLS is off (use ssl or sasl_ssl)",
            s.protocol.as_librdkafka()
        ));
    }
    if s.tls.cert_file.is_some() != s.tls.key_file.is_some() {
        p.push("kafka.security.tls: cert_file and key_file must be set together".into());
    }

    let prod = &k.producer;
    if prod.idempotence && prod.acks != super::model::Acks::All {
        p.push("kafka.producer: idempotence needs acks: all".into());
    }
    if prod.queue_max_messages == 0 {
        p.push("kafka.producer.queue_max_messages must be at least 1".into());
    }
    if prod.delivery_timeout.0.is_zero() {
        p.push("kafka.producer.delivery_timeout must be greater than zero".into());
    }
    if k.consumer.session_timeout.0.as_secs() < 6 {
        p.push(
            "kafka.consumer.session_timeout must be at least 6s (the broker's own minimum)".into(),
        );
    }
}

fn validate_topics(c: &Config, p: &mut Vec<String>) {
    if c.topics.is_empty() {
        p.push("topics: at least one topic must be defined".into());
    }
    for (name, t) in &c.topics {
        let label = format!("topics.{name}");
        if !valid_topic_name(name) {
            p.push(format!(
                "{label}: not a valid Kafka topic name (1-249 of A-Z a-z 0-9 . _ -)"
            ));
        }
        if *name == c.completions.topic {
            p.push(format!(
                "{label}: the completions topic cannot also be a task topic"
            ));
        }
        if t.partitions == 0 {
            p.push(format!("{label}.partitions must be at least 1"));
        }
        if t.replication_factor == 0 {
            p.push(format!("{label}.replication_factor must be at least 1"));
        }
        if t.retention.0.is_zero() {
            p.push(format!("{label}.retention must be greater than zero"));
        }
        if t.max_message_bytes.0 < 1024 {
            p.push(format!("{label}.max_message_bytes must be at least 1KiB"));
        }
    }

    let r = &c.dlq_replay;
    if c.rabbitmq.is_some()
        && !r.idempotent_paths.is_empty()
        && !r.payload_dir.as_ref().is_some_and(|dir| {
            dir.is_absolute() && Some(dir) != c.processor.retry_journal_dir.as_ref()
        })
    {
        p.push("RabbitMQ replay requires a separate absolute dlq_replay.payload_dir".into());
    }
    if c.rabbitmq.is_none() && r.payload_dir.is_some() {
        p.push("dlq_replay.payload_dir is only used for RabbitMQ".into());
    }
    if !(1..=100).contains(&r.max_replays) || !(1..=256).contains(&r.concurrency) {
        p.push("dlq_replay requires max_replays in 1..=100 and concurrency in 1..=256".into());
    }
    if r.initial_backoff.0.as_millis() == 0
        || r.initial_backoff > r.max_backoff
        || r.max_request_age.0.as_millis() == 0
        || r.max_backoff.0.as_millis() > i64::MAX as u128
        || r.max_request_age.0.as_millis() > i64::MAX as u128
    {
        p.push(
            "dlq_replay requires positive millisecond durations and initial_backoff <= max_backoff"
                .into(),
        );
    }
    if let Some(addr) = &r.admin_listen
        && addr.parse::<SocketAddr>().is_err()
    {
        p.push("dlq_replay.admin_listen must be a socket address or null".into());
    }
    if !r.idempotent_paths.is_empty()
        && c.rabbitmq.is_none()
        && (c.kafka.producer.acks != super::model::Acks::All
            || !c.kafka.producer.idempotence
            || c.kafka.extra.keys().any(|key| {
                matches!(
                    key.as_str(),
                    "acks"
                        | "request.required.acks"
                        | "enable.idempotence"
                        | "group.id"
                        | "enable.auto.offset.store"
                        | "enable.auto.commit"
                        | "auto.offset.reset"
                )
            }))
    {
        p.push("dlq_replay requires idempotent production with all acks and no group, offset or acknowledgement overrides".into());
    }
    if r.enabled && r.idempotent_paths.is_empty() {
        p.push("dlq_replay.enabled requires idempotent_paths".into());
    }
    if !r.idempotent_paths.is_empty()
        && (c.processor.retry_journal_dir.is_none()
            || r.idempotent_paths
                .iter()
                .any(|s| !s.starts_with('/') || s.contains(['*', '?', '#']) || s.trim() != s))
    {
        p.push(
            "dlq_replay.idempotent_paths requires exact paths and processor.retry_journal_dir"
                .into(),
        );
    }
    if let Some(dir) = &c.processor.retry_journal_dir
        && (!dir.is_absolute() || c.processor.dead_letter_topic.is_none())
    {
        p.push(
            "processor.retry_journal_dir requires an absolute path and processor.dead_letter_topic"
                .into(),
        );
    }
    if let Some(dlq) = &c.processor.dead_letter_topic {
        if !valid_topic_name(dlq) {
            p.push("processor.dead_letter_topic: invalid Kafka topic name".into());
        } else if c.topics.contains_key(dlq) || *dlq == c.completions.topic {
            p.push(
                "processor.dead_letter_topic must be distinct from tasks and completions".into(),
            );
        }
    }

    let comp = &c.completions;
    if !valid_topic_name(&comp.topic) {
        p.push(format!(
            "completions.topic: {:?} is not a valid Kafka topic name",
            comp.topic
        ));
    }
    if comp.partitions == 0 {
        p.push("completions.partitions must be at least 1".into());
    }
    if comp.replication_factor == 0 {
        p.push("completions.replication_factor must be at least 1".into());
    }
    if comp.retention.0.is_zero() {
        p.push("completions.retention must be greater than zero".into());
    }
    if comp.max_message_bytes.0 < 1024 {
        p.push("completions.max_message_bytes must be at least 1KiB".into());
    }
}

fn validate_sender(c: &Config, p: &mut Vec<String>) {
    let s = &c.sender;
    if c.routes.is_empty() {
        p.push("routes: the sender needs at least one route".into());
    }
    // A route's body limit is derived from its topic's message limit (see
    // `Route::body_limit`), so the two cannot disagree.
    if let Err(problems) = RouteTable::build(&c.routes, &c.topics) {
        p.extend(problems);
    }

    if s.listen.parse::<SocketAddr>().is_err() {
        p.push(format!("sender.listen: {:?} is not an ip:port", s.listen));
    }
    if let Some(addr) = &s.admin_listen
        && addr.parse::<SocketAddr>().is_err()
    {
        p.push(format!("sender.admin_listen: {addr:?} is not an ip:port"));
    }
    if let Some(id) = &s.instance_id
        && !valid_identifier(id)
    {
        p.push(format!(
            "sender.instance_id: {id:?} must be 1-128 of A-Z a-z 0-9 - _ . :"
        ));
    }
    if c.rabbitmq.is_none()
        && let Some(partition) = s.reply_partition
        && partition >= c.completions.partitions
    {
        p.push(format!(
            "sender.reply_partition: {partition} is outside completions.partitions ({})",
            c.completions.partitions
        ));
    }
    if s.request_timeout.0.is_zero() {
        p.push("sender.request_timeout must be greater than zero".into());
    }
    if s.max_body_bytes.0 == 0 {
        p.push("sender.max_body_bytes must be greater than zero".into());
    }
    if s.max_buffered_bytes.0 < s.max_body_bytes.0 {
        p.push(
            "sender.max_buffered_bytes: must be at least sender.max_body_bytes, or no body at the limit could ever be buffered"
                .into(),
        );
    }
    for name in &s.drop_request_headers {
        if HeaderName::try_from(name.as_str()).is_err() {
            p.push(format!(
                "sender.drop_request_headers: {name:?} is not a header name"
            ));
        }
    }
}

fn validate_jobs(c: &Config, mode: Mode, p: &mut Vec<String>) {
    let Some(j) = &c.jobs else { return };
    if !valid_topic_name(&j.topic) {
        p.push(format!(
            "jobs.topic: {:?} is not a valid Kafka topic name",
            j.topic
        ));
    }
    if c.processor.dead_letter_topic.as_ref() == Some(&j.topic) {
        p.push("jobs.topic must be distinct from the dead-letter queue".into());
    }
    if j.topic == c.completions.topic || c.topics.contains_key(&j.topic) {
        p.push(format!(
            "jobs.topic: {:?} is already a task topic or the completions topic",
            j.topic
        ));
    }
    if j.partitions == 0 {
        p.push("jobs.partitions must be at least 1".into());
    }
    if j.replication_factor == 0 {
        p.push("jobs.replication_factor must be at least 1".into());
    }
    if j.retention.0.is_zero() {
        p.push("jobs.retention must be greater than zero".into());
    }
    if j.max_message_bytes.0 < j.max_body_bytes.0.saturating_add(ENVELOPE_HEADROOM) {
        p.push(format!(
            "jobs.max_message_bytes must be at least jobs.max_body_bytes plus {ENVELOPE_HEADROOM} bytes for the envelope"
        ));
    }
    if j.timeout.0.is_zero() {
        p.push("jobs.timeout must be greater than zero".into());
    }
    if j.expected_processors.iter().any(|id| id.trim().is_empty()) {
        p.push("jobs.expected_processors must contain nonempty processor IDs".into());
    }
    if j.owner_poll_timeout.0.is_zero() {
        p.push("jobs.owner_poll_timeout must be greater than zero".into());
    }
    if j.max_list_bytes.0 < 2 {
        p.push("jobs.max_list_bytes must fit an empty array".into());
    }
    if j.heartbeat.0.is_zero() {
        p.push("jobs.heartbeat must be greater than zero".into());
    }
    if j.processor_timeout.0 < j.heartbeat.0 * 2 {
        p.push(
            "jobs.processor_timeout must be at least twice jobs.heartbeat, or a processor is taken for gone between two heartbeats".into(),
        );
    }
    if j.concurrency == 0 {
        p.push("jobs.concurrency must be at least 1".into());
    }
    if j.routes.is_empty() {
        p.push("jobs.routes: at least one job route must be defined".into());
    }
    if let Err(problems) = crate::jobs::JobRouteTable::build(&j.routes) {
        p.extend(problems);
    }
    if mode.processor() {
        match j.upstream.as_deref() {
            None => p.push(
                "jobs.upstream: the processor needs the inference server it answers job calls for"
                    .into(),
            ),
            Some(u) if !c.upstreams.contains_key(u) => p.push(format!(
                "jobs.upstream: {u:?} is not listed under `upstreams`"
            )),
            Some(_) => {}
        }
    }
}

fn validate_processor(c: &Config, p: &mut Vec<String>) {
    let pc = &c.processor;
    if !valid_identifier(&pc.consumer_group) {
        p.push(format!(
            "processor.consumer_group: {:?} must be 1-128 of A-Z a-z 0-9 - _ . :",
            pc.consumer_group
        ));
    }
    if let Some(id) = &pc.instance_id
        && !valid_identifier(id)
    {
        p.push(format!(
            "processor.instance_id: {id:?} must be 1-128 of A-Z a-z 0-9 - _ . :"
        ));
    }
    if let Some(addr) = &pc.admin_listen
        && addr.parse::<SocketAddr>().is_err()
    {
        p.push(format!(
            "processor.admin_listen: {addr:?} is not an ip:port"
        ));
    }
    if pc.max_response_bytes.0 == 0 {
        p.push("processor.max_response_bytes must be greater than zero".into());
    }

    if c.upstreams.is_empty() {
        p.push("upstreams: the processor needs at least one upstream".into());
    }
    for (name, u) in &c.upstreams {
        let label = format!("upstreams.{name}");
        let mut seen = std::collections::HashSet::new();
        for (i, url) in std::iter::once(&u.url)
            .chain(&u.additional_urls)
            .enumerate()
        {
            let field = if i == 0 {
                format!("{label}.url")
            } else {
                format!("{label}.additional_urls[{}]", i - 1)
            };
            if !seen.insert(url.trim_end_matches('/')) {
                p.push(format!("{field}: duplicate upstream URL"));
            }
            match url.parse::<Uri>() {
                Ok(uri) => {
                    if !matches!(uri.scheme_str(), Some("http" | "https"))
                        || uri.authority().is_none()
                    {
                        p.push(format!(
                            "{field}: {:?} must be http(s)://host[:port][/base]",
                            url
                        ));
                    } else if uri.query().is_some() {
                        p.push(format!("{field}: must not carry a query string"));
                    } else if uri.scheme_str() == Some("https") && !cfg!(feature = "tls") {
                        p.push(format!(
                            "{field}: https upstreams need a build with the `tls` feature"
                        ));
                    }
                }
                Err(e) => p.push(format!("{field}: {e}")),
            }
        }
        if u.connect_timeout.0.is_zero() {
            p.push(format!("{label}.connect_timeout must be greater than zero"));
        }
        for (h, v) in &u.headers {
            if HeaderName::try_from(h.as_str()).is_err() {
                p.push(format!("{label}.headers: {h:?} is not a header name"));
            }
            if HeaderValue::try_from(v.as_str()).is_err() {
                p.push(format!(
                    "{label}.headers.{h}: value is not a valid header value"
                ));
            }
        }
    }

    for (name, t) in &c.topics {
        let label = format!("topics.{name}");
        match &t.upstream {
            None => p.push(format!(
                "{label}.upstream: the processor needs to know where to run this topic's tasks"
            )),
            Some(u) if !c.upstreams.contains_key(u) => p.push(format!(
                "{label}.upstream: {u:?} is not listed under `upstreams`"
            )),
            Some(_) => {}
        }
        if t.concurrency == 0 || t.concurrency > 100_000 {
            p.push(format!("{label}.concurrency must be between 1 and 100000"));
        }
        if t.request_timeout.0.is_zero() {
            p.push(format!("{label}.request_timeout must be greater than zero"));
        }
        let r = &t.retry;
        if r.max_attempts == 0 {
            p.push(format!("{label}.retry.max_attempts must be at least 1"));
        }
        if r.initial_backoff.0.is_zero() || r.max_backoff.0 < r.initial_backoff.0 {
            p.push(format!(
                "{label}.retry: initial_backoff must be > 0 and no larger than max_backoff"
            ));
        }
        if let Some(bad) = r.on_status.iter().find(|s| !(100..=599).contains(*s)) {
            p.push(format!(
                "{label}.retry.on_status: {bad} is not an HTTP status"
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = "
version: 1
kafka: { brokers: 'localhost:9092' }
topics:
  image: { upstream: media }
routes:
  - match: { path: /v1/images/** }
    topic: image
upstreams:
  media: { url: 'http://localhost:8000' }
";

    fn parse(yaml: &str) -> Result<Config, ConfigError> {
        parse_with_env(yaml, Path::new("t.yml"), Mode::Both, &|_| None)
    }

    fn problems(yaml: &str) -> String {
        match parse(yaml) {
            Err(ConfigError::Invalid(p)) => p.join("\n"),
            Err(other) => other.to_string(),
            Ok(_) => panic!("expected the config to be rejected"),
        }
    }

    #[test]
    fn minimal_config_loads_with_defaults() {
        let c = parse(MINIMAL).unwrap();
        assert_eq!(c.topics["image"].concurrency, 8);
        assert_eq!(c.completions.topic, "request-portal.completions");
        assert_eq!(c.sender.listen, "0.0.0.0:8090");
        assert!(c.kafka.producer.idempotence);
    }

    #[test]
    fn unknown_keys_are_errors_everywhere() {
        for yaml in [
            MINIMAL.replace("version: 1", "version: 1\nsurprise: true"),
            MINIMAL.replace(
                "{ brokers: 'localhost:9092' }",
                "{ brokers: 'x:1', nope: 1 }",
            ),
            MINIMAL.replace(
                "image: { upstream: media }",
                "image: { upstream: media, nope: 1 }",
            ),
            MINIMAL.replace("topic: image", "topic: image\n    nope: 1"),
        ] {
            let err = parse(&yaml).unwrap_err().to_string();
            assert!(err.contains("unknown field"), "{err}");
        }
    }

    #[test]
    fn duplicate_keys_are_errors() {
        let yaml = MINIMAL.replace(
            "topics:\n  image: { upstream: media }",
            "topics:\n  image: { upstream: media }\n  image: { upstream: media, concurrency: 1 }",
        );
        assert!(parse(&yaml).unwrap_err().to_string().contains("duplicate"));
    }

    #[test]
    fn environment_is_expanded_and_unset_variables_are_errors() {
        let yaml = MINIMAL.replace("localhost:9092", "${KAFKA:-fallback:9092}");
        assert_eq!(parse(&yaml).unwrap().kafka.brokers, "fallback:9092");
        let env = |n: &str| (n == "KAFKA").then(|| "rp-0:9092".to_string());
        let c = parse_with_env(&yaml, Path::new("t"), Mode::Both, &env).unwrap();
        assert_eq!(c.kafka.brokers, "rp-0:9092");

        let yaml = MINIMAL.replace("localhost:9092", "${NOPE}");
        assert!(
            parse(&yaml)
                .unwrap_err()
                .to_string()
                .contains("NOPE is not set")
        );
    }

    #[test]
    fn dollar_escape_and_comments_are_left_alone() {
        let out = expand_env("# ${NOT_EXPANDED}\nkey: $${literal}\n", &|_| None).unwrap();
        assert_eq!(out, "# ${NOT_EXPANDED}\nkey: ${literal}\n");
    }

    #[test]
    fn a_route_to_an_undefined_topic_names_the_defined_ones() {
        let msg = problems(&MINIMAL.replace("topic: image", "topic: imge"));
        assert!(
            msg.contains("\"imge\" is not listed") && msg.contains("defined: image"),
            "{msg}"
        );
    }

    #[test]
    fn sender_only_config_needs_no_upstreams_and_processor_only_needs_no_routes() {
        let sender_only = "version: 1\nkafka: { brokers: 'h:1' }\ntopics: { image: {} }\nroutes: [{ topic: image }]";
        assert!(parse_with_env(sender_only, Path::new("t"), Mode::Sender, &|_| None).is_ok());
        assert!(parse(sender_only).is_err(), "both modes need an upstream");

        let processor_only = "version: 1\nkafka: { brokers: 'h:1' }\ntopics: { image: { upstream: m } }\nupstreams: { m: { url: 'http://h:1' } }";
        assert!(parse_with_env(processor_only, Path::new("t"), Mode::Processor, &|_| None).is_ok());
        assert!(parse(processor_only).is_err(), "both modes need a route");
    }

    #[test]
    fn message_limits_are_derived_not_cross_checked() {
        // A small topic simply carries smaller bodies; nothing to reconcile.
        let yaml = MINIMAL.replace(
            "image: { upstream: media }",
            "image: { upstream: media, max_message_bytes: 1MiB }",
        ) + "sender: { max_body_bytes: 8MiB }\nprocessor: { max_response_bytes: 128MiB }\n";
        assert!(parse(&yaml).is_ok());
    }

    #[test]
    fn the_sender_buffer_budget_must_fit_a_whole_body() {
        let yaml =
            MINIMAL.to_string() + "sender: { max_body_bytes: 8MiB, max_buffered_bytes: 4MiB }\n";
        assert!(
            problems(&yaml)
                .contains("sender.max_buffered_bytes: must be at least sender.max_body_bytes")
        );
        let yaml =
            MINIMAL.to_string() + "sender: { max_body_bytes: 8MiB, max_buffered_bytes: 8MiB }\n";
        assert!(parse(&yaml).is_ok(), "room for exactly one body is enough");
        assert_eq!(
            parse(MINIMAL).unwrap().sender.max_buffered_bytes.0,
            1 << 30,
            "1 GiB unless said otherwise"
        );
    }

    #[test]
    fn security_settings_are_cross_checked() {
        let yaml = MINIMAL.replace(
            "{ brokers: 'localhost:9092' }",
            "{ brokers: 'x:1', security: { protocol: sasl_ssl } }",
        );
        assert!(problems(&yaml).contains("needs a `sasl:` block"));

        let yaml = MINIMAL.replace(
            "{ brokers: 'localhost:9092' }",
            "{ brokers: 'x:1', security: { sasl: { mechanism: PLAIN, username_env: U, password_env: P } } }",
        );
        assert!(problems(&yaml).contains("would be ignored"));

        let yaml = MINIMAL.replace(
            "{ brokers: 'localhost:9092' }",
            "{ brokers: 'x:1', security: { protocol: sasl_ssl, sasl: { mechanism: SCRAM-SHA-512, username_env: U, password_env: P } } }",
        );
        assert!(parse(&yaml).is_ok());
    }

    #[test]
    fn processor_settings_are_checked() {
        let yaml = MINIMAL.replace("upstream: media", "upstream: nowhere");
        assert!(problems(&yaml).contains("\"nowhere\" is not listed under `upstreams`"));
        let yaml = MINIMAL.replace("'http://localhost:8000'", "'ftp://localhost'");
        assert!(problems(&yaml).contains("must be http(s)://"));
        let yaml = MINIMAL.replace(
            "image: { upstream: media }",
            "image: { upstream: media, concurrency: 0 }",
        );
        assert!(problems(&yaml).contains("concurrency must be between"));
    }

    #[test]
    fn topic_names_are_validated() {
        for ok in ["image", "image-priority", "a.b_c", "x"] {
            assert!(valid_topic_name(ok), "{ok}");
        }
        for bad in ["", ".", "..", "has space", "slash/y", &"x".repeat(250)] {
            assert!(!valid_topic_name(bad), "{bad:?}");
        }
        let msg = problems(
            &MINIMAL
                .replace(
                    "image: { upstream: media }",
                    "'bad topic': { upstream: media }",
                )
                .replace("topic: image", "topic: 'bad topic'"),
        );
        assert!(msg.contains("not a valid Kafka topic name"), "{msg}");
    }

    #[test]
    fn journal_requires_absolute_directory_and_dlq() {
        for fields in [
            "retry_journal_dir: /journal",
            "retry_journal_dir: relative, dead_letter_topic: failures",
        ] {
            let yaml = format!("{MINIMAL}processor: {{ {fields} }}");
            assert!(problems(&yaml).contains("retry_journal_dir"));
        }
    }

    #[test]
    fn dead_letter_topic_must_be_valid_and_separate() {
        for name in ["image", "request-portal.completions", "bad name", ""] {
            let yaml = format!("{MINIMAL}processor: {{ dead_letter_topic: '{name}' }}");
            assert!(problems(&yaml).contains("processor.dead_letter_topic"));
        }
    }

    #[test]
    fn the_completions_topic_cannot_be_a_task_topic() {
        let yaml = MINIMAL
            .replace(
                "image: { upstream: media }",
                "request-portal.completions: { upstream: media }",
            )
            .replace("topic: image", "topic: request-portal.completions");
        assert!(problems(&yaml).contains("cannot also be a task topic"));
    }

    const JOBS: &str = "
jobs:
  upstream: media
  routes:
    - name: jobs
      paths: ['/v1/jobs/{job}']
      probe: '/v1/jobs/{job}'
      lists: ['/v1/jobs']
";

    #[test]
    fn a_jobs_section_loads_with_defaults_and_the_sender_does_not_need_its_upstream() {
        let c = parse(&format!("{MINIMAL}{JOBS}")).unwrap();
        let j = c.jobs.unwrap();
        assert_eq!(j.topic, "request-portal.jobs");
        assert_eq!(j.partitions, 1);
        assert_eq!(j.heartbeat.0, std::time::Duration::from_secs(1));

        let no_upstream = format!("{MINIMAL}{}", JOBS.replace("  upstream: media\n", ""));
        parse_with_env(&no_upstream, Path::new("t.yml"), Mode::Sender, &|_| None).unwrap();
        assert!(problems(&no_upstream).contains("jobs.upstream: the processor needs"));
        assert!(parse(MINIMAL).unwrap().jobs.is_none());
    }

    #[test]
    fn every_problem_of_the_jobs_section_is_reported() {
        let p = problems(&format!(
            "{MINIMAL}
jobs:
  topic: image
  upstream: nope
  partitions: 0
  concurrency: 0
  heartbeat: 2s
  processor_timeout: 3s
  expected_processors: ['']
  owner_poll_timeout: 0s
  max_list_bytes: 1
  timeout: 0s
  max_body_bytes: 4MiB
  routes:
    - name: jobs
      paths: ['/v1/jobs/*']
      probe: '/v1/jobs'
"
        ));
        for expected in [
            "jobs.topic: \"image\" is already a task topic",
            "jobs.upstream: \"nope\" is not listed",
            "jobs.partitions must be at least 1",
            "jobs.concurrency must be at least 1",
            "jobs.processor_timeout must be at least twice jobs.heartbeat",
            "jobs.timeout must be greater than zero",
            "jobs.owner_poll_timeout must be greater than zero",
            "jobs.max_list_bytes must fit an empty array",
            "jobs.expected_processors must contain nonempty processor IDs",
            "jobs.max_message_bytes must be at least jobs.max_body_bytes",
            "needs exactly one `{job}` segment",
            "probe \"/v1/jobs\" must be a literal path",
        ] {
            assert!(p.contains(expected), "{expected}\n---\n{p}");
        }
        assert!(
            problems(&format!("{MINIMAL}\njobs: {{ upstream: media }}"))
                .contains("jobs.routes: at least one")
        );
    }

    #[test]
    fn rabbitmq_transport() {
        let yaml = include_str!("../../config/rabbitmq.yml");
        let cfg = parse(yaml).unwrap();
        let rabbit = cfg.rabbitmq.unwrap();
        assert!(rabbit.tls.verify_hostname);
        assert_eq!(rabbit.max_message_size.0, 16 * 1024 * 1024);
        for size in ["0", "513MiB"] {
            assert!(parse(&yaml.replace("16MiB", size)).is_err());
        }
        for extra in ["kafka: {brokers: localhost:9092}", ""] {
            let bad = if extra.is_empty() {
                yaml.replace("exchange: request-portal", "exchange: amq.topic")
            } else {
                format!("{yaml}\n{extra}")
            };
            assert!(parse(&bad).is_err());
        }
    }
}
