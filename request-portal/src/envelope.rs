// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The envelope: how an HTTP call travels over the bus, and how its result
//! comes back.
//!
//! Kafka carries one envelope per record. The **value is the HTTP body, byte for
//! byte**: it is never parsed, re-encoded or base64-wrapped, so a 30 MB image
//! request costs one copy into the producer's buffer and nothing else, and
//! `rpk topic consume` shows exactly what the client sent. Everything else is
//! in **record headers**: `tt-*` keys carry the portal's own fields and
//! `h-<name>` keys carry the HTTP headers, one record header per HTTP header
//! value (so repeated headers stay repeated).
//!
//! | request header         | meaning                                            |
//! |------------------------|----------------------------------------------------|
//! | `tt-v`, `tt-kind`      | envelope version (`1`) and `request`               |
//! | `tt-id`                | the portal's id for this call (UUIDv7), also the key |
//! | `tt-method`            | `POST`                                             |
//! | `tt-path`, `tt-query`  | the target, normalized path and raw query          |
//! | `tt-route`             | the route that chose the topic (diagnostic)        |
//! | `tt-deadline`          | unix ms after which nobody is waiting              |
//! | `tt-reply-topic`/`-partition`/`-to` | destination and sender (partition only on Kafka) |
//! | `tt-job`, `tt-probe`   | a call about a job: its kind, and the path that says whether a server holds the job |
//! | `h-<name>`             | an HTTP request header                             |
//!
//! | completion header      | meaning                                            |
//! |------------------------|----------------------------------------------------|
//! | `tt-v`, `tt-kind`      | `1` and `completion`                               |
//! | `tt-id`, `tt-reply-to` | the request's id; the sender instance it is for    |
//! | `tt-outcome`           | `ok` (the inference server answered) or why not    |
//! | `tt-status`            | the inference server's HTTP status (502/504 if none) |
//! | `tt-queue-ms`, `tt-exec-ms`, `tt-attempts`, `tt-processor` | timing and who ran it |
//! | `tt-detail`            | human-readable reason when `outcome` is not `ok`   |
//! | `tt-verdict`           | on the answer to a job call: what this server is to the job |
//! | `h-<name>`             | an HTTP response header                            |
//!
//! The completion's value is the response body, again untouched.
//!
//! A third kind, `presence`, has no value: a processor that answers job calls
//! says with it, every little while, that it is there (`tt-processor`).

use std::sync::Arc;

use bytes::Bytes;
use http::{HeaderName, HeaderValue, Method};
use uuid::Uuid;

use crate::bus::{Delivery, Headers, OutRecord};

pub const VERSION: &str = "1";

pub mod key {
    pub const VERSION: &str = "tt-v";
    pub const KIND: &str = "tt-kind";
    pub const ID: &str = "tt-id";
    pub const METHOD: &str = "tt-method";
    pub const PATH: &str = "tt-path";
    pub const QUERY: &str = "tt-query";
    pub const ROUTE: &str = "tt-route";
    pub const DEADLINE: &str = "tt-deadline";
    pub const REPLY_TOPIC: &str = "tt-reply-topic";
    pub const REPLY_PARTITION: &str = "tt-reply-partition";
    pub const REPLY_TO: &str = "tt-reply-to";
    pub const OUTCOME: &str = "tt-outcome";
    pub const STATUS: &str = "tt-status";
    pub const QUEUE_MS: &str = "tt-queue-ms";
    pub const EXEC_MS: &str = "tt-exec-ms";
    pub const ATTEMPTS: &str = "tt-attempts";
    pub const PROCESSOR: &str = "tt-processor";
    pub const DETAIL: &str = "tt-detail";
    pub const JOB: &str = "tt-job";
    pub const PROBE: &str = "tt-probe";
    pub const POLL_OWNER: &str = "tt-poll-owner";
    pub const VERDICT: &str = "tt-verdict";
    /// Prefix of record headers that are HTTP headers.
    pub const HTTP_PREFIX: &str = "h-";
}

const KIND_REQUEST: &str = "request";
pub(crate) const KIND_COMPLETION: &str = "completion";
const KIND_PRESENCE: &str = "presence";

/// The longest `tt-detail` a completion carries; it is for humans and logs.
const MAX_DETAIL: usize = 512;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EnvelopeError {
    #[error("missing record header {0}")]
    Missing(&'static str),
    #[error("record header {header} is invalid: {reason}")]
    Invalid {
        header: &'static str,
        reason: String,
    },
    #[error("unsupported envelope version {0:?}")]
    UnsupportedVersion(String),
    #[error("not a {expected} envelope (tt-kind is {found:?})")]
    WrongKind {
        expected: &'static str,
        found: String,
    },
}

fn invalid(header: &'static str, reason: impl std::fmt::Display) -> EnvelopeError {
    EnvelopeError::Invalid {
        header,
        reason: reason.to_string(),
    }
}

fn text<'a>(h: &'a Headers, key: &'static str) -> Result<&'a str, EnvelopeError> {
    let raw = h.get(key).ok_or(EnvelopeError::Missing(key))?;
    std::str::from_utf8(raw).map_err(|_| invalid(key, "not UTF-8"))
}

fn number<T: std::str::FromStr>(h: &Headers, key: &'static str) -> Result<T, EnvelopeError>
where
    T::Err: std::fmt::Display,
{
    text(h, key)?.parse().map_err(|e| invalid(key, e))
}

fn check_preamble(h: &Headers, kind: &'static str) -> Result<(), EnvelopeError> {
    let v = text(h, key::VERSION)?;
    if v != VERSION {
        return Err(EnvelopeError::UnsupportedVersion(v.to_string()));
    }
    let found = text(h, key::KIND)?;
    if found != kind {
        return Err(EnvelopeError::WrongKind {
            expected: kind,
            found: found.to_string(),
        });
    }
    Ok(())
}

fn parse_id(h: &Headers) -> Result<Uuid, EnvelopeError> {
    Uuid::parse_str(text(h, key::ID)?).map_err(|e| invalid(key::ID, e))
}

/// Every `h-*` record header becomes an HTTP header. A single malformed one
/// rejects the envelope: our own sender never produces one, so it means
/// corruption, and quietly dropping (say) an authorization header would change
/// what the request means.
fn http_headers(h: &Headers) -> Result<Vec<(HeaderName, HeaderValue)>, EnvelopeError> {
    let mut out = Vec::new();
    for (k, v) in h.iter() {
        let Some(name) = k.strip_prefix(key::HTTP_PREFIX) else {
            continue;
        };
        let name = HeaderName::from_bytes(name.as_bytes())
            .map_err(|_| invalid(key::HTTP_PREFIX, format!("{k:?} is not a header name")))?;
        let value = HeaderValue::from_maybe_shared(v.clone()).map_err(|_| {
            invalid(
                key::HTTP_PREFIX,
                format!("the value of {k:?} is not a valid header value"),
            )
        })?;
        out.push((name, value));
    }
    Ok(out)
}

fn push_http_headers(out: &mut Headers, headers: &[(HeaderName, HeaderValue)]) {
    for (name, value) in headers {
        out.push(
            format!("{}{}", key::HTTP_PREFIX, name.as_str()),
            Bytes::copy_from_slice(value.as_bytes()),
        );
    }
}

/// RabbitMQ routes to the sender instance. Only Kafka uses a partition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplyAddress {
    pub topic: Arc<str>,
    pub partition: Option<i32>,
    pub instance: Arc<str>,
}

#[derive(Debug, Clone)]
pub struct RequestEnvelope {
    pub id: Uuid,
    pub method: Method,
    /// Normalized, starts with `/`.
    pub path: String,
    /// The raw query string, without the `?`.
    pub query: Option<String>,
    pub route: Option<String>,
    /// Unix ms after which the caller has given up.
    pub deadline_ms: i64,
    pub reply: ReplyAddress,
    pub headers: Vec<(HeaderName, HeaderValue)>,
    pub body: Bytes,
    /// Set on a call about a job, which every processor reads.
    pub job: Option<JobCall>,
}

/// A call about a job that exists somewhere: every processor gets it and
/// answers for the inference server it stands in front of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobCall {
    /// A call for one job. `probe` is the read-only path that answers 2xx on
    /// the server that holds the job; `None` when the call is that question
    /// itself.
    One { probe: Option<String> },
    /// The list of jobs: every server answers with its own.
    List,
}

impl RequestEnvelope {
    pub fn into_record(self, topic: Arc<str>, timestamp_ms: i64) -> OutRecord {
        let mut h = Headers::with_capacity(9 + self.headers.len());
        h.push(key::VERSION, Bytes::from_static(VERSION.as_bytes()));
        h.push(key::KIND, Bytes::from_static(KIND_REQUEST.as_bytes()));
        let id = Bytes::from(self.id.to_string());
        h.push(key::ID, id.clone());
        h.push(
            key::METHOD,
            Bytes::copy_from_slice(self.method.as_str().as_bytes()),
        );
        h.push(key::PATH, Bytes::from(self.path));
        if let Some(q) = self.query {
            h.push(key::QUERY, Bytes::from(q));
        }
        if let Some(r) = self.route {
            h.push(key::ROUTE, Bytes::from(r));
        }
        h.push(key::DEADLINE, Bytes::from(self.deadline_ms.to_string()));
        h.push(
            key::REPLY_TOPIC,
            Bytes::copy_from_slice(self.reply.topic.as_bytes()),
        );
        if let Some(partition) = self.reply.partition {
            h.push(key::REPLY_PARTITION, Bytes::from(partition.to_string()));
        }
        h.push(
            key::REPLY_TO,
            Bytes::copy_from_slice(self.reply.instance.as_bytes()),
        );
        match self.job {
            None => {}
            Some(JobCall::List) => h.push(key::JOB, Bytes::from_static(b"list")),
            Some(JobCall::One { probe }) => {
                h.push(key::JOB, Bytes::from_static(b"one"));
                if let Some(probe) = probe {
                    h.push(key::PROBE, Bytes::from(probe));
                }
            }
        }
        push_http_headers(&mut h, &self.headers);
        OutRecord {
            topic,
            partition: None,
            key: id,
            headers: h,
            payload: self.body,
            timestamp_ms,
        }
    }

    /// Whether a record is a request at all, without decoding it: the topic of
    /// job calls also carries the processors' presence.
    pub fn is_request(d: &Delivery) -> bool {
        d.headers.get_str(key::KIND) == Some(KIND_REQUEST)
    }

    pub fn from_delivery(d: &Delivery) -> Result<Self, EnvelopeError> {
        let h = &d.headers;
        check_preamble(h, KIND_REQUEST)?;
        let method = Method::from_bytes(text(h, key::METHOD)?.as_bytes())
            .map_err(|e| invalid(key::METHOD, e))?;
        let path = text(h, key::PATH)?;
        if !path.starts_with('/') {
            return Err(invalid(key::PATH, "must start with '/'"));
        }
        let query = h.get_str(key::QUERY).map(str::to_string);
        let envelope = Self {
            id: parse_id(h)?,
            method,
            path: path.to_string(),
            query,
            route: h.get_str(key::ROUTE).map(str::to_string),
            deadline_ms: number(h, key::DEADLINE)?,
            reply: reply_address(d)?,
            headers: http_headers(h)?,
            body: d.payload.clone(),
            job: match h.get_str(key::JOB) {
                None => None,
                Some("list") => Some(JobCall::List),
                Some("one") => {
                    let probe = h.get_str(key::PROBE).map(str::to_string);
                    if let Some(p) = &probe {
                        http::uri::PathAndQuery::try_from(p.as_str())
                            .map_err(|e| invalid(key::PROBE, e))?;
                    }
                    Some(JobCall::One { probe })
                }
                Some(other) => return Err(invalid(key::JOB, format!("unknown kind {other:?}"))),
            },
        };
        // The target ends up in a URI; refuse what a URI cannot hold now,
        // not when the call is made.
        http::uri::PathAndQuery::try_from(envelope.target()).map_err(|e| invalid(key::PATH, e))?;
        Ok(envelope)
    }

    /// The request target: `/path` or `/path?query`.
    pub fn target(&self) -> String {
        match &self.query {
            Some(q) => format!("{}?{q}", self.path),
            None => self.path.clone(),
        }
    }

    /// Whatever can be recovered of an envelope that does not decode, so the
    /// processor can still tell the caller instead of leaving it to time out.
    pub fn salvage_reply(d: &Delivery) -> Option<(Uuid, ReplyAddress)> {
        Some((parse_id(&d.headers).ok()?, reply_address(d).ok()?))
    }
}

fn reply_address(d: &Delivery) -> Result<ReplyAddress, EnvelopeError> {
    let h = &d.headers;
    let partition = if d.partition == crate::bus::rabbit::AMQP_DELIVERY {
        None
    } else {
        let p: i32 = number(h, key::REPLY_PARTITION)?;
        if p < 0 {
            return Err(invalid(key::REPLY_PARTITION, "must not be negative"));
        }
        Some(p)
    };
    Ok(ReplyAddress {
        topic: text(h, key::REPLY_TOPIC)?.into(),
        partition,
        instance: text(h, key::REPLY_TO)?.into(),
    })
}

/// Why a call ended the way it did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Outcome {
    /// The inference server answered; `status` is its status, whatever it is.
    Ok,
    /// It could not be reached (refused, unresolvable, connect timeout).
    UpstreamUnreachable,
    /// It did not answer in time.
    UpstreamTimeout,
    ResponseTooLarge,
    /// The portal itself failed: a malformed envelope, a bug.
    Internal,
}

impl Outcome {
    pub const ALL: [Outcome; 5] = [
        Outcome::Ok,
        Outcome::UpstreamUnreachable,
        Outcome::UpstreamTimeout,
        Outcome::ResponseTooLarge,
        Outcome::Internal,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::UpstreamUnreachable => "upstream_unreachable",
            Self::UpstreamTimeout => "upstream_timeout",
            Self::ResponseTooLarge => "response_too_large",
            Self::Internal => "internal",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|o| o.as_str() == s)
    }
}

/// What an inference server is to the job a call is about, as its processor
/// found out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Verdict {
    /// It holds the job; the completion is its answer to the call.
    Owner,
    /// It does not have the job; the completion is its "not found".
    NotMine,
    /// It refused the caller (401/403) before saying anything about the job.
    Denied,
    /// It could not say: unreachable, or an answer that is neither.
    Unknown,
    /// Its own list of jobs.
    List,
}

impl Verdict {
    pub const ALL: [Verdict; 5] = [
        Verdict::Owner,
        Verdict::NotMine,
        Verdict::Denied,
        Verdict::Unknown,
        Verdict::List,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Owner => "owner",
            Self::NotMine => "not_mine",
            Self::Denied => "denied",
            Self::Unknown => "unknown",
            Self::List => "list",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|v| v.as_str() == s)
    }
}

/// "I am here", from a processor that answers job calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Presence {
    pub processor: String,
}

impl Presence {
    pub fn to_record(&self, topic: Arc<str>, timestamp_ms: i64) -> OutRecord {
        let mut h = Headers::with_capacity(3);
        h.push(key::VERSION, Bytes::from_static(VERSION.as_bytes()));
        h.push(key::KIND, Bytes::from_static(KIND_PRESENCE.as_bytes()));
        let who = Bytes::copy_from_slice(self.processor.as_bytes());
        h.push(key::PROCESSOR, who.clone());
        OutRecord {
            topic,
            partition: None,
            key: who,
            headers: h,
            payload: Bytes::new(),
            timestamp_ms,
        }
    }

    /// `None` for any other kind of record.
    pub fn from_delivery(d: &Delivery) -> Option<Self> {
        check_preamble(&d.headers, KIND_PRESENCE).ok()?;
        Some(Self {
            processor: d.headers.get_str(key::PROCESSOR)?.to_string(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct Completion {
    pub id: Uuid,
    /// The sender instance the completion is for.
    pub reply_to: String,
    pub outcome: Outcome,
    pub status: u16,
    pub headers: Vec<(HeaderName, HeaderValue)>,
    pub body: Bytes,
    pub queue_ms: Option<u64>,
    pub exec_ms: Option<u64>,
    pub attempts: u32,
    pub processor: String,
    pub detail: Option<String>,
    /// Set on the answer to a job call.
    pub verdict: Option<Verdict>,
}

impl Completion {
    /// The record to publish. It borrows, so a completion that was not
    /// acknowledged can be sent again; the body is shared, not copied.
    pub fn to_record(&self, to: &ReplyAddress, timestamp_ms: i64) -> OutRecord {
        let mut h = Headers::with_capacity(10 + self.headers.len());
        h.push(key::VERSION, Bytes::from_static(VERSION.as_bytes()));
        h.push(key::KIND, Bytes::from_static(KIND_COMPLETION.as_bytes()));
        let id = Bytes::from(self.id.to_string());
        h.push(key::ID, id.clone());
        h.push(
            key::REPLY_TO,
            Bytes::copy_from_slice(self.reply_to.as_bytes()),
        );
        h.push(
            key::OUTCOME,
            Bytes::from_static(self.outcome.as_str().as_bytes()),
        );
        h.push(key::STATUS, Bytes::from(self.status.to_string()));
        if let Some(ms) = self.queue_ms {
            h.push(key::QUEUE_MS, Bytes::from(ms.to_string()));
        }
        if let Some(ms) = self.exec_ms {
            h.push(key::EXEC_MS, Bytes::from(ms.to_string()));
        }
        h.push(key::ATTEMPTS, Bytes::from(self.attempts.to_string()));
        h.push(
            key::PROCESSOR,
            Bytes::copy_from_slice(self.processor.as_bytes()),
        );
        if let Some(detail) = &self.detail {
            h.push(
                key::DETAIL,
                Bytes::copy_from_slice(truncated_utf8(detail, MAX_DETAIL).as_bytes()),
            );
        }
        if let Some(verdict) = self.verdict {
            h.push(
                key::VERDICT,
                Bytes::from_static(verdict.as_str().as_bytes()),
            );
        }
        push_http_headers(&mut h, &self.headers);
        OutRecord {
            topic: to.topic.clone(),
            partition: to.partition,
            key: id,
            headers: h,
            payload: self.body.clone(),
            timestamp_ms,
        }
    }

    /// Which sender instance a completion is for, without decoding the rest.
    /// Senders sharing a partition use it to skip each other's completions.
    pub fn addressee(d: &Delivery) -> Option<&str> {
        d.headers.get_str(key::REPLY_TO)
    }

    pub fn from_delivery(d: &Delivery) -> Result<Self, EnvelopeError> {
        let h = &d.headers;
        check_preamble(h, KIND_COMPLETION)?;
        let outcome_text = text(h, key::OUTCOME)?;
        let outcome = Outcome::parse(outcome_text)
            .ok_or_else(|| invalid(key::OUTCOME, format!("unknown outcome {outcome_text:?}")))?;
        let status: u16 = number(h, key::STATUS)?;
        if !(100..=599).contains(&status) {
            return Err(invalid(key::STATUS, "not an HTTP status"));
        }
        Ok(Self {
            id: parse_id(h)?,
            reply_to: text(h, key::REPLY_TO)?.to_string(),
            outcome,
            status,
            headers: http_headers(h)?,
            body: d.payload.clone(),
            // Timings are diagnostics: a garbled one is not worth failing a
            // request that otherwise succeeded.
            queue_ms: h.get_str(key::QUEUE_MS).and_then(|s| s.parse().ok()),
            exec_ms: h.get_str(key::EXEC_MS).and_then(|s| s.parse().ok()),
            attempts: h
                .get_str(key::ATTEMPTS)
                .and_then(|s| s.parse().ok())
                .unwrap_or(1),
            processor: h.get_str(key::PROCESSOR).unwrap_or_default().to_string(),
            detail: h.get_str(key::DETAIL).map(str::to_string),
            verdict: match h.get_str(key::VERDICT) {
                None => None,
                Some(v) => Some(
                    Verdict::parse(v)
                        .ok_or_else(|| invalid(key::VERDICT, format!("unknown verdict {v:?}")))?,
                ),
            },
        })
    }
}

fn truncated_utf8(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut cut = max;
    while !s.is_char_boundary(cut) {
        cut -= 1;
    }
    &s[..cut]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply() -> ReplyAddress {
        ReplyAddress {
            topic: "request-portal.completions".into(),
            partition: Some(7),
            instance: "sender-a".into(),
        }
    }

    fn request() -> RequestEnvelope {
        RequestEnvelope {
            id: Uuid::now_v7(),
            method: Method::POST,
            path: "/v1/images/generations".into(),
            query: Some("a=1&b=%20x".into()),
            route: Some("images".into()),
            deadline_ms: 1_900_000_000_000,
            reply: reply(),
            headers: vec![
                (
                    HeaderName::from_static("content-type"),
                    HeaderValue::from_static("application/json"),
                ),
                (
                    HeaderName::from_static("x-tag"),
                    HeaderValue::from_static("a"),
                ),
                (
                    HeaderName::from_static("x-tag"),
                    HeaderValue::from_static("b"),
                ),
                (
                    HeaderName::from_static("x-bin"),
                    HeaderValue::from_bytes(b"caf\xe9").unwrap(),
                ),
            ],
            body: Bytes::from_static(b"{\"prompt\":\"a cat\"}"),
            job: None,
        }
    }

    fn delivered(r: OutRecord) -> Delivery {
        Delivery {
            partition: 3,
            offset: 42,
            timestamp_ms: Some(r.timestamp_ms),
            key: Some(r.key),
            headers: r.headers,
            payload: r.payload,
        }
    }

    #[test]
    fn rabbit_request_and_completion_need_no_partition() {
        let mut req = request();
        req.reply.partition = None;
        let mut d = delivered(req.clone().into_record("image".into(), 1));
        assert!(d.headers.get(key::REPLY_PARTITION).is_none());
        assert!(
            RequestEnvelope::from_delivery(&d).is_err(),
            "Kafka needs a partition"
        );
        d.partition = crate::bus::rabbit::AMQP_DELIVERY;
        assert_eq!(RequestEnvelope::from_delivery(&d).unwrap().reply, req.reply);
        assert_eq!(RequestEnvelope::salvage_reply(&d).unwrap().1, req.reply);
        assert_eq!(completion().to_record(&req.reply, 2).partition, None);
    }

    #[test]
    fn request_round_trips_with_the_body_untouched() {
        let original = request();
        let record = original.clone().into_record("image".into(), 5);
        assert_eq!(&*record.topic, "image");
        assert_eq!(record.key, Bytes::from(original.id.to_string()));
        assert_eq!(
            record.payload, original.body,
            "the value is the body, verbatim"
        );

        let back = RequestEnvelope::from_delivery(&delivered(record)).unwrap();
        assert_eq!(back.id, original.id);
        assert_eq!(back.method, Method::POST);
        assert_eq!(back.target(), "/v1/images/generations?a=1&b=%20x");
        assert_eq!(back.route.as_deref(), Some("images"));
        assert_eq!(back.deadline_ms, original.deadline_ms);
        assert_eq!(back.reply, original.reply);
        assert_eq!(
            back.headers, original.headers,
            "order, repeats and binary values survive"
        );
        assert_eq!(back.body, original.body);
    }

    #[test]
    fn binary_and_empty_bodies_survive() {
        for body in [Bytes::new(), Bytes::from((0..=255u8).collect::<Vec<_>>())] {
            let mut r = request();
            r.body = body.clone();
            let back =
                RequestEnvelope::from_delivery(&delivered(r.into_record("t".into(), 0))).unwrap();
            assert_eq!(back.body, body);
        }
    }

    #[test]
    fn a_request_with_no_query_has_no_query_header() {
        let mut r = request();
        r.query = None;
        let record = r.into_record("t".into(), 0);
        assert!(record.headers.get(key::QUERY).is_none());
        let back = RequestEnvelope::from_delivery(&delivered(record)).unwrap();
        assert_eq!(back.target(), "/v1/images/generations");
    }

    #[test]
    fn record_headers_are_readable_with_standard_tools() {
        let record = request().into_record("image".into(), 5);
        let get = |k| record.headers.get_str(k).unwrap().to_string();
        assert_eq!(get(key::VERSION), "1");
        assert_eq!(get(key::KIND), "request");
        assert_eq!(get(key::METHOD), "POST");
        assert_eq!(get(key::REPLY_PARTITION), "7");
        assert_eq!(get("h-content-type"), "application/json");
        let tags: Vec<_> = record
            .headers
            .iter()
            .filter(|(k, _)| *k == "h-x-tag")
            .collect();
        assert_eq!(tags.len(), 2, "one record header per HTTP header value");
    }

    #[test]
    fn broken_requests_are_rejected_with_the_reason() {
        let good = request().into_record("t".into(), 0);
        let strip = |k: &str| {
            let mut d = delivered(good.clone());
            let kept: Vec<_> = d
                .headers
                .iter()
                .filter(|(n, _)| *n != k)
                .map(|(n, v)| (n.to_string(), v.clone()))
                .collect();
            d.headers = Headers::default();
            for (n, v) in kept {
                d.headers.push(n, v);
            }
            d
        };
        for k in [
            key::VERSION,
            key::KIND,
            key::ID,
            key::METHOD,
            key::PATH,
            key::DEADLINE,
            key::REPLY_TOPIC,
            key::REPLY_PARTITION,
            key::REPLY_TO,
        ] {
            assert_eq!(
                RequestEnvelope::from_delivery(&strip(k)).unwrap_err(),
                EnvelopeError::Missing(k)
            );
        }

        let mut d = delivered(good.clone());
        d.headers = {
            let mut h = Headers::default();
            for (k, v) in good.headers.iter() {
                match k {
                    key::VERSION => h.push(k.to_string(), Bytes::from_static(b"2")),
                    key::PATH => h.push(k.to_string(), Bytes::from_static(b"no-slash")),
                    _ => h.push(k.to_string(), v.clone()),
                }
            }
            h
        };
        assert!(
            matches!(RequestEnvelope::from_delivery(&d).unwrap_err(), EnvelopeError::UnsupportedVersion(v) if v == "2")
        );
    }

    #[test]
    fn hostile_values_are_rejected_not_trusted() {
        let good = request().into_record("t".into(), 0);
        let with = |k: &str, v: &[u8]| {
            let mut d = delivered(good.clone());
            let mut h = Headers::default();
            for (name, value) in good.headers.iter() {
                if name == k {
                    h.push(name.to_string(), Bytes::copy_from_slice(v));
                } else {
                    h.push(name.to_string(), value.clone());
                }
            }
            d.headers = h;
            d
        };
        for (k, v) in [
            (key::METHOD, &b"NOT A METHOD"[..]),
            (key::PATH, b"/a b"),
            (key::PATH, b"/a\r\nHost: evil"),
            (key::DEADLINE, b"soon"),
            (key::REPLY_PARTITION, b"-1"),
            (key::REPLY_PARTITION, b"x"),
            (key::ID, b"not-a-uuid"),
            ("h-x-tag", b"line\nbreak"),
        ] {
            assert!(
                RequestEnvelope::from_delivery(&with(k, v)).is_err(),
                "{k}={v:?} must be rejected"
            );
        }
        // A header name that is not a token.
        let mut d = delivered(good);
        d.headers.push("h-bad name", Bytes::from_static(b"v"));
        assert!(RequestEnvelope::from_delivery(&d).is_err());
    }

    #[test]
    fn a_broken_envelope_can_still_be_answered_when_the_reply_address_survives() {
        let good = request();
        let id = good.id;
        let mut d = delivered(good.into_record("t".into(), 0));
        d.headers = {
            let mut h = Headers::default();
            for (k, v) in d.headers.iter() {
                if k != key::METHOD {
                    h.push(k.to_string(), v.clone());
                }
            }
            h
        };
        assert!(RequestEnvelope::from_delivery(&d).is_err());
        let (sid, addr) =
            RequestEnvelope::salvage_reply(&d).expect("id and reply address are intact");
        assert_eq!(sid, id);
        assert_eq!(addr, reply());

        d.headers = Headers::default();
        assert!(RequestEnvelope::salvage_reply(&d).is_none());
    }

    fn completion() -> Completion {
        Completion {
            id: Uuid::now_v7(),
            reply_to: "sender-a".into(),
            outcome: Outcome::Ok,
            status: 201,
            headers: vec![
                (
                    HeaderName::from_static("content-type"),
                    HeaderValue::from_static("image/png"),
                ),
                (
                    HeaderName::from_static("set-cookie"),
                    HeaderValue::from_static("a=1"),
                ),
                (
                    HeaderName::from_static("set-cookie"),
                    HeaderValue::from_static("b=2"),
                ),
            ],
            body: Bytes::from_static(b"\x89PNG\r\n\x1a\n"),
            queue_ms: Some(12),
            exec_ms: Some(3400),
            attempts: 2,
            processor: "proc-1".into(),
            detail: None,
            verdict: None,
        }
    }

    #[test]
    fn completion_round_trips_and_is_addressed_to_the_reply_partition() {
        let c = completion();
        let record = c.to_record(&reply(), 9);
        assert_eq!(&*record.topic, "request-portal.completions");
        assert_eq!(
            record.partition,
            Some(7),
            "explicit partition: the sender reads that one"
        );
        assert_eq!(record.payload, c.body);

        let d = delivered(record);
        assert_eq!(Completion::addressee(&d), Some("sender-a"));
        let back = Completion::from_delivery(&d).unwrap();
        assert_eq!(back.id, c.id);
        assert_eq!(back.outcome, Outcome::Ok);
        assert_eq!(back.status, 201);
        assert_eq!(back.headers, c.headers);
        assert_eq!(back.body, c.body);
        assert_eq!(
            (back.queue_ms, back.exec_ms, back.attempts),
            (Some(12), Some(3400), 2)
        );
        assert_eq!(back.processor, "proc-1");
    }

    #[test]
    fn failure_outcomes_carry_a_bounded_detail() {
        let mut c = completion();
        c.outcome = Outcome::UpstreamUnreachable;
        c.status = 502;
        c.body = Bytes::new();
        c.detail = Some("é".repeat(1000));
        let d = delivered(c.to_record(&reply(), 0));
        let back = Completion::from_delivery(&d).unwrap();
        assert_eq!(back.outcome, Outcome::UpstreamUnreachable);
        let detail = back.detail.unwrap();
        assert!(
            detail.len() <= MAX_DETAIL && detail.chars().all(|c| c == 'é'),
            "cut on a char boundary"
        );
    }

    #[test]
    fn a_request_is_not_mistaken_for_a_completion_and_vice_versa() {
        let req = delivered(request().into_record("t".into(), 0));
        assert!(matches!(
            Completion::from_delivery(&req),
            Err(EnvelopeError::WrongKind { .. })
        ));
        let comp = delivered(completion().to_record(&reply(), 0));
        assert!(matches!(
            RequestEnvelope::from_delivery(&comp),
            Err(EnvelopeError::WrongKind { .. })
        ));
    }

    #[test]
    fn completions_with_nonsense_status_or_outcome_are_rejected() {
        let good = completion().to_record(&reply(), 0);
        for (k, v) in [
            (key::STATUS, "99"),
            (key::STATUS, "600"),
            (key::STATUS, "x"),
            (key::OUTCOME, "great"),
        ] {
            let mut d = delivered(good.clone());
            let mut h = Headers::default();
            for (name, value) in good.headers.iter() {
                if name == k {
                    h.push(name.to_string(), Bytes::from(v));
                } else {
                    h.push(name.to_string(), value.clone());
                }
            }
            d.headers = h;
            assert!(Completion::from_delivery(&d).is_err(), "{k}={v}");
        }
    }

    #[test]
    fn outcomes_round_trip_through_their_names() {
        for o in Outcome::ALL {
            assert_eq!(Outcome::parse(o.as_str()), Some(o));
        }
        assert_eq!(Outcome::parse("nope"), None);
    }

    #[test]
    fn a_job_call_and_its_verdict_survive_the_bus() {
        let d = |record: OutRecord| Delivery {
            partition: 0,
            offset: 0,
            timestamp_ms: Some(record.timestamp_ms),
            key: Some(record.key),
            headers: record.headers,
            payload: record.payload,
        };
        for job in [
            None,
            Some(JobCall::List),
            Some(JobCall::One { probe: None }),
            Some(JobCall::One {
                probe: Some("/v1/jobs/abc".into()),
            }),
        ] {
            let env = RequestEnvelope {
                id: Uuid::now_v7(),
                method: Method::DELETE,
                path: "/v1/jobs/abc".into(),
                query: None,
                route: Some("jobs".into()),
                deadline_ms: 5,
                reply: reply(),
                headers: Vec::new(),
                body: Bytes::new(),
                job: job.clone(),
            };
            let delivery = d(env.into_record("request-portal.jobs".into(), 1));
            assert!(RequestEnvelope::is_request(&delivery));
            assert_eq!(Presence::from_delivery(&delivery), None);
            assert_eq!(RequestEnvelope::from_delivery(&delivery).unwrap().job, job);
        }

        for verdict in Verdict::ALL.into_iter().map(Some).chain([None]) {
            let completion = Completion {
                id: Uuid::now_v7(),
                reply_to: "sender-0".into(),
                outcome: Outcome::Ok,
                status: 404,
                headers: Vec::new(),
                body: Bytes::from_static(b"{}"),
                queue_ms: None,
                exec_ms: Some(1),
                attempts: 1,
                processor: "p-1".into(),
                detail: None,
                verdict,
            };
            let back = Completion::from_delivery(&d(completion.to_record(&reply(), 1))).unwrap();
            assert_eq!(back.verdict, verdict);
            assert_eq!(back.processor, "p-1");
        }

        let here = Presence {
            processor: "p-1".into(),
        };
        let delivery = d(here.to_record("request-portal.jobs".into(), 1));
        assert!(!RequestEnvelope::is_request(&delivery));
        assert_eq!(Presence::from_delivery(&delivery), Some(here));
    }
}
