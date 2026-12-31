// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Running a queued call on the inference server.
//!
//! The call is made exactly as the caller made it: same method, path, query,
//! headers and body. What this module adds is the discipline a queue allows:
//!
//! - **Retries only when they cannot duplicate work.** A refused connection
//!   (nothing was sent) and an explicit `429`/`503` (the server said "not now")
//!   are retried with exponential backoff and jitter. `Retry-After` is honoured
//!   as a floor, even beyond `max_backoff`.
//!   A timeout or a reset after the request went out is *not*: the server may be
//!   halfway through a generation, and these calls are not idempotent.
//! - **The deadline is the budget.** Attempts, backoff and reading the response
//!   all share the time left before the caller gives up; nothing runs for a
//!   caller who is gone.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use bytes::Bytes;
use futures_util::stream::{FuturesUnordered, StreamExt};
use http::uri::{Authority, Scheme};
use http::{HeaderName, HeaderValue, Request, Uri};
use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::{TokioExecutor, TokioTimer};
use tokio::sync::{Mutex, OwnedMutexGuard};

use crate::bus::{Consumer, Delivery, RecvError};
use crate::config::model::{RetryConfig, UpstreamConfig};
use crate::envelope::{Outcome, RequestEnvelope};
use crate::http::headers::{response_header_allowed, upstream_request_header_allowed};
use crate::observability::metrics::{TopicHandles, class_index};

#[cfg(feature = "tls")]
type Connector = hyper_rustls::HttpsConnector<HttpConnector>;
#[cfg(not(feature = "tls"))]
type Connector = HttpConnector;

type HyperClient = Client<Connector, Full<Bytes>>;

/// Generation topics share one pool and one reservation per local server.
pub(super) struct Pool {
    pub servers: Vec<Upstream>,
    cursor: std::sync::atomic::AtomicUsize,
}

impl Pool {
    pub fn new(cfg: &UpstreamConfig) -> anyhow::Result<Self> {
        let mut servers = vec![Upstream::new(cfg)?];
        for url in &cfg.additional_urls {
            let mut member = cfg.clone();
            member.url.clone_from(url);
            servers.push(Upstream::new(&member)?);
        }
        Ok(Self {
            servers,
            cursor: Default::default(),
        })
    }

    /// Reserve one server across every generation topic using this pool. A
    /// quiet topic must release its reservation and re-probe rather than wait
    /// forever in recv() with stale information.
    pub(super) async fn receive(
        &self,
        consumer: &dyn Consumer,
        queue_size_threshold: Option<u64>,
    ) -> Result<(Delivery, Dispatch), RecvError> {
        let Some(limit) = queue_size_threshold else {
            let delivery = consumer.recv().await?;
            return Ok((delivery, Dispatch::RoundRobin(self.next_index())));
        };
        let mut idle = Duration::from_millis(10);
        loop {
            let dispatch = self.reserve(limit, self.next_index()).await;
            if let Some(delivery) = consumer.poll_task().await? {
                return Ok((delivery, dispatch));
            }
            drop(dispatch);
            tokio::time::sleep(idle).await;
            idle = (idle * 2).min(Duration::from_millis(250));
        }
    }

    async fn reserve(&self, limit: u64, start: usize) -> Dispatch {
        const RECHECK: Duration = Duration::from_millis(50);
        loop {
            let mut probes = FuturesUnordered::new();
            for offset in 0..self.servers.len() {
                let index = (start + offset) % self.servers.len();
                let server = &self.servers[index];
                probes.push(async move {
                    let guard =
                        tokio::time::timeout(RECHECK, server.reservation.clone().lock_owned())
                            .await
                            .ok()?;
                    server
                        .accepts_job(limit)
                        .await
                        .then_some(Dispatch::Reserved {
                            index,
                            limit,
                            guard,
                        })
                });
            }
            while let Some(candidate) = probes.next().await {
                if let Some(dispatch) = candidate {
                    return dispatch;
                }
            }
            tokio::time::sleep(RECHECK).await;
        }
    }

    fn next_index(&self) -> usize {
        let idx = self
            .cursor
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        idx % self.servers.len()
    }
}

/// Kafka can select a new server on a connect failure. Job operations and
/// RabbitMQ workers stay pinned to their assigned server across retries.
pub(super) enum Dispatch {
    Owner(usize),
    // Release the worker as soon as HTTP processing ends, before publication.
    Worker {
        index: usize,
        _done: tokio::sync::oneshot::Sender<()>,
    },
    RoundRobin(usize),
    Reserved {
        index: usize,
        limit: u64,
        guard: OwnedMutexGuard<()>,
    },
}

impl Dispatch {
    fn index(&self) -> usize {
        match *self {
            Self::Owner(index)
            | Self::Worker { index, .. }
            | Self::RoundRobin(index)
            | Self::Reserved { index, .. } => index,
        }
    }

    async fn reconnect(self, pool: &Pool, delay: Duration) -> Self {
        let next = (self.index() + 1) % pool.servers.len();
        let wait = tokio::time::sleep(delay);
        match self {
            Self::Reserved { limit, guard, .. } => {
                // The failed connection invalidates the probe. Release the
                // server before backoff and check capacity again afterwards.
                drop(guard);
                wait.await;
                pool.reserve(limit, next).await
            }
            Self::RoundRobin(_) => {
                wait.await;
                Self::RoundRobin(next)
            }
            Self::Owner(_) | Self::Worker { .. } => {
                wait.await;
                self
            }
        }
    }
}

#[derive(serde::Deserialize)]
struct Liveness {
    model_ready: bool,
    queue_size: u64,
}

pub struct Upstream {
    reservation: Arc<Mutex<()>>,
    client: HyperClient,
    scheme: Scheme,
    authority: Authority,
    /// The base path without a trailing slash; empty for the root.
    base_path: String,
    /// Set on every request, replacing the envelope's value.
    overrides: Vec<(HeaderName, HeaderValue)>,
}

/// What came of running one task.
#[derive(Debug)]
pub struct CallResult {
    pub outcome: Outcome,
    /// The inference server's status, or the one the portal reports instead.
    pub status: u16,
    pub headers: Vec<(HeaderName, HeaderValue)>,
    pub body: Bytes,
    pub attempts: u32,
    /// Set only when the final allowed attempt hit an enabled retry condition.
    /// Preserve the upstream status even if reading its body fails.
    pub exhausted: Option<(&'static str, u16)>,
    pub detail: Option<String>,
}

impl CallResult {
    fn failure(outcome: Outcome, status: u16, attempts: u32, detail: impl Into<String>) -> Self {
        Self {
            outcome,
            status,
            headers: Vec::new(),
            body: Bytes::new(),
            attempts,
            exhausted: None,
            detail: Some(detail.into()),
        }
    }
}

impl Upstream {
    pub fn new(cfg: &UpstreamConfig) -> anyhow::Result<Self> {
        let uri: Uri = cfg.url.parse().context("invalid upstream url")?;
        let (Some(scheme), Some(authority)) = (uri.scheme().cloned(), uri.authority().cloned())
        else {
            bail!(
                "upstream url {:?} must be http(s)://host[:port][/base]",
                cfg.url
            );
        };
        let overrides = cfg
            .headers
            .iter()
            .map(|(k, v)| {
                Ok((
                    HeaderName::try_from(k.as_str())
                        .with_context(|| format!("header name {k:?}"))?,
                    HeaderValue::try_from(v.as_str())
                        .with_context(|| format!("value of header {k:?}"))?,
                ))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        let mut http = HttpConnector::new();
        http.enforce_http(false);
        http.set_nodelay(true);
        http.set_connect_timeout(Some(cfg.connect_timeout.0));
        http.set_keepalive(Some(Duration::from_secs(60)));
        // `ring` is deprecated for lacking post-quantum key exchange; for a hop to
        // an inference server inside the deployment that is not a concern, and
        // the alternative (aws-lc-rs) would add another C build to the image.
        #[cfg(feature = "tls")]
        #[allow(deprecated)]
        let connector = hyper_rustls::HttpsConnectorBuilder::new()
            .with_provider_and_webpki_roots(rustls::crypto::ring::default_provider())
            .context("loading the TLS root certificates")?
            .https_or_http()
            .enable_http1()
            .enable_http2()
            .wrap_connector(http);
        #[cfg(not(feature = "tls"))]
        let connector = http;

        let mut builder = Client::builder(TokioExecutor::new());
        builder
            .pool_timer(TokioTimer::new())
            .pool_idle_timeout(cfg.idle_timeout.0)
            .pool_max_idle_per_host(cfg.max_idle_per_host);
        if cfg.http2 {
            builder.http2_only(true);
        }
        Ok(Self {
            reservation: Arc::default(),
            client: builder.build(connector),
            scheme,
            authority,
            base_path: uri.path().trim_end_matches('/').to_string(),
            overrides,
        })
    }

    /// Coalesce the same server across named upstream pools. Preserve base
    /// paths for distinct services behind one reverse proxy.
    pub(super) fn endpoint(&self) -> (String, String, u16, String) {
        let port = self
            .authority
            .port_u16()
            .unwrap_or(if self.scheme == Scheme::HTTPS {
                443
            } else {
                80
            });
        (
            self.scheme.to_string(),
            self.authority.host().to_ascii_lowercase(),
            port,
            self.base_path.clone(),
        )
    }

    /// An unavailable, malformed or slow probe cannot grant admission.
    pub(super) async fn accepts_job(&self, limit: u64) -> bool {
        let probe = async {
            let uri = Uri::builder()
                .scheme(self.scheme.clone())
                .authority(self.authority.clone())
                .path_and_query(format!("{}/tt-liveness", self.base_path))
                .build()?;
            let mut request = Request::get(uri).body(Full::new(Bytes::new()))?;
            for (key, value) in &self.overrides {
                request.headers_mut().insert(key, value.clone());
            }
            let response = self.client.request(request).await?;
            if response.status() != http::StatusCode::OK {
                return Ok::<bool, anyhow::Error>(false);
            }
            let body = Limited::new(response.into_body(), 64 * 1024)
                .collect()
                .await
                .map_err(anyhow::Error::from_boxed)?
                .to_bytes();
            let state: Liveness = serde_json::from_slice(&body)?;
            Ok(state.model_ready && state.queue_size <= limit)
        };
        matches!(
            tokio::time::timeout(Duration::from_secs(1), probe).await,
            Ok(Ok(true))
        )
    }

    fn request(&self, env: &RequestEnvelope) -> anyhow::Result<Request<Full<Bytes>>> {
        let uri = Uri::builder()
            .scheme(self.scheme.clone())
            .authority(self.authority.clone())
            .path_and_query(format!("{}{}", self.base_path, env.target()))
            .build()
            .context("building the upstream uri")?;
        let mut req = Request::builder()
            .method(env.method.clone())
            .uri(uri)
            .body(Full::new(env.body.clone()))
            .context("building the upstream request")?;
        let h = req.headers_mut();
        for (name, value) in &env.headers {
            if upstream_request_header_allowed(name.as_str()) {
                h.append(name.clone(), value.clone());
            }
        }
        for (name, value) in &self.overrides {
            h.insert(name.clone(), value.clone());
        }
        let id = HeaderValue::from_str(&env.id.to_string()).context("request id")?;
        if !h.contains_key("x-request-id") {
            h.insert("x-request-id", id.clone());
        }
        h.insert("x-portal-id", id);
        Ok(req)
    }
}

/// Per-call settings shared by owner lookups and generation submissions.
pub(super) struct Call<'a> {
    pub retry: &'a RetryConfig,
    pub budget: Duration,
    pub max_response_bytes: usize,
    pub metrics: &'a TopicHandles,
}

impl Pool {
    pub(super) async fn execute(
        &self,
        mut dispatch: Dispatch,
        env: &RequestEnvelope,
        call: Call<'_>,
        progress: &mut super::Progress<'_>,
    ) -> CallResult {
        let Call {
            retry,
            budget,
            max_response_bytes,
            metrics,
        } = call;
        let started = Instant::now();
        let left = || budget.saturating_sub(started.elapsed());
        let mut attempt = match progress.journal.map(|j| &j.state) {
            Some(super::State::Running(used)) => *used,
            _ => 0,
        };
        progress.attempts = attempt;
        if attempt >= retry.max_attempts {
            let mut result = CallResult::failure(
                Outcome::Internal,
                502,
                attempt,
                "prior execution ended without a recorded response",
            );
            result.exhausted = Some(("attempt_outcome_unknown", 502));
            return result;
        }
        loop {
            attempt += 1;
            let remaining = left();
            if remaining.is_zero() {
                return CallResult::failure(
                    Outcome::UpstreamTimeout,
                    504,
                    attempt - 1,
                    "the deadline passed before the inference server answered",
                );
            }
            let server = &self.servers[dispatch.index()];
            let request = match server.request(env) {
                Ok(r) => r,
                Err(e) => {
                    return CallResult::failure(Outcome::Internal, 502, attempt, format!("{e:#}"));
                }
            };

            // Persist the reservation before dispatch. A crash between these
            // two operations consumes a slot but cannot exceed the budget.
            if let Some(j) = progress.journal {
                j.save(super::State::Running(attempt)).await;
            }
            progress.attempts = attempt;
            let remaining = left();
            if remaining.is_zero() {
                return CallResult::failure(
                    Outcome::UpstreamTimeout,
                    504,
                    attempt,
                    "deadline expired while reserving attempt",
                );
            }
            let response = match tokio::time::timeout(remaining, server.client.request(request))
                .await
            {
                Err(_) => {
                    return CallResult::failure(
                        Outcome::UpstreamTimeout,
                        504,
                        attempt,
                        "the inference server did not answer in time",
                    );
                }
                Ok(Err(e)) => {
                    let connect = e.is_connect();
                    if connect && retry.on_connect_error && attempt < retry.max_attempts {
                        let delay = backoff(retry, attempt, None);
                        if delay < left() {
                            let Ok(next) =
                                tokio::time::timeout(left(), dispatch.reconnect(self, delay)).await
                            else {
                                return CallResult::failure(
                                    Outcome::UpstreamTimeout,
                                    504,
                                    attempt,
                                    "the deadline passed waiting for an available inference server",
                                );
                            };
                            dispatch = next;
                            metrics.retries_connect.inc();
                            continue;
                        }
                    }
                    let why = if connect {
                        "could not connect to the inference server"
                    } else {
                        "the connection to the inference server failed"
                    };
                    let mut result = CallResult::failure(
                        Outcome::UpstreamUnreachable,
                        502,
                        attempt,
                        format!("{why}: {}", root_cause(&e)),
                    );
                    if connect && retry.on_connect_error && attempt == retry.max_attempts {
                        result.exhausted = Some(("connect_error", 502));
                    }
                    return result;
                }
                Ok(Ok(resp)) => resp,
            };

            let status = response.status();
            let retryable = retry.on_status.contains(&status.as_u16());
            if retryable && attempt < retry.max_attempts {
                let delay = backoff(retry, attempt, retry_after(response.headers()));
                if delay < left() {
                    // The server said "not now" before doing any work.
                    drop(response);
                    metrics.retries_status.inc();
                    tokio::time::sleep(delay).await;
                    continue;
                }
            }

            let (parts, body) = response.into_parts();
            let collected =
                tokio::time::timeout(left(), Limited::new(body, max_response_bytes).collect())
                    .await;
            let mut result = match collected {
                Err(_) => CallResult::failure(
                    Outcome::UpstreamTimeout,
                    504,
                    attempt,
                    "the inference server did not finish its response in time",
                ),
                Ok(Err(e)) if e.downcast_ref::<LengthLimitError>().is_some() => {
                    CallResult::failure(
                        Outcome::ResponseTooLarge,
                        502,
                        attempt,
                        format!("the response exceeds the {max_response_bytes} byte limit"),
                    )
                }
                Ok(Err(e)) => CallResult::failure(
                    Outcome::UpstreamUnreachable,
                    502,
                    attempt,
                    format!("the connection to the inference server failed mid-response: {e}"),
                ),
                Ok(Ok(collected)) => {
                    metrics.upstream_status[class_index(status.as_u16())].inc();
                    CallResult {
                        outcome: Outcome::Ok,
                        status: status.as_u16(),
                        headers: parts
                            .headers
                            .iter()
                            .filter(|(n, _)| response_header_allowed(n.as_str()))
                            .map(|(n, v)| (n.clone(), v.clone()))
                            .collect(),
                        body: collected.to_bytes(),
                        attempts: attempt,
                        exhausted: None,
                        detail: None,
                    }
                }
            };
            if retryable && attempt == retry.max_attempts {
                result.exhausted = Some(("http_status", status.as_u16()));
            }
            return result;
        }
    }
}

fn root_cause(e: &(dyn std::error::Error + 'static)) -> String {
    let mut cause: &(dyn std::error::Error + 'static) = e;
    while let Some(next) = cause.source() {
        cause = next;
    }
    cause.to_string()
}

/// `Retry-After` in seconds (the HTTP-date form is not worth parsing here).
fn retry_after(headers: &http::HeaderMap) -> Option<Duration> {
    headers
        .get(http::header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .map(Duration::from_secs)
}

/// Exponential backoff with ±20% jitter, never longer than `max_backoff`. The
/// server's own `Retry-After` is a floor on top of that and is honoured even
/// beyond `max_backoff`: the server knows when it will be ready, and trying
/// sooner would only use up attempts. It is the caller's deadline that bounds
/// the wait, not `max_backoff`: a wait that does not fit in it is not made.
pub fn backoff(retry: &RetryConfig, attempt: u32, retry_after: Option<Duration>) -> Duration {
    let exp = retry
        .initial_backoff
        .0
        .saturating_mul(1u32 << (attempt - 1).min(20));
    let base = exp.min(retry.max_backoff.0);
    let jittered = base
        .mul_f64(0.8 + fastrand::f64() * 0.4)
        .min(retry.max_backoff.0);
    retry_after.map_or(jittered, |ra| jittered.max(ra))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::units::Dur;

    fn retry() -> RetryConfig {
        RetryConfig {
            max_attempts: 5,
            initial_backoff: Dur::millis(100),
            max_backoff: Dur::secs(2),
            on_status: vec![429, 503],
            on_connect_error: true,
        }
    }

    #[test]
    fn backoff_doubles_within_jitter_and_is_capped() {
        let r = retry();
        for (attempt, nominal_ms) in [
            (1u32, 100u64),
            (2, 200),
            (3, 400),
            (4, 800),
            (5, 1600),
            (6, 2000),
            (20, 2000),
        ] {
            for _ in 0..50 {
                let d = backoff(&r, attempt, None).as_millis() as u64;
                let lo = (nominal_ms as f64 * 0.8) as u64;
                let hi = ((nominal_ms as f64 * 1.2) as u64).min(2000);
                assert!(
                    (lo..=hi).contains(&d),
                    "attempt {attempt}: {d}ms not in {lo}..={hi}"
                );
            }
        }
    }

    #[test]
    fn retry_after_is_a_floor_even_beyond_the_cap() {
        let r = retry(); // max_backoff is 2s
        assert_eq!(
            backoff(&r, 1, Some(Duration::from_secs(1))),
            Duration::from_secs(1),
            "above the 100ms the backoff would have been"
        );
        assert_eq!(
            backoff(&r, 1, Some(Duration::from_secs(60))),
            Duration::from_secs(60),
            "the server's 60s is not shortened to max_backoff"
        );
        let short = backoff(&r, 1, Some(Duration::from_millis(1)));
        assert!(
            (Duration::from_millis(80)..=Duration::from_millis(120)).contains(&short),
            "a Retry-After below the backoff changes nothing: {short:?}"
        );
        for _ in 0..50 {
            assert!(
                backoff(&r, 20, None) <= Duration::from_secs(2),
                "without one, the cap holds"
            );
        }
    }

    #[test]
    fn retry_after_parsing() {
        let mut h = http::HeaderMap::new();
        assert_eq!(retry_after(&h), None);
        h.insert("retry-after", HeaderValue::from_static("3"));
        assert_eq!(retry_after(&h), Some(Duration::from_secs(3)));
        h.insert(
            "retry-after",
            HeaderValue::from_static("Wed, 21 Oct 2026 07:28:00 GMT"),
        );
        assert_eq!(
            retry_after(&h),
            None,
            "the date form is ignored, not an error"
        );
    }

    fn upstream(url: &str, headers: &[(&str, &str)]) -> Upstream {
        Upstream::new(&UpstreamConfig {
            url: url.into(),
            connect_timeout: Dur::secs(1),
            http2: false,
            additional_urls: vec![],
            max_idle_per_host: 4,
            idle_timeout: Dur::secs(5),
            headers: headers
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
        })
        .unwrap()
    }

    fn envelope(target_path: &str, query: Option<&str>) -> RequestEnvelope {
        RequestEnvelope {
            id: uuid::Uuid::now_v7(),
            method: http::Method::POST,
            path: target_path.into(),
            query: query.map(Into::into),
            route: None,
            deadline_ms: 0,
            reply: crate::envelope::ReplyAddress {
                topic: "c".into(),
                partition: Some(0),
                instance: "s".into(),
            },
            headers: vec![
                (
                    HeaderName::from_static("content-type"),
                    HeaderValue::from_static("application/json"),
                ),
                (
                    HeaderName::from_static("authorization"),
                    HeaderValue::from_static("Bearer caller"),
                ),
                (
                    HeaderName::from_static("connection"),
                    HeaderValue::from_static("close"),
                ),
                (
                    HeaderName::from_static("host"),
                    HeaderValue::from_static("portal.internal"),
                ),
            ],
            body: Bytes::from_static(b"{}"),
            job: None,
        }
    }

    #[tokio::test]
    async fn the_request_is_rebuilt_faithfully_for_the_upstream() {
        let up = upstream("http://media:8000/base/", &[]);
        let req = up
            .request(&envelope("/v1/images/generations", Some("a=1")))
            .unwrap();
        assert_eq!(req.method(), http::Method::POST);
        assert_eq!(
            req.uri().to_string(),
            "http://media:8000/base/v1/images/generations?a=1"
        );
        let h = req.headers();
        assert_eq!(h["content-type"], "application/json");
        assert_eq!(
            h["authorization"], "Bearer caller",
            "forwarded unless the upstream overrides it"
        );
        assert!(
            h.get("connection").is_none() && h.get("host").is_none(),
            "hop-by-hop and host are not forwarded"
        );
        assert_eq!(
            h["x-request-id"], h["x-portal-id"],
            "the portal id doubles as the request id"
        );
    }

    #[tokio::test]
    async fn the_callers_own_request_id_is_kept() {
        let mut env = envelope("/x", None);
        env.headers.push((
            HeaderName::from_static("x-request-id"),
            HeaderValue::from_static("client-7"),
        ));
        let req = upstream("http://media:8000", &[]).request(&env).unwrap();
        assert_eq!(req.headers()["x-request-id"], "client-7");
        assert_ne!(req.headers()["x-portal-id"], "client-7");
    }

    #[tokio::test]
    async fn configured_upstream_headers_replace_the_callers() {
        let up = upstream(
            "http://media:8000",
            &[("authorization", "Bearer processor-key")],
        );
        let req = up.request(&envelope("/x", None)).unwrap();
        assert_eq!(req.headers()["authorization"], "Bearer processor-key");
        assert_eq!(req.headers().get_all("authorization").iter().count(), 1);
    }

    #[test]
    fn upstream_urls_must_be_absolute() {
        let cfg = |url: &str| UpstreamConfig {
            url: url.into(),
            connect_timeout: Dur::secs(1),
            http2: false,
            additional_urls: vec![],
            max_idle_per_host: 1,
            idle_timeout: Dur::secs(1),
            headers: Default::default(),
        };
        assert!(Upstream::new(&cfg("/relative")).is_err());
        assert!(Upstream::new(&cfg("http://ok:1")).is_ok());
    }
}
