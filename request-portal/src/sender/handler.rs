// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! One request through the sender.
//!
//! A request no queue route takes may be a call about a job that exists: see
//! [`jobs`](super::jobs).
//!
//! admit → normalize the path → pick the route → read the body (bounded) →
//! build the envelope → register → produce → wait → replay the completion.
//!
//! Everything from reading the body on shares one deadline, the route's
//! timeout, counted from when the request arrived.
//!
//! Anything that goes wrong *here* (no route, a body too big, the brokers
//! down, no completion in time) is answered by the sender in the portal's error
//! envelope; anything the inference server said, whatever the status, is
//! replayed exactly.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use bytes::{Bytes, BytesMut};
use http::{HeaderValue, Request, Response, StatusCode, header};
use http_body_util::BodyExt;
use hyper::body::Incoming;
use uuid::Uuid;

use super::Sender;
use super::budget::{BufferBudget, Reservation};
use super::pending::Wait;
use crate::bus::{OutRecord, SendError};
use crate::envelope::{Completion, Outcome, RequestEnvelope};
use crate::error::{ApiError, Body};
use crate::http::headers::{request_for_envelope, response_header_allowed};
use crate::http::path::normalize;
use crate::http::server::Handler;
use crate::lifecycle::now_ms;
use crate::observability::metrics::{GaugeGuard, Rejection, class_index};

/// A request the sender answers itself, and why.
pub(super) struct Rejected {
    reason: Rejection,
    error: ApiError,
}

pub(super) fn reject(reason: Rejection, error: ApiError) -> Rejected {
    Rejected { reason, error }
}

impl Handler for Arc<Sender> {
    async fn handle(&self, req: Request<Incoming>, _peer: SocketAddr) -> Response<Body> {
        self.serve(req).await
    }
}

impl Sender {
    pub async fn serve(&self, req: Request<Incoming>) -> Response<Body> {
        let started = Instant::now();
        let id = Uuid::now_v7();
        let mut route_index = None;
        let response = match self.process(req, id, started, &mut route_index).await {
            Ok(resp) => resp,
            Err(r) => {
                self.metrics.rejected(r.reason);
                r.error.to_response(&id.to_string())
            }
        };
        if let Some(i) = route_index {
            let h = &self.metrics.routes[i];
            h.requests[class_index(response.status().as_u16())].inc();
            h.duration.observe(started.elapsed().as_secs_f64());
        }
        response
    }

    async fn process(
        &self,
        req: Request<Incoming>,
        id: Uuid,
        started: Instant,
        route_index: &mut Option<usize>,
    ) -> Result<Response<Body>, Rejected> {
        if self.draining.load(Ordering::Relaxed) {
            return Err(reject(
                Rejection::Shutdown,
                ApiError::unavailable("shutting_down", "the sender is shutting down"),
            ));
        }
        let received_ms = now_ms();
        let _inflight = GaugeGuard::new(&self.metrics.inflight);
        if self.opts.max_inflight > 0 && self.metrics.inflight.get() > self.opts.max_inflight as i64
        {
            return Err(reject(
                Rejection::Overloaded,
                ApiError::unavailable(
                    "overloaded",
                    format!("{} requests are already waiting", self.opts.max_inflight),
                ),
            ));
        }

        let (parts, body) = req.into_parts();
        let path = normalize(parts.uri.path()).map_err(|e| {
            reject(
                Rejection::BadPath,
                ApiError::bad_request("invalid_path", format!("invalid request path: {e}")),
            )
        })?;
        // A queue route wins: a submit may have the shape of a job path.
        let Some(route) = self.routes.find(&parts.method, &path, &parts.headers) else {
            if let Some(jobs) = &self.jobs
                && let Some(hit) = jobs.table.find(&path)
            {
                *route_index = Some(self.routes.routes().len() + hit.route().index);
                return self
                    .job_call(jobs, hit, &parts, body, &path, id, started, received_ms)
                    .await;
            }
            return Err(reject(
                Rejection::NoRoute,
                ApiError::not_found(format!(
                    "the request portal has no route for {} {path}",
                    parts.method
                )),
            ));
        };
        *route_index = Some(route.index);
        let timeout = route.timeout.unwrap_or(self.opts.request_timeout);
        // One clock for the whole request: receiving the body, queueing it and
        // waiting for the result all draw on the route's timeout, so the caller
        // is never held (nor the body's memory) for longer than that.
        let remaining = || timeout.saturating_sub(started.elapsed());

        // The topic's message limit is the real ceiling for this route.
        let limit = self.opts.max_body_bytes.min(route.body_limit);
        let (body, buffered) = self
            .read_body(&parts.headers, body, limit, &route.topic, remaining())
            .await?;

        let envelope = RequestEnvelope {
            id,
            method: parts.method,
            path: path.into_owned(),
            query: parts.uri.query().map(str::to_string),
            route: Some(route.name.to_string()),
            deadline_ms: received_ms + timeout.as_millis() as i64,
            reply: self.reply.clone(),
            headers: request_for_envelope(&parts.headers, &self.opts.drop_headers),
            body,
            job: None,
        };
        let record = envelope.into_record(route.topic.clone(), now_ms());

        // Registered before it is produced: the completion cannot beat us here.
        let registration = self.pending.register(id);
        let sent = self.produce(record, id, &route.topic, remaining()).await;
        // The brokers have the body now, or the request failed: the memory it
        // took is free again, however long the wait for the completion lasts.
        drop(buffered);
        sent?;

        match registration.wait(remaining()).await {
            Wait::Done(completion) => self.finish(*completion, id, started, route.index),
            Wait::TimedOut => {
                tracing::debug!(%id, route = %route.name, "no completion in time");
                Err(reject(
                    Rejection::Timeout,
                    ApiError::new(
                        StatusCode::GATEWAY_TIMEOUT,
                        "timeout",
                        format!(
                            "no result within {}s; the request was abandoned",
                            timeout.as_secs()
                        ),
                    ),
                ))
            }
            Wait::Closed => Err(reject(
                Rejection::Shutdown,
                ApiError::unavailable("shutting_down", "the sender is shutting down"),
            )),
        }
    }

    /// Hand a record to the brokers and wait, at most `left`, for them to take it.
    pub(super) async fn produce(
        &self,
        record: OutRecord,
        id: Uuid,
        topic: &str,
        left: Duration,
    ) -> Result<(), Rejected> {
        let produce_started = Instant::now();
        let sent = tokio::time::timeout(left, self.producer.send(record)).await;
        let queue_unavailable = || {
            reject(
                Rejection::QueueUnavailable,
                ApiError::unavailable("queue_unavailable", "the request queue is unavailable"),
            )
        };
        let Ok(sent) = sent else {
            // The record may still reach the topic once the brokers are back;
            // its deadline has passed by then, so the processors skip it.
            tracing::debug!(%id, topic, "the brokers did not acknowledge the request within its timeout");
            return Err(queue_unavailable());
        };
        sent.map_err(|e| match e {
            SendError::QueueFull => reject(
                Rejection::QueueFull,
                ApiError::unavailable("queue_full", "the request queue is full; retry shortly"),
            ),
            SendError::TooLarge => reject(
                Rejection::TooLarge,
                ApiError::too_large("the request is too large for its queue"),
            ),
            SendError::Failed(why) => {
                tracing::warn!(%id, error = %why, topic, "could not queue the request");
                queue_unavailable()
            }
        })?;
        self.metrics
            .produce
            .observe(produce_started.elapsed().as_secs_f64());
        Ok(())
    }

    /// The body, whole: it becomes one record. Returns it with the budget
    /// reservation that covers it, to be dropped once the brokers have it.
    ///
    /// It has `body_read_timeout` to arrive, or `left` (what is left of the
    /// route's timeout) if that is shorter.
    ///
    /// Memory is bounded twice. By `max`: past it, what was buffered is dropped.
    /// And by the sender's byte budget, charged as bytes arrive: a body that
    /// would not fit is dropped the same way. A body that is turned away for
    /// either reason is then *discarded as it arrives* (up to a few times the
    /// limit) before the 413 or the 503 goes out, because a client still
    /// writing its upload when the server answers and closes sees a broken pipe
    /// instead of the answer. Beyond that allowance the answer goes out at once
    /// and the connection is closed.
    pub(super) async fn read_body(
        &self,
        headers: &http::HeaderMap,
        body: Incoming,
        max: usize,
        topic: &str,
        left: Duration,
    ) -> Result<(Bytes, Reservation<'_>), Rejected> {
        let too_large = || {
            reject(
                Rejection::TooLarge,
                ApiError::too_large(format!(
                    "the request body exceeds {max} bytes, the most the {topic} queue carries"
                )),
            )
        };
        let drain_cap = max.saturating_mul(4).clamp(1 << 20, 256 << 20);
        let declared = headers
            .get(header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<usize>().ok());
        // A body that cannot fit in what is free right now is not buffered at
        // all: it is discarded as it arrives, like an oversized one. Nothing is
        // charged on the client's say-so; the budget is charged as bytes arrive.
        let shed = matches!(declared, Some(d) if d <= max && d > self.budget.free());
        // Declared too large: nothing worth buffering, only (maybe) draining.
        let keep = match declared {
            Some(d) if d > max => {
                if d > drain_cap {
                    return Err(too_large());
                }
                0
            }
            _ if shed => 0,
            _ => max,
        };
        match tokio::time::timeout(
            self.opts.body_read_timeout.min(left),
            read_limited(body, keep, drain_cap, &self.budget, shed),
        )
        .await
        {
            Err(_) => Err(reject(
                Rejection::BodyTimeout,
                ApiError::new(
                    StatusCode::REQUEST_TIMEOUT,
                    "body_timeout",
                    "the request body did not arrive in time",
                ),
            )),
            Ok(Ok(read)) => Ok(read),
            Ok(Err(BodyError::TooLarge)) => Err(too_large()),
            Ok(Err(BodyError::OutOfBudget)) => Err(reject(
                Rejection::BufferBudget,
                ApiError::unavailable(
                    "overloaded",
                    "the sender is holding as many request bytes as it may right now; retry shortly",
                ),
            )),
            Ok(Err(BodyError::Aborted)) => Err(reject(
                Rejection::BodyTimeout,
                ApiError::bad_request("bad_body", "the request body could not be read"),
            )),
        }
    }

    /// Account for a completion and turn it into the caller's response.
    fn finish(
        &self,
        c: Completion,
        id: Uuid,
        started: Instant,
        route_index: usize,
    ) -> Result<Response<Body>, Rejected> {
        let total = started.elapsed();
        let handles = &self.metrics.routes[route_index];
        if let Some(ms) = c.queue_ms {
            handles.queue.observe(ms as f64 / 1000.0);
        }
        if let Some(ms) = c.exec_ms {
            handles.exec.observe(ms as f64 / 1000.0);
            // What the portal added: everything except the inference server's time.
            handles
                .overhead
                .observe((total.as_secs_f64() - ms as f64 / 1000.0).max(0.0));
        }
        tracing::debug!(
            %id,
            route = route_index,
            status = c.status,
            outcome = c.outcome.as_str(),
            total_ms = total.as_millis() as u64,
            queue_ms = c.queue_ms,
            exec_ms = c.exec_ms,
            attempts = c.attempts,
            processor = %c.processor,
            "request completed"
        );

        if let Some(reason) = Rejection::from_outcome(c.outcome) {
            return Err(reject(reason, Self::upstream_failure(&c)));
        }
        Ok(self.replay(c, id))
    }

    /// The error for a completion whose outcome is not `ok`.
    pub(super) fn upstream_failure(c: &Completion) -> ApiError {
        let detail = c
            .detail
            .clone()
            .unwrap_or_else(|| "the inference server could not run the request".into());
        let (status, code) = match c.outcome {
            Outcome::UpstreamTimeout => (StatusCode::GATEWAY_TIMEOUT, "upstream_timeout"),
            Outcome::UpstreamUnreachable => (StatusCode::BAD_GATEWAY, "upstream_unreachable"),
            Outcome::ResponseTooLarge => (StatusCode::BAD_GATEWAY, "response_too_large"),
            Outcome::Internal | Outcome::Ok => (StatusCode::BAD_GATEWAY, "internal_error"),
        };
        ApiError::new(status, code, detail)
    }

    /// The inference server's answer, as if it had come straight from it.
    pub(super) fn replay(&self, c: Completion, id: Uuid) -> Response<Body> {
        let status = StatusCode::from_u16(c.status).unwrap_or(StatusCode::BAD_GATEWAY);
        let mut resp = Response::new(Body::new(c.body));
        *resp.status_mut() = status;
        let headers = resp.headers_mut();
        for (name, value) in c.headers {
            if response_header_allowed(name.as_str()) {
                headers.append(name, value);
            }
        }
        if self.opts.expose_headers {
            if let Ok(v) = HeaderValue::from_str(&id.to_string()) {
                headers.insert("x-portal-id", v);
            }
            if let Some(ms) = c.queue_ms {
                headers.insert("x-portal-queue-ms", HeaderValue::from(ms));
            }
            if let Some(ms) = c.exec_ms {
                headers.insert("x-portal-exec-ms", HeaderValue::from(ms));
            }
        }
        resp
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BodyError {
    /// More than `keep` bytes arrived (or were declared).
    TooLarge,
    /// The sender's byte budget could not cover what arrived.
    OutOfBudget,
    /// The client went away or sent something that is not a body.
    Aborted,
}

/// Read a body into one buffer of at most `keep` bytes, charging `budget` for
/// the bytes held.
///
/// Past `keep`, or when the budget cannot cover what has arrived, what was
/// buffered is dropped (and its charge returned) and the rest of the body is
/// discarded as it arrives, up to `drain_cap` bytes in all, before reporting
/// why: [`BodyError::TooLarge`] or [`BodyError::OutOfBudget`]. `shed` starts in
/// that second state, for a body already judged too big for what the budget has
/// left. Memory use never exceeds `keep`, and nothing is charged for bytes that
/// are not held.
async fn read_limited<'b, B>(
    mut body: B,
    keep: usize,
    drain_cap: usize,
    budget: &'b BufferBudget,
    shed: bool,
) -> Result<(Bytes, Reservation<'b>), BodyError>
where
    B: hyper::body::Body<Data = Bytes> + Unpin,
{
    let mut chunks: Vec<Bytes> = Vec::new();
    let mut total = 0usize;
    let mut held = budget.reservation();
    let mut discarding = shed.then_some(BodyError::OutOfBudget);
    while let Some(frame) = body.frame().await {
        let Ok(data) = frame.map_err(|_| BodyError::Aborted)?.into_data() else {
            continue; // trailers
        };
        total += data.len();
        if total > drain_cap {
            return Err(discarding.unwrap_or(BodyError::TooLarge));
        }
        if discarding.is_some() {
            continue;
        }
        if total > keep {
            discarding = Some(BodyError::TooLarge);
        } else if !held.grow_to(total) {
            discarding = Some(BodyError::OutOfBudget);
        } else {
            chunks.push(data);
            continue;
        }
        chunks = Vec::new();
        held.release();
    }
    if let Some(why) = discarding {
        return Err(why);
    }
    let bytes = match chunks.len() {
        0 => Bytes::new(),
        1 => chunks.pop().expect("one chunk"),
        _ => {
            let mut whole = BytesMut::with_capacity(total);
            for c in &chunks {
                whole.extend_from_slice(c);
            }
            whole.freeze()
        }
    };
    Ok((bytes, held))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use futures_util::StreamExt;
    use http_body::Frame;
    use http_body_util::StreamBody;
    use prometheus::IntGauge;

    use super::*;

    /// A body of `chunks` frames of `size` bytes each, counting how many were pulled.
    fn body(
        chunks: usize,
        size: usize,
        pulled: Arc<AtomicUsize>,
    ) -> StreamBody<impl futures_util::Stream<Item = Result<Frame<Bytes>, std::io::Error>> + Unpin>
    {
        StreamBody::new(futures_util::stream::iter(0..chunks).map(move |i| {
            pulled.fetch_add(1, Ordering::SeqCst);
            Ok(Frame::data(Bytes::from(vec![(i % 251) as u8; size])))
        }))
    }

    fn counter() -> Arc<AtomicUsize> {
        Arc::new(AtomicUsize::new(0))
    }

    fn budget(capacity: usize) -> BufferBudget {
        BufferBudget::new(capacity, IntGauge::new("test_buffered", "test").unwrap())
    }

    /// A read that the budget does not constrain: just the bytes.
    async fn read<B>(body: B, keep: usize, drain_cap: usize) -> Result<Bytes, BodyError>
    where
        B: hyper::body::Body<Data = Bytes> + Unpin,
    {
        let unlimited = budget(usize::MAX);
        read_limited(body, keep, drain_cap, &unlimited, false)
            .await
            .map(|(bytes, _)| bytes)
    }

    #[tokio::test]
    async fn a_body_within_the_limit_is_reassembled_exactly() {
        let got = read(body(5, 100, counter()), 500, 4096).await.ok().unwrap();
        let want: Vec<u8> = (0..5).flat_map(|i| vec![i as u8; 100]).collect();
        assert_eq!(
            got.as_ref(),
            want.as_slice(),
            "exactly at the limit is fine"
        );
        assert!(
            read(body(0, 0, counter()), 10, 100)
                .await
                .ok()
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn a_body_over_the_limit_is_discarded_to_the_end_when_it_is_within_the_allowance() {
        let pulled = counter();
        let r = read(body(10, 100, pulled.clone()), 300, 4096).await;
        assert_eq!(r.err(), Some(BodyError::TooLarge));
        assert_eq!(
            pulled.load(Ordering::SeqCst),
            10,
            "all of it was read, so the client can finish its upload and hear the answer"
        );
    }

    #[tokio::test]
    async fn a_body_far_over_the_limit_is_cut_off_at_the_allowance() {
        let pulled = counter();
        let r = read(body(1000, 100, pulled.clone()), 300, 1000).await;
        assert_eq!(r.err(), Some(BodyError::TooLarge));
        let n = pulled.load(Ordering::SeqCst);
        assert!(
            (10..=12).contains(&n),
            "stopped reading after about 1000 bytes, not all 100000: {n} chunks"
        );
    }

    #[tokio::test]
    async fn a_broken_body_is_reported_as_aborted_and_gives_its_charge_back() {
        let broken = StreamBody::new(futures_util::stream::iter(vec![
            Ok(Frame::data(Bytes::from_static(b"abc"))),
            Err(std::io::Error::other("connection reset")),
        ]));
        let b = budget(100);
        let r = read_limited(broken, 100, 100, &b, false).await;
        assert_eq!(r.err(), Some(BodyError::Aborted));
        assert_eq!(b.used(), 0, "the 3 bytes it had charged came back");
    }

    #[tokio::test]
    async fn the_budget_is_charged_for_the_bytes_held_and_returned_with_the_reservation() {
        let b = budget(1000);
        let (bytes, held) = read_limited(body(5, 100, counter()), 1000, 4096, &b, false)
            .await
            .ok()
            .unwrap();
        assert_eq!((bytes.len(), held.held(), b.used()), (500, 500, 500));
        drop(held);
        assert_eq!(b.used(), 0);
    }

    #[tokio::test]
    async fn a_body_that_outgrows_the_budget_is_discarded_to_the_end_and_holds_nothing() {
        let b = budget(250);
        let pulled = counter();
        let r = read_limited(body(10, 100, pulled.clone()), 1000, 4096, &b, false).await;
        assert_eq!(r.err(), Some(BodyError::OutOfBudget));
        assert_eq!(
            pulled.load(Ordering::SeqCst),
            10,
            "read to the end, so the client can hear the 503"
        );
        assert_eq!(b.used(), 0, "what it charged on the way was given back");
    }

    #[tokio::test]
    async fn a_shed_body_is_discarded_without_being_charged() {
        let b = budget(10_000);
        let pulled = counter();
        let r = read_limited(body(5, 100, pulled.clone()), 0, 4096, &b, true).await;
        assert_eq!(r.err(), Some(BodyError::OutOfBudget));
        assert_eq!((pulled.load(Ordering::SeqCst), b.used()), (5, 0));
    }

    #[tokio::test]
    async fn bytes_over_the_size_limit_are_not_charged() {
        let b = budget(10_000);
        let r = read_limited(body(5, 100, counter()), 300, 4096, &b, false).await;
        assert_eq!(r.err(), Some(BodyError::TooLarge));
        assert_eq!(b.used(), 0);
    }

    #[tokio::test]
    async fn bodies_share_one_budget() {
        let b = budget(1000);
        let (_, first) = read_limited(body(6, 100, counter()), 1000, 4096, &b, false)
            .await
            .ok()
            .unwrap();
        let second = read_limited(body(5, 100, counter()), 1000, 4096, &b, false).await;
        assert_eq!(
            second.err(),
            Some(BodyError::OutOfBudget),
            "600 are held, 500 more do not fit"
        );
        drop(first);
        let third = read_limited(body(5, 100, counter()), 1000, 4096, &b, false).await;
        assert!(third.is_ok(), "it fits once the first is gone");
    }
}
