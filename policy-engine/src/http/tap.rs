// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The response body wrapper. Every response leaves through a [`Tap`], which
//!
//! * passes frames through untouched (zero-copy) unless a stage asked to see
//!   chunks, in which case it runs [`Stage::on_chunk`] / [`Stage::on_end`],
//! * enforces an idle timeout between chunks of a long stream, so a hung
//!   upstream cannot pin a connection forever,
//! * and writes the access-log line and updates metrics when the body
//!   *finishes* (or is abandoned), so the logged duration and byte count are
//!   those of the whole stream rather than of the response head.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http_body::{Body as HttpBody, Frame, SizeHint};
use tokio::sync::OwnedSemaphorePermit;
use tokio::time::Sleep;

use crate::body::BoxError;
use crate::config::OnError;
use crate::observability::access_log::{AccessLog, AccessRecord};
use crate::observability::metrics::{GaugeGuard, RouteMetrics};
use crate::plugin::{ResponseCtx, Stage};

pub struct ChunkStage {
    pub label: Arc<str>,
    pub stage: Arc<dyn Stage>,
    pub on_error: OnError,
}

/// Everything needed to close out one request's books.
///
/// Normally the response [`Tap`] finishes it when the body ends. If the request
/// is cancelled before a response exists (the client hung up while the engine
/// was buffering, calling the LLM or waiting for the upstream) the `Completion`
/// is simply dropped, and `Drop` records that as an aborted request: the long,
/// abandoned calls are exactly the ones an operator wants to see.
pub struct Completion {
    pub access: Arc<AccessLog>,
    pub record: AccessRecord,
    pub started: Instant,
    pub route_metrics: RouteMetrics,
    pub inflight: GaugeGuard,
    pub permit: Option<OwnedSemaphorePermit>,
    /// Memory charged for a buffered request body, returned when it leaves memory.
    pub buffer_permit: Option<OwnedSemaphorePermit>,
    finished: bool,
}

impl Completion {
    pub fn new(
        access: Arc<AccessLog>,
        record: AccessRecord,
        route_metrics: RouteMetrics,
        inflight: GaugeGuard,
    ) -> Self {
        Self {
            access,
            record,
            started: Instant::now(),
            route_metrics,
            inflight,
            permit: None,
            buffer_permit: None,
            finished: false,
        }
    }

    pub fn finish(mut self, bytes_out: u64, aborted: bool) {
        self.emit(bytes_out, aborted);
    }

    fn emit(&mut self, bytes_out: u64, aborted: bool) {
        if self.finished {
            return;
        }
        self.finished = true;
        let duration = self.started.elapsed();
        self.record.duration = duration;
        self.record.bytes_out = bytes_out;
        if aborted && self.record.outcome == "ok" {
            self.record.outcome = "aborted";
        }
        self.route_metrics
            .observe(self.record.status, duration.as_secs_f64());
        self.access.emit(&self.record);
    }
}

impl Drop for Completion {
    fn drop(&mut self) {
        if !self.finished {
            // Never reached a response: the client went away first. 499 is nginx's
            // "client closed request".
            if self.record.status == 0 {
                self.record.status = 499;
            }
            self.emit(0, true);
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("no data from the upstream for {0:?}")]
struct IdleTimeout(Duration);

pub struct Tap {
    inner: crate::body::Body,
    stages: Vec<ChunkStage>,
    ctx: Option<ResponseCtx>,
    idle: Option<(Pin<Box<Sleep>>, Duration)>,
    completion: Option<Completion>,
    bytes_out: u64,
    ended: bool,
    tail: VecDeque<Bytes>,
}

impl Tap {
    pub fn new(
        inner: crate::body::Body,
        stages: Vec<ChunkStage>,
        ctx: Option<ResponseCtx>,
        idle: Option<Duration>,
        completion: Completion,
    ) -> Self {
        let mut tap = Self {
            idle: idle.map(|d| (Box::pin(tokio::time::sleep(d)), d)),
            stages,
            ctx,
            inner,
            completion: Some(completion),
            bytes_out: 0,
            ended: false,
            tail: VecDeque::new(),
        };
        // An empty body is never polled by hyper; close the books now.
        if tap.stages.is_empty() && tap.inner.is_end_stream() {
            tap.ended = true;
            tap.idle = None;
            tap.finish(false);
        }
        tap
    }

    fn finish(&mut self, aborted: bool) {
        if let Some(c) = self.completion.take() {
            c.finish(self.bytes_out, aborted);
        }
    }

    fn fail(&mut self, error: &dyn std::fmt::Display) {
        if let Some(c) = &mut self.completion {
            c.record.error = Some(error.to_string());
            c.record.outcome = "error";
        }
        self.ended = true;
        self.finish(true);
    }

    /// Run a chunk through the stages in order, starting at `from`.
    fn run_stages(&mut self, mut data: Bytes, from: usize) -> Result<Bytes, BoxError> {
        let Some(ctx) = self.ctx.as_mut() else {
            return Ok(data);
        };
        for cs in &self.stages[from..] {
            match cs.stage.on_chunk(ctx, data.clone()) {
                Ok(next) => data = next,
                Err(e) => match cs.on_error {
                    OnError::Continue => {
                        tracing::debug!(stage = %cs.label, error = %e, "chunk stage failed; passing chunk through")
                    }
                    OnError::Reject => return Err(Box::new(e)),
                },
            }
        }
        Ok(data)
    }

    fn end_stages(&mut self) -> Result<(), BoxError> {
        for i in 0..self.stages.len() {
            let ended = {
                let Some(ctx) = self.ctx.as_mut() else {
                    return Ok(());
                };
                self.stages[i].stage.on_end(ctx)
            };
            match ended {
                Ok(Some(tail)) => {
                    let tail = self.run_stages(tail, i + 1)?;
                    if !tail.is_empty() {
                        self.tail.push_back(tail);
                    }
                }
                Ok(None) => {}
                Err(e) => match self.stages[i].on_error {
                    OnError::Continue => {
                        tracing::debug!(stage = %self.stages[i].label, error = %e, "on_end failed; ignoring")
                    }
                    OnError::Reject => return Err(Box::new(e)),
                },
            }
        }
        Ok(())
    }
}

impl HttpBody for Tap {
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, BoxError>>> {
        let this = self.get_mut();
        loop {
            if let Some(tail) = this.tail.pop_front() {
                this.bytes_out += tail.len() as u64;
                return Poll::Ready(Some(Ok(Frame::data(tail))));
            }
            if this.ended {
                this.finish(false);
                return Poll::Ready(None);
            }
            match Pin::new(&mut this.inner).poll_frame(cx) {
                Poll::Pending => {
                    if let Some((sleep, dur)) = &mut this.idle
                        && sleep.as_mut().poll(cx).is_ready()
                    {
                        let err = IdleTimeout(*dur);
                        this.fail(&err);
                        return Poll::Ready(Some(Err(Box::new(err))));
                    }
                    return Poll::Pending;
                }
                Poll::Ready(None) => {
                    if let Err(e) = this.end_stages() {
                        this.fail(&e);
                        return Poll::Ready(Some(Err(e)));
                    }
                    this.ended = true;
                }
                Poll::Ready(Some(Err(e))) => {
                    this.fail(&e);
                    return Poll::Ready(Some(Err(e)));
                }
                Poll::Ready(Some(Ok(frame))) => {
                    if let Some((sleep, dur)) = &mut this.idle {
                        sleep.as_mut().reset(tokio::time::Instant::now() + *dur);
                    }
                    let frame = match frame.into_data() {
                        Ok(data) => {
                            let data = match this.run_stages(data, 0) {
                                Ok(d) => d,
                                Err(e) => {
                                    this.fail(&e);
                                    return Poll::Ready(Some(Err(e)));
                                }
                            };
                            if data.is_empty() && !this.stages.is_empty() {
                                continue;
                            }
                            this.bytes_out += data.len() as u64;
                            Frame::data(data)
                        }
                        Err(other) => other,
                    };
                    return Poll::Ready(Some(Ok(frame)));
                }
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        (self.ended && self.tail.is_empty())
            || (self.stages.is_empty() && self.inner.is_end_stream())
    }

    fn size_hint(&self) -> SizeHint {
        if self.stages.is_empty() {
            self.inner.size_hint()
        } else {
            SizeHint::default()
        }
    }
}

impl Drop for Tap {
    fn drop(&mut self) {
        if self.completion.is_some() {
            // hyper stops polling once the body reports its end, so "dropped
            // after the inner body ended" is a clean finish, not an abort.
            let complete = self.ended || (self.stages.is_empty() && self.inner.is_end_stream());
            self.finish(!complete);
        }
    }
}
