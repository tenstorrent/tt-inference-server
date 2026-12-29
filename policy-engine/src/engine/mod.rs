// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The engine: one request in, one response out, with the configured policies
//! applied in between.
//!
//! ```text
//!  request ─► admit ─► normalize path ─► match policies ─► (buffer body if needed)
//!          ─► request stages (priority order) ─► terminal: proxy │ handler
//!          ─► response stages (reverse order) ─► Tap ─► response
//!                                                 └► access log + metrics on completion
//! ```
//!
//! Policies compose like middleware layers: every policy whose `match`
//! accepts the request applies; request stages run lowest `priority` first,
//! response stages run in the reverse order, so a universal low-priority
//! logging/headers policy wraps everything else. The first applicable policy
//! with a `route` decides where the request goes.

pub mod matcher;
pub mod snapshot;

use std::borrow::Cow;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use bytes::Bytes;
use http::header::{CONTENT_LENGTH, HOST};
use http::{Extensions, HeaderValue, Request, Response, StatusCode, Uri};
use serde_json::Value;

use self::matcher::Tri;
use self::snapshot::{BuildOptions, Policy, ProxyTarget, Snapshot, Terminal};
use crate::body::{Body, BoxError, boxed};
use crate::config::{ConfigError, Loaded, OnError, load_path};
use crate::error::ApiError;
use crate::http::body_read::{ReadError, read_limited};
use crate::http::client::ClientCache;
use crate::http::headers::{
    request_id, set_forwarded, strip_fixed_hop_by_hop, strip_hop_by_hop, strip_internal_inbound,
};
use crate::http::path;
use crate::http::tap::{ChunkStage, Completion, Tap};
use crate::observability::access_log::{AccessLog, AccessRecord, StageLog};
use crate::observability::metrics::{GaugeGuard, Metrics, StageOutcome, UpstreamError};
use crate::plugin::{
    Action, BodyNeed, LogValue, Registry, RequestCtx, RequestInfo, RequestView, ResponseBodyMode,
    ResponseCtx,
};

/// Bodies at or below this size get no idle timer: they are in flight already.
const IDLE_TIMER_MIN_BODY: u64 = 64 * 1024;

pub struct Engine {
    snapshot: ArcSwap<Snapshot>,
    registry: Registry,
    metrics: Metrics,
    inflight: prometheus::IntGauge,
    clients: ClientCache,
    access: Arc<AccessLog>,
    config_path: Option<PathBuf>,
    generation: AtomicU64,
    /// Settings that only take effect at startup, as loaded; a reload reports
    /// which of them its new file disagrees with.
    startup_fixed: Value,
    reload_lock: tokio::sync::Mutex<()>,
    opts: BuildOptions,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ReloadSummary {
    pub generation: u64,
    pub policies: usize,
    pub files: Vec<String>,
    /// Settings the new file changes that only take effect after a restart
    /// (listen addresses, thread counts, listener timeouts, logging). The rest
    /// of the file is already live.
    pub restart_required: Vec<String>,
}

/// A response on its way out, plus what the [`Tap`] needs to finish it.
struct Reply {
    response: Response<Body>,
    chunk_stages: Vec<ChunkStage>,
    rctx: Option<ResponseCtx>,
    idle: Option<Duration>,
}

impl Reply {
    fn plain(response: Response<Body>) -> Self {
        Self {
            response,
            chunk_stages: Vec::new(),
            rctx: None,
            idle: None,
        }
    }
}

/// How a request ended up being answered by something other than the
/// terminal: a stage denied it, answered it, or failed closed.
struct EarlyExit {
    response: Response<Body>,
    outcome: &'static str,
    error: Option<String>,
}

impl Engine {
    pub fn new(
        loaded: Loaded,
        config_path: Option<PathBuf>,
        registry: Registry,
        access: AccessLog,
        opts: BuildOptions,
    ) -> Result<Arc<Engine>, ConfigError> {
        let metrics = Metrics::new();
        let clients = ClientCache::default();
        let snapshot = Snapshot::build(&loaded, &registry, &metrics, &clients, 1, &opts)?;
        metrics.set_generation(1);
        let startup_fixed = fixed_settings(&loaded.config);
        Ok(Arc::new(Engine {
            snapshot: ArcSwap::from_pointee(snapshot),
            registry,
            inflight: metrics.inflight(),
            metrics,
            clients,
            access: Arc::new(access),
            config_path,
            generation: AtomicU64::new(1),
            startup_fixed,
            reload_lock: tokio::sync::Mutex::new(()),
            opts,
        }))
    }

    pub fn from_path(
        path: &Path,
        registry: Registry,
        access: AccessLog,
        opts: BuildOptions,
    ) -> Result<Arc<Engine>, ConfigError> {
        let loaded = load_path(path)?;
        Self::new(loaded, Some(path.to_path_buf()), registry, access, opts)
    }

    pub fn metrics(&self) -> &Metrics {
        &self.metrics
    }

    pub fn snapshot(&self) -> Arc<Snapshot> {
        self.snapshot.load_full()
    }

    pub fn describe(&self) -> Value {
        self.snapshot.load().describe()
    }

    /// Re-read the config files and swap in the new policies atomically. On any
    /// error the running configuration is left untouched.
    pub async fn reload(&self) -> Result<ReloadSummary, ConfigError> {
        let _guard = self.reload_lock.lock().await;
        let result = self.reload_inner().await;
        self.metrics.reload(result.is_ok());
        result
    }

    async fn reload_inner(&self) -> Result<ReloadSummary, ConfigError> {
        let Some(path) = self.config_path.clone() else {
            return Err(ConfigError::Invalid(vec![
                "the engine was not started from a config file".into(),
            ]));
        };
        let loaded = tokio::task::spawn_blocking(move || load_path(&path))
            .await
            .map_err(|e| ConfigError::Invalid(vec![format!("reload task failed: {e}")]))??;
        let generation = self.generation.load(Ordering::Acquire) + 1;
        let snapshot = Snapshot::build(
            &loaded,
            &self.registry,
            &self.metrics,
            &self.clients,
            generation,
            &self.opts,
        )?;
        let summary = ReloadSummary {
            generation,
            policies: snapshot.policies.len(),
            files: snapshot
                .files
                .iter()
                .map(|f| f.display().to_string())
                .collect(),
            restart_required: changed_fixed_settings(
                &self.startup_fixed,
                &fixed_settings(&loaded.config),
            ),
        };
        if !summary.restart_required.is_empty() {
            tracing::warn!(
                settings = %summary.restart_required.join(", "),
                "reload applied, but these settings only change on restart"
            );
        }
        self.generation.store(generation, Ordering::Release);
        self.metrics.set_generation(generation);
        self.snapshot.store(Arc::new(snapshot));
        Ok(summary)
    }

    pub async fn handle<B>(self: &Arc<Self>, req: Request<B>, peer: SocketAddr) -> Response<Body>
    where
        B: http_body::Body<Data = Bytes> + Send + 'static,
        B::Error: Into<BoxError>,
    {
        let started = Instant::now();
        let (parts, body) = req.into_parts();
        let id = request_id(&parts.headers);
        let snap = self.snapshot.load_full();

        let logging = self.access.enabled();
        let bytes_in = parts
            .headers
            .get(CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse().ok());
        let mut completion = Completion::new(
            self.access.clone(),
            AccessRecord {
                id: id.clone(),
                method: if logging {
                    parts.method.as_str().to_string()
                } else {
                    String::new()
                },
                path: if logging {
                    parts.uri.path().chars().take(512).collect()
                } else {
                    String::new()
                },
                peer,
                status: 0,
                duration: Duration::ZERO,
                bytes_in,
                bytes_out: 0,
                route: "none".into(),
                policies: Vec::new(),
                stages: Vec::new(),
                upstream_ttfb: None,
                overhead: None,
                outcome: "ok",
                error: None,
                fields: Vec::new(),
            },
            snap.no_route_metrics.clone(),
            GaugeGuard::new(&self.inflight),
        );
        completion.started = started;

        if let Some(sem) = &snap.inflight {
            match sem.clone().try_acquire_owned() {
                Ok(p) => completion.permit = Some(p),
                Err(_) => {
                    self.metrics.shed().inc();
                    completion.record.outcome = "error";
                    completion.record.error = Some("concurrency limit reached".into());
                    let resp = ApiError::unavailable("the server is at its concurrency limit")
                        .to_response(&id);
                    return seal(Reply::plain(resp), completion);
                }
            }
        }

        let reply = self
            .process(&snap, parts, boxed(body), peer, id, &mut completion)
            .await;
        seal(reply, completion)
    }

    async fn process(
        &self,
        snap: &Snapshot,
        parts: http::request::Parts,
        body: Body,
        peer: SocketAddr,
        id: Arc<str>,
        completion: &mut Completion,
    ) -> Reply {
        // Admission: a request whose path we cannot canonicalize is refused
        // before any policy sees it.
        let uri = match canonical_uri(&parts.uri, snap.limits.normalize_paths) {
            Ok(u) => u,
            Err(e) => return refuse(completion, &id, e, "denied"),
        };
        let mut headers = parts.headers;
        strip_internal_inbound(&mut headers);
        // Honour the client's `Connection:` list now, before stages add headers
        // of their own; forwarding later removes only the fixed list.
        strip_hop_by_hop(&mut headers);
        if !headers.contains_key(HOST)
            && let Some(auth) = parts.uri.authority()
            && let Ok(v) = HeaderValue::from_str(auth.as_str())
        {
            headers.insert(HOST, v);
        }
        let mut ctx = RequestCtx::new(
            id.clone(),
            parts.method,
            uri,
            parts.version,
            headers,
            peer,
            body,
        );

        // Which policies might apply, judging by headers alone?
        let candidates: Vec<(&Arc<Policy>, Tri)> = {
            let view = RequestView {
                method: &ctx.method,
                path: ctx.uri.path(),
                query: ctx.uri.query(),
                headers: &ctx.headers,
                peer,
                body: None,
            };
            snap.policies
                .iter()
                .filter_map(|p| match p.matcher.eval(&view) {
                    Tri::No => None,
                    t => Some((p, t)),
                })
                .collect()
        };

        // Leading policies that already matched on headers alone and whose
        // request stages do not need the body (e.g. `bearer_auth` at
        // priority 0) run before any later policy's `match` body predicate
        // buffers the request body. Unauthenticated or blocked requests are
        // therefore rejected before a single byte of the body is read, even
        // on routes with `json:` match predicates.
        let mut stage_logs: Vec<StageLog> = Vec::new();
        let mut applicable: Vec<&Arc<Policy>> = Vec::with_capacity(candidates.len());
        let mut early: Option<EarlyExit> = None;
        let mut terminal: Option<&Arc<Terminal>> = None;

        let needs_body_match = candidates.iter().any(|(_, tri)| *tri == Tri::NeedsBody);
        let pre_body_len = if needs_body_match {
            candidates
                .iter()
                .take_while(|(p, tri)| {
                    *tri == Tri::Yes
                        && p.request
                            .iter()
                            .all(|s| matches!(s.stage.request_body(&ctx), BodyNeed::None))
                })
                .count()
        } else {
            0
        };

        if pre_body_len > 0 {
            for (policy, _) in &candidates[..pre_body_len] {
                applicable.push(policy);
            }
            early = self
                .run_request_stages(snap, &applicable, &mut ctx, &mut stage_logs, completion)
                .await;
            if early.is_some() {
                terminal = candidates
                    .iter()
                    .filter(|(_, tri)| *tri == Tri::Yes)
                    .find_map(|(p, _)| p.terminal.as_ref())
                    .or(snap.default_terminal.as_ref());
            }
        }

        if early.is_none() {
            // Body predicates in `match` cannot be decided without the body, so it is
            // read now. Anything else waits: a stage (or handler) that needs the body
            // asks for it just before it runs, so header-only checks that come first
            // can still turn a request away without a byte of it being buffered.
            if needs_body_match
                && let Err(e) = self.buffer_body(snap, &mut ctx, completion, None).await
            {
                completion.record.stages = stage_logs;
                let outcome = refusal_outcome(&e);
                return refuse(completion, &id, e, outcome);
            }

            // Settle which remaining policies apply now that the body (if any) is
            // known. A body predicate that cannot be evaluated is refused, never
            // skipped: the upstream's parser might read the same bytes differently.
            for (policy, tri) in &candidates[pre_body_len..] {
                let verdict = if *tri == Tri::Yes {
                    Tri::Yes
                } else {
                    policy.matcher.eval(&RequestView {
                        method: &ctx.method,
                        path: ctx.uri.path(),
                        query: ctx.uri.query(),
                        headers: &ctx.headers,
                        peer,
                        body: ctx.body(),
                    })
                };
                match verdict {
                    Tri::Yes => applicable.push(policy),
                    Tri::Ambiguous => {
                        completion.record.stages = stage_logs;
                        let e = ApiError::new(
                            StatusCode::BAD_REQUEST,
                            "ambiguous_body",
                            format!(
                                "the request body is malformed or ambiguous (for example, duplicate keys), so policy `{}` cannot decide whether it applies",
                                policy.name
                            ),
                        );
                        return refuse(completion, &id, e, "denied");
                    }
                    Tri::No | Tri::NeedsBody => {}
                }
            }

            terminal = applicable
                .iter()
                .find_map(|p| p.terminal.as_ref())
                .or(snap.default_terminal.as_ref());
        }

        if let Some(t) = terminal {
            completion.route_metrics = t.metrics().clone();
            if completion.access.enabled() {
                completion.record.route = t.label().clone();
            }
        }
        if completion.access.enabled() {
            completion.record.policies = applicable.iter().map(|p| p.name.clone()).collect();
        }

        // Request phase (remaining policies after any pre-body prefix).
        if early.is_none() {
            early = self
                .run_request_stages(
                    snap,
                    &applicable[pre_body_len..],
                    &mut ctx,
                    &mut stage_logs,
                    completion,
                )
                .await;
        }
        completion.record.stages = stage_logs;

        let mut idle = None;
        let (mut response, outcome_error) = match early {
            Some(exit) => {
                completion.record.outcome = exit.outcome;
                (exit.response, exit.error)
            }
            None => match terminal.map(|t| &**t) {
                Some(Terminal::Proxy(target)) => {
                    match self.forward(target, &mut ctx, snap, completion).await {
                        Ok(resp) => {
                            let long = {
                                use http_body::Body as _;
                                resp.body()
                                    .size_hint()
                                    .exact()
                                    .is_none_or(|n| n > IDLE_TIMER_MIN_BODY)
                            };
                            if long {
                                idle = Some(target.upstream.idle_timeout);
                            }
                            (resp, None)
                        }
                        Err(e) => {
                            completion.record.outcome = "error";
                            (e.to_response(&id), Some(e.message.clone()))
                        }
                    }
                }
                Some(Terminal::Handler(target)) => {
                    let buffered = match target.handler.request_body(&ctx) {
                        BodyNeed::Buffered { max_bytes } => {
                            self.buffer_body(snap, &mut ctx, completion, max_bytes)
                                .await
                        }
                        BodyNeed::None => Ok(()),
                    };
                    match buffered {
                        Err(e) => {
                            completion.record.outcome = refusal_outcome(&e);
                            (e.to_response(&id), Some(e.message.clone()))
                        }
                        Ok(()) => match target.handler.handle(&mut ctx).await {
                            Ok(resp) => (resp, None),
                            Err(e) => {
                                completion.record.outcome = if e.status.is_server_error() {
                                    "error"
                                } else {
                                    "ok"
                                };
                                (
                                    e.to_response(&id),
                                    e.status.is_server_error().then(|| e.message.clone()),
                                )
                            }
                        },
                    }
                }
                None => {
                    completion.record.outcome = "denied";
                    let e = ApiError::new(
                        StatusCode::NOT_FOUND,
                        "no_route",
                        format!("no policy routes {} {}", ctx.method, ctx.uri.path()),
                    );
                    (e.to_response(&id), None)
                }
            },
        };
        if let Some(e) = outcome_error {
            completion.record.error = Some(e);
        }
        // The request body has left memory by now (forwarded, or never needed);
        // do not keep its reservation for as long as a response may stream.
        completion.buffer_permit = None;

        // Response phase.
        let request_log = std::mem::take(&mut ctx.log);
        let response_headers = std::mem::take(&mut ctx.response_headers);
        let mut rctx = ResponseCtx {
            request: RequestInfo {
                id: id.clone(),
                method: ctx.method.clone(),
                uri: ctx.uri.clone(),
                peer,
                ext: std::mem::replace(&mut ctx.ext, Extensions::new()),
            },
            status: response.status(),
            headers: std::mem::take(response.headers_mut()),
            ext: Extensions::new(),
            log: Vec::new(),
        };
        // Upstreams may not forge the engine's own markers either.
        strip_internal_inbound(&mut rctx.headers);

        let mut replaced = false;
        let mut stage_logs = std::mem::take(&mut completion.record.stages);
        'outer: for policy in applicable.iter().rev() {
            for s in &policy.response {
                let t0 = Instant::now();
                let result = s.stage.on_response(&mut rctx).await;
                let elapsed = t0.elapsed();
                let outcome = match &result {
                    Ok(()) => StageOutcome::Ok,
                    Err(_) if s.on_error == OnError::Continue => StageOutcome::ErrorContinued,
                    Err(_) => StageOutcome::ErrorRejected,
                };
                s.metrics.observe_response(elapsed.as_secs_f64(), outcome);
                stage_logs.push(StageLog {
                    policy: policy.name.clone(),
                    stage: s.label.clone(),
                    phase: "response",
                    micros: elapsed.as_micros() as u64,
                    outcome: outcome_name(outcome),
                });
                if let Err(e) = result {
                    tracing::debug!(policy = %policy.name, stage = %s.label, error = %e, "response stage failed");
                    if s.on_error == OnError::Reject {
                        let api = e.to_api(&s.label);
                        completion.record.outcome = "error";
                        completion.record.error = Some(api.message.clone());
                        response = api.to_response(&id);
                        replaced = true;
                        break 'outer;
                    }
                }
            }
        }
        completion.record.stages = stage_logs;

        let mut chunk_stages = Vec::new();
        let mut preserves_length = true;
        if !replaced {
            *response.status_mut() = rctx.status;
            *response.headers_mut() = std::mem::take(&mut rctx.headers);
            for policy in applicable.iter().rev() {
                for s in &policy.response {
                    if let ResponseBodyMode::Chunks {
                        preserves_length: keeps,
                    } = s.stage.response_body()
                    {
                        preserves_length &= keeps;
                        chunk_stages.push(ChunkStage {
                            label: s.label.clone(),
                            stage: s.stage.clone(),
                            on_error: s.on_error,
                        });
                    }
                }
            }
            if !chunk_stages.is_empty() && !preserves_length {
                response.headers_mut().remove(CONTENT_LENGTH);
            }
        }
        for (name, value) in &response_headers {
            response.headers_mut().insert(name.clone(), value.clone());
        }
        if !response.headers().contains_key("x-request-id")
            && let Ok(v) = HeaderValue::from_str(&id)
        {
            response.headers_mut().insert("x-request-id", v);
        }
        completion.record.fields = request_log
            .into_iter()
            .chain(std::mem::take(&mut rctx.log))
            .collect::<Vec<(&'static str, LogValue)>>();

        let rctx = (!chunk_stages.is_empty()).then_some(rctx);
        Reply {
            response,
            chunk_stages,
            rctx,
            idle,
        }
    }

    /// Read the request body into memory under the size limit, the total
    /// deadline and the memory budget. A no-op if it is already buffered.
    async fn buffer_body(
        &self,
        snap: &Snapshot,
        ctx: &mut RequestCtx,
        completion: &mut Completion,
        max_bytes: Option<usize>,
    ) -> Result<(), ApiError> {
        if ctx.body().is_some() {
            return Ok(());
        }
        let limit = max_bytes
            .unwrap_or(usize::MAX)
            .min(snap.limits.max_body_bytes);
        if let Some(declared) = completion.record.bytes_in {
            if declared > limit as u64 {
                return Err(too_large(limit));
            }
            // Cheap early shed: a body that cannot fit in what is free right now.
            // Nothing is reserved on the client's say-so; the budget is charged
            // as bytes arrive.
            if declared.div_ceil(1024) > snap.buffer_budget.available_permits() as u64 {
                self.metrics.shed().inc();
                return Err(budget_exhausted());
            }
        }
        let stream = ctx.take_body();
        let read = read_limited(
            stream,
            limit,
            snap.limits.body_idle_timeout,
            Some(&snap.buffer_budget),
        );
        match tokio::time::timeout(snap.limits.body_read_timeout, read).await {
            Ok(Ok((bytes, permit))) => {
                ctx.set_buffered(bytes);
                completion.buffer_permit = permit;
                Ok(())
            }
            Ok(Err(ReadError::Budget)) => {
                self.metrics.shed().inc();
                Err(budget_exhausted())
            }
            Ok(Err(e)) => Err(read_error(&e, limit)),
            Err(_) => Err(ApiError::new(
                StatusCode::REQUEST_TIMEOUT,
                "request_timeout",
                format!(
                    "the request body was not received within {:?}",
                    snap.limits.body_read_timeout
                ),
            )),
        }
    }

    async fn run_request_stages(
        &self,
        snap: &Snapshot,
        applicable: &[&Arc<Policy>],
        ctx: &mut RequestCtx,
        logs: &mut Vec<StageLog>,
        completion: &mut Completion,
    ) -> Option<EarlyExit> {
        for policy in applicable {
            for s in &policy.request {
                if let BodyNeed::Buffered { max_bytes } = s.stage.request_body(ctx)
                    && let Err(e) = self.buffer_body(snap, ctx, completion, max_bytes).await
                {
                    return Some(early_exit_for(e, ctx));
                }
                let t0 = Instant::now();
                let result = s.stage.on_request(ctx).await;
                let elapsed = t0.elapsed();
                let (outcome, exit) = match result {
                    Ok(Action::Continue) => (StageOutcome::Ok, None),
                    Ok(Action::Deny(e)) => (
                        StageOutcome::Denied,
                        Some(EarlyExit {
                            response: e.to_response(&ctx.id),
                            outcome: "denied",
                            error: Some(e.message),
                        }),
                    ),
                    Ok(Action::Respond(response)) => (
                        StageOutcome::Responded,
                        Some(EarlyExit {
                            response,
                            outcome: "ok",
                            error: None,
                        }),
                    ),
                    Err(e) => {
                        tracing::debug!(policy = %policy.name, stage = %s.label, error = %e, "request stage failed");
                        ctx.log("stage_error", format!("{}: {}", s.label, e.message));
                        match s.on_error {
                            OnError::Continue => (StageOutcome::ErrorContinued, None),
                            OnError::Reject => {
                                let api = e.to_api(&s.label);
                                (
                                    StageOutcome::ErrorRejected,
                                    Some(EarlyExit {
                                        response: api.to_response(&ctx.id),
                                        outcome: "error",
                                        error: Some(api.message),
                                    }),
                                )
                            }
                        }
                    }
                };
                s.metrics.observe_request(elapsed.as_secs_f64(), outcome);
                logs.push(StageLog {
                    policy: policy.name.clone(),
                    stage: s.label.clone(),
                    phase: "request",
                    micros: elapsed.as_micros() as u64,
                    outcome: outcome_name(outcome),
                });
                if exit.is_some() {
                    return exit;
                }
            }
        }
        None
    }

    async fn forward(
        &self,
        target: &ProxyTarget,
        ctx: &mut RequestCtx,
        snap: &Snapshot,
        completion: &mut Completion,
    ) -> Result<Response<Body>, ApiError> {
        let up = &target.upstream;
        let path = target.rewrite.apply(ctx.uri.path());
        let mut pq = String::with_capacity(
            up.base_path.len() + path.len() + ctx.uri.query().map_or(0, |q| q.len() + 1),
        );
        pq.push_str(&up.base_path);
        pq.push_str(&path);
        if let Some(q) = ctx.uri.query() {
            pq.push('?');
            pq.push_str(q);
        }
        let uri = Uri::builder()
            .scheme(up.scheme.clone())
            .authority(up.authority.clone())
            .path_and_query(pq)
            .build()
            .map_err(|e| ApiError::internal(format!("cannot build the upstream URI: {e}")))?;

        let mut headers = std::mem::take(&mut ctx.headers);
        strip_fixed_hop_by_hop(&mut headers);
        set_forwarded(
            &mut headers,
            ctx.peer.ip(),
            snap.limits.trust_forwarded_headers,
        );
        if !up.preserve_host {
            headers.remove(HOST);
        }
        if let Ok(v) = HeaderValue::from_str(&ctx.id) {
            headers.insert("x-request-id", v);
        }

        let mut req = Request::new(ctx.take_body());
        *req.method_mut() = ctx.method.clone();
        *req.uri_mut() = uri;
        *req.headers_mut() = headers;

        let sent = Instant::now();
        let resp = match tokio::time::timeout(up.response_timeout, up.client.request(req)).await {
            Err(_) => {
                up.metrics.error(UpstreamError::Timeout);
                return Err(ApiError::new(
                    StatusCode::GATEWAY_TIMEOUT,
                    "upstream_timeout",
                    format!(
                        "upstream `{}` did not answer within {:?}",
                        up.name, up.response_timeout
                    ),
                ));
            }
            Ok(Err(e)) => {
                let kind = if e.is_connect() {
                    UpstreamError::Connect
                } else {
                    UpstreamError::Other
                };
                up.metrics.error(kind);
                tracing::warn!(upstream = %up.name, error = %e, "upstream request failed");
                let (code, what) = if e.is_connect() {
                    ("upstream_unreachable", "is unreachable")
                } else {
                    ("upstream_error", "failed")
                };
                return Err(ApiError::new(
                    StatusCode::BAD_GATEWAY,
                    code,
                    format!("upstream `{}` {what}", up.name),
                ));
            }
            Ok(Ok(r)) => r,
        };
        let ttfb = sent.elapsed();
        up.metrics.observe_ttfb(ttfb.as_secs_f64());
        completion.record.upstream_ttfb = Some(ttfb);

        let (mut parts, body) = resp.into_parts();
        strip_hop_by_hop(&mut parts.headers);
        Ok(Response::from_parts(parts, boxed(body)))
    }
}

fn outcome_name(o: StageOutcome) -> &'static str {
    match o {
        StageOutcome::Ok => "ok",
        StageOutcome::Denied => "denied",
        StageOutcome::Responded => "responded",
        StageOutcome::ErrorContinued => "error_continued",
        StageOutcome::ErrorRejected => "error_rejected",
    }
}

fn seal(reply: Reply, mut completion: Completion) -> Response<Body> {
    completion.record.status = reply.response.status().as_u16();
    let head = completion.started.elapsed();
    let overhead = head.saturating_sub(completion.record.upstream_ttfb.unwrap_or_default());
    completion
        .route_metrics
        .observe_overhead(overhead.as_secs_f64());
    completion.record.overhead = Some(overhead);
    let (parts, body) = reply.response.into_parts();
    let tap = Tap::new(body, reply.chunk_stages, reply.rctx, reply.idle, completion);
    Response::from_parts(parts, boxed(tap))
}

fn refuse(completion: &mut Completion, id: &str, err: ApiError, outcome: &'static str) -> Reply {
    completion.record.outcome = outcome;
    completion.record.error = Some(err.message.clone());
    Reply::plain(err.to_response(id))
}

fn too_large(limit: usize) -> ApiError {
    ApiError::new(
        StatusCode::PAYLOAD_TOO_LARGE,
        "payload_too_large",
        format!("request body exceeds the {limit} byte limit"),
    )
}

fn read_error(e: &ReadError, limit: usize) -> ApiError {
    match e {
        ReadError::TooLarge(_) => too_large(limit),
        ReadError::Idle(_) => ApiError::new(
            StatusCode::REQUEST_TIMEOUT,
            "request_timeout",
            e.to_string(),
        ),
        ReadError::Budget => budget_exhausted(),
        ReadError::Io(_) => ApiError::bad_request(e.to_string()),
    }
}

fn budget_exhausted() -> ApiError {
    ApiError::unavailable(
        "the server is buffering too many request bodies right now; retry shortly",
    )
}

/// How a request the engine itself turned away is counted: our own failures
/// (load shedding) are errors, the client's (too large, too slow) are denials.
fn refusal_outcome(e: &ApiError) -> &'static str {
    if e.status.is_server_error() {
        "error"
    } else {
        "denied"
    }
}

/// A buffering failure inside the stage loop, as an early exit.
fn early_exit_for(e: ApiError, ctx: &RequestCtx) -> EarlyExit {
    EarlyExit {
        response: e.to_response(&ctx.id),
        outcome: refusal_outcome(&e),
        error: Some(e.message),
    }
}

/// Settings read once at startup. The listener is bound, the runtime built and
/// logging installed before any reload can happen, so a new value in the file
/// does nothing until the process restarts; the reload says so.
fn fixed_settings(cfg: &crate::config::Config) -> Value {
    serde_json::json!({
        "server.listen": cfg.server.listen,
        "server.admin_listen": cfg.server.admin_listen,
        "server.worker_threads": cfg.server.worker_threads,
        "server.header_read_timeout": cfg.server.header_read_timeout,
        "server.max_header_bytes": cfg.server.max_header_bytes,
        "server.graceful_shutdown": cfg.server.graceful_shutdown,
        "server.reuse_port": cfg.server.reuse_port,
        "logging": cfg.logging,
    })
}

fn changed_fixed_settings(startup: &Value, now: &Value) -> Vec<String> {
    let (Some(a), Some(b)) = (startup.as_object(), now.as_object()) else {
        return Vec::new();
    };
    a.iter()
        .filter(|(k, v)| b.get(*k) != Some(*v))
        .map(|(k, _)| k.clone())
        .collect()
}

/// The request target as stages and upstreams will see it: origin-form, with
/// the path normalized when enabled.
fn canonical_uri(uri: &Uri, normalize: bool) -> Result<Uri, ApiError> {
    let path = uri.path();
    let absolute = uri.scheme().is_some() || uri.authority().is_some();
    let new_path: Cow<'_, str> = if normalize && path != "*" {
        path::normalize(path).map_err(|e| {
            ApiError::new(
                StatusCode::BAD_REQUEST,
                "invalid_path",
                format!("invalid request path: {e}"),
            )
        })?
    } else {
        Cow::Borrowed(path)
    };
    if !absolute && matches!(new_path, Cow::Borrowed(_)) {
        return Ok(uri.clone());
    }
    let pq = match uri.query() {
        Some(q) => format!("{new_path}?{q}"),
        None => new_path.into_owned(),
    };
    pq.parse::<Uri>().map_err(|e| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid_path",
            format!("invalid request URI: {e}"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canon(uri: &str, normalize: bool) -> Result<String, ApiError> {
        canonical_uri(&uri.parse().unwrap(), normalize).map(|u| u.to_string())
    }

    #[test]
    fn canonical_uri_keeps_clean_targets_and_the_query() {
        assert_eq!(
            canon("/v1/videos?x=1&y=2", true).unwrap(),
            "/v1/videos?x=1&y=2"
        );
        assert_eq!(
            canon("//v1//videos/./a?x=%2F", true).unwrap(),
            "/v1/videos/a?x=%2F"
        );
        assert_eq!(canon("//v1//videos", false).unwrap(), "//v1//videos");
    }

    #[test]
    fn canonical_uri_rewrites_absolute_form_to_origin_form() {
        assert_eq!(
            canon("http://example.com/a/../b?q=1", true).unwrap(),
            "/b?q=1"
        );
        assert_eq!(canon("http://example.com", true).unwrap(), "/");
    }

    #[test]
    fn canonical_uri_refuses_ambiguous_paths() {
        let err = canon("/a%2Fb", true).unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.code, "invalid_path");
    }
}
