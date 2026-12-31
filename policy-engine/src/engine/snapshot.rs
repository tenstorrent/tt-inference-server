// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! A built configuration: everything a request needs, resolved up front.
//!
//! Building does all the fallible work (compiling matchers, constructing
//! stages, resolving upstreams and LLMs, resolving metric handles) so the
//! per-request path only follows `Arc`s. Snapshots are immutable and swapped
//! atomically on reload; in-flight requests finish on the snapshot they began
//! with.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use http::uri::{Authority, Scheme};
use serde_json::{Value, json};
use tokio::sync::Semaphore;

use super::matcher::{Matcher, Tri};
use crate::config::{
    ConfigError, Loaded, OnError, RouteConfig, StageConfig, UpstreamConfig, parse_http_url,
};
use crate::http::client::{ClientCache, HyperClient};
use crate::llm::LlmClient;
use crate::observability::metrics::{Metrics, RouteMetrics, StageMetrics, UpstreamMetrics};
use crate::plugin::{BuildCtx, Handler, Registry, RequestView, Stage};

/// The result of [`Snapshot::explain`].
#[derive(Debug)]
pub struct Explanation {
    /// Every policy with its verdict, in execution order.
    pub policies: Vec<(Arc<str>, i32, Tri)>,
    pub route: Option<String>,
    pub request_stages: Vec<String>,
    pub response_stages: Vec<String>,
}

pub struct Snapshot {
    pub generation: u64,
    /// Sorted by priority (stable, so load order breaks ties).
    pub policies: Vec<Arc<Policy>>,
    /// Where requests go when no matching policy names a route.
    pub default_terminal: Option<Arc<Terminal>>,
    pub limits: Limits,
    /// Requests in flight (`server.max_inflight_requests`); `None` = unlimited.
    /// Part of the snapshot so a reload applies it consistently.
    pub inflight: Option<Arc<Semaphore>>,
    /// Memory budget for buffered request bodies, one permit per KiB.
    pub buffer_budget: Arc<Semaphore>,
    pub no_route_metrics: RouteMetrics,
    pub files: Vec<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct Limits {
    pub max_body_bytes: usize,
    pub body_idle_timeout: Duration,
    pub body_read_timeout: Duration,
    pub normalize_paths: bool,
    pub trust_forwarded_headers: bool,
}

pub struct Policy {
    pub name: Arc<str>,
    pub priority: i32,
    pub matcher: Matcher,
    pub request: Vec<StageInstance>,
    pub response: Vec<StageInstance>,
    pub terminal: Option<Arc<Terminal>>,
}

pub struct StageInstance {
    /// Label for logs and metrics.
    pub label: Arc<str>,
    pub kind: String,
    pub stage: Arc<dyn Stage>,
    pub on_error: OnError,
    pub metrics: StageMetrics,
}

pub enum Terminal {
    Proxy(ProxyTarget),
    Handler(HandlerTarget),
}

impl Terminal {
    pub fn label(&self) -> &Arc<str> {
        match self {
            Terminal::Proxy(p) => &p.label,
            Terminal::Handler(h) => &h.label,
        }
    }

    pub fn metrics(&self) -> &RouteMetrics {
        match self {
            Terminal::Proxy(p) => &p.metrics,
            Terminal::Handler(h) => &h.metrics,
        }
    }
}

pub struct ProxyTarget {
    pub label: Arc<str>,
    pub upstream: Arc<Upstream>,
    pub rewrite: Rewrite,
    pub metrics: RouteMetrics,
}

pub struct HandlerTarget {
    pub label: Arc<str>,
    pub handler: Arc<dyn Handler>,
    pub metrics: RouteMetrics,
}

pub struct Upstream {
    pub name: Arc<str>,
    pub scheme: Scheme,
    pub authority: Authority,
    /// `""` or `/base` (no trailing slash), prepended to every path.
    pub base_path: String,
    pub client: HyperClient,
    pub response_timeout: Duration,
    pub idle_timeout: Duration,
    pub preserve_host: bool,
    pub metrics: UpstreamMetrics,
}

impl Upstream {
    fn new(
        name: &str,
        cfg: &UpstreamConfig,
        client: HyperClient,
        metrics: UpstreamMetrics,
    ) -> anyhow::Result<Self> {
        let uri = parse_http_url(&cfg.url).map_err(anyhow::Error::msg)?;
        let parts = uri.into_parts();
        Ok(Self {
            name: name.into(),
            scheme: parts.scheme.context("missing scheme")?,
            authority: parts.authority.context("missing host")?,
            base_path: parts
                .path_and_query
                .map(|pq| pq.path().trim_end_matches('/').to_string())
                .unwrap_or_default(),
            client,
            response_timeout: cfg.response_timeout.0,
            idle_timeout: cfg.idle_timeout.0,
            preserve_host: cfg.preserve_host,
            metrics,
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct Rewrite {
    strip_prefix: Option<String>,
    add_prefix: Option<String>,
}

impl Rewrite {
    fn from_config(cfg: Option<&crate::config::RewriteConfig>) -> anyhow::Result<Self> {
        let norm = |what: &str, p: &Option<String>| -> anyhow::Result<Option<String>> {
            match p {
                None => Ok(None),
                Some(p) => {
                    anyhow::ensure!(p.starts_with('/'), "{what} {p:?} must start with '/'");
                    let trimmed = p.trim_end_matches('/');
                    Ok((!trimmed.is_empty()).then(|| trimmed.to_string()))
                }
            }
        };
        let Some(cfg) = cfg else {
            return Ok(Self::default());
        };
        Ok(Self {
            strip_prefix: norm("rewrite.strip_prefix", &cfg.strip_prefix)?,
            add_prefix: norm("rewrite.add_prefix", &cfg.add_prefix)?,
        })
    }

    pub fn apply<'a>(&self, path: &'a str) -> Cow<'a, str> {
        let mut path = Cow::Borrowed(path);
        if let Some(prefix) = &self.strip_prefix
            && let Some(rest) = path.strip_prefix(prefix.as_str())
            && (rest.is_empty() || rest.starts_with('/'))
        {
            path = Cow::Owned(if rest.is_empty() {
                "/".to_string()
            } else {
                rest.to_string()
            });
        }
        if let Some(prefix) = &self.add_prefix {
            path = Cow::Owned(format!("{prefix}{path}"));
        }
        path
    }
}

#[derive(Debug, Clone)]
pub struct BuildOptions {
    /// Fail when an `api_key_env` variable is unset. `check` turns this off so
    /// a config can be validated on a machine without the secrets.
    pub require_secrets: bool,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            require_secrets: true,
        }
    }
}

impl Snapshot {
    pub fn build(
        loaded: &Loaded,
        registry: &Registry,
        metrics: &Metrics,
        clients: &ClientCache,
        generation: u64,
        opts: &BuildOptions,
    ) -> Result<Snapshot, ConfigError> {
        let cfg = &loaded.config;
        let mut problems: Vec<String> = Vec::new();

        let mut upstreams: HashMap<String, Arc<Upstream>> = HashMap::new();
        for (name, up) in &cfg.upstreams {
            let client = clients.get(up.connect_timeout.0, up.http2, &cfg.server.upstream_pool);
            match Upstream::new(name, up, client, metrics.upstream(name)) {
                Ok(u) => {
                    upstreams.insert(name.clone(), Arc::new(u));
                }
                Err(e) => problems.push(format!("upstreams.{name}: {e:#}")),
            }
        }

        let mut llms: HashMap<String, Arc<LlmClient>> = HashMap::new();
        for (name, l) in &cfg.llms {
            let api_key = match &l.api_key_env {
                None => None,
                Some(var) => match std::env::var(var) {
                    Ok(v) if !v.is_empty() => Some(v),
                    _ if !opts.require_secrets => None,
                    _ => {
                        problems.push(format!(
                            "llms.{name}.api_key_env: environment variable {var} is not set"
                        ));
                        continue;
                    }
                },
            };
            let client = clients.get(l.connect_timeout.0, false, &cfg.server.upstream_pool);
            match LlmClient::new(name, l, api_key, client, metrics.llm(name)) {
                Ok(c) => {
                    llms.insert(name.clone(), Arc::new(c));
                }
                Err(e) => problems.push(format!("llms.{name}: {e:#}")),
            }
        }

        let mut policies: Vec<Arc<Policy>> = Vec::new();
        for policy in cfg.policies.iter().filter(|p| p.enabled) {
            let mut ok = true;
            let mut fail = |msg: String| {
                problems.push(format!("policy {:?}: {msg}", policy.name));
                ok = false;
            };
            let ctxs = CtxFactory {
                policy: &policy.name,
                base_dir: &loaded.base_dir,
                llms: &llms,
                upstreams: &upstreams,
                metrics,
                require_secrets: opts.require_secrets,
            };

            let matcher = match Matcher::compile(&policy.matcher, &ctxs.make("match"), registry) {
                Ok(m) => Some(m),
                Err(e) => {
                    fail(format!("match: {e:#}"));
                    None
                }
            };
            let request = build_stages(
                &policy.name,
                "request",
                &policy.request,
                registry,
                &ctxs,
                metrics,
                &mut fail,
            );
            let response = build_stages(
                &policy.name,
                "response",
                &policy.response,
                registry,
                &ctxs,
                metrics,
                &mut fail,
            );
            let terminal = match &policy.route {
                None => None,
                Some(route) => match build_terminal(route, &upstreams, registry, &ctxs, metrics) {
                    Ok(t) => Some(Arc::new(t)),
                    Err(e) => {
                        fail(format!("route: {e:#}"));
                        None
                    }
                },
            };
            if ok && let Some(matcher) = matcher {
                policies.push(Arc::new(Policy {
                    name: policy.name.as_str().into(),
                    priority: policy.priority,
                    matcher,
                    request,
                    response,
                    terminal,
                }));
            }
        }

        let default_terminal = cfg.default_upstream.as_ref().and_then(|name| {
            upstreams.get(name).map(|u| {
                let label: Arc<str> = format!("proxy:{name}").into();
                Arc::new(Terminal::Proxy(ProxyTarget {
                    metrics: metrics.route(&label),
                    label,
                    upstream: u.clone(),
                    rewrite: Rewrite::default(),
                }))
            })
        });

        if !problems.is_empty() {
            return Err(ConfigError::Invalid(problems));
        }
        policies.sort_by_key(|p| p.priority);
        Ok(Snapshot {
            generation,
            policies,
            default_terminal,
            inflight: (cfg.server.max_inflight_requests > 0)
                .then(|| Arc::new(Semaphore::new(cfg.server.max_inflight_requests))),
            buffer_budget: Arc::new(Semaphore::new(
                (cfg.server.max_buffered_bytes.as_usize() / 1024).clamp(1, Semaphore::MAX_PERMITS),
            )),
            limits: Limits {
                max_body_bytes: cfg.server.max_body_bytes.as_usize(),
                body_idle_timeout: cfg.server.body_idle_timeout.0,
                body_read_timeout: cfg.server.body_read_timeout.0,
                normalize_paths: cfg.server.normalize_paths,
                trust_forwarded_headers: cfg.server.trust_forwarded_headers,
            },
            no_route_metrics: metrics.route("none"),
            files: loaded.files.clone(),
        })
    }

    /// Which policies apply to a request and what would run, without running
    /// anything. Backs the `explain` command.
    pub fn explain(&self, view: &RequestView<'_>) -> Explanation {
        let verdicts: Vec<(Arc<Policy>, Tri)> = self
            .policies
            .iter()
            .map(|p| (p.clone(), p.matcher.eval(view)))
            .collect();
        let live: Vec<&Arc<Policy>> = verdicts
            .iter()
            .filter(|(_, t)| *t != Tri::No)
            .map(|(p, _)| p)
            .collect();
        let route = live
            .iter()
            .find_map(|p| p.terminal.as_ref())
            .or(self.default_terminal.as_ref())
            .map(|t| t.label().to_string());
        let stage_names =
            |select: fn(&Policy) -> &Vec<StageInstance>, reverse: bool| -> Vec<String> {
                let mut order: Vec<&&Arc<Policy>> = live.iter().collect();
                if reverse {
                    order.reverse();
                }
                order
                    .into_iter()
                    .flat_map(|p| {
                        select(p)
                            .iter()
                            .map(move |s| format!("{}: {}", p.name, s.label))
                    })
                    .collect()
            };
        Explanation {
            policies: verdicts
                .iter()
                .map(|(p, t)| (p.name.clone(), p.priority, *t))
                .collect(),
            route,
            request_stages: stage_names(|p| &p.request, false),
            response_stages: stage_names(|p| &p.response, true),
        }
    }

    /// What the admin API reports.
    pub fn describe(&self) -> Value {
        let policies: Vec<Value> = self
            .policies
            .iter()
            .map(|p| {
                json!({
                    "name": &*p.name,
                    "priority": p.priority,
                    "request": p.request.iter().map(|s| json!({"stage": s.kind, "name": &*s.label, "on_error": s.on_error})).collect::<Vec<_>>(),
                    "response": p.response.iter().map(|s| json!({"stage": s.kind, "name": &*s.label, "on_error": s.on_error})).collect::<Vec<_>>(),
                    "route": p.terminal.as_ref().map(|t| t.label().to_string()),
                    "needs_body": p.matcher.needs_body(),
                })
            })
            .collect();
        json!({
            "generation": self.generation,
            "default_route": self.default_terminal.as_ref().map(|t| t.label().to_string()),
            "policies": policies,
            "files": self.files.iter().map(|f| f.display().to_string()).collect::<Vec<_>>(),
        })
    }
}

/// Hands out per-stage build contexts that borrow from the policy being built.
struct CtxFactory<'a> {
    policy: &'a str,
    base_dir: &'a Path,
    llms: &'a HashMap<String, Arc<LlmClient>>,
    upstreams: &'a HashMap<String, Arc<Upstream>>,
    metrics: &'a Metrics,
    require_secrets: bool,
}

impl CtxFactory<'_> {
    fn make<'b>(&'b self, label: &'b str) -> BuildCtx<'b> {
        BuildCtx::new(
            self.policy,
            label,
            self.base_dir,
            self.llms,
            self.upstreams,
            self.metrics,
            self.require_secrets,
        )
    }
}

fn build_stages(
    policy: &str,
    phase: &'static str,
    configs: &[StageConfig],
    registry: &Registry,
    ctxs: &CtxFactory<'_>,
    metrics: &Metrics,
    fail: &mut dyn FnMut(String),
) -> Vec<StageInstance> {
    let mut out = Vec::new();
    for (i, sc) in configs.iter().enumerate().filter(|(_, c)| c.enabled) {
        let label = sc.name.clone().unwrap_or_else(|| sc.stage.clone());
        let Some(factory) = registry.stages.get(&sc.stage) else {
            fail(format!(
                "{phase}[{i}]: unknown stage {:?} (registered: {})",
                sc.stage,
                registry.stage_names().join(", ")
            ));
            continue;
        };
        let stage = match factory(&ctxs.make(&label), &sc.with) {
            Ok(s) => s,
            Err(e) => {
                fail(format!("{phase}[{i}] stage {:?}: {e:#}", sc.stage));
                continue;
            }
        };
        let phases = stage.phases();
        if (phase == "request" && !phases.request) || (phase == "response" && !phases.response) {
            fail(format!(
                "{phase}[{i}]: stage {:?} does not run in the {phase} phase; list it under `{}:` instead",
                sc.stage,
                if phase == "request" {
                    "response"
                } else {
                    "request"
                }
            ));
            continue;
        }
        let on_error = sc.on_error.unwrap_or_else(|| stage.default_on_error());
        out.push(StageInstance {
            metrics: metrics.stage(policy, &label),
            label: label.into(),
            kind: sc.stage.clone(),
            stage,
            on_error,
        });
    }
    out
}

fn build_terminal(
    route: &RouteConfig,
    upstreams: &HashMap<String, Arc<Upstream>>,
    registry: &Registry,
    ctxs: &CtxFactory<'_>,
    metrics: &Metrics,
) -> anyhow::Result<Terminal> {
    match (&route.proxy, &route.handler) {
        (Some(name), None) => {
            let upstream = upstreams
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("unknown upstream {name:?}"))?
                .clone();
            let label: Arc<str> = format!("proxy:{name}").into();
            Ok(Terminal::Proxy(ProxyTarget {
                metrics: metrics.route(&label),
                label,
                upstream,
                rewrite: Rewrite::from_config(route.rewrite.as_ref())?,
            }))
        }
        (None, Some(name)) => {
            let factory = registry.handlers.get(name).ok_or_else(|| {
                anyhow::anyhow!(
                    "unknown handler {name:?} (registered: {})",
                    registry.handler_names().join(", ")
                )
            })?;
            let handler = factory(&ctxs.make(name), &route.with)
                .with_context(|| format!("handler {name:?}"))?;
            let label: Arc<str> = format!("handler:{name}").into();
            Ok(Terminal::Handler(HandlerTarget {
                metrics: metrics.route(&label),
                label,
                handler,
            }))
        }
        _ => anyhow::bail!("route needs exactly one of `proxy` or `handler`"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rewrite(strip: Option<&str>, add: Option<&str>) -> Rewrite {
        Rewrite::from_config(Some(&crate::config::RewriteConfig {
            strip_prefix: strip.map(String::from),
            add_prefix: add.map(String::from),
        }))
        .unwrap()
    }

    #[test]
    fn rewrite_respects_segment_boundaries() {
        let r = rewrite(Some("/api"), None);
        assert_eq!(r.apply("/api/v1/x"), "/v1/x");
        assert_eq!(r.apply("/api"), "/");
        assert_eq!(r.apply("/apix/v1"), "/apix/v1", "not a segment boundary");
        assert_eq!(r.apply("/other"), "/other");
        let r = rewrite(Some("/api/"), Some("/internal"));
        assert_eq!(r.apply("/api/v1"), "/internal/v1");
        assert_eq!(rewrite(None, Some("/v2")).apply("/x"), "/v2/x");
    }

    #[test]
    fn rewrite_prefixes_must_be_absolute() {
        let bad = crate::config::RewriteConfig {
            strip_prefix: Some("api".into()),
            add_prefix: None,
        };
        assert!(Rewrite::from_config(Some(&bad)).is_err());
    }
}
