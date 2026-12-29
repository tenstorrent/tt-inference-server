// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Prometheus metrics. Label sets are bounded by the config (policy, stage,
//! upstream and LLM names, status class), never by request content, and every
//! per-request counter is resolved to a handle once when a config is built so
//! the hot path does no label lookups.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use prometheus::{
    Encoder, Histogram, HistogramOpts, HistogramVec, IntCounter, IntCounterVec, IntGauge,
    IntGaugeVec, Opts, Registry, TextEncoder,
};

/// 50 µs … 10 min: spans a proxy hop and a synchronous video render.
const LATENCY_BUCKETS: &[f64] = &[
    0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0,
    2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0,
];

/// Increments a gauge now and decrements it on drop: in-flight accounting that
/// stays correct when a request is cancelled mid-await.
pub struct GaugeGuard(IntGauge);

impl GaugeGuard {
    pub fn new(gauge: &IntGauge) -> Self {
        gauge.inc();
        Self(gauge.clone())
    }
}

impl Drop for GaugeGuard {
    fn drop(&mut self) {
        self.0.dec();
    }
}

#[derive(Clone)]
pub struct Metrics {
    inner: Arc<Inner>,
}

struct Inner {
    registry: Registry,
    http_requests: IntCounterVec,
    http_duration: HistogramVec,
    http_overhead: HistogramVec,
    http_inflight: IntGauge,
    shed: IntCounter,
    stage_duration: HistogramVec,
    stage_outcomes: IntCounterVec,
    upstream_ttfb: HistogramVec,
    upstream_errors: IntCounterVec,
    llm_requests: IntCounterVec,
    llm_duration: HistogramVec,
    llm_inflight: IntGaugeVec,
    llm_circuit_open: IntGaugeVec,
    config_generation: IntGauge,
    config_reloads: IntCounterVec,
    custom: Mutex<HashMap<String, IntCounterVec>>,
}

fn counter_vec(r: &Registry, name: &str, help: &str, labels: &[&str]) -> IntCounterVec {
    let v = IntCounterVec::new(Opts::new(name, help), labels).expect("valid metric");
    r.register(Box::new(v.clone())).expect("unique metric");
    v
}

fn histogram_vec(r: &Registry, name: &str, help: &str, labels: &[&str]) -> HistogramVec {
    let v = HistogramVec::new(
        HistogramOpts::new(name, help).buckets(LATENCY_BUCKETS.to_vec()),
        labels,
    )
    .expect("valid metric");
    r.register(Box::new(v.clone())).expect("unique metric");
    v
}

fn gauge_vec(r: &Registry, name: &str, help: &str, labels: &[&str]) -> IntGaugeVec {
    let v = IntGaugeVec::new(Opts::new(name, help), labels).expect("valid metric");
    r.register(Box::new(v.clone())).expect("unique metric");
    v
}

fn gauge(r: &Registry, name: &str, help: &str) -> IntGauge {
    let g = IntGauge::new(name, help).expect("valid metric");
    r.register(Box::new(g.clone())).expect("unique metric");
    g
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

impl Metrics {
    pub fn new() -> Self {
        let r = Registry::new();
        let shed = IntCounter::new(
            "policy_shed_total",
            "Requests rejected because max_inflight_requests was reached.",
        )
        .expect("valid metric");
        r.register(Box::new(shed.clone())).expect("unique metric");
        let build_info = gauge_vec(&r, "policy_build_info", "Build information.", &["version"]);
        build_info
            .with_label_values(&[env!("CARGO_PKG_VERSION")])
            .set(1);
        let inner = Inner {
            http_requests: counter_vec(
                &r,
                "policy_http_requests_total",
                "Requests answered, by route and status class.",
                &["route", "class"],
            ),
            http_duration: histogram_vec(
                &r,
                "policy_http_request_duration_seconds",
                "Time from request received to response head sent (to body end for non-streamed replies).",
                &["route"],
            ),
            http_overhead: histogram_vec(
                &r,
                "policy_overhead_seconds",
                "Time the engine adds before the response head: request received to response head \
                 ready, minus the upstream's time to first byte. Includes stages, LLM calls and \
                 reading a body a stage needs; excludes streaming the body.",
                &["route"],
            ),
            http_inflight: gauge(
                &r,
                "policy_http_inflight_requests",
                "Requests currently being handled.",
            ),
            shed,
            stage_duration: histogram_vec(
                &r,
                "policy_stage_duration_seconds",
                "Time spent in a stage.",
                &["policy", "stage", "phase"],
            ),
            stage_outcomes: counter_vec(
                &r,
                "policy_stage_outcomes_total",
                "Stage results: ok, denied, responded, error_continued, error_rejected.",
                &["policy", "stage", "outcome"],
            ),
            upstream_ttfb: histogram_vec(
                &r,
                "policy_upstream_ttfb_seconds",
                "Time from sending the request upstream to receiving response headers.",
                &["upstream"],
            ),
            upstream_errors: counter_vec(
                &r,
                "policy_upstream_errors_total",
                "Failed upstream calls by kind.",
                &["upstream", "kind"],
            ),
            llm_requests: counter_vec(
                &r,
                "policy_llm_requests_total",
                "LLM calls by outcome.",
                &["llm", "outcome"],
            ),
            llm_duration: histogram_vec(
                &r,
                "policy_llm_duration_seconds",
                "LLM call latency.",
                &["llm"],
            ),
            llm_inflight: gauge_vec(&r, "policy_llm_inflight", "LLM calls in flight.", &["llm"]),
            llm_circuit_open: gauge_vec(
                &r,
                "policy_llm_circuit_open",
                "1 while the LLM circuit breaker is open.",
                &["llm"],
            ),
            config_generation: gauge(
                &r,
                "policy_config_generation",
                "Generation number of the active configuration.",
            ),
            config_reloads: counter_vec(
                &r,
                "policy_config_reloads_total",
                "Config reload attempts by result.",
                &["result"],
            ),
            custom: Mutex::new(HashMap::new()),
            registry: r,
        };
        Self {
            inner: Arc::new(inner),
        }
    }

    pub fn registry(&self) -> &Registry {
        &self.inner.registry
    }

    pub fn render(&self) -> String {
        let mut buf = Vec::new();
        let _ = TextEncoder::new().encode(&self.inner.registry.gather(), &mut buf);
        String::from_utf8(buf).unwrap_or_default()
    }

    /// A labelled counter for custom stages; the family is created on first use.
    pub fn counter(
        &self,
        name: &str,
        help: &str,
        label_names: &[&str],
        label_values: &[&str],
    ) -> IntCounter {
        let mut custom = self.inner.custom.lock().unwrap_or_else(|e| e.into_inner());
        let vec = custom
            .entry(name.to_string())
            .or_insert_with(|| counter_vec(&self.inner.registry, name, help, label_names));
        vec.with_label_values(label_values)
    }

    pub fn route(&self, route: &str) -> RouteMetrics {
        let classes = ["2xx", "3xx", "4xx", "5xx", "other"]
            .map(|c| self.inner.http_requests.with_label_values(&[route, c]));
        RouteMetrics {
            requests: Arc::new(classes),
            duration: self.inner.http_duration.with_label_values(&[route]),
            overhead: self.inner.http_overhead.with_label_values(&[route]),
        }
    }

    pub fn inflight(&self) -> IntGauge {
        self.inner.http_inflight.clone()
    }

    pub fn shed(&self) -> IntCounter {
        self.inner.shed.clone()
    }

    pub fn stage(&self, policy: &str, stage: &str) -> StageMetrics {
        let outcomes = [
            "ok",
            "denied",
            "responded",
            "error_continued",
            "error_rejected",
        ]
        .map(|o| {
            self.inner
                .stage_outcomes
                .with_label_values(&[policy, stage, o])
        });
        StageMetrics {
            request: self
                .inner
                .stage_duration
                .with_label_values(&[policy, stage, "request"]),
            response: self
                .inner
                .stage_duration
                .with_label_values(&[policy, stage, "response"]),
            outcomes: Arc::new(outcomes),
        }
    }

    pub fn upstream(&self, upstream: &str) -> UpstreamMetrics {
        let errors = ["connect", "timeout", "other"]
            .map(|k| self.inner.upstream_errors.with_label_values(&[upstream, k]));
        UpstreamMetrics {
            ttfb: self.inner.upstream_ttfb.with_label_values(&[upstream]),
            errors: Arc::new(errors),
        }
    }

    pub fn llm(&self, llm: &str) -> LlmMetrics {
        let outcomes = [
            "ok",
            "timeout",
            "transport",
            "status",
            "bad_response",
            "saturated",
            "circuit_open",
        ]
        .map(|o| self.inner.llm_requests.with_label_values(&[llm, o]));
        LlmMetrics {
            requests: Arc::new(outcomes),
            duration: self.inner.llm_duration.with_label_values(&[llm]),
            inflight: self.inner.llm_inflight.with_label_values(&[llm]),
            circuit_open: self.inner.llm_circuit_open.with_label_values(&[llm]),
        }
    }

    pub fn set_generation(&self, generation: u64) {
        self.inner.config_generation.set(generation as i64);
    }

    pub fn reload(&self, ok: bool) {
        self.inner
            .config_reloads
            .with_label_values(&[if ok { "ok" } else { "error" }])
            .inc();
    }
}

#[derive(Clone)]
pub struct RouteMetrics {
    requests: Arc<[IntCounter; 5]>,
    duration: Histogram,
    overhead: Histogram,
}

impl RouteMetrics {
    pub fn observe_overhead(&self, secs: f64) {
        self.overhead.observe(secs);
    }

    pub fn observe(&self, status: u16, secs: f64) {
        let idx = match status / 100 {
            c @ 2..=5 => c as usize - 2,
            _ => 4,
        };
        self.requests[idx].inc();
        self.duration.observe(secs);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageOutcome {
    Ok = 0,
    Denied = 1,
    Responded = 2,
    ErrorContinued = 3,
    ErrorRejected = 4,
}

#[derive(Clone)]
pub struct StageMetrics {
    request: Histogram,
    response: Histogram,
    outcomes: Arc<[IntCounter; 5]>,
}

impl StageMetrics {
    pub fn observe_request(&self, secs: f64, outcome: StageOutcome) {
        self.request.observe(secs);
        self.outcomes[outcome as usize].inc();
    }

    pub fn observe_response(&self, secs: f64, outcome: StageOutcome) {
        self.response.observe(secs);
        self.outcomes[outcome as usize].inc();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpstreamError {
    Connect = 0,
    Timeout = 1,
    Other = 2,
}

#[derive(Clone)]
pub struct UpstreamMetrics {
    ttfb: Histogram,
    errors: Arc<[IntCounter; 3]>,
}

impl UpstreamMetrics {
    pub fn observe_ttfb(&self, secs: f64) {
        self.ttfb.observe(secs);
    }

    pub fn error(&self, kind: UpstreamError) {
        self.errors[kind as usize].inc();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LlmOutcome {
    Ok = 0,
    Timeout = 1,
    Transport = 2,
    Status = 3,
    BadResponse = 4,
    Saturated = 5,
    CircuitOpen = 6,
}

#[derive(Clone)]
pub struct LlmMetrics {
    requests: Arc<[IntCounter; 7]>,
    duration: Histogram,
    pub inflight: IntGauge,
    pub circuit_open: IntGauge,
}

impl LlmMetrics {
    pub fn record(&self, outcome: LlmOutcome, secs: Option<f64>) {
        self.requests[outcome as usize].inc();
        if let Some(s) = secs {
            self.duration.observe(s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_registered_series() {
        let m = Metrics::new();
        m.route("video").observe(200, 0.01);
        m.route("video").observe(503, 0.2);
        m.stage("p", "enhance")
            .observe_request(0.001, StageOutcome::Ok);
        m.llm("enhancer").record(LlmOutcome::Timeout, Some(1.0));
        m.counter("policy_custom_total", "help", &["k"], &["v"])
            .inc();
        let text = m.render();
        assert!(
            text.contains(r#"policy_http_requests_total{class="2xx",route="video"} 1"#),
            "{text}"
        );
        assert!(text.contains(r#"policy_http_requests_total{class="5xx",route="video"} 1"#));
        assert!(
            text.contains(
                r#"policy_stage_outcomes_total{outcome="ok",policy="p",stage="enhance"} 1"#
            )
        );
        assert!(text.contains(r#"policy_llm_requests_total{llm="enhancer",outcome="timeout"} 1"#));
        assert!(text.contains(r#"policy_custom_total{k="v"} 1"#));
        assert!(text.contains("policy_build_info"));
    }
}
