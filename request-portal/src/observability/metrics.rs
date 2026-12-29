// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Prometheus metrics. Label sets are bounded by the config (route and topic
//! names, status class, outcome), never by request content, and everything a
//! request touches is resolved to a handle once at startup so the hot path
//! does no label lookups.
//!
//! The metric to watch is `portal_sender_overhead_seconds`: for every request,
//! the time the caller waited **minus** the time the inference server spent on
//! it. That is what the portal adds (HTTP handling, the queue, the broker hops
//! both ways), measured by the system itself rather than inferred from a
//! benchmark.

use std::sync::{Arc, OnceLock};

use prometheus::{
    Encoder, Histogram, HistogramOpts, HistogramVec, IntCounter, IntCounterVec, IntGauge,
    IntGaugeVec, Opts, Registry, TextEncoder,
};

use crate::envelope::Outcome;

/// 0.5 ms … 10 min: fine where the portal's own overhead lives, wide enough
/// for a synchronous video render.
const LATENCY_BUCKETS: &[f64] = &[
    0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.25,
    0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0,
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

fn histogram(r: &Registry, name: &str, help: &str) -> Histogram {
    let h = Histogram::with_opts(HistogramOpts::new(name, help).buckets(LATENCY_BUCKETS.to_vec()))
        .expect("valid metric");
    r.register(Box::new(h.clone())).expect("unique metric");
    h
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

/// The registry of one process, rendered at `GET /metrics`.
#[derive(Clone)]
pub struct Metrics {
    registry: Arc<Registry>,
    // Registered on first use and shared after, so building a second sender or
    // processor on the same registry (tests, embedding) adds handles instead
    // of colliding with the first one's series.
    sender: Arc<OnceLock<SenderFamilies>>,
    processor: Arc<OnceLock<ProcessorFamilies>>,
}

impl Metrics {
    pub fn new(mode: &str) -> Self {
        let registry = Arc::new(Registry::new());
        gauge_vec(
            &registry,
            "portal_build_info",
            "Build information.",
            &["version", "mode"],
        )
        .with_label_values(&[env!("CARGO_PKG_VERSION"), mode])
        .set(1);
        Self {
            registry,
            sender: Arc::default(),
            processor: Arc::default(),
        }
    }

    pub(crate) fn set_reply_partition(&self, partition: i32) {
        let f = self
            .sender
            .get_or_init(|| SenderFamilies::register(&self.registry));
        f.reply_partition
            .get_or_init(|| {
                gauge(
                    &self.registry,
                    "portal_sender_reply_partition",
                    "The Kafka partition this sender reads.",
                )
            })
            .set(i64::from(partition));
    }

    pub fn render(&self) -> String {
        let mut buf = Vec::new();
        TextEncoder::new()
            .encode(&self.registry.gather(), &mut buf)
            .expect("text encoding cannot fail");
        String::from_utf8(buf).unwrap_or_default()
    }

    pub fn registry(&self) -> &Registry {
        &self.registry
    }
}

/// Status classes, as label values and array indexes.
pub const CLASSES: [&str; 4] = ["2xx", "3xx", "4xx", "5xx"];

pub fn class_index(status: u16) -> usize {
    match status {
        0..=299 => 0,
        300..=399 => 1,
        400..=499 => 2,
        _ => 3,
    }
}

/// Everything per route, resolved once.
pub struct RouteHandles {
    pub requests: [IntCounter; 4],
    pub duration: Histogram,
    pub overhead: Histogram,
    pub queue: Histogram,
    pub exec: Histogram,
}

/// Why the sender answered by itself instead of relaying a completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rejection {
    NoRoute,
    BadPath,
    TooLarge,
    BodyTimeout,
    Overloaded,
    BufferBudget,
    QueueFull,
    QueueUnavailable,
    Timeout,
    Shutdown,
    UpstreamUnreachable,
    UpstreamTimeout,
    ResponseTooLarge,
    Internal,
    /// A job call: not every processor could say whether its server has the job.
    OwnerUnknown,
    /// A job call, and no processor is there to answer it.
    NoProcessors,
}

impl Rejection {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoRoute => "no_route",
            Self::BadPath => "bad_path",
            Self::TooLarge => "body_too_large",
            Self::BodyTimeout => "body_timeout",
            Self::Overloaded => "overloaded",
            Self::BufferBudget => "buffer_budget",
            Self::QueueFull => "queue_full",
            Self::QueueUnavailable => "queue_unavailable",
            Self::Timeout => "timeout",
            Self::Shutdown => "shutting_down",
            Self::UpstreamUnreachable => "upstream_unreachable",
            Self::UpstreamTimeout => "upstream_timeout",
            Self::ResponseTooLarge => "response_too_large",
            Self::Internal => "internal",
            Self::OwnerUnknown => "owner_unknown",
            Self::NoProcessors => "no_processors",
        }
    }

    /// A processor-reported failure is a rejection from the caller's view.
    pub fn from_outcome(o: Outcome) -> Option<Self> {
        match o {
            Outcome::Ok => None,
            Outcome::UpstreamUnreachable => Some(Self::UpstreamUnreachable),
            Outcome::UpstreamTimeout => Some(Self::UpstreamTimeout),
            Outcome::ResponseTooLarge => Some(Self::ResponseTooLarge),
            Outcome::Internal => Some(Self::Internal),
        }
    }
}

/// What the sender does with a record read from the completions topic.
#[derive(Debug, Clone, Copy)]
pub enum CompletionResult {
    /// Delivered to the caller waiting for it.
    Matched,
    /// Nobody is waiting: the caller gave up, or it is a duplicate.
    Unknown,
    /// Addressed to another sender instance sharing the partition.
    Foreign,
    /// Not a valid completion.
    Invalid,
}

pub struct SenderMetrics {
    pub routes: Vec<RouteHandles>,
    pub inflight: IntGauge,
    pub buffered: IntGauge,
    pub produce: Histogram,
    pub completion_lag: Histogram,
    rejections: IntCounterVec,
    completions: IntCounterVec,
    pub processors: IntGauge,
    job_calls: IntCounterVec,
}

/// How a job call ended, on the sender.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobResult {
    /// The server that holds the job answered.
    Owner,
    /// Every server said it does not have the job.
    NotFound,
    /// A server refused the caller (401/403).
    Denied,
    /// Answered `503`: not every server could say. The one to alert on.
    Unknown,
    /// A list with every server's jobs.
    List,
    /// A list that lacks the jobs of servers that could not be asked.
    PartialList,
}

impl JobResult {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Owner => "owner",
            Self::NotFound => "not_found",
            Self::Denied => "denied",
            Self::Unknown => "unknown",
            Self::List => "list",
            Self::PartialList => "partial_list",
        }
    }
}

/// The sender's metric families, registered once per registry.
struct SenderFamilies {
    cache_events: IntCounterVec,
    cache_size: IntGauge,
    requests: IntCounterVec,
    duration: HistogramVec,
    overhead: HistogramVec,
    queue: HistogramVec,
    exec: HistogramVec,
    inflight: IntGauge,
    buffered: IntGauge,
    produce: Histogram,
    completion_lag: Histogram,
    rejections: IntCounterVec,
    completions: IntCounterVec,
    reply_partition: OnceLock<IntGauge>,
    processors: IntGauge,
    job_calls: IntCounterVec,
}

impl SenderFamilies {
    fn register(r: &Registry) -> Self {
        Self {
            requests: counter_vec(
                r,
                "portal_sender_requests_total",
                "Requests answered, by route and status class.",
                &["route", "class"],
            ),
            duration: histogram_vec(
                r,
                "portal_sender_request_duration_seconds",
                "Time from request received to response ready, including the queue and the inference server.",
                &["route"],
            ),
            overhead: histogram_vec(
                r,
                "portal_sender_overhead_seconds",
                "What the portal added: request duration minus the time the inference server spent on it.",
                &["route"],
            ),
            queue: histogram_vec(
                r,
                "portal_sender_queue_seconds",
                "Time the request waited in the topic before a processor picked it up.",
                &["route"],
            ),
            exec: histogram_vec(
                r,
                "portal_sender_exec_seconds",
                "Time the inference server spent on the request, as reported by the processor.",
                &["route"],
            ),
            inflight: gauge(
                r,
                "portal_sender_inflight_requests",
                "Requests parked, waiting for a completion.",
            ),
            buffered: gauge(
                r,
                "portal_sender_buffered_bytes",
                "Request body bytes the sender holds in memory right now, from the first byte read until the brokers acknowledge the record (limit: sender.max_buffered_bytes).",
            ),
            produce: histogram(
                r,
                "portal_sender_produce_seconds",
                "Time to get a request acknowledged by the brokers.",
            ),
            completion_lag: histogram(
                r,
                "portal_sender_completion_lag_seconds",
                "Time a completion spent between being produced and being read by the sender (broker and fetch latency; needs synchronized clocks).",
            ),
            rejections: counter_vec(
                r,
                "portal_sender_rejections_total",
                "Requests the sender answered itself, by reason.",
                &["reason"],
            ),
            completions: counter_vec(
                r,
                "portal_sender_completions_total",
                "Records read from the completions topic, by what became of them.",
                &["result"],
            ),
            reply_partition: OnceLock::new(),
            cache_events: counter_vec(
                r,
                "portal_sender_owner_cache_events_total",
                "Status poll owner cache events by kind.",
                &["event"],
            ),
            cache_size: gauge(
                r,
                "portal_sender_owner_cache_entries",
                "Number of stored job owner hints.",
            ),
            processors: gauge(
                r,
                "portal_sender_processors",
                "Processors that answer job calls and were heard from within jobs.processor_timeout.",
            ),
            job_calls: counter_vec(
                r,
                "portal_sender_job_calls_total",
                "Calls about a job, by job route and how they ended.",
                &["route", "result"],
            ),
        }
    }
}

pub(crate) struct OwnerMetrics {
    pub hit: IntCounter,
    pub miss: IntCounter,
    pub fallback: IntCounter,
    pub eviction: IntCounter,
    pub coalesced: IntCounter,
    pub size: IntGauge,
}

impl OwnerMetrics {
    pub fn new(m: &Metrics) -> Self {
        let f = m
            .sender
            .get_or_init(|| SenderFamilies::register(&m.registry));
        let event = |name| f.cache_events.with_label_values(&[name]);
        Self {
            hit: event("hit"),
            miss: event("miss"),
            fallback: event("fallback"),
            eviction: event("eviction"),
            coalesced: event("coalesced"),
            size: f.cache_size.clone(),
        }
    }
}

impl SenderMetrics {
    pub fn new(m: &Metrics, route_names: &[&str]) -> Self {
        let f = m
            .sender
            .get_or_init(|| SenderFamilies::register(&m.registry));
        let routes = route_names
            .iter()
            .map(|name| RouteHandles {
                requests: CLASSES.map(|c| f.requests.with_label_values(&[name, c])),
                duration: f.duration.with_label_values(&[name]),
                overhead: f.overhead.with_label_values(&[name]),
                queue: f.queue.with_label_values(&[name]),
                exec: f.exec.with_label_values(&[name]),
            })
            .collect();
        Self {
            routes,
            inflight: f.inflight.clone(),
            buffered: f.buffered.clone(),
            produce: f.produce.clone(),
            completion_lag: f.completion_lag.clone(),
            rejections: f.rejections.clone(),
            completions: f.completions.clone(),
            processors: f.processors.clone(),
            job_calls: f.job_calls.clone(),
        }
    }

    pub fn job_call(&self, route: &str, result: JobResult) {
        self.job_calls
            .with_label_values(&[route, result.as_str()])
            .inc();
    }

    pub fn rejected(&self, why: Rejection) {
        self.rejections.with_label_values(&[why.as_str()]).inc();
    }

    pub fn completion(&self, result: CompletionResult) {
        let label = match result {
            CompletionResult::Matched => "matched",
            CompletionResult::Unknown => "unknown",
            CompletionResult::Foreign => "foreign",
            CompletionResult::Invalid => "invalid",
        };
        self.completions.with_label_values(&[label]).inc();
    }
}

/// What became of one task, on the processor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskResult {
    /// The inference server answered (any status); the completion was sent.
    Ok,
    UpstreamUnreachable,
    UpstreamTimeout,
    ResponseTooLarge,
    Internal,
    /// Nobody was waiting any more, so it was not run.
    Expired,
    /// The record was not a valid envelope.
    Invalid,
    /// The task ran but its completion could not be delivered.
    CompletionLost,
}

impl TaskResult {
    pub const ALL: [TaskResult; 8] = [
        TaskResult::Ok,
        TaskResult::UpstreamUnreachable,
        TaskResult::UpstreamTimeout,
        TaskResult::ResponseTooLarge,
        TaskResult::Internal,
        TaskResult::Expired,
        TaskResult::Invalid,
        TaskResult::CompletionLost,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::UpstreamUnreachable => "upstream_unreachable",
            Self::UpstreamTimeout => "upstream_timeout",
            Self::ResponseTooLarge => "response_too_large",
            Self::Internal => "internal",
            Self::Expired => "expired",
            Self::Invalid => "invalid",
            Self::CompletionLost => "completion_lost",
        }
    }

    pub fn from_outcome(o: Outcome) -> Self {
        match o {
            Outcome::Ok => Self::Ok,
            Outcome::UpstreamUnreachable => Self::UpstreamUnreachable,
            Outcome::UpstreamTimeout => Self::UpstreamTimeout,
            Outcome::ResponseTooLarge => Self::ResponseTooLarge,
            Outcome::Internal => Self::Internal,
        }
    }
}

/// Everything per topic, resolved once.
pub struct TopicHandles {
    results: Vec<IntCounter>,
    pub upstream_status: [IntCounter; 4],
    pub retries_status: IntCounter,
    pub retries_connect: IntCounter,
    pub retries_completion: IntCounter,
    pub queue: Histogram,
    pub exec: Histogram,
    pub completion: Histogram,
    pub inflight: IntGauge,
}

impl TopicHandles {
    pub fn result(&self, r: TaskResult) -> &IntCounter {
        &self.results[TaskResult::ALL
            .iter()
            .position(|x| *x == r)
            .expect("listed")]
    }
}

pub struct ProcessorMetrics {
    pub topics: std::collections::HashMap<String, Arc<TopicHandles>>,
}

/// The processor's metric families, registered once per registry.
struct ProcessorFamilies {
    tasks: IntCounterVec,
    status: IntCounterVec,
    retries: IntCounterVec,
    queue: HistogramVec,
    exec: HistogramVec,
    completion: HistogramVec,
    inflight: IntGaugeVec,
}

impl ProcessorFamilies {
    fn register(r: &Registry) -> Self {
        Self {
            tasks: counter_vec(
                r,
                "portal_processor_tasks_total",
                "Tasks taken from a topic, by what became of them.",
                &["topic", "result"],
            ),
            status: counter_vec(
                r,
                "portal_processor_upstream_responses_total",
                "Responses from the inference server, by status class.",
                &["topic", "class"],
            ),
            retries: counter_vec(
                r,
                "portal_processor_retries_total",
                "Attempts repeated: to the inference server because it was busy or unreachable, or of a completion the brokers did not take.",
                &["topic", "reason"],
            ),
            queue: histogram_vec(
                r,
                "portal_processor_queue_seconds",
                "Time a task waited in its topic before being picked up.",
                &["topic"],
            ),
            exec: histogram_vec(
                r,
                "portal_processor_exec_seconds",
                "Time spent on the inference server per task, retries included.",
                &["topic"],
            ),
            completion: histogram_vec(
                r,
                "portal_processor_completion_seconds",
                "Time to get a task's completion acknowledged by the brokers.",
                &["topic"],
            ),
            inflight: gauge_vec(
                r,
                "portal_processor_inflight_tasks",
                "Tasks currently running.",
                &["topic"],
            ),
        }
    }
}

impl ProcessorMetrics {
    pub fn new(m: &Metrics, topics: &[&str]) -> Self {
        let f = m
            .processor
            .get_or_init(|| ProcessorFamilies::register(&m.registry));
        let topics = topics
            .iter()
            .map(|t| {
                let handles = TopicHandles {
                    results: TaskResult::ALL
                        .iter()
                        .map(|res| f.tasks.with_label_values(&[t, res.as_str()]))
                        .collect(),
                    upstream_status: CLASSES.map(|c| f.status.with_label_values(&[t, c])),
                    retries_status: f.retries.with_label_values(&[t, "status"]),
                    retries_connect: f.retries.with_label_values(&[t, "connect"]),
                    retries_completion: f.retries.with_label_values(&[t, "completion"]),
                    queue: f.queue.with_label_values(&[t]),
                    exec: f.exec.with_label_values(&[t]),
                    completion: f.completion.with_label_values(&[t]),
                    inflight: f.inflight.with_label_values(&[t]),
                };
                (t.to_string(), Arc::new(handles))
            })
            .collect();
        Self { topics }
    }
}

pub struct ReplayMetrics {
    pub attempts: IntCounter,
    pub success: IntCounter,
    pub failures: IntCounter,
    pub skipped: IntCounter,
    pub exhausted: IntCounter,
    pub duplicates: IntCounter,
    pub source_missing: IntCounter,
    pub duration: Histogram,
    pub inflight: IntGauge,
}

impl ReplayMetrics {
    pub fn new(metrics: &Metrics) -> Self {
        let r = &metrics.registry;
        let counter = |name: &str, help: &str| {
            let c = IntCounter::new(format!("portal_dlq_replay_{name}_total"), help)
                .expect("valid replay metric");
            r.register(Box::new(c.clone()))
                .expect("unique replay metric");
            c
        };
        Self {
            attempts: counter("attempts", "Broker replay publication attempts."),
            success: counter(
                "success",
                "Broker-acknowledged republications, independent of upstream execution.",
            ),
            failures: counter("failures", "Replay infrastructure or validation errors."),
            skipped: counter("skipped", "Ineligible or unverified requests."),
            exhausted: counter("exhausted", "Requests at the replay limit."),
            duplicates: counter("duplicates", "Already published successors."),
            source_missing: counter("source_missing", "Original requests no longer available."),
            duration: histogram(
                r,
                "portal_dlq_replay_duration_seconds",
                "Time spent checking and republishing, excluding backoff.",
            ),
            inflight: gauge(r, "portal_dlq_replay_inflight", "Active replay operations."),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_classes() {
        assert_eq!(class_index(200), 0);
        assert_eq!(class_index(302), 1);
        assert_eq!(class_index(404), 2);
        assert_eq!(class_index(503), 3);
    }

    #[test]
    fn rendered_metrics_carry_route_labels_and_values() {
        let m = Metrics::new("sender");
        let s = SenderMetrics::new(&m, &["images", "videos"]);
        s.routes[0].requests[class_index(200)].inc();
        s.routes[0].overhead.observe(0.004);
        s.rejected(Rejection::NoRoute);
        s.completion(CompletionResult::Foreign);
        let text = m.render();
        assert!(
            text.contains(r#"portal_sender_requests_total{class="2xx",route="images"} 1"#),
            "{text}"
        );
        assert!(text.contains(r#"portal_sender_rejections_total{reason="no_route"} 1"#));
        assert!(text.contains(r#"portal_sender_completions_total{result="foreign"} 1"#));
        assert!(text.contains(r#"portal_sender_overhead_seconds_count{route="images"} 1"#));
        assert!(text.contains(r#"portal_build_info{mode="sender""#));
    }

    #[test]
    fn processor_handles_exist_for_every_result() {
        let m = Metrics::new("processor");
        let p = ProcessorMetrics::new(&m, &["image"]);
        let t = &p.topics["image"];
        for r in TaskResult::ALL {
            t.result(r).inc();
        }
        let text = m.render();
        for r in TaskResult::ALL {
            assert!(
                text.contains(&format!(
                    r#"portal_processor_tasks_total{{result="{}",topic="image"}} 1"#,
                    r.as_str()
                )),
                "{r:?}"
            );
        }
    }

    #[test]
    fn gauge_guard_balances_even_when_dropped_early() {
        let g = IntGauge::new("g", "g").unwrap();
        {
            let _a = GaugeGuard::new(&g);
            let _b = GaugeGuard::new(&g);
            assert_eq!(g.get(), 2);
        }
        assert_eq!(g.get(), 0);
    }

    #[test]
    fn processor_outcomes_map_onto_caller_visible_rejections() {
        assert_eq!(Rejection::from_outcome(Outcome::Ok), None);
        assert_eq!(
            Rejection::from_outcome(Outcome::UpstreamTimeout),
            Some(Rejection::UpstreamTimeout)
        );
    }
}
