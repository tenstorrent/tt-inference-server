// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! One structured line per request.
//!
//! This is separate from `tracing` on purpose: stages attach arbitrary
//! `key=value` fields, which `tracing` cannot take dynamically, and an access
//! log wants one flat JSON object per line. Lines go to a bounded,
//! non-blocking sink (a background thread owns the file descriptor), so a slow
//! disk or a stalled log shipper can drop lines but can never stall a request.
//!
//! Prompts and bodies are never logged here; stages that want to record them
//! must do so explicitly through their own opt-in setting.

use std::io::Write;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use crate::config::{AccessLogConfig, LogFormat};
use crate::plugin::LogValue;

pub trait LogSink: Send + Sync {
    /// `line` is complete, newline-terminated, and must be written atomically.
    fn write_line(&self, line: &[u8]);
}

/// Drops lines when the background writer falls behind rather than blocking.
pub struct NonBlockingSink(tracing_appender::non_blocking::NonBlocking);

impl NonBlockingSink {
    pub fn stdout() -> (Self, tracing_appender::non_blocking::WorkerGuard) {
        let (writer, guard) = tracing_appender::non_blocking::NonBlockingBuilder::default()
            .buffered_lines_limit(131_072)
            .lossy(true)
            .thread_name("access-log")
            .finish(std::io::stdout());
        (Self(writer), guard)
    }
}

impl LogSink for NonBlockingSink {
    fn write_line(&self, line: &[u8]) {
        let mut w = self.0.clone();
        let _ = w.write_all(line);
    }
}

/// Collects lines in memory; for tests.
#[derive(Default)]
pub struct MemorySink(Mutex<Vec<String>>);

impl MemorySink {
    pub fn lines(&self) -> Vec<String> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl LogSink for MemorySink {
    fn write_line(&self, line: &[u8]) {
        let s = String::from_utf8_lossy(line).trim_end().to_string();
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(s);
    }
}

#[derive(Debug, Clone)]
pub struct StageLog {
    pub policy: Arc<str>,
    pub stage: Arc<str>,
    pub phase: &'static str,
    pub micros: u64,
    pub outcome: &'static str,
}

pub struct AccessRecord {
    pub id: Arc<str>,
    pub method: String,
    pub path: String,
    pub peer: SocketAddr,
    pub status: u16,
    pub duration: Duration,
    pub bytes_in: Option<u64>,
    pub bytes_out: u64,
    pub route: Arc<str>,
    pub policies: Vec<Arc<str>>,
    pub stages: Vec<StageLog>,
    pub upstream_ttfb: Option<Duration>,
    /// Time to the response head, minus `upstream_ttfb`: what the engine itself adds.
    pub overhead: Option<Duration>,
    /// `ok`, `denied`, `error`, `aborted` (client went away mid-stream).
    pub outcome: &'static str,
    pub error: Option<String>,
    pub fields: Vec<(&'static str, LogValue)>,
}

pub struct AccessLog {
    sink: Option<Arc<dyn LogSink>>,
    sample: f64,
    text: bool,
}

impl AccessLog {
    pub fn disabled() -> Self {
        Self {
            sink: None,
            sample: 0.0,
            text: false,
        }
    }

    pub fn new(cfg: &AccessLogConfig, format: &LogFormat, sink: Arc<dyn LogSink>) -> Self {
        Self {
            sink: cfg.enabled.then_some(sink),
            sample: cfg.sample,
            text: matches!(format, LogFormat::Text),
        }
    }

    pub fn enabled(&self) -> bool {
        self.sink.is_some()
    }

    pub fn emit(&self, rec: &AccessRecord) {
        let Some(sink) = &self.sink else { return };
        let noteworthy = rec.status >= 400 || rec.outcome != "ok";
        if !noteworthy && self.sample < 1.0 && fastrand::f64() >= self.sample {
            return;
        }
        let mut line = Vec::with_capacity(512);
        if self.text {
            write_text(&mut line, rec);
        } else {
            write_json(&mut line, rec);
        }
        line.push(b'\n');
        sink.write_line(&line);
    }
}

fn level(rec: &AccessRecord) -> &'static str {
    match rec.status {
        500.. => "error",
        400..=499 => "warn",
        _ => "info",
    }
}

fn json_str(out: &mut Vec<u8>, s: &str) {
    // Serializing a &str cannot fail.
    let _ = serde_json::to_writer(&mut *out, s);
}

fn write_json(out: &mut Vec<u8>, rec: &AccessRecord) {
    out.extend_from_slice(b"{\"ts\":\"");
    out.extend_from_slice(
        humantime::format_rfc3339_millis(SystemTime::now())
            .to_string()
            .as_bytes(),
    );
    out.extend_from_slice(b"\",\"level\":\"");
    out.extend_from_slice(level(rec).as_bytes());
    out.extend_from_slice(b"\",\"event\":\"request\",\"id\":");
    json_str(out, &rec.id);
    out.extend_from_slice(b",\"method\":");
    json_str(out, &rec.method);
    out.extend_from_slice(b",\"path\":");
    json_str(out, &rec.path);
    let _ = write!(
        out,
        ",\"status\":{},\"duration_ms\":{:.3},\"bytes_out\":{}",
        rec.status,
        rec.duration.as_secs_f64() * 1e3,
        rec.bytes_out
    );
    if let Some(n) = rec.bytes_in {
        let _ = write!(out, ",\"bytes_in\":{n}");
    }
    let _ = write!(out, ",\"peer\":\"{}\",\"route\":", rec.peer.ip());
    json_str(out, &rec.route);
    out.extend_from_slice(b",\"outcome\":\"");
    out.extend_from_slice(rec.outcome.as_bytes());
    out.extend_from_slice(b"\"");
    if let Some(t) = rec.upstream_ttfb {
        let _ = write!(out, ",\"upstream_ttfb_ms\":{:.3}", t.as_secs_f64() * 1e3);
    }
    if let Some(t) = rec.overhead {
        let _ = write!(out, ",\"overhead_ms\":{:.3}", t.as_secs_f64() * 1e3);
    }
    if !rec.policies.is_empty() {
        out.extend_from_slice(b",\"policies\":[");
        for (i, p) in rec.policies.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            json_str(out, p);
        }
        out.push(b']');
    }
    if !rec.stages.is_empty() {
        out.extend_from_slice(b",\"stages\":[");
        for (i, s) in rec.stages.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            out.extend_from_slice(b"{\"policy\":");
            json_str(out, &s.policy);
            out.extend_from_slice(b",\"stage\":");
            json_str(out, &s.stage);
            let _ = write!(
                out,
                ",\"phase\":\"{}\",\"us\":{},\"outcome\":\"{}\"}}",
                s.phase, s.micros, s.outcome
            );
        }
        out.push(b']');
    }
    if let Some(e) = &rec.error {
        out.extend_from_slice(b",\"error\":");
        json_str(out, e);
    }
    if !rec.fields.is_empty() {
        out.extend_from_slice(b",\"fields\":{");
        for (i, (k, v)) in rec.fields.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            json_str(out, k);
            out.push(b':');
            match v {
                LogValue::Str(s) => json_str(out, s),
                LogValue::Int(n) => {
                    let _ = write!(out, "{n}");
                }
                LogValue::Float(f) if f.is_finite() => {
                    let _ = write!(out, "{f}");
                }
                LogValue::Float(_) => out.extend_from_slice(b"null"),
                LogValue::Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
            }
        }
        out.push(b'}');
    }
    out.push(b'}');
}

fn write_text(out: &mut Vec<u8>, rec: &AccessRecord) {
    let _ = write!(
        out,
        "{} {:<5} {} {} {} {:.1}ms route={} outcome={}",
        humantime::format_rfc3339_millis(SystemTime::now()),
        level(rec),
        rec.method,
        rec.path,
        rec.status,
        rec.duration.as_secs_f64() * 1e3,
        rec.route,
        rec.outcome
    );
    if let Some(t) = rec.overhead {
        let _ = write!(out, " overhead={:.3}ms", t.as_secs_f64() * 1e3);
    }
    if !rec.policies.is_empty() {
        let names: Vec<&str> = rec.policies.iter().map(|p| &**p).collect();
        let _ = write!(out, " policies={}", names.join(","));
    }
    if let Some(e) = &rec.error {
        let _ = write!(out, " error={e:?}");
    }
    for (k, v) in &rec.fields {
        match v {
            LogValue::Str(s) => {
                let _ = write!(out, " {k}={s:?}");
            }
            LogValue::Int(n) => {
                let _ = write!(out, " {k}={n}");
            }
            LogValue::Float(f) => {
                let _ = write!(out, " {k}={f}");
            }
            LogValue::Bool(b) => {
                let _ = write!(out, " {k}={b}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> AccessRecord {
        AccessRecord {
            id: "abc".into(),
            method: "POST".into(),
            path: "/v1/videos/generations".into(),
            peer: "10.1.2.3:5555".parse().unwrap(),
            status: 200,
            duration: Duration::from_micros(12_345),
            bytes_in: Some(10),
            bytes_out: 20,
            route: "proxy:media".into(),
            policies: vec!["enhance".into()],
            stages: vec![StageLog {
                policy: "enhance".into(),
                stage: "prompt_enhancer".into(),
                phase: "request",
                micros: 321,
                outcome: "ok",
            }],
            upstream_ttfb: Some(Duration::from_millis(5)),
            overhead: Some(Duration::from_micros(7_345)),
            outcome: "ok",
            error: None,
            fields: vec![
                ("enhancer.cache", "hit".into()),
                ("n", 3.into()),
                ("quote", "a\"b\n".to_string().into()),
            ],
        }
    }

    fn log(cfg: AccessLogConfig, format: LogFormat) -> (AccessLog, Arc<MemorySink>) {
        let sink = Arc::new(MemorySink::default());
        (AccessLog::new(&cfg, &format, sink.clone()), sink)
    }

    #[test]
    fn json_line_is_valid_and_flat() {
        let (log, sink) = log(AccessLogConfig::default(), LogFormat::Json);
        log.emit(&record());
        let lines = sink.lines();
        assert_eq!(lines.len(), 1);
        let v: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(v["event"], "request");
        assert_eq!(v["status"], 200);
        assert_eq!(v["route"], "proxy:media");
        assert_eq!(v["peer"], "10.1.2.3");
        assert_eq!(v["policies"][0], "enhance");
        assert_eq!(v["stages"][0]["us"], 321);
        assert_eq!(v["upstream_ttfb_ms"], 5.0);
        assert_eq!(v["overhead_ms"], 7.345);
        assert_eq!(v["fields"]["enhancer.cache"], "hit");
        assert_eq!(v["fields"]["quote"], "a\"b\n");
        assert!(v["ts"].as_str().unwrap().ends_with('Z'));
    }

    #[test]
    fn sampling_never_drops_errors() {
        let cfg = AccessLogConfig {
            enabled: true,
            sample: 0.0,
        };
        let (log, sink) = log(cfg, LogFormat::Json);
        log.emit(&record());
        assert!(sink.lines().is_empty(), "sampled-out success");
        let mut bad = record();
        bad.status = 502;
        log.emit(&bad);
        let mut denied = record();
        denied.outcome = "denied";
        log.emit(&denied);
        assert_eq!(sink.lines().len(), 2);
    }

    #[test]
    fn disabled_writes_nothing_and_text_format_is_readable() {
        let (log, sink) = log(
            AccessLogConfig {
                enabled: false,
                sample: 1.0,
            },
            LogFormat::Json,
        );
        log.emit(&record());
        assert!(sink.lines().is_empty());
        let (log, sink) = log_text();
        log.emit(&record());
        let line = &sink.lines()[0];
        assert!(
            line.contains("POST /v1/videos/generations 200 12.3ms route=proxy:media"),
            "{line}"
        );
        assert!(line.contains(" overhead=7.345ms"), "{line}");
        assert!(line.contains(r#"enhancer.cache="hit""#));
    }

    fn log_text() -> (AccessLog, Arc<MemorySink>) {
        log(AccessLogConfig::default(), LogFormat::Text)
    }
}
