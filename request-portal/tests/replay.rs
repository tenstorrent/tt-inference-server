// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

mod common;
use common::{Answer, Harness, MockInference};
use request_portal::bus::{Bus, OutRecord, SendError};
use request_portal::envelope::RequestEnvelope;
use request_portal::observability::metrics::Metrics;
use request_portal::processor::replay::{Decision, Letter, Replay};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio::sync::watch;

const PATH: &str = "/v1/generations/demo/model";
const PROMPT: &str = r#"{"prompt":"private-content","async":true}"#;

async fn fixture(dir: &tempfile::TempDir, recover: bool) -> Harness {
    let count = AtomicUsize::new(0);
    let mock = MockInference::start(move |req| {
        if req.target == "/v1/jobs/job-1" {
            return Answer::ok(r#"{"status":"completed"}"#);
        }
        if count.fetch_add(1, Ordering::Relaxed) == 0 || !recover {
            Answer::status(503, "unavailable")
        } else {
            Answer::status(202, r#"{"id":"job-1","prompt":"secret-reply"}"#)
        }
    })
    .await;
    let settings = format!(
        "{{admin_listen: null, dead_letter_topic: failures, retry_journal_dir: '{}'}}
dlq_replay:
  idempotent_paths: [{PATH}]
  initial_backoff: 20ms
  max_replays: 1",
        dir.path().display()
    );
    Harness::builder()
        .processor(&settings)
        .topics("{ image: { partitions: 4, upstream: mock, retry: { max_attempts: 1 } } }")
        .mock(mock)
        .start()
        .await
}

async fn fail(h: &Harness) -> Letter {
    assert_eq!(h.post(PATH, PROMPT).await.status, 503);
    h.eventually("original committed", |h| !h.bus.acked().is_empty())
        .await;
    Letter::parse(&h.bus.sent("failures")[0], &h.config).unwrap()
}

fn service(h: &Harness, enabled: bool) -> Arc<Replay> {
    let mut cfg = h.config.clone();
    cfg.dlq_replay.enabled = enabled;
    Arc::new(Replay::new(
        cfg,
        Arc::new(h.bus.clone()),
        &Metrics::new("worker"),
    ))
}

#[tokio::test]
async fn manual_dry_run_concurrent_publish_and_private_result() {
    let dir = tempfile::tempdir().unwrap();
    let h = fixture(&dir, true).await;
    let l = fail(&h).await;
    assert!(!h.config.dlq_replay.enabled);
    let a = service(&h, false);
    assert!(a.clone().worker(watch::channel(false).1).await.is_err());
    let before = a.inspect(l.id).await.unwrap();
    assert_eq!(a.replay(&l, true).await.unwrap(), Decision::Eligible);
    assert_eq!(before, a.inspect(l.id).await.unwrap());
    assert_eq!(h.bus.sent("image").len(), 1);

    let b = service(&h, false);
    let (left, right) = tokio::join!(a.replay(&l, false), b.replay(&l, false));
    let child = match (left.unwrap(), right.unwrap()) {
        (Decision::Published(x), Decision::Duplicate(y))
        | (Decision::Duplicate(y), Decision::Published(x))
            if x == y =>
        {
            x
        }
        other => panic!("unexpected decisions {other:?}"),
    };
    h.eventually("replay committed", |h| h.bus.acked().len() == 2)
        .await;
    let requests = h.bus.sent("image");
    assert_eq!(requests.len(), 2);
    let original = RequestEnvelope::from_delivery(&requests[0]).unwrap();
    let replay = RequestEnvelope::from_delivery(&requests[1]).unwrap();
    assert_eq!(replay.id, child);
    assert_ne!(child, l.id);
    assert_ne!(original.reply, replay.reply);
    assert_eq!(original.deadline_ms, replay.deadline_ms);
    assert_eq!(h.bus.sent(&h.config.completions.topic).len(), 1);
    assert!(h.bus.sent(&replay.reply.topic).is_empty());
    for req in h.mock.seen() {
        assert_eq!(req.headers["x-portal-id"], l.id.to_string());
    }
    let chain = a.inspect(l.id).await.unwrap();
    assert_eq!(chain[1]["submission_status"], 202);
    assert_eq!(chain[1]["outcome"], "ok");
    assert!(chain[1]["processor"].is_string());
    assert_eq!(chain[1]["job_id"], "job-1");
    let url = format!("/v1/jobs/{}", chain[1]["job_id"].as_str().unwrap());
    let result = common::send(&h.mock.url(), "GET", &url, &[], "").await;
    assert_eq!(result.json()["status"], "completed");
    for entry in std::fs::read_dir(dir.path()).unwrap() {
        let data = std::fs::read_to_string(entry.unwrap().path()).unwrap();
        assert!(!data.contains("private-content") && !data.contains("secret-reply"));
    }
}

#[tokio::test]
async fn automatic_recovery_deduplicates_and_exports_publication_metrics() {
    let dir = tempfile::tempdir().unwrap();
    let h = fixture(&dir, true).await;
    let l = fail(&h).await;
    let d = h.bus.sent("failures").pop().unwrap();
    h.bus
        .producer()
        .send(OutRecord {
            topic: "failures".into(),
            partition: Some(0),
            key: d.key.unwrap(),
            headers: d.headers,
            payload: d.payload,
            timestamp_ms: d.timestamp_ms.unwrap(),
        })
        .await
        .unwrap();
    let mut cfg = h.config.clone();
    cfg.dlq_replay.enabled = true;
    let metrics = Metrics::new("worker");
    let a = Arc::new(Replay::new(cfg, Arc::new(h.bus.clone()), &metrics));
    let (tx, rx) = watch::channel(false);
    let worker = tokio::spawn(a.clone().worker(rx));
    h.eventually("both letters handled", |h| h.bus.acked().len() == 4)
        .await;
    tx.send_replace(true);
    worker.await.unwrap().unwrap();
    assert_eq!(h.mock.calls(), 2);
    assert_eq!(a.inspect(l.id).await.unwrap()[1]["job_id"], "job-1");
    let text = metrics.render();
    for line in [
        "success_total 1",
        "duplicates_total 1",
        "attempts_total 1",
        "inflight 0",
        "duration_seconds_count ",
    ] {
        assert!(
            text.contains(&format!("portal_dlq_replay_{line}")),
            "{text}"
        );
    }
    assert!(a.metrics.duration.get_sample_count() >= 1);
    assert!(!text.contains(&l.id.to_string()));
}

#[tokio::test]
async fn exhausted_successor_cannot_start_another_chain() {
    let dir = tempfile::tempdir().unwrap();
    let h = fixture(&dir, false).await;
    let l = fail(&h).await;
    let a = service(&h, true);
    let (tx, rx) = watch::channel(false);
    let worker = tokio::spawn(a.clone().worker(rx));
    h.eventually("exhausted", |_| a.metrics.exhausted.get() == 1)
        .await;
    tx.send_replace(true);
    worker.await.unwrap().unwrap();
    assert_eq!(a.inspect(l.id).await.unwrap()[1]["cycle"], 1);
    assert_eq!(h.mock.calls(), 2);
    assert_eq!(h.bus.sent("failures").len(), 2);
    let last = Letter::parse(&h.bus.sent("failures")[1], &h.config).unwrap();
    assert_eq!(a.replay(&last, false).await.unwrap(), Decision::Exhausted);
}

#[tokio::test]
async fn restart_reuses_reservation_before_and_after_broker_ack() {
    let dir = tempfile::tempdir().unwrap();
    let h = fixture(&dir, true).await;
    let l = fail(&h).await;
    let a = service(&h, false);
    h.bus.fail_next_sends(1, SendError::QueueFull);
    assert!(a.replay(&l, false).await.is_err());
    let path = dir.path().join(l.id.to_string());
    let pending = std::fs::read(&path).unwrap();
    let child = a.inspect(l.id).await.unwrap()[0]["next"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    let b = service(&h, false);
    assert_eq!(
        b.replay(&l, false).await.unwrap(),
        Decision::Published(child)
    );
    h.eventually("child committed", |h| h.bus.acked().len() == 2)
        .await;
    // Restore the exact on-disk snapshot from before the acknowledgement.
    std::fs::write(path, pending).unwrap();
    let c = service(&h, false);
    assert_eq!(
        c.replay(&l, false).await.unwrap(),
        Decision::Published(child)
    );
    h.eventually("duplicate child committed", |h| h.bus.acked().len() == 3)
        .await;
    assert_eq!(h.mock.calls(), 2);
    assert_eq!(c.inspect(l.id).await.unwrap()[1]["job_id"], "job-1");
}

#[tokio::test]
async fn worker_withholds_ack_on_send_failure_and_drains_during_shutdown() {
    let dir = tempfile::tempdir().unwrap();
    let h = fixture(&dir, true).await;
    fail(&h).await;
    h.bus.fail_next_sends(1, SendError::QueueFull);
    let a = service(&h, true);
    let (tx, rx) = watch::channel(false);
    let worker = tokio::spawn(a.clone().worker(rx));
    h.eventually("producer failed", |_| a.metrics.failures.get() > 0)
        .await;
    assert_eq!(h.bus.acked().len(), 1);
    tx.send_replace(true);
    tokio::time::timeout(Duration::from_secs(4), worker)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(a.metrics.success.get(), 1);
    assert!(h.bus.acked().iter().any(|(t, _, _)| t == "failures"));
}

#[tokio::test]
async fn pending_record_does_not_block_an_unrelated_replay() {
    let dir = tempfile::tempdir().unwrap();
    let h = fixture(&dir, false).await;
    let l = fail(&h).await;
    let file = dir.path().join(l.id.to_string());
    let snapshot = std::fs::read(&file).unwrap();
    // Model the moment between a broker receipt and the processor's final save.
    let pending = serde_json::json!({"Pending":{
        "topic":"failures","metadata":serde_json::to_string(&l).unwrap(),
        "timestamp_ms":0,"scan_from":0
    }});
    std::fs::write(&file, pending.to_string()).unwrap();
    assert_eq!(h.post(PATH, PROMPT).await.status, 503);
    h.eventually("second original committed", |h| h.bus.acked().len() == 2)
        .await;
    let mut cfg = h.config.clone();
    cfg.dlq_replay.enabled = true;
    cfg.dlq_replay.concurrency = 1;
    let a = Arc::new(Replay::new(
        cfg,
        Arc::new(h.bus.clone()),
        &Metrics::new("worker"),
    ));
    let (tx, rx) = watch::channel(false);
    let worker = tokio::spawn(a.clone().worker(rx));
    h.eventually("independent replay published", |_| {
        a.metrics.success.get() == 1
    })
    .await;
    assert_eq!(a.inspect(l.id).await.unwrap()[0]["state"], "dlq_pending");
    std::fs::write(file, snapshot).unwrap();
    h.eventually("both published", |_| a.metrics.success.get() == 2)
        .await;
    tx.send_replace(true);
    worker.await.unwrap().unwrap();
}

#[tokio::test]
async fn successful_journal_record_rejects_forged_failure() {
    let dir = tempfile::tempdir().unwrap();
    let h = fixture(&dir, true).await;
    fail(&h).await;
    assert_eq!(h.post(PATH, PROMPT).await.status, 202);
    h.eventually("success committed", |h| h.bus.acked().len() == 2)
        .await;
    let source = &h.bus.sent("image")[1];
    let id = RequestEnvelope::from_delivery(source).unwrap().id;
    let mut dead = h.bus.sent("failures").remove(0);
    dead.key = source.key.clone();
    dead.payload = serde_json::json!({"id":id,"source_topic":"image","partition":source.partition,
        "offset":source.offset,"reason":"http_status","status":503,"attempts":1})
    .to_string()
    .into();
    let l = Letter::parse(&dead, &h.config).unwrap();
    assert_eq!(
        service(&h, false).replay(&l, false).await.unwrap(),
        Decision::Unverified
    );
    assert_eq!(h.mock.calls(), 2);
}
