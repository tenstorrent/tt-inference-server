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
    let payload = dir.path().join("payloads");
    std::fs::DirBuilder::new().create(&payload).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&payload, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    setup(dir, recover, &payload, None).await
}

async fn setup(
    dir: &tempfile::TempDir,
    recover: bool,
    payload: &std::path::Path,
    depth: Option<Arc<AtomicUsize>>,
) -> Harness {
    let journal = dir.path().join("journal");
    std::fs::create_dir(&journal).unwrap();
    let count = AtomicUsize::new(0);
    let probes = depth.is_some();
    let script = move |req: &common::Seen| {
        if req.target == "/tt-liveness" {
            return Answer::ok(
                serde_json::json!({"model_ready":true,"queue_size":depth.as_ref().unwrap().load(Ordering::SeqCst)})
                    .to_string(),
            );
        }
        if req.target == "/v1/jobs/job-1" {
            return Answer::ok(r#"{"status":"completed"}"#);
        }
        if count.fetch_add(1, Ordering::Relaxed) == 0 || !recover {
            Answer::status(503, "unavailable")
        } else {
            Answer::status(202, r#"{"id":"job-1","prompt":"secret-reply"}"#)
        }
    };
    let mock = if probes {
        MockInference::with_probes(script).await
    } else {
        MockInference::start(script).await
    };
    let settings = format!(
        "{{admin_listen: null, dead_letter_topic: failures, retry_journal_dir: '{}'}}
dlq_replay:
  idempotent_paths: [{PATH}]
  initial_backoff: 20ms
  max_replays: 1",
        journal.display()
    );
    let settings = format!("{settings}\n  payload_dir: '{}'", payload.display());
    Harness::builder()
        .processor(&settings)
        .topics("{ image: { upstream: mock, retry: { max_attempts: 1 } } }")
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
    for entry in std::fs::read_dir(dir.path().join("journal")).unwrap() {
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
    let path = dir.path().join("journal").join(l.id.to_string());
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
    assert!(h.bus.acked().iter().any(|(t, _)| t == "failures"));
}

#[tokio::test]
async fn pending_record_does_not_block_an_unrelated_replay() {
    let dir = tempfile::tempdir().unwrap();
    let h = fixture(&dir, false).await;
    let l = fail(&h).await;
    let file = dir.path().join("journal").join(l.id.to_string());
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
    dead.payload = serde_json::json!({"id":id,"source_topic":"image","source_kind":"rabbitmq",
        "reason":"http_status","status":503,"attempts":1})
    .to_string()
    .into();
    let l = Letter::parse(&dead, &h.config).unwrap();
    assert_eq!(
        service(&h, false).replay(&l, false).await.unwrap(),
        Decision::Unverified
    );
    assert_eq!(h.mock.calls(), 2);
}

#[tokio::test]
async fn rabbitmq_recovery_without_offsets() {
    for automatic in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let payload = tempfile::tempdir().unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(payload.path(), std::fs::Permissions::from_mode(0o700))
                .unwrap();
        }
        let depth = Arc::new(AtomicUsize::new(0));
        let h = setup(&dir, true, payload.path(), Some(depth.clone())).await;
        let l = fail(&h).await;
        let meta =
            std::fs::read_to_string(dir.path().join("journal").join(format!("{}.letter", l.id)))
                .unwrap();
        assert!(meta.contains("rabbitmq"));
        for sensitive in ["offset", "partition", "private-content", "authorization"] {
            assert!(!meta.contains(sensitive));
        }
        let file = payload.path().join(format!("{}.request", l.id));
        let data = std::fs::read(&file).unwrap();
        let a = service(&h, automatic);
        std::fs::remove_file(&file).unwrap();
        assert_eq!(a.replay(&l, false).await.unwrap(), Decision::SourceMissing);
        std::fs::write(&file, b"damaged").unwrap();
        assert_eq!(a.replay(&l, false).await.unwrap(), Decision::SourceMismatch);
        std::fs::write(&file, data).unwrap();
        assert_eq!(a.replay(&l, true).await.unwrap(), Decision::Eligible);
        assert_eq!(h.bus.sent("image").len(), 1);
        // No explicit threshold: RabbitMQ defaults to checking for zero.
        depth.store(1, Ordering::SeqCst);
        let before = h.mock.calls();
        h.eventually("busy probe", |h| h.mock.calls() >= before + 2)
            .await;
        let wait_for_capacity = async {
            let before = h.mock.calls();
            h.eventually("replay remains ready while upstream is busy", |h| {
                h.bus.backlog("image") == 1 && h.mock.calls() >= before + 2
            })
            .await;
            assert_eq!(
                h.mock
                    .seen()
                    .iter()
                    .filter(|r| r.method == http::Method::POST)
                    .count(),
                1
            );
            depth.store(0, Ordering::SeqCst);
        };
        if automatic {
            let (tx, rx) = watch::channel(false);
            let worker = tokio::spawn(a.clone().worker(rx));
            wait_for_capacity.await;
            h.eventually("worker and processor ack", |h| h.bus.acked().len() == 3)
                .await;
            tx.send_replace(true);
            worker.await.unwrap().unwrap();
        } else {
            assert!(matches!(
                a.replay(&l, false).await.unwrap(),
                Decision::Published(_)
            ));
            wait_for_capacity.await;
            h.eventually("processor ack", |h| h.bus.acked().len() == 2)
                .await;
        }
        assert!(matches!(
            a.replay(&l, false).await.unwrap(),
            Decision::Duplicate(_)
        ));
        let requests = h.bus.sent("image");
        assert_eq!(requests.len(), 2);
        assert!(
            requests
                .iter()
                .all(|r| r.headers.get("tt-reply-partition").is_none())
        );
        assert_eq!(h.bus.sent(&h.config.completions.topic).len(), 1);
        assert_eq!(a.inspect(l.id).await.unwrap()[1]["job_id"], "job-1");
    }
}

/// Use a disposable vhost. Durable queues and exchange survive this test.
#[tokio::test]
#[ignore = "requires explicit permission and an isolated mTLS RabbitMQ vhost"]
async fn staging_rabbitmq_recovery() -> anyhow::Result<()> {
    use request_portal::{
        bus::rabbit::RabbitBus,
        config::{Mode, loader::parse_str},
        envelope::{Completion, ReplyAddress},
        lifecycle::now_ms,
        processor::Processor,
    };
    use uuid::Uuid;
    let prefix = format!("test-{}", Uuid::now_v7());
    let depth = Arc::new(AtomicUsize::new(1));
    let busy = depth.clone();
    let count = Arc::new(AtomicUsize::new(0));
    let submits = count.clone();
    let mock = MockInference::with_probes(move |req| {
        if req.target == "/tt-liveness" {
            return Answer::ok(
                serde_json::json!({"model_ready":true,"queue_size":busy.load(Ordering::SeqCst)})
                    .to_string(),
            );
        }
        if submits.fetch_add(1, Ordering::SeqCst) == 0 {
            Answer::status(503, "busy")
        } else {
            Answer::status(202, r#"{"id":"recovered"}"#)
        }
    })
    .await;
    let journal = tempfile::tempdir()?;
    let payload = tempfile::tempdir()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(payload.path(), std::fs::Permissions::from_mode(0o700))?;
    }
    let cfg = parse_str(
        &format!(
            r#"
version: 1
rabbitmq:
  exchange: {prefix}
  max_message_size: 64KiB
  url_env: REQUEST_PORTAL_TEST_AMQPS_URL
  tls:
    ca_file: ${{REQUEST_PORTAL_TEST_AMQP_CA}}
    cert_file: ${{REQUEST_PORTAL_TEST_AMQP_CERT}}
    key_file: ${{REQUEST_PORTAL_TEST_AMQP_KEY}}
topics:
  {prefix}.tasks: {{ upstream: mock, retry: {{ max_attempts: 1 }} }}
upstreams:
  mock: {{ url: '{}' }}
completions: {{ topic: {prefix}.replies }}
processor:
  dead_letter_topic: {prefix}.dead
  retry_journal_dir: '{}'
dlq_replay:
  enabled: true
  initial_backoff: 100ms
  payload_dir: '{}'
  idempotent_paths: [{PATH}]
"#,
            mock.url(),
            journal.path().display(),
            payload.path().display()
        ),
        Mode::Processor,
    )?;
    let bus = RabbitBus::connect(&cfg).await?;
    bus.topology(true).await?;
    let reply = ReplyAddress {
        topic: cfg.completions.topic.as_str().into(),
        instance: "synthetic".into(),
    };
    let replies = bus.completions(&reply).await?;
    let processor = Processor::start(
        &cfg,
        bus.clone(),
        &Metrics::new("processor"),
        "synthetic",
        None,
    )
    .await?;
    let replay = Arc::new(Replay::new(
        cfg.clone(),
        bus.clone(),
        &Metrics::new("worker"),
    ));
    let (tx, rx) = watch::channel(false);
    let worker = tokio::spawn(replay.clone().worker(rx.clone()));
    let proc = tokio::spawn(async move { processor.run(rx).await });
    let id = Uuid::now_v7();
    let env = RequestEnvelope {
        id,
        method: http::Method::POST,
        path: PATH.into(),
        query: None,
        route: None,
        job: None,
        deadline_ms: now_ms() + 60000,
        reply,
        headers: vec![(http::header::CONTENT_TYPE, "application/json".parse()?)],
        body: PROMPT.into(),
    };
    let task = env.into_record(format!("{prefix}.tasks").into(), now_ms());
    // The body fits exactly, but framing pushes it over the configured limit.
    // The next publish must still succeed on the same channel.
    let mut oversized = task.clone();
    oversized.payload = vec![0; 64 * 1024].into();
    let publisher = bus.producer();
    assert!(matches!(
        publisher.send(oversized).await,
        Err(SendError::TooLarge)
    ));
    publisher.send(task).await?;
    // A second channel can still get the same ready task while the first
    // processor has no local capacity. Close without ACK to test redelivery.
    let before = mock.calls();
    tokio::time::timeout(Duration::from_secs(5), async {
        while mock.calls() < before + 2 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await?;
    assert_eq!(count.load(Ordering::SeqCst), 0);
    let other = bus.tasks(&format!("{prefix}.tasks"), 1).await?;
    let held = other
        .poll_task()
        .await?
        .expect("busy processor left request ready");
    assert_eq!(held.key.as_deref(), Some(id.to_string().as_bytes()));
    other.close().await;
    depth.store(0, Ordering::SeqCst);
    let response = tokio::time::timeout(Duration::from_secs(15), replies.recv()).await??;
    assert_eq!(Completion::from_delivery(&response)?.status, 503);
    tokio::time::timeout(Duration::from_secs(30), async {
        while replay.inspect(id).await.unwrap()[1]["job_id"] != "recovered" {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await?;
    tx.send_replace(true);
    worker.await??;
    proc.await??;
    assert_eq!(count.load(Ordering::SeqCst), 2);
    Ok(())
}
