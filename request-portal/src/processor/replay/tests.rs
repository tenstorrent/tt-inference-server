// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

use super::*;
use crate::bus::memory::MemoryBus;
use crate::config::{Mode, loader::parse_with_env};
use crate::observability::metrics::Metrics;

const BASE: &str = "
version: 1
rabbitmq: {url_env: URL, exchange: test}
topics: { jobs: { upstream: media } }
upstreams: { media: { url: 'http://localhost:8000' } }
processor: { dead_letter_topic: failures, retry_journal_dir: /private/test }
";

fn config(extra: &str) -> Result<Config> {
    Ok(parse_with_env(
        &format!("{BASE}{extra}"),
        Path::new("test.yml"),
        Mode::Processor,
        &|_| None,
    )?)
}

#[test]
fn validate_opt_in() {
    let cfg = config("").unwrap();
    assert!(!cfg.dlq_replay.enabled);
    assert!(cfg.dlq_replay.idempotent_paths.is_empty());
    for setting in [
        "enabled: true",
        "max_replays: 0",
        "max_request_age: 0s",
        "concurrency: 0",
        "initial_backoff: 6m",
        "idempotent_paths: ['/foo/*']",
    ] {
        assert!(
            config(&format!("dlq_replay: {{ {setting} }}")).is_err(),
            "{setting}"
        );
    }
}

fn envelope() -> RequestEnvelope {
    RequestEnvelope {
        id: Uuid::now_v7(),
        method: http::Method::POST,
        path: "/demo".into(),
        query: None,
        route: None,
        job: None,
        deadline_ms: now_ms() + 60000,
        reply: ReplyAddress {
            instance: "original".into(),
            topic: "completions".into(),
        },
        headers: vec![(
            http::header::CONTENT_TYPE,
            "application/json".parse().unwrap(),
        )],
        body: r#"{"prompt":"private"}"#.into(),
    }
}

fn failure(id: Uuid) -> Failure {
    Failure {
        letter: Letter {
            id,
            source_topic: "jobs".into(),
            source_kind: "rabbitmq".into(),
            reason: "connect_error".into(),
            status: 502,
            attempts: 2,
        },
        chain: Chain {
            root: id,
            created_ms: now_ms(),
            deadline_ms: now_ms() + 60000,
            cycle: 0,
        },
        failed_ms: now_ms(),
        next: None,
        digest: None,
        published: false,
    }
}

#[test]
fn reject_ambiguous_failures_non_idempotent_and_credential_bearing_requests() {
    let mut env = envelope();
    let mut cfg = ReplayConfig::default();
    assert!(!allowed(&env, &cfg));
    cfg.idempotent_paths.push(env.path.clone());
    assert!(allowed(&env, &cfg));
    env.headers
        .push((http::header::AUTHORIZATION, "Bearer demo".parse().unwrap()));
    assert!(!allowed(&env, &cfg));
    env.headers.pop();
    env.query = Some("token=secret".into());
    assert!(!allowed(&env, &cfg));
    env.query = None;
    for body in ["", "broken", r#"{"async":false}"#] {
        env.body = body.into();
        assert!(!allowed(&env, &cfg));
    }
    let mut l = failure(env.id).letter;
    for (reason, status) in [
        ("http_status", 400),
        ("http_status", 401),
        ("attempt_outcome_unknown", 502),
        ("processor_panic", 502),
    ] {
        l.reason = reason.into();
        l.status = status;
        assert!(!l.transient());
    }
}

fn service(dir: &Path, bus: &MemoryBus) -> Replay {
    let mut cfg = config(
        "dlq_replay: {enabled: true, payload_dir: /private/payloads, idempotent_paths: [/demo]}",
    )
    .unwrap();
    cfg.dlq_replay.payload_dir = Some(dir.join("payloads"));
    std::fs::create_dir_all(dir.join("payloads")).unwrap();
    cfg.processor.retry_journal_dir = Some(dir.into());
    Replay::new(cfg, Arc::new(bus.clone()), &Metrics::new("test"))
}

#[tokio::test]
async fn missing_mismatched_expired_and_successful_are_terminal() {
    let dir = tempfile::tempdir().unwrap();
    let bus = MemoryBus::new("completions");
    let a = service(dir.path(), &bus);
    let mut env = envelope();
    let mut f = failure(env.id);
    f.chain.deadline_ms = env.deadline_ms;
    let j = Journal::open(dir.path().into(), env.id).await;
    j.save(State::Failed(f.clone())).await;
    assert_eq!(
        a.replay(&f.letter, false).await.unwrap(),
        Decision::SourceMissing
    );
    for (case, reason) in [
        Decision::SourceMismatch,
        Decision::Expired,
        Decision::Expired,
        Decision::Unverified,
    ]
    .into_iter()
    .enumerate()
    {
        let mut source = env.clone();
        if case == 0 {
            source.id = Uuid::now_v7();
        }
        if case == 1 {
            source.deadline_ms = now_ms() - 1;
        }
        if case == 2 {
            f.chain.created_ms -= 3600000;
        }
        f.chain.deadline_ms = source.deadline_ms;
        let rec = source.into_record("jobs".into(), f.chain.created_ms);
        let data = rabbit::encode(&rec.key, &rec.headers, rec.timestamp_ms, &rec.payload);
        f.digest = Some(Sha256::digest(&data).into());
        std::fs::write(
            dir.path()
                .join("payloads")
                .join(format!("{}.request", env.id)),
            data,
        )
        .unwrap();
        j.save(if case == 3 {
            State::Done
        } else {
            State::Failed(f.clone())
        })
        .await;
        assert_eq!(a.replay(&f.letter, false).await.unwrap(), reason);
    }
    assert!(bus.sent("jobs").is_empty());
    env.id = Uuid::now_v7();
    assert_eq!(
        a.replay(&failure(env.id).letter, false).await.unwrap(),
        Decision::Unverified
    );
}

#[tokio::test]
async fn restart_during_backoff_resumes_original_schedule() {
    let dir = tempfile::tempdir().unwrap();
    let bus = MemoryBus::new("completions");
    let mut f = failure(Uuid::now_v7());
    f.chain.cycle = 1;
    f.failed_ms -= 45000;
    let j = Journal::open(dir.path().into(), f.letter.id).await;
    j.save(State::Failed(f.clone())).await;
    drop(j);
    let first = service(dir.path(), &bus);
    let slots = tokio::sync::Semaphore::new(1);
    assert!(
        tokio::time::timeout(Duration::from_millis(15), first.process(&f.letter, &slots))
            .await
            .is_err()
    );
    drop(first);
    let second = service(dir.path(), &bus);
    let saved = second.check(&f.letter, true).await.unwrap().unwrap();
    assert!((10..=15).contains(&second.delay(&saved).as_secs()));
    assert!(bus.sent("jobs").is_empty());
}
