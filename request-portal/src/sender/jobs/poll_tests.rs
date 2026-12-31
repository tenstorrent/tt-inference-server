// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Exercise the actual HTTP sender over an in-memory connection. Script
//! processor replies so that timeouts and late arrivals are deterministic.
use super::*;
use crate::bus::{Bus, Consumer, memory::MemoryBus};
use crate::config::{Mode, loader::load_path_with_env};
use crate::envelope::{Outcome, key::POLL_OWNER};
use crate::observability::metrics::Metrics;
use hyper_util::rt::TokioIo;
use std::path::Path;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

struct TestPortal {
    sender: Arc<Sender>,
    reader: Arc<dyn Consumer>,
}

impl TestPortal {
    async fn new() -> Self {
        Self::with_delay(Duration::ZERO).await
    }

    async fn with_delay(delay: Duration) -> Self {
        Self::setup(delay, false).await.0
    }

    async fn setup(delay: Duration, rabbit: bool) -> (Self, MemoryBus) {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(if rabbit {
            "config/rabbitmq.yml"
        } else {
            "config/request-portal.yml"
        });
        let cfg = load_path_with_env(&path, Mode::Sender, &|_| None).unwrap();
        let bus = MemoryBus::new(&cfg.completions.topic, 1).queue_mode(rabbit);
        bus.delay_task_sends(delay);
        let sender = crate::sender::start(&cfg, &bus, &Metrics::new("test"), "sender")
            .await
            .unwrap()
            .sender;
        let jobs = sender.jobs.as_ref().unwrap();
        for who in ["a", "b"] {
            jobs.on_record(Some(Presence {
                processor: who.into(),
            }));
        }
        jobs.remember(("jobs".into(), "42".into()), "a");
        let reader = bus.job_calls(&jobs.topic, "a").await.unwrap();
        (Self { sender, reader }, bus)
    }

    fn request(&self, method: &str) -> tokio::task::JoinHandle<String> {
        self.request_path(method, "/v1/jobs/42")
    }

    fn request_path(&self, method: &str, path: &str) -> tokio::task::JoinHandle<String> {
        let (mut client, server) = tokio::io::duplex(8192);
        let sender = self.sender.clone();
        let req =
            format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        tokio::spawn(async move {
            let service = hyper::service::service_fn(|req| async {
                Ok::<_, std::convert::Infallible>(sender.serve(req).await)
            });
            let connection = hyper::server::conn::http1::Builder::new()
                .serve_connection(TokioIo::new(server), service);
            let read = async {
                client.write_all(req.as_bytes()).await.unwrap();
                let mut response = String::new();
                client.read_to_string(&mut response).await.unwrap();
                response
            };
            let (result, response) = tokio::join!(connection, read);
            result.unwrap();
            response
        })
    }

    async fn next(&self, owner: Option<&str>) -> Uuid {
        let d = tokio::time::timeout(Duration::from_secs(1), self.reader.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(d.headers.get_str(POLL_OWNER), owner);
        RequestEnvelope::from_delivery(&d).unwrap().id
    }

    fn answer(&self, id: Uuid, who: &str, verdict: Verdict) -> bool {
        self.sender.jobs.as_ref().unwrap().on_answer(Completion {
            id,
            reply_to: "sender".into(),
            outcome: Outcome::Ok,
            status: match verdict {
                Verdict::Owner => 200,
                Verdict::Denied => 403,
                _ => 404,
            },
            headers: vec![],
            body: Bytes::copy_from_slice(who.as_bytes()),
            queue_ms: None,
            exec_ms: None,
            attempts: 1,
            processor: who.into(),
            detail: None,
            verdict: Some(verdict),
        })
    }

    fn answer_list(&self, id: Uuid, who: &str, list: Option<&'static [u8]>) -> bool {
        let (outcome, status, body) = match list {
            Some(data) => (Outcome::Ok, 200, Bytes::from_static(data)),
            None => (Outcome::ResponseTooLarge, 502, Bytes::new()),
        };
        self.sender.jobs.as_ref().unwrap().on_answer(Completion {
            id,
            reply_to: "sender".into(),
            outcome,
            status,
            headers: vec![],
            body,
            queue_ms: None,
            exec_ms: None,
            attempts: 1,
            processor: who.into(),
            detail: None,
            verdict: Some(Verdict::List),
        })
    }
}

#[tokio::test(start_paused = true)]
async fn oversized_list_keeps_other_processors_jobs() {
    let p = TestPortal::new().await;
    let response = p.request_path("GET", "/v1/jobs");
    let id = p.next(None).await;
    assert!(p.answer_list(id, "a", None));
    assert!(p.answer_list(id, "b", Some(br#"[{"id":"42"}]"#)));
    let response = response.await.unwrap();
    assert!(response.starts_with("HTTP/1.1 200"));
    assert!(response.contains("x-portal-list-incomplete: 1\r\n"));
    assert!(response.ends_with(r#"[{"id":"42"}]"#));
}

#[tokio::test(start_paused = true)]
async fn all_oversized_lists_report_servers_unavailable() {
    let p = TestPortal::new().await;
    let response = p.request_path("GET", "/v1/jobs");
    let id = p.next(None).await;
    assert!(p.answer_list(id, "a", None));
    assert!(p.answer_list(id, "b", None));
    let response = response.await.unwrap();
    assert!(response.starts_with("HTTP/1.1 503"));
    assert!(response.contains("servers_unavailable"));
}

#[tokio::test(start_paused = true)]
async fn rabbit_cached_poll_skips_peers_then_broadcasts_after_timeout() {
    let (p, bus) = TestPortal::setup(Duration::ZERO, true).await;
    let topic = &p.sender.jobs.as_ref().unwrap().topic;
    let peer = bus.job_calls(topic, "b").await.unwrap();
    let response = p.request("GET");
    let direct = p.next(Some("a")).await;
    assert!(
        tokio::time::timeout(Duration::from_millis(1), peer.recv())
            .await
            .is_err()
    );
    let fallback = p.next(None).await;
    let copy = tokio::time::timeout(Duration::from_secs(1), peer.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(RequestEnvelope::from_delivery(&copy).unwrap().id, fallback);
    assert_ne!(direct, fallback);
    assert!(p.answer(fallback, "b", Verdict::Owner));
    assert!(response.await.unwrap().ends_with("b"));

    // The next status check must use the newly discovered owner.
    let response = p.request("GET");
    let d = tokio::time::timeout(Duration::from_secs(1), peer.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(d.headers.get_str(POLL_OWNER), Some("b"));
    assert!(p.answer(
        RequestEnvelope::from_delivery(&d).unwrap().id,
        "b",
        Verdict::Owner
    ));
    assert!(response.await.unwrap().ends_with("b"));
    assert!(
        tokio::time::timeout(Duration::from_millis(1), p.reader.recv())
            .await
            .is_err()
    );
}

#[tokio::test(start_paused = true)]
async fn late_answer_cannot_complete_rediscovery() {
    let p = TestPortal::new().await;
    let response = p.request("GET");
    let first = p.next(Some("a")).await;
    let retry = p.next(None).await;
    assert_ne!(first, retry);
    assert!(!p.answer(first, "a", Verdict::Owner));
    assert!(p.answer(retry, "b", Verdict::Owner));
    assert!(response.await.unwrap().ends_with("b"));
    let fresh = p.request("GET");
    assert!(p.answer(p.next(Some("b")).await, "b", Verdict::Owner));
    assert!(fresh.await.unwrap().ends_with("b"));
    let cache = &p.sender.jobs.as_ref().unwrap().cache;
    assert_eq!(cache.hit.get(), 2);
    assert_eq!(cache.fallback.get(), 1);
    assert_eq!(cache.eviction.get(), 0);
    assert_eq!(p.sender.parked(), 0);
}

#[tokio::test(start_paused = true)]
async fn denial_is_final_and_does_not_broadcast() {
    let p = TestPortal::new().await;
    let response = p.request("GET");
    assert!(p.answer(p.next(Some("a")).await, "a", Verdict::Denied));
    assert!(response.await.unwrap().starts_with("HTTP/1.1 403"));
    assert_eq!(p.sender.parked(), 0);
    assert!(
        tokio::time::timeout(Duration::from_millis(1), p.reader.recv())
            .await
            .is_err()
    );
}

#[tokio::test(start_paused = true)]
async fn rabbit_mutation_timeout_never_republishes_the_operation() {
    for (method, path) in [("DELETE", "/v1/jobs/42"), ("POST", "/v1/jobs/42/cancel")] {
        let (p, bus) = TestPortal::setup(Duration::ZERO, true).await;
        let response = p.request_path(method, path);
        let id = p.next(Some("a")).await;
        tokio::time::advance(Duration::from_millis(500)).await;
        assert!(!response.is_finished());
        let result = response.await.unwrap();
        assert!(result.starts_with("HTTP/1.1 504"), "{result}");
        assert!(result.contains("job_outcome_unknown"));
        assert!(!p.answer(id, "a", Verdict::Owner));
        assert_eq!(bus.sent("request-portal.jobs").len(), 1);
    }
}

#[tokio::test(start_paused = true)]
async fn rabbit_mutation_rediscovery_requires_a_negative_probe() {
    for verdict in [Verdict::NotMine, Verdict::Unknown, Verdict::Denied] {
        let (p, bus) = TestPortal::setup(Duration::ZERO, true).await;
        let response = p.request_path("POST", "/v1/jobs/42/cancel");
        let id = p.next(Some("a")).await;
        assert!(p.answer(id, "a", verdict));
        if verdict == Verdict::Denied {
            assert!(response.await.unwrap().starts_with("HTTP/1.1 403"));
            assert_eq!(bus.sent("request-portal.jobs").len(), 1);
        } else {
            let discovery = p.next(None).await;
            assert_ne!(discovery, id);
            assert!(p.answer(discovery, "b", Verdict::Owner));
            assert!(response.await.unwrap().ends_with("b"));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn rabbit_download_can_wait_beyond_poll_timeout_and_rediscover() {
    let (p, _) = TestPortal::setup(Duration::ZERO, true).await;
    let response = p.request_path("GET", "/v1/jobs/42/content/0");
    let original = p.next(Some("a")).await;
    tokio::time::advance(Duration::from_millis(500)).await;
    assert!(p.answer(original, "a", Verdict::NotMine));
    assert!(p.answer(p.next(None).await, "b", Verdict::Owner));
    assert!(response.await.unwrap().ends_with("b"));
}

#[tokio::test(start_paused = true)]
async fn kafka_cached_status_never_targets_a_delete() {
    let p = TestPortal::new().await;
    let response = p.request("DELETE");
    let id = p.next(None).await;
    assert!(p.answer(id, "b", Verdict::Owner));
    assert!(response.await.unwrap().ends_with("b"));
}

#[tokio::test(start_paused = true)]
async fn cold_poll_stops_on_close() {
    let p = TestPortal::new().await;
    p.sender
        .jobs
        .as_ref()
        .unwrap()
        .roster
        .lock()
        .unwrap()
        .owners
        .clear();
    let response = p.request("GET");
    p.next(None).await;
    p.sender.start_draining();
    p.sender.close();
    assert!(response.await.unwrap().contains("shutting_down"));
    assert_eq!(p.sender.parked(), 0);
}

#[tokio::test(start_paused = true)]
async fn closing_sender_does_not_restart_a_parked_poll() {
    let p = TestPortal::new().await;
    let response = p.request("GET");
    p.next(Some("a")).await;
    p.sender.start_draining();
    p.sender.close();
    let started = tokio::time::Instant::now();
    let extra = tokio::time::timeout(Duration::from_millis(1), p.reader.recv())
        .await
        .is_ok();
    let result = response.await.unwrap();
    assert!(
        !extra && result.contains("shutting_down"),
        "extra={extra} elapsed={:?} response={result}",
        started.elapsed()
    );
    assert_eq!(p.sender.parked(), 0);
}

#[tokio::test(start_paused = true)]
async fn simultaneous_cold_polls_share_only_the_owner() {
    let p = TestPortal::new().await;
    let jobs = p.sender.jobs.as_ref().unwrap();
    jobs.roster.lock().unwrap().owners.clear();
    let leader = p.request("GET");
    let id = p.next(None).await;
    let followers: Vec<_> = (0..7).map(|_| p.request("GET")).collect();
    for _ in 0..100 {
        if jobs.cache.coalesced.get() == 7 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(jobs.cache.coalesced.get(), 7);
    assert_eq!(jobs.cache.miss.get(), 8);
    assert!(p.answer(id, "b", Verdict::Owner));
    assert!(leader.await.unwrap().ends_with("b"));
    for _ in 0..7 {
        assert!(p.answer(p.next(Some("b")).await, "b", Verdict::Denied));
    }
    for response in followers {
        assert!(response.await.unwrap().starts_with("HTTP/1.1 403"));
    }
    assert_eq!(jobs.cache.size.get(), 1);
    assert!(jobs.roster.lock().unwrap().flights.is_empty());
    assert_eq!(p.sender.parked(), 0);
}

#[tokio::test(start_paused = true)]
async fn cancelled_leader_releases_waiting_poll() {
    let p = TestPortal::new().await;
    let jobs = p.sender.jobs.as_ref().unwrap();
    jobs.roster.lock().unwrap().owners.clear();
    let leader = p.request("GET");
    p.next(None).await;
    let follower = p.request("GET");
    for _ in 0..100 {
        if jobs.cache.coalesced.get() == 1 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(jobs.cache.coalesced.get(), 1);
    leader.abort();
    assert!(p.answer(p.next(None).await, "a", Verdict::Owner));
    assert!(follower.await.unwrap().ends_with("a"));
    assert_eq!(p.sender.parked(), 0);
}

#[tokio::test]
async fn delayed_publish_with_prompt_owner() {
    let mut duplicates = Vec::new();
    for delay in [10, 50, 120, 150] {
        let p = TestPortal::with_delay(Duration::from_millis(delay)).await;
        let response = p.request("GET");
        let id = p.next(Some("a")).await;
        tokio::time::sleep(Duration::from_millis(5)).await;
        let matched = p.answer(id, "a", Verdict::Owner);
        let extra = tokio::time::timeout(Duration::from_millis(200), p.reader.recv()).await;
        if let Ok(Ok(d)) = &extra {
            let retry = RequestEnvelope::from_delivery(d).unwrap();
            p.answer(retry.id, "a", Verdict::Owner);
        }
        assert!(response.await.unwrap().ends_with("a"));
        if !matched || extra.is_ok() {
            duplicates.push(delay);
        }
    }
    assert!(
        duplicates.is_empty(),
        "unnecessary rediscovery at publish delays (ms): {duplicates:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn timeout_preserves_hint_but_negative_answer_evicts_it() {
    for verdict in [Verdict::NotMine, Verdict::Unknown] {
        let p = TestPortal::new().await;
        let jobs = p.sender.jobs.as_ref().unwrap();
        let key = ("jobs".into(), "42".into());
        let first = p.request("GET");
        p.next(Some("a")).await;
        tokio::time::advance(Duration::from_millis(150)).await;
        assert_eq!(jobs.cache.fallback.get(), 0);
        let retry = p.next(None).await;
        assert_eq!(jobs.owner(&key).as_deref(), Some("a"));
        assert!(p.answer(retry, "a", Verdict::Owner));
        first.await.unwrap();
        let second = p.request("GET");
        assert!(p.answer(p.next(Some("a")).await, "a", verdict));
        let retry = p.next(None).await;
        assert!(jobs.owner(&key).is_none());
        assert!(p.answer(retry, "b", Verdict::Owner));
        assert!(second.await.unwrap().ends_with("b"));
    }
}

#[tokio::test(start_paused = true)]
async fn discovery_waits_for_a_joining_owner() {
    let p = TestPortal::new().await;
    let jobs = p.sender.jobs.as_ref().unwrap();
    jobs.settled_at.set(Instant::now()).unwrap();
    let response = p.request_path("GET", "/v1/jobs/other");
    let id = p.next(None).await;
    jobs.on_record(Some(Presence {
        processor: "c".into(),
    }));
    assert!(p.answer(id, "a", Verdict::NotMine));
    assert!(p.answer(id, "b", Verdict::NotMine));
    assert!(p.answer(id, "c", Verdict::Owner));
    assert!(response.await.unwrap().ends_with("c"));
}

#[tokio::test(start_paused = true)]
async fn rabbit_download_uses_the_full_deadline_without_a_second_transfer() {
    for finish in [true, false] {
        let (p, bus) = TestPortal::setup(Duration::ZERO, true).await;
        let response = p.request_path("GET", "/v1/jobs/42/content/0");
        let direct = p.next(Some("a")).await;
        tokio::time::advance(Duration::from_secs(20)).await;
        tokio::task::yield_now().await;
        if finish {
            assert!(p.answer(direct, "a", Verdict::Owner));
            assert!(response.await.unwrap().ends_with("a"));
        } else {
            assert!(response.await.unwrap().starts_with("HTTP/1.1 504"));
        }
        assert_eq!(bus.sent("request-portal.jobs").len(), 1);
    }
}

#[tokio::test(start_paused = true)]
async fn rabbit_unbound_owner_allows_immediate_discovery_for_mutations() {
    for (method, path) in [("DELETE", "/v1/jobs/42"), ("POST", "/v1/jobs/42/cancel")] {
        let (mut p, bus) = TestPortal::setup(Duration::ZERO, true).await;
        // A's exclusive queue disappeared while its heartbeat was still fresh.
        p.reader = bus.job_calls("request-portal.jobs", "b").await.unwrap();
        let response = p.request_path(method, path);
        let discovery = p.next(None).await;
        assert!(p.answer(discovery, "b", Verdict::Owner));
        assert!(response.await.unwrap().ends_with("b"));
    }
}

#[tokio::test(start_paused = true)]
async fn rabbit_missing_confirmation_is_not_a_routing_miss() {
    let (p, bus) = TestPortal::setup(Duration::ZERO, true).await;
    bus.fail_next_sends(1, crate::bus::SendError::Failed("connection lost".into()));
    let result = p.request("DELETE").await.unwrap();
    assert!(result.starts_with("HTTP/1.1 503"));
    assert!(bus.sent("request-portal.jobs").is_empty());
}
