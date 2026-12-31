// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! What happens when things are slow, busy, absent or concurrent: retries,
//! timeouts, expiry, backpressure, correlation under load, shared reply
//! reply routing, lanes and shutdown.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use common::{Answer, Harness, MockInference, send, upload};
use http::StatusCode;
use request_portal::bus::{Bus as _, Headers, OutRecord, SendError};
use request_portal::envelope::{Completion, Outcome};
use tokio::task::JoinSet;

#[tokio::test]
async fn a_busy_inference_server_is_retried_until_it_accepts() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let seen = attempts.clone();
    let mock = MockInference::start(move |_| {
        if seen.fetch_add(1, Ordering::SeqCst) < 2 {
            Answer::status(503, r#"{"detail":"busy"}"#).header("retry-after", "0")
        } else {
            Answer::ok("done")
        }
    })
    .await;
    let h = Harness::builder()
        .mock(mock)
        .topics(
            "{ image: { upstream: mock, retry: { initial_backoff: 10ms, max_backoff: 50ms } } }",
        )
        .start()
        .await;

    let r = h.post("/x", "1").await;

    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(r.text(), "done", "the caller never saw the 503s");
    assert_eq!(h.mock.calls(), 3);
    assert_eq!(
        h.metric(r#"portal_processor_retries_total{reason="status",topic="image"}"#),
        Some(2.0)
    );
}

#[tokio::test]
async fn a_server_that_stays_busy_has_its_last_answer_relayed() {
    let mock = MockInference::start(|_| Answer::status(503, r#"{"detail":"still busy"}"#)).await;
    let h = Harness::builder()
        .mock(mock)
        .topics("{ image: { upstream: mock, retry: { max_attempts: 3, initial_backoff: 5ms, max_backoff: 10ms } } }")
        .start()
        .await;

    let r = h.post("/x", "1").await;

    assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        r.json()["detail"],
        "still busy",
        "the server's own answer, not a portal error"
    );
    assert_eq!(h.mock.calls(), 3, "exactly max_attempts");
}

#[tokio::test]
async fn a_retry_after_longer_than_max_backoff_is_waited_out_in_full() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let seen = attempts.clone();
    let mock = MockInference::start(move |_| {
        if seen.fetch_add(1, Ordering::SeqCst) == 0 {
            Answer::status(503, r#"{"detail":"busy"}"#).header("retry-after", "1")
        } else {
            Answer::ok("done")
        }
    })
    .await;
    let h = Harness::builder()
        .mock(mock)
        .topics(
            "{ image: { upstream: mock, retry: { initial_backoff: 10ms, max_backoff: 50ms } } }",
        )
        .start()
        .await;

    let started = Instant::now();
    let r = h.post("/x", "1").await;

    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(h.mock.calls(), 2);
    assert!(
        started.elapsed() >= Duration::from_millis(950),
        "the server asked for a second and max_backoff is 50ms: {:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn a_retry_after_that_does_not_fit_before_the_deadline_is_not_waited_for() {
    let mock = MockInference::start(|_| {
        Answer::status(503, r#"{"detail":"busy"}"#).header("retry-after", "3600")
    })
    .await;
    let h = Harness::builder()
        .mock(mock)
        .topics(
            "{ image: { upstream: mock, retry: { initial_backoff: 10ms, max_backoff: 50ms } } }",
        )
        .sender("{ request_timeout: 3s, admin_listen: null }")
        .start()
        .await;

    let started = Instant::now();
    let r = h.post("/x", "1").await;

    assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(r.json()["detail"], "busy", "the server's own answer");
    assert_eq!(h.mock.calls(), 1, "no retry that could not complete");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "relayed at once, not after the 3s deadline: {:?}",
        started.elapsed()
    );
}

// Pass the worker's readiness check, then refuse the actual HTTP submission.
async fn refused_after_probe(builder: common::HarnessBuilder) -> (Harness, common::Reply) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let h = builder
        .upstreams(&format!(
            "{{ mock: {{ url: 'http://{}', connect_timeout: 200ms }} }}",
            listener.local_addr().unwrap()
        ))
        .start()
        .await;
    let (reply, ()) = tokio::join!(h.post("/x", "1"), async {
        let (mut stream, _) = listener.accept().await.unwrap();
        drop(listener);
        let mut request = Vec::new();
        while !request.ends_with(b"\r\n\r\n") {
            request.push(stream.read_u8().await.unwrap());
        }
        assert!(request.starts_with(b"GET /tt-liveness "));
        h.eventually("submission queued", |h| h.bus.backlog("image") == 1)
            .await;
        let ready = r#"{"model_ready":true,"queue_size":0}"#;
        stream
            .write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{ready}",
                    ready.len()
                )
                .as_bytes(),
            )
            .await
            .unwrap();
    });
    (h, reply)
}

#[tokio::test]
async fn an_unreachable_inference_server_is_a_502_after_the_connection_retries() {
    let (h,r) = refused_after_probe(Harness::builder()
        .topics("{ image: { upstream: mock, retry: { max_attempts: 3, initial_backoff: 5ms, max_backoff: 10ms } } }")
    ).await;

    assert_eq!(r.status, StatusCode::BAD_GATEWAY);
    assert_eq!(r.json()["error"]["code"], "upstream_unreachable");
    assert!(
        r.json()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("connect")
    );
    assert_eq!(
        h.metric(r#"portal_processor_retries_total{reason="connect",topic="image"}"#),
        Some(2.0)
    );
    assert_eq!(
        h.metric(r#"portal_processor_tasks_total{result="upstream_unreachable",topic="image"}"#),
        Some(1.0)
    );
}

#[tokio::test]
async fn a_slow_inference_server_is_cut_off_and_not_retried() {
    let mock = MockInference::start(|_| Answer::ok("late").delay(Duration::from_secs(3))).await;
    let h = Harness::builder()
        .mock(mock)
        .topics("{ image: { upstream: mock, request_timeout: 200ms } }")
        .start()
        .await;

    let started = Instant::now();
    let r = h.post("/x", "1").await;

    assert_eq!(r.status, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(r.json()["error"]["code"], "upstream_timeout");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(
        h.mock.calls(),
        1,
        "a request that may be running is never repeated"
    );
}

#[tokio::test]
async fn with_no_processor_the_caller_times_out_and_nothing_stays_registered() {
    let h = Harness::builder()
        .processors(0)
        .sender("{ request_timeout: 300ms, admin_listen: null }")
        .start()
        .await;

    let r = h.post("/x", "1").await;

    assert_eq!(r.status, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(r.json()["error"]["code"], "timeout");
    assert_eq!(h.sender.parked(), 0, "the waiter removed itself");
    assert_eq!(
        h.bus.backlog("image"),
        1,
        "the task is still queued, for whenever a processor appears"
    );
    assert_eq!(
        h.metric(r#"portal_sender_rejections_total{reason="timeout"}"#),
        Some(1.0)
    );
}

#[tokio::test]
async fn tasks_whose_caller_has_gone_are_skipped_not_run() {
    let mut h = Harness::builder()
        .processors(0)
        .sender("{ request_timeout: 200ms, admin_listen: null }")
        .start()
        .await;
    assert_eq!(h.post("/x", "1").await.status, StatusCode::GATEWAY_TIMEOUT);

    // The processor starts late and finds a request nobody is waiting for.
    h.start_processor(None).await;
    h.eventually("the stale task to be skipped", |h| {
        h.metric(r#"portal_processor_tasks_total{result="expired",topic="image"}"#) == Some(1.0)
    })
    .await;

    assert_eq!(
        h.mock.calls(),
        0,
        "no inference time spent on an abandoned request"
    );
    h.eventually("the stale task to be acknowledged", |h| {
        h.bus.acked().len() == 1
    })
    .await;
}

#[tokio::test]
async fn a_topic_never_runs_more_tasks_at_once_than_its_concurrency() {
    let mock = MockInference::start(|_| Answer::ok("ok").delay(Duration::from_millis(100))).await;
    let h = Harness::builder()
        .mock(mock)
        .upstreams("{ mock: {url: '{mock}', additional_urls: ['{mock}/b','{mock}/c','{mock}/d']} }")
        .topics("{ image: { upstream: mock, concurrency: 3 } }")
        .start()
        .await;

    let mut set = JoinSet::new();
    for i in 0..20 {
        let base = h.base.clone();
        set.spawn(async move { send(&base, "POST", "/x", &[], format!("{i}")).await.status });
    }
    while let Some(status) = set.join_next().await {
        assert_eq!(status.unwrap(), StatusCode::OK);
    }

    let max = h.mock.max_concurrent.load(Ordering::SeqCst);
    assert!(max <= 3, "ran {max} at once with concurrency 3");
    assert!(max >= 2, "but did use the slots: {max}");
    assert_eq!(h.mock.calls(), 20);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn thousands_of_concurrent_requests_each_get_their_own_answer() {
    const N: usize = 3000;
    let h = Harness::builder()
        .routes("[ { name: all, topic: image } ]")
        .topics("{ image: { upstream: mock, concurrency: 128 } }")
        .processors(2)
        .start()
        .await;

    let window = Arc::new(tokio::sync::Semaphore::new(300));
    let mut set = JoinSet::new();
    for i in 0..N {
        let (base, window) = (h.base.clone(), window.clone());
        set.spawn(async move {
            let _slot = window.acquire().await.unwrap();
            let body = format!("request-{i}-{}", "x".repeat(i % 97));
            let r = send(&base, "POST", "/x", &[], body.clone()).await;
            (r.status, r.text() == body)
        });
    }
    let mut mixed_up = 0;
    while let Some(done) = set.join_next().await {
        let (status, own) = done.unwrap();
        assert_eq!(status, StatusCode::OK);
        mixed_up += usize::from(!own);
    }

    assert_eq!(mixed_up, 0, "a response went to the wrong request");
    assert_eq!(h.sender.parked(), 0);
    assert_eq!(
        h.metric(r#"portal_sender_requests_total{class="2xx",route="all"}"#),
        Some(N as f64)
    );
    assert_eq!(
        h.metric(r#"portal_sender_completions_total{result="matched"}"#),
        Some(N as f64)
    );
    assert_eq!(h.mock.calls(), N, "each ran exactly once");
    h.eventually("every task to be acknowledged", |h| {
        h.bus.acked().len() == N
    })
    .await;
}

#[tokio::test]
async fn senders_only_see_their_own_completions() {
    let mut h = Harness::builder()
        .sender("{ request_timeout: 10s, admin_listen: null }")
        .start()
        .await;
    let other = h.add_sender("sender-b").await;
    assert_ne!(h.sender.reply().instance, other.sender.reply().instance);

    let mut set = JoinSet::new();
    for i in 0..100 {
        let base = if i % 2 == 0 {
            h.base.clone()
        } else {
            other.base.clone()
        };
        set.spawn(async move {
            let body = format!("body-{i}");
            let r = send(&base, "POST", "/x", &[], body.clone()).await;
            (r.status, r.text() == body)
        });
    }
    while let Some(done) = set.join_next().await {
        let (status, own) = done.unwrap();
        assert_eq!(status, StatusCode::OK);
        assert!(own, "a response crossed over to the other sender");
    }

    for metrics in [&h.metrics, &other.metrics] {
        assert!(
            !metrics
                .render()
                .contains(r#"portal_sender_completions_total{result="foreign"}"#)
        );
    }
    assert_eq!((h.sender.parked(), other.sender.parked()), (0, 0));
}

#[tokio::test]
async fn parked_requests_finish_when_the_sender_is_told_to_shut_down() {
    let mock =
        MockInference::start(|_| Answer::ok("finished").delay(Duration::from_millis(400))).await;
    let mut h = Harness::builder().mock(mock).start().await;

    let base = h.base.clone();
    let parked = tokio::spawn(async move { send(&base, "POST", "/x", &[], "1").await });
    h.eventually("the request to be parked", |h| h.sender.parked() == 1)
        .await;

    h.shutdown_sender().await;

    let r = parked.await.unwrap();
    assert_eq!(
        r.status,
        StatusCode::OK,
        "a draining sender still delivers what it accepted"
    );
    assert_eq!(r.text(), "finished");
}

#[tokio::test]
async fn a_stopping_processor_finishes_its_running_task_and_leaves_the_rest_queued() {
    let mock = MockInference::start(|_| Answer::ok("done").delay(Duration::from_millis(300))).await;
    let mut h = Harness::builder()
        .mock(mock)
        .topics("{ image: { upstream: mock, concurrency: 1 } }")
        .start()
        .await;

    let (a, b) = (h.base.clone(), h.base.clone());
    let first = tokio::spawn(async move { send(&a, "POST", "/x", &[], "first").await });
    h.eventually("the first task to start", |h| h.mock.calls() == 1)
        .await;
    let second = tokio::spawn(async move { send(&b, "POST", "/x", &[], "second").await });
    h.eventually("the second to be queued", |h| {
        h.bus.sent("image").len() == 2
    })
    .await;

    h.shutdown_processors().await;

    assert_eq!(
        first.await.unwrap().status,
        StatusCode::OK,
        "the running task was allowed to finish"
    );
    assert_eq!(h.bus.acked().len(), 1, "and only it was acknowledged");
    assert_eq!(
        h.bus.backlog("image"),
        1,
        "the other is still queued, for the next processor"
    );
    assert_eq!(h.mock.calls(), 1);
    second.abort();
}

#[tokio::test]
async fn a_priority_lane_is_not_held_up_by_a_backlog_in_the_normal_lane() {
    let mock = MockInference::start(|req| {
        if req.target.starts_with("/slow") {
            Answer::ok("slow").delay(Duration::from_millis(300))
        } else {
            Answer::ok("fast")
        }
    })
    .await;
    let h = Harness::builder()
        .mock(mock)
        .topics("{ image: { upstream: mock, concurrency: 1 }, image-priority: { upstream: mock, concurrency: 2 } }")
        .routes("[ { match: { path: '/fast/**' }, topic: image-priority }, { topic: image } ]")
        .start()
        .await;

    let slow_done = Arc::new(AtomicUsize::new(0));
    let mut slow = JoinSet::new();
    for i in 0..5 {
        let (base, done) = (h.base.clone(), slow_done.clone());
        slow.spawn(async move {
            let r = send(&base, "POST", &format!("/slow/{i}"), &[], "x").await;
            done.fetch_add(1, Ordering::SeqCst);
            r.status
        });
    }
    tokio::time::sleep(Duration::from_millis(100)).await;

    let started = Instant::now();
    let r = h.request("POST", "/fast/1", &[], "x").await;
    let fast_took = started.elapsed();
    let slow_finished_by_then = slow_done.load(Ordering::SeqCst);

    assert_eq!(r.text(), "fast");
    assert!(
        slow_finished_by_then <= 1,
        "the backlog was still queued: {slow_finished_by_then} done"
    );
    assert!(
        fast_took < Duration::from_millis(600),
        "the priority lane waited {fast_took:?}"
    );
    while let Some(status) = slow.join_next().await {
        assert_eq!(
            status.unwrap(),
            StatusCode::OK,
            "the backlog is served too, just later"
        );
    }
}

#[tokio::test]
async fn an_invalid_envelope_is_answered_when_its_reply_address_is_intact() {
    let h = Harness::builder().start().await;
    let completions_topic = h.config.completions.topic.clone();
    let replies = h
        .bus
        .completions(&request_portal::envelope::ReplyAddress {
            topic: completions_topic.as_str().into(),
            instance: "ghost".into(),
        })
        .await
        .unwrap();

    let mut headers = Headers::default();
    for (k, v) in [
        ("tt-v", "1"),
        ("tt-kind", "request"),
        ("tt-id", "0199c2a0-0000-7000-8000-000000000001"),
        // tt-method is missing
        ("tt-path", "/x"),
        ("tt-deadline", "99999999999999"),
        ("tt-reply-topic", completions_topic.as_str()),
        ("tt-reply-to", "ghost"),
    ] {
        headers.push(k.to_string(), Bytes::from(v.to_string()));
    }
    let record = |headers: Headers| OutRecord {
        topic: "image".into(),
        key: Bytes::from_static(b"k"),
        headers,
        payload: Bytes::from_static(b"{}"),
        timestamp_ms: 1,
    };
    h.bus.producer().send(record(headers)).await.unwrap();

    let d = tokio::time::timeout(Duration::from_secs(5), replies.recv())
        .await
        .unwrap()
        .unwrap();
    let c = Completion::from_delivery(&d).unwrap();
    assert_eq!(c.outcome, Outcome::Internal);
    assert_eq!(c.status, 502);
    assert_eq!(c.reply_to, "ghost");
    assert!(c.detail.unwrap().contains("not a valid envelope"));

    // One with no reply address at all cannot be answered, but must not wedge the queue.
    h.bus
        .producer()
        .send(record(Headers::default()))
        .await
        .unwrap();
    h.eventually("both records to be acknowledged", |h| {
        h.bus.acked().len() == 2
    })
    .await;
    assert_eq!(
        h.metric(r#"portal_processor_tasks_total{result="invalid",topic="image"}"#),
        Some(2.0)
    );
    assert_eq!(h.mock.calls(), 0);
}

const COMPLETION_RETRIES: &str =
    r#"portal_processor_retries_total{reason="completion",topic="image"}"#;

#[tokio::test]
async fn a_completion_the_brokers_do_not_take_at_first_is_retried_and_the_caller_gets_its_answer() {
    let h = Harness::builder().start().await;
    h.bus
        .fail_next_completion_sends(2, SendError::Failed("broker unreachable".into()));
    h.bus.fail_next_completion_sends(1, SendError::QueueFull);

    let r = h.post("/x", "1").await;

    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(
        h.mock.calls(),
        1,
        "the task was not run again to get its result across"
    );
    assert_eq!(h.metric(COMPLETION_RETRIES), Some(3.0));
    assert_eq!(
        h.metric(r#"portal_processor_tasks_total{result="ok",topic="image"}"#),
        Some(1.0)
    );
    h.eventually("the task to be acknowledged", |h| h.bus.acked().len() == 1)
        .await;
}

#[tokio::test]
async fn a_completion_that_never_gets_through_is_retried_up_to_the_callers_deadline_then_given_up()
{
    let h = Harness::builder()
        .sender("{ request_timeout: 1s, admin_listen: null }")
        .start()
        .await;
    h.bus
        .fail_next_completion_sends(10_000, SendError::Failed("broker unreachable".into()));

    let r = h.post("/x", "1").await;
    assert_eq!(
        r.status,
        StatusCode::GATEWAY_TIMEOUT,
        "the caller was answered by the sender's own timeout"
    );

    h.eventually("the completion to be given up", |h| {
        h.metric(r#"portal_processor_tasks_total{result="completion_lost",topic="image"}"#)
            == Some(1.0)
    })
    .await;
    let retries = h.metric(COMPLETION_RETRIES).unwrap_or(0.0);
    assert!(
        retries >= 3.0,
        "it kept trying until the deadline, not just once: {retries} retries"
    );
    // Once the deadline expires, no caller can use this result.
    h.eventually("the task to be acknowledged", |h| h.bus.acked().len() == 1)
        .await;
    assert_eq!(h.mock.calls(), 1);
}

#[tokio::test]
async fn a_response_too_large_for_the_completions_topic_reaches_the_caller_as_an_error() {
    let h = Harness::builder().start().await;
    h.bus.fail_next_completion_sends(1, SendError::TooLarge);

    let started = Instant::now();
    let r = h.post("/x", "1").await;

    assert_eq!(r.status, StatusCode::BAD_GATEWAY);
    assert_eq!(r.json()["error"]["code"], "response_too_large");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "a quick error, not the caller's timeout"
    );
    assert_eq!(
        h.metric(r#"portal_processor_tasks_total{result="response_too_large",topic="image"}"#),
        Some(1.0)
    );
    assert_eq!(h.metric(COMPLETION_RETRIES), Some(0.0), "no point retrying");
}

#[tokio::test]
async fn a_task_cut_off_by_shutdown_while_its_completion_is_retried_is_not_acknowledged() {
    let mut h = Harness::builder()
        .processor("{ admin_listen: null, graceful_shutdown: 300ms }")
        .start()
        .await;
    h.bus
        .fail_next_completion_sends(10_000, SendError::Failed("broker unreachable".into()));
    let base = h.base.clone();
    let caller = tokio::spawn(async move { send(&base, "POST", "/x", &[], "1").await });
    h.eventually("its completion to be retried", |h| {
        h.metric(COMPLETION_RETRIES).unwrap_or(0.0) >= 1.0
    })
    .await;

    h.shutdown_processors().await;

    assert!(
        h.bus.acked().is_empty(),
        "its result was never delivered, so it is left to be run again"
    );
    caller.abort();
}

#[tokio::test]
async fn a_request_the_brokers_do_not_acknowledge_is_answered_when_its_timeout_comes() {
    let h = Harness::builder()
        .sender("{ request_timeout: 1s, admin_listen: null }")
        .start()
        .await;
    h.bus.delay_task_sends(Duration::from_secs(60));

    let started = Instant::now();
    let r = h.post("/x", vec![b'a'; 100 * 1024]).await;
    let took = started.elapsed();

    assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(r.json()["error"]["code"], "queue_unavailable");
    assert_eq!(r.header("retry-after"), "1", "a caller is told to retry");
    assert!(
        (Duration::from_millis(900)..Duration::from_secs(5)).contains(&took),
        "answered at the route's 1s timeout, not when the brokers gave up: {took:?}"
    );
    assert_eq!(
        h.metric("portal_sender_buffered_bytes"),
        Some(0.0),
        "the body's memory was given back"
    );
    assert_eq!(h.sender.parked(), 0);
    assert_eq!(
        h.metric(r#"portal_sender_rejections_total{reason="queue_unavailable"}"#),
        Some(1.0)
    );
}

#[tokio::test]
async fn an_upload_slower_than_the_routes_timeout_is_cut_off_by_it() {
    // `body_read_timeout` is left at its 2 minutes: it is the route's timeout
    // that has to end this.
    let h = Harness::builder()
        .sender("{ request_timeout: 1s, admin_listen: null }")
        .start()
        .await;
    let slow = upload(&h.base, "/x", None);
    slow.send(vec![b'a'; 1024]).await;
    tokio::time::sleep(Duration::from_millis(1500)).await;

    let r = slow.finish().await;

    assert_eq!(r.status, StatusCode::REQUEST_TIMEOUT);
    assert_eq!(r.json()["error"]["code"], "body_timeout");
    assert_eq!(h.metric("portal_sender_buffered_bytes"), Some(0.0));
    assert_eq!(h.mock.calls(), 0);
}

fn dead_letter(dir: &tempfile::TempDir) -> String {
    format!(
        "{{admin_listen: null, dead_letter_topic: failures, retry_journal_dir: '{}', graceful_shutdown: 100ms}}",
        dir.path().display()
    )
}
const TWO_ATTEMPTS: &str =
    "{ image: { upstream: mock, retry: { max_attempts: 2, initial_backoff: 5ms } } }";

#[tokio::test]
async fn dead_letter_preserves_the_last_reply_and_only_stores_metadata() {
    for status in [429, 503] {
        let mock = MockInference::start(move |_| Answer::status(status, "private reply")).await;
        let dir = tempfile::tempdir().unwrap();
        let h = Harness::builder()
            .processor(&dead_letter(&dir))
            .topics(TWO_ATTEMPTS)
            .mock(mock)
            .start()
            .await;
        let r = h.post("/x", "private prompt").await;
        assert_eq!(r.status.as_u16(), status);
        assert_eq!(r.text(), "private reply");
        h.eventually("task acknowledged", |h| h.bus.acked().len() == 1)
            .await;
        assert_eq!(h.mock.calls(), 2);
        let records = h.bus.sent("failures");
        assert_eq!(records.len(), 1);
        let record = &records[0];
        let id = r.header("x-portal-id");
        assert!(!id.is_empty());
        assert_eq!(record.key.as_deref(), Some(id.as_bytes()));
        assert!(record.headers.is_empty());
        let data: serde_json::Value = serde_json::from_slice(&record.payload).unwrap();
        assert_eq!(
            data,
            serde_json::json!({
                "id": id,
                "source_topic": "image",
                "source_kind": "rabbitmq",
                "reason": "http_status",
                "status": status,
                "attempts": 2,
            })
        );
    }
}

#[tokio::test]
async fn dead_letter_records_exhausted_connect_errors() {
    let dir = tempfile::tempdir().unwrap();
    let (h, reply) = refused_after_probe(
        Harness::builder()
            .processor(&dead_letter(&dir))
            .topics(TWO_ATTEMPTS),
    )
    .await;
    assert_eq!(reply.status, StatusCode::BAD_GATEWAY);
    h.eventually("connection failure recorded", |h| h.bus.acked().len() == 1)
        .await;
    let records = h.bus.sent("failures");
    assert_eq!(records.len(), 1);
    let data: serde_json::Value = serde_json::from_slice(&records[0].payload).unwrap();
    assert_eq!(data["reason"], "connect_error");
    assert_eq!(data["attempts"], 2);
    assert_eq!(data["status"], 502);
}

#[tokio::test]
async fn dead_letter_skips_recovery_non_retryable_errors_and_early_deadlines() {
    let calls = AtomicUsize::new(0);
    let mock = MockInference::start(move |_| match calls.fetch_add(1, Ordering::SeqCst) {
        0 => Answer::status(503, "busy"),
        1 => Answer::ok("recovered"),
        2 => Answer::status(400, "invalid"),
        _ => Answer::status(429, "busy").header("retry-after", "3600"),
    })
    .await;
    let dir = tempfile::tempdir().unwrap();
    let h = Harness::builder()
        .processor(&dead_letter(&dir))
        .topics(TWO_ATTEMPTS)
        .mock(mock)
        .start()
        .await;
    for status in [200, 400, 429] {
        assert_eq!(h.post("/x", "1").await.status.as_u16(), status);
    }
    h.eventually("all requests acknowledged", |h| h.bus.acked().len() == 3)
        .await;
    assert_eq!(h.mock.calls(), 4);
    assert!(h.bus.sent("failures").is_empty());
}

#[tokio::test]
async fn dead_letter_must_be_acknowledged_before_the_task_even_on_shutdown() {
    let mock = MockInference::start(|_| Answer::status(503, "busy")).await;
    let dir = tempfile::tempdir().unwrap();
    let mut h = Harness::builder()
        .processor(&dead_letter(&dir))
        .topics(TWO_ATTEMPTS)
        .processors(0)
        .mock(mock)
        .start()
        .await;
    let base = h.base.clone();
    let caller = tokio::spawn(async move { send(&base, "POST", "/x", &[], "1").await });
    h.eventually("input already queued", |h| h.bus.backlog("image") == 1)
        .await;
    // Only the DLQ send stalls. Completion traffic is unaffected.
    h.bus.delay_task_sends(Duration::from_secs(30));
    h.start_processor(None).await;
    assert_eq!(
        caller.await.unwrap().status,
        StatusCode::SERVICE_UNAVAILABLE
    );
    h.shutdown_processors().await;
    assert_eq!(h.mock.calls(), 2);
    assert!(h.bus.sent("failures").is_empty());
    assert!(h.bus.acked().is_empty());
}

#[tokio::test]
async fn completion_panic_preserves_failure_and_unblocks_following_tasks() {
    for status in [503, 200] {
        let dir = tempfile::tempdir().unwrap();
        let processor = dead_letter(&dir);
        let mock = MockInference::start(move |_| Answer::status(status, "private reply")).await;
        let h = Harness::builder()
            .processor(&processor)
            .topics(TWO_ATTEMPTS)
            .mock(mock)
            .start()
            .await;
        h.bus.panic_next_completion();
        let base = h.base.clone();
        let caller =
            tokio::spawn(async move { send(&base, "POST", "/x", &[], "private prompt").await });
        h.eventually("panicking task acknowledged", |h| h.bus.acked().len() == 1)
            .await;
        caller.abort();
        let records = h.bus.sent("failures");
        assert_eq!(records.len(), 1);
        let data: serde_json::Value = serde_json::from_slice(&records[0].payload).unwrap();
        let (reason, code, attempts) = if status == 503 {
            ("http_status", 503, 2)
        } else {
            ("processor_panic", 502, 1)
        };
        assert_eq!(data["reason"], reason);
        assert_eq!(data["status"], code);
        assert_eq!(data["attempts"], attempts);
        assert_eq!(h.mock.calls(), attempts);
        let path = dir.path().join(data["id"].as_str().unwrap());
        assert_eq!(std::fs::read_to_string(path).unwrap(), r#""Done""#);
        assert_eq!(h.post("/x", "next").await.status.as_u16(), status);
        h.eventually("next task acknowledged", |h| h.bus.acked().len() == 2)
            .await;
    }
}

#[tokio::test]
async fn pending_dead_letter_is_republished_before_source_ack() {
    for published in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let processor = format!(
            "{{ admin_listen: null, dead_letter_topic: failures, retry_journal_dir: '{}' }}",
            dir.path().display()
        );
        let mut h = Harness::builder()
            .processor(&processor)
            .topics(TWO_ATTEMPTS)
            .processors(0)
            .start()
            .await;
        let base = h.base.clone();
        let caller = tokio::spawn(async move { send(&base, "POST", "/x", &[], "private").await });
        h.eventually("queued", |h| !h.bus.sent("image").is_empty())
            .await;
        let task = &h.bus.sent("image")[0];
        let id = request_portal::envelope::RequestEnvelope::from_delivery(task)
            .unwrap()
            .id
            .to_string();
        let metadata = serde_json::json!({"id":id, "source_topic":"image", "source_kind":"rabbitmq", "attempts":2, "reason":"http_status","status":503}).to_string();
        let state = serde_json::json!({"Pending":{"topic":"failures","metadata":metadata,"timestamp_ms":123}});
        let path = dir.path().join(&id);
        std::fs::write(&path, state.to_string()).unwrap();
        let producer = h.bus.producer();
        let record = OutRecord {
            topic: "failures".into(),
            key: id.clone().into(),
            headers: Headers::default(),
            payload: metadata.into(),
            timestamp_ms: 123,
        };
        producer
            .send(OutRecord {
                key: "unrelated".into(),
                ..record.clone()
            })
            .await
            .unwrap();
        if published {
            producer.send(record).await.unwrap();
        }
        h.start_processor(None).await;
        h.eventually("source ack after reconciliation", |h| {
            h.bus.acked().len() == 1
        })
        .await;
        caller.abort();
        assert_eq!(h.mock.calls(), 0);
        assert_eq!(
            h.bus
                .sent("failures")
                .iter()
                .filter(|d| d.key.as_deref() == Some(id.as_bytes()))
                .count(),
            if published { 2 } else { 1 }
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), r#""Done""#);
    }
}

#[tokio::test]
async fn last_retryable_status_survives_a_response_body_error() {
    let mock = MockInference::start(|_| Answer::status(503, "too large")).await;
    let dir = tempfile::tempdir().unwrap();
    let h = Harness::builder()
        .processor(&format!("{{admin_listen: null, dead_letter_topic: failures, max_response_bytes: 4, retry_journal_dir: '{}'}}", dir.path().display()))
        .topics(TWO_ATTEMPTS)
        .mock(mock)
        .start()
        .await;
    let reply = h.post("/x", "input").await;
    assert_eq!(reply.status, StatusCode::BAD_GATEWAY);
    assert_eq!(reply.json()["error"]["code"], "response_too_large");
    h.eventually("source ACK", |h| h.bus.acked().len() == 1)
        .await;
    assert_eq!(h.mock.calls(), 2);
    let letters = h.bus.sent("failures");
    assert_eq!(letters.len(), 1);
    let data: serde_json::Value = serde_json::from_slice(&letters[0].payload).unwrap();
    assert_eq!(data["reason"], "http_status");
    assert_eq!(data["status"], 503);
    assert_eq!(data["attempts"], 2);
}

#[tokio::test]
async fn expired_redelivery_only_dead_letters_an_exhausted_reservation() {
    for used in [0, 1, 2] {
        let dir = tempfile::tempdir().unwrap();
        let mut h = Harness::builder()
            .processor(&format!(
                "{{ admin_listen: null, dead_letter_topic: failures, retry_journal_dir: '{}' }}",
                dir.path().display()
            ))
            .processors(0)
            .topics(TWO_ATTEMPTS)
            .sender("{ request_timeout: 150ms, admin_listen: null }")
            .start()
            .await;
        assert_eq!(
            h.post("/x", "input").await.status,
            StatusCode::GATEWAY_TIMEOUT
        );
        let id = request_portal::envelope::RequestEnvelope::from_delivery(&h.bus.sent("image")[0])
            .unwrap()
            .id;
        if used > 0 {
            std::fs::write(
                dir.path().join(id.to_string()),
                serde_json::json!({"Running":used}).to_string(),
            )
            .unwrap();
        }
        h.start_processor(None).await;
        h.eventually("expired source ACK", |h| h.bus.acked().len() == 1)
            .await;
        assert_eq!(h.mock.calls(), 0);
        let letters = h.bus.sent("failures");
        assert_eq!(letters.len(), usize::from(used == 2));
        if used == 2 {
            let data: serde_json::Value = serde_json::from_slice(&letters[0].payload).unwrap();
            assert_eq!(data["reason"], "attempt_outcome_unknown");
            assert_eq!(data["attempts"], 2);
        }
    }
}

#[tokio::test]
async fn pending_dlq_does_not_hold_the_rabbit_server_worker() {
    let dir = tempfile::tempdir().unwrap();
    let mock = MockInference::with_probes(move |req| {
        if req.target == "/tt-liveness" {
            Answer::ok(r#"{"model_ready":true,"queue_size":0}"#)
        } else {
            Answer::ok("done")
        }
    })
    .await;
    let mut h=Harness::builder().mock(mock)
        .processor(&format!("{{ admin_listen: null, dead_letter_topic: failures, retry_journal_dir: '{}', graceful_shutdown: 100ms }}",dir.path().display()))
        .topics("{ image: { upstream: mock, concurrency: 2 } }")
        .processors(0).start().await;
    let base = h.base.clone();
    let caller = tokio::spawn(async move { send(&base, "POST", "/image", &[], "input").await });
    h.eventually("first task", |h| !h.bus.sent("image").is_empty())
        .await;
    let id = request_portal::envelope::RequestEnvelope::from_delivery(&h.bus.sent("image")[0])
        .unwrap()
        .id;
    let state =
        serde_json::json!({"Pending":{"topic":"failures","metadata":"{}","timestamp_ms":123}});
    std::fs::write(dir.path().join(id.to_string()), state.to_string()).unwrap();
    let base = h.base.clone();
    let next = tokio::spawn(async move { send(&base, "POST", "/next", &[], "input").await });
    h.eventually("both queued", |h| h.bus.sent("image").len() == 2)
        .await;
    let second = h.bus.sent("image")[1].delivery_tag;
    // Only the pending DLQ publish stalls. The worker can still submit
    // the next request using the second permit.
    h.bus.delay_task_sends(Duration::from_secs(30));
    h.start_processor(None).await;
    let reply = tokio::time::timeout(Duration::from_secs(3), next)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(reply.text(), "done");
    h.eventually("second ACK", |h| !h.bus.acked().is_empty())
        .await;
    assert_eq!(h.bus.acked().len(), 1);
    assert_eq!(h.bus.acked()[0].1, second);
    h.shutdown_processors().await;
    caller.abort();
}
