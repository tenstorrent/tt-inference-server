// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The request path end to end: HTTP in, queue, processor, inference server,
//! completion, HTTP out. Real sockets and real sender and processor code on an
//! in-process bus (the Redpanda tests are in `redpanda.rs`).

mod common;

use bytes::Bytes;
use common::{Answer, Harness, MockInference, send};
use http::{Method, StatusCode};
use request_portal::bus::SendError;

#[tokio::test]
async fn a_request_round_trips_through_the_queue_unchanged() {
    let mock = MockInference::start(|req| {
        Answer::ok(format!(
            r#"{{"echo":{}}}"#,
            String::from_utf8_lossy(&req.body)
        ))
        .header("x-generation-time", "1.5")
    })
    .await;
    let h = Harness::builder()
        .mock(mock)
        // Forwarding the caller's key is opt-in (see the test of the default below).
        .sender("{ request_timeout: 10s, admin_listen: null, drop_request_headers: [] }")
        .start()
        .await;

    let r = h
        .request(
            "POST",
            "/v1/images/generations?n=2&size=512x512",
            &[
                ("content-type", "application/json"),
                ("authorization", "Bearer caller-key"),
                ("x-tag", "a"),
                ("x-tag", "b"),
            ],
            r#"{"prompt":"a cat"}"#,
        )
        .await;

    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(r.json()["echo"]["prompt"], "a cat");
    assert_eq!(
        r.header("x-generation-time"),
        "1.5",
        "response headers are replayed"
    );
    assert_eq!(r.header("content-type"), "application/json");

    let seen = h.mock.seen();
    assert_eq!(seen.len(), 1, "the inference server ran it exactly once");
    let s = &seen[0];
    assert_eq!(s.method, Method::POST);
    assert_eq!(
        s.target, "/v1/images/generations?n=2&size=512x512",
        "path and query survive"
    );
    assert_eq!(s.headers["content-type"], "application/json");
    assert_eq!(s.headers["authorization"], "Bearer caller-key");
    let tags: Vec<_> = s
        .headers
        .get_all("x-tag")
        .iter()
        .map(|v| v.to_str().unwrap())
        .collect();
    assert_eq!(tags, ["a", "b"], "repeated headers stay repeated, in order");
    assert_eq!(s.body, r#"{"prompt":"a cat"}"#);
    assert_eq!(
        s.headers["x-portal-id"],
        r.header("x-portal-id"),
        "one id follows the request everywhere"
    );
    assert_eq!(s.headers["x-request-id"], s.headers["x-portal-id"]);

    // Timing is exposed, and the offset is committed once the completion went out.
    r.header("x-portal-exec-ms").parse::<u64>().unwrap();
    r.header("x-portal-queue-ms").parse::<u64>().unwrap();
    h.eventually("the task to be acknowledged", |h| h.bus.acked().len() == 1)
        .await;
}

#[tokio::test]
async fn the_callers_key_stays_off_the_brokers_by_default_and_the_processor_uses_its_own() {
    let h = Harness::builder()
        .upstreams(
            "{ mock: { url: '{mock}', headers: { authorization: 'Bearer processor-key' } } }",
        )
        .start()
        .await;

    let r = h
        .request(
            "POST",
            "/x",
            &[
                ("content-type", "application/json"),
                ("authorization", "Bearer caller-key"),
                ("x-keep", "1"),
            ],
            "{}",
        )
        .await;

    assert_eq!(r.status, StatusCode::OK);
    let queued = &h.bus.sent("image")[0];
    assert!(
        queued.headers.get("h-authorization").is_none(),
        "nothing on the broker to leak"
    );
    assert_eq!(
        queued.headers.get_str("h-x-keep"),
        Some("1"),
        "the other headers still travel"
    );
    assert_eq!(
        h.mock.seen()[0].headers["authorization"],
        "Bearer processor-key",
        "the inference server is called with the processor's own credentials"
    );
}

#[tokio::test]
async fn bodies_are_never_interpreted_so_binary_and_empty_bodies_survive() {
    let h = Harness::builder().start().await;

    let binary: Vec<u8> = (0..=255u8).cycle().take(2 * 1024 * 1024).collect();
    let r = h
        .request(
            "POST",
            "/upload",
            &[("content-type", "application/octet-stream")],
            binary.clone(),
        )
        .await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(
        r.body,
        Bytes::from(binary),
        "2 MiB of every byte value, untouched"
    );

    let r = h.request("GET", "/v1/models", &[], Bytes::new()).await;
    assert_eq!(r.status, StatusCode::OK);
    assert!(r.body.is_empty());
    assert_eq!(h.mock.seen().last().unwrap().method, Method::GET);
}

#[tokio::test]
async fn the_inference_servers_answer_is_replayed_whatever_its_status() {
    let mock = MockInference::start(|_| {
        Answer::status(
            422,
            r#"{"detail":[{"loc":["body","prompt"],"msg":"field required"}]}"#,
        )
        .header("set-cookie", "a=1")
        .header("set-cookie", "b=2")
        .header("x-portal-id", "forged-by-upstream")
    })
    .await;
    let h = Harness::builder().mock(mock).start().await;

    let r = h.post("/v1/images/generations", "{}").await;

    assert_eq!(
        r.status,
        StatusCode::UNPROCESSABLE_ENTITY,
        "a 4xx from the server is the caller's answer, not a portal error"
    );
    assert_eq!(r.json()["detail"][0]["msg"], "field required");
    let cookies: Vec<_> = r
        .headers
        .get_all("set-cookie")
        .iter()
        .map(|v| v.to_str().unwrap())
        .collect();
    assert_eq!(cookies, ["a=1", "b=2"]);
    assert_ne!(
        r.header("x-portal-id"),
        "forged-by-upstream",
        "the portal's own header channel cannot be forged from below"
    );
    assert_eq!(
        h.metric(r#"portal_processor_tasks_total{result="ok",topic="image"}"#),
        Some(1.0),
        "a 422 is a successful task"
    );
}

#[tokio::test]
async fn routes_choose_the_topic_and_each_topic_is_served() {
    let h = Harness::builder()
        .topics("{ image: { upstream: mock }, image-priority: { upstream: mock }, video: { upstream: mock } }")
        .routes(
            "[ { name: priority, match: { method: POST, path: '/v1/images/**', headers: [{ name: x-priority, equals: high }] }, topic: image-priority }, \
               { name: images, match: { method: POST, path: ['/v1/images/**', '/image/**'] }, topic: image }, \
               { name: videos, match: { path: '/v1/videos/**' }, topic: video } ]",
        )
        .start()
        .await;

    let normal = h.post("/v1/images/generations", "1").await;
    let alias = h.post("/image/generations", "2").await;
    let urgent = h
        .request(
            "POST",
            "/v1/images/generations",
            &[("x-priority", "high")],
            "3",
        )
        .await;
    let video = h.request("POST", "/v1/videos/generations", &[], "4").await;
    for r in [&normal, &alias, &urgent, &video] {
        assert_eq!(r.status, StatusCode::OK);
    }

    let on = |topic: &str| -> Vec<(String, String)> {
        h.bus
            .sent(topic)
            .iter()
            .map(|d| {
                (
                    String::from_utf8_lossy(&d.payload).into_owned(),
                    d.headers.get_str("tt-route").unwrap().to_string(),
                )
            })
            .collect()
    };
    assert_eq!(
        on("image"),
        [("1".into(), "images".into()), ("2".into(), "images".into())]
    );
    assert_eq!(on("image-priority"), [("3".into(), "priority".into())]);
    assert_eq!(on("video"), [("4".into(), "videos".into())]);
    assert_eq!(h.mock.calls(), 4, "every topic has a processor");
}

#[tokio::test]
async fn a_request_no_route_accepts_is_a_404_and_never_queued() {
    let h = Harness::builder()
        .routes("[ { match: { method: POST, path: '/v1/images/**' }, topic: image } ]")
        .start()
        .await;

    let r = h.request("GET", "/v1/models", &[], Bytes::new()).await;

    assert_eq!(r.status, StatusCode::NOT_FOUND);
    assert_eq!(r.json()["error"]["code"], "no_route");
    assert!(
        r.json()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("GET /v1/models")
    );
    assert!(h.bus.sent("image").is_empty());
    assert_eq!(h.mock.calls(), 0);
    assert_eq!(
        h.metric(r#"portal_sender_rejections_total{reason="no_route"}"#),
        Some(1.0)
    );
}

#[tokio::test]
async fn paths_are_normalized_before_routing_and_before_the_call() {
    let h = Harness::builder()
        .routes("[ { match: { path: '/v1/images/**' }, topic: image } ]")
        .start()
        .await;

    // Routed and forwarded on the canonical path.
    let r = h.post("//v1/./images/%67enerations", "x").await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(h.mock.seen()[0].target, "/v1/images/generations");

    // Climbing out of the routed prefix must not smuggle a request past the routes.
    let r = h.post("/v1/images/../models", "x").await;
    assert_eq!(
        r.status,
        StatusCode::NOT_FOUND,
        "it is /v1/models, which no route covers"
    );
    assert_eq!(h.mock.calls(), 1);

    // Ambiguous encodings are refused outright.
    let r = h.post("/v1/images/a%2Fb", "x").await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
    assert_eq!(r.json()["error"]["code"], "invalid_path");
    assert_eq!(h.mock.calls(), 1);
}

#[tokio::test]
async fn oversized_bodies_are_never_buffered_and_the_client_still_hears_the_413() {
    let h = Harness::builder()
        .sender("{ request_timeout: 10s, admin_listen: null, max_body_bytes: 1KiB }")
        .start()
        .await;

    // Declared length over the limit: no part of it is buffered, but it is read
    // to the end so that the client, still sending, receives the answer instead
    // of a broken pipe.
    let r = h.post("/x", vec![b'a'; 600 * 1024]).await;
    assert_eq!(r.status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(r.json()["error"]["code"], "body_too_large");

    // A body that fits is fine, and a chunked one has no declared length to
    // check: it is cut off while it arrives.
    assert_eq!(h.post("/x", vec![b'a'; 1024]).await.status, StatusCode::OK);
    let status = chunked_post(&h.base, 4096).await;
    assert_eq!(status, 413);
    assert!(
        h.bus.sent("image").len() == 1,
        "only the one that fit was queued"
    );
}

/// POST a chunked body (no Content-Length) over a raw socket; returns the status.
async fn chunked_post(base: &str, total: usize) -> u16 {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let addr = base.trim_start_matches("http://");
    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
    s.write_all(
        format!("POST /x HTTP/1.1\r\nHost: {addr}\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n").as_bytes(),
    )
    .await
    .unwrap();
    let chunk = vec![b'b'; 512];
    for _ in 0..total / 512 {
        if s.write_all(format!("{:x}\r\n", chunk.len()).as_bytes())
            .await
            .is_err()
            || s.write_all(&chunk).await.is_err()
            || s.write_all(b"\r\n").await.is_err()
        {
            break; // the sender already answered and closed
        }
    }
    let _ = s.write_all(b"0\r\n\r\n").await;
    let mut out = Vec::new();
    let _ = s.read_to_end(&mut out).await;
    let head = String::from_utf8_lossy(&out);
    head.split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .unwrap_or(0)
}

#[tokio::test]
async fn problems_with_the_queue_are_503_413_and_never_leak_broker_details() {
    let h = Harness::builder().start().await;

    h.bus.fail_next_sends(1, SendError::QueueFull);
    let r = h.post("/x", "1").await;
    assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(r.json()["error"]["code"], "queue_full");
    assert_eq!(r.header("retry-after"), "1");

    h.bus.fail_next_sends(1, SendError::TooLarge);
    let r = h.post("/x", "2").await;
    assert_eq!(r.status, StatusCode::PAYLOAD_TOO_LARGE);

    h.bus.fail_next_sends(
        1,
        SendError::Failed("broker 10.2.3.4:9092 refused the connection".into()),
    );
    let r = h.post("/x", "3").await;
    assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(r.json()["error"]["code"], "queue_unavailable");
    assert!(
        !r.text().contains("10.2.3.4"),
        "internal addresses stay internal: {}",
        r.text()
    );

    assert_eq!(
        h.post("/x", "4").await.status,
        StatusCode::OK,
        "and it recovers"
    );
    assert_eq!(
        h.sender.parked(),
        0,
        "failed requests are not left registered"
    );
}

#[tokio::test]
async fn the_error_body_carries_the_request_id_that_the_logs_use() {
    let h = Harness::builder()
        .routes("[ { match: { path: '/only' }, topic: image } ]")
        .start()
        .await;
    let r = send(&h.base, "GET", "/other", &[], Bytes::new()).await;
    assert_eq!(r.json()["error"]["request_id"], r.header("x-portal-id"));
}

mod queue_admission {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    const PROCESSOR: &str = "{ admin_listen: null, queue_size_threshold: 0 }";
    const READY: &str = r#"{"model_ready":true,"queue_size":0}"#;

    async fn server(name: &'static str, depth: Arc<AtomicUsize>) -> MockInference {
        MockInference::start(move |req| {
            if req.target == "/tt-liveness" {
                assert_eq!(req.method, Method::GET);
                let size = depth.load(Ordering::SeqCst);
                return Answer::ok(format!(
                    r#"{{"model_ready":true,"queue_size":{size},"max_queue_size":5000}}"#
                ));
            }
            depth.fetch_add(1, Ordering::SeqCst);
            Answer::status(202, name)
        })
        .await
    }

    #[tokio::test]
    async fn leave_work_in_the_broker_until_a_compatible_server_has_an_empty_queue() {
        check_backlog_until_ready(false).await;
    }

    #[tokio::test]
    async fn rabbitmq_leave_work_in_the_broker_until_a_compatible_server_has_an_empty_queue() {
        check_backlog_until_ready(true).await;
    }

    async fn check_backlog_until_ready(rabbit: bool) {
        let a = Arc::new(AtomicUsize::new(1));
        let b = Arc::new(AtomicUsize::new(1));
        let first = server("a", a.clone()).await;
        let second = server("b", b.clone()).await;
        let h = Harness::builder()
            .rabbit(rabbit)
            .processor(PROCESSOR)
            .upstreams(&format!(
                "{{ mock: {{ url: '{}', additional_urls: ['{}'] }} }}",
                first.url(),
                second.url()
            ))
            .mock(first)
            .start()
            .await;
        let submit = || h.post("/v1/images/generations", "{}");
        let (one, two, ()) = tokio::join!(submit(), submit(), async {
            h.eventually("both jobs stay queued despite spare capacity", |h| {
                h.bus.backlog("image") == 2 && h.mock.calls() >= 2 && second.calls() >= 2
            })
            .await;
            b.store(0, Ordering::SeqCst);
            h.eventually("only b gets one job", |h| {
                h.bus.acked().len() == 1 && h.bus.backlog("image") == 1
            })
            .await;
            assert!(h.mock.seen().iter().all(|r| r.method == Method::GET));
            a.store(0, Ordering::SeqCst);
        });
        assert_eq!(one.status, StatusCode::ACCEPTED);
        assert_eq!(two.status, StatusCode::ACCEPTED);
        let mut answers = [one.text(), two.text()];
        answers.sort();
        assert_eq!(answers, ["a", "b"]);
    }

    #[tokio::test]
    async fn connect_failure_rechecks_capacity_before_failover() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // Only the first server is ready. Close it just after its liveness
        // response so the POST gets a connection refusal.
        let first = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let depth = Arc::new(AtomicUsize::new(1));
        let h = Harness::builder()
            .processor(PROCESSOR)
            .topics("{ image: { upstream: mock, concurrency: 1 } }")
            .upstreams(&format!(
                "{{ mock: {{ url: 'http://{}', additional_urls: ['{{mock}}'] }} }}",
                first.local_addr().unwrap()
            ))
            .mock(server("second", depth.clone()).await)
            .start()
            .await;
        let (reply, ()) = tokio::join!(h.post("/x", "{}"), async {
            let (mut stream, _) = first.accept().await.unwrap();
            drop(first);
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n") {
                request.push(stream.read_u8().await.unwrap());
            }
            assert!(request.starts_with(b"GET /tt-liveness "));
            h.eventually("submission queued", |h| h.bus.backlog("image") == 1)
                .await;
            let probes = h.mock.calls();
            let response = format!(
                "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{READY}",
                READY.len()
            );
            stream.write_all(response.as_bytes()).await.unwrap();
            drop(stream);
            h.eventually("busy fallback is probed again", |h| {
                h.mock.calls() >= probes + 2
            })
            .await;
            assert!(h.mock.seen().iter().all(|r| r.method == Method::GET));
            depth.store(0, Ordering::SeqCst);
        });
        assert_eq!(reply.text(), "second");
        assert_eq!(
            h.metric(r#"portal_processor_retries_total{reason="connect",topic="image"}"#),
            Some(1.0)
        );
    }

    #[tokio::test]
    async fn queue_size_threshold_is_inclusive_and_rechecked_after_each_submit() {
        for (rabbit, limit) in [
            (false, 0),
            (false, 1),
            (false, 2),
            (true, 0),
            (true, 1),
            (true, 2),
        ] {
            let depth = Arc::new(AtomicUsize::new(limit + 1));
            let mock = server("a", depth.clone()).await;
            let h = Harness::builder()
                .rabbit(rabbit)
                .processor(&format!(
                    "{{ admin_listen: null, queue_size_threshold: {limit} }}"
                ))
                .mock(mock)
                .start()
                .await;
            let (one, two, ()) = tokio::join!(h.post("/x", "1"), h.post("/x", "2"), async {
                h.eventually("above the threshold both requests stay queued", |h| {
                    h.bus.backlog("image") == 2 && h.mock.calls() >= 2
                })
                .await;
                depth.store(limit, Ordering::SeqCst);
                h.eventually("one admission raises the depth above the threshold", |h| {
                    h.bus.acked().len() == 1 && h.bus.backlog("image") == 1
                })
                .await;
                assert_eq!(depth.load(Ordering::SeqCst), limit + 1);
                depth.store(limit.saturating_sub(1), Ordering::SeqCst);
            });
            assert_eq!(one.status, StatusCode::ACCEPTED);
            assert_eq!(two.status, StatusCode::ACCEPTED);
        }
    }

    #[tokio::test]
    async fn unhealthy_or_missing_queue_data_never_grants_admission() {
        check_invalid_probes(false).await;
    }

    #[tokio::test]
    async fn rabbitmq_unhealthy_or_missing_queue_data_never_grants_admission() {
        check_invalid_probes(true).await;
    }

    async fn check_invalid_probes(rabbit: bool) {
        let attempts = Arc::new(AtomicUsize::new(0));
        let probes = attempts.clone();
        let mock = MockInference::start(move |req| {
            if req.target != "/tt-liveness" {
                return Answer::ok("accepted");
            }
            match probes.fetch_add(1, Ordering::SeqCst) {
                0 => Answer::status(503, READY),
                1 => Answer::ok("invalid"),
                2 => Answer::ok(r#"{"model_ready":true}"#),
                3 => Answer::ok(r#"{"model_ready":false,"queue_size":0}"#),
                _ => Answer::ok(READY),
            }
        })
        .await;
        let h = Harness::builder()
            .rabbit(rabbit)
            .processor(PROCESSOR)
            .mock(mock)
            .start()
            .await;
        assert_eq!(h.post("/x", "{}").await.text(), "accepted");
        if rabbit {
            let sent = h.bus.sent("image");
            assert!(sent[0].headers.get("tt-reply-partition").is_none());
            assert_eq!(sent[0].headers.get_str("tt-reply-to"), Some("test-sender"));
            assert!(!h.metrics.render().contains("portal_sender_reply_partition"));
        }
        let seen = h.mock.seen();
        let first = seen.iter().position(|r| r.method == Method::POST).unwrap();
        assert!(first >= 5);
    }

    #[tokio::test]
    async fn topics_sharing_a_server_cannot_use_the_same_empty_queue() {
        check_shared_server(false).await;
    }

    #[tokio::test]
    async fn rabbitmq_topics_sharing_a_server_cannot_use_the_same_empty_queue() {
        check_shared_server(true).await;
    }

    async fn check_shared_server(rabbit: bool) {
        let mock = MockInference::start(|req| {
            if req.target == "/tt-liveness" {
                return Answer::ok(READY);
            }
            Answer::ok("done").delay(Duration::from_millis(150))
        })
        .await;
        let h = Harness::builder()
            .rabbit(rabbit)
            .processor(PROCESSOR)
            .topics("{ image: { upstream: mock }, video: { upstream: mock } }")
            .routes("[ { match: { path: '/video' }, topic: video }, { topic: image } ]")
            .mock(mock)
            .start()
            .await;
        let (a, b) = tokio::join!(h.post("/video", "{}"), h.post("/image", "{}"));
        assert_eq!(a.status, StatusCode::OK);
        assert_eq!(b.status, StatusCode::OK);
        assert_eq!(h.mock.max_concurrent.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn empty_pull_requires_a_fresh_probe() {
        let depth = Arc::new(AtomicUsize::new(0));
        let h = Harness::builder()
            .rabbit(true)
            .processor(PROCESSOR)
            .mock(server("a", depth.clone()).await)
            .start()
            .await;
        h.eventually("empty polls recheck capacity", |h| h.mock.calls() >= 2)
            .await;
        depth.store(1, Ordering::SeqCst);
        let before = h.mock.calls();
        h.eventually("stale capacity discarded", |h| h.mock.calls() >= before + 2)
            .await;
        let (reply, ()) = tokio::join!(h.post("/x", "{}"), async {
            h.eventually("busy server leaves request ready", |h| {
                h.bus.backlog("image") == 1 && h.mock.calls() >= before + 4
            })
            .await;
            assert!(h.bus.acked().is_empty());
            depth.store(0, Ordering::SeqCst);
        });
        assert_eq!(reply.status, StatusCode::ACCEPTED);
    }

    #[tokio::test]
    async fn two_servers_can_dispatch_in_parallel_but_a_third_request_stays_queued() {
        async fn slow() -> MockInference {
            MockInference::start(|req| {
                if req.target == "/tt-liveness" {
                    Answer::ok(READY)
                } else {
                    Answer::ok("done").delay(Duration::from_millis(350))
                }
            })
            .await
        }
        let a = slow().await;
        let b = slow().await;
        let h = Harness::builder()
            .rabbit(true)
            .processor(PROCESSOR)
            .upstreams(&format!(
                "{{ mock: {{ url: '{}', additional_urls: ['{}'] }} }}",
                a.url(),
                b.url()
            ))
            .mock(a)
            .start()
            .await;
        let post = || h.post("/x", "{}");
        let (x, y, z, ()) = tokio::join!(post(), post(), post(), async {
            h.eventually("two submissions, one waiting", |h| {
                let submitted =
                    |m: &MockInference| m.seen().iter().any(|r| r.method == Method::POST);
                submitted(&h.mock) && submitted(&b) && h.bus.backlog("image") == 1
            })
            .await;
        });
        for r in [x, y, z] {
            assert_eq!(r.status, StatusCode::OK);
        }
    }

    #[tokio::test]
    async fn shutdown_cancels_a_slow_probe_without_fetching() {
        let mock = MockInference::start(|_| Answer::ok(READY).delay(Duration::from_secs(5))).await;
        let mut h = Harness::builder()
            .rabbit(true)
            .mock(mock)
            .processor(PROCESSOR)
            .start()
            .await;
        h.eventually("probe started", |h| h.mock.calls() > 0).await;
        tokio::time::timeout(Duration::from_millis(750), h.shutdown_processors())
            .await
            .expect("shutdown must cancel the probe");
        assert!(h.bus.acked().is_empty());
    }

    #[tokio::test]
    async fn one_worker_rotates_backlogged_queues_even_across_pool_aliases() {
        let busy = Arc::new(AtomicUsize::new(1));
        let depth = busy.clone();
        let mock = MockInference::start(move |req| {
            if req.target == "/tt-liveness" {
                return Answer::ok(format!(
                    r#"{{"model_ready":true,"queue_size":{}}}"#,
                    depth.load(Ordering::SeqCst)
                ));
            }
            Answer::ok("done").delay(Duration::from_millis(40))
        })
        .await;
        let h = Harness::builder()
            .rabbit(true)
            .upstreams("{ a: {url: '{mock}'}, b: {url: '{mock}/'} }")
            .topics("{ image: {upstream: a}, video: {upstream: b} }")
            .routes("[ { match: { path: '/video' }, topic: video }, { topic: image } ]")
            .mock(mock)
            .start()
            .await;
        let (a, b, c, d, ()) = tokio::join!(
            h.post("/image", "a"),
            h.post("/image", "b"),
            h.post("/video", "c"),
            h.post("/video", "d"),
            async {
                h.eventually("all tasks queued", |h| {
                    h.bus.backlog("image") == 2 && h.bus.backlog("video") == 2
                })
                .await;
                busy.store(0, Ordering::SeqCst);
            }
        );
        for r in [a, b, c, d] {
            assert_eq!(r.status, StatusCode::OK);
        }
        let paths: Vec<_> = h
            .mock
            .seen()
            .into_iter()
            .filter(|r| r.method == Method::POST)
            .map(|r| r.target)
            .collect();
        assert_eq!(paths.len(), 4);
        assert!(paths.windows(2).all(|pair| pair[0] != pair[1]), "{paths:?}");
        assert_eq!(h.mock.max_concurrent.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn workers_share_a_single_queue_concurrency_limit() {
        async fn slow() -> MockInference {
            MockInference::start(|req| {
                if req.target == "/tt-liveness" {
                    Answer::ok(READY)
                } else {
                    Answer::ok("done").delay(Duration::from_millis(250))
                }
            })
            .await
        }
        let a = slow().await;
        let b = slow().await;
        let h = Harness::builder()
            .rabbit(true)
            .topics("{ image: {upstream: mock, concurrency: 1} }")
            .upstreams(&format!(
                "{{mock: {{url: '{}', additional_urls: ['{}']}}}}",
                a.url(),
                b.url()
            ))
            .mock(a)
            .start()
            .await;
        let (x, y, ()) = tokio::join!(h.post("/x", "x"), h.post("/y", "y"), async {
            let posted =
                |m: &MockInference| m.seen().iter().filter(|r| r.method == Method::POST).count();
            h.eventually("first dispatch", |h| posted(&h.mock) + posted(&b) > 0)
                .await;
            tokio::time::sleep(Duration::from_millis(70)).await;
            assert_eq!(posted(&h.mock) + posted(&b), 1);
            assert_eq!(h.bus.backlog("image"), 1);
        });
        assert_eq!(x.status, StatusCode::OK);
        assert_eq!(y.status, StatusCode::OK);
    }
}
