// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The engine as a plain, correct reverse proxy: what it forwards, what it
//! refuses, and how it fails.

mod common;

use std::time::{Duration, Instant};

use common::*;
use http::StatusCode;

#[tokio::test]
async fn unmatched_requests_pass_through_untouched() {
    let h = Harness::builder().start().await;
    let resp = h
        .request(
            "GET",
            "/v1/models?limit=3&after=x%20y",
            &[("authorization", "Bearer sk-test"), ("x-custom", "1")],
            "",
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.header("x-upstream"), Some("mock"));
    assert_eq!(resp.json()["ok"], true);

    let seen = h.mock.state.last_upstream();
    assert_eq!(seen.method, "GET");
    assert_eq!(
        seen.target, "/v1/models?limit=3&after=x%20y",
        "path and query forwarded verbatim"
    );
    assert_eq!(
        seen.header("authorization"),
        Some("Bearer sk-test"),
        "credentials are forwarded"
    );
    assert_eq!(seen.header("x-custom"), Some("1"));
    assert_eq!(seen.header("x-forwarded-for"), Some("127.0.0.1"));
    assert_eq!(seen.header("x-forwarded-proto"), Some("http"));
    assert!(seen.header("x-forwarded-host").is_some());
    assert_eq!(
        seen.header("x-request-id").map(str::len),
        Some(32),
        "a request id is generated"
    );
    assert_eq!(
        resp.header("x-request-id"),
        seen.header("x-request-id"),
        "and echoed to the client"
    );
}

#[tokio::test]
async fn client_request_id_is_propagated() {
    let h = Harness::builder().start().await;
    let resp = h
        .request("GET", "/x", &[("x-request-id", "trace-abc.123")], "")
        .await;
    assert_eq!(resp.header("x-request-id"), Some("trace-abc.123"));
    assert_eq!(
        h.mock.state.last_upstream().header("x-request-id"),
        Some("trace-abc.123")
    );
}

#[tokio::test]
async fn bodies_are_forwarded_byte_for_byte_when_no_stage_needs_them() {
    let h = Harness::builder().start().await;
    let body = "{ \"prompt\" :\t\"a cat\" ,\n \"n\": [1, 2,3] }\n";
    let resp = h.post_json("/v1/images/generations", body).await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(h.mock.state.last_upstream().body, body.as_bytes());
}

#[tokio::test]
async fn hop_by_hop_and_forged_headers_do_not_cross_the_proxy() {
    let h = Harness::builder().start().await;
    let resp = h
        .request(
            "GET",
            "/hop",
            &[
                ("connection", "x-client-hop"),
                ("x-client-hop", "1"),
                ("x-policy-prompt-enhanced", "forged-by-client"),
                ("x-forwarded-for", "6.6.6.6"),
            ],
            "",
        )
        .await;
    let seen = h.mock.state.last_upstream();
    assert!(
        seen.header("x-client-hop").is_none(),
        "headers named by Connection are dropped"
    );
    assert!(
        seen.header("x-policy-prompt-enhanced").is_none(),
        "clients cannot forge engine markers"
    );
    assert_eq!(
        seen.header("x-forwarded-for"),
        Some("127.0.0.1"),
        "untrusted X-Forwarded-For is replaced"
    );

    assert_eq!(resp.header("x-custom"), Some("kept"));
    assert!(resp.header("keep-alive").is_none());
    assert!(
        resp.header("x-secret-hop").is_none(),
        "headers the upstream named in Connection are dropped"
    );
    assert!(
        resp.header("x-policy-prompt-enhanced").is_none(),
        "upstreams cannot forge engine markers either"
    );
}

#[tokio::test]
async fn upstream_status_codes_are_relayed() {
    let h = Harness::builder().start().await;
    for code in [201u16, 204, 301, 404, 422, 500, 503] {
        let resp = h.get(&format!("/status/{code}")).await;
        assert_eq!(resp.status.as_u16(), code);
    }
}

const GUARDED: &str = r#"
policies:
  - name: stamp
    match:
      method: POST
      path: /v1/videos/generations
    request:
      - stage: request_headers
        with: { set: { x-stamped: "yes" } }
"#;

#[tokio::test]
async fn path_normalization_stops_policy_bypass() {
    let h = Harness::with_policies(GUARDED).await;
    // Every one of these reaches the same upstream route; each must also meet the policy.
    for target in [
        "/v1/videos/generations",
        "//v1/videos/generations",
        "/v1/./videos/generations",
        "/v1/videos/../videos/generations",
        "/v1/videos/%67enerations",
        "/v1/videos/generations/",
    ] {
        let resp = h.post_json(target, "{}").await;
        assert_eq!(resp.status, StatusCode::OK, "{target}");
        let seen = h.mock.state.last_upstream();
        assert_eq!(
            seen.header("x-stamped"),
            Some("yes"),
            "policy skipped for {target}"
        );
        assert!(
            seen.target == "/v1/videos/generations" || seen.target == "/v1/videos/generations/",
            "{target} forwarded as {}",
            seen.target
        );
    }
}

#[tokio::test]
async fn ambiguous_paths_are_refused_before_any_policy_runs() {
    let h = Harness::with_policies(GUARDED).await;
    let before = h.mock.state.upstream_requests().len();
    for target in [
        "/v1/videos%2Fgenerations",
        "/v1/videos%5Cgenerations",
        "/a%00b",
        "/bad%zzescape",
    ] {
        let resp = h.post_json(target, "{}").await;
        assert_eq!(resp.status, StatusCode::BAD_REQUEST, "{target}");
        assert_eq!(resp.json()["error"]["code"], "invalid_path");
    }
    assert_eq!(
        h.mock.state.upstream_requests().len(),
        before,
        "nothing reached the upstream"
    );
}

#[tokio::test]
async fn no_route_is_a_json_404() {
    let h = Harness::builder().no_default_upstream().start().await;
    let resp = h.get("/anything").await;
    assert_eq!(resp.status, StatusCode::NOT_FOUND);
    assert_eq!(resp.json()["error"]["code"], "no_route");
    assert!(h.mock.state.upstream_requests().is_empty());
}

#[tokio::test]
async fn unreachable_upstream_is_a_502_that_does_not_leak_the_address() {
    let h = Harness::builder().dead_upstream().start().await;
    let resp = h.get("/x").await;
    assert_eq!(resp.status, StatusCode::BAD_GATEWAY);
    let body = resp.json();
    assert_eq!(body["error"]["code"], "upstream_unreachable");
    assert!(
        !resp.text().contains("127.0.0.1:9"),
        "internal address leaked: {}",
        resp.text()
    );
}

#[tokio::test]
async fn slow_upstream_is_a_504() {
    let h = Harness::builder()
        .upstream("response_timeout: 200ms")
        .start()
        .await;
    let started = Instant::now();
    let resp = h.get("/hang").await;
    assert_eq!(resp.status, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(resp.json()["error"]["code"], "upstream_timeout");
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[tokio::test]
async fn upstream_base_path_and_rewrite() {
    let policies = r#"
policies:
  - name: api-prefix
    match: { path: '/api/**' }
    route:
      proxy: media
      rewrite: { strip_prefix: /api, add_prefix: /internal }
"#;
    let h = Harness::builder().policies(policies).start().await;
    h.get("/api/v1/models?x=1").await;
    assert_eq!(
        h.mock.state.last_upstream().target,
        "/internal/v1/models?x=1"
    );
    h.get("/plain").await;
    assert_eq!(h.mock.state.last_upstream().target, "/plain");
}

#[tokio::test]
async fn buffering_limits_return_413_and_do_not_reach_the_upstream() {
    let policies = r#"
policies:
  - name: enhance
    match: { method: POST, path: /v1/videos/generations, content_type: json }
    request:
      - stage: prompt_enhancer
        with: { llm: enhancer, style: video }
"#;
    let h = Harness::builder()
        .server("max_body_bytes: 1KiB")
        .policies(policies)
        .start()
        .await;
    let big = format!("{{\"prompt\":\"a\",\"pad\":\"{}\"}}", "x".repeat(4096));
    let resp = h.post_json("/v1/videos/generations", &big).await;
    assert_eq!(resp.status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(resp.json()["error"]["code"], "payload_too_large");
    assert!(h.mock.state.upstream_requests().is_empty());

    let ok = h.post_json("/v1/videos/generations", &t2v("small")).await;
    assert_eq!(ok.status, StatusCode::OK);
}

#[tokio::test]
async fn uploads_no_stage_wants_are_streamed_not_buffered() {
    // The same 1 KiB ceiling does not apply to a multipart upload the policy
    // does not buffer: it streams through untouched.
    let policies = r#"
policies:
  - name: enhance
    match: { method: POST, path: /v1/videos/generations/i2v/upload }
    request:
      - stage: prompt_enhancer
        with: { llm: enhancer, style: video_i2v }
"#;
    let h = Harness::builder()
        .server("max_body_bytes: 1KiB")
        .policies(policies)
        .start()
        .await;
    let boundary = "XBOUNDARY";
    let mut body =
        format!("--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\na cat\r\n")
            .into_bytes();
    body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n").as_bytes());
    body.extend(std::iter::repeat_n(0xABu8, 3 * 1024 * 1024));
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let resp = h
        .request(
            "POST",
            "/v1/videos/generations/i2v/upload",
            &[(
                "content-type",
                &format!("multipart/form-data; boundary={boundary}"),
            )],
            body.clone(),
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(h.mock.state.last_upstream().body.len(), body.len());
    assert_eq!(
        h.mock.state.last_upstream().body,
        body.as_slice(),
        "bytes identical"
    );
    assert_eq!(
        h.mock.state.llm_call_count(),
        0,
        "multipart is not enhanced"
    );
}

#[tokio::test]
async fn max_inflight_requests_sheds_load_with_503() {
    let h = Harness::builder()
        .server("max_inflight_requests: 1")
        .start()
        .await;
    let addr = h.addr;
    let slow = tokio::spawn(async move { call(addr, "GET", "/slow?ms=600", &[], "").await });
    tokio::time::sleep(Duration::from_millis(150)).await;

    let shed = h.get("/fast").await;
    assert_eq!(shed.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(shed.header("retry-after"), Some("1"));
    assert_eq!(shed.json()["error"]["code"], "unavailable");

    assert_eq!(slow.await.unwrap().status, StatusCode::OK);
    // Capacity returns once the slow request completes.
    assert_eq!(h.get("/fast").await.status, StatusCode::OK);
}

#[tokio::test]
async fn access_log_records_one_line_per_request() {
    let h = Harness::with_policies(GUARDED).await;
    h.post_json("/v1/videos/generations", "{}").await;
    h.get("/status/502").await;
    h.get("/v1%2Fx").await;

    let lines = h.wait_for_access_lines(3).await;
    assert_eq!(lines.len(), 3);

    let ok = &lines[0];
    assert_eq!(ok["method"], "POST");
    assert_eq!(ok["path"], "/v1/videos/generations");
    assert_eq!(ok["status"], 200);
    assert_eq!(ok["route"], "proxy:media");
    assert_eq!(ok["outcome"], "ok");
    assert_eq!(ok["policies"][0], "stamp");
    assert_eq!(ok["stages"][0]["stage"], "request_headers");
    assert!(ok["upstream_ttfb_ms"].as_f64().unwrap() >= 0.0);
    assert_eq!(ok["id"].as_str().unwrap().len(), 32);

    assert_eq!(lines[1]["status"], 502);
    assert_eq!(lines[1]["level"], "error");

    assert_eq!(lines[2]["status"], 400);
    assert_eq!(lines[2]["outcome"], "denied");
    assert!(lines[2]["error"].as_str().unwrap().contains("path"));
    // Prompts and bodies never appear in the access log.
    assert!(!h.log.lines().join("\n").contains("prompt"));
}

#[tokio::test]
async fn engine_metrics_count_requests_by_route_and_class() {
    let h = Harness::builder().start().await;
    h.get("/a").await;
    h.get("/status/500").await;
    h.wait_for_access_lines(2).await;
    let text = h.engine.metrics().render();
    assert!(
        text.contains(r#"policy_http_requests_total{class="2xx",route="proxy:media"} 1"#),
        "{text}"
    );
    assert!(text.contains(r#"policy_http_requests_total{class="5xx",route="proxy:media"} 1"#));
    assert!(text.contains("policy_upstream_ttfb_seconds_count{upstream=\"media\"} 2"));
}

#[tokio::test]
async fn overhead_is_the_time_to_the_response_head_minus_the_upstreams_own() {
    let h = Harness::builder().start().await;
    h.get("/slow?ms=300").await;
    h.get("/v1%2Fx").await;
    let lines = h.wait_for_access_lines(2).await;

    let proxied = &lines[0];
    let duration = proxied["duration_ms"].as_f64().unwrap();
    let ttfb = proxied["upstream_ttfb_ms"].as_f64().unwrap();
    let overhead = proxied["overhead_ms"].as_f64().unwrap();
    assert!(ttfb >= 300.0, "{proxied}");
    assert!(
        overhead < 100.0,
        "the upstream's 300 ms is not the engine's: {proxied}"
    );
    assert!((duration - ttfb - overhead).abs() < 50.0, "{proxied}");

    // Refused before any upstream: all of it is the engine's.
    let refused = &lines[1];
    assert!(refused.get("upstream_ttfb_ms").is_none(), "{refused}");
    assert!(refused["overhead_ms"].as_f64().unwrap() <= refused["duration_ms"].as_f64().unwrap());

    let text = h.engine.metrics().render();
    assert!(
        text.contains(r#"policy_overhead_seconds_count{route="proxy:media"} 1"#),
        "{text}"
    );
    assert!(
        text.contains(r#"policy_overhead_seconds_bucket{route="proxy:media",le="0.1"} 1"#),
        "{text}"
    );
}

const ENHANCE_JSON: &str = r#"
policies:
  - name: enhance
    match: { method: POST, path: /v1/videos/generations, content_type: json }
    request:
      - stage: prompt_enhancer
        with: { llm: enhancer, style: video }
"#;

/// Open a connection, announce a body of `declared` bytes, send `sent` of them, then go quiet.
async fn upload_that_stalls(
    addr: std::net::SocketAddr,
    declared: usize,
    sent: usize,
) -> tokio::net::TcpStream {
    use tokio::io::AsyncWriteExt;
    let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
    sock.write_all(
        format!("POST /v1/videos/generations HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {declared}\r\n\r\n")
            .as_bytes(),
    )
    .await
    .unwrap();
    let mut body = vec![b' '; sent];
    if let Some(first) = body.first_mut() {
        *first = b'{';
    }
    sock.write_all(&body).await.unwrap();
    sock
}

#[tokio::test]
async fn the_buffering_budget_is_charged_for_bytes_received_and_sheds_when_exhausted() {
    let h = Harness::builder()
        .server("max_body_bytes: 1MiB\nmax_buffered_bytes: 2MiB\nbody_idle_timeout: 30s")
        .policies(ENHANCE_JSON)
        .start()
        .await;

    // Two uploads have each really delivered ~900 KB and are holding it while
    // they wait for the rest: 1.8 MB of the 2 MiB budget.
    let slow = vec![
        upload_that_stalls(h.addr, 1_000_000, 900_000).await,
        upload_that_stalls(h.addr, 1_000_000, 900_000).await,
    ];
    tokio::time::sleep(Duration::from_millis(200)).await;

    // A third 900 KB body cannot fit in what is left: shed, not buffered.
    let big = format!(
        "{{\"prompt\":\"a\",\"pad\":\"{}\"}}",
        "x".repeat(900_000 - 30)
    );
    let shed = h.post_json("/v1/videos/generations", &big).await;
    assert_eq!(shed.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(shed.json()["error"]["code"], "unavailable");
    assert_eq!(shed.header("retry-after"), Some("1"));

    // Small bodies still fit, so the engine stays useful under the squeeze.
    assert_eq!(
        h.post_json("/v1/videos/generations", &t2v("small"))
            .await
            .status,
        StatusCode::OK
    );

    // Once the stalled uploads go away their memory is returned.
    drop(slow);
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(
        h.post_json("/v1/videos/generations", &big).await.status,
        StatusCode::OK
    );
}

#[tokio::test]
async fn a_client_that_only_promises_a_big_body_cannot_pin_the_memory_budget() {
    // Review finding: each such connection used to reserve its whole declared
    // length (or the full maximum for chunked bodies), so a handful of
    // connections starved legitimate requests.
    let h = Harness::builder()
        .server("max_body_bytes: 1MiB\nmax_buffered_bytes: 2MiB\nbody_idle_timeout: 30s")
        .policies(ENHANCE_JSON)
        .start()
        .await;
    let mut attackers = Vec::new();
    for _ in 0..16 {
        attackers.push(upload_that_stalls(h.addr, 1_000_000, 1).await);
    }
    tokio::time::sleep(Duration::from_millis(200)).await;

    let big = format!(
        "{{\"prompt\":\"a\",\"pad\":\"{}\"}}",
        "x".repeat(900_000 - 30)
    );
    assert_eq!(
        h.post_json("/v1/videos/generations", &big).await.status,
        StatusCode::OK,
        "16 empty promises hold ~nothing"
    );
    drop(attackers);
}

#[tokio::test]
async fn bodies_of_unknown_length_do_not_each_reserve_the_maximum() {
    use http_body_util::{BodyExt, StreamBody};
    use hyper_util::client::legacy::Client;
    use hyper_util::rt::TokioExecutor;

    // 1 MiB max body, 2 MiB budget: under the old full-limit reservation only
    // two chunked requests fit at once.
    let h = Harness::builder()
        .server("max_body_bytes: 1MiB\nmax_buffered_bytes: 2MiB")
        .policies(ENHANCE_JSON)
        .start()
        .await;
    h.mock.state.set_llm(LlmBehavior {
        delay: Duration::from_millis(400),
        ..Default::default()
    });
    let mut calls = Vec::new();
    for i in 0..12 {
        let addr = h.addr;
        calls.push(tokio::spawn(async move {
            let chunk = bytes::Bytes::from(t2v(&format!("chunked {i}")));
            let frames = futures_util::stream::iter([Ok::<_, std::io::Error>(
                http_body::Frame::data(chunk),
            )]);
            let client = Client::builder(TokioExecutor::new()).build_http::<StreamBody<_>>();
            let req = http::Request::post(format!("http://{addr}/v1/videos/generations"))
                .header("content-type", "application/json")
                .body(StreamBody::new(frames))
                .unwrap();
            let resp = client.request(req).await.unwrap();
            let status = resp.status();
            let _ = resp.into_body().collect().await;
            status
        }));
    }
    for c in calls {
        assert_eq!(c.await.unwrap(), StatusCode::OK);
    }
}

#[tokio::test]
async fn a_trickling_upload_hits_the_total_read_deadline_even_though_it_is_never_idle() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let h = Harness::builder()
        .server("body_idle_timeout: 30s\nbody_read_timeout: 600ms")
        .policies(ENHANCE_JSON)
        .start()
        .await;
    let mut sock = tokio::net::TcpStream::connect(h.addr).await.unwrap();
    sock.write_all(b"POST /v1/videos/generations HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: 5000\r\n\r\n")
        .await
        .unwrap();
    // One byte every 100 ms: always "active", never idle for 30 s.
    let started = Instant::now();
    let mut response = vec![0u8; 4096];
    let n = loop {
        let _ = sock.write_all(b" ").await;
        tokio::select! {
            n = sock.read(&mut response) => break n.unwrap(),
            _ = tokio::time::sleep(Duration::from_millis(100)) => {}
        }
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "the engine never gave up on the trickle"
        );
    };
    let head = String::from_utf8_lossy(&response[..n]);
    assert!(head.starts_with("HTTP/1.1 408"), "{head}");
    assert!(started.elapsed() < Duration::from_secs(3));
}

#[tokio::test]
async fn header_only_stages_can_turn_a_request_away_before_its_body_is_read() {
    // Review finding: the body used to be read before any stage ran, so a deny
    // stage could not stop an upload from being buffered.
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut registry = policy_engine::Registry::with_builtins();
    registry.register_stage("deny_blocked", |_, _| {
        struct Deny;
        #[async_trait::async_trait]
        impl policy_engine::plugin::Stage for Deny {
            fn phases(&self) -> policy_engine::plugin::Phases {
                policy_engine::plugin::Phases::REQUEST
            }
            async fn on_request(
                &self,
                _req: &mut policy_engine::plugin::RequestCtx,
            ) -> Result<policy_engine::plugin::Action, policy_engine::plugin::StageError>
            {
                Ok(policy_engine::plugin::Action::Deny(
                    policy_engine::error::ApiError::forbidden("blocked", "blocked by header"),
                ))
            }
        }
        Ok(std::sync::Arc::new(Deny))
    });
    let policies = r#"
policies:
  - name: header-gate
    priority: 0
    match: { headers: [ { name: x-block, present: true } ] }
    request: [ { stage: deny_blocked } ]
  - name: enhance
    priority: 100
    match: { method: POST, path: /v1/videos/generations, content_type: json }
    request:
      - stage: prompt_enhancer
        with: { llm: enhancer, style: video }
"#;
    let h = Harness::builder()
        .registry(registry)
        .policies(policies)
        .start()
        .await;
    let mut sock = tokio::net::TcpStream::connect(h.addr).await.unwrap();
    // 5 MB promised, none sent: a stage that insisted on the body first would hang here.
    sock.write_all(b"POST /v1/videos/generations HTTP/1.1\r\nhost: x\r\nx-block: 1\r\ncontent-type: application/json\r\ncontent-length: 5000000\r\n\r\n")
        .await
        .unwrap();
    let mut buf = vec![0u8; 4096];
    let n = tokio::time::timeout(Duration::from_secs(2), sock.read(&mut buf))
        .await
        .expect("the header-only stage must answer without waiting for the body")
        .unwrap();
    let head = String::from_utf8_lossy(&buf[..n]);
    assert!(head.starts_with("HTTP/1.1 403"), "{head}");
    assert_eq!(h.mock.state.llm_call_count(), 0);
}

#[tokio::test]
async fn http2_clients_work_and_are_proxied_to_an_http1_upstream() {
    use http_body_util::{BodyExt, Full};
    use hyper_util::client::legacy::Client;
    use hyper_util::rt::TokioExecutor;

    let h = Harness::with_policies(&video_policy("")).await;
    // Cleartext HTTP/2 with prior knowledge: what gRPC-style and internal clients use.
    let client = Client::builder(TokioExecutor::new())
        .http2_only(true)
        .build_http::<Full<bytes::Bytes>>();
    let req = http::Request::post(format!("http://{}/v1/videos/generations", h.addr))
        .header("content-type", "application/json")
        .body(Full::new(bytes::Bytes::from(t2v("over h2"))))
        .unwrap();
    let resp = client.request(req).await.expect("h2 request");
    assert_eq!(resp.version(), http::Version::HTTP_2);
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["x-policy-prompt-enhanced"], "yes");
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(!body.is_empty());
    assert_eq!(
        h.mock.state.last_upstream().json()["prompt"],
        "ENHANCED[over h2]"
    );
    // The h2 :authority became a Host / x-forwarded-host the upstream can see.
    assert!(
        h.mock
            .state
            .last_upstream()
            .header("x-forwarded-host")
            .is_some()
    );
}

#[tokio::test]
async fn a_client_cannot_delete_headers_stages_add_by_naming_them_in_connection() {
    // Review finding: `Connection: x-safe-mode` used to make the proxy strip the
    // header a stage had just set, because hop-by-hop stripping ran after stages.
    let policies = r#"
policies:
  - name: enforce
    request:
      - stage: request_headers
        with: { set: { x-safe-mode: strict } }
  - name: enhance
    match: { method: POST, path: /v1/videos/generations, content_type: json }
    request:
      - stage: prompt_enhancer
        with: { llm: enhancer, style: video }
"#;
    let h = Harness::with_policies(policies).await;
    let resp = h
        .request(
            "POST",
            "/v1/videos/generations",
            &[
                ("content-type", "application/json"),
                (
                    "connection",
                    "x-safe-mode, x-policy-prompt-enhanced, x-client-hop",
                ),
                ("x-client-hop", "1"),
            ],
            t2v("a cat"),
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    let seen = h.mock.state.last_upstream();
    assert_eq!(
        seen.header("x-safe-mode"),
        Some("strict"),
        "a stage's header must reach the upstream"
    );
    assert_eq!(
        seen.header("x-policy-prompt-enhanced"),
        Some("1"),
        "so must the enhancer's marker"
    );
    assert!(
        seen.header("x-client-hop").is_none(),
        "headers the client declared hop-by-hop are still dropped"
    );
}

#[tokio::test]
async fn a_request_abandoned_before_the_response_is_still_logged_and_counted() {
    // Review finding: when the client hung up while the engine was still waiting
    // for the upstream, nothing was logged and no metric moved.
    let h = Harness::builder().start().await;
    let addr = h.addr;
    let call = tokio::spawn(async move {
        call(
            addr,
            "GET",
            "/slow?ms=3000",
            &[("x-request-id", "abandoned-1")],
            "",
        )
        .await
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    call.abort();

    let lines = h.wait_for_access_lines(1).await;
    assert_eq!(lines[0]["id"], "abandoned-1");
    assert_eq!(lines[0]["outcome"], "aborted");
    assert_eq!(lines[0]["status"], 499);
    assert_eq!(lines[0]["route"], "proxy:media");
    assert!(lines[0]["duration_ms"].as_f64().unwrap() >= 250.0);
    let metrics = h.engine.metrics().render();
    assert!(
        metrics.contains(r#"policy_http_requests_total{class="4xx",route="proxy:media"} 1"#),
        "{metrics}"
    );
    assert!(
        metrics.contains("policy_http_inflight_requests 0"),
        "{metrics}"
    );
}
