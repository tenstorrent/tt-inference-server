// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The admin listener and hot reload.

mod common;

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use common::*;
use http::StatusCode;
use policy_engine::engine::Engine;
use policy_engine::http::admin;
use tokio::net::TcpListener;
use tokio::sync::watch;

async fn start_admin(engine: Arc<Engine>) -> (SocketAddr, watch::Sender<bool>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, mut stopped) = watch::channel(false);
    tokio::spawn(admin::serve(engine, listener, async move {
        let _ = stopped.wait_for(|s| *s).await;
    }));
    (addr, stop)
}

const NO_POLICIES: &str = "";

const VIDEO_ENHANCE: &str = r#"
policies:
  - name: video-enhance
    match: { method: POST, path: /v1/videos/generations, content_type: json }
    request:
      - stage: prompt_enhancer
        with: { llm: enhancer, style: video }
"#;

#[tokio::test]
async fn health_readiness_metrics_and_policy_listing() {
    let h = Harness::with_policies(VIDEO_ENHANCE).await;
    let (admin, _stop) = start_admin(h.engine.clone()).await;
    h.post_json("/v1/videos/generations", &t2v("m")).await;
    h.wait_for_access_lines(1).await;

    let r = call(admin, "GET", "/healthz", &[], "").await;
    assert_eq!((r.status, r.text().as_str()), (StatusCode::OK, "ok\n"));

    let r = call(admin, "GET", "/readyz", &[], "").await;
    assert_eq!(
        r.json(),
        serde_json::json!({"status": "ready", "generation": 1})
    );

    let r = call(admin, "GET", "/metrics", &[], "").await;
    assert!(
        r.header("content-type")
            .unwrap()
            .starts_with("text/plain; version=0.0.4")
    );
    let text = r.text();
    for series in [
        "policy_http_requests_total",
        "policy_http_request_duration_seconds_bucket",
        "policy_stage_outcomes_total{outcome=\"ok\",policy=\"video-enhance\",stage=\"prompt_enhancer\"} 1",
        "policy_llm_requests_total{llm=\"enhancer\",outcome=\"ok\"} 1",
        "policy_enhancer_results_total",
        "policy_upstream_ttfb_seconds",
        "policy_config_generation 1",
        "policy_http_inflight_requests",
    ] {
        assert!(text.contains(series), "missing {series}\n{text}");
    }

    let r = call(admin, "GET", "/admin/policies", &[], "").await;
    let v = r.json();
    assert_eq!(v["generation"], 1);
    assert_eq!(v["default_route"], "proxy:media");
    assert_eq!(v["policies"][0]["name"], "video-enhance");
    assert_eq!(v["policies"][0]["request"][0]["stage"], "prompt_enhancer");
    assert_eq!(v["policies"][0]["request"][0]["on_error"], "continue");

    assert_eq!(
        call(admin, "GET", "/nope", &[], "").await.status,
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn reload_swaps_in_new_policies_without_dropping_requests() {
    let h = Harness::builder().policies(NO_POLICIES).start().await;
    let (admin, _stop) = start_admin(h.engine.clone()).await;

    h.post_json("/v1/videos/generations", &t2v("before")).await;
    assert_eq!(
        h.mock.state.last_upstream().json()["prompt"],
        "before",
        "no policy yet"
    );

    // A request already in flight when the reload lands must complete normally.
    let addr = h.addr;
    let in_flight = tokio::spawn(async move { call(addr, "GET", "/slow?ms=500", &[], "").await });
    tokio::time::sleep(Duration::from_millis(100)).await;

    let text = h.engine.snapshot().files.len(); // sanity: one file
    assert_eq!(text, 1);
    let current = std::fs::read_to_string(&h.config_path).unwrap();
    h.rewrite_config(&format!("{current}\n{VIDEO_ENHANCE}"));
    let r = call(admin, "POST", "/admin/reload", &[], "").await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_eq!(r.json()["generation"], 2);
    assert_eq!(r.json()["policies"], 1);

    h.post_json("/v1/videos/generations", &t2v("after")).await;
    assert_eq!(
        h.mock.state.last_upstream().json()["prompt"],
        "ENHANCED[after]",
        "new policy is live"
    );
    assert_eq!(
        in_flight.await.unwrap().status,
        StatusCode::OK,
        "the in-flight request was not disturbed"
    );

    let metrics = call(admin, "GET", "/metrics", &[], "").await.text();
    assert!(metrics.contains("policy_config_generation 2"));
    assert!(metrics.contains(r#"policy_config_reloads_total{result="ok"} 1"#));
}

#[tokio::test]
async fn a_bad_config_is_rejected_and_the_running_one_keeps_serving() {
    let h = Harness::with_policies(VIDEO_ENHANCE).await;
    let (admin, _stop) = start_admin(h.engine.clone()).await;

    let good = std::fs::read_to_string(&h.config_path).unwrap();
    for (label, broken) in [
        ("yaml syntax", format!("{good}\n  - : : not yaml")),
        (
            "unknown stage",
            format!("{good}\n  - name: bad\n    request: [ {{ stage: nope }} ]\n"),
        ),
        (
            "typo in a key",
            good.replace("content_type:", "content_typ:"),
        ),
        ("missing file", String::new()),
    ] {
        if label == "missing file" {
            std::fs::remove_file(&h.config_path).unwrap();
        } else {
            h.rewrite_config(&broken);
        }
        let r = call(admin, "POST", "/admin/reload", &[], "").await;
        assert!(
            r.status == StatusCode::UNPROCESSABLE_ENTITY
                || r.status == StatusCode::INTERNAL_SERVER_ERROR,
            "{label}: {} {}",
            r.status,
            r.text()
        );
        assert_eq!(r.json()["status"], "rejected", "{label}");
        assert!(!r.json()["error"].as_str().unwrap().is_empty());

        // Still serving the previous generation, enhancement intact.
        h.post_json("/v1/videos/generations", &t2v(label)).await;
        assert_eq!(
            h.mock.state.last_upstream().json()["prompt"],
            format!("ENHANCED[{label}]"),
            "{label}"
        );
        assert_eq!(h.engine.snapshot().generation, 1, "{label}");
    }
    let metrics = call(admin, "GET", "/metrics", &[], "").await.text();
    assert!(
        metrics.contains(r#"policy_config_reloads_total{result="error"} 4"#),
        "{metrics}"
    );
    assert!(metrics.contains("policy_config_generation 1"));
}

#[tokio::test]
async fn policy_directories_are_reloaded_too() {
    let h = Harness::builder()
        .top("policies_dir: policies")
        .file("policies/00-placeholder.yml", "# nothing yet\n")
        .start()
        .await;
    let (admin, _stop) = start_admin(h.engine.clone()).await;
    let dir = h.config_path.parent().unwrap().join("policies");

    let r = call(admin, "POST", "/admin/reload", &[], "").await;
    assert_eq!(r.json()["policies"], 0);

    std::fs::write(
        dir.join("10-video.yml"),
        "name: video-enhance\nmatch: { method: POST, path: /v1/videos/generations }\nrequest:\n  - stage: prompt_enhancer\n    with: { llm: enhancer }\n---\nname: stamp\npriority: 1\nresponse:\n  - stage: response_headers\n    with: { set: { x-from-dir: yes } }\n",
    )
    .unwrap();
    let r = call(admin, "POST", "/admin/reload", &[], "").await;
    assert_eq!(r.json()["policies"], 2, "{}", r.text());
    assert_eq!(
        r.json()["files"].as_array().unwrap().len(),
        3,
        "main config + two policy files"
    );

    let resp = h
        .post_json("/v1/videos/generations", &t2v("from a directory"))
        .await;
    assert_eq!(resp.header("x-from-dir"), Some("yes"));
    assert_eq!(
        h.mock.state.last_upstream().json()["prompt"],
        "ENHANCED[from a directory]"
    );
}

#[tokio::test]
async fn reload_applies_the_concurrency_limit_and_reports_settings_that_need_a_restart() {
    let h = Harness::builder().policies(NO_POLICIES).start().await;
    let (admin, _stop) = start_admin(h.engine.clone()).await;
    let original = std::fs::read_to_string(&h.config_path).unwrap();

    // Unlimited to begin with: a request alongside a slow one is fine.
    let addr = h.addr;
    let slow = tokio::spawn(async move { call(addr, "GET", "/slow?ms=400", &[], "").await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(h.get("/fast").await.status, StatusCode::OK);
    slow.await.unwrap();

    // The new file limits concurrency (live at once) and also touches settings
    // that are only read at startup (which the reload has to call out).
    h.rewrite_config(&original.replace(
        "  admin_listen: null\n",
        "  admin_listen: null\n  max_inflight_requests: 1\n  worker_threads: 3\n  header_read_timeout: 3s\n",
    ));
    let r = call(admin, "POST", "/admin/reload", &[], "").await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let mut restart: Vec<String> = r.json()["restart_required"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    restart.sort();
    assert_eq!(
        restart,
        ["server.header_read_timeout", "server.worker_threads"]
    );

    let slow = tokio::spawn(async move { call(addr, "GET", "/slow?ms=600", &[], "").await });
    tokio::time::sleep(Duration::from_millis(150)).await;
    let shed = h.get("/fast").await;
    assert_eq!(
        shed.status,
        StatusCode::SERVICE_UNAVAILABLE,
        "the new limit is live"
    );
    assert_eq!(slow.await.unwrap().status, StatusCode::OK);
    assert_eq!(h.get("/fast").await.status, StatusCode::OK);

    // Putting the startup-only settings back means nothing is pending a restart.
    h.rewrite_config(&original);
    let r = call(admin, "POST", "/admin/reload", &[], "").await;
    assert_eq!(r.json()["restart_required"], serde_json::json!([]));
}

#[tokio::test]
async fn a_reload_that_changes_the_body_limits_takes_effect_and_cannot_wedge_buffering() {
    // The memory budget used to be sized once at startup, so raising
    // `max_body_bytes` past it on reload made every large body fail forever.
    let h = Harness::builder()
        .server("max_body_bytes: 1MiB\nmax_buffered_bytes: 2MiB")
        .policies(VIDEO_ENHANCE)
        .start()
        .await;
    let (admin, _stop) = start_admin(h.engine.clone()).await;
    let original = std::fs::read_to_string(&h.config_path).unwrap();
    let body = |bytes: usize| {
        format!(
            r#"{{"prompt":"a","pad":"{}"}}"#,
            "x".repeat(bytes.saturating_sub(30))
        )
    };

    let three_mib = body(3 << 20);
    let r = h.post_json("/v1/videos/generations", &three_mib).await;
    assert_eq!(r.status, StatusCode::PAYLOAD_TOO_LARGE);

    h.rewrite_config(&original.replace(
        "max_body_bytes: 1MiB\n  max_buffered_bytes: 2MiB",
        "max_body_bytes: 4MiB\n  max_buffered_bytes: 8MiB",
    ));
    let r = call(admin, "POST", "/admin/reload", &[], "").await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let r = h.post_json("/v1/videos/generations", &three_mib).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_eq!(h.mock.state.last_upstream().json()["prompt"], "ENHANCED[a]");

    h.rewrite_config(&original.replace(
        "max_body_bytes: 1MiB\n  max_buffered_bytes: 2MiB",
        "max_body_bytes: 100KiB\n  max_buffered_bytes: 200KiB",
    ));
    assert_eq!(
        call(admin, "POST", "/admin/reload", &[], "").await.status,
        StatusCode::OK
    );
    let r = h
        .post_json("/v1/videos/generations", &body(150 << 10))
        .await;
    assert_eq!(
        r.status,
        StatusCode::PAYLOAD_TOO_LARGE,
        "the smaller limit is live"
    );
    let r = h.post_json("/v1/videos/generations", &body(50 << 10)).await;
    assert_eq!(r.status, StatusCode::OK);
}
