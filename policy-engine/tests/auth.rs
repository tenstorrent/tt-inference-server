// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Integration tests for built-in Bearer API-key authentication (`bearer_auth`).

mod common;

use std::path::Path;

use common::*;
use http::{HeaderMap, Method, StatusCode};
use policy_engine::Registry;
use policy_engine::config::loader::load_path_with_env;
use policy_engine::config::parse_str;
use policy_engine::engine::Engine;
use policy_engine::engine::matcher::Tri;
use policy_engine::engine::snapshot::{BuildOptions, Snapshot};
use policy_engine::http::client::ClientCache;
use policy_engine::observability::access_log::AccessLog;
use policy_engine::observability::metrics::Metrics;
use policy_engine::plugin::RequestView;

const AUTH_AND_PUP_POLICIES: &str = r#"
policies:
  - name: bearer-auth
    priority: 0
    match:
      not:
        method: [GET, HEAD]
        path: /health
    request:
      - stage: bearer_auth
        with:
          token_file: keys.txt
  - name: flux3-pup
    priority: 110
    match:
      method: POST
      path: /v1/generations/black-forest-labs/flux-3-image-klein
      content_type: json
    request:
      - stage: pup
        with: &pup
          url: http://MOCK_ADDR/v1/flux3/upsample
    response:
      - stage: pup
        with: *pup
  - name: pup-status
    priority: 100
    match:
      method: GET
      path: /v1/prompt-enhancement/status
    route:
      handler: pup_status
      with:
        url: http://MOCK_ADDR/v1/flux3/upsample
"#;

#[tokio::test]
async fn bearer_auth_gates_routes_handlers_and_pup_while_leaving_health_open() {
    let h = Harness::builder()
        .file("keys.txt", "sk-secret-alpha\n")
        .policies(AUTH_AND_PUP_POLICIES)
        .start()
        .await;

    // 1. GET and HEAD /health bypass auth.
    let resp = h.request("GET", "/health", &[], "").await;
    assert_eq!(resp.status, StatusCode::OK);
    let resp = h.request("HEAD", "/health", &[], "").await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(h.mock.state.requests.lock().unwrap().len(), 2);

    // 2. POST /health does NOT bypass auth.
    let resp = h.request("POST", "/health", &[], "").await;
    assert_eq!(resp.status, StatusCode::UNAUTHORIZED);
    assert_eq!(
        resp.header("www-authenticate"),
        Some("Bearer realm=\"policy-engine\"")
    );
    assert_eq!(resp.json()["error"]["code"], "unauthorized");

    // 3. Path traversal out of /health is normalized and rejected with 401.
    let resp = h.request("GET", "/health/../v1/models", &[], "").await;
    assert_eq!(resp.status, StatusCode::UNAUTHORIZED);

    // 4. Unauthenticated request to a PUP route is rejected BEFORE PUP or upstream is called.
    let resp = h
        .request(
            "POST",
            "/v1/generations/black-forest-labs/flux-3-image-klein",
            &[("content-type", "application/json")],
            r#"{"prompt":"a red fox"}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::UNAUTHORIZED);
    assert!(
        h.mock.state.pup_requests.lock().unwrap().is_empty(),
        "PUP upsampler must not be called for unauthenticated requests"
    );
    assert_eq!(
        h.mock.state.requests.lock().unwrap().len(),
        2,
        "upstream must not receive unauthenticated requests"
    );

    // 5. Own handler (/v1/prompt-enhancement/status) is also gated.
    let resp = h
        .request("GET", "/v1/prompt-enhancement/status", &[], "")
        .await;
    assert_eq!(resp.status, StatusCode::UNAUTHORIZED);

    // 6. Wrong token, wrong scheme, and duplicate Authorization headers are rejected.
    for headers in [
        vec![("authorization", "Bearer wrong-key")],
        vec![("authorization", "Basic not-bearer")],
        vec![
            ("authorization", "Bearer sk-secret-alpha"),
            ("authorization", "Bearer other"),
        ],
    ] {
        let resp = h.request("GET", "/v1/models", &headers, "").await;
        assert_eq!(resp.status, StatusCode::UNAUTHORIZED);
    }

    // 7. Valid token (including case-insensitive Bearer scheme) succeeds and forwards header.
    let resp = h
        .request(
            "GET",
            "/v1/prompt-enhancement/status",
            &[("authorization", "bearer sk-secret-alpha")],
            "",
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);

    let resp = h
        .request(
            "POST",
            "/v1/generations/black-forest-labs/flux-3-image-klein",
            &[
                ("content-type", "application/json"),
                ("authorization", "Bearer sk-secret-alpha"),
            ],
            r#"{"prompt":"a red fox"}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(h.mock.state.pup_requests.lock().unwrap().len(), 1);
    assert_eq!(
        h.mock.state.last_upstream().header("authorization"),
        Some("Bearer sk-secret-alpha"),
        "Authorization is forwarded by default"
    );

    // 8. Access logs record auth.result and never leak the bearer token.
    let lines = h.access_lines();
    assert!(
        lines
            .iter()
            .any(|l| l["fields"]["auth.result"] == "missing")
    );
    assert!(
        lines
            .iter()
            .any(|l| l["fields"]["auth.result"] == "invalid")
    );
    assert!(lines.iter().any(|l| l["fields"]["auth.result"] == "ok"));
    assert!(
        lines
            .iter()
            .all(|l| !l.to_string().contains("sk-secret-alpha")),
        "bearer token must never appear in access logs"
    );
}

#[tokio::test]
async fn strip_header_removes_authorization_before_forwarding_upstream() {
    let h = Harness::builder()
        .file("keys.txt", "sk-client-only\n")
        .policies(
            r#"
policies:
  - name: bearer-auth
    priority: 0
    request:
      - stage: bearer_auth
        with:
          token_file: keys.txt
          strip_header: true
          realm: tt-api
"#,
        )
        .start()
        .await;

    let denied = h.request("GET", "/v1/models", &[], "").await;
    assert_eq!(denied.status, StatusCode::UNAUTHORIZED);
    assert_eq!(
        denied.header("www-authenticate"),
        Some("Bearer realm=\"tt-api\"")
    );

    let ok = h
        .request(
            "GET",
            "/v1/models",
            &[("authorization", "Bearer sk-client-only")],
            "",
        )
        .await;
    assert_eq!(ok.status, StatusCode::OK);
    assert_eq!(
        h.mock.state.last_upstream().header("authorization"),
        None,
        "strip_header must remove Authorization before forwarding"
    );
}

#[tokio::test]
async fn token_file_supports_zero_downtime_rotation_on_reload() {
    let h = Harness::builder()
        .file("keys.txt", "sk-key-v1\nsk-key-v2\n")
        .policies(
            r#"
policies:
  - name: bearer-auth
    priority: 0
    request:
      - stage: bearer_auth
        with:
          token_file: keys.txt
"#,
        )
        .start()
        .await;

    // Both keys accepted during overlap window.
    for key in ["sk-key-v1", "sk-key-v2"] {
        let resp = h
            .request(
                "GET",
                "/v1/models",
                &[("authorization", &format!("Bearer {key}"))],
                "",
            )
            .await;
        assert_eq!(resp.status, StatusCode::OK);
    }

    // Retire v1 and hot-reload.
    std::fs::write(
        h.config_path.parent().unwrap().join("keys.txt"),
        "sk-key-v2\n",
    )
    .unwrap();
    h.engine.reload().await.unwrap();

    let old_resp = h
        .request(
            "GET",
            "/v1/models",
            &[("authorization", "Bearer sk-key-v1")],
            "",
        )
        .await;
    assert_eq!(old_resp.status, StatusCode::UNAUTHORIZED);

    let new_resp = h
        .request(
            "GET",
            "/v1/models",
            &[("authorization", "Bearer sk-key-v2")],
            "",
        )
        .await;
    assert_eq!(new_resp.status, StatusCode::OK);
}

#[test]
fn missing_token_env_fails_closed_on_run_but_passes_check_mode() {
    let cfg = parse_str(
        r#"
upstreams: { media: { url: "http://127.0.0.1:8000" } }
default_upstream: media
policies:
  - name: bearer-auth
    priority: 0
    request:
      - stage: bearer_auth
        with:
          token_env: POLICY_ENGINE_TEST_UNSET_KEY_99999
"#,
    )
    .unwrap();
    let loaded = policy_engine::config::Loaded {
        config: cfg,
        base_dir: std::path::PathBuf::from("."),
        files: Vec::new(),
    };

    let run_res = Engine::new(
        loaded.clone(),
        None,
        Registry::with_builtins(),
        AccessLog::disabled(),
        BuildOptions {
            require_secrets: true,
        },
    );
    assert!(
        run_res.is_err(),
        "run mode must fail closed when token_env is unset"
    );

    let check_res = Snapshot::build(
        &loaded,
        &Registry::with_builtins(),
        &Metrics::new(),
        &ClientCache::default(),
        1,
        &BuildOptions {
            require_secrets: false,
        },
    );
    assert!(
        check_res.is_ok(),
        "check mode must validate config without secrets present"
    );
}

#[test]
fn shipped_config_enables_bearer_auth_via_env_and_exempts_health() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config/policy-engine.yml");
    let loaded = load_path_with_env(&path, &|name| match name {
        "POLICY_ENGINE_AUTH_ENABLED" => Some("true".into()),
        _ => None,
    })
    .unwrap();

    // Fail-closed if POLICY_ENGINE_API_KEY is unset when require_secrets=true.
    assert!(
        Snapshot::build(
            &loaded,
            &Registry::with_builtins(),
            &Metrics::new(),
            &ClientCache::default(),
            1,
            &BuildOptions {
                require_secrets: true
            },
        )
        .is_err()
    );

    // Check/explain mode validates the full shipped config and verifies routing rules.
    let snap = Snapshot::build(
        &loaded,
        &Registry::with_builtins(),
        &Metrics::new(),
        &ClientCache::default(),
        1,
        &BuildOptions {
            require_secrets: false,
        },
    )
    .unwrap();

    let empty = HeaderMap::new();
    let explain = |method: Method, req_path: &str| {
        snap.explain(&RequestView {
            method: &method,
            path: req_path,
            query: None,
            headers: &empty,
            peer: "127.0.0.1:0".parse().unwrap(),
            body: None,
        })
    };

    let verdict = |method: Method, req_path: &str| {
        explain(method, req_path)
            .policies
            .into_iter()
            .find(|(n, _, _)| &**n == "bearer-auth")
            .expect("bearer-auth policy present")
            .2
    };

    assert_eq!(verdict(Method::GET, "/health"), Tri::No);
    assert_eq!(verdict(Method::HEAD, "/health"), Tri::No);
    assert_eq!(verdict(Method::POST, "/health"), Tri::Yes);
    assert_eq!(
        verdict(Method::GET, "/v1/prompt-enhancement/status"),
        Tri::Yes
    );
    assert_eq!(
        verdict(
            Method::POST,
            "/v1/generations/black-forest-labs/flux-3-image-klein"
        ),
        Tri::Yes
    );
    assert_eq!(
        verdict(Method::POST, "/v1/generations/ideogram-ai/ideogram-4.6"),
        Tri::Yes
    );
}

#[tokio::test]
async fn bearer_auth_rejects_before_buffering_body_even_with_json_match_policies() {
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let h = Harness::builder()
        .file("keys.txt", "sk-secret\n")
        .policies(
            r#"
policies:
  - name: universal
    priority: 0
    response:
      - stage: response_headers
        with: { set: { x-served-by: tt-policy-engine } }
  - name: bearer-auth
    priority: 0
    request:
      - stage: bearer_auth
        with: { token_file: keys.txt }
  - name: image-enhance
    priority: 100
    match:
      method: POST
      path: /v1/images/generations
      content_type: json
      json:
        - { pointer: /structured_prompt, exists: false }
    request:
      - stage: prompt_enhancer
        with: { llm: enhancer, style: image }
"#,
        )
        .start()
        .await;

    // 1. Unauthenticated request with a 5 MB promised unsent body must be rejected
    //    immediately with 401 without waiting for a single byte of body.
    let mut sock = tokio::net::TcpStream::connect(h.addr).await.unwrap();
    sock.write_all(
        b"POST /v1/images/generations HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: 5000000\r\n\r\n",
    )
    .await
    .unwrap();
    let mut buf = vec![0u8; 4096];
    let n = tokio::time::timeout(Duration::from_secs(2), sock.read(&mut buf))
        .await
        .expect("bearer_auth must reject without waiting for the body")
        .unwrap();
    let head = String::from_utf8_lossy(&buf[..n]);
    assert!(head.starts_with("HTTP/1.1 401"), "{head}");
    assert!(
        head.to_ascii_lowercase()
            .contains("x-served-by: tt-policy-engine"),
        "universal response headers still apply on 401: {head}"
    );

    // 2. Unauthenticated request with malformed JSON returns 401, not 400 ambiguous_body.
    let bad = h
        .request(
            "POST",
            "/v1/images/generations",
            &[("content-type", "application/json")],
            "{not-valid-json",
        )
        .await;
    assert_eq!(bad.status, StatusCode::UNAUTHORIZED);
    assert_eq!(h.mock.state.llm_call_count(), 0);

    // 3. Authenticated request proceeds to json-matched policy normally.
    let ok = h
        .request(
            "POST",
            "/v1/images/generations",
            &[
                ("content-type", "application/json"),
                ("authorization", "Bearer sk-secret"),
            ],
            r#"{"prompt":"a red fox"}"#,
        )
        .await;
    assert_eq!(ok.status, StatusCode::OK);
    assert_eq!(h.mock.state.llm_call_count(), 1);
}
