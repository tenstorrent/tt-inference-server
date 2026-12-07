// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The `pup` stage, end to end: prompts are upsampled by default, the client
//! can opt out or demand PUP, and the response reports what happened.

mod common;

use std::time::Duration;

use common::*;
use http::StatusCode;
use serde_json::json;

const PATH: &str = "/v1/generations/black-forest-labs/flux-3-image-klein";

fn policy(extra_with: &str) -> String {
    format!(
        r#"
policies:
  - name: pup
    match: {{ method: POST, path: {PATH}, content_type: json }}
    request:
      - stage: pup
        with: {{ url: "http://MOCK_ADDR/v1/flux3/upsample" {extra_with} }}
    response:
      - stage: pup
        with: {{ url: "http://MOCK_ADDR/v1/flux3/upsample" {extra_with} }}
"#
    )
}

fn failing(status: u16) -> PupBehavior {
    PupBehavior {
        status,
        ..PupBehavior::default()
    }
}

#[tokio::test]
async fn prompt_is_upsampled_by_default() {
    let h = Harness::with_policies(&policy("")).await;
    let resp = h
        .post_json(PATH, r#"{"prompt":"a red fox","seed":7}"#)
        .await;
    assert_eq!(resp.status, StatusCode::OK);

    assert_eq!(
        h.mock.state.last_pup().json(),
        json!({"prompt": "a red fox"})
    );
    assert_eq!(
        h.mock.state.last_upstream().json(),
        json!({"prompt": "UPSAMPLED[a red fox]", "seed": 7})
    );

    let body = resp.json();
    assert_eq!(body["ok"], true);
    assert_eq!(body["original_prompt"], "a red fox");
    assert_eq!(body["upsampled_prompt"], "UPSAMPLED[a red fox]");
    assert_eq!(body["pup"], json!({"applied": true, "reason": null}));
    assert_eq!(resp.header("x-policy-pup"), Some("applied"));
}

#[tokio::test]
async fn pup_true_is_the_same_as_the_default() {
    let h = Harness::with_policies(&policy("")).await;
    let resp = h
        .post_json(PATH, r#"{"prompt":"a red fox","pup":true}"#)
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(h.mock.state.pup_call_count(), 1);
    assert_eq!(resp.json()["pup"]["applied"], true);
    assert!(h.mock.state.last_upstream().json().get("pup").is_none());
}

#[tokio::test]
async fn client_can_turn_pup_off() {
    let h = Harness::with_policies(&policy("")).await;
    for field in [r#""pup":false"#, r#""pup":{"enabled":false}"#] {
        let resp = h
            .post_json(PATH, &format!(r#"{{"prompt":"a red fox",{field}}}"#))
            .await;
        assert_eq!(resp.status, StatusCode::OK);
        assert_eq!(
            h.mock.state.last_upstream().json(),
            json!({"prompt": "a red fox"})
        );
        let body = resp.json();
        assert_eq!(body["original_prompt"], "a red fox");
        assert_eq!(body["upsampled_prompt"], json!(null));
        assert_eq!(
            body["pup"],
            json!({"applied": false, "reason": "pup disabled by request"})
        );
        assert_eq!(resp.header("x-policy-pup"), Some("disabled"));
    }
    assert_eq!(h.mock.state.pup_call_count(), 0);
}

#[tokio::test]
async fn required_with_pup_disabled_is_a_400_before_anything_runs() {
    let h = Harness::with_policies(&policy("")).await;
    let resp = h
        .post_json(
            PATH,
            r#"{"prompt":"a red fox","pup":{"enabled":false,"required":true}}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::BAD_REQUEST);
    let error = &resp.json()["error"];
    assert_eq!(error["code"], "pup_conflicting_options");
    assert_eq!(
        error["message"],
        "pup.required cannot be true when pup.enabled is false"
    );
    assert_eq!(h.mock.state.pup_call_count(), 0);
    assert!(h.mock.state.upstream_requests().is_empty());
}

#[tokio::test]
async fn malformed_pup_options_are_a_400() {
    let h = Harness::with_policies(&policy("")).await;
    for field in [
        r#""pup":"yes""#,
        r#""pup":{"enabled":"no"}"#,
        r#""pup":{"required":1}"#,
        r#""pup":{"strength":2}"#,
    ] {
        let resp = h
            .post_json(PATH, &format!(r#"{{"prompt":"a red fox",{field}}}"#))
            .await;
        assert_eq!(resp.status, StatusCode::BAD_REQUEST, "{field}");
        assert_eq!(resp.json()["error"]["code"], "invalid_request", "{field}");
    }
    assert!(h.mock.state.upstream_requests().is_empty());
}

#[tokio::test]
async fn failure_falls_back_to_the_original_prompt() {
    let down = "pup service unavailable";
    for (behavior, reason) in [
        (failing(500), down),
        (failing(503), down),
        (failing(429), "pup service busy"),
        (
            PupBehavior {
                reply: PupReply::Raw("not json".into()),
                ..PupBehavior::default()
            },
            down,
        ),
        (
            PupBehavior {
                reply: PupReply::Caption(String::new()),
                ..PupBehavior::default()
            },
            down,
        ),
    ] {
        let h = Harness::with_policies(&policy("")).await;
        h.mock.state.set_pup(behavior.clone());
        let resp = h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await;
        assert_eq!(resp.status, StatusCode::OK, "{behavior:?}");
        assert_eq!(
            h.mock.state.last_upstream().json(),
            json!({"prompt": "a red fox"})
        );
        let body = resp.json();
        assert_eq!(body["original_prompt"], "a red fox");
        assert_eq!(body["upsampled_prompt"], json!(null));
        assert_eq!(
            body["pup"],
            json!({"applied": false, "reason": reason}),
            "{behavior:?}"
        );
        assert_eq!(resp.header("x-policy-pup"), Some("unavailable"));
    }
}

#[tokio::test]
async fn unreachable_pup_falls_back() {
    let policies = format!(
        r#"
policies:
  - name: pup
    match: {{ method: POST, path: {PATH}, content_type: json }}
    request:
      - stage: pup
        with: {{ url: "http://127.0.0.1:9/v1/flux3/upsample" }}
    response:
      - stage: pup
        with: {{ url: "http://127.0.0.1:9/v1/flux3/upsample" }}
"#
    );
    let h = Harness::with_policies(&policies).await;
    let resp = h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["pup"]["reason"], "pup service unavailable");
}

#[tokio::test]
async fn slow_pup_times_out_and_falls_back() {
    let h = Harness::with_policies(&policy(", timeout: 100ms")).await;
    h.mock.state.set_pup(PupBehavior {
        delay: Duration::from_secs(5),
        ..PupBehavior::default()
    });
    let started = std::time::Instant::now();
    let resp = h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await;
    assert_eq!(resp.status, StatusCode::OK);
    assert!(started.elapsed() < Duration::from_secs(3));
    assert_eq!(resp.json()["pup"]["reason"], "pup service unavailable");
}

#[tokio::test]
async fn required_pup_failure_is_a_503_and_nothing_is_generated() {
    let h = Harness::with_policies(&policy("")).await;
    h.mock.state.set_pup(failing(500));
    let resp = h
        .post_json(PATH, r#"{"prompt":"a red fox","pup":{"required":true}}"#)
        .await;
    assert_eq!(resp.status, StatusCode::SERVICE_UNAVAILABLE);
    let err = resp.json();
    assert_eq!(err["error"]["code"], "pup_unavailable");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("pup.required is true")
    );
    assert_eq!(resp.header("retry-after"), Some("1"));
    assert!(h.mock.state.upstream_requests().is_empty());
}

#[tokio::test]
async fn required_pup_success_is_applied() {
    let h = Harness::with_policies(&policy("")).await;
    let resp = h
        .post_json(PATH, r#"{"prompt":"a red fox","pup":{"required":true}}"#)
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["pup"]["applied"], true);
}

#[tokio::test]
async fn pup_rejecting_the_request_is_reported_as_such() {
    let h = Harness::with_policies(&policy("")).await;
    h.mock.state.set_pup(failing(400));
    let resp = h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(
        resp.json()["pup"]["reason"],
        "pup service rejected the request"
    );
}

#[tokio::test]
async fn reference_images_go_to_pup_as_data_urls() {
    let h = Harness::with_policies(&policy("")).await;
    let resp = h
        .post_json(
            PATH,
            r#"{"prompt":"make it night","images":["data:image/png;base64,AAAA",{"b64_json":"QkJC"}]}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    let sent = h.mock.state.last_pup().json();
    assert_eq!(sent["prompt"], "make it night");
    assert_eq!(sent["images"][0], "data:image/png;base64,AAAA");
    assert!(
        sent["images"][1]
            .as_str()
            .unwrap()
            .starts_with("data:image/")
    );
    assert_eq!(resp.json()["pup"]["applied"], true);
}

#[tokio::test]
async fn requests_without_a_prompt_skip_pup() {
    let h = Harness::with_policies(&policy("")).await;
    let resp = h.post_json(PATH, r#"{"seed":7}"#).await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(h.mock.state.pup_call_count(), 0);
    assert_eq!(resp.json()["pup"]["reason"], "no prompt to upsample");
}

#[tokio::test]
async fn other_routes_are_untouched() {
    let h = Harness::with_policies(&policy("")).await;
    let resp = h
        .post_json("/v1/images/generations", r#"{"prompt":"a red fox"}"#)
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(h.mock.state.pup_call_count(), 0);
    assert!(resp.json().get("pup").is_none());
}

fn words(n: usize) -> String {
    vec!["fox"; n].join(" ")
}

#[tokio::test]
async fn prompts_over_the_word_limit_skip_pup() {
    let h = Harness::with_policies(&policy(", skip_above_words: 5")).await;
    let long = words(6);
    let resp = h
        .post_json(PATH, &json!({"prompt": long}).to_string())
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(h.mock.state.pup_call_count(), 0);
    assert_eq!(h.mock.state.last_upstream().json()["prompt"], long);
    let body = resp.json();
    assert_eq!(body["upsampled_prompt"], json!(null));
    assert_eq!(
        body["pup"],
        json!({"applied": false, "reason": "prompt already detailed"})
    );
    assert_eq!(resp.header("x-policy-pup"), Some("skipped"));

    let resp = h
        .post_json(PATH, &json!({"prompt": words(5)}).to_string())
        .await;
    assert_eq!(resp.json()["pup"]["applied"], true);
    assert_eq!(h.mock.state.pup_call_count(), 1);
}

#[tokio::test]
async fn required_with_a_prompt_over_the_word_limit_is_a_422_without_calling_pup() {
    let h = Harness::with_policies(&policy(", skip_above_words: 5")).await;
    let resp = h
        .post_json(
            PATH,
            &json!({"prompt": words(6), "pup": {"required": true}}).to_string(),
        )
        .await;
    assert_eq!(resp.status, StatusCode::UNPROCESSABLE_ENTITY);
    let err = resp.json();
    assert_eq!(err["error"]["code"], "pup_not_applicable");
    assert_eq!(
        err["error"]["message"],
        "pup.required is true but pup cannot be applied: prompt already detailed"
    );
    assert!(resp.header("retry-after").is_none());
    assert_eq!(h.mock.state.pup_call_count(), 0);
    assert!(h.mock.state.upstream_requests().is_empty());
}

#[tokio::test]
async fn a_prompt_over_the_pup_context_falls_back_with_its_own_reason() {
    let h = Harness::with_policies(&policy("")).await;
    h.mock.state.set_pup(PupBehavior {
        status: 400,
        reply: PupReply::Raw(
            r#"{"error": "Invalid request: {\"type\": \"context_length\", \"limit\": 4096}"}"#
                .into(),
        ),
        ..PupBehavior::default()
    });
    let resp = h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["pup"]["reason"], "prompt too long for pup");
    assert_eq!(resp.header("x-policy-pup"), Some("rejected"));

    let resp = h
        .post_json(PATH, r#"{"prompt":"a red fox","pup":{"required":true}}"#)
        .await;
    assert_eq!(resp.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(resp.json()["error"]["code"], "pup_not_applicable");
}

#[tokio::test]
async fn required_and_refused_by_pup_is_a_422_not_a_503() {
    let h = Harness::with_policies(&policy("")).await;
    h.mock.state.set_pup(failing(400));
    let resp = h
        .post_json(PATH, r#"{"prompt":"a red fox","pup":{"required":true}}"#)
        .await;
    assert_eq!(resp.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        resp.json()["error"]["message"],
        "pup.required is true but pup cannot be applied: pup service rejected the request"
    );
    assert_eq!(h.mock.state.upstream_requests().len(), 0);
}

const STATUS_POLICY: &str = r#"
  - name: pup-status
    match: { method: GET, path: /v1/pup/status }
    route:
      handler: pup_status
      with: { url: "http://MOCK_ADDR/v1/flux3/upsample" }
"#;

async fn pup_state(h: &Harness) -> serde_json::Value {
    let resp = h.get("/v1/pup/status").await;
    assert_eq!(resp.status, StatusCode::OK);
    resp.json()
}

#[tokio::test]
async fn status_moves_from_unknown_to_ready_to_unavailable() {
    let extra = ", breaker: { failure_threshold: 2, cooldown: 60s }";
    let h = Harness::with_policies(&(policy(extra) + STATUS_POLICY)).await;
    assert_eq!(pup_state(&h).await["state"], "unknown");

    h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await;
    assert_eq!(pup_state(&h).await["state"], "ready");

    h.mock.state.set_pup(failing(503));
    h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await;
    assert_eq!(pup_state(&h).await["state"], "degraded");

    h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await;
    let status = pup_state(&h).await;
    assert_eq!(status["state"], "unavailable");
    assert_eq!(status["breaker_open"], true);
    assert_eq!(status["calls"]["answered"], 1);
    assert_eq!(status["calls"]["failed"], 2);
}

#[tokio::test]
async fn an_open_breaker_skips_pup_without_calling_it() {
    let extra = ", breaker: { failure_threshold: 2, cooldown: 60s }";
    let h = Harness::with_policies(&(policy(extra) + STATUS_POLICY)).await;
    h.mock.state.set_pup(failing(500));
    for _ in 0..2 {
        h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await;
    }
    assert_eq!(h.mock.state.pup_call_count(), 2);

    let resp = h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["pup"]["reason"], "pup service unavailable");
    assert_eq!(
        h.mock.state.last_upstream().json(),
        json!({"prompt": "a red fox"})
    );

    let resp = h
        .post_json(PATH, r#"{"prompt":"a red fox","pup":{"required":true}}"#)
        .await;
    assert_eq!(resp.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(h.mock.state.pup_call_count(), 2);
    assert_eq!(pup_state(&h).await["calls"]["skipped_breaker_open"], 2);
}

#[tokio::test]
async fn a_slow_answer_marks_pup_degraded() {
    let h = Harness::with_policies(&(policy(", degraded_after: 50ms") + STATUS_POLICY)).await;
    h.mock.state.set_pup(PupBehavior {
        delay: Duration::from_millis(150),
        ..PupBehavior::default()
    });
    let resp = h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await;
    assert_eq!(resp.json()["pup"]["applied"], true);
    assert_eq!(pup_state(&h).await["state"], "degraded");
}

fn async_policy(extra_with: &str) -> String {
    let with = format!(
        r#"{{ url: "http://MOCK_ADDR/v1/flux3/upsample", async_jobs: true, upstream: "http://MOCK_ADDR" {extra_with} }}"#
    );
    format!(
        r#"
policies:
  - name: pup
    match:
      any:
        - {{ method: POST, path: {PATH}, content_type: json }}
        - {{ path: "/v1/jobs/**" }}
    request:
      - stage: pup
        with: {with}
    response:
      - stage: pup
        with: {with}
"#
    )
}

async fn job(h: &Harness, id: &str) -> serde_json::Value {
    let resp = h.get(&format!("/v1/jobs/{id}")).await;
    assert_eq!(resp.status, StatusCode::OK);
    resp.json()
}

/// Polls the job until it leaves the PUP phases.
async fn settled_job(h: &Harness, id: &str) -> serde_json::Value {
    for _ in 0..200 {
        let v = job(h, id).await;
        if v["phase"] == "image_queued" || v["status"] == "failed" {
            return v;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("job {id} did not settle");
}

fn slow_pup(ms: u64) -> PupBehavior {
    PupBehavior {
        delay: Duration::from_millis(ms),
        ..PupBehavior::default()
    }
}

#[tokio::test]
async fn async_jobs_answer_at_once_and_report_each_phase() {
    let h = Harness::with_policies(&async_policy("")).await;
    h.mock.state.set_pup(slow_pup(300));

    let started = std::time::Instant::now();
    let resp = h
        .post_json(PATH, r#"{"prompt":"a red fox","seed":7}"#)
        .await;
    assert!(started.elapsed() < Duration::from_millis(250));
    assert_eq!(resp.status, StatusCode::ACCEPTED);
    assert_eq!(resp.header("x-policy-pup"), Some("pending"));
    let submitted = resp.json();
    let id = submitted["id"].as_str().unwrap().to_string();
    assert_eq!(id.len(), 36);
    assert_eq!(submitted["status"], "queued");
    assert_eq!(submitted["phase"], "pup_waiting");
    assert_eq!(submitted["original_prompt"], "a red fox");

    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(job(&h, &id).await["phase"], "pup_running");
    assert!(h.mock.state.upstream_requests().is_empty());

    let done = settled_job(&h, &id).await;
    assert_eq!(done["id"], id);
    assert_eq!(done["phase"], "image_queued");
    assert_eq!(done["status"], "completed");
    assert_eq!(done["upsampled_prompt"], "UPSAMPLED[a red fox]");
    assert_eq!(done["pup"], json!({"applied": true, "reason": null}));

    let submit = &h.mock.state.upstream_requests()[0];
    assert_eq!(submit.target, PATH);
    assert_eq!(
        submit.json(),
        json!({"prompt": "UPSAMPLED[a red fox]", "seed": 7})
    );
    assert_eq!(
        h.mock.state.last_upstream().target,
        "/v1/jobs/upstream-job-1"
    );

    let image = h.get(&format!("/v1/jobs/{id}/content/0")).await;
    assert_eq!(image.status, StatusCode::OK);
    assert_eq!(&image.body[..], b"IMAGE");
}

#[tokio::test]
async fn jobs_wait_for_a_free_pup_slot() {
    let h = Harness::with_policies(&async_policy(", max_concurrent: 1")).await;
    h.mock.state.set_pup(slow_pup(300));
    let a = h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await.json();
    let b = h.post_json(PATH, r#"{"prompt":"a blue fox"}"#).await.json();
    tokio::time::sleep(Duration::from_millis(100)).await;

    let mut phases = vec![
        job(&h, a["id"].as_str().unwrap()).await["phase"].clone(),
        job(&h, b["id"].as_str().unwrap()).await["phase"].clone(),
    ];
    phases.sort_by_key(|p| p.to_string());
    assert_eq!(phases, vec![json!("pup_running"), json!("pup_waiting")]);
    assert_eq!(h.mock.state.pup_call_count(), 1);
}

#[tokio::test]
async fn an_async_job_falls_back_or_fails_like_a_synchronous_one() {
    let h = Harness::with_policies(&async_policy("")).await;
    h.mock.state.set_pup(failing(503));

    let id = h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await.json()["id"]
        .as_str()
        .unwrap()
        .to_string();
    let fallback = settled_job(&h, &id).await;
    assert_eq!(fallback["phase"], "image_queued");
    assert_eq!(fallback["pup"]["reason"], "pup service unavailable");
    assert_eq!(
        h.mock.state.upstream_requests()[0].json(),
        json!({"prompt": "a red fox"})
    );

    let id = h
        .post_json(PATH, r#"{"prompt":"a red fox","pup":{"required":true}}"#)
        .await
        .json()["id"]
        .as_str()
        .unwrap()
        .to_string();
    let failed = settled_job(&h, &id).await;
    assert_eq!(failed["status"], "failed");
    assert_eq!(failed["error"]["code"], "pup_unavailable");
    let no_output = h.get(&format!("/v1/jobs/{id}/content/0")).await;
    assert_eq!(no_output.status, StatusCode::CONFLICT);
    let submits = h
        .mock
        .state
        .upstream_requests()
        .iter()
        .filter(|r| r.target == PATH)
        .count();
    assert_eq!(submits, 1);
}

#[tokio::test]
async fn other_job_ids_pass_through() {
    let h = Harness::with_policies(&async_policy("")).await;
    let resp = h.get("/v1/jobs/someone-elses-job").await;
    assert_eq!(resp.status, StatusCode::OK);
    let body = resp.json();
    assert_eq!(body["id"], "someone-elses-job");
    assert!(body.get("phase").is_none());
}

async fn submit(h: &Harness, body: &str) -> String {
    let resp = h.post_json(PATH, body).await;
    assert_eq!(resp.status, StatusCode::ACCEPTED);
    resp.json()["id"].as_str().unwrap().to_string()
}

#[tokio::test]
async fn job_downloads_keep_their_content_length() {
    let h = Harness::with_policies(&async_policy("")).await;
    let foreign = h.get("/v1/jobs/someone-elses-job/content/0").await;
    assert_eq!(foreign.header("content-length"), Some("5"));

    let id = submit(&h, r#"{"prompt":"a red fox"}"#).await;
    settled_job(&h, &id).await;
    let image = h.get(&format!("/v1/jobs/{id}/content/0")).await;
    assert_eq!(&image.body[..], b"IMAGE");
    assert_eq!(image.header("content-length"), Some("5"));
}

#[tokio::test]
async fn without_async_jobs_job_calls_pass_through_untouched() {
    let policies = async_policy("").replace("async_jobs: true", "async_jobs: false");
    let h = Harness::with_policies(&policies).await;
    let record = h.get("/v1/jobs/upstream-job-1").await;
    assert!(record.header("content-length").is_some());
    assert!(record.json().get("pup").is_none());
}

#[tokio::test]
async fn cancel_and_delete_reach_the_upstream_job_once_it_exists() {
    let h = Harness::with_policies(&async_policy("")).await;
    h.mock.state.set_pup(slow_pup(300));
    let id = submit(&h, r#"{"prompt":"a red fox"}"#).await;

    let early = h
        .request("DELETE", &format!("/v1/jobs/{id}"), &[], "")
        .await;
    assert_eq!(early.status, StatusCode::CONFLICT);
    assert_eq!(early.json()["error"]["code"], "job_not_ready");

    settled_job(&h, &id).await;
    let cancel = h
        .request("POST", &format!("/v1/jobs/{id}/cancel"), &[], "")
        .await;
    assert_eq!(cancel.status, StatusCode::OK);
    let seen = h.mock.state.last_upstream();
    assert_eq!(seen.method, http::Method::POST);
    assert_eq!(seen.target, "/v1/jobs/upstream-job-1/cancel");
    assert!(cancel.json().get("pup").is_none());
}

#[tokio::test]
async fn a_job_is_only_mapped_for_the_submitting_authorization() {
    let h = Harness::with_policies(&async_policy("")).await;
    let auth = [
        ("content-type", "application/json"),
        ("authorization", "Bearer key-a"),
    ];
    let resp = h
        .request("POST", PATH, &auth, r#"{"prompt":"a red fox"}"#)
        .await;
    let id = resp.json()["id"].as_str().unwrap().to_string();

    let mine = h
        .request("GET", &format!("/v1/jobs/{id}"), &auth[1..], "")
        .await;
    assert!(mine.json().get("phase").is_some());
    for other in [&[][..], &[("authorization", "Bearer key-b")][..]] {
        let theirs = h.request("GET", &format!("/v1/jobs/{id}"), other, "").await;
        assert!(theirs.json().get("phase").is_none(), "{other:?}");
        assert!(theirs.json().get("original_prompt").is_none(), "{other:?}");
    }
}

#[tokio::test]
async fn a_full_job_queue_falls_back_synchronously() {
    let h = Harness::with_policies(
        &(async_policy(", max_concurrent: 1, max_waiting: 1") + STATUS_POLICY),
    )
    .await;
    h.mock.state.set_pup(slow_pup(300));
    submit(&h, r#"{"prompt":"a red fox"}"#).await;
    submit(&h, r#"{"prompt":"a blue fox"}"#).await;

    let fallback = h.post_json(PATH, r#"{"prompt":"a green fox"}"#).await;
    assert_eq!(fallback.status, StatusCode::OK);
    assert_eq!(fallback.json()["pup"]["reason"], "pup service busy");
    let required = h
        .post_json(PATH, r#"{"prompt":"a green fox","pup":{"required":true}}"#)
        .await;
    assert_eq!(required.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(pup_state(&h).await["calls"]["skipped_queue_full"], 2);
}

#[tokio::test]
async fn a_busy_pup_falls_back_without_opening_the_breaker() {
    let extra = ", breaker: { failure_threshold: 2, cooldown: 60s }";
    let h = Harness::with_policies(&(policy(extra) + STATUS_POLICY)).await;
    h.mock.state.set_pup(failing(429));
    for _ in 0..3 {
        let resp = h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await;
        assert_eq!(resp.json()["pup"]["reason"], "pup service busy");
    }
    assert_eq!(h.mock.state.pup_call_count(), 3);
    let status = pup_state(&h).await;
    assert_eq!(status["state"], "degraded");
    assert_eq!(status["breaker_open"], false);
    assert_eq!(status["calls"]["busy"], 3);
}
