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
    assert_eq!(body["enhanced_prompt"], "UPSAMPLED[a red fox]");
    assert_eq!(
        body["prompt_enhancement"],
        json!({"applied": true, "reason": null})
    );
    assert_eq!(resp.header("x-policy-prompt-enhanced"), Some("applied"));
}

#[tokio::test]
async fn pup_true_is_the_same_as_the_default() {
    let h = Harness::with_policies(&policy("")).await;
    let resp = h
        .post_json(PATH, r#"{"prompt":"a red fox","prompt_enhancement":true}"#)
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(h.mock.state.pup_call_count(), 1);
    assert_eq!(resp.json()["prompt_enhancement"]["applied"], true);
    assert!(
        h.mock
            .state
            .last_upstream()
            .json()
            .get("prompt_enhancement")
            .is_none()
    );
}

#[tokio::test]
async fn client_can_turn_pup_off() {
    let h = Harness::with_policies(&policy("")).await;
    for field in [
        r#""prompt_enhancement":false"#,
        r#""prompt_enhancement":{"enabled":false}"#,
    ] {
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
        assert_eq!(body["enhanced_prompt"], json!(null));
        assert_eq!(
            body["prompt_enhancement"],
            json!({"applied": false, "reason": "prompt enhancement disabled by request"})
        );
        assert_eq!(resp.header("x-policy-prompt-enhanced"), Some("disabled"));
    }
    assert_eq!(h.mock.state.pup_call_count(), 0);
}

#[tokio::test]
async fn required_with_pup_disabled_is_a_400_before_anything_runs() {
    let h = Harness::with_policies(&policy("")).await;
    let resp = h
        .post_json(
            PATH,
            r#"{"prompt":"a red fox","prompt_enhancement":{"enabled":false,"required":true}}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::BAD_REQUEST);
    let error = &resp.json()["error"];
    assert_eq!(error["code"], "prompt_enhancement_conflicting_options");
    assert_eq!(
        error["message"],
        "prompt_enhancement.required cannot be true when prompt_enhancement.enabled is false"
    );
    assert_eq!(h.mock.state.pup_call_count(), 0);
    assert!(h.mock.state.upstream_requests().is_empty());
}

#[tokio::test]
async fn malformed_pup_options_are_a_400() {
    let h = Harness::with_policies(&policy("")).await;
    for field in [
        r#""prompt_enhancement":"yes""#,
        r#""prompt_enhancement":{"enabled":"no"}"#,
        r#""prompt_enhancement":{"required":1}"#,
        r#""prompt_enhancement":{"strength":2}"#,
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
    let down = "prompt enhancer unavailable";
    for (behavior, reason) in [
        (failing(500), down),
        (failing(503), down),
        (failing(429), "prompt enhancer busy"),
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
        assert_eq!(body["enhanced_prompt"], json!(null));
        assert_eq!(
            body["prompt_enhancement"],
            json!({"applied": false, "reason": reason}),
            "{behavior:?}"
        );
        assert_eq!(resp.header("x-policy-prompt-enhanced"), Some("unavailable"));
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
    assert_eq!(
        resp.json()["prompt_enhancement"]["reason"],
        "prompt enhancer unavailable"
    );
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
    assert_eq!(
        resp.json()["prompt_enhancement"]["reason"],
        "prompt enhancer unavailable"
    );
}

#[tokio::test]
async fn required_pup_failure_is_a_503_and_nothing_is_generated() {
    let h = Harness::with_policies(&policy("")).await;
    h.mock.state.set_pup(failing(500));
    let resp = h
        .post_json(
            PATH,
            r#"{"prompt":"a red fox","prompt_enhancement":{"required":true}}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::SERVICE_UNAVAILABLE);
    let err = resp.json();
    assert_eq!(err["error"]["code"], "prompt_enhancement_unavailable");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("prompt_enhancement.required is true")
    );
    assert_eq!(resp.header("retry-after"), Some("1"));
    assert!(h.mock.state.upstream_requests().is_empty());
}

#[tokio::test]
async fn required_pup_success_is_applied() {
    let h = Harness::with_policies(&policy("")).await;
    let resp = h
        .post_json(
            PATH,
            r#"{"prompt":"a red fox","prompt_enhancement":{"required":true}}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["prompt_enhancement"]["applied"], true);
}

#[tokio::test]
async fn pup_rejecting_the_request_is_reported_as_such() {
    let h = Harness::with_policies(&policy("")).await;
    h.mock.state.set_pup(failing(400));
    let resp = h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(
        resp.json()["prompt_enhancement"]["reason"],
        "prompt enhancer rejected the request"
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
    assert_eq!(resp.json()["prompt_enhancement"]["applied"], true);
}

#[tokio::test]
async fn requests_without_a_prompt_skip_pup() {
    let h = Harness::with_policies(&policy("")).await;
    let resp = h.post_json(PATH, r#"{"seed":7}"#).await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(h.mock.state.pup_call_count(), 0);
    assert_eq!(
        resp.json()["prompt_enhancement"]["reason"],
        "no prompt to upsample"
    );
}

#[tokio::test]
async fn required_without_a_prompt_is_a_422() {
    let h = Harness::with_policies(&policy("")).await;
    let resp = h
        .post_json(PATH, r#"{"seed":7,"prompt_enhancement":{"required":true}}"#)
        .await;
    assert_eq!(resp.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        resp.json()["error"]["code"],
        "prompt_enhancement_not_applicable"
    );
    assert_eq!(h.mock.state.pup_call_count(), 0);
    assert_eq!(h.mock.state.upstream_requests().len(), 0);
}

#[tokio::test]
async fn reference_image_urls_are_not_sent_to_pup() {
    let h = Harness::with_policies(&policy("")).await;
    let resp = h
        .post_json(
            PATH,
            r#"{"prompt":"make it night","images":["http://internal-host/x.png"]}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(h.mock.state.pup_call_count(), 0);
    assert_eq!(
        resp.json()["prompt_enhancement"]["reason"],
        "reference image format not supported by the prompt enhancer"
    );
}

#[tokio::test]
async fn pup_errors_other_than_a_refusal_mean_unavailable() {
    for status in [401, 403, 404, 408] {
        let h = Harness::with_policies(&policy("")).await;
        h.mock.state.set_pup(failing(status));
        let resp = h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await;
        assert_eq!(resp.status, StatusCode::OK, "{status}");
        assert_eq!(
            resp.json()["prompt_enhancement"]["reason"],
            "prompt enhancer unavailable",
            "{status}"
        );
        let resp = h
            .post_json(
                PATH,
                r#"{"prompt":"a red fox","prompt_enhancement":{"required":true}}"#,
            )
            .await;
        assert_eq!(resp.status, StatusCode::SERVICE_UNAVAILABLE, "{status}");
    }
}

#[tokio::test]
async fn an_encoded_body_is_refused_not_forwarded() {
    let h = Harness::with_policies(&policy("")).await;
    let resp = h
        .request(
            "POST",
            PATH,
            &[
                ("content-type", "application/json"),
                ("content-encoding", "gzip"),
            ],
            "not really gzip",
        )
        .await;
    assert_eq!(resp.status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(
        resp.json()["error"]["code"],
        "prompt_enhancement_unsupported_encoding"
    );
    assert_eq!(h.mock.state.pup_call_count(), 0);
    assert_eq!(h.mock.state.upstream_requests().len(), 0);
}

#[tokio::test]
async fn other_routes_are_untouched() {
    let h = Harness::with_policies(&policy("")).await;
    let resp = h
        .post_json("/v1/images/generations", r#"{"prompt":"a red fox"}"#)
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(h.mock.state.pup_call_count(), 0);
    assert!(resp.json().get("prompt_enhancement").is_none());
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
    assert_eq!(body["enhanced_prompt"], json!(null));
    assert_eq!(
        body["prompt_enhancement"],
        json!({"applied": false, "reason": "prompt already detailed"})
    );
    assert_eq!(resp.header("x-policy-prompt-enhanced"), Some("skipped"));

    let resp = h
        .post_json(PATH, &json!({"prompt": words(5)}).to_string())
        .await;
    assert_eq!(resp.json()["prompt_enhancement"]["applied"], true);
    assert_eq!(h.mock.state.pup_call_count(), 1);
}

#[tokio::test]
async fn required_with_a_prompt_over_the_word_limit_is_a_422_without_calling_pup() {
    let h = Harness::with_policies(&policy(", skip_above_words: 5")).await;
    let resp = h
        .post_json(
            PATH,
            &json!({"prompt": words(6), "prompt_enhancement": {"required": true}}).to_string(),
        )
        .await;
    assert_eq!(resp.status, StatusCode::UNPROCESSABLE_ENTITY);
    let err = resp.json();
    assert_eq!(err["error"]["code"], "prompt_enhancement_not_applicable");
    assert_eq!(
        err["error"]["message"],
        "prompt_enhancement.required is true but it cannot be applied: prompt already detailed"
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
    assert_eq!(
        resp.json()["prompt_enhancement"]["reason"],
        "prompt too long for the prompt enhancer"
    );
    assert_eq!(resp.header("x-policy-prompt-enhanced"), Some("rejected"));

    let resp = h
        .post_json(
            PATH,
            r#"{"prompt":"a red fox","prompt_enhancement":{"required":true}}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        resp.json()["error"]["code"],
        "prompt_enhancement_not_applicable"
    );
}

#[tokio::test]
async fn required_and_refused_by_pup_is_a_422_not_a_503() {
    let h = Harness::with_policies(&policy("")).await;
    h.mock.state.set_pup(failing(400));
    let resp = h
        .post_json(
            PATH,
            r#"{"prompt":"a red fox","prompt_enhancement":{"required":true}}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        resp.json()["error"]["message"],
        "prompt_enhancement.required is true but it cannot be applied: prompt enhancer rejected the request"
    );
    assert_eq!(h.mock.state.upstream_requests().len(), 0);
}

// Settings that adapt the stage to another model's API (Ideogram 4.6 uses all four).

const ADAPT: &str = r#", forward_fields: [/aspect_ratio], skip_if_json: true, reject_fields: [/magic_prompt], set_upstream: { /magic_prompt: "off" }"#;

#[tokio::test]
async fn forward_fields_reach_pup_and_set_upstream_reaches_the_model() {
    let h = Harness::with_policies(&policy(ADAPT)).await;
    let resp = h
        .post_json(PATH, r#"{"prompt":"a red fox","aspect_ratio":"16:9"}"#)
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(
        h.mock.state.last_pup().json(),
        json!({"prompt": "a red fox", "aspect_ratio": "16:9"})
    );
    assert_eq!(
        h.mock.state.last_upstream().json(),
        json!({"prompt": "UPSAMPLED[a red fox]", "aspect_ratio": "16:9", "magic_prompt": "off"})
    );
    assert_eq!(resp.json()["prompt_enhancement"]["applied"], true);
}

#[tokio::test]
async fn set_upstream_applies_when_pup_is_off() {
    let h = Harness::with_policies(&policy(ADAPT)).await;
    let resp = h
        .post_json(PATH, r#"{"prompt":"a red fox","prompt_enhancement":false}"#)
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(h.mock.state.pup_call_count(), 0);
    assert_eq!(
        h.mock.state.last_upstream().json(),
        json!({"prompt": "a red fox", "magic_prompt": "off"})
    );
}

#[tokio::test]
async fn a_rejected_field_is_a_400_before_anything_runs() {
    let h = Harness::with_policies(&policy(ADAPT)).await;
    let resp = h
        .post_json(PATH, r#"{"prompt":"a red fox","magic_prompt":"on"}"#)
        .await;
    assert_eq!(resp.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        resp.json()["error"]["message"],
        "`magic_prompt` is not accepted here; use `prompt_enhancement` to turn prompt enhancement on or off"
    );
    assert_eq!(h.mock.state.pup_call_count(), 0);
    assert!(h.mock.state.upstream_requests().is_empty());
}

#[tokio::test]
async fn a_json_prompt_is_sent_as_written() {
    let h = Harness::with_policies(&policy(ADAPT)).await;
    let caption = r#"{"high_level_description":"a red fox"}"#;
    let resp = h
        .post_json(PATH, &json!({"prompt": caption}).to_string())
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(h.mock.state.pup_call_count(), 0);
    assert_eq!(h.mock.state.last_upstream().json()["prompt"], caption);
    assert_eq!(
        resp.json()["prompt_enhancement"],
        json!({"applied": false, "reason": "prompt is already structured"})
    );
    assert_eq!(resp.header("x-policy-prompt-enhanced"), Some("skipped"));

    let resp = h
        .post_json(
            PATH,
            &json!({"prompt": caption, "prompt_enhancement": {"required": true}}).to_string(),
        )
        .await;
    assert_eq!(resp.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(h.mock.state.pup_call_count(), 0);
}

const STATUS_POLICY: &str = r#"
  - name: pup-status
    match: { method: GET, path: /v1/prompt-enhancement/status }
    route:
      handler: pup_status
      with: { url: "http://MOCK_ADDR/v1/flux3/upsample" }
"#;

async fn pup_state(h: &Harness) -> serde_json::Value {
    let resp = h.get("/v1/prompt-enhancement/status").await;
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
    assert_eq!(
        resp.json()["prompt_enhancement"]["reason"],
        "prompt enhancer unavailable"
    );
    assert_eq!(
        h.mock.state.last_upstream().json(),
        json!({"prompt": "a red fox"})
    );

    let resp = h
        .post_json(
            PATH,
            r#"{"prompt":"a red fox","prompt_enhancement":{"required":true}}"#,
        )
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
    assert_eq!(resp.json()["prompt_enhancement"]["applied"], true);
    assert_eq!(pup_state(&h).await["state"], "degraded");
}

#[tokio::test]
async fn a_busy_pup_falls_back_without_opening_the_breaker() {
    let extra = ", breaker: { failure_threshold: 2, cooldown: 60s }";
    let h = Harness::with_policies(&(policy(extra) + STATUS_POLICY)).await;
    h.mock.state.set_pup(failing(429));
    for _ in 0..3 {
        let resp = h.post_json(PATH, r#"{"prompt":"a red fox"}"#).await;
        assert_eq!(
            resp.json()["prompt_enhancement"]["reason"],
            "prompt enhancer busy"
        );
    }
    assert_eq!(h.mock.state.pup_call_count(), 3);
    let status = pup_state(&h).await;
    assert_eq!(status["state"], "degraded");
    assert_eq!(status["breaker_open"], false);
    assert_eq!(status["calls"]["busy"], 3);
}
