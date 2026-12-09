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
    assert_eq!(
        resp.json()["error"]["message"],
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
    }
    assert!(h.mock.state.upstream_requests().is_empty());
}

#[tokio::test]
async fn failure_falls_back_to_the_original_prompt() {
    for behavior in [
        failing(500),
        failing(503),
        failing(429),
        PupBehavior {
            reply: PupReply::Raw("not json".into()),
            ..PupBehavior::default()
        },
        PupBehavior {
            reply: PupReply::Caption(String::new()),
            ..PupBehavior::default()
        },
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
            json!({"applied": false, "reason": "pup service unavailable"}),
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
async fn required_without_a_prompt_is_a_422() {
    let h = Harness::with_policies(&policy("")).await;
    let resp = h
        .post_json(PATH, r#"{"seed":7,"pup":{"required":true}}"#)
        .await;
    assert_eq!(resp.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(resp.json()["error"]["code"], "pup_not_applicable");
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
        resp.json()["pup"]["reason"],
        "reference image format not supported by pup"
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
            resp.json()["pup"]["reason"],
            "pup service unavailable",
            "{status}"
        );
        let resp = h
            .post_json(PATH, r#"{"prompt":"a red fox","pup":{"required":true}}"#)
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
    assert_eq!(resp.json()["error"]["code"], "pup_unsupported_encoding");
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
