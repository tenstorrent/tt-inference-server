// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The extension model: custom filter classes, pre/post-processors and
//! handlers (APIs of the engine's own) registered by name and wired up from
//! YAML, plus the composition rules between policies.

mod common;

use std::sync::{Arc, Mutex};

use common::*;
use http::StatusCode;
use policy_engine::Registry;
use policy_engine::config::{Loaded, parse_str};
use policy_engine::engine::Engine;
use policy_engine::engine::snapshot::BuildOptions;
use policy_engine::json_pointer::{self, Pointer, StringLookup};
use policy_engine::observability::access_log::AccessLog;
use policy_engine::prelude::*;
use serde::Deserialize;
use serde_json::json;

// ─────────────────────────────── custom plugins ────────────────────────────────

/// A filter "class": applies to requests carrying `x-vip`.
struct Vip;
impl Filter for Vip {
    fn matches(&self, req: &RequestView<'_>) -> bool {
        req.headers.contains_key("x-vip")
    }
}

/// A pre-processor that denies prompts containing a blocked word.
struct BlockWords {
    words: Vec<String>,
    pointer: Pointer,
}

#[async_trait]
impl Stage for BlockWords {
    fn phases(&self) -> Phases {
        Phases::REQUEST
    }
    fn request_body(&self, req: &RequestCtx) -> BodyNeed {
        if req.is_json() {
            BodyNeed::Buffered { max_bytes: None }
        } else {
            BodyNeed::None
        }
    }
    async fn on_request(&self, req: &mut RequestCtx) -> Result<Action, StageError> {
        let Some(body) = req.body() else {
            return Ok(Action::Continue);
        };
        // Unparseable or ambiguous bodies are refused outright: this stage is a
        // security check, so it fails closed.
        match json_pointer::locate_string(body, &self.pointer) {
            Ok(StringLookup::Found(f)) => {
                let lower = f.value.to_lowercase();
                if let Some(w) = self.words.iter().find(|w| lower.contains(w.as_str())) {
                    req.log("blocked_word", w.clone());
                    return Ok(Action::Deny(ApiError::forbidden(
                        "prompt_blocked",
                        format!("the prompt contains a blocked term: {w}"),
                    )));
                }
                Ok(Action::Continue)
            }
            Ok(_) => Ok(Action::Continue),
            Err(e) => Ok(Action::Deny(ApiError::bad_request(e.to_string()))),
        }
    }
}

/// Stashes data in the request phase and uses it in the response phase.
struct Tag;
#[derive(Clone)]
struct Tagged(&'static str);

#[async_trait]
impl Stage for Tag {
    async fn on_request(&self, req: &mut RequestCtx) -> Result<Action, StageError> {
        req.ext.insert(Tagged("vip"));
        Ok(Action::Continue)
    }
    async fn on_response(&self, resp: &mut ResponseCtx) -> Result<(), StageError> {
        if let Some(Tagged(t)) = resp.request.ext.get::<Tagged>() {
            resp.headers.insert("x-tagged", t.parse().unwrap());
        }
        Ok(())
    }
}

/// Records the order stages run in.
struct Recorder {
    name: String,
    log: Arc<Mutex<Vec<String>>>,
}

#[async_trait]
impl Stage for Recorder {
    async fn on_request(&self, _req: &mut RequestCtx) -> Result<Action, StageError> {
        self.log.lock().unwrap().push(format!("{}:req", self.name));
        Ok(Action::Continue)
    }
    async fn on_response(&self, _resp: &mut ResponseCtx) -> Result<(), StageError> {
        self.log.lock().unwrap().push(format!("{}:resp", self.name));
        Ok(())
    }
}

/// Fails in whichever phase it is asked to.
struct Boom;
#[async_trait]
impl Stage for Boom {
    async fn on_request(&self, _req: &mut RequestCtx) -> Result<Action, StageError> {
        Err(StageError::internal("request-phase boom"))
    }
    async fn on_response(&self, _resp: &mut ResponseCtx) -> Result<(), StageError> {
        Err(StageError::internal("response-phase boom"))
    }
}

/// Answers the request itself.
struct Teapot;
#[async_trait]
impl Stage for Teapot {
    fn phases(&self) -> Phases {
        Phases::REQUEST
    }
    async fn on_request(&self, _req: &mut RequestCtx) -> Result<Action, StageError> {
        let mut resp = http::Response::new(full("short and stout"));
        *resp.status_mut() = StatusCode::IM_A_TEAPOT;
        Ok(Action::Respond(resp))
    }
}

/// An API of the engine's own.
#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields, default)]
struct EchoConfig {
    greeting: String,
}
struct EchoApi(EchoConfig);

#[async_trait]
impl Handler for EchoApi {
    async fn handle(&self, req: &mut RequestCtx) -> Result<http::Response<Body>, ApiError> {
        let body = json!({
            "greeting": self.0.greeting,
            "method": req.method.as_str(),
            "path": req.path(),
            "query": req.query(),
            "body_bytes": req.body().map_or(0, |b| b.len()),
        });
        let mut resp = http::Response::new(full(serde_json::to_vec(&body).unwrap()));
        resp.headers_mut()
            .insert("content-type", "application/json".parse().unwrap());
        Ok(resp)
    }
}

fn registry(log: Arc<Mutex<Vec<String>>>) -> Registry {
    let mut r = Registry::with_builtins();
    r.register_filter("vip", |_, _| Ok(Arc::new(Vip)));
    r.register_stage("block_words", |_, with| {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Cfg {
            words: Vec<String>,
        }
        let cfg: Cfg = parse_with(with)?;
        Ok(Arc::new(BlockWords {
            words: cfg.words.into_iter().map(|w| w.to_lowercase()).collect(),
            pointer: Pointer::parse("/prompt")?,
        }))
    });
    r.register_stage("tag", |_, _| Ok(Arc::new(Tag)));
    r.register_stage("boom", |_, _| Ok(Arc::new(Boom)));
    r.register_stage("teapot", |_, _| Ok(Arc::new(Teapot)));
    r.register_stage("record", move |ctx, _| {
        Ok(Arc::new(Recorder {
            name: ctx.name.to_string(),
            log: log.clone(),
        }))
    });
    r.register_handler("echo_api", |_, with| {
        Ok(Arc::new(EchoApi(parse_with(with)?)))
    });
    r
}

fn plain_registry() -> Registry {
    registry(Arc::default())
}

// ───────────────────────────────────── tests ───────────────────────────────────

#[tokio::test]
async fn custom_filter_stage_and_handler_are_wired_up_by_name() {
    let policies = r#"
policies:
  - name: vip-only
    match: { filter: { type: vip } }
    request:  [ { stage: tag } ]
    response: [ { stage: tag } ]
  - name: content-guard
    match: { method: POST, path: /v1/videos/generations, content_type: json }
    request:
      - stage: block_words
        with: { words: [Forbidden, "secret sauce"] }
  - name: my-own-api
    match: { path: /v1/policy/echo }
    route:
      handler: echo_api
      with: { greeting: hello }
"#;
    let h = Harness::builder()
        .registry(plain_registry())
        .policies(policies)
        .start()
        .await;

    // 1. The custom filter decides who gets the custom processors.
    let vip = h.request("GET", "/x", &[("x-vip", "1")], "").await;
    assert_eq!(
        vip.header("x-tagged"),
        Some("vip"),
        "request-phase data reached the response phase"
    );
    let normal = h.get("/x").await;
    assert!(normal.header("x-tagged").is_none());

    // 2. The custom pre-processor denies bad prompts before they reach the model server…
    let before = h.mock.state.upstream_requests().len();
    let denied = h
        .post_json("/v1/videos/generations", &t2v("a FORBIDDEN scene"))
        .await;
    assert_eq!(denied.status, StatusCode::FORBIDDEN);
    assert_eq!(denied.json()["error"]["code"], "prompt_blocked");
    assert!(
        denied.json()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("forbidden")
    );
    assert_eq!(h.mock.state.upstream_requests().len(), before);
    // …and an ambiguous body is refused rather than guessed at.
    let ambiguous = h
        .post_json(
            "/v1/videos/generations",
            r#"{"prompt":"fine","prompt":"forbidden"}"#,
        )
        .await;
    assert_eq!(ambiguous.status, StatusCode::BAD_REQUEST);
    // …while clean prompts pass.
    assert_eq!(
        h.post_json("/v1/videos/generations", &t2v("a calm lake"))
            .await
            .status,
        StatusCode::OK
    );

    // 3. Your own API: answered by the handler, never proxied.
    let own = h
        .request(
            "POST",
            "/v1/policy/echo?x=1",
            &[("content-type", "application/json")],
            r#"{"a":1}"#,
        )
        .await;
    assert_eq!(own.status, StatusCode::OK);
    assert_eq!(
        own.json(),
        json!({"greeting":"hello","method":"POST","path":"/v1/policy/echo","query":"x=1","body_bytes":7})
    );
    assert_eq!(
        h.mock.state.upstream_requests().len(),
        before + 1,
        "only the clean prompt was proxied"
    );

    let lines = h.wait_for_access_lines(6).await;
    let denied_line = lines.iter().find(|l| l["status"] == 403).unwrap();
    assert_eq!(denied_line["outcome"], "denied");
    assert_eq!(denied_line["fields"]["blocked_word"], "forbidden");
    assert_eq!(denied_line["stages"][0]["outcome"], "denied");
    let own_line = lines
        .iter()
        .find(|l| l["path"] == "/v1/policy/echo")
        .unwrap();
    assert_eq!(own_line["route"], "handler:echo_api");
}

#[tokio::test]
async fn policies_compose_like_middleware() {
    let log: Arc<Mutex<Vec<String>>> = Arc::default();
    let policies = r#"
policies:
  - name: inner
    priority: 300
    match: { path: /x }
    request:  [ { stage: record, name: inner } ]
    response: [ { stage: record, name: inner } ]
  - name: outer
    priority: 10
    request:  [ { stage: record, name: outer } ]
    response: [ { stage: record, name: outer } ]
  - name: middle
    priority: 100
    match: { path: /x }
    request:  [ { stage: record, name: middle-1 }, { stage: record, name: middle-2 } ]
    response: [ { stage: record, name: middle-1 }, { stage: record, name: middle-2 } ]
  - name: other-path
    priority: 50
    match: { path: /y }
    request: [ { stage: record, name: never } ]
"#;
    let h = Harness::builder()
        .registry(registry(log.clone()))
        .policies(policies)
        .start()
        .await;
    h.get("/x").await;
    assert_eq!(
        *log.lock().unwrap(),
        // Requests run lowest priority first; responses unwind in reverse, like layers.
        [
            "outer:req",
            "middle-1:req",
            "middle-2:req",
            "inner:req",
            "inner:resp",
            "middle-1:resp",
            "middle-2:resp",
            "outer:resp"
        ]
    );
    log.lock().unwrap().clear();
    h.get("/y").await;
    assert_eq!(
        *log.lock().unwrap(),
        ["outer:req", "never:req", "outer:resp"],
        "non-matching policies do not run"
    );
}

#[tokio::test]
async fn first_policy_with_a_route_wins() {
    let policies = r#"
policies:
  - name: later
    priority: 200
    match: { path: '/r/**' }
    route: { proxy: media, rewrite: { strip_prefix: /r, add_prefix: /later } }
  - name: earlier
    priority: 100
    match: { path: '/r/**' }
    route: { proxy: media, rewrite: { strip_prefix: /r, add_prefix: /earlier } }
  - name: universal-header
    priority: 1
    response:
      - stage: response_headers
        with: { set: { x-engine: tt-policy-engine }, remove: [x-upstream] }
"#;
    let h = Harness::builder().policies(policies).start().await;
    let resp = h.get("/r/thing").await;
    assert_eq!(h.mock.state.last_upstream().target, "/earlier/thing");
    assert_eq!(
        resp.header("x-engine"),
        Some("tt-policy-engine"),
        "universal policies wrap every route"
    );
    assert!(
        resp.header("x-upstream").is_none(),
        "and can strip upstream headers"
    );

    let other = h.get("/elsewhere").await;
    assert_eq!(other.header("x-engine"), Some("tt-policy-engine"));
    assert_eq!(
        h.mock.state.last_upstream().target,
        "/elsewhere",
        "default upstream for the rest"
    );
}

#[tokio::test]
async fn a_failing_stage_follows_its_on_error_setting() {
    let policies = r#"
policies:
  - name: closed-req
    match: { path: /closed-req }
    request: [ { stage: boom } ]
  - name: open-req
    match: { path: /open-req }
    request: [ { stage: boom, on_error: continue } ]
  - name: closed-resp
    match: { path: /closed-resp }
    response: [ { stage: boom } ]
  - name: open-resp
    match: { path: /open-resp }
    response: [ { stage: boom, on_error: continue } ]
"#;
    let h = Harness::builder()
        .registry(plain_registry())
        .policies(policies)
        .start()
        .await;

    let r = h.get("/closed-req").await;
    assert_eq!(r.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(r.json()["error"]["code"], "policy_error");
    assert!(
        r.json()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("request-phase boom")
    );
    assert!(
        h.mock.state.upstream_requests().is_empty(),
        "failing closed stops the request"
    );

    assert_eq!(
        h.get("/open-req").await.status,
        StatusCode::OK,
        "failing open lets it through"
    );

    let r = h.get("/closed-resp").await;
    assert_eq!(
        r.status,
        StatusCode::INTERNAL_SERVER_ERROR,
        "a response stage failing closed replaces the response"
    );
    assert!(
        r.json()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("response-phase boom")
    );

    let r = h.get("/open-resp").await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(
        r.header("x-upstream"),
        Some("mock"),
        "the upstream response survived"
    );
}

#[tokio::test]
async fn a_stage_can_answer_for_the_upstream_and_outer_policies_still_apply() {
    let policies = r#"
policies:
  - name: stamp
    priority: 1
    response: [ { stage: response_headers, with: { set: { x-engine: tt } } } ]
  - name: teapot
    match: { path: /tea }
    request: [ { stage: teapot } ]
"#;
    let h = Harness::builder()
        .registry(plain_registry())
        .policies(policies)
        .start()
        .await;
    let r = h.get("/tea").await;
    assert_eq!(r.status, StatusCode::IM_A_TEAPOT);
    assert_eq!(r.text(), "short and stout");
    assert_eq!(r.header("x-engine"), Some("tt"));
    assert!(h.mock.state.upstream_requests().is_empty());
}

#[tokio::test]
async fn request_stages_can_edit_headers_on_the_way_in() {
    let policies = r#"
policies:
  - name: scrub
    request:
      - stage: request_headers
        with:
          remove: [x-internal-debug, cookie]
          set: { x-tenant: acme }
          add: { x-trace: from-engine }
"#;
    let h = Harness::builder().policies(policies).start().await;
    h.request(
        "GET",
        "/a",
        &[
            ("x-internal-debug", "1"),
            ("cookie", "s=1"),
            ("x-tenant", "evil"),
            ("x-trace", "client"),
        ],
        "",
    )
    .await;
    let seen = h.mock.state.last_upstream();
    assert!(seen.header("x-internal-debug").is_none() && seen.header("cookie").is_none());
    assert_eq!(seen.header("x-tenant"), Some("acme"));
    let traces: Vec<_> = seen
        .headers
        .get_all("x-trace")
        .iter()
        .map(|v| v.to_str().unwrap())
        .collect();
    assert_eq!(traces, ["client", "from-engine"]);
}

#[tokio::test]
async fn a_body_the_engine_cannot_read_unambiguously_is_refused_not_waved_through() {
    // Review finding: a deny policy keyed on `model == restricted` was skipped
    // for `{"model":"ok","model":"restricted"}`, which a last-key-wins upstream
    // reads as `restricted`.
    let policies = r#"
policies:
  - name: restricted-model
    match:
      method: POST
      path: /v1/images/generations
      json: [ { pointer: /model, equals: restricted } ]
    request: [ { stage: teapot } ]
"#;
    let h = Harness::builder()
        .registry(plain_registry())
        .policies(policies)
        .start()
        .await;
    let post = |body: &'static str, ct: Option<&'static str>| {
        let headers: Vec<(&str, &str)> = ct.map(|c| vec![("content-type", c)]).unwrap_or_default();
        let h = &h;
        async move {
            h.request("POST", "/v1/images/generations", &headers, body)
                .await
        }
    };

    // The policy applies as written…
    assert_eq!(
        post(r#"{"model":"restricted"}"#, Some("application/json"))
            .await
            .status,
        StatusCode::IM_A_TEAPOT
    );
    assert_eq!(
        post(r#"{"model":"fine"}"#, Some("application/json"))
            .await
            .status,
        StatusCode::OK
    );
    // …including to a body with no Content-Type, which the upstream will parse as JSON…
    assert_eq!(
        post(r#"{"model":"restricted"}"#, None).await.status,
        StatusCode::IM_A_TEAPOT
    );

    // …and every body it cannot evaluate is refused, never forwarded unexamined.
    let before = h.mock.state.upstream_requests().len();
    for body in [
        r#"{"model":"fine","model":"restricted"}"#,
        r#"{"model":"restricted"} trailing"#,
        "{not json",
        "\u{feff}{\"model\":\"restricted\"}",
    ] {
        let r = post(body, Some("application/json")).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{body:?}");
        assert_eq!(r.json()["error"]["code"], "ambiguous_body", "{body:?}");
        assert!(
            r.json()["error"]["message"]
                .as_str()
                .unwrap()
                .contains("restricted-model")
        );
    }
    assert_eq!(
        h.mock.state.upstream_requests().len(),
        before,
        "nothing ambiguous reached the upstream"
    );

    // Content that is not JSON at all (an upload, an empty body) is just not a match.
    let r = h
        .request(
            "POST",
            "/v1/images/generations",
            &[("content-type", "multipart/form-data; boundary=x")],
            b"--x\r\nraw\xff\r\n--x--".as_slice(),
        )
        .await;
    assert_eq!(r.status, StatusCode::OK);
    let r = h
        .request(
            "POST",
            "/v1/images/generations",
            &[("content-type", "application/json")],
            "",
        )
        .await;
    assert_eq!(r.status, StatusCode::OK);
}

// ─────────────────────────────────── own APIs ──────────────────────────────────

const ENHANCE_API: &str = r#"
policies:
  - name: enhance-api
    match: { path: /v1/prompts/enhance }
    route:
      handler: enhance
      with:
        llm: enhancer
        styles: [video, image]
        default_style: video
"#;

#[tokio::test]
async fn the_enhance_api_serves_prompt_enhancement_without_an_upstream() {
    let h = Harness::with_policies(ENHANCE_API).await;

    let r = h
        .post_json("/v1/prompts/enhance", r#"{"prompt":"a cat"}"#)
        .await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(
        r.json(),
        json!({"object":"prompt.enhancement","prompt":"ENHANCED[a cat]","original":"a cat","style":"video","enhanced":true,"cached":false,"model":"test-model"})
    );
    assert!(
        h.mock.state.last_llm().json()["messages"][0]["content"]
            .as_str()
            .unwrap()
            .contains("text-to-video")
    );

    let r = h
        .post_json(
            "/v1/prompts/enhance",
            r#"{"prompt":"a cat","style":"image"}"#,
        )
        .await;
    assert_eq!(r.json()["style"], "image");
    assert!(
        h.mock.state.last_llm().json()["messages"][0]["content"]
            .as_str()
            .unwrap()
            .contains("text-to-image")
    );

    // Each style has its own cache.
    let again = h
        .post_json("/v1/prompts/enhance", r#"{"prompt":"a cat"}"#)
        .await;
    assert_eq!(again.json()["cached"], true);

    assert!(
        h.mock.state.upstream_requests().is_empty(),
        "an own API never touches the upstream"
    );
}

#[tokio::test]
async fn the_enhance_api_validates_input_and_reports_failures() {
    let h = Harness::builder()
        .llm("timeout: 300ms")
        .policies(ENHANCE_API)
        .start()
        .await;

    let r = h
        .post_json("/v1/prompts/enhance", r#"{"prompt":"x","style":"poetry"}"#)
        .await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
    assert!(
        r.json()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("available: image, video")
    );

    assert_eq!(
        h.post_json("/v1/prompts/enhance", "{nope").await.status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        h.post_json("/v1/prompts/enhance", r#"{"prompt":"x","oops":1}"#)
            .await
            .status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        h.post_json("/v1/prompts/enhance", r#"{}"#).await.status,
        StatusCode::BAD_REQUEST
    );

    let r = h.get("/v1/prompts/enhance").await;
    assert_eq!(r.status, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(r.header("allow"), Some("POST"));

    let r = h
        .post_json("/v1/prompts/enhance", r#"{"prompt":"   "}"#)
        .await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(r.json()["enhanced"], false);
    assert_eq!(r.json()["skipped"], "empty");

    h.mock.state.set_llm(LlmBehavior {
        status: 500,
        ..Default::default()
    });
    let r = h
        .post_json("/v1/prompts/enhance", r#"{"prompt":"fails"}"#)
        .await;
    assert_eq!(r.status, StatusCode::BAD_GATEWAY);
    assert_eq!(r.json()["error"]["code"], "enhancement_failed");

    h.mock.state.set_llm(LlmBehavior {
        delay: std::time::Duration::from_secs(3),
        ..Default::default()
    });
    let r = h
        .post_json("/v1/prompts/enhance", r#"{"prompt":"times out"}"#)
        .await;
    assert_eq!(r.status, StatusCode::GATEWAY_TIMEOUT);

    h.mock.state.set_llm(LlmBehavior {
        reply: LlmReply::Text("I cannot help with that.".into()),
        ..Default::default()
    });
    let r = h
        .post_json("/v1/prompts/enhance", r#"{"prompt":"refused"}"#)
        .await;
    assert_eq!(r.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(r.json()["error"]["code"], "enhancement_refused");
}

#[tokio::test]
async fn the_respond_handler_serves_static_apis() {
    let policies = r#"
policies:
  - name: info
    match: { method: GET, path: /v1/policy/info }
    route:
      handler: respond
      with:
        json: { name: tt-policy-engine, features: [prompt_enhancement] }
        headers: { cache-control: max-age=60 }
  - name: gone
    match: { path: /v1/legacy/** }
    route:
      handler: respond
      with: { status: 410, body: "this API was retired", content_type: "text/plain" }
"#;
    let h = Harness::with_policies(policies).await;
    let r = h.get("/v1/policy/info").await;
    assert_eq!(r.header("content-type"), Some("application/json"));
    assert_eq!(r.header("cache-control"), Some("max-age=60"));
    assert_eq!(
        r.json(),
        json!({"name":"tt-policy-engine","features":["prompt_enhancement"]})
    );
    let r = h.get("/v1/legacy/anything/at/all").await;
    assert_eq!(r.status, StatusCode::GONE);
    assert_eq!(r.text(), "this API was retired");
}

// ─────────────────────── build-time validation of the YAML ──────────────────────

fn build(yaml: &str) -> Result<Arc<Engine>, String> {
    let config = parse_str(yaml).map_err(|e| e.to_string())?;
    let loaded = Loaded {
        config,
        base_dir: ".".into(),
        files: vec![],
    };
    Engine::new(
        loaded,
        None,
        plain_registry(),
        AccessLog::disabled(),
        BuildOptions::default(),
    )
    .map_err(|e| e.to_string())
}

#[test]
fn misconfigurations_fail_the_build_with_every_problem_listed() {
    let err = build(
        r#"
upstreams: { media: { url: 'http://localhost:1' } }
llms: { enhancer: { url: 'http://localhost:2/v1/chat/completions', model: m } }
policies:
  - name: wrong-phase
    request: [ { stage: response_headers, with: { set: { a: b } } } ]
  - name: unknown-stage
    request: [ { stage: no_such_stage } ]
  - name: unknown-llm
    request: [ { stage: prompt_enhancer, with: { llm: ghost } } ]
  - name: unknown-handler
    route: { handler: no_such_handler }
  - name: bad-setting
    request: [ { stage: prompt_enhancer, with: { llm: enhancer, temprature: 1 } } ]
  - name: bad-style
    request: [ { stage: prompt_enhancer, with: { llm: enhancer, style: poetry } } ]
  - name: bad-match
    match: { path_regex: '(' }
  - name: bad-filter
    match: { filter: { type: no_such_filter } }
"#,
    )
    .err()
    .expect("must be rejected");
    for needle in [
        "does not run in the request phase; list it under `response:`",
        "unknown stage \"no_such_stage\" (registered:",
        "unknown llm \"ghost\" (defined: enhancer)",
        "unknown handler \"no_such_handler\" (registered:",
        "temprature",
        "unknown style \"poetry\" (built-in: image, video, video_i2v)",
        "invalid path_regex",
        "unknown filter type \"no_such_filter\"",
    ] {
        assert!(err.contains(needle), "missing {needle:?} in:\n{err}");
    }
}

#[test]
fn a_valid_config_builds() {
    assert!(
        build(
            r#"
upstreams: { media: { url: 'http://localhost:1' } }
default_upstream: media
policies:
  - name: ok
    request: [ { stage: request_headers, with: { set: { a: b } } } ]
"#,
        )
        .is_ok()
    );
}

#[tokio::test]
async fn explain_reports_what_would_run_without_running_it() {
    let policies = r#"
policies:
  - name: universal
    priority: 1
    request:  [ { stage: request_headers, with: { set: { a: b } } } ]
    response: [ { stage: response_headers, with: { set: { c: d } } } ]
  - name: video
    priority: 50
    match: { method: POST, path: /v1/videos/generations, content_type: json }
    request: [ { stage: prompt_enhancer, with: { llm: enhancer } } ]
  - name: scoped
    priority: 60
    match: { path: /v1/videos/generations, json: [ { pointer: /model, equals: wan } ] }
    route: { proxy: media, rewrite: { add_prefix: /wan } }
"#;
    let h = Harness::builder().policies(policies).start().await;
    let snapshot = h.engine.snapshot();
    let headers = {
        let mut m = http::HeaderMap::new();
        m.insert("content-type", "application/json".parse().unwrap());
        m
    };
    let method = http::Method::POST;
    fn view<'a>(
        method: &'a http::Method,
        headers: &'a http::HeaderMap,
        body: Option<&'a bytes::Bytes>,
    ) -> RequestView<'a> {
        RequestView {
            method,
            path: "/v1/videos/generations",
            query: None,
            headers,
            peer: "127.0.0.1:1".parse().unwrap(),
            body,
        }
    }

    let e = snapshot.explain(&view(&method, &headers, None));
    use policy_engine::engine::matcher::Tri;
    let verdicts: Vec<_> = e
        .policies
        .iter()
        .map(|(n, _, t)| (n.to_string(), *t))
        .collect();
    assert_eq!(
        verdicts,
        [
            ("universal".to_string(), Tri::Yes),
            ("video".to_string(), Tri::Yes),
            ("scoped".to_string(), Tri::NeedsBody)
        ]
    );
    assert_eq!(
        e.request_stages,
        ["universal: request_headers", "video: prompt_enhancer"]
    );
    assert_eq!(e.response_stages, ["universal: response_headers"]);

    let body = bytes::Bytes::from_static(br#"{"model":"wan"}"#);
    let e = snapshot.explain(&view(&method, &headers, Some(&body)));
    assert_eq!(e.route.as_deref(), Some("proxy:media"));
}

/// `config/` is what people copy, so what its comments promise has to be what
/// it does. The details that drifted once: the media server also serves its
/// image and video APIs under deprecated prefixes, Dynamo's video API is a
/// path the media server does not have, and both serve `/v1/models`.
#[test]
fn the_shipped_config_routes_and_enhances_what_it_says_it_does() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("config/policy-engine.yml");
    let engine = Engine::from_path(
        &path,
        Registry::with_builtins(),
        AccessLog::disabled(),
        BuildOptions::default(),
    )
    .unwrap_or_else(|e| panic!("the shipped config must build: {e}"));
    let snapshot = engine.snapshot();
    let body = bytes::Bytes::from_static(br#"{"prompt":"a cat"}"#);
    let json = "application/json";

    // method, path, content type, route, and the policy whose enhancer runs (if any)
    let cases = [
        (
            "POST",
            "/v1/videos/generations",
            json,
            "proxy:media",
            Some("video-t2v-enhance"),
        ),
        (
            "POST",
            "/video/generations",
            json,
            "proxy:media",
            Some("video-t2v-enhance"),
        ),
        (
            "POST",
            "/v1/videos/generations/i2v",
            json,
            "proxy:media",
            Some("video-i2v-enhance"),
        ),
        (
            "POST",
            "/video/generations/i2v",
            json,
            "proxy:media",
            Some("video-i2v-enhance"),
        ),
        (
            "POST",
            "/v1/images/generations",
            json,
            "proxy:media",
            Some("image-enhance"),
        ),
        (
            "POST",
            "/image/generations",
            json,
            "proxy:media",
            Some("image-enhance"),
        ),
        // Uploads keep streaming, and an edit's prompt is an instruction, not a scene.
        (
            "POST",
            "/v1/videos/generations/i2v/upload",
            "multipart/form-data; boundary=x",
            "proxy:media",
            None,
        ),
        ("POST", "/v1/images/edits", json, "proxy:media", None),
        // Dynamo's own video API goes to Dynamo; the media server has no such path.
        (
            "POST",
            "/v1/videos",
            json,
            "proxy:dynamo",
            Some("video-t2v-enhance"),
        ),
        ("POST", "/v1/videos/stream", json, "proxy:dynamo", None),
        ("POST", "/v1/chat/completions", json, "proxy:dynamo", None),
        // Served by both upstreams, so deliberately not routed to Dynamo.
        ("GET", "/v1/models", "", "proxy:media", None),
        ("POST", "/v1/prompts/enhance", json, "handler:enhance", None),
        ("GET", "/anything/else", "", "proxy:media", None),
    ];
    for (method, path, content_type, route, enhanced_by) in cases {
        let method = http::Method::from_bytes(method.as_bytes()).unwrap();
        let mut headers = http::HeaderMap::new();
        if !content_type.is_empty() {
            headers.insert("content-type", content_type.parse().unwrap());
        }
        let e = snapshot.explain(&RequestView {
            method: &method,
            path,
            query: None,
            headers: &headers,
            peer: "127.0.0.1:1".parse().unwrap(),
            body: Some(&body),
        });
        assert_eq!(e.route.as_deref(), Some(route), "{method} {path}: route");
        let expected: Vec<String> = enhanced_by
            .map(|p| format!("{p}: prompt_enhancer"))
            .into_iter()
            .collect();
        assert_eq!(
            e.request_stages, expected,
            "{method} {path}: request stages"
        );
    }
    // The media server lowercases /v1/generations/ paths, so PUP must match any case.
    for path in [
        "/v1/generations/black-forest-labs/flux-3-image-klein",
        "/v1/generations/Black-Forest-Labs/FLUX-3-Image-Klein",
    ] {
        let mut headers = http::HeaderMap::new();
        headers.insert("content-type", json.parse().unwrap());
        let e = snapshot.explain(&RequestView {
            method: &http::Method::POST,
            path,
            query: None,
            headers: &headers,
            peer: "127.0.0.1:1".parse().unwrap(),
            body: Some(&body),
        });
        assert_eq!(e.route.as_deref(), Some("proxy:media"), "{path}: route");
        assert_eq!(
            e.request_stages,
            vec!["flux3-pup: pup".to_string()],
            "{path}: request stages"
        );
    }
}

/// The example that puts the request portal below the policy engine
/// (`config/examples/request-portal/`) sends to the portal every call that
/// submits work and every call about an existing job (polling it, downloading
/// it, cancelling it), and leaves the rest direct. The portal's own tables
/// for the same paths are in `request-portal/config/request-portal.yml`
/// (`routes` for what is queued, `jobs.routes` for what is asked of every
/// media server); its tests (`tests/shipped_config.rs` there) hold the other
/// half of these lists, so a path added here needs a route there.
#[test]
fn the_request_portal_example_sends_submits_and_job_calls_to_the_portal_and_leaves_the_rest_direct()
{
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("config/examples/request-portal/policy-engine.yml");
    let engine = Engine::from_path(
        &path,
        Registry::with_builtins(),
        AccessLog::disabled(),
        BuildOptions::default(),
    )
    .unwrap_or_else(|e| panic!("the example must build: {e}"));
    let snapshot = engine.snapshot();
    let body = bytes::Bytes::from_static(br#"{"prompt":"a cat"}"#);
    let json = "application/json";
    let multipart = "multipart/form-data; boundary=x";

    let queued = [
        // The generation API: one submit path per model, in any case, with or
        // without a trailing slash.
        (
            "POST",
            "/v1/generations/black-forest-labs/flux-3-image-klein",
            json,
        ),
        (
            "POST",
            "/v1/generations/Black-Forest-Labs/FLUX-3-Image-Klein",
            json,
        ),
        (
            "POST",
            "/v1/generations/black-forest-labs/flux.2-klein-4b",
            json,
        ),
        ("POST", "/v1/generations/ideogram-ai/ideogram-4", json),
        ("POST", "/v1/generations/qwen/qwen-image-edit-2511", json),
        ("POST", "/v1/generations/lightricks/ltx-2.3-fast", json),
        ("POST", "/v1/generations/wan-ai/wan2.2-i2v-a14b/", json),
        ("POST", "/v1/generations/minimaxai/minimax-h3-fl2va", json),
        (
            "POST",
            "/v1/generations/fastvideo/minimax-h3-ref2va-fasth3-omni",
            json,
        ),
        // The image and video APIs, and their deprecated aliases.
        ("POST", "/v1/images/generations", json),
        ("POST", "/v1/images/edits", multipart),
        ("POST", "/v1/images/image-to-image", json),
        ("POST", "/image/generations", json),
        ("POST", "/image/edits", multipart),
        ("POST", "/image/image-to-image", json),
        ("POST", "/v1/videos/generations", json),
        ("POST", "/v1/videos/generations/i2v", json),
        ("POST", "/v1/videos/generations/i2v/upload", multipart),
        ("POST", "/v1/videos/generations/ref2va", json),
        ("POST", "/video/generations", json),
        ("POST", "/video/generations/i2v", json),
        ("POST", "/video/generations/i2v/upload", multipart),
    ];
    let id = "0199c2a0-0000-7000-8000-000000000001";
    let job = |suffix: &str| format!("/v1/jobs/{id}{suffix}");
    let video = |suffix: &str| format!("/v1/videos/generations/{id}{suffix}");
    // A job lives on the media server that accepted it, so a call about it
    // goes to the portal, which asks every media server. The portal does not
    // queue it: behind the backlog, a cancel would arrive after the job it
    // meant to stop.
    let (job_get, job_content, job_cancel) = (job(""), job("/content/0"), job("/cancel"));
    let (video_get, video_download, video_cancel) =
        (video(""), video("/download"), video("/cancel"));
    let jobs = [
        ("GET", "/v1/jobs", ""),
        ("GET", job_get.as_str(), ""),
        ("DELETE", job_get.as_str(), ""),
        ("GET", job_content.as_str(), ""),
        ("POST", job_cancel.as_str(), json),
        ("GET", "/v1/videos/jobs", ""),
        ("GET", video_get.as_str(), ""),
        ("DELETE", video_get.as_str(), ""),
        ("GET", video_download.as_str(), ""),
        ("POST", video_cancel.as_str(), json),
        ("GET", "/v1/videos/generations/abc123", ""),
    ];
    let direct = [
        // The media server's C++ server has no `/video/...` job paths.
        ("GET", "/video/generations/abc123", ""),
        ("GET", "/video/jobs", ""),
        (
            "GET",
            "/v1/generations/black-forest-labs/flux-3-image-klein",
            "",
        ),
        // Not a model's submit path.
        ("POST", "/v1/generations/black-forest-labs", json),
        (
            "POST",
            "/v1/generations/black-forest-labs/flux-3-image-klein/extra",
            json,
        ),
        ("GET", "/v1/models", ""),
    ];
    for (expected, cases) in [
        ("proxy:portal", &queued[..]),
        ("proxy:portal", &jobs[..]),
        ("proxy:media", &direct[..]),
    ] {
        for (method, path, content_type) in cases {
            let method = http::Method::from_bytes(method.as_bytes()).unwrap();
            let mut headers = http::HeaderMap::new();
            if !content_type.is_empty() {
                headers.insert("content-type", content_type.parse().unwrap());
            }
            let e = snapshot.explain(&RequestView {
                method: &method,
                path,
                query: None,
                headers: &headers,
                peer: "127.0.0.1:1".parse().unwrap(),
                body: Some(&body),
            });
            assert_eq!(e.route.as_deref(), Some(expected), "{method} {path}");
        }
    }
}
