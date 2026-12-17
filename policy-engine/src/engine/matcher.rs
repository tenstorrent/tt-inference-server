// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Compiles a policy's `match:` block into a small evaluator.
//!
//! Evaluation is three-valued: [`Tri::NeedsBody`] means "cannot tell from the
//! headers". `No` beats `NeedsBody` in an AND, so a request that already fails
//! the path or content-type check is never buffered just to evaluate a JSON
//! predicate on it.

use std::sync::Arc;

use anyhow::{Context, bail};
use http::{HeaderName, Method};
use regex::Regex;
use serde_json::Value;

use crate::config::{HeaderMatch, JsonMatch, MatchConfig};
use crate::json_pointer::{self, Pointer};
use crate::plugin::{BuildCtx, Filter, Registry, RequestView, maybe_json, media_type};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tri {
    Yes,
    No,
    /// Cannot tell from the headers; the body is needed.
    NeedsBody,
    /// The body is there but malformed or ambiguous (invalid JSON, duplicate
    /// keys on the examined path), so a body predicate cannot be evaluated. The
    /// engine refuses such a request: letting it through unmatched would leave
    /// the upstream's more lenient parser to guess, which is how filters get
    /// bypassed.
    Ambiguous,
}

impl Tri {
    fn and(self, other: Tri) -> Tri {
        match (self, other) {
            (Tri::No, _) | (_, Tri::No) => Tri::No,
            (Tri::Ambiguous, _) | (_, Tri::Ambiguous) => Tri::Ambiguous,
            (Tri::NeedsBody, _) | (_, Tri::NeedsBody) => Tri::NeedsBody,
            _ => Tri::Yes,
        }
    }

    fn or(self, other: Tri) -> Tri {
        match (self, other) {
            (Tri::Yes, _) | (_, Tri::Yes) => Tri::Yes,
            (Tri::Ambiguous, _) | (_, Tri::Ambiguous) => Tri::Ambiguous,
            (Tri::NeedsBody, _) | (_, Tri::NeedsBody) => Tri::NeedsBody,
            _ => Tri::No,
        }
    }

    fn not(self) -> Tri {
        match self {
            Tri::Yes => Tri::No,
            Tri::No => Tri::Yes,
            other => other,
        }
    }
}

impl From<bool> for Tri {
    fn from(b: bool) -> Self {
        if b { Tri::Yes } else { Tri::No }
    }
}

pub struct Matcher {
    root: Node,
    needs_body: bool,
}

enum Node {
    True,
    All(Vec<Node>),
    Any(Vec<Node>),
    Not(Box<Node>),
    Method(Vec<Method>),
    Path(Vec<PathPattern>),
    PathRegex(Regex),
    Header(HeaderPred),
    ContentType(Vec<MediaPattern>),
    Json(JsonPred),
    Custom(Arc<dyn Filter>),
}

impl Matcher {
    pub fn compile(
        cfg: &MatchConfig,
        ctx: &BuildCtx<'_>,
        registry: &Registry,
    ) -> anyhow::Result<Matcher> {
        let root = compile_node(cfg, ctx, registry)?;
        let needs_body = node_needs_body(&root);
        Ok(Matcher { root, needs_body })
    }

    /// Matches every request.
    pub fn always() -> Matcher {
        Matcher {
            root: Node::True,
            needs_body: false,
        }
    }

    /// Does deciding this match ever require the body?
    pub fn needs_body(&self) -> bool {
        self.needs_body
    }

    pub fn eval(&self, view: &RequestView<'_>) -> Tri {
        eval(&self.root, view)
    }
}

fn node_needs_body(node: &Node) -> bool {
    match node {
        Node::Json(_) => true,
        Node::Custom(f) => f.needs_body(),
        Node::All(v) | Node::Any(v) => v.iter().any(node_needs_body),
        Node::Not(n) => node_needs_body(n),
        _ => false,
    }
}

fn compile_node(
    cfg: &MatchConfig,
    ctx: &BuildCtx<'_>,
    registry: &Registry,
) -> anyhow::Result<Node> {
    let mut parts = Vec::new();

    if let Some(methods) = &cfg.method {
        let mut set = Vec::new();
        for m in methods.iter() {
            set.push(
                Method::from_bytes(m.to_ascii_uppercase().as_bytes())
                    .with_context(|| format!("invalid method {m:?}"))?,
            );
        }
        parts.push(Node::Method(set));
    }
    if let Some(paths) = &cfg.path {
        let mut pats = Vec::new();
        for p in paths.iter() {
            pats.push(PathPattern::parse(p)?);
        }
        parts.push(Node::Path(pats));
    }
    if let Some(re) = &cfg.path_regex {
        parts.push(Node::PathRegex(
            Regex::new(re).with_context(|| format!("invalid path_regex {re:?}"))?,
        ));
    }
    for h in &cfg.headers {
        parts.push(Node::Header(HeaderPred::compile(h)?));
    }
    if let Some(types) = &cfg.content_type {
        parts.push(Node::ContentType(
            types.iter().map(|t| MediaPattern::parse(t)).collect(),
        ));
    }
    for j in &cfg.json {
        parts.push(Node::Json(JsonPred::compile(j)?));
    }
    for sub in &cfg.all {
        parts.push(compile_node(sub, ctx, registry)?);
    }
    if !cfg.any.is_empty() {
        let any = cfg
            .any
            .iter()
            .map(|sub| compile_node(sub, ctx, registry))
            .collect::<anyhow::Result<Vec<_>>>()?;
        parts.push(Node::Any(any));
    }
    if let Some(inner) = &cfg.not {
        parts.push(Node::Not(Box::new(compile_node(inner, ctx, registry)?)));
    }
    if let Some(f) = &cfg.filter {
        let factory = registry.filters.get(&f.kind).ok_or_else(|| {
            anyhow::anyhow!(
                "unknown filter type {:?} (registered: {})",
                f.kind,
                registry.filter_names().join(", ")
            )
        })?;
        let filter =
            factory(ctx, &f.with).with_context(|| format!("building filter {:?}", f.kind))?;
        parts.push(Node::Custom(filter));
    }

    Ok(match parts.len() {
        0 => Node::True,
        1 => parts.pop().expect("one part"),
        _ => Node::All(parts),
    })
}

fn eval(node: &Node, view: &RequestView<'_>) -> Tri {
    match node {
        Node::True => Tri::Yes,
        Node::All(nodes) => nodes.iter().fold(Tri::Yes, |acc, n| {
            if acc == Tri::No {
                acc
            } else {
                acc.and(eval(n, view))
            }
        }),
        Node::Any(nodes) => nodes.iter().fold(Tri::No, |acc, n| {
            if acc == Tri::Yes {
                acc
            } else {
                acc.or(eval(n, view))
            }
        }),
        Node::Not(n) => eval(n, view).not(),
        Node::Method(methods) => methods.iter().any(|m| m == view.method).into(),
        Node::Path(pats) => {
            let path = trim_trailing_slash(view.path);
            pats.iter().any(|p| p.matches(path)).into()
        }
        Node::PathRegex(re) => re.is_match(view.path).into(),
        Node::Header(h) => h.eval(view.headers).into(),
        Node::ContentType(pats) => {
            let media = media_type(view.headers);
            let unlabelled = !view.headers.contains_key(http::header::CONTENT_TYPE);
            pats.iter()
                .any(|p| p.matches(media.as_deref(), unlabelled))
                .into()
        }
        Node::Json(j) => match view.body {
            None => Tri::NeedsBody,
            // No document, or a body that is plainly not JSON (an upload): the
            // predicate has nothing to say, so the policy does not apply.
            Some(body) if body.is_empty() || !maybe_json(view.headers) => Tri::No,
            Some(body) => match j.eval(body) {
                Ok(matched) => matched.into(),
                Err(_) => Tri::Ambiguous,
            },
        },
        Node::Custom(f) => {
            if f.needs_body() && view.body.is_none() {
                Tri::NeedsBody
            } else {
                f.matches(view).into()
            }
        }
    }
}

fn trim_trailing_slash(path: &str) -> &str {
    if path.len() > 1 {
        path.strip_suffix('/').unwrap_or(path)
    } else {
        path
    }
}

/// `*` / `{name}` = exactly one segment, a trailing `**` = zero or more.
#[derive(Debug)]
pub struct PathPattern {
    segments: Vec<Seg>,
    rest: bool,
}

#[derive(Debug)]
enum Seg {
    Lit(String),
    Any,
}

impl PathPattern {
    pub fn parse(pattern: &str) -> anyhow::Result<Self> {
        if !pattern.starts_with('/') {
            bail!("path pattern {pattern:?} must start with '/'");
        }
        let trimmed = trim_trailing_slash(pattern);
        let mut segments = Vec::new();
        let mut rest = false;
        let parts: Vec<&str> = trimmed
            .split('/')
            .skip(1)
            .filter(|s| !s.is_empty())
            .collect();
        for (i, seg) in parts.iter().enumerate() {
            match *seg {
                "**" => {
                    if i != parts.len() - 1 {
                        bail!("path pattern {pattern:?}: `**` is only allowed as the last segment");
                    }
                    rest = true;
                }
                "*" => segments.push(Seg::Any),
                s if s.starts_with('{') && s.ends_with('}') && s.len() > 2 => {
                    segments.push(Seg::Any)
                }
                s if s.contains('*') || s.contains('{') || s.contains('}') => {
                    bail!("path pattern {pattern:?}: wildcards must be a whole segment, got {s:?}")
                }
                s => segments.push(Seg::Lit(s.to_string())),
            }
        }
        Ok(Self { segments, rest })
    }

    pub fn matches(&self, path: &str) -> bool {
        let mut it = path.split('/').skip(1).filter(|s| !s.is_empty());
        for seg in &self.segments {
            match (seg, it.next()) {
                (Seg::Lit(l), Some(s)) if l == s => {}
                (Seg::Any, Some(_)) => {}
                _ => return false,
            }
        }
        self.rest || it.next().is_none()
    }
}

struct MediaPattern {
    kind: MediaKind,
}

enum MediaKind {
    Json,
    Any,
    Exact(String),
    Wildcard(String),
}

impl MediaPattern {
    fn parse(p: &str) -> Self {
        let p = p.trim().to_ascii_lowercase();
        let kind = match p.as_str() {
            "json" => MediaKind::Json,
            "*/*" | "*" => MediaKind::Any,
            _ => match p.strip_suffix("/*") {
                Some(prefix) => MediaKind::Wildcard(format!("{prefix}/")),
                None => MediaKind::Exact(p),
            },
        };
        Self { kind }
    }

    /// `unlabelled`: the request has no `Content-Type`. `json` and `*/*` match
    /// it (servers commonly parse an unlabelled body as JSON, so a policy that
    /// insists on the header could be bypassed by omitting it); exact types do not.
    fn matches(&self, media: Option<&str>, unlabelled: bool) -> bool {
        match (&self.kind, media) {
            (MediaKind::Any, _) => true,
            (MediaKind::Json, None) => unlabelled,
            (MediaKind::Json, Some(m)) => m == "application/json" || m.ends_with("+json"),
            (_, None) => false,
            (MediaKind::Exact(e), Some(m)) => m == e,
            (MediaKind::Wildcard(prefix), Some(m)) => m.starts_with(prefix.as_str()),
        }
    }
}

struct HeaderPred {
    name: HeaderName,
    equals: Option<String>,
    prefix: Option<String>,
    contains: Option<String>,
    regex: Option<Regex>,
    present: Option<bool>,
}

impl HeaderPred {
    fn compile(cfg: &HeaderMatch) -> anyhow::Result<Self> {
        let name = HeaderName::try_from(cfg.name.as_str())
            .with_context(|| format!("invalid header name {:?}", cfg.name))?;
        if cfg.equals.is_none()
            && cfg.prefix.is_none()
            && cfg.contains.is_none()
            && cfg.regex.is_none()
            && cfg.present.is_none()
        {
            bail!(
                "header match on {:?} needs one of equals / prefix / contains / regex / present",
                cfg.name
            );
        }
        Ok(Self {
            name,
            equals: cfg.equals.clone(),
            prefix: cfg.prefix.clone(),
            contains: cfg.contains.clone(),
            regex: cfg
                .regex
                .as_deref()
                .map(Regex::new)
                .transpose()
                .with_context(|| format!("invalid regex for header {:?}", cfg.name))?,
            present: cfg.present,
        })
    }

    fn eval(&self, headers: &http::HeaderMap) -> bool {
        let mut values = headers.get_all(&self.name).iter().peekable();
        let present = values.peek().is_some();
        if let Some(want) = self.present
            && want != present
        {
            return false;
        }
        let needs_value = self.equals.is_some()
            || self.prefix.is_some()
            || self.contains.is_some()
            || self.regex.is_some();
        if !needs_value {
            return true;
        }
        // Any one value of a repeated header may satisfy all the operators.
        values.any(|v| {
            let Ok(s) = v.to_str() else { return false };
            self.equals.as_deref().is_none_or(|e| s == e)
                && self.prefix.as_deref().is_none_or(|p| s.starts_with(p))
                && self.contains.as_deref().is_none_or(|c| s.contains(c))
                && self.regex.as_ref().is_none_or(|r| r.is_match(s))
        })
    }
}

struct JsonPred {
    pointer: Pointer,
    exists: Option<bool>,
    equals: Option<Value>,
    one_of: Option<Vec<Value>>,
    regex: Option<Regex>,
    contains: Option<String>,
}

impl JsonPred {
    fn compile(cfg: &JsonMatch) -> anyhow::Result<Self> {
        let pointer = Pointer::parse(&cfg.pointer).map_err(anyhow::Error::from)?;
        if cfg.exists.is_none()
            && cfg.equals.is_none()
            && cfg.one_of.is_none()
            && cfg.regex.is_none()
            && cfg.contains.is_none()
        {
            bail!(
                "json match on {:?} needs one of exists / equals / one_of / regex / contains",
                cfg.pointer
            );
        }
        Ok(Self {
            pointer,
            exists: cfg.exists,
            equals: cfg.equals.clone(),
            one_of: cfg.one_of.clone(),
            regex: cfg
                .regex
                .as_deref()
                .map(Regex::new)
                .transpose()
                .with_context(|| format!("invalid regex for json pointer {:?}", cfg.pointer))?,
            contains: cfg.contains.clone(),
        })
    }

    /// `Err` means the body cannot be evaluated (invalid JSON, duplicate keys).
    fn eval(&self, body: &[u8]) -> Result<bool, json_pointer::JsonError> {
        let value = json_pointer::locate_value(body, &self.pointer)?;
        Ok(self.matches_value(value))
    }

    fn matches_value(&self, value: Option<Value>) -> bool {
        let exists = value.as_ref().is_some_and(|v| !v.is_null());
        if self.exists.is_some_and(|want| want != exists) {
            return false;
        }
        let needs_value = self.equals.is_some()
            || self.one_of.is_some()
            || self.regex.is_some()
            || self.contains.is_some();
        if !needs_value {
            return true;
        }
        let Some(v) = value else { return false };
        self.equals.as_ref().is_none_or(|e| *e == v)
            && self.one_of.as_ref().is_none_or(|set| set.contains(&v))
            && self
                .regex
                .as_ref()
                .is_none_or(|r| v.as_str().is_some_and(|s| r.is_match(s)))
            && self
                .contains
                .as_deref()
                .is_none_or(|c| v.as_str().is_some_and(|s| s.contains(c)))
    }
}

#[cfg(test)]
mod tests {
    use std::net::SocketAddr;

    use bytes::Bytes;
    use http::{HeaderMap, HeaderValue};

    use super::*;
    use crate::plugin::with_test_ctx;

    fn matcher(yaml: &str) -> Matcher {
        let cfg: MatchConfig = serde_yaml_ng::from_str(yaml).unwrap();
        with_test_ctx(|ctx| Matcher::compile(&cfg, ctx, &Registry::new()).unwrap())
    }

    struct Req {
        method: Method,
        path: &'static str,
        headers: HeaderMap,
        body: Option<Bytes>,
    }

    impl Req {
        fn new(method: &str, path: &'static str) -> Self {
            Self {
                method: Method::from_bytes(method.as_bytes()).unwrap(),
                path,
                headers: HeaderMap::new(),
                body: None,
            }
        }
        fn header(mut self, k: &'static str, v: &'static str) -> Self {
            self.headers.append(k, HeaderValue::from_static(v));
            self
        }
        fn json(mut self, body: &'static str) -> Self {
            self.body = Some(Bytes::from_static(body.as_bytes()));
            self.header("content-type", "application/json")
        }
        fn eval(&self, m: &Matcher) -> Tri {
            let peer: SocketAddr = "127.0.0.1:1".parse().unwrap();
            m.eval(&RequestView {
                method: &self.method,
                path: self.path,
                query: None,
                headers: &self.headers,
                peer,
                body: self.body.as_ref(),
            })
        }
        fn head_only(&self, m: &Matcher) -> Tri {
            let peer: SocketAddr = "127.0.0.1:1".parse().unwrap();
            m.eval(&RequestView {
                method: &self.method,
                path: self.path,
                query: None,
                headers: &self.headers,
                peer,
                body: None,
            })
        }
    }

    #[test]
    fn empty_match_is_universal() {
        let m = matcher("{}");
        assert_eq!(Req::new("GET", "/anything").eval(&m), Tri::Yes);
        assert!(!m.needs_body());
    }

    #[test]
    fn method_and_path_globs() {
        let m = matcher("method: [post, PUT]\npath: [/v1/videos/generations, '/v1/images/**']");
        assert_eq!(
            Req::new("POST", "/v1/videos/generations").eval(&m),
            Tri::Yes
        );
        assert_eq!(Req::new("PUT", "/v1/images/generations").eval(&m), Tri::Yes);
        assert_eq!(
            Req::new("PUT", "/v1/images").eval(&m),
            Tri::Yes,
            "`**` matches zero segments"
        );
        assert_eq!(Req::new("GET", "/v1/videos/generations").eval(&m), Tri::No);
        assert_eq!(
            Req::new("POST", "/v1/videos/generations/abc").eval(&m),
            Tri::No
        );
        assert_eq!(
            Req::new("POST", "/v1/videos/generations/").eval(&m),
            Tri::Yes,
            "trailing slash ignored"
        );
    }

    #[test]
    fn single_segment_wildcards() {
        let m = matcher("path: ['/v1/videos/generations/{job_id}/download', '/x/*/y']");
        assert_eq!(
            Req::new("GET", "/v1/videos/generations/42/download").eval(&m),
            Tri::Yes
        );
        assert_eq!(
            Req::new("GET", "/v1/videos/generations/download").eval(&m),
            Tri::No
        );
        assert_eq!(Req::new("GET", "/x/anything/y").eval(&m), Tri::Yes);
        assert_eq!(Req::new("GET", "/x/a/b/y").eval(&m), Tri::No);
    }

    #[test]
    fn bad_path_patterns_are_rejected_at_compile_time() {
        for bad in ["no-slash", "/a/**/b", "/a/b*", "/a/{x"] {
            assert!(PathPattern::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn regex_headers_and_content_type() {
        let m = matcher(
            "path_regex: '^/v1/(images|videos)/'\n\
             headers: [{name: x-tenant, regex: '^acme-'}, {name: x-debug, present: false}]\n\
             content_type: [json, 'image/*']",
        );
        let ok = Req::new("POST", "/v1/videos/x")
            .header("x-tenant", "acme-1")
            .header("content-type", "application/json; charset=utf-8");
        assert_eq!(ok.eval(&m), Tri::Yes);
        let img = Req::new("POST", "/v1/images/x")
            .header("x-tenant", "acme-9")
            .header("content-type", "image/png");
        assert_eq!(img.eval(&m), Tri::Yes);
        let debug = Req::new("POST", "/v1/videos/x")
            .header("x-tenant", "acme-1")
            .header("content-type", "application/json")
            .header("x-debug", "1");
        assert_eq!(debug.eval(&m), Tri::No);
        let wrong_ct = Req::new("POST", "/v1/videos/x")
            .header("x-tenant", "acme-1")
            .header("content-type", "text/plain");
        assert_eq!(wrong_ct.eval(&m), Tri::No);
    }

    #[test]
    fn repeated_headers_match_if_any_value_does() {
        let m = matcher("headers: [{name: x-flag, equals: on}]");
        let r = Req::new("GET", "/")
            .header("x-flag", "off")
            .header("x-flag", "on");
        assert_eq!(r.eval(&m), Tri::Yes);
    }

    #[test]
    fn json_predicates_need_the_body() {
        let m = matcher(
            "json: [{pointer: /model, one_of: [wan2.2, ltx]}, {pointer: /structured_prompt, exists: false}]",
        );
        assert!(m.needs_body());
        let r = Req::new("POST", "/").json(r#"{"model":"ltx","prompt":"x"}"#);
        assert_eq!(r.head_only(&m), Tri::NeedsBody);
        assert_eq!(r.eval(&m), Tri::Yes);
        let r = Req::new("POST", "/").json(r#"{"model":"other"}"#);
        assert_eq!(r.eval(&m), Tri::No);
        let r = Req::new("POST", "/").json(r#"{"model":"ltx","structured_prompt":{"a":1}}"#);
        assert_eq!(r.eval(&m), Tri::No);
    }

    #[test]
    fn head_failures_win_over_needs_body() {
        // A GET never gets buffered just to evaluate the JSON predicate.
        let m = matcher("method: POST\njson: [{pointer: /prompt, exists: true}]");
        assert_eq!(Req::new("GET", "/").head_only(&m), Tri::No);
        assert_eq!(Req::new("POST", "/").head_only(&m), Tri::NeedsBody);
        // And a non-JSON upload is excluded by content type before any buffering.
        let m = matcher("content_type: json\njson: [{pointer: /prompt, exists: true}]");
        let upload =
            Req::new("POST", "/").header("content-type", "multipart/form-data; boundary=x");
        assert_eq!(upload.head_only(&m), Tri::No);
    }

    #[test]
    fn json_predicate_semantics() {
        let m = matcher("json: [{pointer: /n, equals: 3}]");
        assert_eq!(Req::new("POST", "/").json(r#"{"n":3}"#).eval(&m), Tri::Yes);
        assert_eq!(Req::new("POST", "/").json(r#"{"n":"3"}"#).eval(&m), Tri::No);
        let m = matcher("json: [{pointer: /prompt, contains: cat}]");
        assert_eq!(
            Req::new("POST", "/").json(r#"{"prompt":"a cat"}"#).eval(&m),
            Tri::Yes
        );
        assert_eq!(
            Req::new("POST", "/").json(r#"{"prompt":7}"#).eval(&m),
            Tri::No
        );
        // null counts as absent.
        let m = matcher("json: [{pointer: /x, exists: false}]");
        assert_eq!(
            Req::new("POST", "/").json(r#"{"x":null}"#).eval(&m),
            Tri::Yes
        );
    }

    #[test]
    fn unparseable_or_ambiguous_json_is_ambiguous_not_a_silent_no_match() {
        // Review finding: this used to evaluate to "no match", so a policy that
        // denies `model == restricted` was skipped for a body the upstream's
        // lenient parser would read differently.
        let m = matcher("json: [{pointer: /model, equals: restricted}]");
        for body in [
            "not json",
            r#"{"model":"ok","model":"restricted"}"#,
            r#"{"model":"restricted"} trailing"#,
            "\u{feff}{\"model\":\"restricted\"}",
        ] {
            assert_eq!(
                Req::new("POST", "/").json(body).eval(&m),
                Tri::Ambiguous,
                "{body:?}"
            );
        }
        // `exists: false` is no exception: an unreadable body does not "not have" the field.
        let m = matcher("json: [{pointer: /structured_prompt, exists: false}]");
        assert_eq!(Req::new("POST", "/").json("{oops").eval(&m), Tri::Ambiguous);
        // Combinators: a definite No still wins, ambiguity survives `not`.
        let m = matcher("method: GET\njson: [{pointer: /a, exists: true}]");
        assert_eq!(Req::new("POST", "/").json("{oops").eval(&m), Tri::No);
        let m = matcher("not: { json: [{pointer: /a, exists: true}] }");
        assert_eq!(Req::new("POST", "/").json("{oops").eval(&m), Tri::Ambiguous);
    }

    #[test]
    fn bodies_that_are_not_json_never_raise_ambiguity() {
        let m = matcher("json: [{pointer: /prompt, exists: true}]");
        let upload =
            Req::new("POST", "/").header("content-type", "multipart/form-data; boundary=x");
        let mut upload = upload;
        upload.body = Some(Bytes::from_static(b"--x\r\nbinary\xff\r\n--x--"));
        assert_eq!(upload.eval(&m), Tri::No, "an upload is simply not a match");
        let mut empty = Req::new("POST", "/").header("content-type", "application/json");
        empty.body = Some(Bytes::new());
        assert_eq!(empty.eval(&m), Tri::No, "no document, nothing to evaluate");
    }

    #[test]
    fn an_unlabelled_body_counts_as_possibly_json() {
        // FastAPI parses a body with no Content-Type as JSON, so a policy that
        // insisted on the header could be bypassed by omitting it.
        let m = matcher("content_type: json");
        assert_eq!(Req::new("POST", "/").eval(&m), Tri::Yes, "no content-type");
        assert_eq!(
            Req::new("POST", "/")
                .header("content-type", "text/plain")
                .eval(&m),
            Tri::No
        );
        let strict = matcher("content_type: application/json");
        assert_eq!(
            Req::new("POST", "/").eval(&strict),
            Tri::No,
            "an exact type is exact"
        );
        // JSON predicates evaluate an unlabelled body as JSON.
        let m = matcher("json: [{pointer: /model, equals: restricted}]");
        let mut r = Req::new("POST", "/");
        r.body = Some(Bytes::from_static(br#"{"model":"restricted"}"#));
        assert_eq!(r.eval(&m), Tri::Yes);
    }

    #[test]
    fn all_any_not_compose() {
        let m = matcher(
            "all: [{method: POST}]\n\
             any: [{path: /a}, {path: /b}]\n\
             not: {headers: [{name: x-skip, present: true}]}",
        );
        assert_eq!(Req::new("POST", "/a").eval(&m), Tri::Yes);
        assert_eq!(Req::new("POST", "/b").eval(&m), Tri::Yes);
        assert_eq!(Req::new("POST", "/c").eval(&m), Tri::No);
        assert_eq!(
            Req::new("POST", "/a").header("x-skip", "1").eval(&m),
            Tri::No
        );
        assert_eq!(Req::new("GET", "/a").eval(&m), Tri::No);
    }

    #[test]
    fn tri_logic_tables() {
        use Tri::*;
        assert_eq!(No.and(NeedsBody), No);
        assert_eq!(Yes.and(NeedsBody), NeedsBody);
        assert_eq!(Yes.or(NeedsBody), Yes);
        assert_eq!(No.or(NeedsBody), NeedsBody);
        assert_eq!(NeedsBody.not(), NeedsBody);
    }

    struct HasHeader(&'static str);
    impl Filter for HasHeader {
        fn matches(&self, req: &RequestView<'_>) -> bool {
            req.headers.contains_key(self.0)
        }
    }

    struct BodyNonEmpty;
    impl Filter for BodyNonEmpty {
        fn matches(&self, req: &RequestView<'_>) -> bool {
            req.body.is_some_and(|b| !b.is_empty())
        }
        fn needs_body(&self) -> bool {
            true
        }
    }

    #[test]
    fn custom_filters_plug_in_by_name() {
        let mut registry = Registry::new();
        registry.register_filter("has_header", |_, with| {
            let name = with["name"].as_str().unwrap().to_string();
            Ok(Arc::new(HasHeader(Box::leak(name.into_boxed_str()))) as Arc<dyn Filter>)
        });
        registry.register_filter("body_non_empty", |_, _| {
            Ok(Arc::new(BodyNonEmpty) as Arc<dyn Filter>)
        });
        let build = |yaml: &str| {
            let cfg: MatchConfig = serde_yaml_ng::from_str(yaml).unwrap();
            with_test_ctx(|ctx| Matcher::compile(&cfg, ctx, &registry))
        };

        let m = build("filter: {type: has_header, with: {name: x-vip}}").unwrap();
        assert_eq!(Req::new("GET", "/").header("x-vip", "1").eval(&m), Tri::Yes);
        assert_eq!(Req::new("GET", "/").eval(&m), Tri::No);
        assert!(!m.needs_body());

        let m = build("filter: {type: body_non_empty}").unwrap();
        assert!(m.needs_body());
        assert_eq!(Req::new("POST", "/").head_only(&m), Tri::NeedsBody);
        assert_eq!(Req::new("POST", "/").json(r#"{"a":1}"#).eval(&m), Tri::Yes);

        let err = build("filter: {type: nope}").err().unwrap().to_string();
        assert!(err.contains("unknown filter type"), "{err}");
    }

    #[test]
    fn operator_less_predicates_are_rejected() {
        for yaml in [
            "headers: [{name: x}]",
            "json: [{pointer: /a}]",
            "path_regex: '('",
            "method: 'bad method'",
        ] {
            let cfg: MatchConfig = serde_yaml_ng::from_str(yaml).unwrap();
            let result = with_test_ctx(|ctx| Matcher::compile(&cfg, ctx, &Registry::new()));
            assert!(result.is_err(), "{yaml}");
        }
    }
}
