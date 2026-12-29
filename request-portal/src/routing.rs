// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The route table: which topic an API call goes to.
//!
//! Routes are evaluated in file order and the first one whose `match` accepts
//! the request wins, so a specific route (a priority header, a sub-path) goes
//! above the general one. A request no route accepts is answered with 404;
//! there is deliberately no implicit default topic.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, bail};
use http::{HeaderMap, HeaderName, Method};
use regex::Regex;

use crate::config::loader::ENVELOPE_HEADROOM;
use crate::config::model::{HeaderMatch, MatchConfig, RouteConfig, TopicConfig};

#[derive(Debug)]
pub struct Route {
    /// Position in the table; stable, so per-route metrics can be a `Vec`.
    pub index: usize,
    pub name: Arc<str>,
    pub topic: Arc<str>,
    pub timeout: Option<Duration>,
    /// The largest request body this route can carry: what its topic accepts
    /// per message, less room for the envelope's headers.
    pub body_limit: usize,
    matcher: Matcher,
}

#[derive(Debug)]
pub struct RouteTable {
    routes: Vec<Route>,
}

impl RouteTable {
    /// Compile every route, reporting all problems at once.
    pub fn build(
        configs: &[RouteConfig],
        topics: &BTreeMap<String, TopicConfig>,
    ) -> Result<Self, Vec<String>> {
        let mut problems = Vec::new();
        let mut routes = Vec::with_capacity(configs.len());
        let mut seen = std::collections::HashSet::new();
        for (index, cfg) in configs.iter().enumerate() {
            let name: Arc<str> = cfg
                .name
                .clone()
                .unwrap_or_else(|| format!("route-{index}"))
                .into();
            let label = format!("routes[{index}] ({name})");
            if !seen.insert(name.clone()) {
                problems.push(format!("{label}: duplicate route name"));
            }
            if !topics.contains_key(&cfg.topic) {
                problems.push(format!(
                    "{label}: topic {:?} is not listed under `topics` ({})",
                    cfg.topic,
                    list(topics.keys())
                ));
            }
            if cfg.timeout.is_some_and(|t| t.0.is_zero()) {
                problems.push(format!("{label}: timeout must be greater than zero"));
            }
            match Matcher::compile(&cfg.matcher) {
                Ok(matcher) => routes.push(Route {
                    index,
                    name,
                    topic: cfg.topic.as_str().into(),
                    timeout: cfg.timeout.map(|t| t.0),
                    body_limit: topics
                        .get(&cfg.topic)
                        .map(|t| {
                            t.max_message_bytes
                                .as_usize()
                                .saturating_sub(ENVELOPE_HEADROOM as usize)
                        })
                        .unwrap_or(0),
                    matcher,
                }),
                Err(e) => problems.push(format!("{label}: {e:#}")),
            }
        }
        if problems.is_empty() {
            Ok(Self { routes })
        } else {
            Err(problems)
        }
    }

    pub fn routes(&self) -> &[Route] {
        &self.routes
    }

    /// The first route that accepts the request. `path` must already be
    /// normalized.
    pub fn find(&self, method: &Method, path: &str, headers: &HeaderMap) -> Option<&Route> {
        self.routes
            .iter()
            .find(|r| r.matcher.matches(method, path, headers))
    }

    /// Every route with its verdict, for `explain`.
    pub fn explain<'a>(
        &'a self,
        method: &Method,
        path: &str,
        headers: &HeaderMap,
    ) -> Vec<(&'a Route, bool)> {
        self.routes
            .iter()
            .map(|r| (r, r.matcher.matches(method, path, headers)))
            .collect()
    }
}

fn list<'a>(names: impl Iterator<Item = &'a String>) -> String {
    let names: Vec<_> = names.map(String::as_str).collect();
    if names.is_empty() {
        "no topics are defined".into()
    } else {
        format!("defined: {}", names.join(", "))
    }
}

#[derive(Debug)]
struct Matcher {
    methods: Option<Vec<Method>>,
    paths: Vec<PathPattern>,
    path_regex: Option<Regex>,
    headers: Vec<HeaderPred>,
}

impl Matcher {
    fn compile(cfg: &MatchConfig) -> anyhow::Result<Self> {
        let methods = cfg
            .method
            .as_ref()
            .map(|m| {
                m.iter()
                    .map(|s| {
                        Method::from_bytes(s.to_ascii_uppercase().as_bytes())
                            .with_context(|| format!("invalid method {s:?}"))
                    })
                    .collect::<anyhow::Result<Vec<_>>>()
            })
            .transpose()?;
        let paths = cfg
            .path
            .as_ref()
            .map(|p| {
                p.iter()
                    .map(|s| PathPattern::parse(s))
                    .collect::<anyhow::Result<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default();
        Ok(Self {
            methods,
            paths,
            path_regex: cfg
                .path_regex
                .as_deref()
                .map(Regex::new)
                .transpose()
                .context("invalid path_regex")?,
            headers: cfg
                .headers
                .iter()
                .map(HeaderPred::compile)
                .collect::<anyhow::Result<_>>()?,
        })
    }

    fn matches(&self, method: &Method, path: &str, headers: &HeaderMap) -> bool {
        if let Some(methods) = &self.methods
            && !methods.contains(method)
        {
            return false;
        }
        if !self.paths.is_empty() && !self.paths.iter().any(|p| p.matches(path)) {
            return false;
        }
        if let Some(re) = &self.path_regex
            && !re.is_match(path)
        {
            return false;
        }
        self.headers.iter().all(|h| h.eval(headers))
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
pub(crate) struct PathPattern {
    segments: Vec<Seg>,
    rest: bool,
}

#[derive(Debug)]
enum Seg {
    Lit(String),
    Any,
}

impl PathPattern {
    pub(crate) fn parse(pattern: &str) -> anyhow::Result<Self> {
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

    pub(crate) fn matches(&self, path: &str) -> bool {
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

#[derive(Debug)]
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

    fn eval(&self, headers: &HeaderMap) -> bool {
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

#[cfg(test)]
mod tests {
    use http::HeaderValue;

    use super::*;

    fn topics(names: &[&str]) -> BTreeMap<String, TopicConfig> {
        names
            .iter()
            .map(|n| (n.to_string(), TopicConfig::default()))
            .collect()
    }

    fn table(yaml: &str) -> Result<RouteTable, Vec<String>> {
        let routes: Vec<RouteConfig> = serde_yaml_ng::from_str(yaml).unwrap();
        RouteTable::build(&routes, &topics(&["image", "image-priority", "video"]))
    }

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.append(
                HeaderName::try_from(*k).unwrap(),
                HeaderValue::from_str(v).unwrap(),
            );
        }
        h
    }

    fn topic_of(t: &RouteTable, method: &str, path: &str, h: &HeaderMap) -> Option<String> {
        t.find(&Method::from_bytes(method.as_bytes()).unwrap(), path, h)
            .map(|r| r.topic.to_string())
    }

    #[test]
    fn first_matching_route_wins_so_specific_goes_first() {
        let t = table(
            "- match: { method: POST, path: /v1/images/**, headers: [{name: x-priority, equals: high}] }\n  topic: image-priority\n\
             - match: { method: POST, path: [/v1/images/**, /image/**] }\n  topic: image\n\
             - match: { path: /v1/videos/** }\n  topic: video",
        )
        .unwrap();
        let none = HeaderMap::new();
        let high = headers(&[("x-priority", "high")]);
        assert_eq!(
            topic_of(&t, "POST", "/v1/images/generations", &high).as_deref(),
            Some("image-priority")
        );
        assert_eq!(
            topic_of(&t, "POST", "/v1/images/generations", &none).as_deref(),
            Some("image")
        );
        assert_eq!(
            topic_of(&t, "POST", "/image/generations", &high).as_deref(),
            Some("image")
        );
        assert_eq!(
            topic_of(&t, "GET", "/v1/videos/generations/abc", &none).as_deref(),
            Some("video")
        );
        assert_eq!(topic_of(&t, "GET", "/v1/images/generations", &none), None);
        assert_eq!(topic_of(&t, "POST", "/v1/models", &none), None);
    }

    #[test]
    fn path_globs() {
        let t =
            table("- match: { path: ['/a/{id}/c', /exact, '/rest/**'] }\n  topic: image").unwrap();
        let h = HeaderMap::new();
        let hit = |p| topic_of(&t, "GET", p, &h).is_some();
        assert!(hit("/a/1/c") && hit("/a/zz/c/"));
        assert!(!hit("/a/1/c/d") && !hit("/a/c"));
        assert!(hit("/exact") && hit("/exact/") && !hit("/exact/more"));
        assert!(hit("/rest") && hit("/rest/") && hit("/rest/a/b/c"));
    }

    #[test]
    fn methods_are_case_insensitive_in_config_and_exact_on_requests() {
        let t = table("- match: { method: [post, put] }\n  topic: image").unwrap();
        let h = HeaderMap::new();
        assert!(topic_of(&t, "POST", "/x", &h).is_some());
        assert!(topic_of(&t, "PUT", "/x", &h).is_some());
        assert!(topic_of(&t, "GET", "/x", &h).is_none());
    }

    #[test]
    fn a_route_without_conditions_catches_everything() {
        let t = table("- topic: video").unwrap();
        assert!(topic_of(&t, "DELETE", "/anything", &HeaderMap::new()).is_some());
    }

    #[test]
    fn header_predicates() {
        let t = table(
            "- match: { headers: [{name: x-tenant, regex: '^acme-'}, {name: x-debug, present: false}] }\n  topic: image",
        )
        .unwrap();
        assert!(topic_of(&t, "GET", "/", &headers(&[("x-tenant", "acme-1")])).is_some());
        assert!(topic_of(&t, "GET", "/", &headers(&[("x-tenant", "other")])).is_none());
        assert!(
            topic_of(
                &t,
                "GET",
                "/",
                &headers(&[("x-tenant", "acme-1"), ("x-debug", "1")])
            )
            .is_none()
        );
    }

    #[test]
    fn every_problem_is_reported_at_once() {
        let problems = table(
            "- name: a\n  topic: nope\n\
             - name: a\n  match: { path: 'no-slash' }\n  topic: image\n\
             - match: { headers: [{name: x}] }\n  topic: image\n\
             - match: { path: '/a/**/b' }\n  topic: image\n\
             - match: { path_regex: '(' }\n  topic: image\n\
             - match: { method: 'BAD METHOD' }\n  topic: image",
        )
        .unwrap_err();
        let text = problems.join("\n");
        for needle in [
            "topic \"nope\" is not listed",
            "duplicate route name",
            "must start with '/'",
            "needs one of equals",
            "`**` is only allowed as the last segment",
            "invalid path_regex",
            "invalid method",
        ] {
            assert!(text.contains(needle), "missing {needle:?} in:\n{text}");
        }
    }

    #[test]
    fn a_routes_body_limit_comes_from_its_topic() {
        let mut topics = topics(&["image", "video"]);
        topics.get_mut("video").unwrap().max_message_bytes = crate::config::units::Size::mib(48);
        let routes: Vec<RouteConfig> = serde_yaml_ng::from_str(
            "- name: images\n  match: { path: /i }\n  topic: image\n- name: videos\n  match: { path: /v }\n  topic: video",
        )
        .unwrap();
        let t = RouteTable::build(&routes, &topics).unwrap();
        let limit = |name: &str| {
            t.routes()
                .iter()
                .find(|r| &*r.name == name)
                .unwrap()
                .body_limit
        };
        assert_eq!(
            limit("images"),
            32 * 1024 * 1024 - ENVELOPE_HEADROOM as usize
        );
        assert_eq!(
            limit("videos"),
            48 * 1024 * 1024 - ENVELOPE_HEADROOM as usize,
            "a bigger topic carries bigger bodies"
        );
    }

    #[test]
    fn explain_reports_every_route() {
        let t = table(
            "- name: images\n  match: { path: /v1/images/** }\n  topic: image\n\
             - name: videos\n  match: { path: /v1/videos/** }\n  topic: video",
        )
        .unwrap();
        let verdicts: Vec<_> = t
            .explain(&Method::POST, "/v1/images/generations", &HeaderMap::new())
            .into_iter()
            .map(|(r, hit)| (r.name.to_string(), hit))
            .collect();
        assert_eq!(
            verdicts,
            [("images".to_string(), true), ("videos".to_string(), false)]
        );
    }
}
