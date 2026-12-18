// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! `request_headers` / `response_headers`: set, add or remove headers.
//! Typical uses: stripping client-supplied internal headers on the way in,
//! stamping a deployment header on the way out.

use std::collections::BTreeMap;

use anyhow::Context;
use async_trait::async_trait;
use http::{HeaderMap, HeaderName, HeaderValue};
use serde::Deserialize;
use serde_json::Value;

use crate::plugin::{
    Action, BuildCtx, Phases, RequestCtx, ResponseCtx, Stage, StageError, parse_with,
};

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct HeaderOps {
    /// Replace the header (all existing values).
    set: BTreeMap<String, String>,
    /// Append another value.
    add: BTreeMap<String, String>,
    remove: Vec<String>,
}

struct Compiled {
    remove: Vec<HeaderName>,
    set: Vec<(HeaderName, HeaderValue)>,
    add: Vec<(HeaderName, HeaderValue)>,
}

impl Compiled {
    fn build(ops: HeaderOps) -> anyhow::Result<Self> {
        let pair = |(k, v): (&String, &String)| -> anyhow::Result<(HeaderName, HeaderValue)> {
            Ok((
                HeaderName::try_from(k.as_str())
                    .with_context(|| format!("invalid header name {k:?}"))?,
                HeaderValue::try_from(v.as_str())
                    .with_context(|| format!("invalid value for header {k:?}"))?,
            ))
        };
        Ok(Self {
            remove: ops
                .remove
                .iter()
                .map(|k| {
                    HeaderName::try_from(k.as_str())
                        .with_context(|| format!("invalid header name {k:?}"))
                })
                .collect::<anyhow::Result<_>>()?,
            set: ops.set.iter().map(pair).collect::<anyhow::Result<_>>()?,
            add: ops.add.iter().map(pair).collect::<anyhow::Result<_>>()?,
        })
    }

    fn apply(&self, headers: &mut HeaderMap) {
        for name in &self.remove {
            headers.remove(name);
        }
        for (name, value) in &self.set {
            headers.insert(name.clone(), value.clone());
        }
        for (name, value) in &self.add {
            headers.append(name.clone(), value.clone());
        }
    }
}

pub struct RequestHeaders(Compiled);

impl RequestHeaders {
    pub fn build(_ctx: &BuildCtx<'_>, with: &Value) -> anyhow::Result<Self> {
        Ok(Self(Compiled::build(parse_with(with)?)?))
    }
}

#[async_trait]
impl Stage for RequestHeaders {
    fn phases(&self) -> Phases {
        Phases::REQUEST
    }

    async fn on_request(&self, req: &mut RequestCtx) -> Result<Action, StageError> {
        self.0.apply(&mut req.headers);
        Ok(Action::Continue)
    }
}

pub struct ResponseHeaders(Compiled);

impl ResponseHeaders {
    pub fn build(_ctx: &BuildCtx<'_>, with: &Value) -> anyhow::Result<Self> {
        Ok(Self(Compiled::build(parse_with(with)?)?))
    }
}

#[async_trait]
impl Stage for ResponseHeaders {
    fn phases(&self) -> Phases {
        Phases::RESPONSE
    }

    async fn on_response(&self, resp: &mut ResponseCtx) -> Result<(), StageError> {
        self.0.apply(&mut resp.headers);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remove_then_set_then_add() {
        let ops: HeaderOps = serde_json::from_value(serde_json::json!({
            "remove": ["x-internal"],
            "set": {"x-env": "prod"},
            "add": {"x-tag": "b"},
        }))
        .unwrap();
        let c = Compiled::build(ops).unwrap();
        let mut h = HeaderMap::new();
        h.insert("x-internal", "secret".parse().unwrap());
        h.insert("x-env", "dev".parse().unwrap());
        h.append("x-tag", "a".parse().unwrap());
        c.apply(&mut h);
        assert!(!h.contains_key("x-internal"));
        assert_eq!(h["x-env"], "prod");
        let tags: Vec<_> = h
            .get_all("x-tag")
            .iter()
            .map(|v| v.to_str().unwrap())
            .collect();
        assert_eq!(tags, ["a", "b"]);
    }

    #[test]
    fn invalid_names_and_values_fail_at_build_time() {
        for v in [
            serde_json::json!({"set": {"bad name": "x"}}),
            serde_json::json!({"set": {"x": "line\nbreak"}}),
            serde_json::json!({"remove": ["bad name"]}),
            serde_json::json!({"typo": {}}),
        ] {
            let parsed: Result<HeaderOps, _> = serde_json::from_value(v);
            assert!(
                parsed
                    .map_err(anyhow::Error::from)
                    .and_then(Compiled::build)
                    .is_err()
            );
        }
    }
}
