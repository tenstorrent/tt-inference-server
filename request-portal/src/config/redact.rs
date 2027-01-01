// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! A copy of the configuration that is safe to print.
//!
//! The effective configuration has every `${ENV}` expanded, so it can hold a
//! credential that the file itself never contained, and what `check` prints
//! ends up in terminals, CI logs and tickets. Whatever may be a secret is
//! replaced by [`REDACTED`] before anything is printed; the host names, paths
//! and numbers that are what people check for are left alone.

use super::model::{Config, HeaderMatch};

pub const REDACTED: &str = "<redacted>";

/// Request headers a route may match on that can carry a credential.
const SECRET_HEADER: [&str; 7] = [
    "auth",
    "cookie",
    "key",
    "token",
    "secret",
    "pass",
    "credential",
];

/// `config` with its secrets replaced:
///
/// - the values of `upstreams.<n>.headers`, which exist to carry the
///   processor's own credentials;
/// - any user and password in an upstream's URL, and its query string;
/// - what a route's header match compares a credential-like header to.
pub fn redacted(config: &Config) -> Config {
    let mut config = config.clone();
    for upstream in config.upstreams.values_mut() {
        upstream.url = redact_url(&upstream.url);
        for url in &mut upstream.additional_urls {
            *url = redact_url(url);
        }
        for value in upstream.headers.values_mut() {
            *value = REDACTED.into();
        }
    }
    for route in &mut config.routes {
        route
            .matcher
            .headers
            .iter_mut()
            .filter(|h| contains_any(&h.name, &SECRET_HEADER))
            .for_each(redact_header_match);
    }
    config
}

fn contains_any(name: &str, parts: &[&str]) -> bool {
    let name = name.to_ascii_lowercase();
    parts.iter().any(|p| name.contains(p))
}

fn redact_header_match(h: &mut HeaderMatch) {
    for value in [&mut h.equals, &mut h.prefix, &mut h.contains, &mut h.regex] {
        if value.is_some() {
            *value = Some(REDACTED.into());
        }
    }
}

/// `scheme://user:password@host:port/path?query#fragment` without the user
/// and password, the query or the fragment.
fn redact_url(url: &str) -> String {
    let (scheme, rest) = match url.find("://") {
        Some(i) => url.split_at(i + 3),
        None => ("", url),
    };
    let (authority, tail) = rest.split_at(rest.find(['/', '?', '#']).unwrap_or(rest.len()));
    let mut out = String::from(scheme);
    match authority.rsplit_once('@') {
        Some((_userinfo, host)) => out.push_str(&format!("{REDACTED}@{host}")),
        None => out.push_str(authority),
    }
    match tail.find(['?', '#']) {
        Some(i) => out.push_str(&format!("{}{}{REDACTED}", &tail[..i], &tail[i..=i])),
        None => out.push_str(tail),
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::loader::{Mode, parse_with_env};
    use std::path::Path;

    fn config(headers: &str, url: &str, routes: &str) -> Config {
        let yaml = format!(
            "version: 1
rabbitmq: {{ url_env: URL, exchange: test }}
topics: {{ image: {{ upstream: media }} }}
routes: {routes}
upstreams:
  media:
    url: '{url}'
    headers: {headers}
"
        );
        let env = |name: &str| (name == "MEDIA_API_KEY").then(|| "sk-live-1234".to_string());
        parse_with_env(&yaml, Path::new("t.yml"), Mode::Both, &env).unwrap()
    }

    fn printed(config: &Config) -> String {
        serde_yaml_ng::to_string(&redacted(config)).unwrap()
    }

    #[test]
    fn an_expanded_credential_in_an_upstream_header_is_not_printed() {
        let c = config(
            "{ authorization: 'Bearer ${MEDIA_API_KEY}', x-trace: trace-value-7 }",
            "http://media:8000",
            "[ { topic: image } ]",
        );
        // What the unredacted config holds, so the test is about the redaction.
        assert!(
            serde_yaml_ng::to_string(&c)
                .unwrap()
                .contains("sk-live-1234")
        );

        let out = printed(&c);
        assert!(!out.contains("sk-live-1234"), "{out}");
        assert!(
            !out.contains("trace-value-7"),
            "no header value is shown: {out}"
        );
        assert!(out.contains("authorization"), "but the names are: {out}");
        assert!(out.contains("x-trace"), "{out}");
    }

    #[test]
    fn a_url_keeps_its_host_and_path_but_loses_its_user_password_and_query() {
        for (url, shown) in [
            ("http://media:8000", "http://media:8000"),
            ("http://media:8000/base/", "http://media:8000/base/"),
            (
                "https://alice:s3cret@media.example:8443/base",
                "https://<redacted>@media.example:8443/base",
            ),
            (
                "http://media:8000/base?api_key=s3cret",
                "http://media:8000/base?<redacted>",
            ),
            (
                "http://tok@media:8000/x#frag-s3cret",
                "http://<redacted>@media:8000/x#<redacted>",
            ),
        ] {
            assert_eq!(redact_url(url), shown, "{url}");
        }
    }

    #[test]
    fn a_route_matching_on_a_credential_header_does_not_print_it_but_others_are_shown() {
        let c = config(
            "{}",
            "http://media:8000",
            "[ { match: { headers: [{ name: authorization, equals: 'Bearer premium-9' }, \
             { name: X-Api-Key, prefix: pk_live }, { name: x-priority, equals: high }] }, \
             topic: image } ]",
        );
        let out = printed(&c);
        assert!(
            !out.contains("premium-9") && !out.contains("pk_live"),
            "{out}"
        );
        assert!(out.contains("equals: high"), "{out}");
        assert!(
            out.contains("name: authorization") && out.contains("name: X-Api-Key"),
            "{out}"
        );
    }
}
