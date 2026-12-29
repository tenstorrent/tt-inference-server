// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Which HTTP headers travel where.
//!
//! The portal is an extra hop that is invisible to the client, so it forwards
//! what a transparent proxy would and nothing more: hop-by-hop headers belong
//! to one connection and are dropped, `host` and `content-length` are
//! recomputed for the next connection, and the portal's own `x-portal-*`
//! channel is never taken from a client (it could forge the markers).

use http::{HeaderMap, HeaderName, HeaderValue};

/// Prefix of the headers the portal adds to responses. Inbound ones are
/// dropped.
pub const INTERNAL_PREFIX: &str = "x-portal-";

/// RFC 9110 §7.6.1 hop-by-hop headers (+ the non-standard `proxy-connection`).
pub fn is_hop_by_hop(name: &str) -> bool {
    matches!(
        name,
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "proxy-connection"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
    )
}

/// Headers a `Connection:` header names are hop-by-hop too.
fn named_by_connection(headers: &HeaderMap) -> Vec<HeaderName> {
    headers
        .get_all(http::header::CONNECTION)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|s| s.split(','))
        .filter_map(|t| HeaderName::try_from(t.trim()).ok())
        .collect()
}

/// The headers of an inbound request that go into the envelope, in order, with
/// repeated headers repeated.
pub fn request_for_envelope(
    headers: &HeaderMap,
    extra_drop: &[HeaderName],
) -> Vec<(HeaderName, HeaderValue)> {
    let named = if headers.contains_key(http::header::CONNECTION) {
        named_by_connection(headers)
    } else {
        Vec::new()
    };
    headers
        .iter()
        .filter(|(name, _)| {
            let n = name.as_str();
            !is_hop_by_hop(n)
                && n != "host"
                && n != "content-length"
                && n != "expect"
                && !n.starts_with(INTERNAL_PREFIX)
                && !named.contains(name)
                && !extra_drop.contains(name)
        })
        .map(|(n, v)| (n.clone(), v.clone()))
        .collect()
}

/// Whether a header of a response (from the inference server, or replayed
/// from a completion) may be passed on. `content-length` is recomputed from
/// the body that is actually forwarded.
pub fn response_header_allowed(name: &str) -> bool {
    !is_hop_by_hop(name) && name != "content-length" && !name.starts_with(INTERNAL_PREFIX)
}

/// A header an envelope may carry into the upstream request.
pub fn upstream_request_header_allowed(name: &str) -> bool {
    !is_hop_by_hop(name) && name != "host" && name != "content-length" && name != "expect"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.append(
                HeaderName::try_from(*k).unwrap(),
                HeaderValue::from_str(v).unwrap(),
            );
        }
        h
    }

    fn names(v: &[(HeaderName, HeaderValue)]) -> Vec<String> {
        let mut n: Vec<String> = v.iter().map(|(k, _)| k.as_str().to_string()).collect();
        n.sort();
        n
    }

    #[test]
    fn envelope_keeps_end_to_end_headers_only() {
        let h = map(&[
            ("connection", "keep-alive, x-hop"),
            ("x-hop", "1"),
            ("keep-alive", "timeout=5"),
            ("transfer-encoding", "chunked"),
            ("host", "portal:8090"),
            ("content-length", "12"),
            ("expect", "100-continue"),
            ("x-portal-id", "forged"),
            ("authorization", "Bearer abc"),
            ("content-type", "application/json"),
            ("x-forwarded-for", "10.0.0.1"),
        ]);
        let out = request_for_envelope(&h, &[]);
        assert_eq!(
            names(&out),
            ["authorization", "content-type", "x-forwarded-for"]
        );
    }

    #[test]
    fn repeated_headers_stay_repeated_and_ordered() {
        let h = map(&[("x-tag", "a"), ("x-tag", "b"), ("x-tag", "c")]);
        let out = request_for_envelope(&h, &[]);
        let values: Vec<_> = out.iter().map(|(_, v)| v.to_str().unwrap()).collect();
        assert_eq!(values, ["a", "b", "c"]);
    }

    #[test]
    fn configured_headers_are_kept_out() {
        let h = map(&[("authorization", "Bearer abc"), ("x-keep", "1")]);
        let out = request_for_envelope(&h, &[HeaderName::from_static("authorization")]);
        assert_eq!(names(&out), ["x-keep"]);
    }

    #[test]
    fn response_filter_drops_framing_and_internal_headers() {
        for allowed in [
            "content-type",
            "etag",
            "retry-after",
            "set-cookie",
            "x-generation-time",
        ] {
            assert!(response_header_allowed(allowed), "{allowed}");
        }
        for dropped in [
            "connection",
            "transfer-encoding",
            "content-length",
            "x-portal-id",
        ] {
            assert!(!response_header_allowed(dropped), "{dropped}");
        }
    }

    #[test]
    fn upstream_filter_keeps_credentials_and_drops_framing() {
        assert!(upstream_request_header_allowed("authorization"));
        assert!(upstream_request_header_allowed("x-request-id"));
        for dropped in ["host", "content-length", "connection", "expect", "te"] {
            assert!(!upstream_request_header_allowed(dropped), "{dropped}");
        }
    }
}
