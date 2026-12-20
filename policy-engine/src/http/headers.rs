// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Header hygiene for a forwarding proxy.

use std::net::IpAddr;
use std::sync::Arc;

use http::header::{CONNECTION, HOST};
use http::{HeaderMap, HeaderName, HeaderValue};

/// RFC 9110 §7.6.1 hop-by-hop headers (+ the non-standard `proxy-connection`).
const HOP_BY_HOP: [&str; 9] = [
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
];

/// Remove the fixed hop-by-hop headers only. Use this *after* stages have run:
/// honouring a client's `Connection: x-safe-mode` at that point would let it
/// delete a header a stage just set.
pub fn strip_fixed_hop_by_hop(headers: &mut HeaderMap) {
    for name in HOP_BY_HOP {
        headers.remove(name);
    }
}

/// Remove hop-by-hop headers, including any the `Connection` header names.
/// Applied once to inbound requests *before* any stage runs, and to upstream
/// responses before response stages run.
pub fn strip_hop_by_hop(headers: &mut HeaderMap) {
    if headers.contains_key(CONNECTION) {
        let named: Vec<HeaderName> = headers
            .get_all(CONNECTION)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .flat_map(|s| s.split(','))
            .filter_map(|t| HeaderName::try_from(t.trim()).ok())
            .collect();
        for name in named {
            headers.remove(name);
        }
    }
    for name in HOP_BY_HOP {
        headers.remove(name);
    }
}

/// Drop `x-policy-*` headers a client sent. Those are the engine's own
/// channel to upstreams and clients; honouring inbound ones would let a client
/// forge "already enhanced" or "already approved" markers.
pub fn strip_internal_inbound(headers: &mut HeaderMap) {
    let forged: Vec<HeaderName> = headers
        .keys()
        .filter(|k| k.as_str().starts_with("x-policy-"))
        .cloned()
        .collect();
    for name in forged {
        headers.remove(name);
    }
}

fn valid_request_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
}

/// The client's `x-request-id` if it is sane, otherwise a fresh 128-bit hex id.
pub fn request_id(headers: &HeaderMap) -> Arc<str> {
    if let Some(v) = headers.get("x-request-id").and_then(|v| v.to_str().ok())
        && valid_request_id(v)
    {
        return v.into();
    }
    format!("{:032x}", fastrand::u128(..)).into()
}

/// `X-Forwarded-*` for the upstream. Untrusted clients cannot choose these.
pub fn set_forwarded(headers: &mut HeaderMap, peer: IpAddr, trust_client: bool) {
    let original_host = headers.get(HOST).cloned();
    let peer_str = peer.to_string();

    let xff = match (
        trust_client,
        headers.get("x-forwarded-for").and_then(|v| v.to_str().ok()),
    ) {
        (true, Some(existing)) => format!("{existing}, {peer_str}"),
        _ => peer_str,
    };
    if let Ok(v) = HeaderValue::try_from(xff) {
        headers.insert("x-forwarded-for", v);
    }

    if !(trust_client && headers.contains_key("x-forwarded-proto")) {
        headers.insert("x-forwarded-proto", HeaderValue::from_static("http"));
    }
    if !(trust_client && headers.contains_key("x-forwarded-host"))
        && let Some(host) = original_host
    {
        headers.insert("x-forwarded-host", host);
    }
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

    #[test]
    fn strips_standard_and_connection_named_hop_by_hop() {
        let mut h = map(&[
            ("connection", "keep-alive, x-secret-hop"),
            ("x-secret-hop", "1"),
            ("keep-alive", "timeout=5"),
            ("transfer-encoding", "chunked"),
            ("upgrade", "websocket"),
            ("te", "trailers"),
            ("authorization", "Bearer abc"),
            ("content-type", "application/json"),
        ]);
        strip_hop_by_hop(&mut h);
        let mut left: Vec<_> = h.keys().map(|k| k.as_str().to_string()).collect();
        left.sort();
        assert_eq!(left, ["authorization", "content-type"]);
    }

    #[test]
    fn fixed_stripping_leaves_connection_named_headers_alone() {
        let mut h = map(&[
            ("connection", "x-safe-mode"),
            ("x-safe-mode", "strict"),
            ("keep-alive", "5"),
        ]);
        strip_fixed_hop_by_hop(&mut h);
        assert!(
            h.contains_key("x-safe-mode"),
            "a header a stage set must survive"
        );
        assert!(!h.contains_key("connection") && !h.contains_key("keep-alive"));
    }

    #[test]
    fn inbound_policy_headers_are_dropped() {
        let mut h = map(&[
            ("x-policy-prompt-enhanced", "1"),
            ("x-policy-anything", "y"),
            ("x-other", "z"),
        ]);
        strip_internal_inbound(&mut h);
        assert_eq!(h.len(), 1);
        assert!(h.contains_key("x-other"));
    }

    #[test]
    fn request_ids_are_validated_or_generated() {
        let ok = map(&[("x-request-id", "abc-123_X.y:z")]);
        assert_eq!(&*request_id(&ok), "abc-123_X.y:z");
        for bad in ["has space", "new\u{7f}line", &"x".repeat(129), ""] {
            let mut h = HeaderMap::new();
            if let Ok(v) = HeaderValue::from_str(bad) {
                h.insert("x-request-id", v);
            }
            let id = request_id(&h);
            assert_eq!(id.len(), 32, "{bad:?} must be replaced");
            assert!(id.bytes().all(|b| b.is_ascii_hexdigit()));
        }
        assert_ne!(request_id(&HeaderMap::new()), request_id(&HeaderMap::new()));
    }

    #[test]
    fn forwarded_headers_cannot_be_spoofed_unless_trusted() {
        let peer: IpAddr = "10.0.0.7".parse().unwrap();
        let mut h = map(&[
            ("x-forwarded-for", "1.2.3.4"),
            ("host", "api.example.com"),
            ("x-forwarded-proto", "https"),
        ]);
        set_forwarded(&mut h, peer, false);
        assert_eq!(h["x-forwarded-for"], "10.0.0.7");
        assert_eq!(h["x-forwarded-proto"], "http");
        assert_eq!(h["x-forwarded-host"], "api.example.com");

        let mut h = map(&[
            ("x-forwarded-for", "1.2.3.4"),
            ("x-forwarded-proto", "https"),
            ("host", "internal"),
        ]);
        set_forwarded(&mut h, peer, true);
        assert_eq!(h["x-forwarded-for"], "1.2.3.4, 10.0.0.7");
        assert_eq!(h["x-forwarded-proto"], "https");
    }
}
