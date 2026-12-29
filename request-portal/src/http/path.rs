// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Path normalization.
//!
//! A route is picked on the path the sender sees, but the inference server
//! serves the path the processor sends it, possibly much later and from
//! another machine. If those could differ (`//v1/images/generations`,
//! `/v1/images/../admin`, `/v1/images/%67enerations`), a request could be
//! queued on the wrong topic or reach an endpoint no route covers. The sender
//! therefore normalizes once, routes on the result and puts the result in the
//! envelope, so every later hop agrees. Ambiguous encodings (an encoded slash
//! or backslash, NUL) are rejected outright.

use std::borrow::Cow;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PathError {
    #[error("path must start with '/'")]
    NotAbsolute,
    #[error("path contains an encoded or literal backslash or slash escape")]
    AmbiguousSeparator,
    #[error("path contains a NUL byte")]
    Nul,
    #[error("path contains an invalid percent-escape")]
    BadEscape,
}

fn is_unreserved(c: u8) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, b'-' | b'.' | b'_' | b'~')
}

fn hex(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

/// Already canonical? One pass, no allocation: the overwhelmingly common case.
fn is_clean(b: &[u8]) -> bool {
    let mut seg_start = 1;
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'%' | b'\\' | 0 => return false,
            b'/' if i > 0 => {
                let seg = &b[seg_start..i];
                if seg.is_empty() || seg == b"." || seg == b".." {
                    return false;
                }
                seg_start = i + 1;
            }
            _ => {}
        }
    }
    let last = &b[seg_start.min(b.len())..];
    last != b"." && last != b".."
}

pub fn normalize(path: &str) -> Result<Cow<'_, str>, PathError> {
    let b = path.as_bytes();
    if b.first() != Some(&b'/') {
        return Err(PathError::NotAbsolute);
    }
    if is_clean(b) {
        return Ok(Cow::Borrowed(path));
    }

    let mut decoded: Vec<u8> = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            0 => return Err(PathError::Nul),
            b'\\' => return Err(PathError::AmbiguousSeparator),
            b'%' => {
                let (Some(h), Some(l)) = (
                    b.get(i + 1).copied().and_then(hex),
                    b.get(i + 2).copied().and_then(hex),
                ) else {
                    return Err(PathError::BadEscape);
                };
                let v = h << 4 | l;
                match v {
                    0 => return Err(PathError::Nul),
                    b'/' | b'\\' => return Err(PathError::AmbiguousSeparator),
                    v if is_unreserved(v) => decoded.push(v),
                    v => {
                        decoded.push(b'%');
                        decoded.push(b"0123456789ABCDEF"[(v >> 4) as usize]);
                        decoded.push(b"0123456789ABCDEF"[(v & 15) as usize]);
                    }
                }
                i += 3;
            }
            c => {
                decoded.push(c);
                i += 1;
            }
        }
    }
    // Only ASCII bytes were replaced, so UTF-8 validity is preserved.
    let decoded = String::from_utf8(decoded).map_err(|_| PathError::BadEscape)?;

    let mut kept: Vec<&str> = Vec::new();
    let mut last = "";
    for seg in decoded.split('/') {
        last = seg;
        match seg {
            "" | "." => {}
            ".." => {
                kept.pop();
            }
            s => kept.push(s),
        }
    }
    let mut out = String::with_capacity(decoded.len());
    out.push('/');
    out.push_str(&kept.join("/"));
    if matches!(last, "" | "." | "..") && !kept.is_empty() {
        out.push('/');
    }
    Ok(Cow::Owned(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(p: &str) -> Result<String, PathError> {
        normalize(p).map(Cow::into_owned)
    }

    #[test]
    fn clean_paths_are_borrowed_untouched() {
        for p in [
            "/",
            "/v1/images/generations",
            "/a/b/",
            "/v1/videos/generations/abc-123.mp4",
            "/é/ü",
        ] {
            assert!(matches!(normalize(p), Ok(Cow::Borrowed(_))), "{p}");
        }
    }

    #[test]
    fn merges_slashes_and_resolves_dot_segments() {
        assert_eq!(n("//v1///images").unwrap(), "/v1/images");
        assert_eq!(
            n("/v1/./images/./generations").unwrap(),
            "/v1/images/generations"
        );
        assert_eq!(n("/v1/admin/../images").unwrap(), "/v1/images");
        assert_eq!(n("/../../etc").unwrap(), "/etc");
        assert_eq!(n("/a/b/..").unwrap(), "/a/");
        assert_eq!(n("/a/b/.").unwrap(), "/a/b/");
        assert_eq!(n("/a/b/").unwrap(), "/a/b/");
        assert_eq!(n("/..").unwrap(), "/");
    }

    #[test]
    fn decodes_unreserved_escapes_only() {
        assert_eq!(
            n("/v1/images/%67enerations").unwrap(),
            "/v1/images/generations"
        );
        assert_eq!(n("/v1/%2e%2e/%2E/x").unwrap(), "/x");
        assert_eq!(n("/a%20b").unwrap(), "/a%20b");
        assert_eq!(n("/a%e2%82%ac").unwrap(), "/a%E2%82%AC");
    }

    #[test]
    fn rejects_ambiguous_separators_and_bad_escapes() {
        assert_eq!(n("/a%2Fb"), Err(PathError::AmbiguousSeparator));
        assert_eq!(n("/a%2fb"), Err(PathError::AmbiguousSeparator));
        assert_eq!(n("/a%5Cb"), Err(PathError::AmbiguousSeparator));
        assert_eq!(n("/a\\b"), Err(PathError::AmbiguousSeparator));
        assert_eq!(n("/a%00b"), Err(PathError::Nul));
        assert_eq!(n("/a\0b"), Err(PathError::Nul));
        assert_eq!(n("/a%zz"), Err(PathError::BadEscape));
        assert_eq!(n("/a%4"), Err(PathError::BadEscape));
        assert_eq!(n("no-slash"), Err(PathError::NotAbsolute));
    }

    #[test]
    fn normalization_is_idempotent() {
        for p in ["//a/./b/../c//", "/%41/%2e/x", "/a%20b//c"] {
            let once = n(p).unwrap();
            assert_eq!(n(&once).unwrap(), once, "{p}");
        }
    }
}
