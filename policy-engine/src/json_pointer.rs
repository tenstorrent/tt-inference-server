// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Locate and rewrite one value inside a JSON document without building a DOM.
//!
//! Video requests can carry tens of MB of base64 next to a prompt of a few
//! hundred bytes. Parsing that into a tree to change the prompt would cost
//! ~2x the body in memory and tens of milliseconds of CPU per request, so the
//! engine instead *finds the byte span* of the addressed value and splices the
//! replacement in. Everything outside the span is copied verbatim.
//!
//! Security note: a policy engine and its upstream must agree on what a body
//! means. JSON parsers disagree on duplicate keys (`{"prompt":"a","prompt":"b"}`
//! is "a" to some and "b" to others), which is a classic filter bypass. Every
//! object on the pointer path is therefore checked, and a duplicate of the key
//! being followed is an error rather than a guess.

use std::borrow::Cow;
use std::fmt;
use std::ops::Range;

use bytes::{Bytes, BytesMut};
use serde::Deserialize;
use serde::de::{self, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::value::RawValue;

const DUPLICATE_PREFIX: &str = "duplicate key `";

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum JsonError {
    #[error("invalid JSON pointer {0:?}")]
    InvalidPointer(String),
    #[error("body is not valid JSON: {0}")]
    Invalid(String),
    #[error("ambiguous body: duplicate key {0:?} on the pointer path")]
    DuplicateKey(String),
}

/// A pre-parsed RFC 6901 JSON pointer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pointer {
    source: String,
    tokens: Vec<String>,
}

impl Pointer {
    pub fn parse(source: &str) -> Result<Self, JsonError> {
        if source.is_empty() {
            return Ok(Self {
                source: String::new(),
                tokens: Vec::new(),
            });
        }
        let Some(rest) = source.strip_prefix('/') else {
            return Err(JsonError::InvalidPointer(source.to_string()));
        };
        let mut tokens = Vec::new();
        for raw in rest.split('/') {
            tokens.push(
                unescape_token(raw).ok_or_else(|| JsonError::InvalidPointer(source.to_string()))?,
            );
        }
        Ok(Self {
            source: source.to_string(),
            tokens,
        })
    }

    pub fn as_str(&self) -> &str {
        &self.source
    }
}

impl fmt::Display for Pointer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.source)
    }
}

fn unescape_token(raw: &str) -> Option<String> {
    if !raw.contains('~') {
        return Some(raw.to_string());
    }
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if c == '~' {
            match chars.next()? {
                '0' => out.push('~'),
                '1' => out.push('/'),
                _ => return None,
            }
        } else {
            out.push(c);
        }
    }
    Some(out)
}

/// The raw JSON text of the addressed value and where it sits in the document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found<'a> {
    pub raw: &'a str,
    pub span: Range<usize>,
}

/// Find the value at `pointer`. `Ok(None)` means the path does not exist.
pub fn locate<'a>(doc: &'a [u8], pointer: &Pointer) -> Result<Option<Found<'a>>, JsonError> {
    let text =
        std::str::from_utf8(doc).map_err(|e| JsonError::Invalid(format!("not UTF-8: {e}")))?;
    let mut de = serde_json::Deserializer::from_str(text);
    let found = Locate {
        tokens: &pointer.tokens,
    }
    .deserialize(&mut de)
    .map_err(map_error)?;
    de.end().map_err(map_error)?;
    Ok(found.map(|raw| {
        let raw = raw.get();
        let start = raw.as_ptr() as usize - doc.as_ptr() as usize;
        Found {
            raw,
            span: start..start + raw.len(),
        }
    }))
}

fn map_error(err: serde_json::Error) -> JsonError {
    let msg = err.to_string();
    if let Some(rest) = msg.strip_prefix(DUPLICATE_PREFIX) {
        let key = rest.split('`').next().unwrap_or_default();
        return JsonError::DuplicateKey(key.to_string());
    }
    JsonError::Invalid(msg)
}

/// Outcome of looking up a string field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StringLookup {
    Missing,
    NotString,
    Found(StringField),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StringField {
    /// The decoded (unescaped) value.
    pub value: String,
    /// Byte range of the JSON string token, quotes included.
    pub span: Range<usize>,
}

pub fn locate_string(doc: &[u8], pointer: &Pointer) -> Result<StringLookup, JsonError> {
    let Some(found) = locate(doc, pointer)? else {
        return Ok(StringLookup::Missing);
    };
    if !found.raw.starts_with('"') {
        return Ok(StringLookup::NotString);
    }
    let value: String =
        serde_json::from_str(found.raw).map_err(|e| JsonError::Invalid(e.to_string()))?;
    Ok(StringLookup::Found(StringField {
        value,
        span: found.span,
    }))
}

/// Locate and decode any value; for predicates, not for large payloads.
pub fn locate_value(doc: &[u8], pointer: &Pointer) -> Result<Option<serde_json::Value>, JsonError> {
    match locate(doc, pointer)? {
        None => Ok(None),
        Some(found) => serde_json::from_str(found.raw)
            .map(Some)
            .map_err(|e| JsonError::Invalid(e.to_string())),
    }
}

/// Replace the string token at `field.span` with `new`, JSON-escaped.
pub fn splice_string(doc: &[u8], field: &StringField, new: &str) -> Bytes {
    let escaped = serde_json::to_string(new).expect("serializing a str cannot fail");
    splice(doc, field.span.clone(), escaped.as_bytes())
}

pub fn splice(doc: &[u8], span: Range<usize>, replacement: &[u8]) -> Bytes {
    let mut out = BytesMut::with_capacity(doc.len() - span.len() + replacement.len());
    out.extend_from_slice(&doc[..span.start]);
    out.extend_from_slice(replacement);
    out.extend_from_slice(&doc[span.end..]);
    out.freeze()
}

/// Follows `tokens` down the document, skipping everything else unparsed.
struct Locate<'p> {
    tokens: &'p [String],
}

impl<'de> DeserializeSeed<'de> for Locate<'_> {
    type Value = Option<&'de RawValue>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        if self.tokens.is_empty() {
            return <&'de RawValue>::deserialize(deserializer).map(Some);
        }
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Locate<'_> {
    type Value = Option<&'de RawValue>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let (key, rest) = (&self.tokens[0], &self.tokens[1..]);
        let mut found: Option<Option<&'de RawValue>> = None;
        while let Some(Key(k)) = map.next_key::<Key<'de>>()? {
            if k == key.as_str() {
                if found.is_some() {
                    return Err(de::Error::custom(format_args!("{DUPLICATE_PREFIX}{key}`")));
                }
                found = Some(map.next_value_seed(Locate { tokens: rest })?);
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(found.flatten())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let (token, rest) = (&self.tokens[0], &self.tokens[1..]);
        let index = parse_index(token);
        let mut found = None;
        let mut i = 0usize;
        loop {
            if Some(i) == index {
                match seq.next_element_seed(Locate { tokens: rest })? {
                    Some(v) => found = v,
                    None => break,
                }
            } else if seq.next_element::<IgnoredAny>()?.is_none() {
                break;
            }
            i += 1;
        }
        Ok(found)
    }

    // Scalars cannot be descended into: the path does not exist.
    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
}

/// RFC 6901 array index: digits only, no leading zeros.
fn parse_index(token: &str) -> Option<usize> {
    if token.is_empty()
        || (token.len() > 1 && token.starts_with('0'))
        || !token.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    token.parse().ok()
}

/// An object key that stays borrowed from the input unless it has escapes.
struct Key<'a>(Cow<'a, str>);

impl<'de> Deserialize<'de> for Key<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeyVisitor;
        impl<'de> Visitor<'de> for KeyVisitor {
            type Value = Key<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object key")
            }
            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(Key(Cow::Borrowed(v)))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(Key(Cow::Owned(v.to_string())))
            }
        }
        deserializer.deserialize_str(KeyVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ptr(s: &str) -> Pointer {
        Pointer::parse(s).unwrap()
    }

    fn string_at(doc: &str, pointer: &str) -> StringLookup {
        locate_string(doc.as_bytes(), &ptr(pointer)).unwrap()
    }

    #[test]
    fn finds_top_level_string_and_span() {
        let doc = r#"{"model":"wan","prompt":"a cat","steps":12}"#;
        let StringLookup::Found(f) = string_at(doc, "/prompt") else {
            panic!("not found")
        };
        assert_eq!(f.value, "a cat");
        assert_eq!(&doc[f.span.clone()], r#""a cat""#);
    }

    #[test]
    fn splice_preserves_everything_else_byte_for_byte() {
        let doc = "{ \"model\" : \"wan\" ,\n \"prompt\" :  \"a cat\" , \"n\": [1, 2,3] }";
        let StringLookup::Found(f) = string_at(doc, "/prompt") else {
            panic!()
        };
        let out = splice_string(doc.as_bytes(), &f, "a fluffy cat");
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            "{ \"model\" : \"wan\" ,\n \"prompt\" :  \"a fluffy cat\" , \"n\": [1, 2,3] }"
        );
    }

    #[test]
    fn replacement_is_escaped() {
        let doc = r#"{"prompt":"x"}"#;
        let StringLookup::Found(f) = string_at(doc, "/prompt") else {
            panic!()
        };
        let out = splice_string(doc.as_bytes(), &f, "say \"hi\"\n\\ 🎬");
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["prompt"], "say \"hi\"\n\\ 🎬");
    }

    #[test]
    fn decodes_escapes_in_the_found_value() {
        let doc = r#"{"prompt":"line1\nline2 \u00e9 \"q\""}"#;
        let StringLookup::Found(f) = string_at(doc, "/prompt") else {
            panic!()
        };
        assert_eq!(f.value, "line1\nline2 é \"q\"");
    }

    #[test]
    fn matches_escaped_keys() {
        let doc = r#"{"pro\u006dpt":"hi"}"#;
        let StringLookup::Found(f) = string_at(doc, "/prompt") else {
            panic!()
        };
        assert_eq!(f.value, "hi");
    }

    #[test]
    fn follows_nested_objects_and_arrays() {
        let doc = r#"{"messages":[{"role":"system","content":"s"},{"role":"user","content":"u"}]}"#;
        let StringLookup::Found(f) = string_at(doc, "/messages/1/content") else {
            panic!()
        };
        assert_eq!(f.value, "u");
        assert_eq!(string_at(doc, "/messages/2/content"), StringLookup::Missing);
        assert_eq!(string_at(doc, "/messages/-/content"), StringLookup::Missing);
        assert_eq!(
            string_at(doc, "/messages/01/content"),
            StringLookup::Missing
        );
    }

    #[test]
    fn pointer_escapes() {
        let doc = r#"{"a/b":{"c~d":"x"}}"#;
        assert!(matches!(
            string_at(doc, "/a~1b/c~0d"),
            StringLookup::Found(_)
        ));
        assert!(Pointer::parse("a").is_err());
        assert!(Pointer::parse("/a~2").is_err());
        assert!(Pointer::parse("/a~").is_err());
    }

    #[test]
    fn missing_and_not_string() {
        let doc = r#"{"a":1,"b":null,"c":["x"],"d":{"e":true}}"#;
        assert_eq!(string_at(doc, "/zzz"), StringLookup::Missing);
        assert_eq!(string_at(doc, "/a"), StringLookup::NotString);
        assert_eq!(string_at(doc, "/b"), StringLookup::NotString);
        assert_eq!(string_at(doc, "/c"), StringLookup::NotString);
        assert_eq!(string_at(doc, "/a/x"), StringLookup::Missing);
        assert_eq!(string_at(doc, "/d/e/f"), StringLookup::Missing);
    }

    #[test]
    fn duplicate_keys_on_the_path_are_rejected() {
        let doc = r#"{"prompt":"benign","prompt":"evil"}"#;
        assert_eq!(
            locate_string(doc.as_bytes(), &ptr("/prompt")),
            Err(JsonError::DuplicateKey("prompt".into()))
        );
        let nested = r#"{"a":{"b":"1"},"a":{"b":"2"}}"#;
        assert_eq!(
            locate(nested.as_bytes(), &ptr("/a/b")).unwrap_err(),
            JsonError::DuplicateKey("a".into())
        );
        // Duplicates of keys we do not follow do not matter.
        let other = r#"{"x":1,"x":2,"prompt":"ok"}"#;
        assert!(matches!(
            string_at(other, "/prompt"),
            StringLookup::Found(_)
        ));
    }

    #[test]
    fn rejects_malformed_bodies() {
        for bad in [
            "",
            "{",
            r#"{"prompt":"x"} trailing"#,
            r#"{"prompt":"x",}"#,
            r#"{"prompt":}"#,
            "\u{feff}{\"prompt\":\"x\"}",
            "{'prompt':'x'}",
        ] {
            assert!(
                matches!(
                    locate_string(bad.as_bytes(), &ptr("/prompt")),
                    Err(JsonError::Invalid(_))
                ),
                "accepted {bad:?}"
            );
        }
        assert!(matches!(
            locate_string(&[b'{', 0xff, b'}'], &ptr("/prompt")),
            Err(JsonError::Invalid(_))
        ));
    }

    #[test]
    fn deeply_nested_siblings_are_skipped_without_recursion() {
        // Only the pointer path recurses; everything else is skipped iteratively,
        // so a nesting bomb cannot overflow the stack or hide the target.
        let depth = 200_000;
        let doc = format!(
            r#"{{"x":{}{},"prompt":"hi"}}"#,
            "[".repeat(depth),
            "]".repeat(depth)
        );
        assert!(matches!(string_at(&doc, "/prompt"), StringLookup::Found(f) if f.value == "hi"));
        let all_nested = format!("{}{}", "[".repeat(depth), "]".repeat(depth));
        assert_eq!(locate(all_nested.as_bytes(), &ptr("/a")), Ok(None));
    }

    #[test]
    fn large_payload_next_to_the_prompt() {
        let blob = "A".repeat(5 * 1024 * 1024);
        let doc =
            format!(r#"{{"image_prompts":[{{"image":"{blob}","frame_pos":0}}],"prompt":"a cat"}}"#);
        let StringLookup::Found(f) = string_at(&doc, "/prompt") else {
            panic!()
        };
        assert_eq!(f.value, "a cat");
        let out = splice_string(doc.as_bytes(), &f, "a much richer cat");
        assert_eq!(
            out.len(),
            doc.len() + "a much richer cat".len() - "a cat".len()
        );
        assert!(out.starts_with(&doc.as_bytes()[..1000]));
    }

    #[test]
    fn locate_value_returns_any_type() {
        let doc = r#"{"n":3,"m":{"x":[1,2]}}"#;
        assert_eq!(
            locate_value(doc.as_bytes(), &ptr("/n")).unwrap(),
            Some(serde_json::json!(3))
        );
        assert_eq!(
            locate_value(doc.as_bytes(), &ptr("/m/x")).unwrap(),
            Some(serde_json::json!([1, 2]))
        );
        assert_eq!(locate_value(doc.as_bytes(), &ptr("/zz")).unwrap(), None);
    }

    #[test]
    fn empty_pointer_addresses_the_whole_document() {
        let doc = r#"  {"a":1}  "#;
        let found = locate(doc.as_bytes(), &ptr("")).unwrap().unwrap();
        assert_eq!(found.raw, r#"{"a":1}"#);
    }
}
