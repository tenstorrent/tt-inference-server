// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! `bearer_auth`: verify `Authorization: Bearer <token>` on incoming requests
//! before any body is buffered, before enrichment/PUP stages run, and before
//! any route handler or upstream is called.
//!
//! Secrets are always read from the environment (`token_env`) or from a file
//! (`token_file`, one token per line for key rotation / mounted secrets) —
//! never embedded in YAML configuration.

use std::fmt;
use std::fs;
use std::path::Path;

use anyhow::{Context, bail};
use async_trait::async_trait;
use http::{HeaderValue, header};
use serde::Deserialize;
use serde_json::Value;

use crate::config::OnError;
use crate::error::ApiError;
use crate::plugin::{
    Action, BodyNeed, BuildCtx, Phases, RequestCtx, Stage, StageError, parse_with,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BearerAuthConfig {
    /// Name of an environment variable holding a single accepted bearer token.
    #[serde(default)]
    token_env: Option<String>,
    /// Path (relative to the config file) to a file holding one accepted
    /// bearer token per line. Blank lines and `#` comments are ignored.
    /// Combine with `SIGHUP` or `POST /admin/reload` for zero-downtime rotation.
    #[serde(default)]
    token_file: Option<String>,
    /// Remove the client's `Authorization` header after verification so it is
    /// not forwarded upstream. Mutually exclusive with `upstream_token_env`.
    #[serde(default)]
    strip_header: bool,
    /// Name of an environment variable whose token replaces the upstream
    /// `Authorization: Bearer <token>` header after client verification.
    #[serde(default)]
    upstream_token_env: Option<String>,
    /// Realm reported in the `WWW-Authenticate` challenge on 401 responses.
    #[serde(default = "default_realm")]
    realm: String,
}

fn default_realm() -> String {
    "policy-engine".into()
}

enum UpstreamHeader {
    Keep,
    Strip,
    Replace(HeaderValue),
}

pub struct BearerAuthStage {
    tokens: Vec<String>,
    upstream_header: UpstreamHeader,
    www_authenticate: HeaderValue,
}

impl fmt::Debug for BearerAuthStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BearerAuthStage")
            .field("token_count", &self.tokens.len())
            .finish()
    }
}

impl BearerAuthStage {
    pub fn build(ctx: &BuildCtx<'_>, with: &Value) -> anyhow::Result<Self> {
        let cfg: BearerAuthConfig = parse_with(with)?;
        Self::build_with_env(ctx, cfg, &|name| std::env::var(name).ok())
    }

    fn build_with_env(
        ctx: &BuildCtx<'_>,
        cfg: BearerAuthConfig,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> anyhow::Result<Self> {
        if cfg.token_env.is_none() && cfg.token_file.is_none() {
            bail!("bearer_auth requires at least one of `token_env` or `token_file`");
        }
        if cfg.strip_header && cfg.upstream_token_env.is_some() {
            bail!("bearer_auth cannot set both `strip_header: true` and `upstream_token_env`");
        }
        validate_realm(&cfg.realm)?;
        let www_authenticate = HeaderValue::from_str(&format!("Bearer realm=\"{}\"", cfg.realm))
            .context("invalid `realm` header value")?;

        let mut tokens = Vec::new();
        if let Some(var) = &cfg.token_env {
            validate_env_name("token_env", var)?;
            match env(var) {
                Some(raw) if !raw.is_empty() => {
                    let token = raw.trim_end_matches(['\r', '\n']);
                    validate_token(token, &format!("environment variable {var}"))?;
                    tokens.push(token.to_string());
                }
                _ if !ctx.require_secrets() => {}
                _ => bail!("token_env: environment variable {var} is not set or empty"),
            }
        }

        if let Some(rel) = &cfg.token_file {
            if rel.trim().is_empty() {
                bail!("token_file must not be empty");
            }
            let path = ctx.path(rel);
            match read_token_file(&path) {
                Ok(file_tokens) => {
                    if file_tokens.is_empty() && ctx.require_secrets() {
                        bail!("token_file {} contains no tokens", path.display());
                    }
                    tokens.extend(file_tokens);
                }
                Err(_) if !ctx.require_secrets() => {}
                Err(e) => return Err(e),
            }
        }

        if ctx.require_secrets() && tokens.is_empty() {
            bail!("bearer_auth loaded zero tokens");
        }

        let upstream_header = if cfg.strip_header {
            UpstreamHeader::Strip
        } else if let Some(var) = &cfg.upstream_token_env {
            validate_env_name("upstream_token_env", var)?;
            match env(var) {
                Some(raw) if !raw.is_empty() => {
                    let token = raw.trim_end_matches(['\r', '\n']);
                    validate_token(token, &format!("environment variable {var}"))?;
                    let value = HeaderValue::from_str(&format!("Bearer {token}"))
                        .with_context(|| format!("invalid header value in {var}"))?;
                    UpstreamHeader::Replace(value)
                }
                _ if !ctx.require_secrets() => UpstreamHeader::Keep,
                _ => bail!("upstream_token_env: environment variable {var} is not set or empty"),
            }
        } else {
            UpstreamHeader::Keep
        };

        Ok(Self {
            tokens,
            upstream_header,
            www_authenticate,
        })
    }

    fn verify(&self, candidate: &str) -> bool {
        // Iterate through every configured token without short-circuiting so
        // response timing does not reveal which slot matched.
        let mut matched = false;
        for expected in &self.tokens {
            matched |= ct_eq(candidate.as_bytes(), expected.as_bytes());
        }
        matched
    }

    fn deny(&self, req: &mut RequestCtx, reason: &'static str, message: &'static str) -> Action {
        req.log("auth.result", reason);
        req.response_headers
            .insert(header::WWW_AUTHENTICATE, self.www_authenticate.clone());
        Action::Deny(ApiError::unauthorized("unauthorized", message))
    }
}

#[async_trait]
impl Stage for BearerAuthStage {
    fn phases(&self) -> Phases {
        Phases::REQUEST
    }

    fn request_body(&self, _req: &RequestCtx) -> BodyNeed {
        BodyNeed::None
    }

    fn default_on_error(&self) -> OnError {
        OnError::Reject
    }

    async fn on_request(&self, req: &mut RequestCtx) -> Result<Action, StageError> {
        let mut values = req.headers.get_all(header::AUTHORIZATION).iter();
        let Some(first) = values.next() else {
            return Ok(self.deny(req, "missing", "missing Authorization header"));
        };
        if values.next().is_some() {
            return Ok(self.deny(
                req,
                "invalid",
                "multiple Authorization headers are not allowed",
            ));
        }
        let Ok(raw) = first.to_str() else {
            return Ok(self.deny(req, "invalid", "invalid Authorization header"));
        };
        let Some(token) = parse_bearer(raw) else {
            return Ok(self.deny(req, "invalid", "expected Authorization: Bearer <token>"));
        };
        if !self.verify(token) {
            return Ok(self.deny(req, "invalid", "invalid bearer token"));
        }

        req.log("auth.result", "ok");
        match &self.upstream_header {
            UpstreamHeader::Keep => {}
            UpstreamHeader::Strip => {
                req.headers.remove(header::AUTHORIZATION);
            }
            UpstreamHeader::Replace(value) => {
                req.headers.insert(header::AUTHORIZATION, value.clone());
            }
        }
        Ok(Action::Continue)
    }
}

/// Extract `<token>` from `Bearer <token>` (case-insensitive scheme per
/// RFC 9110 §11.1, rejecting empty tokens or embedded whitespace).
fn parse_bearer(header_value: &str) -> Option<&str> {
    let (scheme, token) = header_value.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") || token.is_empty() {
        return None;
    }
    if token
        .bytes()
        .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
    {
        return None;
    }
    Some(token)
}

/// Constant-time comparison with respect to the bytes of `expected`.
fn ct_eq(candidate: &[u8], expected: &[u8]) -> bool {
    let mut diff = candidate.len() ^ expected.len();
    for (i, &exp) in expected.iter().enumerate() {
        let got = candidate.get(i).copied().unwrap_or(0);
        diff |= usize::from(got ^ exp);
    }
    std::hint::black_box(diff) == 0
}

fn validate_env_name(field: &str, name: &str) -> anyhow::Result<()> {
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        bail!("{field}: invalid environment variable name {name:?}");
    }
    Ok(())
}

fn validate_token(token: &str, source: &str) -> anyhow::Result<()> {
    if token.is_empty() {
        bail!("{source} holds an empty token");
    }
    if token
        .bytes()
        .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
    {
        bail!("{source} contains whitespace or control characters in token");
    }
    Ok(())
}

fn validate_realm(realm: &str) -> anyhow::Result<()> {
    if realm.is_empty()
        || realm
            .bytes()
            .any(|b| b == b'"' || b == b'\\' || b < 0x20 || b == 0x7f)
    {
        bail!(
            "invalid realm {realm:?}: must be non-empty printable ASCII without quotes or backslashes"
        );
    }
    Ok(())
}

fn read_token_file(path: &Path) -> anyhow::Result<Vec<String>> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("cannot read token_file {}", path.display()))?;
    let mut tokens = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        validate_token(
            trimmed,
            &format!("token_file {} line {}", path.display(), idx + 1),
        )?;
        tokens.push(trimmed.to_string());
    }
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::with_test_ctx;

    fn env_map<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| {
            pairs
                .iter()
                .find(|(name, _)| *name == k)
                .map(|(_, v)| (*v).to_string())
        }
    }

    #[test]
    fn parse_bearer_accepts_case_insensitive_scheme_and_rejects_malformed() {
        assert_eq!(parse_bearer("Bearer abc123"), Some("abc123"));
        assert_eq!(parse_bearer("bearer abc.def-1_2"), Some("abc.def-1_2"));
        assert_eq!(parse_bearer("BEARER tok"), Some("tok"));
        assert_eq!(parse_bearer("Basic abc"), None);
        assert_eq!(parse_bearer("Bearer "), None);
        assert_eq!(parse_bearer("Bearer  leading-space"), None);
        assert_eq!(parse_bearer("Bearer two words"), None);
        assert_eq!(parse_bearer("abc"), None);
    }

    #[test]
    fn ct_eq_matches_exact_bytes_only() {
        assert!(ct_eq(b"secret-key", b"secret-key"));
        assert!(!ct_eq(b"secret-kez", b"secret-key"));
        assert!(!ct_eq(b"secret-ke", b"secret-key"));
        assert!(!ct_eq(b"secret-key-extra", b"secret-key"));
        assert!(!ct_eq(b"", b"secret-key"));
    }

    #[test]
    fn build_validates_config_and_secrets() {
        with_test_ctx(|ctx| {
            // Neither token_env nor token_file
            assert!(BearerAuthStage::build(ctx, &serde_json::json!({})).is_err());

            // Unknown key rejected
            assert!(
                BearerAuthStage::build(ctx, &serde_json::json!({"token": "literal-bad"})).is_err()
            );

            // Contradictory strip_header + upstream_token_env
            let cfg: BearerAuthConfig = serde_json::from_value(serde_json::json!({
                "token_env": "K",
                "strip_header": true,
                "upstream_token_env": "UP",
            }))
            .unwrap();
            assert!(
                BearerAuthStage::build_with_env(ctx, cfg, &env_map(&[("K", "a"), ("UP", "b")]))
                    .is_err()
            );

            // Missing env var fails closed when require_secrets=true
            let cfg: BearerAuthConfig =
                serde_json::from_value(serde_json::json!({"token_env": "MISSING_KEY"})).unwrap();
            assert!(BearerAuthStage::build_with_env(ctx, cfg, &env_map(&[])).is_err());

            // Invalid realm rejected
            let cfg: BearerAuthConfig = serde_json::from_value(serde_json::json!({
                "token_env": "K",
                "realm": "bad\"quote",
            }))
            .unwrap();
            assert!(BearerAuthStage::build_with_env(ctx, cfg, &env_map(&[("K", "a")])).is_err());

            // Token with whitespace rejected
            let cfg: BearerAuthConfig =
                serde_json::from_value(serde_json::json!({"token_env": "K"})).unwrap();
            assert!(
                BearerAuthStage::build_with_env(ctx, cfg, &env_map(&[("K", "bad token")])).is_err()
            );

            // Valid token succeeds and Debug does not leak secret
            let cfg: BearerAuthConfig =
                serde_json::from_value(serde_json::json!({"token_env": "K"})).unwrap();
            let stage =
                BearerAuthStage::build_with_env(ctx, cfg, &env_map(&[("K", "super-secret-xyz")]))
                    .unwrap();
            assert!(stage.verify("super-secret-xyz"));
            assert!(!stage.verify("wrong"));
            assert!(!format!("{stage:?}").contains("super-secret-xyz"));
        });
    }

    #[test]
    fn token_file_reads_multiple_tokens_and_ignores_comments() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("keys.txt");
        fs::write(&file, "# rotation keys\n\nkey-old\n  key-new  \n").unwrap();
        let tokens = read_token_file(&file).unwrap();
        assert_eq!(tokens, ["key-old", "key-new"]);
    }

    #[tokio::test]
    async fn upstream_token_env_replaces_authorization_header() {
        let stage = with_test_ctx(|ctx| {
            let cfg: BearerAuthConfig = serde_json::from_value(serde_json::json!({
                "token_env": "CLIENT_KEY",
                "upstream_token_env": "BACKEND_KEY",
            }))
            .unwrap();
            BearerAuthStage::build_with_env(
                ctx,
                cfg,
                &env_map(&[
                    ("CLIENT_KEY", "client-secret"),
                    ("BACKEND_KEY", "backend-secret"),
                ]),
            )
            .unwrap()
        });

        let mut headers = http::HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer client-secret"),
        );
        let mut req = RequestCtx::new(
            std::sync::Arc::from("req-1"),
            http::Method::GET,
            "/v1/models".parse().unwrap(),
            http::Version::HTTP_11,
            headers,
            "127.0.0.1:0".parse().unwrap(),
            crate::body::empty(),
        );

        let action = stage.on_request(&mut req).await.unwrap();
        assert!(matches!(action, Action::Continue));
        assert_eq!(
            req.headers
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok()),
            Some("Bearer backend-secret")
        );
    }
}
