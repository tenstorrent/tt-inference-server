// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Loading: YAML text → [`Config`], with `${ENV}` expansion, multi-file policy
//! directories, and structural validation that reports *every* problem at once.

use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use http::Uri;
use serde::Deserialize;

use super::model::{Config, OneOrMany, PolicyConfig};

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("cannot read {}: {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{}: {message}", path.display())]
    Parse { path: PathBuf, message: String },
    #[error("invalid configuration:\n{}", .0.iter().map(|m| format!("  - {m}")).collect::<Vec<_>>().join("\n"))]
    Invalid(Vec<String>),
}

/// A fully assembled configuration and where it came from.
#[derive(Debug, Clone)]
pub struct Loaded {
    pub config: Config,
    pub base_dir: PathBuf,
    /// Every file that contributed, for the admin API and reload logs.
    pub files: Vec<PathBuf>,
}

pub fn load_path(path: &Path) -> Result<Loaded, ConfigError> {
    load_path_with_env(path, &|name| std::env::var(name).ok())
}

pub fn load_path_with_env(
    path: &Path,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Loaded, ConfigError> {
    let text = read(path)?;
    let base_dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let expanded = expand_env(&text, env).map_err(|message| ConfigError::Parse {
        path: path.to_path_buf(),
        message,
    })?;
    reject_duplicate_keys(&expanded, path)?;
    let mut config: Config =
        serde_yaml_ng::from_str(&expanded).map_err(|e| ConfigError::Parse {
            path: path.to_path_buf(),
            message: e.to_string(),
        })?;

    let mut files = vec![path.to_path_buf()];
    let sources: Vec<String> = config.policies_dir.iter().cloned().collect();
    for source in sources {
        let resolved = base_dir.join(&source);
        for file in policy_files(&resolved)? {
            let text = read(&file)?;
            let expanded = expand_env(&text, env).map_err(|message| ConfigError::Parse {
                path: file.clone(),
                message,
            })?;
            reject_duplicate_keys(&expanded, &file)?;
            for doc in serde_yaml_ng::Deserializer::from_str(&expanded) {
                let policy =
                    Option::<PolicyConfig>::deserialize(doc).map_err(|e| ConfigError::Parse {
                        path: file.clone(),
                        message: e.to_string(),
                    })?;
                config.policies.extend(policy);
            }
            files.push(file);
        }
    }
    config.policies_dir = OneOrMany::Many(Vec::new());

    validate(&config)?;
    Ok(Loaded {
        config,
        base_dir,
        files,
    })
}

/// Parse a config held in memory (tests, `check` of stdin). Policy directories
/// are not followed.
pub fn parse_str(yaml: &str) -> Result<Config, ConfigError> {
    let expanded = expand_env(yaml, &|name| std::env::var(name).ok()).map_err(|message| {
        ConfigError::Parse {
            path: PathBuf::from("<inline>"),
            message,
        }
    })?;
    reject_duplicate_keys(&expanded, Path::new("<inline>"))?;
    let config: Config = serde_yaml_ng::from_str(&expanded).map_err(|e| ConfigError::Parse {
        path: PathBuf::from("<inline>"),
        message: e.to_string(),
    })?;
    validate(&config)?;
    Ok(config)
}

/// Typed structs reject duplicate keys, but map-typed sections (`upstreams`,
/// `llms`, header maps) and free-form `with:` blocks would silently keep the
/// last one: merging two snippets could re-point an upstream or drop a security
/// stage's settings without a word. A generic-`Value` pass rejects duplicates
/// at every level, with the path and line of the offender.
fn reject_duplicate_keys(text: &str, path: &Path) -> Result<(), ConfigError> {
    for doc in serde_yaml_ng::Deserializer::from_str(text) {
        serde_yaml_ng::Value::deserialize(doc).map_err(|e| ConfigError::Parse {
            path: path.to_path_buf(),
            message: e.to_string(),
        })?;
    }
    Ok(())
}

fn read(path: &Path) -> Result<String, ConfigError> {
    fs::read_to_string(path).map_err(|source| ConfigError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn policy_files(path: &Path) -> Result<Vec<PathBuf>, ConfigError> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let entries = fs::read_dir(path).map_err(|source| ConfigError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut files: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file() && matches!(p.extension().and_then(|e| e.to_str()), Some("yml" | "yaml"))
        })
        .collect();
    files.sort();
    Ok(files)
}

/// Expand `${NAME}` and `${NAME:-default}`; `$${` is a literal `${`. Comment
/// lines are left alone. A variable that is unset and has no default is an
/// error rather than an empty string, which would silently change meaning.
pub fn expand_env(text: &str, env: &dyn Fn(&str) -> Option<String>) -> Result<String, String> {
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        if line.trim_start().starts_with('#') || !line.contains("${") {
            out.push_str(line);
            continue;
        }
        let mut rest = line;
        while let Some(pos) = rest.find("${") {
            if pos > 0 && rest.as_bytes()[pos - 1] == b'$' {
                out.push_str(&rest[..pos - 1]);
                out.push_str("${");
                rest = &rest[pos + 2..];
                continue;
            }
            out.push_str(&rest[..pos]);
            let after = &rest[pos + 2..];
            let end = after
                .find('}')
                .ok_or_else(|| format!("unterminated ${{…}} in line: {}", line.trim_end()))?;
            let expr = &after[..end];
            let (name, default) = match expr.split_once(":-") {
                Some((n, d)) => (n, Some(d)),
                None => (expr, None),
            };
            if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                return Err(format!(
                    "invalid environment variable name {name:?} in ${{{expr}}}"
                ));
            }
            match env(name)
                .filter(|v| !v.is_empty())
                .or_else(|| default.map(str::to_string))
            {
                Some(v) => out.push_str(&v),
                None => {
                    return Err(format!(
                        "environment variable {name} is not set (use ${{{name}:-default}} to give it a default)"
                    ));
                }
            }
            rest = &after[end + 1..];
        }
        out.push_str(rest);
    }
    Ok(out)
}

/// `http(s)://authority[/base]` → parsed [`Uri`].
pub fn parse_http_url(url: &str) -> Result<Uri, String> {
    let uri: Uri = url
        .parse()
        .map_err(|e| format!("invalid URL {url:?}: {e}"))?;
    match uri.scheme_str() {
        Some("http") | Some("https") => {}
        _ => return Err(format!("URL {url:?} must start with http:// or https://")),
    }
    if uri.authority().is_none() {
        return Err(format!("URL {url:?} has no host"));
    }
    if uri.query().is_some() {
        return Err(format!("URL {url:?} must not contain a query string"));
    }
    Ok(uri)
}

pub fn validate(config: &Config) -> Result<(), ConfigError> {
    let mut problems = Vec::new();

    if config.version != 1 {
        problems.push(format!(
            "version: unsupported schema version {} (expected 1)",
            config.version
        ));
    }
    if config.server.listen.parse::<SocketAddr>().is_err() {
        problems.push(format!(
            "server.listen: {:?} is not a socket address like 0.0.0.0:8080",
            config.server.listen
        ));
    }
    if let Some(admin) = &config.server.admin_listen
        && admin.parse::<SocketAddr>().is_err()
    {
        problems.push(format!(
            "server.admin_listen: {admin:?} is not a socket address"
        ));
    }
    if config.server.max_buffered_bytes < config.server.max_body_bytes {
        problems.push("server.max_buffered_bytes: must be at least server.max_body_bytes, or no body at the limit could ever be buffered".to_string());
    }
    if !(0.0..=1.0).contains(&config.logging.access_log.sample) {
        problems.push("logging.access_log.sample: must be between 0.0 and 1.0".to_string());
    }

    for (name, up) in &config.upstreams {
        if let Err(e) = parse_http_url(&up.url) {
            problems.push(format!("upstreams.{name}.url: {e}"));
        }
    }
    if let Some(d) = &config.default_upstream
        && !config.upstreams.contains_key(d)
    {
        problems.push(format!("default_upstream: unknown upstream {d:?}"));
    }
    for (name, llm) in &config.llms {
        if let Err(e) = parse_http_url(&llm.url) {
            problems.push(format!("llms.{name}.url: {e}"));
        }
        if llm.model.trim().is_empty() {
            problems.push(format!("llms.{name}.model: must not be empty"));
        }
        if llm.max_concurrency == 0 {
            problems.push(format!("llms.{name}.max_concurrency: must be at least 1"));
        }
    }

    let mut seen = std::collections::HashSet::new();
    for policy in &config.policies {
        if policy.name.trim().is_empty() {
            problems.push("policies: a policy has an empty name".to_string());
            continue;
        }
        if !seen.insert(policy.name.as_str()) {
            problems.push(format!("policies: duplicate policy name {:?}", policy.name));
        }
        if let Some(route) = &policy.route {
            match (&route.proxy, &route.handler) {
                (Some(_), Some(_)) => problems.push(format!(
                    "policy {:?}: route sets both `proxy` and `handler`; pick one",
                    policy.name
                )),
                (None, None) => problems.push(format!(
                    "policy {:?}: route needs `proxy` or `handler`",
                    policy.name
                )),
                (Some(up), None) => {
                    if !config.upstreams.contains_key(up) {
                        problems.push(format!(
                            "policy {:?}: route.proxy names unknown upstream {up:?}",
                            policy.name
                        ));
                    }
                }
                (None, Some(_)) => {
                    if route.rewrite.is_some() {
                        problems.push(format!(
                            "policy {:?}: route.rewrite only applies to `proxy` routes",
                            policy.name
                        ));
                    }
                }
            }
        }
    }

    if problems.is_empty() {
        Ok(())
    } else {
        Err(ConfigError::Invalid(problems))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k| map.get(k).cloned()
    }

    #[test]
    fn env_expansion() {
        let e = env(&[("HOST", "media:8000")]);
        assert_eq!(
            expand_env("url: http://${HOST}/x", &e).unwrap(),
            "url: http://media:8000/x"
        );
        assert_eq!(
            expand_env("a: ${NOPE:-fallback}", &e).unwrap(),
            "a: fallback"
        );
        assert_eq!(expand_env("a: $${literal}", &e).unwrap(), "a: ${literal}");
        assert_eq!(
            expand_env("# ${UNSET} in a comment\nb: 1", &e).unwrap(),
            "# ${UNSET} in a comment\nb: 1"
        );
        assert!(expand_env("a: ${UNSET}", &e).unwrap_err().contains("UNSET"));
        assert!(expand_env("a: ${bad name}", &e).is_err());
        assert!(expand_env("a: ${open", &e).is_err());
        // Regex end-anchors are not variables.
        assert_eq!(expand_env("r: '^/v1/.*$'", &e).unwrap(), "r: '^/v1/.*$'");
    }

    #[test]
    fn minimal_config_gets_defaults() {
        let c = parse_str("upstreams: {a: {url: 'http://x:1'}}\ndefault_upstream: a").unwrap();
        assert_eq!(c.server.listen, "0.0.0.0:8080");
        assert_eq!(c.upstreams["a"].response_timeout.0.as_secs(), 600);
        assert!(c.policies.is_empty());
    }

    #[test]
    fn unknown_keys_are_rejected_everywhere() {
        assert!(parse_str("server: {listn: 'x'}").is_err());
        assert!(parse_str("policies: [{name: p, on_eror: reject}]").is_err());
        assert!(parse_str("policies: [{name: p, request: [{stage: s, wiht: {}}]}]").is_err());
        assert!(parse_str("policies: [{name: p, match: {pth: /x}}]").is_err());
    }

    #[test]
    fn validation_collects_all_problems() {
        let err = parse_str(
            "default_upstream: ghost\n\
             upstreams: {a: {url: 'ftp://x'}}\n\
             policies:\n\
             \x20 - {name: p, route: {proxy: nope}}\n\
             \x20 - {name: p, route: {proxy: a, handler: h}}\n",
        )
        .unwrap_err()
        .to_string();
        for needle in [
            "ghost",
            "ftp://x",
            "unknown upstream \"nope\"",
            "duplicate policy name",
            "pick one",
        ] {
            assert!(err.contains(needle), "missing {needle:?} in:\n{err}");
        }
    }

    #[test]
    fn loads_policy_directory_in_name_order_with_multi_doc_files() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("main.yml"),
            "upstreams: {a: {url: 'http://x:1'}}\npolicies_dir: policies\npolicies: [{name: inline}]\n",
        )
        .unwrap();
        fs::create_dir(dir.path().join("policies")).unwrap();
        fs::write(
            dir.path().join("policies/20-b.yml"),
            "name: b\n---\nname: c\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("policies/10-a.yaml"),
            "# only a comment\n---\nname: a\n",
        )
        .unwrap();
        fs::write(dir.path().join("policies/ignored.txt"), "name: nope").unwrap();

        let loaded = load_path_with_env(&dir.path().join("main.yml"), &|_| None).unwrap();
        let names: Vec<_> = loaded
            .config
            .policies
            .iter()
            .map(|p| p.name.as_str())
            .collect();
        assert_eq!(names, ["inline", "a", "b", "c"]);
        assert_eq!(loaded.files.len(), 3);
    }

    #[test]
    fn duplicate_keys_are_errors_everywhere_not_just_in_structs() {
        // Review finding: these used to load silently, keeping the last entry.
        for (label, yaml) in [
            (
                "upstreams entry",
                "upstreams:\n  a: {url: 'http://x'}\n  a: {url: 'http://y'}\n",
            ),
            (
                "llms entry",
                "llms:\n  e: {url: 'http://x', model: m}\n  e: {url: 'http://y', model: m}\n",
            ),
            (
                "top-level section",
                "server: {listen: '0.0.0.0:1'}\nserver: {listen: '0.0.0.0:2'}\n",
            ),
            (
                "stage settings",
                "policies:\n  - name: p\n    request:\n      - stage: request_headers\n        with: {set: {x-a: '1'}, set: {x-a: '2'}}\n",
            ),
            (
                "struct field",
                "server: {listen: '0.0.0.0:1', listen: '0.0.0.0:2'}\n",
            ),
        ] {
            let err = parse_str(yaml).unwrap_err().to_string();
            assert!(err.contains("duplicate"), "{label}: {err}");
        }
    }

    #[test]
    fn duplicate_keys_in_policy_files_are_reported_with_the_file() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("main.yml"), "policies_dir: policies\n").unwrap();
        fs::create_dir(dir.path().join("policies")).unwrap();
        fs::write(
            dir.path().join("policies/10-p.yml"),
            "name: p\nrequest: []\nrequest: []\n",
        )
        .unwrap();
        let err = load_path_with_env(&dir.path().join("main.yml"), &|_| None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("10-p.yml") && err.contains("duplicate"),
            "{err}"
        );
    }

    #[test]
    fn buffering_budget_must_fit_the_largest_body() {
        let err = parse_str("server: { max_body_bytes: 64MiB, max_buffered_bytes: 8MiB }")
            .unwrap_err()
            .to_string();
        assert!(err.contains("max_buffered_bytes"), "{err}");
        assert!(parse_str("server: { max_body_bytes: 8MiB, max_buffered_bytes: 8MiB }").is_ok());
    }

    #[test]
    fn url_rules() {
        assert!(parse_http_url("http://media:8000").is_ok());
        assert!(parse_http_url("https://api.example.com/v1/chat/completions").is_ok());
        assert!(parse_http_url("media:8000").is_err());
        assert!(parse_http_url("http://x/?q=1").is_err());
    }
}
