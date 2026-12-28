// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The command line as an operator uses it, run as a real process.

use std::io::Write;
use std::process::{Command, Output};

fn run(config: &str, args: &[&str], env: &[(&str, &str)]) -> Output {
    let mut file = tempfile::Builder::new().suffix(".yml").tempfile().unwrap();
    file.write_all(config.as_bytes()).unwrap();
    Command::new(env!("CARGO_BIN_EXE_request-portal"))
        .args(args)
        .arg("-c")
        .arg(file.path())
        .envs(env.iter().copied())
        .output()
        .expect("running the request-portal binary")
}

/// A config whose secrets all arrive through `${ENV}`, as they would in a
/// deployment, plus the ones that are written into the file.
const WITH_SECRETS: &str = "
version: 1
kafka:
  brokers: 'kafka:9092'
  extra:
    ssl.key.password: ${KAFKA_KEY_PASSWORD}
    fetch.max.bytes: '1048576'
topics:
  image: { upstream: media }
routes:
  - match: { headers: [{ name: authorization, equals: 'Bearer ${PREMIUM_TOKEN}' }] }
    topic: image
  - topic: image
upstreams:
  media:
    url: 'http://svc:${MEDIA_PASSWORD}@media:8000/base'
    headers: { authorization: 'Bearer ${MEDIA_API_KEY}' }
";

const SECRETS: [(&str, &str); 4] = [
    ("KAFKA_KEY_PASSWORD", "kafka-key-pass-123"),
    ("PREMIUM_TOKEN", "premium-token-456"),
    ("MEDIA_PASSWORD", "media-pass-789"),
    ("MEDIA_API_KEY", "sk-live-abc"),
];

#[test]
fn check_never_prints_a_credential_with_or_without_print() {
    for args in [&["check"][..], &["check", "--print"]] {
        let out = run(WITH_SECRETS, args, &SECRETS);
        assert!(out.status.success(), "{args:?}: {out:?}");
        let text = String::from_utf8_lossy(&out.stdout);
        for (_, secret) in SECRETS {
            assert!(
                !text.contains(secret),
                "{args:?} leaked a configured secret to stdout"
            );
        }
        if args.contains(&"--print") {
            assert!(text.contains("media:8000/base"), "the host is still shown");
            assert!(
                text.contains("fetch.max.bytes"),
                "and so are plain settings"
            );
        }
    }
}

#[test]
fn check_print_shows_what_a_variable_expanded_to_when_it_is_not_a_secret() {
    let out = run(
        "
version: 1
kafka: { brokers: '${BROKERS}' }
topics: { image: { upstream: media } }
routes: [ { topic: image } ]
upstreams: { media: { url: 'http://media:8000' } }
",
        &["check", "--print"],
        &[("BROKERS", "redpanda-0:9092")],
    );
    assert!(out.status.success(), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stdout).contains("brokers: redpanda-0:9092"));
}

#[test]
fn replay_worker_requires_explicit_enablement_before_connecting() {
    let output = run(WITH_SECRETS, &["dlq", "worker"], &SECRETS);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("automatic replay is disabled"));
}

#[test]
fn inspect_recovers_the_job_id_without_a_broker() {
    let dir = tempfile::tempdir().unwrap();
    let id = uuid::Uuid::now_v7().to_string();
    let cfg = format!(
        "{WITH_SECRETS}\nprocessor: {{dead_letter_topic: dead, retry_journal_dir: '{}'}}",
        dir.path().display()
    );
    std::fs::write(
        dir.path().join(&id),
        r#"{"Recovered":{"processor":"dc1","outcome":"ok","status":202,"job_id":"video-1"}}"#,
    )
    .unwrap();
    let out = run(&cfg, &["dlq", "inspect", "--id", &id], &SECRETS);
    assert!(out.status.success());
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(json[0]["job_id"], "video-1");
    assert_eq!(json[0]["processor"], "dc1");
}

#[test]
fn rabbitmq_list_and_inspect_are_offline_and_non_consuming() {
    let dir = tempfile::tempdir().unwrap();
    let id = uuid::Uuid::now_v7().to_string();
    let cfg = include_str!("../config/rabbitmq.yml").replace(
        "/var/lib/request-portal/journal",
        dir.path().to_str().unwrap(),
    );
    let letter = serde_json::json!({"id":id,"source_kind":"rabbitmq","source_topic":"request-portal.video","attempts":3,"reason":"http_status","status":503});
    let path = dir.path().join(format!("{id}.letter"));
    std::fs::write(&path, letter.to_string()).unwrap();
    for args in [&["dlq", "list"][..], &["dlq", "inspect", "--id", &id]] {
        let output = run(&cfg, args, &[("REQUEST_PORTAL_AMQPS_URL", "invalid")]);
        assert!(output.status.success(), "{output:?}");
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap(),
            letter
        );
    }
    let mut invalid = letter.clone();
    invalid["offset"] = 123.into();
    std::fs::write(&path, invalid.to_string()).unwrap();
    assert!(!run(&cfg, &["dlq", "list"], &[]).status.success());
}
