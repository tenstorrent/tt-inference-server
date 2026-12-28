// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Topic provisioning: `request-portal topics create` makes every topic the
//! config lists (and the completions topic) with the retention and size limits
//! the portal needs, and leaves existing topics alone.
//!
//! Message size is the one setting that matters: envelopes carry whole request
//! and response bodies, and a topic left at the broker default (1 MiB) rejects
//! a base64 image. [`inspect`] reports the limit of an existing topic so a
//! mismatch is found now and not on the first large request.

use std::collections::BTreeMap;
use std::time::Duration;

use rdkafka::admin::{AdminClient, AdminOptions, NewTopic, ResourceSpecifier, TopicReplication};
use rdkafka::client::DefaultClientContext;
use rdkafka::error::RDKafkaErrorCode;

use super::BusError;
use super::kafka::{Role, client_config, max_record_bytes};
use crate::config::Config;
use crate::config::units::{Dur, Size};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopicSpec {
    pub name: String,
    pub partitions: u32,
    pub replication_factor: u16,
    pub config: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    Created,
    Exists {
        partitions: usize,
        /// The topic's `max.message.bytes`, when the broker reports it.
        max_message_bytes: Option<u64>,
    },
    Missing,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    pub spec: TopicSpec,
    pub status: Status,
}

impl Report {
    /// A problem worth printing next to the status, if any.
    pub fn warning(&self) -> Option<String> {
        let Status::Exists {
            partitions,
            max_message_bytes,
        } = &self.status
        else {
            return None;
        };
        let want: u64 = self.spec.config["max.message.bytes"].parse().unwrap_or(0);
        if let Some(have) = max_message_bytes
            && *have < want
        {
            return Some(format!(
                "max.message.bytes is {have}, the config needs {want}: large bodies will be rejected"
            ));
        }
        if (*partitions as u32) < self.spec.partitions {
            return Some(format!(
                "has {partitions} partitions, the config asks for {}",
                self.spec.partitions
            ));
        }
        None
    }
}

fn properties(
    retention: Dur,
    max_message: Size,
    extra: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    let mut c = BTreeMap::new();
    c.insert("cleanup.policy".into(), "delete".into());
    c.insert("retention.ms".into(), retention.0.as_millis().to_string());
    // Retention only deletes closed segments: roll often enough that a short
    // retention really frees the space (and the bodies) in time.
    let segment = retention.0.min(Duration::from_secs(3600));
    c.insert(
        "segment.ms".into(),
        segment.as_millis().max(60_000).to_string(),
    );
    c.insert("max.message.bytes".into(), max_message.0.to_string());
    c.extend(extra.clone());
    c
}

/// Task, completion, dead-letter and job topics.
pub fn topic_specs(config: &Config) -> Vec<TopicSpec> {
    let mut specs: Vec<TopicSpec> = config
        .topics
        .iter()
        .map(|(name, t)| TopicSpec {
            name: name.clone(),
            partitions: t.partitions,
            replication_factor: t.replication_factor,
            config: properties(t.retention, t.max_message_bytes, &t.config),
        })
        .collect();
    let c = &config.completions;
    specs.push(TopicSpec {
        name: c.topic.clone(),
        partitions: c.partitions,
        replication_factor: c.replication_factor,
        config: properties(c.retention, c.max_message_bytes, &c.config),
    });
    if let Some(name) = &config.processor.dead_letter_topic {
        specs.push(TopicSpec {
            name: name.clone(),
            partitions: 1,
            replication_factor: c.replication_factor,
            config: properties(Dur::mins(24 * 60), Size::mib(1), &BTreeMap::new()),
        });
    }
    if let Some(j) = &config.jobs {
        specs.push(TopicSpec {
            name: j.topic.clone(),
            partitions: j.partitions,
            replication_factor: j.replication_factor,
            config: properties(j.retention, j.max_message_bytes, &j.config),
        });
    }
    specs
}

fn admin(config: &Config) -> Result<AdminClient<DefaultClientContext>, BusError> {
    let env = |n: &str| std::env::var(n).ok();
    client_config(
        &config.kafka,
        Role::Admin,
        "cli",
        max_record_bytes(config),
        &env,
    )?
    .create()
    .map_err(|e| BusError::new(format!("creating the Kafka admin client: {e}")))
}

/// What exists, without changing anything.
pub async fn inspect(config: &Config, specs: &[TopicSpec]) -> Result<Vec<Report>, BusError> {
    let admin = std::sync::Arc::new(admin(config)?);
    let timeout = config.kafka.metadata_timeout.0;
    let mut out = Vec::new();
    for spec in specs {
        let (a, name) = (admin.clone(), spec.name.clone());
        let partitions = tokio::task::spawn_blocking(move || {
            a.inner().fetch_metadata(Some(&name), timeout).map(|md| {
                md.topics()
                    .iter()
                    .find(|t| t.name() == name && t.error().is_none())
                    .map(|t| t.partitions().len())
            })
        })
        .await
        .map_err(BusError::new)?
        .map_err(|e| BusError::new(format!("fetching metadata for {}: {e}", spec.name)))?;

        let status = match partitions {
            None => Status::Missing,
            Some(partitions) => Status::Exists {
                partitions,
                max_message_bytes: max_message_bytes(&admin, &spec.name, timeout).await,
            },
        };
        out.push(Report {
            spec: spec.clone(),
            status,
        });
    }
    Ok(out)
}

async fn max_message_bytes(
    admin: &AdminClient<DefaultClientContext>,
    topic: &str,
    timeout: Duration,
) -> Option<u64> {
    let opts = AdminOptions::new().request_timeout(Some(timeout));
    let results = admin
        .describe_configs([&ResourceSpecifier::Topic(topic)], &opts)
        .await
        .ok()?;
    let resource = results.into_iter().next()?.ok()?;
    resource
        .get("max.message.bytes")?
        .value
        .as_ref()?
        .parse()
        .ok()
}

/// Create what is missing. Existing topics are left as they are and reported.
pub async fn create_missing(config: &Config, specs: &[TopicSpec]) -> Result<Vec<Report>, BusError> {
    let before = inspect(config, specs).await?;
    let missing: Vec<&TopicSpec> = before
        .iter()
        .filter(|r| r.status == Status::Missing)
        .map(|r| &r.spec)
        .collect();
    if missing.is_empty() {
        return Ok(before);
    }

    let admin = admin(config)?;
    let new_topics: Vec<NewTopic<'_>> = missing
        .iter()
        .map(|s| {
            let mut t = NewTopic::new(
                &s.name,
                s.partitions as i32,
                TopicReplication::Fixed(i32::from(s.replication_factor)),
            );
            for (k, v) in &s.config {
                t = t.set(k, v);
            }
            t
        })
        .collect();
    let opts = AdminOptions::new()
        .request_timeout(Some(config.kafka.metadata_timeout.0 * 3))
        .operation_timeout(Some(config.kafka.metadata_timeout.0 * 3));
    let results = admin
        .create_topics(new_topics.iter(), &opts)
        .await
        .map_err(|e| BusError::new(format!("creating topics: {e}")))?;

    let mut failures = Vec::new();
    let mut created = std::collections::HashSet::new();
    for r in results {
        match r {
            Ok(name) => {
                created.insert(name);
            }
            // Someone else created it a moment ago: fine.
            Err((_, RDKafkaErrorCode::TopicAlreadyExists)) => {}
            Err((name, code)) => failures.push(format!("{name}: {code}")),
        }
    }
    if !failures.is_empty() {
        return Err(BusError::new(format!(
            "could not create topics: {}",
            failures.join("; ")
        )));
    }

    let mut after = inspect(config, specs).await?;
    for r in &mut after {
        if created.contains(&r.spec.name) {
            r.status = Status::Created;
        }
    }
    Ok(after)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Mode;
    use crate::config::loader::parse_with_env;

    fn config() -> Config {
        parse_with_env(
            "version: 1\nkafka: { brokers: 'h:1' }\n\
             topics:\n  image: { partitions: 6, retention: 30m, max_message_bytes: 40MiB, config: { 'min.insync.replicas': '2' } }\n  video: {}\n\
             routes: [{ topic: image }]\nupstreams: { m: { url: 'http://h:1' } }\n",
            std::path::Path::new("t"),
            Mode::Sender,
            &|_| None,
        )
        .unwrap()
    }

    #[test]
    fn specs_cover_task_topics_then_the_completions_topic() {
        let specs = topic_specs(&config());
        let names: Vec<_> = specs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["image", "video", "request-portal.completions"]);

        let image = &specs[0];
        assert_eq!(image.partitions, 6);
        assert_eq!(image.config["retention.ms"], (30 * 60 * 1000).to_string());
        assert_eq!(
            image.config["max.message.bytes"],
            (40 * 1024 * 1024).to_string()
        );
        assert_eq!(image.config["cleanup.policy"], "delete");
        assert_eq!(
            image.config["min.insync.replicas"], "2",
            "user settings are passed on"
        );
        assert_eq!(
            image.config["segment.ms"],
            (30 * 60 * 1000).to_string(),
            "segments roll with short retention"
        );
    }

    #[test]
    fn dead_letter_topic_inherits_completion_replication() {
        let mut cfg = config();
        cfg.processor.dead_letter_topic = Some("failures".into());
        cfg.completions.replication_factor = 3;
        let dlq = topic_specs(&cfg).pop().unwrap();
        assert_eq!(dlq.name, "failures");
        assert_eq!(dlq.replication_factor, 3);
        assert_eq!(dlq.config["retention.ms"], "86400000");
    }

    #[test]
    fn long_retention_still_rolls_segments_hourly() {
        let c = properties(Dur::mins(24 * 60), Size::mib(1), &BTreeMap::new());
        assert_eq!(c["segment.ms"], "3600000");
    }

    #[test]
    fn user_config_can_override_the_defaults() {
        let extra = BTreeMap::from([("cleanup.policy".to_string(), "compact".to_string())]);
        let c = properties(Dur::mins(5), Size::mib(1), &extra);
        assert_eq!(c["cleanup.policy"], "compact");
    }

    #[test]
    fn a_too_small_message_limit_is_flagged() {
        let spec = topic_specs(&config()).remove(0);
        let report = |max| Report {
            spec: spec.clone(),
            status: Status::Exists {
                partitions: 6,
                max_message_bytes: max,
            },
        };
        assert!(
            report(Some(1_048_588))
                .warning()
                .unwrap()
                .contains("large bodies will be rejected")
        );
        assert!(report(Some(40 * 1024 * 1024)).warning().is_none());
        assert!(report(None).warning().is_none(), "unknown is not a warning");

        let few = Report {
            spec: spec.clone(),
            status: Status::Exists {
                partitions: 2,
                max_message_bytes: None,
            },
        };
        assert!(few.warning().unwrap().contains("has 2 partitions"));
    }
}
