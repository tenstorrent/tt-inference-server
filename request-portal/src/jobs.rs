// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The job routes: which calls are about a job that already exists, and where
//! in the path its id is.
//!
//! An inference server keeps a job in its own memory, so a call about one has
//! to be answered by the server that accepted it. The sender does not know
//! which one that is: it sends the call to every processor, and each asks the
//! server it stands in front of.
//!
//! The paths that list jobs are checked first, across all routes, so a list
//! path is never taken for a job id; then the job paths, in file order, first
//! match wins.

use std::collections::HashSet;
use std::sync::Arc;

use crate::config::model::JobRouteConfig;
use crate::http::path;
use crate::routing::PathPattern;

/// A path the table builds or compares must already be in the form
/// [`path::normalize`] produces, or it would never equal a request's path.
fn is_normalized(literal: &str) -> bool {
    path::normalize(literal).is_ok_and(|n| n == literal)
}

/// What marks the job id in a pattern.
const JOB: &str = "{job}";

#[derive(Debug)]
pub struct JobRoute {
    /// Position in the table; stable, so per-route metrics can be a `Vec`.
    pub index: usize,
    pub name: Arc<str>,
    paths: Vec<JobPath>,
    /// The probe path around the job id.
    probe: (String, String),
    lists: Vec<String>,
}

#[derive(Debug)]
struct JobPath {
    pattern: PathPattern,
    /// Which segment of the path is the job id.
    job_at: usize,
}

/// What a request is, by its path.
#[derive(Debug)]
pub enum Hit<'a> {
    /// A call about the job with this id.
    Job(&'a JobRoute, &'a str),
    /// A call that lists the jobs of every server.
    List(&'a JobRoute),
}

impl Hit<'_> {
    pub fn route(&self) -> &JobRoute {
        match self {
            Self::Job(route, _) | Self::List(route) => route,
        }
    }
}

#[derive(Debug)]
pub struct JobRouteTable {
    routes: Vec<JobRoute>,
}

fn segments(path: &str) -> impl Iterator<Item = &str> {
    path.split('/').skip(1).filter(|s| !s.is_empty())
}

fn has_wildcard(segment: &str) -> bool {
    segment.contains(['*', '{', '}'])
}

impl JobRoute {
    /// The path that asks a server whether it holds `job`.
    pub fn probe_path(&self, job: &str) -> String {
        format!("{}{job}{}", self.probe.0, self.probe.1)
    }

    fn compile_path(pattern: &str) -> Result<JobPath, String> {
        let compiled = PathPattern::parse(pattern).map_err(|e| format!("{e:#}"))?;
        let mut at = segments(pattern)
            .enumerate()
            .filter(|(_, s)| *s == JOB)
            .map(|(i, _)| i);
        match (at.next(), at.next()) {
            (Some(job_at), None) => Ok(JobPath {
                pattern: compiled,
                job_at,
            }),
            _ => Err(format!(
                "path pattern {pattern:?} needs exactly one `{JOB}` segment"
            )),
        }
    }

    fn compile_probe(probe: &str) -> Result<(String, String), String> {
        let count = segments(probe).filter(|s| *s == JOB).count();
        let literal = segments(probe).all(|s| s == JOB || !has_wildcard(s));
        if !probe.starts_with('/') || count != 1 || !literal {
            return Err(format!(
                "probe {probe:?} must be a literal path with exactly one `{JOB}` segment, e.g. /v1/jobs/{JOB}"
            ));
        }
        if !is_normalized(&probe.replace(JOB, "x")) {
            return Err(format!("probe {probe:?} is not a normalized path"));
        }
        let (before, after) = probe.split_once(JOB).unwrap_or((probe, ""));
        Ok((before.to_string(), after.to_string()))
    }
}

fn trim_trailing_slash(path: &str) -> &str {
    if path.len() > 1 {
        path.strip_suffix('/').unwrap_or(path)
    } else {
        path
    }
}

impl JobRouteTable {
    /// Compile every job route, reporting all problems at once.
    pub fn build(configs: &[JobRouteConfig]) -> Result<Self, Vec<String>> {
        let mut problems = Vec::new();
        let mut routes = Vec::with_capacity(configs.len());
        let mut seen = HashSet::new();
        for (index, cfg) in configs.iter().enumerate() {
            let label = format!("jobs.routes[{index}] ({})", cfg.name);
            if cfg.name.trim().is_empty() {
                problems.push(format!("{label}: name must not be empty"));
            }
            if !seen.insert(cfg.name.as_str()) {
                problems.push(format!("{label}: duplicate job route name"));
            }
            if cfg.paths.is_empty() {
                problems.push(format!("{label}: needs at least one path"));
            }
            let mut paths = Vec::with_capacity(cfg.paths.len());
            for pattern in &cfg.paths {
                match JobRoute::compile_path(pattern) {
                    Ok(path) => paths.push(path),
                    Err(e) => problems.push(format!("{label}: {e}")),
                }
            }
            let probe = JobRoute::compile_probe(&cfg.probe).unwrap_or_else(|e| {
                problems.push(format!("{label}: {e}"));
                Default::default()
            });
            for list in &cfg.lists {
                if !list.starts_with('/') || has_wildcard(list) || !is_normalized(list) {
                    problems.push(format!(
                        "{label}: list path {list:?} must be a literal, normalized path"
                    ));
                }
            }
            routes.push(JobRoute {
                index,
                name: cfg.name.as_str().into(),
                paths,
                probe,
                lists: cfg
                    .lists
                    .iter()
                    .map(|l| trim_trailing_slash(l).to_string())
                    .collect(),
            });
        }
        if problems.is_empty() {
            Ok(Self { routes })
        } else {
            Err(problems)
        }
    }

    pub fn routes(&self) -> &[JobRoute] {
        &self.routes
    }

    /// What the request is. `path` must already be normalized.
    pub fn find<'a>(&'a self, path: &'a str) -> Option<Hit<'a>> {
        let trimmed = trim_trailing_slash(path);
        if let Some(route) = self
            .routes
            .iter()
            .find(|r| r.lists.iter().any(|l| l == trimmed))
        {
            return Some(Hit::List(route));
        }
        self.routes.iter().find_map(|route| {
            let hit = route.paths.iter().find(|p| p.pattern.matches(path))?;
            Some(Hit::Job(route, segments(path).nth(hit.job_at)?))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(yaml: &str) -> Result<JobRouteTable, Vec<String>> {
        let configs: Vec<JobRouteConfig> = serde_yaml_ng::from_str(yaml).unwrap();
        JobRouteTable::build(&configs)
    }

    const JOBS: &str = "
- name: jobs
  paths: ['/v1/jobs/{job}', '/v1/jobs/{job}/**']
  probe: '/v1/jobs/{job}'
  lists: ['/v1/jobs']
- name: videos
  paths: ['/v1/videos/generations/{job}', '/v1/videos/generations/{job}/**']
  probe: '/v1/videos/generations/{job}'
  lists: ['/v1/videos/jobs']
";

    fn found(t: &JobRouteTable, path: &str) -> Option<(String, Option<String>)> {
        t.find(path).map(|hit| match hit {
            Hit::Job(r, job) => (r.name.to_string(), Some(job.to_string())),
            Hit::List(r) => (r.name.to_string(), None),
        })
    }

    #[test]
    fn a_job_path_gives_its_route_and_the_job_id_wherever_the_id_is() {
        let t = table(JOBS).unwrap();
        for (path, route, job) in [
            ("/v1/jobs/abc", "jobs", "abc"),
            ("/v1/jobs/abc/", "jobs", "abc"),
            ("/v1/jobs/abc/content/0", "jobs", "abc"),
            ("/v1/jobs/abc/cancel", "jobs", "abc"),
            ("/v1/videos/generations/v-1", "videos", "v-1"),
            ("/v1/videos/generations/v-1/download", "videos", "v-1"),
        ] {
            assert_eq!(
                found(&t, path),
                Some((route.to_string(), Some(job.to_string()))),
                "{path}"
            );
        }
        assert_eq!(found(&t, "/v1/images/generations"), None);
        assert_eq!(found(&t, "/v1/videos/generations"), None);
    }

    #[test]
    fn a_list_path_is_a_list_and_never_a_job_id() {
        let t = table(
            "
- name: greedy
  paths: ['/v1/{job}']
  probe: '/v1/jobs/{job}'
- name: jobs
  paths: ['/v1/jobs/{job}']
  probe: '/v1/jobs/{job}'
  lists: ['/v1/jobs']
",
        )
        .unwrap();
        assert_eq!(found(&t, "/v1/jobs"), Some(("jobs".to_string(), None)));
        assert_eq!(found(&t, "/v1/jobs/"), Some(("jobs".to_string(), None)));
        assert_eq!(
            found(&t, "/v1/other"),
            Some(("greedy".to_string(), Some("other".to_string())))
        );
    }

    #[test]
    fn the_probe_path_is_the_probe_with_the_job_id_in_it() {
        let t =
            table("[{ name: j, paths: ['/jobs/{job}'], probe: '/v1/jobs/{job}/status' }]").unwrap();
        assert_eq!(t.routes()[0].probe_path("abc"), "/v1/jobs/abc/status");
    }

    #[test]
    fn every_problem_of_the_job_routes_is_reported() {
        let problems = table(
            "
- name: a
  paths: ['/v1/jobs/*', '/v1/{job}/x/{job}', '/v1/jobs/{job}']
  probe: '/v1/jobs/{job}/{other}'
  lists: ['/v1/*']
- name: a
  paths: ['/v1/jobs/{job}']
  probe: '/v1/jobs'
- name: b
  paths: []
  probe: '/v1//jobs/{job}'
",
        )
        .unwrap_err()
        .join("\n");
        for expected in [
            "\"/v1/jobs/*\" needs exactly one `{job}` segment",
            "\"/v1/{job}/x/{job}\" needs exactly one `{job}` segment",
            "probe \"/v1/jobs/{job}/{other}\" must be a literal path",
            "list path \"/v1/*\" must be a literal",
            "duplicate job route name",
            "probe \"/v1/jobs\" must be a literal path",
            "needs at least one path",
            "probe \"/v1//jobs/{job}\" is not a normalized path",
        ] {
            assert!(problems.contains(expected), "{expected}\n---\n{problems}");
        }
    }
}
