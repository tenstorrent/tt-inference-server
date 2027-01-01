// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! `config/request-portal.yml` is what people copy, so what it says has to be
//! what it does: it loads in every mode, and its routes send each of the media
//! server's submit APIs to the topic its comments promise.
//!
//! The policy engine's example that queues these calls
//! (`policy-engine/config/examples/request-portal/`) lists the paths it sends
//! here, and has its own test of that list: a path added there needs a route
//! here.

use std::path::Path;

use http::{HeaderMap, Method};
use request_portal::config::loader::load_path_with_env;
use request_portal::config::{Config, Mode};
use request_portal::jobs::{Hit, JobRouteTable};
use request_portal::routing::RouteTable;

fn shipped(mode: Mode) -> Config {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config/request-portal.yml");
    load_path_with_env(&path, mode, &|_| None)
        .unwrap_or_else(|e| panic!("the shipped config must load in {mode:?} mode: {e}"))
}

#[test]
fn the_shipped_config_loads_in_every_mode() {
    for mode in [Mode::Sender, Mode::Processor, Mode::Both, Mode::Admin] {
        shipped(mode);
    }
}

#[test]
fn every_shipped_topic_carries_the_prefix_that_keeps_it_apart_on_a_shared_cluster() {
    let config = shipped(Mode::Both);
    let unprefixed: Vec<_> = config
        .topics
        .keys()
        .chain(std::iter::once(&config.completions.topic))
        .chain(config.jobs.iter().map(|j| &j.topic))
        .filter(|t| !t.starts_with("request-portal."))
        .collect();
    assert!(
        unprefixed.is_empty(),
        "no `request-portal.` prefix: {unprefixed:?}"
    );
}

/// The route (by name) and topic a request takes in the shipped config.
fn route_of(
    table: &RouteTable,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
) -> Option<(String, String)> {
    let mut map = HeaderMap::new();
    for (k, v) in headers {
        map.append(
            http::HeaderName::try_from(*k).unwrap(),
            http::HeaderValue::try_from(*v).unwrap(),
        );
    }
    table
        .find(&Method::from_bytes(method.as_bytes()).unwrap(), path, &map)
        .map(|r| (r.name.to_string(), r.topic.to_string()))
}

#[test]
fn the_shipped_routes_send_every_submit_api_to_its_topic_and_nothing_else() {
    let config = shipped(Mode::Sender);
    let table = RouteTable::build(&config.routes, &config.topics).expect("the routes build");
    let high = [("x-priority", "high")];
    let image = ("images", "request-portal.image");
    let video = ("videos", "request-portal.video");

    // The image and video APIs and their deprecated aliases.
    let cases = [
        ("/v1/images/generations", image),
        ("/v1/images/edits", image),
        ("/v1/images/image-to-image", image),
        ("/image/generations", image),
        ("/image/edits", image),
        ("/image/image-to-image", image),
        ("/v1/videos/generations", video),
        ("/v1/videos/generations/i2v", video),
        ("/v1/videos/generations/i2v/upload", video),
        ("/v1/videos/generations/ref2va", video),
        ("/video/generations", video),
        ("/video/generations/i2v", video),
        ("/video/generations/i2v/upload", video),
    ];
    for (path, (name, topic)) in cases {
        assert_eq!(
            route_of(&table, "POST", path, &[]),
            Some((name.into(), topic.into())),
            "POST {path}"
        );
    }
    assert_eq!(
        route_of(&table, "POST", "/v1/images/generations", &high),
        Some((
            "image-priority".into(),
            "request-portal.image-priority".into()
        )),
        "the priority header selects the priority lane"
    );

    // The generation API: the model is the only thing that says image or
    // video, so the image models are listed and the rest are videos. Any case.
    let images = [
        "/v1/generations/black-forest-labs/flux-3-image-klein",
        "/v1/generations/black-forest-labs/flux.2-klein-4b",
        "/v1/generations/ideogram-ai/ideogram-4",
        "/v1/generations/qwen/qwen-image-edit-2511",
        "/v1/generations/Black-Forest-Labs/FLUX-3-Image-Klein",
        "/v1/generations/qwen/qwen-image-edit-2511/",
    ];
    for path in images {
        assert_eq!(
            route_of(&table, "POST", path, &[]),
            Some(("generations-images".into(), "request-portal.image".into())),
            "POST {path}"
        );
        assert_eq!(
            route_of(&table, "POST", path, &high),
            Some((
                "generations-image-priority".into(),
                "request-portal.image-priority".into()
            )),
            "POST {path} with the priority header"
        );
    }
    let videos = [
        "/v1/generations/lightricks/ltx-2.3-fast",
        "/v1/generations/wan-ai/wan2.2-i2v-a14b",
        "/v1/generations/minimaxai/minimax-h3-fl2va",
        "/v1/generations/lightx2v/minimax-h3-fl2va-lightx2v",
        "/v1/generations/videorebirthai/minimax-h3-fl2va-hyperflow",
        "/v1/generations/fastvideo/minimax-h3-t2va-fasth3",
        "/v1/generations/minimaxai/minimax-h3-ref2va",
        "/v1/generations/fastvideo/minimax-h3-ref2va-fasth3-omni",
        "/v1/generations/Lightricks/LTX-2.3-Fast",
    ];
    for path in videos {
        let expected = Some(("generations-videos".into(), "request-portal.video".into()));
        assert_eq!(route_of(&table, "POST", path, &[]), expected, "POST {path}");
        assert_eq!(
            route_of(&table, "POST", path, &high),
            expected,
            "POST {path}: there is no priority lane for video"
        );
    }

    // Reading and managing a job is not submitting work: no route, so the
    // policy engine must not send it here (it would be a 404).
    for (method, path) in [
        (
            "GET",
            "/v1/generations/black-forest-labs/flux-3-image-klein",
        ),
        ("GET", "/v1/jobs/0199c2a0-0000-7000-8000-000000000001"),
        (
            "GET",
            "/v1/jobs/0199c2a0-0000-7000-8000-000000000001/content/0",
        ),
        ("DELETE", "/v1/jobs/0199c2a0-0000-7000-8000-000000000001"),
        ("GET", "/v1/videos/generations/abc123"),
        ("GET", "/v1/videos/generations/abc123/download"),
        ("POST", "/v1/generations/black-forest-labs"),
        (
            "POST",
            "/v1/generations/black-forest-labs/flux-3-image-klein/extra",
        ),
        ("POST", "/v1/chat/completions"),
    ] {
        assert_eq!(route_of(&table, method, path, &[]), None, "{method} {path}");
    }
}

/// What a request that no queue route takes is, in the shipped job routes.
fn job_of(table: &JobRouteTable, path: &str) -> Option<(String, Option<String>)> {
    table.find(path).map(|hit| match hit {
        Hit::Job(route, job) => (route.name.to_string(), Some(job.to_string())),
        Hit::List(route) => (route.name.to_string(), None),
    })
}

#[test]
fn the_shipped_job_routes_cover_the_media_servers_job_api_and_leave_the_submits_to_the_queue() {
    check_job_routes(shipped(Mode::Both));
}

#[test]
fn rabbitmq_job_calls_and_heartbeats_use_a_separate_broadcast_key() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config/rabbitmq.yml");
    for mode in [Mode::Sender, Mode::Processor, Mode::Both, Mode::Admin] {
        let config = load_path_with_env(&path, mode, &|_| None).unwrap();
        let jobs = config.jobs.as_ref().unwrap();
        assert_eq!(jobs.topic, "request-portal.jobs");
        assert!(!config.topics.contains_key(&jobs.topic));
        assert_ne!(jobs.topic, config.completions.topic);
        let routes = RouteTable::build(&config.routes, &config.topics).unwrap();
        for suffix in ["", "/i2v", "/i2v/upload", "/ref2va"] {
            let path = format!("/v1/videos/generations{suffix}");
            assert_eq!(
                route_of(&routes, "POST", &path, &[]).unwrap().1,
                "request-portal.video"
            );
        }
        check_job_routes(config);
    }
}

fn check_job_routes(config: Config) {
    let routes = RouteTable::build(&config.routes, &config.topics).expect("the routes build");
    let jobs = config
        .jobs
        .as_ref()
        .expect("the shipped config has job routes");
    assert_eq!(jobs.upstream.as_deref(), Some("media"));
    let table = JobRouteTable::build(&jobs.routes).expect("the job routes build");
    let id = "0b5c7c1e-5a0e-4a44-9d5c-3f1f0a6f2a10";

    // (method, path, job route, probe)
    let calls = [
        ("GET", format!("/v1/jobs/{id}"), "jobs"),
        ("DELETE", format!("/v1/jobs/{id}"), "jobs"),
        ("GET", format!("/v1/jobs/{id}/content/0"), "jobs"),
        ("POST", format!("/v1/jobs/{id}/cancel"), "jobs"),
        ("GET", format!("/v1/videos/generations/{id}"), "video-jobs"),
        (
            "DELETE",
            format!("/v1/videos/generations/{id}"),
            "video-jobs",
        ),
        (
            "GET",
            format!("/v1/videos/generations/{id}/download"),
            "video-jobs",
        ),
        (
            "POST",
            format!("/v1/videos/generations/{id}/cancel"),
            "video-jobs",
        ),
    ];
    for (method, path, route) in calls {
        assert_eq!(
            route_of(&routes, method, &path, &[]),
            None,
            "{method} {path} must not be queued"
        );
        assert_eq!(
            job_of(&table, &path),
            Some((route.to_string(), Some(id.to_string()))),
            "{method} {path}"
        );
    }
    assert_eq!(table.routes()[0].probe_path(id), format!("/v1/jobs/{id}"));
    assert_eq!(
        table.routes()[1].probe_path(id),
        format!("/v1/videos/generations/{id}")
    );
    for (list, route) in [("/v1/jobs", "jobs"), ("/v1/videos/jobs", "video-jobs")] {
        assert_eq!(route_of(&routes, "GET", list, &[]), None);
        assert_eq!(job_of(&table, list), Some((route.to_string(), None)));
    }

    // The submits that look like a job path are taken by a queue route first.
    for submit in [
        "/v1/videos/generations/i2v",
        "/v1/videos/generations/ref2va",
    ] {
        assert!(route_of(&routes, "POST", submit, &[]).is_some(), "{submit}");
    }
    // The old aliases have no job API.
    for path in [
        "/video/generations/x",
        "/video/jobs",
        "/v1/images/generations",
    ] {
        assert_eq!(job_of(&table, path), None, "{path}");
    }
}
