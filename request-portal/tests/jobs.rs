// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Calls about a job that exists: the sender sends them to every processor,
//! each processor asks the inference server it stands in front of, and the
//! one that holds the job answers. One sender, several processors with a mock
//! inference server each, on the in-process bus.

mod common;

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use common::{Answer, MockInference, Reply, Seen, send};
use http::{Method, StatusCode};
use request_portal::bus::Bus;
use request_portal::bus::memory::MemoryBus;
use request_portal::config::Mode;
use request_portal::config::loader::parse_with_env;
use request_portal::config::model::Config;
use request_portal::http::server::{self, ServeOptions};
use request_portal::lifecycle::wait_stop;
use request_portal::observability::metrics::Metrics;
use request_portal::processor::Processor;
use request_portal::sender::{self, Started};
use tokio::sync::watch;
use tokio::task::JoinHandle;

/// An inference server with the job API of the media server, holding `jobs`.
async fn job_api(name: &'static str, jobs: &[&str]) -> MockInference {
    let jobs: Arc<Mutex<BTreeSet<String>>> =
        Arc::new(Mutex::new(jobs.iter().map(|j| j.to_string()).collect()));
    MockInference::start(move |req: &Seen| {
        let path = req.target.split('?').next().unwrap_or_default();
        let path = path.strip_suffix('/').unwrap_or(path);
        let mut jobs = jobs.lock().unwrap();
        if path == "/v1/jobs" {
            let items: Vec<String> = jobs
                .iter()
                .map(|j| format!(r#"{{"id":"{j}",  "server":"{name}"}}"#))
                .collect();
            return Answer::ok(format!("[{}]", items.join(" , ")));
        }
        let mut parts = path.trim_start_matches("/v1/jobs/").split('/');
        let id = parts.next().unwrap_or_default().to_string();
        if !path.starts_with("/v1/jobs/") || !jobs.contains(&id) {
            return Answer::status(
                404,
                format!(r#"{{"detail":"Job not found","server":"{name}"}}"#),
            );
        }
        match (req.method.as_str(), parts.next(), parts.next()) {
            ("GET", None, _) => Answer::ok(format!(r#"{{"id":"{id}","server":"{name}"}}"#)),
            ("DELETE", None, _) => {
                jobs.remove(&id);
                Answer::ok(format!(r#"{{"deleted":"{id}","server":"{name}"}}"#))
            }
            ("POST", Some("cancel"), _) => {
                Answer::ok(format!(r#"{{"cancelled":"{id}","server":"{name}"}}"#))
            }
            ("GET", Some("content"), Some("0")) => {
                let range = req
                    .headers
                    .get("range")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("none");
                let mut video = Answer::ok(format!("video of {id} from {name}"));
                video.headers = vec![("content-type".into(), "video/mp4".into())];
                video.header("x-range-seen", range)
            }
            ("GET", Some("content"), Some(_)) => {
                Answer::status(404, r#"{"detail":"Job has 1 outputs"}"#)
            }
            _ => Answer::status(405, r#"{"detail":"Method Not Allowed"}"#),
        }
    })
    .await
}

const JOBS: &str = "
  upstream: media
  heartbeat: 50ms
  processor_timeout: 250ms
  departure_grace: 900ms
  timeout: 3s
  routes:
    - name: jobs
      paths: ['/v1/jobs/{job}', '/v1/jobs/{job}/content/{index}', '/v1/jobs/{job}/cancel']
      probe: '/v1/jobs/{job}'
      lists: ['/v1/jobs']
    - name: video-jobs
      paths: ['/v1/videos/generations/{job}']
      probe: '/v1/videos/generations/{job}'
";

fn config(upstream: &str, jobs: &str) -> Config {
    let yaml = format!(
        "version: 1
rabbitmq: {{ url_env: TEST_AMQP_URL, exchange: test }}
topics: {{ video: {{ upstream: media, concurrency: 1 }} }}
routes:
  - match: {{ method: POST, path: ['/v1/generations/**', '/v1/videos/generations/i2v'] }}
    topic: video
upstreams: {{ media: {{ url: '{upstream}' }} }}
sender: {{ request_timeout: 10s, admin_listen: null }}
processor: {{ admin_listen: null, graceful_shutdown: 2s }}
jobs: {jobs}"
    );
    parse_with_env(&yaml, Path::new("test.yml"), Mode::Both, &|_| None)
        .unwrap_or_else(|e| panic!("bad test config: {e}\n{yaml}"))
}

/// One sender and one processor per inference server.
struct Fleet {
    base: String,
    bus: MemoryBus,
    metrics: Metrics,
    jobs: String,
    servers: Vec<MockInference>,
    processors: Vec<(watch::Sender<bool>, JoinHandle<anyhow::Result<()>>)>,
    stop: watch::Sender<bool>,
    tasks: Vec<JoinHandle<()>>,
}

impl Fleet {
    async fn start(servers: Vec<MockInference>) -> Self {
        Self::start_with(servers, JOBS).await
    }

    async fn start_with(servers: Vec<MockInference>, jobs: &str) -> Self {
        Self::grouped(servers.into_iter().map(|s| vec![s]).collect(), jobs).await
    }

    async fn grouped(groups: Vec<Vec<MockInference>>, jobs: &str) -> Self {
        let sender_config = config("http://127.0.0.1:9", jobs);
        let bus = MemoryBus::new(&sender_config.completions.topic);
        let metrics = Metrics::new("test");
        let Started {
            sender,
            completions,
            presence,
        } = sender::start(&sender_config, &bus, &metrics, "test-sender")
            .await
            .unwrap();
        let (stop, rx) = watch::channel(false);
        let mut tasks = vec![
            tokio::spawn(sender::pump(sender.clone(), completions, rx.clone())),
            tokio::spawn(sender::pump_presence(
                sender.clone(),
                presence.expect("the config has a jobs section"),
                rx.clone(),
            )),
        ];
        let listener = server::bind("127.0.0.1:0".parse().unwrap(), false).unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tasks.push(tokio::spawn(async move {
            let _ = server::serve(
                sender,
                listener,
                ServeOptions {
                    header_read_timeout: Duration::from_secs(5),
                    max_header_bytes: 64 * 1024,
                    graceful_shutdown: Duration::from_secs(1),
                },
                wait_stop(rx),
            )
            .await;
        }));
        let mut fleet = Self {
            base,
            bus,
            metrics,
            jobs: jobs.to_string(),
            servers: Vec::new(),
            processors: Vec::new(),
            stop,
            tasks,
        };
        for group in groups {
            fleet.add_group(group).await;
        }
        let n = fleet.processors.len() as f64;
        fleet
            .until("the sender has heard from every processor", |f| {
                f.metric("portal_sender_processors") == n
            })
            .await;
        // Past the time in which the sender may still be missing a processor.
        tokio::time::sleep(Duration::from_millis(120)).await;
        fleet
    }

    /// One more inference server, with its processor.
    async fn add(&mut self, server: MockInference) {
        self.add_group(vec![server]).await;
    }

    async fn add_group(&mut self, group: Vec<MockInference>) {
        let mut cfg = config(&group[0].url(), &self.jobs);
        cfg.upstreams.get_mut("media").unwrap().additional_urls =
            group.iter().skip(1).map(|s| s.url()).collect();
        let name = format!("processor-{}", self.processors.len());
        let bus: Arc<dyn Bus> = Arc::new(self.bus.clone());
        let processor = Processor::start(&cfg, bus, &self.metrics, &name, None)
            .await
            .unwrap();
        let (stop, rx) = watch::channel(false);
        self.processors
            .push((stop, tokio::spawn(async move { processor.run(rx).await })));
        self.servers.extend(group);
    }

    /// The processor in front of server `i` goes away.
    async fn stop_processor(&mut self, i: usize) {
        let _ = self.processors[i].0.send(true);
        (&mut self.processors[i].1).await.unwrap().unwrap();
    }

    async fn call(&self, method: &str, target: &str, headers: &[(&str, &str)]) -> Reply {
        send(&self.base, method, target, headers, Bytes::new()).await
    }

    async fn get(&self, target: &str) -> Reply {
        self.call("GET", target, &[]).await
    }

    fn metric(&self, series: &str) -> f64 {
        self.metrics
            .render()
            .lines()
            .find_map(|l| l.strip_prefix(series)?.trim().parse().ok())
            .unwrap_or(0.0)
    }

    async fn until(&self, what: &str, cond: impl Fn(&Self) -> bool) {
        for _ in 0..400 {
            if cond(self) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("timed out waiting for: {what}\n{}", self.metrics.render());
    }
}

impl Drop for Fleet {
    fn drop(&mut self) {
        let _ = self.stop.send(true);
        for (stop, task) in &self.processors {
            let _ = stop.send(true);
            task.abort();
        }
        for t in &self.tasks {
            t.abort();
        }
    }
}

fn code(reply: &Reply) -> String {
    reply.json()["error"]["code"]
        .as_str()
        .unwrap_or_default()
        .to_string()
}

fn calls(server: &MockInference) -> Vec<String> {
    server
        .seen()
        .iter()
        .map(|s| format!("{} {}", s.method, s.target))
        .collect()
}

async fn two_centers() -> Fleet {
    Fleet::grouped(
        vec![
            vec![job_api("a", &["a"]).await, job_api("b", &["b"]).await],
            vec![job_api("c", &["c"]).await, job_api("d", &["d"]).await],
        ],
        JOBS,
    )
    .await
}

#[tokio::test]
async fn dc_two_processors_find_four_owners_and_target_repeat_polls() {
    let f = two_centers().await;
    assert_eq!(f.metric("portal_sender_processors"), 2.0);
    for id in ["a", "b", "c", "d"] {
        assert_eq!(f.get(&format!("/v1/jobs/{id}")).await.json()["server"], id);
    }
    assert_eq!(f.get("/v1/jobs/absent").await.status, StatusCode::NOT_FOUND);
    let before: Vec<_> = f.servers.iter().map(|s| s.calls()).collect();
    for _ in 0..3 {
        assert_eq!(f.get("/v1/jobs/d").await.json()["server"], "d");
    }
    for (i, s) in f.servers.iter().enumerate() {
        assert_eq!(s.calls() - before[i], if i == 3 { 3 } else { 0 });
    }
}

#[tokio::test]
async fn rabbit_cached_operations_recheck_only_the_local_owner() {
    let f = Fleet::grouped(
        vec![
            vec![job_api("a", &["a"]).await, job_api("b", &["b"]).await],
            vec![job_api("c", &["c"]).await],
        ],
        JOBS,
    )
    .await;
    assert_eq!(f.get("/v1/jobs/b").await.json()["server"], "b");
    let job_calls = |server: &MockInference| {
        calls(server)
            .into_iter()
            .filter(|c| c.contains("/v1/jobs/"))
            .collect::<Vec<_>>()
    };
    f.until("remote discovery", |f| !job_calls(&f.servers[2]).is_empty())
        .await;
    assert_eq!(
        f.get("/v1/jobs/b/content/0").await.text(),
        "video of b from b"
    );
    assert_eq!(
        f.call("POST", "/v1/jobs/b/cancel", &[]).await.json()["server"],
        "b"
    );
    assert_eq!(
        f.call("DELETE", "/v1/jobs/b", &[]).await.json()["deleted"],
        "b"
    );
    assert_eq!(job_calls(&f.servers[2]), ["GET /v1/jobs/b"]);
    // Local discovery may cancel its outstanding GET to a when b answers.
    assert!(job_calls(&f.servers[0]).len() <= 1);
    assert_eq!(
        job_calls(&f.servers[1]),
        [
            "GET /v1/jobs/b",
            "GET /v1/jobs/b",
            "GET /v1/jobs/b/content/0",
            "GET /v1/jobs/b",
            "POST /v1/jobs/b/cancel",
            "GET /v1/jobs/b",
            "DELETE /v1/jobs/b"
        ]
    );
}

#[tokio::test]
async fn rabbit_failed_cancel_after_positive_probe_is_not_broadcast_again() {
    let owner = MockInference::start(|req| {
        if req.method == "POST" {
            Answer::status(503, "unknown result")
        } else if req.target == "/v1/jobs/b" {
            Answer::ok("found")
        } else {
            Answer::status(404, "missing")
        }
    })
    .await;
    let f = Fleet::grouped(vec![vec![owner], vec![job_api("c", &["c"]).await]], JOBS).await;
    assert_eq!(f.get("/v1/jobs/b").await.status, StatusCode::OK);
    let result = f.call("POST", "/v1/jobs/b/cancel", &[]).await;
    assert_eq!(result.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(result.text(), "unknown result");
    assert_eq!(
        calls(&f.servers[0])
            .iter()
            .filter(|c| c.starts_with("POST "))
            .count(),
        1
    );
}

#[tokio::test]
async fn dc_lists_downloads_and_mutations_reach_the_right_members() {
    let f = two_centers().await;
    let list = f.get("/v1/jobs").await.json();
    assert_eq!(list.as_array().unwrap().len(), 4);
    assert_eq!(
        f.get("/v1/jobs/b/content/0").await.text(),
        "video of b from b"
    );
    assert_eq!(
        f.call("POST", "/v1/jobs/b/cancel", &[]).await.json()["server"],
        "b"
    );
    assert_eq!(
        f.call("DELETE", "/v1/jobs/b", &[]).await.json()["deleted"],
        "b"
    );
    assert_eq!(f.get("/v1/jobs/b").await.status, StatusCode::NOT_FOUND);
    for i in [0, 2, 3] {
        assert!(
            f.servers[i]
                .seen()
                .iter()
                .all(|r| r.method == "GET" && !r.target.contains("content"))
        );
    }
}

#[tokio::test]
async fn dc_failed_member_does_not_create_a_false_404() {
    let down = MockInference::start(|_: &Seen| Answer::status(503, "down")).await;
    let f = Fleet::grouped(vec![vec![job_api("a", &["a"]).await, down]], JOBS).await;
    assert_eq!(
        f.get("/v1/jobs/absent").await.status,
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(f.get("/v1/jobs/a").await.status, StatusCode::OK);
    let list = f.get("/v1/jobs").await;
    assert_eq!(list.header("x-portal-list-incomplete"), "1");
    assert_eq!(list.json().as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn dc_submissions_follow_capacity_on_each_local_server() {
    let available = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let server = |index| {
        let ready = available.clone();
        MockInference::with_probes(move |req| {
            if req.target == "/tt-liveness" {
                return Answer::ok(serde_json::json!({
                    "model_ready": true,
                    "queue_size": usize::from(ready.load(std::sync::atomic::Ordering::SeqCst) != index)
                }).to_string());
            }
            assert_eq!(ready.load(std::sync::atomic::Ordering::SeqCst), index);
            ready.store(1 - index, std::sync::atomic::Ordering::SeqCst);
            Answer::status(202, "accepted")
        })
    };
    let f = Fleet::grouped(vec![vec![server(0).await, server(1).await]], JOBS).await;
    for _ in 0..4 {
        assert_eq!(
            f.call("POST", "/v1/generations/demo/video", &[])
                .await
                .status,
            StatusCode::ACCEPTED
        );
    }
    for server in &f.servers {
        assert_eq!(
            server
                .seen()
                .iter()
                .filter(|r| r.target != "/tt-liveness")
                .count(),
            2
        );
    }
}

async fn three() -> Fleet {
    Fleet::start(vec![
        job_api("a", &["job-a"]).await,
        job_api("b", &["job-b", "job-b2"]).await,
        job_api("c", &["job-c"]).await,
    ])
    .await
}

#[tokio::test]
async fn repeated_polls_only_query_the_owner_and_read_fresh_status() {
    let f = three().await;
    for _ in 0..4 {
        assert_eq!(f.get("/v1/jobs/job-b").await.json()["server"], "b");
    }
    f.until("initial broadcast", |f| {
        f.servers[0].calls() >= 1 && f.servers[2].calls() >= 1
    })
    .await;
    assert_eq!(f.servers[0].calls(), 1);
    assert_eq!(f.servers[1].calls(), 4);
    assert_eq!(f.servers[2].calls(), 1);
}

#[tokio::test]
async fn stale_owner_triggers_rediscovery_and_replacement() {
    let f = three().await;
    let path = "/v1/jobs/job-a";
    assert_eq!(f.get(path).await.json()["server"], "a");
    assert_eq!(f.call("DELETE", path, &[]).await.status, StatusCode::OK);
    let mut f = f;
    f.add(job_api("new", &["job-a"]).await).await;
    f.until("new processor", |f| {
        f.metric("portal_sender_processors") == 4.0
    })
    .await;
    assert_eq!(f.get(path).await.json()["server"], "new");
    let calls = f.servers[0].calls();
    assert_eq!(f.get(path).await.json()["server"], "new");
    assert_eq!(f.servers[0].calls(), calls);
}

#[tokio::test]
async fn zero_capacity_broadcasts_every_poll() {
    let f = Fleet::start_with(
        vec![job_api("a", &["a"]).await, job_api("b", &[]).await],
        &format!("{JOBS}  owner_cache_capacity: 0\n"),
    )
    .await;
    for _ in 0..3 {
        assert_eq!(f.get("/v1/jobs/a").await.status, StatusCode::OK);
    }
    f.until("three probes", |f| f.servers[1].calls() == 3).await;
}

#[tokio::test]
async fn a_job_call_is_answered_by_the_server_that_holds_the_job() {
    let f = three().await;
    for (job, server) in [
        ("job-a", "a"),
        ("job-b", "b"),
        ("job-b2", "b"),
        ("job-c", "c"),
    ] {
        let r = f.get(&format!("/v1/jobs/{job}")).await;
        assert_eq!(r.status, StatusCode::OK, "{job}: {}", r.text());
        assert_eq!(r.json()["server"], server, "{job}");
        assert_eq!(r.json()["id"], job);
    }
    // The status call is itself the question: each server is asked once.
    assert_eq!(calls(&f.servers[0])[0], "GET /v1/jobs/job-a");
    assert_eq!(f.servers[0].calls(), 4);
    assert_eq!(
        f.metric("portal_sender_job_calls_total{result=\"owner\",route=\"jobs\"}"),
        4.0
    );
    assert_eq!(
        f.metric("portal_sender_requests_total{class=\"2xx\",route=\"jobs\"}"),
        4.0
    );
}

#[tokio::test]
async fn a_call_that_changes_a_job_reaches_only_its_owner() {
    let f = three().await;
    let r = f.call("POST", "/v1/jobs/job-b/cancel", &[]).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_eq!(r.json()["cancelled"], "job-b");
    assert_eq!(r.json()["server"], "b");

    let r = f.call("DELETE", "/v1/jobs/job-b", &[]).await;
    assert_eq!(r.json()["deleted"], "job-b");

    // The others were only asked whether they have the job.
    for other in [&f.servers[0], &f.servers[2]] {
        assert_eq!(
            calls(other),
            ["GET /v1/jobs/job-b", "GET /v1/jobs/job-b"],
            "a server that does not hold the job must never get the call itself"
        );
    }
    assert_eq!(
        calls(&f.servers[1]),
        [
            "GET /v1/jobs/job-b",
            "POST /v1/jobs/job-b/cancel",
            "GET /v1/jobs/job-b",
            "DELETE /v1/jobs/job-b"
        ]
    );

    let gone = f.get("/v1/jobs/job-b").await;
    assert_eq!(gone.status, StatusCode::NOT_FOUND);
    assert_eq!(gone.json()["detail"], "Job not found");
}

#[tokio::test]
async fn a_download_is_the_owners_bytes_and_a_range_goes_to_the_owner_only() {
    let f = three().await;
    let r = f
        .call(
            "GET",
            "/v1/jobs/job-c/content/0?x=1",
            &[("range", "bytes=0-9"), ("if-none-match", "\"e\"")],
        )
        .await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(r.text(), "video of job-c from c");
    assert_eq!(r.header("content-type"), "video/mp4");
    assert_eq!(r.header("x-range-seen"), "bytes=0-9");

    let owner = f.servers[2].seen();
    assert_eq!(owner[0].target, "/v1/jobs/job-c", "the probe has no query");
    assert!(owner[0].headers.get("range").is_none(), "nor a range");
    assert!(owner[0].headers.get("if-none-match").is_none());
    assert_eq!(owner[1].target, "/v1/jobs/job-c/content/0?x=1");
    assert_eq!(owner[1].headers["range"], "bytes=0-9");
    assert_eq!(f.servers[0].calls(), 1, "the others get the probe only");
}

#[tokio::test]
async fn the_owners_own_error_is_passed_on() {
    let f = three().await;
    let r = f.get("/v1/jobs/job-a/content/1").await;
    assert_eq!(r.status, StatusCode::NOT_FOUND);
    assert_eq!(r.json()["detail"], "Job has 1 outputs");
    assert_eq!(
        f.metric("portal_sender_job_calls_total{result=\"owner\",route=\"jobs\"}"),
        1.0
    );
}

#[tokio::test]
async fn a_job_nobody_has_is_a_servers_404_once_every_processor_said_so() {
    let f = three().await;
    let r = f.get("/v1/jobs/nope").await;
    assert_eq!(r.status, StatusCode::NOT_FOUND);
    assert_eq!(r.json()["detail"], "Job not found");
    for server in &f.servers {
        assert_eq!(calls(server), ["GET /v1/jobs/nope"]);
    }
    assert_eq!(
        f.metric("portal_sender_job_calls_total{result=\"not_found\",route=\"jobs\"}"),
        1.0
    );

    let long = "x".repeat(200);
    let r = f.get(&format!("/v1/jobs/{long}")).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND);
    assert_eq!(
        f.servers[0].calls(),
        1,
        "an id that long is not asked about"
    );
}

#[tokio::test]
async fn a_processor_that_went_away_makes_a_missing_job_503_until_the_grace_time_is_over() {
    let mut f = three().await;
    f.stop_processor(2).await;

    // Not noticed yet: the call waits for it, then cannot say.
    let r = f.get("/v1/jobs/job-c").await;
    assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(code(&r), "owner_unknown");
    assert_eq!(r.header("retry-after"), "2");

    f.until("the sender notices the processor is gone", |f| {
        f.metric("portal_sender_processors") == 2.0
    })
    .await;
    assert_eq!(code(&f.get("/v1/jobs/job-c").await), "owner_unknown");
    assert_eq!(code(&f.get("/v1/jobs/nope").await), "owner_unknown");
    // A job on a server that is there is not affected.
    assert_eq!(f.get("/v1/jobs/job-a").await.json()["server"], "a");

    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert_eq!(f.get("/v1/jobs/job-c").await.status, StatusCode::NOT_FOUND);
    assert_eq!(f.get("/v1/jobs/job-a").await.status, StatusCode::OK);
}

#[tokio::test]
async fn a_server_that_cannot_say_makes_the_owner_unknown() {
    let broken = MockInference::start(|_| Answer::status(500, "boom")).await;
    let f = Fleet::start(vec![job_api("a", &["job-a"]).await, broken]).await;
    let r = f.get("/v1/jobs/nope").await;
    assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(code(&r), "owner_unknown");
    assert_eq!(f.get("/v1/jobs/job-a").await.status, StatusCode::OK);
    assert_eq!(
        f.metric("portal_sender_job_calls_total{result=\"unknown\",route=\"jobs\"}"),
        1.0
    );
}

#[tokio::test]
async fn dc_replays_owner_responses_before_and_after_cache_population() {
    for status in [200, 304, 307, 412, 416] {
        let denied = MockInference::start(|_| Answer::status(403, "denied")).await;
        let owner = MockInference::start(move |_| {
            Answer::status(status, "").delay(Duration::from_millis(10))
        })
        .await;
        let f = Fleet::grouped(vec![vec![denied, owner]], JOBS).await;
        for _ in 0..2 {
            let r = f
                .call("GET", "/v1/jobs/job-b", &[("if-none-match", "\"one\"")])
                .await;
            assert_eq!(r.status.as_u16(), status);
        }
        assert_eq!(f.servers[0].calls(), 1);
        assert_eq!(f.servers[1].calls(), 2);
    }
}

#[tokio::test]
async fn a_fast_denial_cannot_mask_the_owner() {
    let denied = MockInference::start(|_| Answer::status(403, "denied")).await;
    let owner =
        MockInference::start(|_| Answer::status(200, "mine").delay(Duration::from_millis(50)))
            .await;
    let f = Fleet::start(vec![denied, owner]).await;
    assert_eq!(f.get("/v1/jobs/job-a").await.status, StatusCode::OK);
}

#[tokio::test]
async fn a_direct_poll_replays_the_owners_redirect_or_conditional_response() {
    for (status, name, value) in [
        (304, "if-none-match", "\"one\""),
        (307, "accept", "application/json"),
        (412, "if-match", "\"stale\""),
        (416, "range", "bytes=999-"),
    ] {
        let owner = MockInference::start(move |_| Answer::status(status, "")).await;
        let f = Fleet::start(vec![job_api("a", &[]).await, owner]).await;
        let r = f.call("GET", "/v1/jobs/job-b", &[(name, value)]).await;
        assert_eq!(r.status.as_u16(), status);
    }
}

#[tokio::test]
async fn a_wrong_key_gets_the_servers_401() {
    let locked =
        || MockInference::start(|_| Answer::status(401, r#"{"detail":"Invalid API key"}"#));
    let f = Fleet::start(vec![locked().await, locked().await]).await;
    for target in ["/v1/jobs/job-a", "/v1/jobs/job-a/content/0", "/v1/jobs"] {
        let r = f.get(target).await;
        assert_eq!(r.status, StatusCode::UNAUTHORIZED, "{target}");
        assert_eq!(r.json()["detail"], "Invalid API key");
    }
}

#[tokio::test]
async fn without_a_processor_a_job_call_is_503() {
    let f = Fleet::start(Vec::new()).await;
    let r = f.get("/v1/jobs/job-a").await;
    assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(code(&r), "no_processors");
    assert_eq!(code(&f.get("/v1/jobs").await), "no_processors");
}

#[tokio::test]
async fn a_list_is_every_servers_list_joined_byte_for_byte() {
    let f = three().await;
    let r = f.get("/v1/jobs?limit=5").await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(r.header("content-type"), "application/json");
    assert!(r.headers.get("x-portal-list-incomplete").is_none());
    let text = r.text();
    // Odd spacing that a re-serialization would not keep.
    assert!(
        text.contains(r#"{"id":"job-b",  "server":"b"},{"id":"job-b2",  "server":"b"}"#),
        "{text}"
    );
    let mut ids: Vec<String> = r
        .json()
        .as_array()
        .unwrap()
        .iter()
        .map(|j| j["id"].as_str().unwrap().to_string())
        .collect();
    ids.sort();
    assert_eq!(ids, ["job-a", "job-b", "job-b2", "job-c"]);
    for server in &f.servers {
        assert_eq!(calls(server), ["GET /v1/jobs?limit=5"]);
    }
    // A trailing slash is the same list, and a list can only be read.
    assert_eq!(f.get("/v1/jobs/").await.status, StatusCode::OK);
    let r = f.call("DELETE", "/v1/jobs", &[]).await;
    assert_eq!(r.status, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(r.header("allow"), "GET");
}

#[tokio::test]
async fn a_list_with_a_server_missing_is_the_rest_and_says_how_many_are_missing() {
    let broken = || MockInference::start(|_| Answer::status(500, "boom"));
    let f = Fleet::start(vec![job_api("a", &["job-a"]).await, broken().await]).await;
    let r = f.get("/v1/jobs").await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(r.text(), r#"[{"id":"job-a",  "server":"a"}]"#);
    assert_eq!(r.header("x-portal-list-incomplete"), "1");
    assert_eq!(
        f.metric("portal_sender_job_calls_total{result=\"partial_list\",route=\"jobs\"}"),
        1.0
    );

    let f = Fleet::start(vec![broken().await, broken().await]).await;
    let r = f.get("/v1/jobs").await;
    assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(code(&r), "servers_unavailable");
}

#[tokio::test]
async fn a_list_stays_incomplete_until_the_departure_grace_time_is_over() {
    let mut f = three().await;
    f.stop_processor(1).await;
    let r = f.get("/v1/jobs").await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(r.json().as_array().unwrap().len(), 2);
    assert_eq!(r.header("x-portal-list-incomplete"), "1");

    f.until("the sender notices the processor is gone", |f| {
        f.metric("portal_sender_processors") == 2.0
    })
    .await;
    assert_eq!(
        f.get("/v1/jobs").await.header("x-portal-list-incomplete"),
        "1"
    );

    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert!(
        f.get("/v1/jobs")
            .await
            .headers
            .get("x-portal-list-incomplete")
            .is_none()
    );
}

#[tokio::test]
async fn a_submit_shaped_like_a_job_path_is_queued_not_asked_about() {
    let echo = || MockInference::start(|req| Answer::ok(format!("{} {}", req.method, req.target)));
    let f = Fleet::start(vec![echo().await, echo().await]).await;
    let r = send(&f.base, "POST", "/v1/videos/generations/i2v", &[], "{}").await;
    assert_eq!(r.text(), "POST /v1/videos/generations/i2v");
    assert_eq!(
        f.servers.iter().map(MockInference::calls).sum::<usize>(),
        1,
        "one server ran it, and nobody was probed"
    );
    // The same path read is a call about a job.
    let r = f.get("/v1/videos/generations/i2v").await;
    assert_eq!(r.text(), "GET /v1/videos/generations/i2v");
    assert_eq!(f.servers.iter().map(MockInference::calls).sum::<usize>(), 3);
}

#[tokio::test]
async fn a_status_poll_does_not_wait_behind_the_generation_it_asks_about() {
    let slow = MockInference::start(|req: &Seen| {
        if req.method == Method::POST {
            Answer::ok(r#"{"id":"job-a"}"#).delay(Duration::from_millis(800))
        } else {
            Answer::ok(r#"{"id":"job-a","status":"in_progress"}"#)
        }
    })
    .await;
    let f = Fleet::start(vec![slow]).await;
    let base = f.base.clone();
    let submit =
        tokio::spawn(
            async move { send(&base, "POST", "/v1/generations/org/model", &[], "{}").await },
        );
    f.until("the generation is running", |f| f.servers[0].calls() == 1)
        .await;

    let started = std::time::Instant::now();
    let r = f.get("/v1/jobs/job-a").await;
    assert_eq!(r.json()["status"], "in_progress");
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "the poll took {:?}: it waited for the topic's only slot",
        started.elapsed()
    );
    assert_eq!(submit.await.unwrap().status, StatusCode::OK);
}

#[tokio::test]
async fn a_sender_that_just_started_does_not_say_not_found_yet() {
    let slow_start = JOBS
        .replace("heartbeat: 50ms", "heartbeat: 700ms")
        .replace("processor_timeout: 250ms", "processor_timeout: 3s");
    let f = Fleet::start_with(vec![job_api("a", &["job-a"]).await], &slow_start).await;
    // It has heard from the one processor, but not for long enough to know
    // that there is no other.
    assert_eq!(code(&f.get("/v1/jobs/nope").await), "owner_unknown");
    assert_eq!(f.get("/v1/jobs/job-a").await.status, StatusCode::OK);
    assert_eq!(
        f.get("/v1/jobs").await.header("x-portal-list-incomplete"),
        "1"
    );

    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert_eq!(f.get("/v1/jobs/nope").await.status, StatusCode::NOT_FOUND);
    assert!(
        f.get("/v1/jobs")
            .await
            .headers
            .get("x-portal-list-incomplete")
            .is_none()
    );
}

#[tokio::test]
async fn a_server_that_joins_later_is_asked_too() {
    let mut f = Fleet::start(vec![job_api("a", &["job-a"]).await]).await;
    assert_eq!(f.get("/v1/jobs/job-z").await.status, StatusCode::NOT_FOUND);
    f.add(job_api("z", &["job-z"]).await).await;
    f.until("the sender has heard from the new processor", |f| {
        f.metric("portal_sender_processors") == 2.0
    })
    .await;
    assert_eq!(f.get("/v1/jobs/job-z").await.json()["server"], "z");
    assert_eq!(f.get("/v1/jobs").await.json().as_array().unwrap().len(), 2);
}

#[tokio::test]
async fn a_job_path_without_a_jobs_section_has_no_route() {
    let h = common::Harness::builder()
        .routes("[ { match: { method: POST }, topic: image } ]")
        .start()
        .await;
    let r = h.request("GET", "/v1/jobs/job-a", &[], Bytes::new()).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn cold_sender_requires_configured_processors_even_if_never_seen() {
    let jobs = format!("\n  expected_processors: [processor-0, processor-1]\n{JOBS}");
    let mut f = Fleet::start_with(vec![job_api("a", &["a"]).await], &jobs).await;
    assert_eq!(f.get("/v1/jobs/a").await.status, StatusCode::OK);
    assert_eq!(code(&f.get("/v1/jobs/b").await), "owner_unknown");
    assert_eq!(
        f.get("/v1/jobs").await.header("x-portal-list-incomplete"),
        "1"
    );
    f.add(job_api("b", &["b"]).await).await;
    f.until("second processor joins", |f| {
        f.metric("portal_sender_processors") == 2.0
    })
    .await;
    assert_eq!(f.get("/v1/jobs/absent").await.status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn sender_caps_aggregate_list_and_marks_omitted_reply() {
    let jobs = format!("\n  max_list_bytes: 5\n{JOBS}");
    let server = || MockInference::start(|_| Answer::ok("[123]"));
    let f = Fleet::start_with(vec![server().await, server().await], &jobs).await;
    let list = f.get("/v1/jobs").await;
    assert_eq!(list.header("x-portal-list-incomplete"), "1");
    assert_eq!(list.text(), "[123]");
}

#[tokio::test]
async fn a_server_that_refuses_probes_leaves_the_submission_for_a_ready_worker() {
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let mut down = MockInference::start(|_| Answer::status(500, "unreachable")).await;
    down.addr = socket.local_addr().unwrap();
    let up = MockInference::start(|_| Answer::status(202, "accepted")).await;
    let f = Fleet::grouped(vec![vec![down, up]], JOBS).await;
    let response = f.call("POST", "/v1/generations/demo/video", &[]).await;
    assert_eq!(response.status, StatusCode::ACCEPTED);
    assert_eq!(f.servers[1].calls(), 1);
}
