// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Streaming: responses flow chunk by chunk (SSE, MJPEG, large files) without
//! being buffered, stalled or abandoned streams are cleaned up, and
//! post-processors can transform a stream in flight.

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use policy_engine::Registry;
use policy_engine::prelude::*;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[tokio::test]
async fn sse_events_arrive_as_they_are_produced() {
    let h = Harness::builder().start().await;
    let start = Instant::now();
    let (status, headers, body) = call_streaming(h.addr, "GET", "/sse?n=5&ms=120", &[]).await;
    assert_eq!(status, 200);
    assert_eq!(headers["content-type"], "text/event-stream");

    let chunks = timed_chunks(body, start).await;
    let text: String = chunks
        .iter()
        .map(|(_, b)| String::from_utf8_lossy(b).into_owned())
        .collect();
    assert_eq!(
        text,
        "data: event-0\n\ndata: event-1\n\ndata: event-2\n\ndata: event-3\n\ndata: event-4\n\n"
    );

    assert_eq!(chunks.len(), 5, "each event is its own chunk");
    // If the engine buffered the stream, every event would arrive together. They
    // must instead be spread over the time the upstream took to produce them.
    let spread = chunks[4].0 - chunks[0].0;
    assert!(
        spread >= Duration::from_millis(4 * 120 - 80),
        "events arrived bunched together: spread {spread:?}"
    );
    for pair in chunks.windows(2) {
        let gap = pair[1].0 - pair[0].0;
        assert!(
            gap >= Duration::from_millis(60),
            "events were batched together: gap {gap:?}"
        );
    }
}

#[tokio::test]
async fn large_responses_stream_without_waiting_for_the_end() {
    let h = Harness::builder().start().await;
    let start = Instant::now();
    // 24 MB over ~0.5 s.
    let (_, headers, body) =
        call_streaming(h.addr, "GET", "/stream?chunks=24&size=1048576&ms=20", &[]).await;
    assert!(
        headers.get("content-length").is_none(),
        "streamed, so chunked"
    );
    let chunks = timed_chunks(body, start).await;
    let total: usize = chunks.iter().map(|(_, b)| b.len()).sum();
    assert_eq!(total, 24 * 1024 * 1024);
    // Paced by the upstream (23 gaps x 20 ms): the first bytes must arrive long before the last.
    let spread = chunks.last().unwrap().0 - chunks[0].0;
    assert!(
        spread >= Duration::from_millis(300),
        "the body was buffered, not streamed: spread {spread:?}"
    );
}

#[tokio::test]
async fn client_disconnect_cancels_the_upstream_stream() {
    let h = Harness::builder().start().await;
    let (status, _, mut body) = call_streaming(h.addr, "GET", "/forever", &[]).await;
    assert_eq!(status, 200);
    let first = http_body_util::BodyExt::frame(&mut body)
        .await
        .unwrap()
        .unwrap();
    assert!(first.is_data());
    drop(body);

    for _ in 0..100 {
        if h.mock
            .state
            .stream_cancelled
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        h.mock
            .state
            .stream_cancelled
            .load(std::sync::atomic::Ordering::SeqCst),
        "the upstream kept streaming to nobody"
    );
    let lines = h.wait_for_access_lines(1).await;
    assert_eq!(lines[0]["outcome"], "aborted", "{}", lines[0]);
    assert_eq!(lines[0]["status"], 200);
}

#[tokio::test]
async fn a_stalled_upstream_stream_is_cut_by_the_idle_timeout() {
    let h = Harness::builder()
        .upstream("idle_timeout: 300ms")
        .start()
        .await;
    let start = Instant::now();
    let (status, _, body) = call_streaming(h.addr, "GET", "/stall", &[]).await;
    assert_eq!(status, 200);
    let chunks = timed_chunks(body, start).await;
    assert_eq!(
        chunks.len(),
        1,
        "got the first chunk, then the stream was cut"
    );
    assert_eq!(&chunks[0].1[..], b"first");
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "took {:?}",
        start.elapsed()
    );

    let lines = h.wait_for_access_lines(1).await;
    assert_eq!(lines[0]["outcome"], "error");
    assert!(
        lines[0]["error"]
            .as_str()
            .unwrap()
            .contains("no data from the upstream")
    );
}

#[tokio::test]
async fn a_stalled_upload_is_cut_off_while_buffering() {
    let policies = r#"
policies:
  - name: enhance
    match: { method: POST, path: /v1/videos/generations, content_type: json }
    request:
      - stage: prompt_enhancer
        with: { llm: enhancer, style: video }
"#;
    let h = Harness::builder()
        .server("body_idle_timeout: 300ms")
        .policies(policies)
        .start()
        .await;
    let mut sock = tokio::net::TcpStream::connect(h.addr).await.unwrap();
    // Promise 1000 bytes, send 10, go quiet.
    sock.write_all(b"POST /v1/videos/generations HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: 1000\r\n\r\n{\"prompt\":")
        .await
        .unwrap();
    let mut buf = vec![0u8; 4096];
    let n = tokio::time::timeout(Duration::from_secs(3), sock.read(&mut buf))
        .await
        .expect("engine must answer")
        .unwrap();
    let head = String::from_utf8_lossy(&buf[..n]);
    assert!(head.starts_with("HTTP/1.1 408"), "{head}");
    assert!(head.contains("request_timeout"));
    assert!(h.mock.state.upstream_requests().is_empty());
}

// ───────────────────────── streaming post-processors ─────────────────────────

/// Upper-cases every chunk; optionally appends a trailer chunk at the end.
struct Shout {
    keep_length: bool,
    trailer: Option<&'static str>,
}

#[async_trait]
impl Stage for Shout {
    fn phases(&self) -> Phases {
        Phases::RESPONSE
    }
    fn response_body(&self, _resp: &ResponseCtx) -> ResponseBodyMode {
        ResponseBodyMode::Chunks {
            preserves_length: self.keep_length,
        }
    }
    fn on_chunk(&self, _resp: &mut ResponseCtx, chunk: Bytes) -> Result<Bytes, StageError> {
        Ok(Bytes::from(chunk.to_ascii_uppercase()))
    }
    fn on_end(&self, _resp: &mut ResponseCtx) -> Result<Option<Bytes>, StageError> {
        Ok(self.trailer.map(|t| Bytes::from_static(t.as_bytes())))
    }
}

fn registry() -> Registry {
    let mut r = Registry::with_builtins();
    r.register_stage("shout", |_, _| {
        Ok(Arc::new(Shout {
            keep_length: true,
            trailer: None,
        }))
    });
    r.register_stage("shout_with_trailer", |_, _| {
        Ok(Arc::new(Shout {
            keep_length: false,
            trailer: Some("\n[end of stream]"),
        }))
    });
    r
}

#[tokio::test]
async fn chunk_stages_transform_an_sse_stream_in_flight() {
    let policies = r#"
policies:
  - name: shout-sse
    match: { path: /sse }
    response:
      - stage: shout_with_trailer
"#;
    let h = Harness::builder()
        .registry(registry())
        .policies(policies)
        .start()
        .await;
    let start = Instant::now();
    let (_, headers, body) = call_streaming(h.addr, "GET", "/sse?n=3&ms=100", &[]).await;
    assert!(headers.get("content-length").is_none());
    let chunks = timed_chunks(body, start).await;
    let text: String = chunks
        .iter()
        .map(|(_, b)| String::from_utf8_lossy(b).into_owned())
        .collect();
    assert_eq!(
        text,
        "DATA: EVENT-0\n\nDATA: EVENT-1\n\nDATA: EVENT-2\n\n\n[end of stream]"
    );
    // The transformation must not have buffered the stream: event-0 arrives well before event-2.
    let spread = chunks[2].0 - chunks[0].0;
    assert!(
        spread >= Duration::from_millis(120),
        "the transformed stream was buffered: spread {spread:?}"
    );
}

#[tokio::test]
async fn chunk_stages_keep_content_length_only_when_they_preserve_it() {
    let policies = r#"
policies:
  - name: keep
    match: { path: /keep }
    response: [ { stage: shout } ]
  - name: grow
    match: { path: /grow }
    response: [ { stage: shout_with_trailer } ]
"#;
    let h = Harness::builder()
        .registry(registry())
        .policies(policies)
        .start()
        .await;

    let keep = h.get("/keep").await;
    assert_eq!(
        keep.header("content-length")
            .map(|v| v.parse::<usize>().unwrap()),
        Some(keep.body.len())
    );
    assert!(keep.text().contains("\"OK\":TRUE"), "{}", keep.text());

    let grow = h.get("/grow").await;
    assert!(
        grow.text().ends_with("\n[end of stream]"),
        "{}",
        grow.text()
    );
    // Length changed, so the engine must not have promised the old Content-Length.
    assert!(
        grow.header("content-length")
            .is_none_or(|v| v.parse::<usize>().unwrap() == grow.body.len())
    );
}

#[tokio::test]
async fn a_connection_that_never_sends_a_byte_is_closed() {
    // Review finding: protocol sniffing had no timeout, so silent connections
    // were held open forever (and could exhaust file descriptors).
    let h = Harness::builder()
        .server("header_read_timeout: 300ms")
        .start()
        .await;
    let mut silent = tokio::net::TcpStream::connect(h.addr).await.unwrap();
    let mut buf = [0u8; 16];
    let n = tokio::time::timeout(Duration::from_secs(3), silent.read(&mut buf))
        .await
        .expect("the engine must close an idle connection")
        .unwrap();
    assert_eq!(n, 0, "closed without a response");

    // Real clients are unaffected.
    assert_eq!(h.get("/ok").await.status, 200);
}
