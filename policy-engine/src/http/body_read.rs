// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Reading a request body into memory, but only as much as policy allows, only
//! as slowly as the client is willing to send, and only while the engine's
//! memory budget lasts.
//!
//! The budget is charged for bytes **actually received**, never for a length the
//! client merely *declared*: a client that promises 64 MB and trickles one byte
//! holds one byte's worth, not 64 MB, and a chunked body of unknown length does
//! not have to reserve the maximum up front.

use std::sync::Arc;
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use http_body_util::BodyExt;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::body::Body;

#[derive(Debug, thiserror::Error)]
pub enum ReadError {
    #[error("request body exceeds {0} bytes")]
    TooLarge(usize),
    #[error("no data from the client for {0:?}")]
    Idle(Duration),
    #[error("the memory budget for buffered request bodies is exhausted")]
    Budget,
    #[error("error reading request body: {0}")]
    Io(String),
}

/// Read the whole body. Returns it together with the budget permit covering
/// its size (when a `budget` was given); dropping the permit returns the memory.
pub async fn read_limited(
    mut body: Body,
    limit: usize,
    idle: Duration,
    budget: Option<&Arc<Semaphore>>,
) -> Result<(Bytes, Option<OwnedSemaphorePermit>), ReadError> {
    // Chunks are kept as received (no copying, no growth slack) and assembled
    // once at their exact total size, so peak memory is ~1x the body rather
    // than the 2-3x that repeated buffer doubling costs on a 30 MB request.
    let mut chunks: Vec<Bytes> = Vec::new();
    let mut total = 0usize;
    let mut permit: Option<OwnedSemaphorePermit> = None;
    let mut held_kib = 0usize;
    loop {
        let frame = match tokio::time::timeout(idle, body.frame()).await {
            Err(_) => return Err(ReadError::Idle(idle)),
            Ok(None) => break,
            Ok(Some(Err(e))) => return Err(ReadError::Io(e.to_string())),
            Ok(Some(Ok(f))) => f,
        };
        let Ok(data) = frame.into_data() else {
            continue;
        };
        total += data.len();
        if total > limit {
            return Err(ReadError::TooLarge(limit));
        }
        if let Some(budget) = budget {
            let want_kib = total.div_ceil(1024);
            if want_kib > held_kib {
                let more = u32::try_from(want_kib - held_kib).unwrap_or(u32::MAX);
                let acquired = budget
                    .clone()
                    .try_acquire_many_owned(more)
                    .map_err(|_| ReadError::Budget)?;
                match permit.as_mut() {
                    Some(p) => p.merge(acquired),
                    None => permit = Some(acquired),
                }
                held_kib = want_kib;
            }
        }
        if !data.is_empty() {
            chunks.push(data);
        }
    }
    if chunks.len() <= 1 {
        return Ok((chunks.pop().unwrap_or_default(), permit));
    }
    let mut out = BytesMut::with_capacity(total);
    for chunk in chunks.drain(..) {
        out.extend_from_slice(&chunk);
    }
    Ok((out.freeze(), permit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::{boxed, full};
    use futures_util::stream;
    use http_body_util::StreamBody;

    fn chunked(chunks: Vec<&'static [u8]>) -> Body {
        let s = stream::iter(
            chunks
                .into_iter()
                .map(|c| Ok::<_, std::io::Error>(http_body::Frame::data(Bytes::from_static(c)))),
        );
        boxed(StreamBody::new(s))
    }

    async fn read(body: Body, limit: usize) -> Result<Bytes, ReadError> {
        read_limited(body, limit, Duration::from_secs(1), None)
            .await
            .map(|(bytes, _)| bytes)
    }

    #[tokio::test]
    async fn reads_single_and_multi_chunk_bodies() {
        assert_eq!(&read(full("hello"), 100).await.unwrap()[..], b"hello");
        assert_eq!(
            &read(chunked(vec![b"ab", b"cd", b"ef"]), 100).await.unwrap()[..],
            b"abcdef"
        );
        assert!(read(full(""), 100).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn enforces_the_ceiling_exactly() {
        assert!(read(full("12345"), 5).await.is_ok());
        assert!(matches!(
            read(full("123456"), 5).await,
            Err(ReadError::TooLarge(5))
        ));
        assert!(matches!(
            read(chunked(vec![b"123", b"456"]), 5).await,
            Err(ReadError::TooLarge(5))
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn stalled_uploads_time_out_between_chunks() {
        let (tx, rx) =
            tokio::sync::mpsc::channel::<Result<http_body::Frame<Bytes>, std::io::Error>>(1);
        let body = boxed(StreamBody::new(tokio_stream_from(rx)));
        tx.send(Ok(http_body::Frame::data(Bytes::from_static(b"start"))))
            .await
            .unwrap();
        let result = read_limited(body, 100, Duration::from_secs(5), None).await;
        assert!(matches!(result, Err(ReadError::Idle(_))));
    }

    #[tokio::test]
    async fn the_budget_is_charged_for_bytes_received_and_returned_on_drop() {
        let budget = Arc::new(Semaphore::new(8)); // 8 KiB
        let data: &'static [u8] = &[7u8; 3 * 1024];
        let (bytes, permit) = read_limited(
            chunked(vec![data, data]),
            100_000,
            Duration::from_secs(1),
            Some(&budget),
        )
        .await
        .unwrap();
        assert_eq!(bytes.len(), 6 * 1024);
        assert_eq!(budget.available_permits(), 2, "6 KiB of 8 KiB held");
        drop(permit);
        assert_eq!(
            budget.available_permits(),
            8,
            "returned when the permit goes"
        );
    }

    #[tokio::test]
    async fn running_out_of_budget_mid_body_fails_and_releases_everything() {
        let budget = Arc::new(Semaphore::new(4)); // 4 KiB
        let data: &'static [u8] = &[1u8; 3 * 1024];
        let result = read_limited(
            chunked(vec![data, data]),
            100_000,
            Duration::from_secs(1),
            Some(&budget),
        )
        .await;
        assert!(matches!(result, Err(ReadError::Budget)));
        assert_eq!(
            budget.available_permits(),
            4,
            "a failed read must not leak budget"
        );
    }

    #[tokio::test]
    async fn a_declared_but_unsent_body_costs_nothing() {
        // The accounting follows received bytes, so a client that only *promises*
        // a large body cannot pin memory with it (the review's slow-loris case).
        let budget = Arc::new(Semaphore::new(1024));
        let (tx, rx) =
            tokio::sync::mpsc::channel::<Result<http_body::Frame<Bytes>, std::io::Error>>(1);
        let body = boxed(StreamBody::new(tokio_stream_from(rx)));
        tx.send(Ok(http_body::Frame::data(Bytes::from_static(b"{"))))
            .await
            .unwrap();
        let b = budget.clone();
        let reader = tokio::spawn(async move {
            read_limited(body, 64 << 20, Duration::from_secs(30), Some(&b)).await
        });
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(
            budget.available_permits(),
            1023,
            "one KiB for one byte, not 64 MiB"
        );
        reader.abort();
    }

    fn tokio_stream_from<T: Send + 'static>(
        mut rx: tokio::sync::mpsc::Receiver<T>,
    ) -> impl futures_util::Stream<Item = T> + Send {
        futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx))
    }
}
