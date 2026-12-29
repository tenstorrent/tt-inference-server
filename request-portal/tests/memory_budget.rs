// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The sender's byte budget (`sender.max_buffered_bytes`), against the real
//! sender over real sockets: what it turns away, what it leaves alone, and
//! that every byte it charges comes back.
//!
//! The budget here is 1 MiB, which is also the largest body, so one upload can
//! use all of it and two cannot both be big. Uploads are fed by hand
//! (`common::upload`) so each test can look at the sender while one is
//! half-way.

mod common;

use std::time::Duration;

use common::{Answer, Harness, MockInference, send, upload};
use http::StatusCode;

const KIB: usize = 1024;
const TARGET: &str = "/v1/images/generations";

async fn portal() -> Harness {
    portal_with(MockInference::echo().await).await
}

async fn portal_with(mock: MockInference) -> Harness {
    Harness::builder()
        .mock(mock)
        .sender(
            "{ request_timeout: 10s, admin_listen: null, max_body_bytes: 1MiB, max_buffered_bytes: 1MiB }",
        )
        .start()
        .await
}

/// Request body bytes the sender holds right now.
fn buffered(h: &Harness) -> f64 {
    h.metric("portal_sender_buffered_bytes")
        .expect("the gauge exists")
}

/// Requests turned away for want of budget.
fn turned_away(h: &Harness) -> f64 {
    h.metric("portal_sender_rejections_total{reason=\"buffer_budget\"}")
        .unwrap_or(0.0)
}

async fn until_buffered(h: &Harness, bytes: usize) {
    h.eventually(&format!("{bytes} bytes to be held"), |h| {
        buffered(h) == bytes as f64
    })
    .await;
}

fn overloaded(r: &common::Reply) {
    assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        r.header("retry-after"),
        "1",
        "a caller is told when to retry"
    );
    assert_eq!(r.json()["error"]["code"], "overloaded");
}

#[tokio::test]
async fn a_request_that_cannot_fit_beside_an_upload_in_progress_is_turned_away_without_hurting_it()
{
    let h = portal().await;
    let slow = upload(&h.base, TARGET, None);
    slow.send(vec![b'a'; 700 * KIB]).await;
    until_buffered(&h, 700 * KIB).await;

    // 700 KiB more do not fit in the 324 KiB that are left.
    let refused = h.post(TARGET, vec![b'b'; 700 * KIB]).await;
    overloaded(&refused);
    assert_eq!(turned_away(&h), 1.0);
    assert_eq!(h.mock.calls(), 0, "nothing was queued for it");

    // A small one does: this is a budget, not a gate.
    assert_eq!(h.post(TARGET, "tiny").await.status, StatusCode::OK);

    // The upload that was in progress carries on and is answered in full.
    slow.send(vec![b'a'; 200 * KIB]).await;
    let done = slow.finish().await;
    assert_eq!(done.status, StatusCode::OK);
    assert_eq!(
        done.body.len(),
        900 * KIB,
        "the whole body reached the server"
    );
    until_buffered(&h, 0).await;
}

#[tokio::test]
async fn an_upload_that_outgrows_the_budget_halfway_is_turned_away_and_the_one_it_ran_into_is_not_hurt()
 {
    let h = portal().await;
    let first = upload(&h.base, TARGET, None);
    first.send(vec![b'a'; 600 * KIB]).await;
    until_buffered(&h, 600 * KIB).await;

    // Four pieces fit (1,000 KiB held in all); the fifth does not.
    let second = upload(&h.base, TARGET, None);
    for _ in 0..5 {
        second.send(vec![b'b'; 100 * KIB]).await;
    }
    overloaded(&second.finish().await);
    assert_eq!(turned_away(&h), 1.0);
    until_buffered(&h, 600 * KIB).await; // what the second one had charged came back

    first.send(vec![b'a'; 100 * KIB]).await;
    let done = first.finish().await;
    assert_eq!(done.status, StatusCode::OK);
    assert_eq!(done.body.len(), 700 * KIB);
    until_buffered(&h, 0).await;
}

#[tokio::test]
async fn a_spent_budget_turns_away_even_a_tiny_request_until_something_finishes() {
    let h = portal().await;
    let big = upload(&h.base, TARGET, None);
    big.send(vec![b'a'; 1024 * KIB]).await; // all of it
    until_buffered(&h, 1024 * KIB).await;

    overloaded(&h.post(TARGET, "tiny").await);

    let done = big.finish().await;
    assert_eq!(done.status, StatusCode::OK);
    until_buffered(&h, 0).await;
    assert_eq!(h.post(TARGET, "tiny").await.status, StatusCode::OK);
}

#[tokio::test]
async fn a_body_turned_away_for_want_of_budget_is_never_charged() {
    let h = portal().await;
    let holder = upload(&h.base, TARGET, None);
    holder.send(vec![b'a'; 700 * KIB]).await;
    until_buffered(&h, 700 * KIB).await;

    // It announces 900 KiB, which cannot fit: the sender discards it as it
    // arrives (so that the client can hear the answer) and holds none of it.
    let refused = upload(&h.base, TARGET, Some(900 * KIB));
    refused.send(vec![b'b'; 100 * KIB]).await;
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert_eq!(
        buffered(&h),
        (700 * KIB) as f64,
        "none of the turned-away body is held"
    );
    refused.send(vec![b'b'; 800 * KIB]).await;
    overloaded(&refused.finish().await);

    assert_eq!(holder.finish().await.status, StatusCode::OK);
    until_buffered(&h, 0).await;
}

#[tokio::test]
async fn an_upload_the_client_abandons_gives_its_bytes_back() {
    let h = portal().await;
    let upload = upload(&h.base, TARGET, None);
    upload.send(vec![b'a'; 500 * KIB]).await;
    until_buffered(&h, 500 * KIB).await;

    upload.abandon();
    until_buffered(&h, 0).await;
    assert_eq!(turned_away(&h), 0.0, "nobody was refused: the client left");
    assert_eq!(h.post(TARGET, "after").await.status, StatusCode::OK);
}

#[tokio::test]
async fn the_budget_is_held_until_the_brokers_have_the_body_not_while_the_request_waits() {
    // Each answer takes 600 ms, so a request stays parked for a good while.
    let slow =
        MockInference::start(|req| Answer::ok(req.body.clone()).delay(Duration::from_millis(600)))
            .await;
    let h = portal_with(slow).await;
    let call = |base: String| {
        tokio::spawn(async move { send(&base, "POST", TARGET, &[], vec![b'c'; 600 * KIB]).await })
    };
    let parked = |h: &Harness| h.metric("portal_sender_inflight_requests");

    // One at a time: two 600 KiB uploads read at the same moment could not
    // both fit in 1 MiB, and refusing the second would be correct.
    let first = call(h.base.clone());
    h.eventually("the first request to be parked", |h| parked(h) == Some(1.0))
        .await;
    assert_eq!(
        buffered(&h),
        0.0,
        "its body is with the brokers, not held here"
    );

    // 600 KiB + 600 KiB would not fit in 1 MiB if a parked request kept its body.
    let second = call(h.base.clone());
    h.eventually("both requests to be parked", |h| parked(h) == Some(2.0))
        .await;
    assert_eq!(buffered(&h), 0.0);

    assert_eq!(first.await.unwrap().status, StatusCode::OK);
    assert_eq!(second.await.unwrap().status, StatusCode::OK);
    assert_eq!(turned_away(&h), 0.0);
}
