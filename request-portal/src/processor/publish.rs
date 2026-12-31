// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Getting a finished task's completion onto the completions topic.
//!
//! By now the inference call has been paid for, so a broker that is briefly
//! unreachable or a producer queue that is briefly full must not throw the
//! result away. The send is retried, with backoff, for as long as the caller
//! can still be waiting for the answer. After that nobody is: the sender has
//! already told the caller that it timed out.

use std::time::Duration;

use prometheus::IntCounter;
use tokio::time::{Instant, sleep, timeout};

use crate::bus::{Producer, SendError};
use crate::envelope::{Completion, Outcome, ReplyAddress};
use crate::lifecycle::now_ms;

const FIRST_RETRY: Duration = Duration::from_millis(100);
const LONGEST_RETRY: Duration = Duration::from_secs(5);

#[derive(Debug, thiserror::Error)]
pub enum Undelivered {
    /// Every attempt failed, or was not acknowledged, up to the deadline.
    #[error("not acknowledged before the caller's deadline ({attempts} attempts; last: {last})")]
    Expired { attempts: u32, last: SendError },
    /// No broker will take a message this size, however often it is sent.
    #[error("the completion is larger than the brokers accept")]
    TooLarge,
}

/// Send `completion` to `reply`, retrying until `patience` has run out, and
/// return the outcome that was delivered.
///
/// A completion the brokers refuse as too large is not retried: they would
/// refuse it again. `shorter` builds what is sent in its place, so that the
/// caller gets a quick error instead of a timeout.
pub async fn publish(
    producer: &dyn Producer,
    completion: Completion,
    reply: &ReplyAddress,
    patience: Duration,
    retries: &IntCounter,
    shorter: impl FnOnce() -> Completion,
) -> Result<Outcome, Undelivered> {
    let until = Instant::now() + patience;
    match send_until(producer, &completion, reply, until, retries).await {
        Err(Undelivered::TooLarge) => {
            let shorter = shorter();
            send_until(producer, &shorter, reply, until, retries)
                .await
                .map(|()| shorter.outcome)
        }
        sent => sent.map(|()| completion.outcome),
    }
}

/// The record is built from `completion` for each attempt, rather than built
/// once and cloned: a clone of its headers costs an allocation or two for each
/// one of them, on every completion, to guard against a failure that is rare.
async fn send_until(
    producer: &dyn Producer,
    completion: &Completion,
    reply: &ReplyAddress,
    until: Instant,
    retries: &IntCounter,
) -> Result<(), Undelivered> {
    let mut backoff = FIRST_RETRY;
    let mut attempts = 0;
    loop {
        attempts += 1;
        // One attempt is made even when the deadline has passed: a clock that
        // disagrees with the sender's about it must not cost a finished result.
        let left = until.saturating_duration_since(Instant::now());
        let record = completion.to_record(reply, now_ms());
        let last = match timeout(left, producer.send(record)).await {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(SendError::TooLarge)) => return Err(Undelivered::TooLarge),
            Ok(Err(e)) => e,
            // The record may still be delivered later; the sender discards
            // a completion it is no longer waiting for.
            Err(_) => SendError::Failed("no acknowledgement in time".into()),
        };
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(Undelivered::Expired { attempts, last });
        }
        retries.inc();
        tracing::debug!(attempts, error = %last, "retrying a completion");
        // Jitter, so the tasks that failed together do not retry together.
        sleep(backoff.mul_f64(0.8 + fastrand::f64() * 0.4).min(left)).await;
        backoff = (backoff * 2).min(LONGEST_RETRY);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU32, Ordering};

    use async_trait::async_trait;
    use bytes::Bytes;
    use uuid::Uuid;

    use super::*;
    use crate::bus::OutRecord;

    /// Answers each `send` from a script, then succeeds.
    struct Scripted {
        answers: Mutex<VecDeque<Result<(), SendError>>>,
        sent: AtomicU32,
        sizes: Mutex<Vec<usize>>,
        /// How long every send takes to answer.
        latency: Duration,
    }

    impl Scripted {
        fn new(answers: impl IntoIterator<Item = Result<(), SendError>>) -> Self {
            Self {
                answers: Mutex::new(answers.into_iter().collect()),
                sent: AtomicU32::new(0),
                sizes: Mutex::new(Vec::new()),
                latency: Duration::ZERO,
            }
        }

        fn always(err: SendError) -> Self {
            Self::new(std::iter::repeat_n(Err(err), 10_000))
        }

        fn calls(&self) -> u32 {
            self.sent.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl Producer for Scripted {
        async fn send(&self, record: OutRecord) -> Result<(), SendError> {
            self.sent.fetch_add(1, Ordering::SeqCst);
            self.sizes.lock().unwrap().push(record.payload.len());
            sleep(self.latency).await;
            self.answers.lock().unwrap().pop_front().unwrap_or(Ok(()))
        }

        fn healthy(&self) -> bool {
            true
        }

        async fn flush(&self, _: Duration) {}
    }

    fn completion(body: &'static [u8]) -> Completion {
        Completion {
            id: Uuid::nil(),
            reply_to: "sender".into(),
            outcome: Outcome::Ok,
            status: 200,
            headers: Vec::new(),
            body: Bytes::from_static(body),
            queue_ms: None,
            exec_ms: None,
            attempts: 1,
            processor: "processor".into(),
            detail: None,
            verdict: None,
        }
    }

    fn reply() -> ReplyAddress {
        ReplyAddress {
            topic: "completions".into(),
            partition: Some(0),
            instance: "sender".into(),
        }
    }

    fn counter() -> IntCounter {
        IntCounter::new("retries", "retries").unwrap()
    }

    fn too_big_replacement() -> Completion {
        Completion {
            outcome: Outcome::ResponseTooLarge,
            status: 502,
            ..completion(b"")
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_failed_send_is_retried_until_it_is_acknowledged() {
        let producer = Scripted::new([
            Err(SendError::Failed("broker down".into())),
            Err(SendError::QueueFull),
            Ok(()),
        ]);
        let retries = counter();
        let outcome = publish(
            &producer,
            completion(b"result"),
            &reply(),
            Duration::from_secs(30),
            &retries,
            too_big_replacement,
        )
        .await
        .unwrap();
        assert_eq!(outcome, Outcome::Ok);
        assert_eq!(producer.calls(), 3);
        assert_eq!(retries.get(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn retrying_gives_up_when_the_deadline_comes_and_not_before() {
        let producer = Scripted::always(SendError::Failed("broker down".into()));
        let started = Instant::now();
        let err = publish(
            &producer,
            completion(b"result"),
            &reply(),
            Duration::from_secs(20),
            &counter(),
            too_big_replacement,
        )
        .await
        .unwrap_err();
        let Undelivered::Expired { attempts, last } = err else {
            panic!("expected the deadline to end it, got {err}");
        };
        assert_eq!(started.elapsed(), Duration::from_secs(20));
        assert!(attempts > 5, "it kept trying: {attempts} attempts");
        assert_eq!(attempts, producer.calls());
        assert!(last.to_string().contains("broker down"));
    }

    #[tokio::test(start_paused = true)]
    async fn the_backoff_grows_but_stays_within_its_ceiling() {
        let producer = Scripted::always(SendError::QueueFull);
        let _ = publish(
            &producer,
            completion(b"result"),
            &reply(),
            Duration::from_secs(300),
            &counter(),
            too_big_replacement,
        )
        .await;
        // 100ms doubling to 5s: about 6 tries in the first 6s, then one every
        // 5s (±20%), so roughly 60 over the next 295s. Flat 100ms retries
        // would make thousands, and a runaway doubling just a dozen.
        let calls = producer.calls();
        assert!((40..=90).contains(&calls), "{calls} attempts in 300s");
    }

    #[tokio::test(start_paused = true)]
    async fn a_send_that_is_never_acknowledged_is_cut_off_at_the_deadline() {
        let mut producer = Scripted::new([]);
        producer.latency = Duration::from_secs(3600);
        let started = Instant::now();
        let err = publish(
            &producer,
            completion(b"result"),
            &reply(),
            Duration::from_secs(5),
            &counter(),
            too_big_replacement,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Undelivered::Expired { attempts: 1, .. }));
        assert_eq!(started.elapsed(), Duration::from_secs(5));
    }

    #[tokio::test(start_paused = true)]
    async fn one_attempt_is_made_even_when_the_deadline_has_passed() {
        let producer = Scripted::new([Ok(())]);
        let outcome = publish(
            &producer,
            completion(b"result"),
            &reply(),
            Duration::ZERO,
            &counter(),
            too_big_replacement,
        )
        .await
        .unwrap();
        assert_eq!(outcome, Outcome::Ok);
        assert_eq!(producer.calls(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_completion_that_is_too_large_is_replaced_by_a_short_error() {
        let producer = Scripted::new([Err(SendError::TooLarge)]);
        let retries = counter();
        let outcome = publish(
            &producer,
            completion(b"a very large result"),
            &reply(),
            Duration::from_secs(30),
            &retries,
            too_big_replacement,
        )
        .await
        .unwrap();
        assert_eq!(outcome, Outcome::ResponseTooLarge);
        assert_eq!(*producer.sizes.lock().unwrap(), [19, 0], "big, then empty");
        assert_eq!(retries.get(), 0, "a refusal is not worth repeating");
    }

    #[tokio::test(start_paused = true)]
    async fn a_replacement_that_is_refused_too_is_not_retried() {
        let producer = Scripted::always(SendError::TooLarge);
        let err = publish(
            &producer,
            completion(b"result"),
            &reply(),
            Duration::from_secs(30),
            &counter(),
            too_big_replacement,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Undelivered::TooLarge));
        assert_eq!(producer.calls(), 2);
    }
}
