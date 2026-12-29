// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Small things both modes need: the wall clock, the shutdown signal, and
//! waiting for the brokers (and the topics) at startup.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::bail;
use tokio::sync::watch;

use crate::bus::Bus;

/// Milliseconds since the Unix epoch. Deadlines in envelopes use this clock,
/// so hosts running the sender and the processors need synchronized clocks
/// (NTP is enough: the margin is seconds, not microseconds).
pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Resolves when the shutdown flag turns true (or its sender is gone).
pub async fn wait_stop(mut rx: watch::Receiver<bool>) {
    let _ = rx.wait_for(|stop| *stop).await;
}

/// Wait until the brokers answer and every one of `topics` exists. Starting
/// before that would turn a deployment-order problem into failed requests.
pub async fn wait_for_topics(
    bus: &dyn Bus,
    topics: &[String],
    timeout: Duration,
) -> anyhow::Result<()> {
    let started = tokio::time::Instant::now();
    loop {
        let reason = match bus.missing_topics(topics).await {
            Ok(missing) if missing.is_empty() => return Ok(()),
            Ok(missing) => format!(
                "topics do not exist: {} (create them with `request-portal topics create`)",
                missing.join(", ")
            ),
            Err(e) => format!("the brokers are not answering: {e}"),
        };
        if started.elapsed() >= timeout {
            bail!("{reason}");
        }
        tracing::warn!(%reason, "waiting for the brokers");
        tokio::time::sleep(Duration::from_secs(2).min(timeout)).await;
    }
}

/// A random instance id when none is configured: short, readable in logs.
pub fn random_instance_id(prefix: &str) -> String {
    format!("{prefix}-{:08x}", fastrand::u32(..))
}

/// Paces a consumer loop that is handed transient errors.
///
/// librdkafka reports a broker outage as a stream of *events*, one per failed
/// connection attempt, queued in front of the real messages. Treating each as a
/// reason to pause (as a first version did, 200 ms each) turns a ten-second
/// outage into a minute of backlog: the loop spends its time sleeping while the
/// messages wait behind the errors. So an error costs nothing, the loop goes
/// straight back to the queue, and it only slows down (10 ms) once errors keep
/// coming without a single message in between, which is the sign of a broken
/// consumer rather than of a burst of events.
#[derive(Debug, Default)]
pub struct ErrorPacer {
    consecutive: u32,
}

impl ErrorPacer {
    const FREE_ERRORS: u32 = 100;
    const PAUSE: Duration = Duration::from_millis(10);

    /// A message arrived: the consumer is working.
    pub fn reset(&mut self) {
        self.consecutive = 0;
    }

    /// An error arrived. Returns how long to wait before asking for the next
    /// record.
    pub fn record(&mut self) -> Duration {
        self.consecutive = self.consecutive.saturating_add(1);
        if self.consecutive > Self::FREE_ERRORS {
            Self::PAUSE
        } else {
            Duration::ZERO
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::memory::MemoryBus;

    #[tokio::test]
    async fn an_already_complete_topic_set_returns_immediately() {
        let bus = MemoryBus::new("done", 2);
        wait_for_topics(&bus, &["a".into()], Duration::from_millis(10))
            .await
            .unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn missing_topics_fail_after_the_timeout_and_say_what_to_do() {
        let bus = MemoryBus::new("done", 2);
        bus.set_existing_topics(["a"]);
        let err = wait_for_topics(&bus, &["a".into(), "b".into()], Duration::from_secs(5))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("b") && err.contains("topics create"), "{err}");
    }

    #[tokio::test]
    async fn the_shutdown_signal_resolves_waiters() {
        let (tx, rx) = watch::channel(false);
        let waiter = tokio::spawn(wait_stop(rx));
        tokio::task::yield_now().await;
        assert!(!waiter.is_finished());
        tx.send(true).unwrap();
        waiter.await.unwrap();
    }

    #[test]
    fn instance_ids_are_distinct_and_tidy() {
        let a = random_instance_id("sender");
        assert!(a.starts_with("sender-") && a.len() == 15);
        assert_ne!(a, random_instance_id("sender"));
    }

    #[test]
    fn a_burst_of_errors_costs_no_pause_and_a_dead_consumer_slows_down() {
        let mut pacer = ErrorPacer::default();
        // librdkafka queues one event per failed connection attempt: a burst of
        // them must be drained at full speed, or the messages behind them wait.
        for _ in 0..100 {
            assert_eq!(pacer.record(), Duration::ZERO);
        }
        assert_eq!(
            pacer.record(),
            Duration::from_millis(10),
            "the 101st in a row is a broken consumer, not a burst"
        );
        pacer.reset();
        assert_eq!(
            pacer.record(),
            Duration::ZERO,
            "a message in between starts the count over"
        );
    }
}
