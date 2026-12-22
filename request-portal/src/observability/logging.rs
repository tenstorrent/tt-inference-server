// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Process-level logging: `tracing` to stderr through a bounded non-blocking
//! queue, so logging can drop lines under extreme pressure but can never slow a
//! request down. `RUST_LOG` overrides the configured level.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use tracing_appender::non_blocking::WorkerGuard;
use tracing_subscriber::EnvFilter;

use crate::config::model::{LogFormat, LoggingConfig};

/// Keep alive for the life of the process: dropping flushes the queue.
pub struct LogGuard(#[allow(dead_code)] WorkerGuard);

pub fn init(cfg: &LoggingConfig) -> LogGuard {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(&cfg.level));
    let (writer, guard) = tracing_appender::non_blocking(std::io::stderr());
    let builder = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(writer)
        .with_ansi(false)
        .with_target(false);
    // `try_init`: a second call (tests, embedding) must not panic.
    let _ = match cfg.format {
        LogFormat::Json => builder.json().flatten_event(true).try_init(),
        LogFormat::Text => builder.try_init(),
    };
    LogGuard(guard)
}

/// Lets a message through the first time and after that at most once per
/// `every`, saying how many identical ones it swallowed in between.
///
/// A broker outage makes librdkafka raise the same connection failure about
/// twenty times a second per client, and a process has several clients: without
/// this, restarting the brokers means hundreds of identical lines a second for
/// as long as it lasts. Messages that differ only in digits (a timing, a port,
/// a counter) count as identical, so "after 0ms" and "after 1ms" do not defeat
/// it, while a different cause is never hidden behind an earlier one.
pub struct Throttle {
    every: Duration,
    seen: Mutex<HashMap<String, Window>>,
}

struct Window {
    opened: Instant,
    swallowed: u64,
}

impl Default for Throttle {
    fn default() -> Self {
        Self::new(Duration::from_secs(10))
    }
}

impl Throttle {
    /// Distinct messages remembered. Beyond that the memory is wiped, which
    /// costs a few repeated lines at worst.
    const MAX_MESSAGES: usize = 256;

    pub fn new(every: Duration) -> Self {
        Self {
            every,
            seen: Mutex::new(HashMap::new()),
        }
    }

    /// `Some(n)` when the message should be logged now, `n` being how many
    /// identical ones were swallowed since the last line that was; `None` when
    /// it should not.
    pub fn admit(&self, message: &str, now: Instant) -> Option<u64> {
        let key: String = message.chars().filter(|c| !c.is_ascii_digit()).collect();
        let mut seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
        if seen.len() >= Self::MAX_MESSAGES && !seen.contains_key(&key) {
            seen.clear();
        }
        match seen.get_mut(&key) {
            None => {
                seen.insert(
                    key,
                    Window {
                        opened: now,
                        swallowed: 0,
                    },
                );
                Some(0)
            }
            Some(w) if now.saturating_duration_since(w.opened) >= self.every => {
                w.opened = now;
                Some(std::mem::take(&mut w.swallowed))
            }
            Some(w) => {
                w.swallowed += 1;
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_message_goes_through_and_repeats_are_swallowed_and_counted() {
        let t = Throttle::new(Duration::from_secs(10));
        let t0 = Instant::now();
        let at = |s| t0 + Duration::from_secs(s);
        assert_eq!(t.admit("brokers down", at(0)), Some(0));
        assert_eq!(t.admit("brokers down", at(1)), None);
        assert_eq!(t.admit("brokers down", at(9)), None);
        assert_eq!(
            t.admit("brokers down", at(10)),
            Some(2),
            "the window is over: the line says how many were swallowed"
        );
        assert_eq!(t.admit("brokers down", at(11)), None);
        assert_eq!(t.admit("brokers down", at(20)), Some(1));
    }

    #[test]
    fn messages_differing_only_in_digits_are_the_same_message() {
        let t = Throttle::new(Duration::from_secs(10));
        let now = Instant::now();
        assert_eq!(
            t.admit("connect to 127.0.0.1:19092 failed (after 0ms)", now),
            Some(0)
        );
        assert_eq!(
            t.admit("connect to 127.0.0.1:19093 failed (after 1ms)", now),
            None
        );
        assert_eq!(
            t.admit("connect to 127.0.0.1:19092 timed out (after 5ms)", now),
            Some(0),
            "a different cause is not hidden behind the first one"
        );
    }

    #[test]
    fn what_it_remembers_is_bounded() {
        let t = Throttle::new(Duration::from_secs(10));
        let now = Instant::now();
        for i in 1..=600 {
            assert_eq!(t.admit(&"a".repeat(i), now), Some(0));
        }
        assert!(t.seen.lock().unwrap().len() <= Throttle::MAX_MESSAGES);
    }
}
