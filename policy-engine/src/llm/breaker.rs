// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! A lock-free circuit breaker.
//!
//! When an LLM endpoint is down, every request would otherwise wait out its
//! full timeout before the stage fails open, queueing work behind a dead
//! dependency. After `failure_threshold` consecutive failures the circuit opens
//! and callers fail *immediately* for `cooldown`; then exactly one probe call
//! is let through to test recovery.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use crate::config::BreakerConfig;

pub struct Breaker {
    threshold: u32,
    cooldown_ms: u64,
    failures: AtomicU32,
    /// 0 = closed; otherwise the instant (ms since `epoch`) the circuit stays open until.
    open_until_ms: AtomicU64,
    epoch: Instant,
}

impl Breaker {
    pub fn new(cfg: &BreakerConfig) -> Self {
        Self {
            threshold: cfg.failure_threshold,
            cooldown_ms: cfg.cooldown.0.as_millis().max(1) as u64,
            failures: AtomicU32::new(0),
            open_until_ms: AtomicU64::new(0),
            epoch: Instant::now(),
        }
    }

    /// Offset by one so "now" is never 0, which is reserved for "closed".
    fn now_ms(&self) -> u64 {
        self.epoch.elapsed().as_millis() as u64 + 1
    }

    /// May a call go out? In the half-open window only the first caller wins.
    pub fn allow(&self) -> bool {
        if self.threshold == 0 {
            return true;
        }
        let open_until = self.open_until_ms.load(Ordering::Acquire);
        if open_until == 0 {
            return true;
        }
        let now = self.now_ms();
        if now < open_until {
            return false;
        }
        self.open_until_ms
            .compare_exchange(
                open_until,
                now + self.cooldown_ms,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    pub fn record_success(&self) {
        self.failures.store(0, Ordering::Release);
        self.open_until_ms.store(0, Ordering::Release);
    }

    pub fn record_failure(&self) {
        if self.threshold == 0 {
            return;
        }
        let n = self.failures.fetch_add(1, Ordering::AcqRel) + 1;
        if n >= self.threshold {
            self.open_until_ms
                .store(self.now_ms() + self.cooldown_ms, Ordering::Release);
        }
    }

    pub fn is_open(&self) -> bool {
        let open_until = self.open_until_ms.load(Ordering::Acquire);
        open_until != 0 && self.now_ms() < open_until
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Dur;
    use std::time::Duration;

    fn breaker(threshold: u32, cooldown_ms: u64) -> Breaker {
        Breaker::new(&BreakerConfig {
            failure_threshold: threshold,
            cooldown: Dur::millis(cooldown_ms),
        })
    }

    #[test]
    fn opens_after_consecutive_failures_and_success_resets() {
        let b = breaker(3, 10_000);
        b.record_failure();
        b.record_failure();
        assert!(b.allow());
        b.record_success();
        b.record_failure();
        b.record_failure();
        assert!(b.allow(), "success must reset the streak");
        b.record_failure();
        assert!(b.is_open());
        assert!(!b.allow());
    }

    #[test]
    fn half_open_lets_a_single_probe_through() {
        let b = breaker(1, 30);
        b.record_failure();
        assert!(!b.allow());
        std::thread::sleep(Duration::from_millis(60));
        assert!(b.allow(), "first caller after cooldown is the probe");
        assert!(!b.allow(), "everyone else keeps failing fast");
        b.record_success();
        assert!(b.allow() && !b.is_open());
    }

    #[test]
    fn failed_probe_reopens() {
        let b = breaker(1, 30);
        b.record_failure();
        std::thread::sleep(Duration::from_millis(60));
        assert!(b.allow());
        b.record_failure();
        assert!(!b.allow());
    }

    #[test]
    fn threshold_zero_disables() {
        let b = breaker(0, 10);
        for _ in 0..100 {
            b.record_failure();
        }
        assert!(b.allow());
    }
}
