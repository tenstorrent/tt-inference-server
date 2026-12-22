// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! How much memory the sender may spend on request bodies at once.
//!
//! A request body is held in memory from its first byte until the brokers have
//! acknowledged the record. `max_inflight_requests` counts requests, not bytes,
//! so a few hundred 60 MB uploads could exhaust the machine long before it was
//! reached. This is the bound that was missing: one counter shared by every
//! request, charged **as bytes arrive** (never for a length the client merely
//! declared: a client that promises 64 MB and trickles one byte holds one
//! byte) and returned when the [`Reservation`] drops, so a request that fails,
//! is cancelled, or whose client goes away cannot leak it. When it is spent the
//! sender answers `503` and the caller retries.
//!
//! The semantics are those of the policy engine's `server.max_buffered_bytes`.
//! The mechanism is a lock-free counter rather than a semaphore: releasing a
//! semaphore's permits takes a mutex, and this runs for every request.

use std::sync::atomic::{AtomicUsize, Ordering};

use prometheus::IntGauge;

pub struct BufferBudget {
    capacity: usize,
    used: AtomicUsize,
    /// `portal_sender_buffered_bytes`, kept in step with `used`.
    gauge: IntGauge,
}

impl BufferBudget {
    pub fn new(capacity: usize, gauge: IntGauge) -> Self {
        Self {
            capacity,
            used: AtomicUsize::new(0),
            gauge,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn used(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }

    /// What could be charged right now: a cheap early check for a request that
    /// declares a body bigger than this, not a reservation.
    pub fn free(&self) -> usize {
        self.capacity.saturating_sub(self.used())
    }

    pub fn reservation(&self) -> Reservation<'_> {
        Reservation {
            budget: self,
            held: 0,
        }
    }

    fn try_charge(&self, n: usize) -> bool {
        let mut used = self.used.load(Ordering::Relaxed);
        loop {
            let Some(next) = used.checked_add(n).filter(|next| *next <= self.capacity) else {
                return false;
            };
            match self
                .used
                .compare_exchange_weak(used, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => {
                    self.gauge.add(gauge_value(n));
                    return true;
                }
                Err(now) => used = now,
            }
        }
    }

    fn give_back(&self, n: usize) {
        self.used.fetch_sub(n, Ordering::AcqRel);
        self.gauge.sub(gauge_value(n));
    }
}

fn gauge_value(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

/// The bytes one request has charged to the budget; returned when it drops.
pub struct Reservation<'a> {
    budget: &'a BufferBudget,
    held: usize,
}

impl Reservation<'_> {
    /// Charge up to `total` bytes in all. `false`, with nothing changed, when
    /// the budget cannot cover the difference.
    pub fn grow_to(&mut self, total: usize) -> bool {
        let Some(more) = total.checked_sub(self.held).filter(|more| *more > 0) else {
            return true;
        };
        if !self.budget.try_charge(more) {
            return false;
        }
        self.held = total;
        true
    }

    pub fn held(&self) -> usize {
        self.held
    }

    /// Return everything now, for a body that is gone.
    pub fn release(&mut self) {
        if self.held > 0 {
            self.budget.give_back(self.held);
            self.held = 0;
        }
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        self.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budget(capacity: usize) -> BufferBudget {
        BufferBudget::new(capacity, IntGauge::new("test_buffered", "test").unwrap())
    }

    #[test]
    fn what_is_charged_is_returned_exactly_when_the_reservation_drops() {
        let b = budget(100);
        let mut r = b.reservation();
        assert!(r.grow_to(30));
        assert_eq!((b.used(), b.free()), (30, 70));
        assert!(r.grow_to(30), "asking for what is already held is free");
        assert!(r.grow_to(10), "so is asking for less");
        assert_eq!(b.used(), 30);
        assert!(r.grow_to(100), "up to the capacity exactly");
        assert_eq!((b.used(), b.free()), (100, 0));
        drop(r);
        assert_eq!((b.used(), b.free()), (0, 100));
    }

    #[test]
    fn a_charge_that_does_not_fit_changes_nothing() {
        let b = budget(100);
        let mut first = b.reservation();
        assert!(first.grow_to(80));
        let mut second = b.reservation();
        assert!(!second.grow_to(30), "20 are free");
        assert_eq!((second.held(), b.used()), (0, 80));
        assert!(second.grow_to(20));
        assert!(!second.grow_to(21), "one more than is left");
        assert_eq!(
            (second.held(), b.used()),
            (20, 100),
            "a failed growth keeps what the reservation already held"
        );
        drop(first);
        assert!(
            second.grow_to(100),
            "the first one's bytes are available again"
        );
    }

    #[test]
    fn release_returns_everything_at_once_and_is_safe_to_repeat() {
        let b = budget(100);
        let mut r = b.reservation();
        assert!(r.grow_to(60));
        r.release();
        r.release();
        assert_eq!((r.held(), b.used()), (0, 0));
        assert!(r.grow_to(40), "usable again after a release");
        drop(r);
        assert_eq!(
            b.used(),
            0,
            "and dropping after a release returns nothing twice"
        );
    }

    #[test]
    fn the_gauge_follows_the_counter() {
        let b = budget(1000);
        let mut r = b.reservation();
        assert!(r.grow_to(300));
        assert_eq!(b.gauge.get(), 300);
        assert!(!b.reservation().grow_to(701), "refused, so not counted");
        assert_eq!(b.gauge.get(), 300);
        drop(r);
        assert_eq!(b.gauge.get(), 0);
    }

    #[test]
    fn many_threads_never_overcommit_and_end_with_nothing_held() {
        let b = budget(1000);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..20_000 {
                        let mut r = b.reservation();
                        for _ in 0..fastrand::usize(1..4) {
                            let _ = r.grow_to(fastrand::usize(1..400));
                            assert!(b.used() <= b.capacity(), "over-committed");
                        }
                    }
                });
            }
        });
        assert_eq!((b.used(), b.gauge.get()), (0, 0), "every byte came back");
    }
}
