// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! In-order offset commits for a consumer whose records finish out of order.
//!
//! Tasks run concurrently, so the record at offset 12 can be done while the
//! one at offset 7 (a long generation) is still running. Kafka's committed
//! offset means "everything before this is done", so committing 13 then would
//! lose record 7 if the processor died. The tracker therefore only advances
//! over a **contiguous finished prefix**: the position to commit is one below
//! the oldest record still in flight, or past the newest record when nothing
//! is in flight.
//!
//! A processor that crashes (or loses a partition) re-reads everything after
//! the committed position, including records that had finished: delivery is
//! at-least-once, and the cost of a crash is bounded by the tasks in flight
//! plus the records finished behind the oldest one.

use std::collections::{BTreeSet, HashMap};
use std::sync::Mutex;

#[derive(Default)]
pub struct OffsetTracker {
    partitions: Mutex<HashMap<i32, Partition>>,
}

#[derive(Default)]
struct Partition {
    in_flight: BTreeSet<i64>,
    newest: Option<i64>,
    committed: Option<i64>,
}

impl OffsetTracker {
    /// A record was handed out for processing.
    pub fn begin(&self, partition: i32, offset: i64) {
        let mut parts = self.partitions.lock().unwrap_or_else(|e| e.into_inner());
        let p = parts.entry(partition).or_default();
        // The first record seen on a partition starts at the consumer's
        // position: everything before it is already committed. Offsets only go
        // up within one assignment, so one that does not means the partition
        // was taken away and handed back (or the consumer seeked): the old
        // bookkeeping describes a position that no longer exists, and trusting
        // it could commit past records that were never processed.
        if p.newest.is_none_or(|newest| offset <= newest) {
            *p = Partition {
                committed: Some(offset - 1),
                ..Partition::default()
            };
        }
        p.in_flight.insert(offset);
        p.newest = Some(offset);
    }

    /// A record was fully handled. Returns the offset to store (the last one
    /// that is safely done) when the contiguous prefix advanced, else `None`.
    pub fn complete(&self, partition: i32, offset: i64) -> Option<i64> {
        let mut parts = self.partitions.lock().unwrap_or_else(|e| e.into_inner());
        let p = parts.get_mut(&partition)?;
        // Not tracked: the partition was reset while this record ran.
        if !p.in_flight.remove(&offset) {
            return None;
        }
        let done_through = match p.in_flight.first() {
            Some(oldest_unfinished) => oldest_unfinished - 1,
            None => p.newest?,
        };
        if p.committed.is_none_or(|c| done_through > c) {
            p.committed = Some(done_through);
            Some(done_through)
        } else {
            None
        }
    }

    /// The partition was assigned or revoked: forget it.
    pub fn reset(&self, partition: i32) {
        self.partitions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&partition);
    }

    /// Records handed out and not yet completed, over all partitions.
    pub fn in_flight(&self) -> usize {
        self.partitions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|p| p.in_flight.len())
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_order_completion_advances_each_time() {
        let t = OffsetTracker::default();
        for o in 10..13 {
            t.begin(0, o);
        }
        assert_eq!(t.complete(0, 10), Some(10));
        assert_eq!(t.complete(0, 11), Some(11));
        assert_eq!(t.complete(0, 12), Some(12));
        assert_eq!(t.in_flight(), 0);
    }

    #[test]
    fn out_of_order_completion_waits_for_the_oldest() {
        let t = OffsetTracker::default();
        for o in 7..=9 {
            t.begin(0, o);
        }
        assert_eq!(t.complete(0, 9), None, "7 and 8 are still running");
        assert_eq!(t.complete(0, 8), None, "7 is still running");
        assert_eq!(
            t.complete(0, 7),
            Some(9),
            "now everything through 9 is done, in one step"
        );
    }

    #[test]
    fn a_long_task_holds_the_commit_but_not_the_ones_before_it() {
        let t = OffsetTracker::default();
        for o in 1..=4 {
            t.begin(0, o);
        }
        assert_eq!(t.complete(0, 1), Some(1));
        assert_eq!(t.complete(0, 3), None, "2 is still running");
        assert_eq!(t.complete(0, 4), None);
        assert_eq!(t.complete(0, 2), Some(4));
    }

    #[test]
    fn gaps_in_the_log_do_not_block_progress() {
        // Offsets 3 and 4 hold no records (control batches, compaction).
        let t = OffsetTracker::default();
        t.begin(0, 2);
        t.begin(0, 5);
        assert_eq!(t.complete(0, 5), None);
        assert_eq!(t.complete(0, 2), Some(5));
    }

    #[test]
    fn partitions_are_independent() {
        let t = OffsetTracker::default();
        t.begin(0, 1);
        t.begin(1, 100);
        t.begin(0, 2);
        assert_eq!(t.complete(1, 100), Some(100));
        assert_eq!(t.complete(0, 2), None, "partition 0 still has 1 in flight");
        assert_eq!(t.complete(0, 1), Some(2));
    }

    #[test]
    fn completing_something_unknown_does_nothing() {
        let t = OffsetTracker::default();
        assert_eq!(t.complete(0, 5), None);
        t.begin(0, 1);
        assert_eq!(t.complete(0, 99), None);
        assert_eq!(t.complete(0, 1), Some(1));
        assert_eq!(
            t.complete(0, 1),
            None,
            "a duplicate acknowledgement is ignored"
        );
    }

    #[test]
    fn reset_forgets_a_partition_so_stale_completions_cannot_commit() {
        let t = OffsetTracker::default();
        t.begin(0, 10);
        t.begin(0, 11);
        t.reset(0);
        assert_eq!(
            t.complete(0, 10),
            None,
            "finished after the partition was revoked"
        );
        assert_eq!(t.in_flight(), 0);
        // Re-assigned and re-read from an earlier committed position.
        t.begin(0, 10);
        assert_eq!(t.complete(0, 10), Some(10));
    }

    #[test]
    fn a_position_that_moves_backwards_discards_the_old_bookkeeping() {
        let t = OffsetTracker::default();
        for o in 50..=55 {
            t.begin(0, o);
        }
        assert_eq!(t.complete(0, 50), Some(50));
        // The partition came back at an earlier offset without a reset: the
        // old high-water mark (55) must not be committed over unread records.
        t.begin(0, 40);
        t.begin(0, 41);
        assert_eq!(t.complete(0, 41), None, "40 is still running");
        assert_eq!(t.complete(0, 40), Some(41), "not 55");
        assert_eq!(
            t.complete(0, 55),
            None,
            "a stale task from before the move is ignored"
        );
    }
}
