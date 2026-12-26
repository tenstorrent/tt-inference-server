// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! The requests parked in the sender, waiting for their completion.
//!
//! A request registers *before* it is produced, so a completion can never
//! arrive for an id nobody is listening for yet. The registration removes
//! itself when it is dropped, whichever way the request ends: answered, timed
//! out, or abandoned by a client that hung up (hyper drops the handler's future
//! when the connection closes). Nothing leaks.

use std::sync::Arc;
use std::time::Duration;

use dashmap::DashMap;
use tokio::sync::oneshot;
use uuid::Uuid;

use crate::envelope::Completion;

#[derive(Default)]
pub struct Pending {
    waiting: DashMap<Uuid, oneshot::Sender<Completion>>,
}

pub enum Wait {
    Done(Box<Completion>),
    TimedOut,
    /// The sender is shutting down and will not receive it.
    Closed,
}

impl Pending {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn register(self: &Arc<Self>, id: Uuid) -> Registration {
        let (tx, rx) = oneshot::channel();
        self.waiting.insert(id, tx);
        Registration {
            pending: self.clone(),
            id,
            rx,
        }
    }

    /// Hand a completion to its request. `false` if nobody is waiting for it:
    /// the caller gave up, or this is a duplicate (a task that ran twice).
    pub fn complete(&self, completion: Completion) -> bool {
        match self.waiting.remove(&completion.id) {
            Some((_, tx)) => tx.send(completion).is_ok(),
            None => false,
        }
    }

    pub fn len(&self) -> usize {
        self.waiting.len()
    }

    pub fn is_empty(&self) -> bool {
        self.waiting.is_empty()
    }

    /// Wake every waiter with [`Wait::Closed`].
    pub fn close(&self) {
        self.waiting.clear();
    }
}

pub struct Registration {
    pending: Arc<Pending>,
    id: Uuid,
    rx: oneshot::Receiver<Completion>,
}

impl Registration {
    pub async fn wait(mut self, timeout: Duration) -> Wait {
        match tokio::time::timeout(timeout, &mut self.rx).await {
            Ok(Ok(c)) => Wait::Done(Box::new(c)),
            Ok(Err(_)) => Wait::Closed,
            Err(_) => Wait::TimedOut,
        }
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        self.pending.waiting.remove(&self.id);
    }
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use super::*;
    use crate::envelope::Outcome;

    fn completion(id: Uuid) -> Completion {
        Completion {
            id,
            reply_to: "s".into(),
            outcome: Outcome::Ok,
            status: 200,
            headers: vec![],
            body: Bytes::from_static(b"ok"),
            queue_ms: None,
            exec_ms: None,
            attempts: 1,
            processor: "p".into(),
            detail: None,
            verdict: None,
        }
    }

    #[tokio::test]
    async fn a_completion_reaches_exactly_its_request() {
        let pending = Pending::new();
        let (a, b) = (Uuid::now_v7(), Uuid::now_v7());
        let (ra, rb) = (pending.register(a), pending.register(b));
        assert_eq!(pending.len(), 2);

        assert!(pending.complete(completion(b)));
        match rb.wait(Duration::from_secs(1)).await {
            Wait::Done(c) => assert_eq!(c.id, b),
            _ => panic!("b was not completed"),
        }
        assert!(matches!(
            ra.wait(Duration::from_millis(20)).await,
            Wait::TimedOut
        ));
        assert!(
            pending.is_empty(),
            "both registrations cleaned up after themselves"
        );
    }

    #[tokio::test]
    async fn a_duplicate_or_stray_completion_is_dropped() {
        let pending = Pending::new();
        let id = Uuid::now_v7();
        let reg = pending.register(id);
        assert!(pending.complete(completion(id)));
        assert!(
            !pending.complete(completion(id)),
            "second delivery of the same id"
        );
        assert!(
            !pending.complete(completion(Uuid::now_v7())),
            "nobody waits for it"
        );
        assert!(matches!(
            reg.wait(Duration::from_secs(1)).await,
            Wait::Done(_)
        ));
    }

    #[tokio::test]
    async fn dropping_the_registration_unregisters_it() {
        let pending = Pending::new();
        let id = Uuid::now_v7();
        drop(pending.register(id));
        assert!(pending.is_empty());
        assert!(
            !pending.complete(completion(id)),
            "an abandoned request takes no completion"
        );
    }

    #[tokio::test]
    async fn closing_wakes_every_waiter() {
        let pending = Pending::new();
        let reg = pending.register(Uuid::now_v7());
        pending.close();
        assert!(matches!(
            reg.wait(Duration::from_secs(5)).await,
            Wait::Closed
        ));
    }

    #[tokio::test]
    async fn many_concurrent_requests_each_get_their_own_answer() {
        let pending = Pending::new();
        let ids: Vec<Uuid> = (0..2000).map(|_| Uuid::now_v7()).collect();
        let waiters: Vec<_> = ids
            .iter()
            .map(|id| {
                let reg = pending.register(*id);
                tokio::spawn(async move { reg.wait(Duration::from_secs(5)).await })
            })
            .collect();
        for id in ids.iter().rev() {
            assert!(pending.complete(completion(*id)));
        }
        for (id, w) in ids.iter().zip(waiters) {
            match w.await.unwrap() {
                Wait::Done(c) => assert_eq!(c.id, *id),
                _ => panic!("lost a completion"),
            }
        }
    }
}
