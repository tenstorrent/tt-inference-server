// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! An in-process bus with the delivery semantics the portal relies on, for
//! testing the whole request path without a broker, and for failures a real
//! broker will not produce on demand:
//!
//! - a task topic is a queue shared by every consumer of it (one consumer
//!   group), each record going to exactly one of them;
//! - the completions topic is partitioned, an explicit partition on a record
//!   is honoured, and a reader of a partition sees every record on it from the
//!   moment it started reading (like `assign` at the end offset);
//! - a topic somebody reads with `broadcast` reaches every such reader, from
//!   the moment each started reading.
//!
//! It is deliberately not a model of Kafka (no rebalancing, no retention);
//! the real thing is covered by the tests that run against Redpanda.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::{broadcast, mpsc};

use super::{Bus, BusError, Consumer, Delivery, OutRecord, Producer, RecvError, SendError};

const TASK_PARTITIONS: usize = 4;

#[derive(Clone)]
pub struct MemoryBus {
    queue_mode: bool,
    inner: Arc<Inner>,
}

struct Inner {
    completions_topic: String,
    completion_partitions: usize,
    topics: Mutex<HashMap<String, Arc<TaskTopic>>>,
    replies: Vec<broadcast::Sender<Delivery>>,
    reply_offsets: Vec<AtomicI64>,
    casts: Mutex<HashMap<String, Arc<Cast>>>,
    faults: Mutex<Faults>,
    sent: Mutex<Vec<(Arc<str>, Delivery)>>,
    acked: Mutex<Vec<(String, i32, i64)>>,
    healthy: AtomicBool,
}

#[derive(Default)]
struct Faults {
    fail_next: Vec<SendError>,
    fail_next_completions: Vec<SendError>,
    panic_completion: bool,
    drop_completions: bool,
    known_topics: Option<HashSet<String>>,
    task_send_delay: Duration,
}

/// A topic that every reader reads whole.
struct Cast {
    tx: broadcast::Sender<Delivery>,
    next_offset: AtomicI64,
}

struct TaskTopic {
    tx: mpsc::UnboundedSender<Delivery>,
    rx: tokio::sync::Mutex<mpsc::UnboundedReceiver<Delivery>>,
    next_offset: Mutex<[i64; TASK_PARTITIONS]>,
}

impl TaskTopic {
    fn new() -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        Self {
            tx,
            rx: tokio::sync::Mutex::new(rx),
            next_offset: Mutex::new([0; TASK_PARTITIONS]),
        }
    }
}

impl MemoryBus {
    /// Model competing consumers without a retained source log.
    pub fn queue_mode(mut self, enabled: bool) -> Self {
        self.queue_mode = enabled;
        self
    }

    pub fn new(completions_topic: &str, completion_partitions: usize) -> Self {
        let (replies, reply_offsets) = (0..completion_partitions)
            .map(|_| (broadcast::channel(65_536).0, AtomicI64::new(0)))
            .unzip();
        Self {
            queue_mode: false,
            inner: Arc::new(Inner {
                completions_topic: completions_topic.to_string(),
                completion_partitions,
                topics: Mutex::new(HashMap::new()),
                replies,
                reply_offsets,
                casts: Mutex::new(HashMap::new()),
                faults: Mutex::new(Faults::default()),
                sent: Mutex::new(Vec::new()),
                acked: Mutex::new(Vec::new()),
                healthy: AtomicBool::new(true),
            }),
        }
    }

    fn topic(&self, name: &str) -> Arc<TaskTopic> {
        self.inner
            .topics
            .lock()
            .unwrap()
            .entry(name.to_string())
            .or_insert_with(|| Arc::new(TaskTopic::new()))
            .clone()
    }

    fn cast(&self, name: &str) -> Arc<Cast> {
        self.inner
            .casts
            .lock()
            .unwrap()
            .entry(name.to_string())
            .or_insert_with(|| {
                Arc::new(Cast {
                    tx: broadcast::channel(65_536).0,
                    next_offset: AtomicI64::new(0),
                })
            })
            .clone()
    }

    /// The next `n` sends fail with `error`.
    pub fn fail_next_sends(&self, n: usize, error: SendError) {
        let mut f = self.inner.faults.lock().unwrap();
        f.fail_next.extend((0..n).map(|_| error.clone()));
    }

    /// The next `n` sends to the completions topic fail with `error`; sends to
    /// the task topics are not affected.
    pub fn fail_next_completion_sends(&self, n: usize, error: SendError) {
        let mut f = self.inner.faults.lock().unwrap();
        f.fail_next_completions
            .extend((0..n).map(|_| error.clone()));
    }

    /// Every send to a task topic takes `delay` to be acknowledged, as when the
    /// brokers are slow or cannot be reached. A send that is given up on
    /// before then is not delivered at all.
    pub fn delay_task_sends(&self, delay: Duration) {
        self.inner.faults.lock().unwrap().task_send_delay = delay;
    }

    /// Inject a one-shot panic before the broker accepts a completion.
    pub fn panic_next_completion(&self) {
        self.inner.faults.lock().unwrap().panic_completion = true;
    }

    /// Accept completions but never deliver them (a lost reply path).
    pub fn drop_completions(&self, drop: bool) {
        self.inner.faults.lock().unwrap().drop_completions = drop;
    }

    /// Restrict which topics exist; others are reported missing.
    pub fn set_existing_topics<I: IntoIterator<Item = S>, S: Into<String>>(&self, topics: I) {
        self.inner.faults.lock().unwrap().known_topics =
            Some(topics.into_iter().map(Into::into).collect());
    }

    pub fn set_healthy(&self, healthy: bool) {
        self.inner.healthy.store(healthy, Ordering::Relaxed);
    }

    /// Every record ever sent to `topic`, oldest first.
    pub fn sent(&self, topic: &str) -> Vec<Delivery> {
        self.inner
            .sent
            .lock()
            .unwrap()
            .iter()
            .filter(|(t, _)| &**t == topic)
            .map(|(_, d)| d.clone())
            .collect()
    }

    /// `(topic, partition, offset)` of every acknowledged record.
    pub fn acked(&self) -> Vec<(String, i32, i64)> {
        self.inner.acked.lock().unwrap().clone()
    }

    /// Records sent to `topic` that no consumer has taken yet.
    pub fn backlog(&self, topic: &str) -> usize {
        let t = self.topic(topic);
        t.rx.try_lock().map(|rx| rx.len()).unwrap_or(0)
    }
}

#[async_trait]
impl Producer for MemoryBus {
    async fn send(&self, rec: OutRecord) -> Result<(), SendError> {
        let inner = &self.inner;
        let is_completion = *rec.topic == *inner.completions_topic;
        let stall = {
            let mut faults = inner.faults.lock().unwrap();
            if is_completion && std::mem::take(&mut faults.panic_completion) {
                drop(faults);
                panic!("injected completion panic");
            }
            if !faults.fail_next.is_empty() {
                return Err(faults.fail_next.remove(0));
            }
            if is_completion && !faults.fail_next_completions.is_empty() {
                return Err(faults.fail_next_completions.remove(0));
            }
            if is_completion && faults.drop_completions {
                return Ok(());
            }
            if is_completion {
                Duration::ZERO
            } else {
                faults.task_send_delay
            }
        };
        if !stall.is_zero() {
            tokio::time::sleep(stall).await;
        }

        let mut d = Delivery {
            partition: if self.queue_mode {
                super::rabbit::AMQP_DELIVERY
            } else {
                0
            },
            offset: 0,
            timestamp_ms: Some(rec.timestamp_ms),
            key: Some(rec.key.clone()),
            headers: rec.headers.clone(),
            payload: rec.payload.clone(),
        };
        if is_completion && self.queue_mode {
            let instance = rec
                .headers
                .get_str(crate::envelope::key::REPLY_TO)
                .unwrap_or_default();
            let key = super::rabbit::instance_key(&rec.topic, instance)
                .map_err(|e| SendError::Failed(e.into()))?;
            let _ = self.cast(&key).tx.send(d.clone());
        } else if is_completion {
            let p = rec.partition.unwrap_or(0).max(0) as usize % inner.completion_partitions;
            d.partition = p as i32;
            d.offset = inner.reply_offsets[p].fetch_add(1, Ordering::Relaxed);
            // No receivers is fine: nobody is listening on that partition.
            let _ = inner.replies[p].send(d.clone());
        } else if let Some(cast) = {
            let casts = inner.casts.lock().unwrap();
            if self.queue_mode && casts.contains_key(&*rec.topic) {
                let key = super::rabbit::job_key(&rec.topic, &rec.headers)
                    .map_err(|e| SendError::Failed(e.into()))?;
                let target = casts.get(&key).ok_or(SendError::Unroutable)?;
                if key != rec.topic.as_ref() && target.tx.receiver_count() == 0 {
                    return Err(SendError::Unroutable);
                }
                Some(target.clone())
            } else {
                casts.get(&*rec.topic).cloned()
            }
        } {
            d.offset = cast.next_offset.fetch_add(1, Ordering::Relaxed);
            let _ = cast.tx.send(d.clone());
        } else {
            let t = self.topic(&rec.topic);
            let p = rec
                .partition
                .map(|p| p.max(0) as usize % TASK_PARTITIONS)
                .unwrap_or_else(|| {
                    rec.key
                        .iter()
                        .fold(0usize, |h, b| h.wrapping_mul(31).wrapping_add(*b as usize))
                        % TASK_PARTITIONS
                });
            d.partition = p as i32;
            d.offset = {
                let mut next = t.next_offset.lock().unwrap();
                let o = next[p];
                next[p] += 1;
                o
            };
            if self.queue_mode {
                d.partition = super::rabbit::AMQP_DELIVERY;
            }
            t.tx.send(d.clone())
                .map_err(|_| SendError::Failed("topic closed".into()))?;
        }
        inner.sent.lock().unwrap().push((rec.topic.clone(), d));
        Ok(())
    }

    fn healthy(&self) -> bool {
        self.inner.healthy.load(Ordering::Relaxed)
    }

    async fn flush(&self, _timeout: Duration) {}
}

struct MemoryTasks {
    name: String,
    topic: Arc<TaskTopic>,
    bus: Arc<Inner>,
}

#[async_trait]
impl Consumer for MemoryTasks {
    async fn recv(&self) -> Result<Delivery, RecvError> {
        self.topic
            .rx
            .lock()
            .await
            .recv()
            .await
            .ok_or(RecvError::Closed)
    }

    async fn ack(&self, partition: i32, offset: i64) {
        self.bus
            .acked
            .lock()
            .unwrap()
            .push((self.name.clone(), partition, offset));
    }

    async fn close(&self) {}
}

struct MemoryJobCalls {
    shared: Arc<dyn Consumer>,
    targeted: Arc<dyn Consumer>,
}

#[async_trait]
impl Consumer for MemoryJobCalls {
    async fn recv(&self) -> Result<Delivery, RecvError> {
        tokio::select! {
            d = self.shared.recv() => d,
            d = self.targeted.recv() => d,
        }
    }
    async fn ack(&self, _: i32, _: i64) {}
    async fn close(&self) {}
}

struct MemoryReplies {
    rx: tokio::sync::Mutex<broadcast::Receiver<Delivery>>,
}

#[async_trait]
impl Consumer for MemoryReplies {
    async fn recv(&self) -> Result<Delivery, RecvError> {
        match self.rx.lock().await.recv().await {
            Ok(d) => Ok(d),
            Err(broadcast::error::RecvError::Lagged(n)) => {
                Err(RecvError::Transient(format!("fell behind by {n} records")))
            }
            Err(broadcast::error::RecvError::Closed) => Err(RecvError::Closed),
        }
    }

    async fn ack(&self, _partition: i32, _offset: i64) {}

    async fn close(&self) {}
}

#[async_trait]
impl Bus for MemoryBus {
    fn retained_log(&self) -> bool {
        !self.queue_mode
    }
    async fn read_at(
        &self,
        topic: &str,
        partition: i32,
        offset: i64,
    ) -> Result<Option<Delivery>, BusError> {
        assert!(!self.queue_mode);
        Ok(self
            .sent(topic)
            .into_iter()
            .find(|d| d.partition == partition && d.offset == offset))
    }

    async fn probe_dead_letter(
        &self,
        record: &OutRecord,
        from: Option<i64>,
    ) -> Result<super::DeadLetterProbe, BusError> {
        let sent = self.sent(&record.topic);
        let next = sent
            .iter()
            .filter(|r| r.partition == 0)
            .map(|r| r.offset + 1)
            .max()
            .unwrap_or(0);
        if let Some(start) = from {
            if !(0..=next).contains(&start) {
                return Err(BusError::new("invalid dead-letter cursor"));
            }
            for r in sent
                .iter()
                .filter(|r| r.partition == 0 && r.offset >= start)
            {
                if r.key.as_ref() == Some(&record.key) {
                    if r.payload != record.payload {
                        return Err(BusError::new("conflicting dead-letter metadata"));
                    }
                    return Ok(super::DeadLetterProbe::Present);
                }
            }
        }
        Ok(super::DeadLetterProbe::Absent { next })
    }

    fn producer(&self) -> Arc<dyn Producer> {
        Arc::new(self.clone())
    }

    async fn tasks(
        &self,
        topic: &str,
        _group: &str,
        _prefetch: usize,
    ) -> Result<Arc<dyn Consumer>, BusError> {
        Ok(Arc::new(MemoryTasks {
            name: topic.to_string(),
            topic: self.topic(topic),
            bus: self.inner.clone(),
        }))
    }

    async fn completions(
        &self,
        reply: &crate::envelope::ReplyAddress,
    ) -> Result<Arc<dyn Consumer>, BusError> {
        let topic = reply.topic.as_ref();
        if self.queue_mode {
            let key = super::rabbit::instance_key(topic, &reply.instance).map_err(BusError::new)?;
            return self.broadcast(&key).await;
        }
        let partition = reply
            .partition
            .ok_or_else(|| BusError::new("missing Kafka reply partition"))?;
        if topic != self.inner.completions_topic {
            return Err(BusError::new(format!(
                "{topic} is not the completions topic"
            )));
        }
        let rx = self
            .inner
            .replies
            .get(usize::try_from(partition).unwrap_or(usize::MAX))
            .ok_or_else(|| BusError::new(format!("partition {partition} does not exist")))?
            .subscribe();
        Ok(Arc::new(MemoryReplies {
            rx: tokio::sync::Mutex::new(rx),
        }))
    }

    async fn broadcast(&self, topic: &str) -> Result<Arc<dyn Consumer>, BusError> {
        Ok(Arc::new(MemoryReplies {
            rx: tokio::sync::Mutex::new(self.cast(topic).tx.subscribe()),
        }))
    }

    async fn job_calls(&self, topic: &str, instance: &str) -> Result<Arc<dyn Consumer>, BusError> {
        let shared = self.broadcast(topic).await?;
        if !self.queue_mode {
            return Ok(shared);
        }
        let key = super::rabbit::instance_key(topic, instance).map_err(BusError::new)?;
        Ok(Arc::new(MemoryJobCalls {
            shared,
            targeted: self.broadcast(&key).await?,
        }))
    }

    async fn partition_count(&self, topic: &str) -> Result<usize, BusError> {
        if topic == self.inner.completions_topic {
            Ok(self.inner.completion_partitions)
        } else {
            Ok(TASK_PARTITIONS)
        }
    }

    async fn missing_topics(&self, topics: &[String]) -> Result<Vec<String>, BusError> {
        let faults = self.inner.faults.lock().unwrap();
        Ok(match &faults.known_topics {
            None => Vec::new(),
            Some(known) => topics
                .iter()
                .filter(|t| !known.contains(*t))
                .cloned()
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use super::*;
    use crate::bus::Headers;

    fn record(topic: &str, key: &str, partition: Option<i32>) -> OutRecord {
        OutRecord {
            topic: topic.into(),
            partition,
            key: Bytes::from(key.to_string()),
            headers: Headers::default(),
            payload: Bytes::from(format!("payload-{key}")),
            timestamp_ms: 1,
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_idle_topic_never_waits_during_an_admission_poll() {
        let bus = MemoryBus::new("done", 1);
        let idle = bus.tasks("idle", "g", 1).await.unwrap();
        let busy = bus.tasks("busy", "g", 1).await.unwrap();
        bus.send(record("busy", "1", None)).await.unwrap();
        let start = tokio::time::Instant::now();
        assert!(idle.poll_task().await.unwrap().is_none());
        assert!(busy.poll_task().await.unwrap().is_some());
        assert_eq!(start.elapsed(), Duration::ZERO);
        bus.send(record("idle", "2", None)).await.unwrap();
        assert!(idle.poll_task().await.unwrap().is_some());
    }

    #[tokio::test]
    async fn a_task_goes_to_exactly_one_of_the_competing_consumers() {
        let bus = MemoryBus::new("done", 4);
        let a = bus.tasks("image", "g", 8).await.unwrap();
        let b = bus.tasks("image", "g", 8).await.unwrap();
        for i in 0..10 {
            bus.send(record("image", &i.to_string(), None))
                .await
                .unwrap();
        }
        let mut seen = HashSet::new();
        for i in 0..10 {
            let consumer = if i % 2 == 0 { &a } else { &b };
            let d = consumer.recv().await.unwrap();
            assert!(seen.insert(d.payload.clone()), "delivered twice");
        }
        assert_eq!(seen.len(), 10);
        assert_eq!(bus.backlog("image"), 0);
    }

    #[tokio::test]
    async fn offsets_are_per_partition_and_increasing() {
        let bus = MemoryBus::new("done", 4);
        let c = bus.tasks("t", "g", 1).await.unwrap();
        for _ in 0..8 {
            bus.send(record("t", "same-key", None)).await.unwrap();
        }
        for want in 0..8 {
            assert_eq!(c.recv().await.unwrap().offset, want);
        }
    }

    fn address(partition: Option<i32>, instance: &str) -> crate::envelope::ReplyAddress {
        crate::envelope::ReplyAddress {
            topic: "done".into(),
            partition,
            instance: instance.into(),
        }
    }

    #[tokio::test]
    async fn rabbit_replies_reach_only_the_addressed_sender() {
        let bus = MemoryBus::new("done", 1).queue_mode(true);
        let a = bus.completions(&address(None, "sender-a")).await.unwrap();
        let b = bus.completions(&address(None, "sender-b")).await.unwrap();
        for name in ["sender-a", "sender-b"] {
            let mut reply = record("done", name, None);
            reply.headers.push(
                crate::envelope::key::REPLY_TO,
                Bytes::from_static(name.as_bytes()),
            );
            bus.send(reply).await.unwrap();
        }
        assert_eq!(a.recv().await.unwrap().payload, "payload-sender-a");
        assert_eq!(b.recv().await.unwrap().payload, "payload-sender-b");
    }

    #[tokio::test]
    async fn completions_reach_every_reader_of_that_partition_only() {
        let bus = MemoryBus::new("done", 4);
        let a = bus.completions(&address(Some(2), "sender")).await.unwrap();
        let b = bus.completions(&address(Some(2), "sender")).await.unwrap();
        let other = bus.completions(&address(Some(3), "sender")).await.unwrap();
        bus.send(record("done", "k", Some(2))).await.unwrap();
        assert_eq!(a.recv().await.unwrap().payload, "payload-k");
        assert_eq!(b.recv().await.unwrap().payload, "payload-k");
        let nothing = tokio::time::timeout(Duration::from_millis(50), other.recv()).await;
        assert!(nothing.is_err(), "another partition must not see it");
    }

    #[tokio::test]
    async fn a_broadcast_topic_reaches_every_reader_from_when_it_started() {
        let bus = MemoryBus::new("done", 2);
        let a = bus.broadcast("calls").await.unwrap();
        bus.send(record("calls", "first", None)).await.unwrap();
        let b = bus.broadcast("calls").await.unwrap();
        bus.send(record("calls", "second", None)).await.unwrap();
        assert_eq!(a.recv().await.unwrap().payload, "payload-first");
        assert_eq!(a.recv().await.unwrap().payload, "payload-second");
        assert_eq!(b.recv().await.unwrap().payload, "payload-second");
        assert_eq!(bus.backlog("calls"), 0, "it is not also a task queue");
    }

    #[tokio::test]
    async fn a_reader_only_sees_what_is_sent_after_it_started() {
        let bus = MemoryBus::new("done", 2);
        bus.send(record("done", "early", Some(0))).await.unwrap();
        let late = bus.completions(&address(Some(0), "sender")).await.unwrap();
        bus.send(record("done", "later", Some(0))).await.unwrap();
        assert_eq!(late.recv().await.unwrap().payload, "payload-later");
    }

    #[tokio::test]
    async fn injected_faults_fail_sends_and_hide_topics() {
        let bus = MemoryBus::new("done", 2);
        bus.fail_next_sends(2, SendError::QueueFull);
        assert!(matches!(
            bus.send(record("t", "1", None)).await,
            Err(SendError::QueueFull)
        ));
        assert!(matches!(
            bus.send(record("t", "2", None)).await,
            Err(SendError::QueueFull)
        ));
        assert!(bus.send(record("t", "3", None)).await.is_ok());
        assert_eq!(bus.sent("t").len(), 1, "failed sends are not recorded");

        bus.set_existing_topics(["a"]);
        let missing = bus.missing_topics(&["a".into(), "b".into()]).await.unwrap();
        assert_eq!(missing, ["b"]);
    }
}
