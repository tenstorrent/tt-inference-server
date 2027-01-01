// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! An in-process bus with the delivery semantics the portal relies on, for
//! testing the whole request path without a broker, and for failures a real
//! broker will not produce on demand:
//!
//! Task consumers compete for deliveries. Replies go to the addressed sender,
//! and job calls reach either all subscribers or one processor.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::{broadcast, mpsc};

use super::{Bus, BusError, Consumer, Delivery, OutRecord, Producer, RecvError, SendError};

#[derive(Clone)]
pub struct MemoryBus {
    inner: Arc<Inner>,
}

struct Inner {
    completions_topic: String,
    topics: Mutex<HashMap<String, Arc<TaskTopic>>>,
    casts: Mutex<HashMap<String, Arc<Cast>>>,
    faults: Mutex<Faults>,
    sent: Mutex<Vec<(Arc<str>, Delivery)>>,
    acked: Mutex<Vec<(String, u64)>>,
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
    next_tag: AtomicU64,
}

struct TaskTopic {
    tx: mpsc::UnboundedSender<Delivery>,
    rx: tokio::sync::Mutex<mpsc::UnboundedReceiver<Delivery>>,
    next_tag: AtomicU64,
}

impl TaskTopic {
    fn new() -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        Self {
            tx,
            rx: tokio::sync::Mutex::new(rx),
            next_tag: AtomicU64::new(1),
        }
    }
}

impl MemoryBus {
    pub fn new(completions_topic: &str) -> Self {
        Self {
            inner: Arc::new(Inner {
                completions_topic: completions_topic.to_string(),
                topics: Mutex::new(HashMap::new()),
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
                    next_tag: AtomicU64::new(0),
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

    /// `(topic, delivery_tag)` of every acknowledged record.
    pub fn acked(&self) -> Vec<(String, u64)> {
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
            delivery_tag: 0,
            timestamp_ms: Some(rec.timestamp_ms),
            key: Some(rec.key.clone()),
            headers: rec.headers.clone(),
            payload: rec.payload.clone(),
        };
        if is_completion {
            let instance = rec
                .headers
                .get_str(crate::envelope::key::REPLY_TO)
                .unwrap_or_default();
            let key = super::rabbit::instance_key(&rec.topic, instance)
                .map_err(|e| SendError::Failed(e.into()))?;
            let _ = self.cast(&key).tx.send(d.clone());
        } else if let Some(cast) = {
            let casts = inner.casts.lock().unwrap();
            if casts.contains_key(&*rec.topic) {
                let key = super::rabbit::job_key(&rec.topic, &rec.headers)
                    .map_err(|e| SendError::Failed(e.into()))?;
                let target = casts.get(&key).ok_or(SendError::Unroutable)?;
                if key != rec.topic.as_ref() && target.tx.receiver_count() == 0 {
                    return Err(SendError::Unroutable);
                }
                Some(target.clone())
            } else {
                None
            }
        } {
            d.delivery_tag = cast.next_tag.fetch_add(1, Ordering::Relaxed);
            let _ = cast.tx.send(d.clone());
        } else {
            let t = self.topic(&rec.topic);
            d.delivery_tag = t.next_tag.fetch_add(1, Ordering::Relaxed);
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

    async fn ack(&self, delivery_tag: u64) {
        self.bus
            .acked
            .lock()
            .unwrap()
            .push((self.name.clone(), delivery_tag));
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
    async fn ack(&self, _: u64) {}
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

    async fn ack(&self, _delivery_tag: u64) {}

    async fn close(&self) {}
}

#[async_trait]
impl Bus for MemoryBus {
    fn producer(&self) -> Arc<dyn Producer> {
        Arc::new(self.clone())
    }

    async fn tasks(&self, topic: &str, _prefetch: usize) -> Result<Arc<dyn Consumer>, BusError> {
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
        let key = super::rabbit::instance_key(topic, &reply.instance).map_err(BusError::new)?;
        self.broadcast(&key).await
    }

    async fn broadcast(&self, topic: &str) -> Result<Arc<dyn Consumer>, BusError> {
        Ok(Arc::new(MemoryReplies {
            rx: tokio::sync::Mutex::new(self.cast(topic).tx.subscribe()),
        }))
    }

    async fn job_calls(&self, topic: &str, instance: &str) -> Result<Arc<dyn Consumer>, BusError> {
        let shared = self.broadcast(topic).await?;
        let key = super::rabbit::instance_key(topic, instance).map_err(BusError::new)?;
        Ok(Arc::new(MemoryJobCalls {
            shared,
            targeted: self.broadcast(&key).await?,
        }))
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

    fn record(topic: &str, key: &str) -> OutRecord {
        OutRecord {
            topic: topic.into(),
            key: Bytes::from(key.to_string()),
            headers: Headers::default(),
            payload: Bytes::from(format!("payload-{key}")),
            timestamp_ms: 1,
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_idle_topic_never_waits_during_an_admission_poll() {
        let bus = MemoryBus::new("done");
        let idle = bus.tasks("idle", 1).await.unwrap();
        let busy = bus.tasks("busy", 1).await.unwrap();
        bus.send(record("busy", "1")).await.unwrap();
        let start = tokio::time::Instant::now();
        assert!(idle.poll_task().await.unwrap().is_none());
        assert!(busy.poll_task().await.unwrap().is_some());
        assert_eq!(start.elapsed(), Duration::ZERO);
        bus.send(record("idle", "2")).await.unwrap();
        assert!(idle.poll_task().await.unwrap().is_some());
    }

    #[tokio::test]
    async fn a_task_goes_to_exactly_one_of_the_competing_consumers() {
        let bus = MemoryBus::new("done");
        let a = bus.tasks("image", 8).await.unwrap();
        let b = bus.tasks("image", 8).await.unwrap();
        for i in 0..10 {
            bus.send(record("image", &i.to_string())).await.unwrap();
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

    fn address(instance: &str) -> crate::envelope::ReplyAddress {
        crate::envelope::ReplyAddress {
            topic: "done".into(),
            instance: instance.into(),
        }
    }

    #[tokio::test]
    async fn rabbit_replies_reach_only_the_addressed_sender() {
        let bus = MemoryBus::new("done");
        let a = bus.completions(&address("sender-a")).await.unwrap();
        let b = bus.completions(&address("sender-b")).await.unwrap();
        for name in ["sender-a", "sender-b"] {
            let mut reply = record("done", name);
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
    async fn a_broadcast_topic_reaches_every_reader_from_when_it_started() {
        let bus = MemoryBus::new("done");
        let a = bus.broadcast("calls").await.unwrap();
        bus.send(record("calls", "first")).await.unwrap();
        let b = bus.broadcast("calls").await.unwrap();
        bus.send(record("calls", "second")).await.unwrap();
        assert_eq!(a.recv().await.unwrap().payload, "payload-first");
        assert_eq!(a.recv().await.unwrap().payload, "payload-second");
        assert_eq!(b.recv().await.unwrap().payload, "payload-second");
        assert_eq!(bus.backlog("calls"), 0, "it is not also a task queue");
    }

    #[tokio::test]
    async fn injected_faults_fail_sends_and_hide_topics() {
        let bus = MemoryBus::new("done");
        bus.fail_next_sends(2, SendError::QueueFull);
        assert!(matches!(
            bus.send(record("t", "1")).await,
            Err(SendError::QueueFull)
        ));
        assert!(matches!(
            bus.send(record("t", "2")).await,
            Err(SendError::QueueFull)
        ));
        assert!(bus.send(record("t", "3")).await.is_ok());
        assert_eq!(bus.sent("t").len(), 1, "failed sends are not recorded");

        bus.set_existing_topics(["a"]);
        let missing = bus.missing_topics(&["a".into(), "b".into()]).await.unwrap();
        assert_eq!(missing, ["b"]);
    }
}
