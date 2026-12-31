// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! AMQP 0-9-1. One channel per subscription keeps delivery tags local.
use super::*;
use crate::config::Config;
use futures_util::StreamExt;
use lapin::{
    BasicProperties, Channel, Confirmation, Connection, ConnectionProperties, ExchangeKind,
    options::*,
    tcp::{OwnedIdentity, OwnedTLSConfig},
    types::{AMQPValue, FieldTable},
};
use tokio::sync::{Mutex, watch};

pub(crate) const AMQP_DELIVERY: i32 = -1;

pub(super) fn instance_key(topic: &str, instance: &str) -> Result<String, &'static str> {
    let key = format!("{topic}:{instance}");
    if instance.is_empty() || key.len() > 255 {
        return Err("missing RabbitMQ instance or routing key exceeds 255 bytes");
    }
    Ok(key)
}

pub(super) fn job_key(topic: &str, headers: &Headers) -> Result<String, &'static str> {
    match headers.get_str(crate::envelope::key::POLL_OWNER) {
        Some(owner) => instance_key(topic, owner),
        None => Ok(topic.to_owned()),
    }
}

pub struct RabbitBus {
    connection: Connection,
    publisher: Arc<Publisher>,
    pub(super) fatal: Arc<kafka::Fatal>,
}
struct Publisher {
    channel: Channel,
    exchange: String,
    max_message_size: usize,
    queues: Vec<String>,
    completion: String,
    jobs: Option<String>,
    dlq: Option<String>,
}
enum Intake {
    Pull(String),
    Push(Mutex<lapin::Consumer>),
}

struct Subscription {
    channel: Channel,
    intake: Intake,
    ephemeral: bool,
    dlq: bool,
    fatal: Arc<kafka::Fatal>,
}

impl RabbitBus {
    pub async fn connect(config: &Config) -> anyhow::Result<Arc<Self>> {
        let r = config.rabbitmq.as_ref().expect("RabbitMQ config");
        let url = std::env::var(&r.url_env)
            .map_err(|_| anyhow::anyhow!("missing RabbitMQ URL in {}", r.url_env))?;
        anyhow::ensure!(url.starts_with("amqps://"), "RabbitMQ requires amqps://");
        let tls = OwnedTLSConfig {
            cert_chain: r
                .tls
                .ca_file
                .as_ref()
                .map(std::fs::read_to_string)
                .transpose()?,
            identity: match (&r.tls.cert_file, &r.tls.key_file) {
                (Some(cert), Some(key)) => Some(OwnedIdentity::PKCS8 {
                    pem: std::fs::read(cert)?,
                    key: std::fs::read(key)?,
                }),
                (None, None) => None,
                _ => anyhow::bail!("incomplete RabbitMQ identity"),
            },
        };
        let connection = Connection::connect_with_config(
            &url,
            ConnectionProperties::default(),
            tls,
            lapin::runtime::default_runtime()?,
        )
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "RabbitMQ connection failed, check endpoint, TLS, credentials and vhost"
            )
        })?;
        let channel = connection.create_channel().await?;
        channel.confirm_select(Default::default()).await?;
        Ok(Arc::new(Self {
            connection,
            publisher: Arc::new(Publisher {
                channel,
                exchange: r.exchange.clone(),
                max_message_size: r.max_message_size.as_usize(),
                queues: config
                    .topics
                    .keys()
                    .chain(config.processor.dead_letter_topic.iter())
                    .cloned()
                    .collect(),
                completion: config.completions.topic.clone(),
                jobs: config.jobs.as_ref().map(|j| j.topic.clone()),
                dlq: config.processor.dead_letter_topic.clone(),
            }),
            fatal: Default::default(),
        }))
    }

    pub async fn topology(&self, create: bool) -> anyhow::Result<()> {
        let p = &self.publisher;
        p.channel
            .exchange_declare(
                p.exchange.as_str().into(),
                ExchangeKind::Direct,
                ExchangeDeclareOptions {
                    durable: true,
                    passive: !create,
                    ..Default::default()
                },
                Default::default(),
            )
            .await?;
        for q in &p.queues {
            let mut args = FieldTable::default();
            args.insert(
                "x-queue-type".into(),
                AMQPValue::LongString("quorum".into()),
            );
            args.insert("x-delivery-limit".into(), AMQPValue::LongInt(-1));
            let queue = p
                .channel
                .queue_declare(
                    q.as_str().into(),
                    QueueDeclareOptions {
                        durable: true,
                        passive: !create,
                        ..Default::default()
                    },
                    args,
                )
                .await?;
            if create {
                self.bind(q, q).await?;
            }
            println!(
                "{} ready={} subscriptions={}",
                q,
                queue.message_count(),
                queue.consumer_count()
            );
        }
        Ok(())
    }

    async fn bind(&self, queue: &str, key: &str) -> lapin::Result<()> {
        self.publisher
            .channel
            .queue_bind(
                queue.into(),
                self.publisher.exchange.as_str().into(),
                key.into(),
                Default::default(),
                Default::default(),
            )
            .await
    }

    pub(super) fn monitor(
        self: Arc<Self>,
        mut stop: watch::Receiver<bool>,
    ) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            while !*stop.borrow() {
                tokio::select! {
                    _=stop.changed()=>break,
                    _=tokio::time::sleep(Duration::from_secs(1))=>{
                        if !self.publisher.healthy(){self.fatal.trip("RabbitMQ channel disconnected");break;}
                    }
                }
            }
        })
    }

    async fn subscribe(
        &self,
        key: &str,
        prefetch: Option<usize>,
        extra_binding: Option<&str>,
    ) -> lapin::Result<Arc<dyn Consumer>> {
        let channel = self.connection.create_channel().await?;
        let ephemeral = prefetch.is_none();
        let dlq = self.publisher.dlq.as_deref() == Some(key);
        // Generation queues have no AMQP subscription or prefetched messages.
        // The processor calls basic.get only after checking server readiness and acquiring a queue slot.
        if !ephemeral && !dlq {
            return Ok(Arc::new(Subscription {
                channel,
                intake: Intake::Pull(key.to_owned()),
                ephemeral,
                dlq,
                fatal: self.fatal.clone(),
            }));
        }
        let queue = if let Some(n) = prefetch {
            channel
                .basic_qos(n.clamp(1, u16::MAX as usize) as u16, Default::default())
                .await?;
            key.into()
        } else {
            let q = channel
                .queue_declare(
                    "".into(),
                    QueueDeclareOptions {
                        exclusive: true,
                        auto_delete: true,
                        ..Default::default()
                    },
                    Default::default(),
                )
                .await?;
            self.bind(q.name().as_str(), key).await?;
            if let Some(target) = extra_binding {
                self.bind(q.name().as_str(), target).await?;
            }
            q.name().clone()
        };
        let consumer = channel
            .basic_consume(
                queue,
                "".into(),
                BasicConsumeOptions {
                    no_ack: ephemeral,
                    ..Default::default()
                },
                Default::default(),
            )
            .await?;
        Ok(Arc::new(Subscription {
            channel,
            intake: Intake::Push(Mutex::new(consumer)),
            ephemeral,
            dlq,
            fatal: self.fatal.clone(),
        }))
    }
}

#[async_trait]
impl Bus for RabbitBus {
    fn producer(&self) -> Arc<dyn Producer> {
        self.publisher.clone()
    }
    async fn read_at(&self, _: &str, _: i32, _: i64) -> Result<Option<Delivery>, BusError> {
        Err(BusError::new("RabbitMQ queues have no retained offsets"))
    }
    fn retained_log(&self) -> bool {
        false
    }
    async fn probe_dead_letter(
        &self,
        _: &OutRecord,
        _: Option<i64>,
    ) -> Result<DeadLetterProbe, BusError> {
        Err(BusError::new("AMQP queues do not support offset probes"))
    }
    async fn tasks(
        &self,
        topic: &str,
        _: &str,
        prefetch: usize,
    ) -> Result<Arc<dyn Consumer>, BusError> {
        self.subscribe(topic, Some(prefetch), None)
            .await
            .map_err(BusError::new)
    }
    async fn completions(
        &self,
        reply: &crate::envelope::ReplyAddress,
    ) -> Result<Arc<dyn Consumer>, BusError> {
        let key = instance_key(&reply.topic, &reply.instance).map_err(BusError::new)?;
        self.subscribe(&key, None, None)
            .await
            .map_err(BusError::new)
    }
    async fn broadcast(&self, topic: &str) -> Result<Arc<dyn Consumer>, BusError> {
        self.subscribe(topic, None, None)
            .await
            .map_err(BusError::new)
    }
    async fn job_calls(&self, topic: &str, instance: &str) -> Result<Arc<dyn Consumer>, BusError> {
        let target = instance_key(topic, instance).map_err(BusError::new)?;
        self.subscribe(topic, None, Some(&target))
            .await
            .map_err(BusError::new)
    }
    async fn partition_count(&self, _: &str) -> Result<usize, BusError> {
        Err(BusError::new("RabbitMQ does not use partitions"))
    }
    async fn missing_topics(&self, topics: &[String]) -> Result<Vec<String>, BusError> {
        let ch = self
            .connection
            .create_channel()
            .await
            .map_err(BusError::new)?;
        for q in topics.iter().filter(|q| self.publisher.queues.contains(q)) {
            ch.queue_declare(
                q.as_str().into(),
                QueueDeclareOptions {
                    passive: true,
                    ..Default::default()
                },
                Default::default(),
            )
            .await
            .map_err(BusError::new)?;
        }
        ch.close(200, "checked".into())
            .await
            .map_err(BusError::new)?;
        Ok(vec![])
    }
}

// Length-prefixed metadata preserves duplicate binary headers. Large media
// bodies stay binary. Dead letters bypass this codec and contain JSON only.
pub(crate) fn encode(key: &[u8], headers: &Headers, time: i64, body: &[u8]) -> Vec<u8> {
    let meta = serde_json::to_vec(&(
        key,
        headers
            .iter()
            .map(|(k, v)| (k, v.as_ref()))
            .collect::<Vec<_>>(),
        time,
    ))
    .expect("serializable record");
    let mut buf = Vec::with_capacity(4 + meta.len() + body.len());
    buf.extend_from_slice(&(meta.len() as u32).to_be_bytes());
    buf.extend(meta);
    buf.extend_from_slice(body);
    buf
}
pub(crate) fn decode(data: Vec<u8>, tag: i64) -> Option<Delivery> {
    let len = u32::from_be_bytes(data.get(..4)?.try_into().ok()?) as usize;
    type Meta = (Vec<u8>, Vec<(String, Vec<u8>)>, i64);
    let (key, fields, time): Meta = serde_json::from_slice(data.get(4..4 + len)?).ok()?;
    let mut headers = Headers::with_capacity(fields.len());
    for (k, v) in fields {
        headers.push(k, v);
    }
    Some(Delivery {
        partition: AMQP_DELIVERY,
        offset: tag,
        timestamp_ms: Some(time),
        key: Some(key.into()),
        headers,
        payload: Bytes::from(data).slice(4 + len..),
    })
}

fn check_size(data: &[u8], limit: usize) -> Result<(), SendError> {
    if data.len() > limit {
        return Err(SendError::TooLarge);
    }
    Ok(())
}

#[async_trait]
impl Producer for Publisher {
    async fn send(&self, r: OutRecord) -> Result<(), SendError> {
        use crate::envelope::{KIND_COMPLETION, key};
        let completion = r.headers.get_str(key::KIND) == Some(KIND_COMPLETION);
        if completion != (r.topic.as_ref() == self.completion) {
            return Err(SendError::Failed("invalid completion destination".into()));
        }
        let durable = self.queues.iter().any(|q| q == r.topic.as_ref());
        let targeted = self.jobs.as_deref() == Some(r.topic.as_ref())
            && r.headers.get(key::POLL_OWNER).is_some();
        let key = if completion {
            instance_key(
                &self.completion,
                r.headers.get_str(key::REPLY_TO).unwrap_or_default(),
            )
            .map_err(|e| SendError::Failed(e.into()))?
        } else if self.jobs.as_deref() == Some(r.topic.as_ref()) {
            job_key(&r.topic, &r.headers).map_err(|e| SendError::Failed(e.into()))?
        } else {
            r.topic.to_string()
        };
        let mut props = BasicProperties::default().with_delivery_mode(if durable { 2 } else { 1 });
        let data = if self.dlq.as_deref() == Some(&r.topic) {
            props = props
                .with_message_id(
                    std::str::from_utf8(&r.key)
                        .map_err(|_| SendError::Failed("invalid ID".into()))?
                        .into(),
                )
                .with_content_type("application/json".into());
            r.payload
        } else {
            encode(&r.key, &r.headers, r.timestamp_ms, &r.payload).into()
        };
        // An oversized AMQP publish closes the channel shared by all callers.
        check_size(&data, self.max_message_size)?;
        let fail = |_: lapin::Error| SendError::Failed("RabbitMQ publish failed".into());
        match self
            .channel
            .basic_publish(
                self.exchange.as_str().into(),
                key.as_str().into(),
                BasicPublishOptions {
                    mandatory: durable || targeted,
                    ..Default::default()
                },
                &data,
                props,
            )
            .await
            .map_err(fail)?
            .await
            .map_err(fail)?
        {
            Confirmation::Ack(None) => Ok(()),
            // Only a matching NO_ROUTE return proves no processor received
            // this operation. A missing confirm is ambiguous.
            Confirmation::Ack(Some(msg))
                if msg.reply_code == 312
                    && msg.delivery.routing_key.as_str() == key
                    && msg.delivery.data.as_slice() == data.as_ref() =>
            {
                Err(SendError::Unroutable)
            }
            _ => Err(SendError::Failed(
                "unroutable or unconfirmed RabbitMQ publication".into(),
            )),
        }
    }
    fn healthy(&self) -> bool {
        self.channel.status().connected()
    }
    async fn flush(&self, _: Duration) {} // Each send awaits its own confirmation.
}

#[async_trait]
impl Consumer for Subscription {
    async fn recv(&self) -> Result<Delivery, RecvError> {
        loop {
            if let Some(d) = self.poll_task().await? {
                return Ok(d);
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    async fn poll_task(&self) -> Result<Option<Delivery>, RecvError> {
        let msg = match &self.intake {
            Intake::Pull(queue) => {
                // Never time out a get and reuse the channel. A late delivery
                // would otherwise remain unacknowledged until disconnect.
                match self
                    .channel
                    .basic_get(queue.as_str().into(), BasicGetOptions { no_ack: false })
                    .await
                {
                    Ok(Some(message)) => message.delivery,
                    Ok(None) => return Ok(None),
                    Err(_) => {
                        self.fatal.trip("RabbitMQ basic.get failed");
                        return Err(RecvError::Closed);
                    }
                }
            }
            Intake::Push(consumer) => {
                let Some(Ok(msg)) = consumer.lock().await.next().await else {
                    self.fatal.trip("RabbitMQ subscription ended");
                    return Err(RecvError::Closed);
                };
                msg
            }
        };
        let tag = msg.delivery_tag;
        if self.dlq {
            return Ok(Some(Delivery {
                partition: AMQP_DELIVERY,
                offset: tag as i64,
                timestamp_ms: None,
                key: msg
                    .properties
                    .message_id()
                    .as_ref()
                    .map(|id| Bytes::copy_from_slice(id.as_str().as_bytes())),
                headers: Headers::default(),
                payload: msg.data.into(),
            }));
        }
        if let Some(d) = decode(msg.data, tag as i64) {
            return Ok(Some(d));
        }
        if !self.ephemeral
            && self
                .channel
                .basic_reject(tag, BasicRejectOptions { requeue: false })
                .await
                .is_err()
        {
            self.fatal.trip("RabbitMQ reject failed");
        }
        Err(RecvError::Transient(
            "invalid RabbitMQ record discarded".into(),
        ))
    }
    async fn ack(&self, _: i32, tag: i64) {
        if !self.ephemeral
            && self
                .channel
                .basic_ack(tag as u64, Default::default())
                .await
                .is_err()
        {
            self.fatal.trip("RabbitMQ acknowledgement failed");
        }
    }
    async fn close(&self) {
        let _ = self.channel.close(200, "shutdown".into()).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replies_use_the_exact_sender_key() {
        assert_eq!(instance_key("done", "sender-1").unwrap(), "done:sender-1");
        assert!(instance_key("done", "").is_err());
        assert!(instance_key("done", &"s".repeat(250)).is_ok());
        assert!(instance_key("done", &"s".repeat(251)).is_err());
    }

    #[test]
    fn only_targeted_polls_use_the_processor_binding() {
        let topic = "request-portal.jobs";
        let mut h = Headers::default();
        assert_eq!(job_key(topic, &h).unwrap(), topic);
        h.push(crate::envelope::key::POLL_OWNER, "processor-dc1");
        assert_eq!(
            job_key(topic, &h).unwrap(),
            "request-portal.jobs:processor-dc1"
        );
        assert!(job_key(&"x".repeat(249), &h).is_err());
    }

    #[test]
    fn publish_limit_includes_framing_and_allows_the_next_message() {
        let headers = Headers::default();
        let frame = encode(b"id", &headers, 123, &[]);
        let limit = frame.len() + 8;
        let large = encode(b"id", &headers, 123, &[0; 9]);
        assert!(matches!(
            check_size(&large, limit),
            Err(SendError::TooLarge)
        ));
        let small = encode(b"id", &headers, 123, &[0; 8]);
        assert!(check_size(&small, limit).is_ok());
    }

    #[test]
    fn binary_round_trip() {
        let mut h = Headers::default();
        h.push("x", vec![255]);
        h.push("x", "again");
        let mut data = encode(b"id", &h, 123, b"\0body");
        assert!(decode(data[..5].to_vec(), 1).is_none());
        let d = decode(std::mem::take(&mut data), 42).unwrap();
        assert_eq!(d.headers, h);
        assert_eq!(d.payload, &b"\0body"[..]);
        assert_eq!(d.timestamp_ms, Some(123));
        assert_eq!(d.offset, 42);
    }
}
