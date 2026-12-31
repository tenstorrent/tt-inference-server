// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Optional job-level attempt budget on a shared filesystem. Lock a stable
//! inode, not the state file we replace. No HTTP bodies or headers on disk.
use crate::bus::{Headers, OutRecord};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use uuid::Uuid;

// Poll a contended cross-host lock at most four times per second per waiter.
// This is a latency/I/O tradeoff, not a measured filesystem timeout. Yield
// the runtime thread while another processor may be doing a long HTTP call.
const JOURNAL_RETRY_INTERVAL: Duration = Duration::from_millis(250);

// No file is the initial (idle) state, represented by Running(0). I/O
// errors leave the last durable state intact and retry the same operation.
// Only a transition that changes recovery behavior needs a distinct state.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub(super) enum State {
    Running(u32),
    Pending {
        topic: String,
        metadata: String,
        timestamp_ms: i64,
        // None means the first send has not started. Older journals omitted
        // this field and could have sent, so verify them from offset zero.
        #[serde(default = "legacy_cursor")]
        scan_from: Option<i64>,
    },
    Done,
    Failed(super::replay::Failure),
    ReplayExpired,
    ReplayRejected,
    Recovered {
        processor: String,
        outcome: String,
        status: u16,
        job_id: Option<String>,
    },
}

fn legacy_cursor() -> Option<i64> {
    Some(0)
}

struct Files {
    _lock: File,
    dir: PathBuf,
    id: Uuid,
}

pub(super) struct Journal {
    files: Arc<Files>,
    pub state: State,
}

async fn durable<T: Send + 'static>(op: impl Fn() -> io::Result<T> + Send + Sync + 'static) -> T {
    let op = Arc::new(op);
    loop {
        let op = op.clone();
        match tokio::task::spawn_blocking(move || op()).await {
            Ok(Ok(v)) => return v,
            Ok(Err(e)) if e.kind() == io::ErrorKind::WouldBlock => {}
            Ok(Err(e)) => {
                tracing::error!(error=%e,"retry journal unavailable; withholding task acknowledgement")
            }
            Err(e) => tracing::error!(error=%e,"retry journal worker failed"),
        }
        tokio::time::sleep(JOURNAL_RETRY_INTERVAL).await;
    }
}

impl Journal {
    pub async fn open(dir: PathBuf, id: Uuid) -> Self {
        durable(move || {
            let lock = File::options()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(dir.join(format!("{id}.lock")))?;
            lock.try_lock().map_err(io::Error::from)?;
            let state = match fs::read(dir.join(id.to_string())) {
                Ok(data) => serde_json::from_slice(&data)?,
                Err(e) if e.kind() == io::ErrorKind::NotFound => State::Running(0),
                Err(e) => return Err(e),
            };
            Ok(Self {
                files: Arc::new(Files {
                    _lock: lock,
                    dir: dir.clone(),
                    id,
                }),
                state,
            })
        })
        .await
    }

    pub async fn save(&self, state: State) {
        self.write(
            self.files.dir.clone(),
            "",
            serde_json::to_vec(&state).expect("journal state"),
        )
        .await
    }

    pub async fn index(&self, metadata: Vec<u8>) {
        self.write(self.files.dir.clone(), ".letter", metadata)
            .await
    }

    pub async fn write(&self, dir: PathBuf, suffix: &'static str, data: Vec<u8>) {
        self.write_locked(move |files| {
            let name = format!("{}{suffix}", files.id);
            let tmp = dir.join(format!("{name}.tmp"));
            let mut options = File::options();
            options.write(true).create(true).truncate(true);
            #[cfg(unix)]
            std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
            let mut file = options.open(&tmp)?;
            file.write_all(&data)?;
            file.sync_all()?;
            fs::rename(tmp, dir.join(&name))?;
            File::open(&dir)?.sync_all()
        })
        .await
    }

    // A cancelled Tokio task cannot stop an already running blocking write.
    // Keep the lock in that write through the rename and directory sync.
    async fn write_locked(&self, op: impl Fn(&Files) -> io::Result<()> + Send + Sync + 'static) {
        let files = self.files.clone();
        durable(move || op(&files)).await
    }

    pub fn pending(&self) -> Option<(OutRecord, Option<i64>)> {
        if let State::Pending {
            topic,
            metadata,
            timestamp_ms,
            scan_from,
        } = &self.state
        {
            Some((
                OutRecord {
                    topic: topic.as_str().into(),
                    partition: Some(0),
                    key: self.files.id.to_string().into(),
                    headers: Headers::default(),
                    payload: metadata.clone().into(),
                    timestamp_ms: *timestamp_ms,
                },
                *scan_from,
            ))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn cancelled_writer_keeps_the_lock_until_blocking_io_finishes() {
        let dir = tempfile::tempdir().unwrap();
        let id = Uuid::now_v7();
        let journal = Journal::open(dir.path().into(), id).await;
        let (started, mut waiting) = tokio::sync::mpsc::unbounded_channel();
        let (release, blocked) = std::sync::mpsc::channel();
        let blocked = std::sync::Mutex::new(blocked);
        let writer = tokio::spawn(async move {
            journal
                .write_locked(move |_| {
                    started.send(()).unwrap();
                    blocked.lock().unwrap().recv().unwrap();
                    Ok(())
                })
                .await;
        });
        waiting.recv().await.unwrap();
        writer.abort();
        assert!(writer.await.unwrap_err().is_cancelled());
        let lock = File::options()
            .read(true)
            .write(true)
            .open(dir.path().join(format!("{id}.lock")))
            .unwrap();
        let result = lock.try_lock();
        release.send(()).unwrap();
        assert!(matches!(result, Err(fs::TryLockError::WouldBlock)));
        tokio::time::timeout(Duration::from_secs(3), Journal::open(dir.path().into(), id))
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn journal_reopens_and_serializes_overlapping_deliveries() {
        let dir = tempfile::tempdir().unwrap();
        let id = Uuid::now_v7();
        let open = || Journal::open(dir.path().into(), id);
        let first = open().await;
        first.save(State::Running(1)).await;
        assert!(
            tokio::time::timeout(Duration::from_millis(40), open())
                .await
                .is_err()
        );
        drop(first);
        let second = open().await;
        assert_eq!(second.state, State::Running(1));
        second
            .save(State::Pending {
                topic: "dead".into(),
                metadata: "{}".into(),
                timestamp_ms: 123,
                scan_from: Some(42),
            })
            .await;
        drop(second);
        let recovered = open().await;
        let (record, from) = recovered.pending().unwrap();
        assert_eq!(from, Some(42));
        assert_eq!(record.timestamp_ms, 123);
        assert_eq!(record.key, id.to_string());
        recovered.save(State::Done).await;
        drop(recovered);
        assert_eq!(open().await.state, State::Done);
        assert_eq!(
            Journal::open(dir.path().into(), Uuid::now_v7()).await.state,
            State::Running(0)
        );
    }
}
