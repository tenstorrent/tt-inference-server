// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <pthread.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <mutex>
#include <optional>

namespace tt::utils {

// Microseconds on the steady clock: the scheduler stamps audio with the same
// clock, and every process on the host shares it.
inline uint64_t steadyNowUs() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

// The listener's side of one stream, as seen where its bytes are handed to
// the connection: playback starts with the first audio, and a chunk handed
// after everything before it has already played leaves the listener without
// audio for the difference. Network time is not counted. One stream, one
// thread.
class TtsPlaybackClock {
 public:
  // Returns how long the listener had been without audio when this chunk was
  // handed over (0 when it was in time), then counts the chunk as sent.
  uint64_t onHanded(uint64_t nowUs, uint64_t chunkAudioUs) {
    if (!started_) {
      started_ = true;
      startUs_ = nowUs;
    }
    const uint64_t playedOutAt = startUs_ + audioUs_;
    const uint64_t silentUs = nowUs > playedOutAt ? nowUs - playedOutAt : 0;
    // After a gap the listener resumes from the new chunk, so later chunks
    // are judged against that, not against the original start.
    startUs_ += silentUs;
    audioUs_ += chunkAudioUs;
    return silentUs;
  }

 private:
  bool started_ = false;
  uint64_t startUs_ = 0;
  uint64_t audioUs_ = 0;
};

// Per interval, across all streams of the process: how long audio took from
// the scheduler handing it over to its bytes reaching the connection, and how
// many chunks came too late for the listener. Any thread.
class TtsDeliveryLag {
 public:
  struct Period {
    uint64_t chunks = 0;
    uint64_t lagP50Ms = 0;
    uint64_t lagP99Ms = 0;
    uint64_t lagMaxUs = 0;
    uint64_t lateChunks = 0;      // the listener had run out of audio
    uint64_t lateMaxUs = 0;       // the longest such silence
  };

  static TtsDeliveryLag& instance() {
    static TtsDeliveryLag lag;
    return lag;
  }

  // `emitUs` 0: the chunk carries no scheduler time (only lateness counts).
  void record(uint64_t emitUs, uint64_t nowUs, uint64_t silentUs) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++chunks_;
    if (emitUs != 0 && nowUs >= emitUs) {
      const uint64_t lagUs = nowUs - emitUs;
      ++timed_;
      lagMaxUs_ = std::max(lagMaxUs_, lagUs);
      ++buckets_[std::min<uint64_t>(lagUs / 1000, kBuckets - 1)];
    }
    if (silentUs > 0) {
      ++late_;
      lateMaxUs_ = std::max(lateMaxUs_, silentUs);
    }
  }

  // The interval's numbers once `everyUs` has passed since the last ones
  // (and at least one chunk came), resetting them; otherwise nothing.
  std::optional<Period> takeIfDue(uint64_t nowUs, uint64_t everyUs) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (periodStartUs_ == 0) {
      periodStartUs_ = nowUs;
    }
    if (nowUs < periodStartUs_ + everyUs || chunks_ == 0) {
      return std::nullopt;
    }
    Period p;
    p.chunks = chunks_;
    p.lagP50Ms = percentileMs(0.50);
    p.lagP99Ms = percentileMs(0.99);
    p.lagMaxUs = lagMaxUs_;
    p.lateChunks = late_;
    p.lateMaxUs = lateMaxUs_;
    buckets_.fill(0);
    chunks_ = timed_ = late_ = lagMaxUs_ = lateMaxUs_ = 0;
    periodStartUs_ = nowUs;
    return p;
  }

 private:
  static constexpr uint64_t kBuckets = 2000;  // 1 ms each; the last is 1999+

  // Upper edge of the bucket holding the q-th lag, in ms.
  uint64_t percentileMs(double q) const {
    if (timed_ == 0) {
      return 0;
    }
    const auto rank = static_cast<uint64_t>(q * static_cast<double>(timed_ - 1)) + 1;
    uint64_t seen = 0;
    for (uint64_t i = 0; i < kBuckets; ++i) {
      seen += buckets_[i];
      if (seen >= rank) {
        return i + 1;
      }
    }
    return kBuckets;
  }

  std::mutex mutex_;
  std::array<uint64_t, kBuckets> buckets_{};
  uint64_t chunks_ = 0;
  uint64_t timed_ = 0;
  uint64_t late_ = 0;
  uint64_t lagMaxUs_ = 0;
  uint64_t lateMaxUs_ = 0;
  uint64_t periodStartUs_ = 0;
};

// The audio drain threads (one per worker), seen from the line that reports
// delivery: how many messages they took, the most in any one second, and how
// much of the wall time they spent on CPU. A drain thread near 100% is the
// limit of audio delivery. Each drain thread writes only its own slot, with
// one clock read per message; the thread CPU clocks are read once per report.
class TtsDrainMeter {
 public:
  struct Slot {
    std::atomic<bool> used{false};
    clockid_t clock{};
    std::atomic<uint64_t> msgs{0};
    std::atomic<uint64_t> second{0};
    std::atomic<uint64_t> inSecond{0};
    std::atomic<uint64_t> peak{0};
    // Reporter only.
    uint64_t lastMsgs = 0;
    uint64_t lastCpuNs = 0;
    uint64_t lastWallUs = 0;
  };

  struct Reading {
    double cpuPct = 0;           // the busiest drain thread
    uint64_t msgsPerSecond = 0;  // all drain threads, interval average
    uint64_t peakPerSecond = 0;  // the busiest second of any drain thread
  };

  static TtsDrainMeter& instance() {
    static TtsDrainMeter meter;
    return meter;
  }

  // Drain thread, once before its loop. nullptr when every slot is taken (the
  // thread then goes unmetered).
  Slot* registerThisThread() {
    clockid_t clock{};
    if (pthread_getcpuclockid(pthread_self(), &clock) != 0) {
      return nullptr;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (Slot& slot : slots_) {
      if (!slot.used.load(std::memory_order_relaxed)) {
        slot.clock = clock;
        slot.msgs.store(0, std::memory_order_relaxed);
        slot.inSecond.store(0, std::memory_order_relaxed);
        slot.peak.store(0, std::memory_order_relaxed);
        slot.lastMsgs = 0;
        slot.lastCpuNs = cpuNs(clock);
        slot.lastWallUs = steadyNowUs();
        slot.used.store(true, std::memory_order_release);
        return &slot;
      }
    }
    return nullptr;
  }

  // Drain thread, before it exits.
  void unregister(Slot* slot) {
    if (slot != nullptr) {
      std::lock_guard<std::mutex> lock(mutex_);
      slot->used.store(false, std::memory_order_release);
    }
  }

  // Drain thread, once per message it takes off the queue.
  static void onMessage(Slot* slot, uint64_t nowUs) {
    if (slot == nullptr) {
      return;
    }
    slot->msgs.store(slot->msgs.load(std::memory_order_relaxed) + 1,
                     std::memory_order_relaxed);
    const uint64_t second = nowUs / 1000000;
    uint64_t n = 1;
    if (second == slot->second.load(std::memory_order_relaxed)) {
      n = slot->inSecond.load(std::memory_order_relaxed) + 1;
    } else {
      slot->second.store(second, std::memory_order_relaxed);
    }
    slot->inSecond.store(n, std::memory_order_relaxed);
    if (n > slot->peak.load(std::memory_order_relaxed)) {
      slot->peak.store(n, std::memory_order_relaxed);
    }
  }

  // Since the previous reading (or each thread's start).
  Reading take(uint64_t nowUs) {
    std::lock_guard<std::mutex> lock(mutex_);
    Reading r;
    uint64_t msgs = 0;
    uint64_t wallUs = 0;
    for (Slot& slot : slots_) {
      if (!slot.used.load(std::memory_order_acquire)) {
        continue;
      }
      const uint64_t cpu = cpuNs(slot.clock);
      const uint64_t m = slot.msgs.load(std::memory_order_relaxed);
      const uint64_t wall = nowUs > slot.lastWallUs ? nowUs - slot.lastWallUs : 0;
      if (wall > 0 && cpu >= slot.lastCpuNs) {
        r.cpuPct = std::max(r.cpuPct, static_cast<double>(cpu - slot.lastCpuNs) /
                                          10.0 / static_cast<double>(wall));
      }
      msgs += m - slot.lastMsgs;
      wallUs = std::max(wallUs, wall);
      r.peakPerSecond = std::max(
          r.peakPerSecond, slot.peak.exchange(0, std::memory_order_relaxed));
      slot.lastMsgs = m;
      slot.lastCpuNs = cpu;
      slot.lastWallUs = nowUs;
    }
    r.msgsPerSecond = wallUs == 0 ? 0 : msgs * 1000000 / wallUs;
    return r;
  }

 private:
  static constexpr size_t kMaxDrains = 16;

  static uint64_t cpuNs(clockid_t clock) {
    timespec ts{};
    if (clock_gettime(clock, &ts) != 0) {
      return 0;
    }
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
           static_cast<uint64_t>(ts.tv_nsec);
  }

  std::mutex mutex_;
  std::array<Slot, kMaxDrains> slots_{};
};

}  // namespace tt::utils
