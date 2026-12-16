// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "utils/tts_delivery_lag.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <thread>

namespace tt::utils {
namespace {

constexpr uint64_t kMs = 1000;

TEST(TtsPlaybackClock, ChunksInTimeLeaveNoSilence) {
  TtsPlaybackClock clock;
  // 200 ms chunks handed every 150 ms: the listener always has audio.
  for (uint64_t i = 0; i < 10; ++i) {
    EXPECT_EQ(clock.onHanded(1000 * kMs + i * 150 * kMs, 200 * kMs), 0u) << i;
  }
}

TEST(TtsPlaybackClock, ALateChunkCountsTheSilenceAndPlaybackResumesFromIt) {
  TtsPlaybackClock clock;
  EXPECT_EQ(clock.onHanded(0, 100 * kMs), 0u);
  EXPECT_EQ(clock.onHanded(90 * kMs, 100 * kMs), 0u);  // played out at 200 ms
  // Handed at 258 ms: 58 ms after the listener ran out.
  EXPECT_EQ(clock.onHanded(258 * kMs, 100 * kMs), 58 * kMs);
  // Playback resumed at 258 ms, so this chunk (due at 358 ms) is in time.
  EXPECT_EQ(clock.onHanded(350 * kMs, 100 * kMs), 0u);
  EXPECT_EQ(clock.onHanded(460 * kMs, 100 * kMs), 2 * kMs);
}

TEST(TtsDeliveryLag, ReportsPercentilesMaxAndLateChunksPerInterval) {
  TtsDeliveryLag lag;
  const uint64_t t0 = 5000 * kMs;
  EXPECT_FALSE(lag.takeIfDue(t0, 10000 * kMs));  // starts the interval
  // 98 chunks at 2 ms, one at 30 ms, one at 158 ms (a hole), two of them late.
  for (int i = 0; i < 98; ++i) {
    lag.record(t0, t0 + 2 * kMs + 100, 0);
  }
  lag.record(t0, t0 + 30 * kMs, 0);
  lag.record(t0, t0 + 158 * kMs, 40 * kMs);
  lag.record(0, t0, 5 * kMs);  // no scheduler time: only lateness counts
  EXPECT_FALSE(lag.takeIfDue(t0 + 9999 * kMs, 10000 * kMs));
  const auto p = lag.takeIfDue(t0 + 10000 * kMs, 10000 * kMs);
  ASSERT_TRUE(p);
  EXPECT_EQ(p->chunks, 101u);
  EXPECT_EQ(p->lagP50Ms, 3u);  // bucket [2, 3) ms, reported by its upper edge
  EXPECT_EQ(p->lagP99Ms, 31u);
  EXPECT_EQ(p->lagMaxUs, 158 * kMs);
  EXPECT_EQ(p->lateChunks, 2u);
  EXPECT_EQ(p->lateMaxUs, 40 * kMs);
  // The next interval starts empty and says nothing until a chunk comes.
  EXPECT_FALSE(lag.takeIfDue(t0 + 30000 * kMs, 10000 * kMs));
  lag.record(t0 + 30000 * kMs, t0 + 30001 * kMs, 0);
  const auto q = lag.takeIfDue(t0 + 30001 * kMs, 10000 * kMs);
  ASSERT_TRUE(q);
  EXPECT_EQ(q->chunks, 1u);
  EXPECT_EQ(q->lagMaxUs, 1 * kMs);
  EXPECT_EQ(q->lateChunks, 0u);
}

TEST(TtsDeliveryLag, LagsPastTwoSecondsLandInTheLastBucket) {
  TtsDeliveryLag lag;
  lag.takeIfDue(1, 10);
  lag.record(1, 1 + 5000 * kMs, 0);
  const auto p = lag.takeIfDue(100, 10);
  ASSERT_TRUE(p);
  EXPECT_EQ(p->lagP99Ms, 2000u);
  EXPECT_EQ(p->lagMaxUs, 5000 * kMs);
}

TEST(TtsDrainMeter, FindsTheBusiestSecondAndCountsEveryMessage) {
  TtsDrainMeter meter;
  auto* slot = meter.registerThisThread();
  ASSERT_NE(slot, nullptr);
  const uint64_t start = 100 * 1000 * kMs;
  // 3 messages in one second, 5 in the next, 2 in the one after.
  for (uint64_t i = 0; i < 3; ++i) TtsDrainMeter::onMessage(slot, start + i * kMs);
  for (uint64_t i = 0; i < 5; ++i) TtsDrainMeter::onMessage(slot, start + 1000 * kMs + i * kMs);
  for (uint64_t i = 0; i < 2; ++i) TtsDrainMeter::onMessage(slot, start + 2000 * kMs + i * kMs);
  const auto first = meter.take(steadyNowUs() + 2000 * kMs);
  EXPECT_EQ(first.peakPerSecond, 5u);
  // 10 messages over just over 2 s of wall time.
  EXPECT_GE(first.msgsPerSecond, 4u);
  EXPECT_LE(first.msgsPerSecond, 5u);
  // The next interval starts over.
  TtsDrainMeter::onMessage(slot, start + 3000 * kMs);
  const auto second = meter.take(steadyNowUs() + 11 * 1000 * kMs);
  EXPECT_EQ(second.peakPerSecond, 1u);
  meter.unregister(slot);
}

TEST(TtsDrainMeter, ReadsTheDrainThreadsCpuTimeAgainstWallTime) {
  // A drain thread that never waits shows near 100%; one that only waits
  // shows near 0%. Each is read from another thread, as the reporter does.
  auto measure = [](bool spin) {
    TtsDrainMeter meter;
    std::atomic<bool> registered{false};
    std::atomic<bool> stop{false};
    std::thread drain([&] {
      auto* slot = meter.registerThisThread();
      registered = true;
      volatile uint64_t sink = 0;
      while (!stop) {
        if (spin) {
          sink = sink + 1;
        } else {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
      }
      meter.unregister(slot);
    });
    while (!registered) std::this_thread::yield();
    meter.take(steadyNowUs());
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const double pct = meter.take(steadyNowUs()).cpuPct;
    stop = true;
    drain.join();
    return pct;
  };
  EXPECT_GT(measure(true), 60.0);
  EXPECT_LT(measure(false), 20.0);
}

TEST(TtsDrainMeter, AThreadThatLeftIsNoLongerRead) {
  TtsDrainMeter meter;
  std::thread drain([&] {
    auto* slot = meter.registerThisThread();
    TtsDrainMeter::onMessage(slot, steadyNowUs());
    meter.unregister(slot);
  });
  drain.join();
  const auto r = meter.take(steadyNowUs());
  EXPECT_EQ(r.msgsPerSecond, 0u);
  EXPECT_EQ(r.peakPerSecond, 0u);
  EXPECT_EQ(r.cpuPct, 0.0);
}

}  // namespace
}  // namespace tt::utils
