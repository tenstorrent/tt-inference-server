// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "runtime/runners/blaze_runner/tts_outbox.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <optional>
#include <random>
#include <vector>

namespace tt::runners::blaze {
namespace {

struct Msg {
  uint32_t stream = 0;
  bool terminal = false;
  std::vector<uint32_t> samples;
};

// A fixed-capacity FIFO standing in for the queue to the main process.
struct BoundedFifo {
  size_t capacity;
  std::deque<Msg> items;
  size_t highWater = 0;

  bool tryPush(const Msg& m) {
    if (items.size() >= capacity) {
      return false;
    }
    items.push_back(m);
    highWater = std::max(highWater, items.size());
    return true;
  }
};

TEST(TtsOutbox, SendsAtOnceWhenThereIsRoom) {
  BoundedFifo fifo{2, {}};
  TtsOutbox<Msg> outbox([&](const Msg& m) { return fifo.tryPush(m); });
  EXPECT_TRUE(outbox.send({Msg{1, false, {1}}, std::nullopt}));
  EXPECT_FALSE(outbox.held());
  EXPECT_EQ(fifo.items.size(), 1u);
  EXPECT_EQ(outbox.stats().deferred, 0u);
}

TEST(TtsOutbox, HoldsWhatDoesNotFitAndKeepsTheOrder) {
  BoundedFifo fifo{1, {}};
  TtsOutbox<Msg> outbox([&](const Msg& m) { return fifo.tryPush(m); });
  EXPECT_TRUE(outbox.send({Msg{1, false, {1}}, std::nullopt}));
  EXPECT_FALSE(outbox.send({Msg{1, false, {2}}, std::nullopt}));
  // The terminal goes behind the held chunk even once there is room.
  EXPECT_FALSE(outbox.send({Msg{1, true, {}}, 7u}));
  EXPECT_EQ(outbox.heldCount(), 2u);
  EXPECT_EQ(outbox.stats().fullEvents, 1u);
  EXPECT_EQ(outbox.stats().deferred, 2u);
  EXPECT_EQ(outbox.stats().maxHeld, 2u);

  std::vector<std::optional<uint32_t>> sent;
  auto onSent = [&](const TtsOutbox<Msg>::Item& item) {
    sent.push_back(item.slotIdToEvict);
  };
  EXPECT_FALSE(outbox.flush(onSent));  // still full
  fifo.items.clear();
  EXPECT_FALSE(outbox.flush(onSent));  // room for one: the chunk
  ASSERT_EQ(fifo.items.size(), 1u);
  EXPECT_EQ(fifo.items.front().samples, std::vector<uint32_t>{2});
  fifo.items.clear();
  EXPECT_TRUE(outbox.flush(onSent));  // then the terminal, with its slot
  ASSERT_EQ(fifo.items.size(), 1u);
  EXPECT_TRUE(fifo.items.front().terminal);
  ASSERT_EQ(sent.size(), 2u);
  EXPECT_EQ(sent[0], std::nullopt);
  EXPECT_EQ(sent[1], std::optional<uint32_t>(7));
}

// 1000 live streams and a main process that stops draining for 500 ms: the
// runner loop as in BlazeTtsRunner::step (flush, then take audio from the
// scheduler only while nothing is held). No chunk may be lost and each
// stream's samples must arrive complete and in order.
struct StallResult {
  bool inOrder = true;
  std::vector<uint32_t> produced;
  std::vector<uint32_t> received;
  size_t ipcHighWater = 0;
  size_t engineHighWater = 0;
  uint64_t engineWaits = 0;
  bool engineEmpty = false;
  bool outboxHeld = false;
  TtsOutbox<int>::Stats stats;
};

StallResult run_drain_stall(int stallMs) {
  constexpr uint32_t kStreams = 1000;
  constexpr size_t kIpcCapacity = 1024;               // TTS_AUDIO_QUEUE_CAPACITY
  constexpr size_t kEngineCapacity = kStreams * 8;    // scheduler audio queue
  const int kProduceUntilMs = 2000 + stallMs + 1000;
  constexpr int kStallFromMs = 1000;
  const int kStallToMs = kStallFromMs + stallMs;
  constexpr int kDrainPerMs = 6;                      // ~6,000 chunks/s
  constexpr uint32_t kSamplesPerChunk = 16;

  std::mt19937 rng(7);
  // Each stream renders a chunk every 250-350 ms (about 3,300 chunks/s in
  // total), starting at a random phase.
  std::vector<int> period(kStreams);
  std::vector<int> nextAt(kStreams);
  std::vector<uint32_t> produced(kStreams, 0);  // samples produced so far
  for (uint32_t s = 0; s < kStreams; ++s) {
    period[s] = 250 + static_cast<int>(rng() % 101);
    nextAt[s] = static_cast<int>(rng() % period[s]);
  }

  std::deque<Msg> engine;  // the scheduler's output queue
  BoundedFifo ipc{kIpcCapacity, {}};
  TtsOutbox<Msg> outbox([&](const Msg& m) { return ipc.tryPush(m); });
  std::vector<uint32_t> received(kStreams, 0);
  uint64_t engineWaits = 0;
  size_t engineHighWater = 0;
  bool inOrder = true;

  auto consume = [&](int budget) {
    for (int i = 0; i < budget && !ipc.items.empty(); ++i) {
      const Msg m = std::move(ipc.items.front());
      ipc.items.pop_front();
      for (uint32_t v : m.samples) {
        if (v != received[m.stream]) {
          inOrder = false;
        }
        ++received[m.stream];
      }
    }
  };

  for (int ms = 0; ms < kProduceUntilMs + 5000; ++ms) {
    // The scheduler: a chunk is rendered only when its output queue has room.
    if (ms < kProduceUntilMs) {
      for (uint32_t s = 0; s < kStreams; ++s) {
        if (ms < nextAt[s]) {
          continue;
        }
        if (engine.size() >= kEngineCapacity) {
          ++engineWaits;
          continue;  // generation waits; tried again next ms
        }
        Msg m{s, false, {}};
        for (uint32_t i = 0; i < kSamplesPerChunk; ++i) {
          m.samples.push_back(produced[s]++);
        }
        engine.push_back(std::move(m));
        engineHighWater = std::max(engineHighWater, engine.size());
        nextAt[s] += period[s];
      }
    }
    // The runner.
    outbox.flush([](const TtsOutbox<Msg>::Item&) {});
    size_t drained = 0;
    while (drained < kIpcCapacity && !outbox.held() && !engine.empty()) {
      outbox.send({std::move(engine.front()), std::nullopt});
      engine.pop_front();
      ++drained;
    }
    // The main process.
    if (ms < kStallFromMs || ms >= kStallToMs) {
      consume(kDrainPerMs);
    }
  }

  StallResult r;
  r.inOrder = inOrder;
  r.produced = produced;
  r.received = received;
  r.ipcHighWater = ipc.highWater;
  r.engineHighWater = engineHighWater;
  r.engineWaits = engineWaits;
  r.engineEmpty = engine.empty();
  r.outboxHeld = outbox.held();
  r.stats.deferred = outbox.stats().deferred;
  r.stats.fullEvents = outbox.stats().fullEvents;
  r.stats.maxHeld = outbox.stats().maxHeld;
  return r;
}

void expect_every_sample(const StallResult& r) {
  EXPECT_TRUE(r.inOrder);
  for (size_t s = 0; s < r.produced.size(); ++s) {
    ASSERT_EQ(r.received[s], r.produced[s]) << "stream " << s << " lost audio";
  }
  EXPECT_TRUE(r.engineEmpty);
  EXPECT_FALSE(r.outboxHeld);
  EXPECT_EQ(r.ipcHighWater, 1024u);
  EXPECT_GT(r.stats.fullEvents, 0u);
  // Only the one chunk that did not fit is held by the runner.
  EXPECT_EQ(r.stats.maxHeld, 1u);
}

TEST(TtsOutbox, AHalfSecondDrainStallNeverCutsAStream) {
  const StallResult r = run_drain_stall(500);
  expect_every_sample(r);
  // The scheduler's queue (8 frames per stream) absorbs half a second.
  EXPECT_GT(r.engineHighWater, 500u);
  EXPECT_EQ(r.engineWaits, 0u);
}

TEST(TtsOutbox, AFiveSecondDrainStallHoldsGenerationBackAndLosesNothing) {
  // Five seconds outlast the scheduler's queue too: it fills, generation
  // waits, and every stream still gets all of its audio in order afterwards.
  const StallResult r = run_drain_stall(5000);
  expect_every_sample(r);
  EXPECT_EQ(r.engineHighWater, 8000u);
  EXPECT_GT(r.engineWaits, 0u);
}

// The burst repro's shape: the main process stalls for 500 ms, then all 1000
// streams start again in the same instant (clients whose streams were cut
// come straight back) with small early chunks, 4,300 messages a second
// against a drain of 4,000. Three times. Under the old rule a full queue
// stopped the stream it was sending for, and the restarts refilled the queue,
// so one slow moment fed itself. Here nothing stops and nothing is lost.
struct CascadeResult {
  StallResult r;
  size_t wouldHaveCut = 0;  // streams that met a full queue (cut by the old rule)
};

CascadeResult run_restart_cascade() {
  constexpr uint32_t kStreams = 1000;
  constexpr size_t kIpcCapacity = 1024;              // TTS_AUDIO_QUEUE_CAPACITY
  constexpr size_t kEngineCapacity = 1500 * 8;       // deployed: 1500 slots x 8
  constexpr int kStallMs = 500;
  constexpr int kWaves[] = {1000, 3500, 6000};       // stall starts
  constexpr int kProduceUntilMs = 8500;
  constexpr int kDrainPerMs = 4;                     // 4,000 chunks/s
  constexpr int kEarlyChunks = 6;
  constexpr int kEarlyPeriodMs = 233;                // 1000 streams: ~4,300/s
  constexpr int kSteadyPeriodMs = 300;               // ~3,300/s
  constexpr uint32_t kSamplesPerChunk = 16;

  std::mt19937 rng(11);
  std::vector<int> nextAt(kStreams);
  std::vector<int> earlyLeft(kStreams, 0);
  std::vector<uint32_t> produced(kStreams, 0);
  for (uint32_t s = 0; s < kStreams; ++s) {
    nextAt[s] = static_cast<int>(rng() % kSteadyPeriodMs);
  }
  std::deque<Msg> engine;
  BoundedFifo ipc{kIpcCapacity, {}};
  TtsOutbox<Msg> outbox([&](const Msg& m) { return ipc.tryPush(m); });
  std::vector<uint32_t> received(kStreams, 0);
  std::vector<bool> metFull(kStreams, false);
  uint64_t engineWaits = 0;
  size_t engineHighWater = 0;
  bool inOrder = true;

  auto stalled = [&](int ms) {
    for (int w : kWaves) {
      if (ms >= w && ms < w + kStallMs) {
        return true;
      }
    }
    return false;
  };
  for (int ms = 0; ms < kProduceUntilMs + 10000; ++ms) {
    for (int w : kWaves) {
      if (ms == w + kStallMs) {  // every stream starts again at once
        for (uint32_t s = 0; s < kStreams; ++s) {
          nextAt[s] = ms;
          earlyLeft[s] = kEarlyChunks;
        }
      }
    }
    if (ms < kProduceUntilMs) {
      for (uint32_t s = 0; s < kStreams; ++s) {
        if (ms < nextAt[s]) {
          continue;
        }
        if (engine.size() >= kEngineCapacity) {
          ++engineWaits;
          continue;
        }
        Msg m{s, false, {}};
        for (uint32_t i = 0; i < kSamplesPerChunk; ++i) {
          m.samples.push_back(produced[s]++);
        }
        engine.push_back(std::move(m));
        engineHighWater = std::max(engineHighWater, engine.size());
        nextAt[s] += earlyLeft[s] > 0 ? kEarlyPeriodMs : kSteadyPeriodMs;
        earlyLeft[s] = std::max(0, earlyLeft[s] - 1);
      }
    }
    outbox.flush([](const TtsOutbox<Msg>::Item&) {});
    size_t drained = 0;
    while (drained < kIpcCapacity && !outbox.held() && !engine.empty()) {
      const uint32_t stream = engine.front().stream;
      if (!outbox.send({std::move(engine.front()), std::nullopt})) {
        metFull[stream] = true;
      }
      engine.pop_front();
      ++drained;
    }
    if (!stalled(ms)) {
      for (int i = 0; i < kDrainPerMs && !ipc.items.empty(); ++i) {
        const Msg m = std::move(ipc.items.front());
        ipc.items.pop_front();
        for (uint32_t v : m.samples) {
          if (v != received[m.stream]) {
            inOrder = false;
          }
          ++received[m.stream];
        }
      }
    }
  }

  CascadeResult c;
  c.r.inOrder = inOrder;
  c.r.produced = produced;
  c.r.received = received;
  c.r.ipcHighWater = ipc.highWater;
  c.r.engineHighWater = engineHighWater;
  c.r.engineWaits = engineWaits;
  c.r.engineEmpty = engine.empty();
  c.r.outboxHeld = outbox.held();
  c.r.stats.deferred = outbox.stats().deferred;
  c.r.stats.fullEvents = outbox.stats().fullEvents;
  c.r.stats.maxHeld = outbox.stats().maxHeld;
  c.wouldHaveCut = static_cast<size_t>(std::count(metFull.begin(), metFull.end(), true));
  return c;
}

TEST(TtsOutbox, RestartWavesAfterStallsStopNothingAndLoseNothing) {
  const CascadeResult c = run_restart_cascade();
  expect_every_sample(c.r);
  // Each wave met a full queue at least once ...
  EXPECT_GE(c.r.stats.fullEvents, 3u);
  // ... where the old rule would have stopped streams.
  EXPECT_GT(c.wouldHaveCut, 0u);
  RecordProperty("would_have_cut", static_cast<int>(c.wouldHaveCut));
  RecordProperty("engine_high_water", static_cast<int>(c.r.engineHighWater));
}

}  // namespace
}  // namespace tt::runners::blaze
