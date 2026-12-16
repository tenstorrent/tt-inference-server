// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "runtime/runners/blaze_runner/tts_queued_cancels.hpp"

#include <gtest/gtest.h>

using tt::runners::blaze::QueuedCancels;
using namespace std::chrono_literals;

namespace {
const QueuedCancels::Clock::time_point t0{};
}

TEST(TtsQueuedCancels, ATaskCancelledBeforeItArrivesIsTakenOnce) {
  QueuedCancels cancels(8, 60s);
  cancels.remember(7, t0);
  EXPECT_FALSE(cancels.take(8, t0 + 1s));
  EXPECT_TRUE(cancels.take(7, t0 + 1s));
  EXPECT_FALSE(cancels.take(7, t0 + 2s)) << "a task id is dropped once";
  EXPECT_EQ(cancels.size(), 0u);
}

TEST(TtsQueuedCancels, ACancelForAFinishedTaskAgesOut) {
  QueuedCancels cancels(8, 60s);
  cancels.remember(7, t0);
  cancels.remember(9, t0 + 30s);
  EXPECT_FALSE(cancels.take(7, t0 + 61s));
  EXPECT_EQ(cancels.size(), 1u);
  EXPECT_TRUE(cancels.take(9, t0 + 61s));
}

TEST(TtsQueuedCancels, TheOldestGoesWhenFull) {
  QueuedCancels cancels(3, 60s);
  for (uint32_t id = 1; id <= 5; ++id) {
    cancels.remember(id, t0 + std::chrono::seconds(id));
  }
  EXPECT_EQ(cancels.size(), 3u);
  EXPECT_FALSE(cancels.take(1, t0 + 6s));
  EXPECT_FALSE(cancels.take(2, t0 + 6s));
  EXPECT_TRUE(cancels.take(3, t0 + 6s));
  EXPECT_TRUE(cancels.take(5, t0 + 6s));
}

TEST(TtsQueuedCancels, ACancelRepeatedKeepsItsNewestTime) {
  QueuedCancels cancels(8, 60s);
  cancels.remember(7, t0);
  cancels.remember(7, t0 + 50s);
  // The first record ages out at 60 s; the entry from 50 s must survive it.
  EXPECT_TRUE(cancels.take(7, t0 + 70s));
}
