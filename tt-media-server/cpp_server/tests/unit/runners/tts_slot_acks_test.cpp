// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "runtime/runners/blaze_runner/tts_slot_acks.hpp"

#include <gtest/gtest.h>

using tt::runners::blaze::evictAckClearsRequest;
using tt::runners::blaze::evictAckClearsSlot;
using tt::runners::blaze::stopAckFinishesTask;

TEST(TtsSlotAcks, AnEvictAckClearsTheSlotThatWaitsForIt) {
  EXPECT_TRUE(evictAckClearsSlot(true, 7, 7));
}

TEST(TtsSlotAcks, ALateEvictAckLeavesTheNextTaskOnTheSlot) {
  // Task 7 left the slot; the scheduler gave it to task 8 and acked that
  // ALLOCATE first. Task 7's EVICT ack arrives now, with task 8 running.
  EXPECT_FALSE(evictAckClearsSlot(false, 8, 7));
  // Task 8 is already tearing down as well: still not task 7's ack to take.
  EXPECT_FALSE(evictAckClearsSlot(true, 8, 7));
}

TEST(TtsSlotAcks, AnEvictAckForAnotherRequestKeepsTheSlotMapping) {
  EXPECT_TRUE(evictAckClearsRequest(7, 7));
  EXPECT_FALSE(evictAckClearsRequest(8, 7));
}

TEST(TtsSlotAcks, AStopAckFinishesTheTaskThatWaitsForIt) {
  EXPECT_TRUE(stopAckFinishesTask(true, 7, 7));
}

TEST(TtsSlotAcks, ASecondStopAckSendsNoSecondFinish) {
  // Task 7's first STOP ack sent its finish and its EVICT, so the slot now
  // waits for the EVICT ack: a second STOP ack for task 7 must do nothing.
  EXPECT_FALSE(stopAckFinishesTask(false, 7, 7));
  // The slot already went to task 8 when the second ack arrives.
  EXPECT_FALSE(stopAckFinishesTask(false, 8, 7));
  EXPECT_FALSE(stopAckFinishesTask(true, 8, 7));
}
