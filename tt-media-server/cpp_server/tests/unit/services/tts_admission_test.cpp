// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "services/tts_admission.hpp"

#include <gtest/gtest.h>

#include <future>
#include <mutex>
#include <string>

using tt::services::AdmitResult;
using tt::services::admitInOrder;
using tt::services::streamsWithoutBatchPlace;

namespace {

// Whether another thread could take `lock` right now.
bool freeForOthers(std::mutex& lock) {
  return std::async(std::launch::async, [&lock] {
           if (!lock.try_lock()) {
             return false;
           }
           lock.unlock();
           return true;
         }).get();
}

}  // namespace

TEST(TtsAdmission, AFullServerTurnsTheRequestAwayBeforePreparingIt) {
  std::mutex lock;
  int prepared = 0;
  int rejected = 0;
  bool rejectedWithLockFree = false;
  const AdmitResult result = admitInOrder(
      lock, 2, [] { return size_t{2}; },
      [&] {
        ++prepared;
        return std::string("task");
      },
      [](std::string&&, size_t) { FAIL() << "admitted while full"; },
      [&](size_t seen, const std::string* task) {
        ++rejected;
        EXPECT_EQ(seen, 2u);
        EXPECT_EQ(task, nullptr);
        rejectedWithLockFree = freeForOthers(lock);
      });
  EXPECT_EQ(result, AdmitResult::FullBeforePrepare);
  EXPECT_EQ(prepared, 0) << "no prompt is prepared for a request that is turned away";
  EXPECT_EQ(rejected, 1);
  EXPECT_TRUE(rejectedWithLockFree) << "the rejection is recorded outside the lock";
}

TEST(TtsAdmission, WithRoomThePromptIsPreparedOutsideTheLockAndAdmittedInsideIt) {
  std::mutex lock;
  bool preparedWithLockFree = false;
  bool insertedUnderLock = false;
  std::string admitted;
  const AdmitResult result = admitInOrder(
      lock, 2, [] { return size_t{1}; },
      [&] {
        preparedWithLockFree = freeForOthers(lock);
        return std::string("task");
      },
      [&](std::string&& task, size_t seen) {
        EXPECT_EQ(seen, 1u);
        insertedUnderLock = !freeForOthers(lock);
        admitted = std::move(task);
      },
      [](size_t, const std::string*) { FAIL() << "rejected with room"; });
  EXPECT_EQ(result, AdmitResult::Admitted);
  EXPECT_TRUE(preparedWithLockFree);
  EXPECT_TRUE(insertedUnderLock);
  EXPECT_EQ(admitted, "task");
}

TEST(TtsAdmission, AServerThatFilledMeanwhileRejectsAfterReleasingTheLock) {
  std::mutex lock;
  size_t count = 1;
  bool rejectedWithLockFree = false;
  const std::string* seenTask = nullptr;
  std::string copy;
  const AdmitResult result = admitInOrder(
      lock, 2, [&] { return count; },
      [&] {
        count = 2;  // another request took the last place meanwhile
        return std::string("task");
      },
      [](std::string&&, size_t) { FAIL() << "admitted past capacity"; },
      [&](size_t seen, const std::string* task) {
        EXPECT_EQ(seen, 2u);
        seenTask = task;
        copy = task != nullptr ? *task : "";
        rejectedWithLockFree = freeForOthers(lock);
      });
  EXPECT_EQ(result, AdmitResult::FullAfterPrepare);
  EXPECT_NE(seenTask, nullptr) << "the late rejection gets the prepared task";
  EXPECT_EQ(copy, "task");
  EXPECT_TRUE(rejectedWithLockFree);
}

TEST(TtsAdmission, EveryAdmittedStreamNeedsABatchPlaceOfItsOwn) {
  // As deployed: as many places as admitted streams, or more.
  EXPECT_EQ(streamsWithoutBatchPlace(1000, 1000), 0u);
  EXPECT_EQ(streamsWithoutBatchPlace(512, 1000), 0u);
  // Fewer places than admitted streams: the rest can wait for one.
  EXPECT_EQ(streamsWithoutBatchPlace(1000, 600), 400u);
  // The server's default batch size of 1 with any real capacity.
  EXPECT_EQ(streamsWithoutBatchPlace(1000, 1), 999u);
}
