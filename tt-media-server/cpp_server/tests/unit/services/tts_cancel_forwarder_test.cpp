// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "services/tts_cancel_forwarder.hpp"

#include <gtest/gtest.h>

#include <deque>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

namespace tt::services {
namespace {

struct FakeQueue {
  size_t capacity;
  std::mutex mutex;
  std::deque<uint32_t> items;

  bool tryPush(uint32_t id) {
    std::lock_guard<std::mutex> lock(mutex);
    if (items.size() >= capacity) {
      return false;
    }
    items.push_back(id);
    return true;
  }
  std::vector<uint32_t> drain() {
    std::lock_guard<std::mutex> lock(mutex);
    std::vector<uint32_t> out(items.begin(), items.end());
    items.clear();
    return out;
  }
};

// 1,500 clients drop at once against two workers' cancel queues of 1,024:
// every cancel reaches every worker, once and in order.
TEST(TtsCancelForwarder, ABurstLargerThanTheQueueLosesNoCancel) {
  FakeQueue a{1024, {}, {}};
  FakeQueue b{1024, {}, {}};
  TtsCancelForwarder fwd({[&](uint32_t id) { return a.tryPush(id); },
                          [&](uint32_t id) { return b.tryPush(id); }});
  for (uint32_t id = 1; id <= 1500; ++id) {
    fwd.send(id);
  }
  EXPECT_EQ(fwd.held(), 2u * 476u);
  EXPECT_EQ(fwd.deferred(), 2u * 476u);

  std::vector<uint32_t> gotA = a.drain();
  std::vector<uint32_t> gotB = b.drain();
  fwd.retry();
  EXPECT_EQ(fwd.held(), 0u);
  for (uint32_t id : a.drain()) {
    gotA.push_back(id);
  }
  for (uint32_t id : b.drain()) {
    gotB.push_back(id);
  }
  std::vector<uint32_t> want;
  for (uint32_t id = 1; id <= 1500; ++id) {
    want.push_back(id);
  }
  EXPECT_EQ(gotA, want);
  EXPECT_EQ(gotB, want);
}

TEST(TtsCancelForwarder, ALaterCancelWaitsBehindHeldOnes) {
  FakeQueue q{1, {}, {}};
  TtsCancelForwarder fwd({[&](uint32_t id) { return q.tryPush(id); }});
  fwd.send(1);
  fwd.send(2);  // held
  q.drain();
  fwd.send(3);  // there is room, but 2 goes first
  EXPECT_EQ(q.drain(), std::vector<uint32_t>{});
  fwd.retry();
  EXPECT_EQ(q.drain(), std::vector<uint32_t>{2});
  fwd.retry();
  EXPECT_EQ(q.drain(), std::vector<uint32_t>{3});
  EXPECT_EQ(fwd.held(), 0u);
}

TEST(TtsCancelForwarder, ManySendersAndADrainingWorkerLoseNothing) {
  FakeQueue q{64, {}, {}};
  TtsCancelForwarder fwd({[&](uint32_t id) { return q.tryPush(id); }});
  std::atomic<bool> done{false};
  std::set<uint32_t> got;
  std::thread worker([&] {
    while (true) {
      fwd.retry();
      for (uint32_t id : q.drain()) {
        EXPECT_TRUE(got.insert(id).second) << "cancel " << id << " twice";
      }
      if (done.load() && fwd.held() == 0) {
        for (uint32_t id : q.drain()) {
          EXPECT_TRUE(got.insert(id).second) << "cancel " << id << " twice";
        }
        break;
      }
      std::this_thread::yield();
    }
  });
  std::vector<std::thread> senders;
  for (uint32_t t = 0; t < 4; ++t) {
    senders.emplace_back([&, t] {
      for (uint32_t i = 0; i < 2000; ++i) {
        fwd.send(t * 100000 + i);
      }
    });
  }
  for (auto& s : senders) {
    s.join();
  }
  done = true;
  worker.join();
  EXPECT_EQ(got.size(), 8000u);
}

}  // namespace
}  // namespace tt::services
