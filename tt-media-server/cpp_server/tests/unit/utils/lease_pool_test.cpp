// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "utils/lease_pool.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <chrono>
#include <set>
#include <thread>
#include <vector>

using tt::utils::LeasePool;

TEST(LeasePool, BuildsEverythingUpFront) {
  int built = 0;
  LeasePool<int> pool(3, [&] { return std::make_unique<int>(built++); });
  EXPECT_EQ(built, 3);
  auto a = pool.acquire();
  auto b = pool.acquire();
  auto c = pool.acquire();
  EXPECT_EQ(built, 3) << "acquire never builds";
  EXPECT_EQ(std::set<int>({*a, *b, *c}).size(), 3u);
}

TEST(LeasePool, BuildsInParallel) {
  // Each build waits until all four have started; built one after another,
  // the first would wait out its 5 s limit.
  std::mutex m;
  std::condition_variable cv;
  int started = 0;
  bool allStarted = true;
  LeasePool<int> pool(4, [&] {
    std::unique_lock<std::mutex> lock(m);
    ++started;
    cv.notify_all();
    if (!cv.wait_for(lock, std::chrono::seconds(5), [&] { return started == 4; })) {
      allStarted = false;
    }
    return std::make_unique<int>(started);
  });
  EXPECT_TRUE(allStarted);
  EXPECT_EQ(pool.size(), 4u);
}

TEST(LeasePool, AFailedBuildFailsTheConstructor) {
  std::atomic<int> calls{0};
  EXPECT_THROW(LeasePool<int>(3,
                              [&]() -> std::unique_ptr<int> {
                                if (calls.fetch_add(1) == 1) {
                                  throw std::runtime_error("bad file");
                                }
                                return std::make_unique<int>(0);
                              }),
               std::runtime_error);
  EXPECT_EQ(calls.load(), 3) << "every build ran to its end";
}

TEST(LeasePool, AFullPoolWaitsForAReturn) {
  LeasePool<int> pool(1, [] { return std::make_unique<int>(7); });
  std::atomic<bool> got{false};
  std::thread waiter;
  {
    auto held = pool.acquire();
    waiter = std::thread([&] {
      auto lease = pool.acquire();
      got = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_FALSE(got.load()) << "the only object is lent out";
  }
  waiter.join();
  EXPECT_TRUE(got.load());
}

TEST(LeasePool, NoObjectIsLentToTwoCallersAtOnce) {
  LeasePool<std::atomic<int>> pool(
      4, [] { return std::make_unique<std::atomic<int>>(0); });
  std::atomic<bool> shared{false};
  std::vector<std::thread> threads;
  for (int t = 0; t < 16; ++t) {
    threads.emplace_back([&] {
      for (int i = 0; i < 2000; ++i) {
        auto lease = pool.acquire();
        if (lease->fetch_add(1) != 0) {
          shared = true;
        }
        lease->fetch_sub(1);
      }
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  EXPECT_FALSE(shared.load());
}
