// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <utility>
#include <vector>

namespace tt::services {

// Sends cancels to every worker's cancel queue. A cancel that does not fit is
// held and sent again later, in order, so a burst of disconnects larger than a
// queue never leaves a stream generating for a client that is gone. Bounded:
// a task is cancelled at most once, so at most one held cancel per request in
// flight. Thread-safe.
class TtsCancelForwarder {
 public:
  using TryPush = std::function<bool(uint32_t taskId)>;

  explicit TtsCancelForwarder(std::vector<TryPush> queues)
      : queues_(std::move(queues)), held_(queues_.size()) {}

  void send(uint32_t taskId) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < queues_.size(); ++i) {
      if (held_[i].empty() && queues_[i](taskId)) {
        continue;
      }
      held_[i].push_back(taskId);
      ++deferred_;
      anyHeld_.store(true, std::memory_order_release);
    }
  }

  // Sends held cancels while their queues have room. Cheap when nothing is
  // held, so it can run once per delivered message.
  void retry() {
    if (!anyHeld_.load(std::memory_order_acquire)) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    bool still = false;
    for (size_t i = 0; i < queues_.size(); ++i) {
      while (!held_[i].empty() && queues_[i](held_[i].front())) {
        held_[i].pop_front();
      }
      still = still || !held_[i].empty();
    }
    anyHeld_.store(still, std::memory_order_release);
  }

  // Cancels that waited at least once (one per queue they waited for).
  uint64_t deferred() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return deferred_;
  }

  size_t held() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t n = 0;
    for (const auto& q : held_) {
      n += q.size();
    }
    return n;
  }

 private:
  std::vector<TryPush> queues_;
  mutable std::mutex mutex_;
  std::vector<std::deque<uint32_t>> held_;
  uint64_t deferred_ = 0;
  std::atomic<bool> anyHeld_{false};
};

}  // namespace tt::services
