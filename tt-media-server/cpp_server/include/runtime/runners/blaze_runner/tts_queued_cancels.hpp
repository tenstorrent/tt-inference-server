// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <utility>

namespace tt::runners::blaze {

// Cancels that reached the TTS worker before their task did. The service
// answers the client and frees its place when the client cancels, then posts
// the cancel; if the task is still in the task queue, the worker does not know
// it yet. Remembering the cancel lets the worker drop the task when it arrives,
// instead of running it to its end for a client that has gone and holding an
// engine slot the service no longer counts.
//
// Bounded two ways: at most `capacity` entries (the oldest goes first), and an
// entry older than `maxAge` is forgotten. A cancel for a task that already
// finished lands here too and is never taken, so it must age out.
class QueuedCancels {
 public:
  using Clock = std::chrono::steady_clock;

  QueuedCancels(size_t capacity, Clock::duration maxAge)
      : capacity(capacity), maxAge(maxAge) {}

  void remember(uint32_t taskId, Clock::time_point now) {
    expire(now);
    byTask[taskId] = now;
    order.emplace_back(taskId, now);
    while (byTask.size() > capacity) {
      popOldest();
    }
  }

  // True, and forgets the entry, if `taskId` was cancelled within maxAge.
  bool take(uint32_t taskId, Clock::time_point now) {
    expire(now);
    auto it = byTask.find(taskId);
    if (it == byTask.end()) {
      return false;
    }
    byTask.erase(it);
    return true;
  }

  size_t size() const { return byTask.size(); }

 private:
  void expire(Clock::time_point now) {
    while (!order.empty() && now - order.front().second > maxAge) {
      popOldest();
    }
  }

  // Drops the oldest record. A task remembered twice has an older record
  // whose time no longer matches; dropping it leaves the newer entry alone.
  void popOldest() {
    const auto [taskId, at] = order.front();
    order.pop_front();
    auto it = byTask.find(taskId);
    if (it != byTask.end() && it->second == at) {
      byTask.erase(it);
    }
  }

  size_t capacity;
  Clock::duration maxAge;
  std::unordered_map<uint32_t, Clock::time_point> byTask;
  std::deque<std::pair<uint32_t, Clock::time_point>> order;
};

}  // namespace tt::runners::blaze
