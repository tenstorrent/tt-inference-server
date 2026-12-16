// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <utility>

namespace tt::runners::blaze {

// What the TTS worker sends to the main process: audio chunks and terminal
// messages, over a queue of fixed capacity. A message that does not fit right
// now is held and sent later, in order, behind anything already held, so a
// full queue delays streams and never ends one.
//
// While anything is held the runner takes no more audio from the scheduler.
// The scheduler's own output queue then fills and generation waits for room:
// that is the back-pressure. What is held here stays small: the one chunk that
// did not fit, plus terminal messages sent in the meantime (at most one per
// slot).
template <typename Message>
class TtsOutbox {
 public:
  struct Item {
    Message message;
    // Set on a terminal message: the slot to evict once it went out.
    std::optional<uint32_t> slotIdToEvict;
  };

  struct Stats {
    uint64_t deferred = 0;    // messages that waited at least once
    uint64_t fullEvents = 0;  // times the queue was found full, nothing held
    uint64_t maxHeld = 0;     // most messages held at once
  };

  explicit TtsOutbox(std::function<bool(const Message&)> tryPush)
      : tryPush_(std::move(tryPush)) {}

  bool held() const { return !held_.empty(); }
  size_t heldCount() const { return held_.size(); }
  const Stats& stats() const { return stats_; }

  // Sends `item` if nothing is held and the queue has room, else holds it.
  // True if it went out now.
  bool send(Item item) {
    if (held_.empty()) {
      if (tryPush_(item.message)) {
        return true;
      }
      ++stats_.fullEvents;
    }
    ++stats_.deferred;
    held_.push_back(std::move(item));
    stats_.maxHeld = std::max<uint64_t>(stats_.maxHeld, held_.size());
    return false;
  }

  // Sends held messages in order until the queue is full again, calling
  // onSent(item) for each one that went out. True when nothing is left.
  template <typename OnSent>
  bool flush(OnSent&& onSent) {
    while (!held_.empty()) {
      if (!tryPush_(held_.front().message)) {
        return false;
      }
      Item item = std::move(held_.front());
      held_.pop_front();
      onSent(item);
    }
    return true;
  }

 private:
  std::function<bool(const Message&)> tryPush_;
  std::deque<Item> held_;
  Stats stats_;
};

}  // namespace tt::runners::blaze
