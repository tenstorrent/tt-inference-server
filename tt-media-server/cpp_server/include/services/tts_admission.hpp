// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <cstddef>
#include <mutex>
#include <type_traits>
#include <utility>

namespace tt::services {

enum class AdmitResult { Admitted, FullBeforePrepare, FullAfterPrepare };

// The order in which TtsService::generate admits a request, kept apart so it
// can be tested without the worker queues.
//
// At capacity, clients that are turned away tend to resend at once, so this
// path can run about a thousand times a second while every place is taken. It
// must then cost almost nothing, and it must not hold the service lock any
// longer than a count, because the audio thread takes that lock for every
// chunk it delivers:
//   1. Look at the in-flight count under the lock. Full: turn the request away
//      before its prompt is prepared.
//   2. Prepare the prompt with no lock held.
//   3. Admit under the lock, unless the server filled up meanwhile.
// `reject` runs with the lock released, in both cases; it gets the count it
// saw and the prepared task, or nullptr when the prompt was never prepared.
template <typename Inflight, typename Prepare, typename Insert, typename Reject>
AdmitResult admitInOrder(std::mutex& lock, size_t capacity, Inflight inflight,
                         Prepare prepare, Insert insert, Reject reject) {
  using Prepared = std::invoke_result_t<Prepare>;
  size_t seen = 0;
  {
    std::lock_guard<std::mutex> guard(lock);
    seen = inflight();
  }
  if (seen >= capacity) {
    reject(seen, static_cast<const Prepared*>(nullptr));
    return AdmitResult::FullBeforePrepare;
  }
  Prepared prepared = prepare();
  {
    std::lock_guard<std::mutex> guard(lock);
    seen = inflight();
    if (seen < capacity) {
      insert(std::move(prepared), seen);
      return AdmitResult::Admitted;
    }
  }
  reject(seen, static_cast<const Prepared*>(&prepared));
  return AdmitResult::FullAfterPrepare;
}

// The scheduler keeps at most `maxBatchSize` streams inside a chunk at once
// (TTS_MAX_BATCH_SIZE); a stream takes one of these places for every chunk.
// When the service admits more streams than there are places, a stream that
// is already playing can find every place taken when its next chunk is due,
// and its audio is late. Returns how many admitted streams have no place of
// their own: 0 when the settings leave no such stream.
inline size_t streamsWithoutBatchPlace(size_t capacity, size_t maxBatchSize) {
  return capacity > maxBatchSize ? capacity - maxBatchSize : 0;
}

}  // namespace tt::services
