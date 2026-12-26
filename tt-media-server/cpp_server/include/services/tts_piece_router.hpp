// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "domain/tts/tts_types.hpp"

namespace tt::services {

// Runs the pieces of a split request (TTS_SPLIT_CHARS) one after another as
// one stream: one admission place, one response, chunk indices that run on
// across the pieces, and one final at the end.
//
// Every piece, the first included, is a task with an id of its own. The
// stream's id is the client's request and names no task: a message that comes
// late or twice for a piece that has ended is not routed here, and finds no
// request under its id in the service either, so it cannot end the stream.
//
// The first piece is pushed by the service the way an unsplit task is, so a
// full queue at that point is the usual 429. Every later piece is pushed from
// here when the piece before it ends, never earlier: the engine sees ordinary
// requests, and with voice reuse each piece after the first finds its voice
// already in the slot the piece before it freed.
//
// A piece that ends with an error or is cut ends the stream with that reason,
// as a single request would end; the pieces after it are dropped. A piece
// that ends without audio (NoAudio: the model has nothing to say for a lone
// symbol or an ellipsis) is not a failure of the text: the stream goes on
// with the next piece, and ends with an error only when no piece of it gave
// any audio, as a single request without audio would. The text of such a
// piece is missing from what the client hears, so the stream counts them and
// every final says how many there have been: the caller puts them on record.
// A cancel names the piece in flight and drops the rest. A piece that does
// not fit in a full task queue is held and pushed again by retry() (called
// for every delivered message and, when none comes, on a short timer, like
// the cancel retry): a stream that has started never gets a 429.
//
// tryPush may throw: the task queue does for a task larger than one of its
// messages, which no retry can cure. That ends the piece's stream with an
// error, here and not in the caller, because this class is what has to undo
// the stream and because the caller is the audio thread: an exception that
// left onFinal() or retry() would end the thread, and the process with it.
//
// Not used for unsplit requests: every call returns nullopt for them, and
// costs an atomic load while no split stream is open. Thread-safe. tryPush is
// called with no lock held.
class TtsPieceRouter {
 public:
  using Task = domain::tts::TtsTask;
  using TryPush = std::function<bool(const Task&)>;
  using NewTaskId = std::function<uint32_t()>;

  struct Chunk {
    uint32_t streamId;
    uint32_t chunkIndex;  // in the stream, counting every earlier piece
  };
  struct Final {
    uint32_t streamId;
    bool streamEnds;  // false: the next piece is on its way, say nothing
    // When streamEnds, what it ends with: Completed, Cancelled or Error. Not
    // always what its last piece ended with: a stream whose next piece cannot
    // be pushed ends with an error, and one whose last piece gave no audio
    // has completed if an earlier piece gave some.
    domain::tts::TtsFinishReason reason;
    // The piece this is about, counted from 1, and how many the text was
    // split into. From onFinal() it is the piece whose final message came,
    // from retry() the piece that could not be sent.
    uint32_t piece = 0;
    uint32_t pieces = 0;
    // Pieces of the stream that have ended without audio, this one included.
    uint32_t piecesNoAudio = 0;
  };

  TtsPieceRouter(TryPush tryPush, NewTaskId newTaskId)
      : tryPush_(std::move(tryPush)), newTaskId_(std::move(newTaskId)) {}

  // Opens a stream from its pieces, in order. Returns the first piece, with
  // its task id set, for the caller to push.
  [[nodiscard]] Task start(uint32_t streamId, std::vector<Task> pieces) {
    Stream s;
    s.total = static_cast<uint32_t>(pieces.size());
    for (size_t i = 0; i < pieces.size(); ++i) {
      pieces[i].task_id = newTaskId_();
      if (i > 0) {
        s.rest.push_back(std::move(pieces[i]));
      }
    }
    Task first = std::move(pieces.at(0));
    s.current = first.task_id;
    std::lock_guard<std::mutex> lock(mutex_);
    owner_[first.task_id] = streamId;
    streams_[streamId] = std::move(s);
    open_.store(streams_.size(), std::memory_order_release);
    return first;
  }

  // Closes a stream whose first piece could not be pushed.
  void forget(uint32_t streamId) { (void)cancel(streamId); }

  std::optional<Chunk> onChunk(uint32_t taskId, uint32_t chunkIndex) {
    if (open_.load(std::memory_order_acquire) == 0) {
      return std::nullopt;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    Stream* s = streamOf(taskId);
    if (s == nullptr) {
      return std::nullopt;
    }
    const uint32_t index = s->base + chunkIndex;
    s->next = std::max(s->next, index + 1);
    return Chunk{owner_.at(taskId), index};
  }

  std::optional<Final> onFinal(uint32_t taskId,
                               domain::tts::TtsFinishReason reason) {
    if (open_.load(std::memory_order_acquire) == 0) {
      return std::nullopt;
    }
    Task next;
    Final about{};
    {
      std::lock_guard<std::mutex> lock(mutex_);
      Stream* s = streamOf(taskId);
      if (s == nullptr) {
        return std::nullopt;
      }
      const uint32_t streamId = owner_.at(taskId);
      owner_.erase(taskId);
      using domain::tts::TtsFinishReason;
      if (reason == TtsFinishReason::Completed) {
        s->spoke = true;
      } else if (reason == TtsFinishReason::NoAudio) {
        ++s->noAudio;
      }
      about = Final{streamId, true, reason, s->piece(), s->total, s->noAudio};
      const bool pieceRan = reason == TtsFinishReason::Completed ||
                            reason == TtsFinishReason::NoAudio;
      if (!pieceRan || s->rest.empty()) {
        if (pieceRan) {
          about.reason =
              s->spoke ? TtsFinishReason::Completed : TtsFinishReason::Error;
        }
        streams_.erase(streamId);
        open_.store(streams_.size(), std::memory_order_release);
        return about;
      }
      next = std::move(s->rest.front());
      s->rest.pop_front();
      s->base = s->next;
      s->current = next.task_id;
      owner_[next.task_id] = streamId;
    }
    const uint32_t streamId = about.streamId;
    switch (push(next)) {
      case Push::Sent:
        break;
      case Push::Full:
        hold(streamId, std::move(next), /*front=*/false);
        break;
      case Push::Never:
        if (close(streamId, next.task_id)) {
          about.reason = domain::tts::TtsFinishReason::Error;
          return about;
        }
        break;  // cancelled meanwhile: the client has its answer
    }
    about.streamEnds = false;
    return about;
  }

  // The client has gone. Returns the id of the piece in flight, for the
  // worker's cancel, or nullopt when streamId is not an open split stream.
  std::optional<uint32_t> cancel(uint32_t streamId) {
    if (open_.load(std::memory_order_acquire) == 0) {
      return std::nullopt;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = streams_.find(streamId);
    if (it == streams_.end()) {
      return std::nullopt;
    }
    const uint32_t inFlight = it->second.current;
    owner_.erase(inFlight);
    streams_.erase(it);
    open_.store(streams_.size(), std::memory_order_release);
    // A held piece of this stream is dropped by retry().
    return inFlight;
  }

  // Pushes held pieces, oldest first, while the queue takes them. Returns
  // the finals of the streams that ended here because their held piece can
  // never be pushed: the caller ends each with that error.
  [[nodiscard]] std::vector<Final> retry() {
    std::vector<Final> ended;
    if (!anyHeld_.load(std::memory_order_acquire)) {
      return ended;
    }
    while (true) {
      Task task;
      uint32_t streamId = 0;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (held_.empty()) {
          anyHeld_.store(false, std::memory_order_release);
          return ended;
        }
        streamId = held_.front().first;
        task = std::move(held_.front().second);
        held_.pop_front();
        if (!isCurrent(streamId, task.task_id)) {
          continue;  // cancelled while it waited
        }
      }
      const uint32_t taskId = task.task_id;
      switch (push(task)) {
        case Push::Sent:
          break;
        case Push::Full:
          hold(streamId, std::move(task), /*front=*/true);
          return ended;
        case Push::Never:
          if (const auto last = close(streamId, taskId)) {
            ended.push_back(*last);
          }
          break;
      }
    }
  }

  size_t held() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return held_.size();
  }

  size_t streams() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return streams_.size();
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    streams_.clear();
    owner_.clear();
    held_.clear();
    open_.store(0, std::memory_order_release);
    anyHeld_.store(false, std::memory_order_release);
  }

 private:
  struct Stream {
    std::deque<Task> rest;  // pieces not pushed yet
    uint32_t current = 0;   // task id of the piece in flight (or held)
    uint32_t base = 0;      // stream index of the current piece's chunk 0
    uint32_t next = 0;      // one past the highest stream index delivered
    bool spoke = false;     // a piece has completed with audio
    uint32_t total = 0;     // pieces the text was split into
    uint32_t noAudio = 0;   // pieces that have ended without audio

    // The piece in flight (or held), counted from 1.
    uint32_t piece() const {
      return total - static_cast<uint32_t>(rest.size());
    }
  };

  // Caller holds mutex_.
  Stream* streamOf(uint32_t taskId) {
    auto o = owner_.find(taskId);
    if (o == owner_.end()) {
      return nullptr;
    }
    auto s = streams_.find(o->second);
    return s == streams_.end() ? nullptr : &s->second;
  }

  bool isCurrent(uint32_t streamId, uint32_t taskId) const {
    auto s = streams_.find(streamId);
    return s != streams_.end() && s->second.current == taskId;
  }

  enum class Push {
    Sent,
    Full,   // no room now: hold the piece and try again
    Never,  // tryPush threw: this piece cannot be sent at all
  };

  Push push(const Task& task) noexcept {
    try {
      return tryPush_(task) ? Push::Sent : Push::Full;
    } catch (...) {
      return Push::Never;
    }
  }

  // Closes a stream whose piece in flight, taskId, was never pushed, and
  // returns the final it ends with. Nullopt when a cancel closed the stream
  // first.
  std::optional<Final> close(uint32_t streamId, uint32_t taskId) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = streams_.find(streamId);
    if (it == streams_.end() || it->second.current != taskId) {
      return std::nullopt;
    }
    const Stream& s = it->second;
    const Final ended{streamId,  true,    domain::tts::TtsFinishReason::Error,
                      s.piece(), s.total, s.noAudio};
    owner_.erase(taskId);
    streams_.erase(it);
    open_.store(streams_.size(), std::memory_order_release);
    return ended;
  }

  void hold(uint32_t streamId, Task task, bool front) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isCurrent(streamId, task.task_id)) {
      return;  // cancelled meanwhile; its cancel has gone to the worker
    }
    if (front) {
      held_.emplace_front(streamId, std::move(task));
    } else {
      held_.emplace_back(streamId, std::move(task));
    }
    anyHeld_.store(true, std::memory_order_release);
  }

  TryPush tryPush_;
  NewTaskId newTaskId_;
  mutable std::mutex mutex_;
  std::unordered_map<uint32_t, Stream> streams_;  // by stream id
  std::unordered_map<uint32_t, uint32_t> owner_;  // task in flight -> stream
  std::deque<std::pair<uint32_t, Task>> held_;    // (stream, piece)
  std::atomic<size_t> open_{0};
  std::atomic<bool> anyHeld_{false};
};

}  // namespace tt::services
