// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "services/tts_piece_router.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tt::services {
namespace {

using domain::tts::TtsFinishReason;
using domain::tts::TtsTask;

// The worker task queue: bounded, and it can be made to refuse everything.
// Like the real one it throws for a task it can never take (one larger than a
// queue message); here that is the task with the text `tooLarge`.
struct FakeQueue {
  size_t capacity = 64;
  std::string tooLarge;
  std::mutex mutex;
  std::deque<TtsTask> items;
  std::vector<uint32_t> pushed;  // task ids, in push order

  bool tryPush(const TtsTask& task) {
    std::lock_guard<std::mutex> lock(mutex);
    if (!tooLarge.empty() && task.text == tooLarge) {
      throw std::length_error("task larger than a queue message");
    }
    if (items.size() >= capacity) {
      return false;
    }
    items.push_back(task);
    pushed.push_back(task.task_id);
    return true;
  }
  std::optional<TtsTask> pop() {
    std::lock_guard<std::mutex> lock(mutex);
    if (items.empty()) {
      return std::nullopt;
    }
    TtsTask t = std::move(items.front());
    items.pop_front();
    return t;
  }
  size_t size() {
    std::lock_guard<std::mutex> lock(mutex);
    return items.size();
  }
};

// What the client of one stream sees, routed the way TtsService routes it:
// chunks of a piece go to the stream with their stream index, a piece's final
// either moves on to the next piece or ends the stream.
struct Client {
  std::vector<uint32_t> chunkIndices;
  std::vector<TtsFinishReason> finals;
  // What every final of the stream said, in order: which piece it was about,
  // and how many pieces had given no audio by then.
  std::vector<uint32_t> pieceOfFinal;
  std::vector<uint32_t> noAudioAtFinal;
  uint32_t piecesNoAudio = 0;  // on the final that ended the stream
};

std::vector<TtsTask> pieces(std::vector<std::string> texts) {
  std::vector<TtsTask> out;
  for (auto& t : texts) {
    TtsTask task;
    task.text = std::move(t);
    task.promptTokens = {1, 2, 3};
    out.push_back(std::move(task));
  }
  return out;
}

struct Harness {
  FakeQueue queue;
  uint32_t nextId = 1000;
  TtsPieceRouter router{[this](const TtsTask& t) { return queue.tryPush(t); },
                        [this] { return nextId++; }};
  Client client;
  uint32_t stream = 7;

  // The service's push of the first piece.
  void start(std::vector<std::string> texts) {
    TtsTask first = router.start(stream, pieces(std::move(texts)));
    ASSERT_NE(first.task_id, stream);
    ASSERT_TRUE(queue.tryPush(first));
  }
  void chunk(uint32_t taskId, uint32_t index) {
    if (auto r = router.onChunk(taskId, index)) {
      ASSERT_EQ(r->streamId, stream);
      client.chunkIndices.push_back(r->chunkIndex);
    }
  }
  void final(uint32_t taskId, TtsFinishReason reason) {
    if (auto r = router.onFinal(taskId, reason)) {
      ASSERT_EQ(r->streamId, stream);
      client.pieceOfFinal.push_back(r->piece);
      client.noAudioAtFinal.push_back(r->piecesNoAudio);
      if (r->streamEnds) {
        client.finals.push_back(r->reason);
        client.piecesNoAudio = r->piecesNoAudio;
      }
    }
  }
  // The engine: takes the next task and plays it out as `chunks` chunks and a
  // final.
  uint32_t runOne(uint32_t chunks,
                  TtsFinishReason reason = TtsFinishReason::Completed) {
    auto task = queue.pop();
    EXPECT_TRUE(task.has_value());
    if (!task) {
      return 0;
    }
    for (uint32_t i = 0; i < chunks; ++i) {
      chunk(task->task_id, i);
    }
    final(task->task_id, reason);
    return task->task_id;
  }
};

TEST(TtsPieceRouter, PiecesRunInOrderAsOneStream) {
  Harness h;
  h.start({"one.", "two.", "three."});
  EXPECT_EQ(h.router.streams(), 1u);

  std::vector<std::string> ran;
  for (uint32_t chunks : {3u, 2u, 4u}) {
    ASSERT_EQ(h.queue.size(),
              1u);  // one piece of a stream in the queue at a time
    ran.push_back(h.queue.items.front().text);
    h.runOne(chunks);
  }
  EXPECT_EQ(ran, (std::vector<std::string>{"one.", "two.", "three."}));
  EXPECT_EQ(h.client.chunkIndices,
            (std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8}));
  EXPECT_EQ(h.client.finals,
            std::vector<TtsFinishReason>{TtsFinishReason::Completed});
  EXPECT_EQ(h.queue.size(), 0u);
  EXPECT_EQ(h.router.streams(), 0u);
}

TEST(TtsPieceRouter, EveryPieceTheFirstIncludedGetsItsOwnTaskId) {
  Harness h;
  h.start({"one.", "two.", "three."});
  const uint32_t a = h.runOne(1);
  const uint32_t b = h.runOne(1);
  const uint32_t c = h.runOne(1);
  EXPECT_NE(a, h.stream);
  EXPECT_NE(b, h.stream);
  EXPECT_NE(c, h.stream);
  EXPECT_NE(b, a);
  EXPECT_NE(c, b);
  EXPECT_NE(c, a);
  EXPECT_EQ(h.queue.pushed, (std::vector<uint32_t>{a, b, c}));
}

// A worker that repeats a final, or sends one late, names a piece that has
// ended. The router no longer knows that id, and it is not the stream's id
// either, which is what the service's callbacks are kept under: the message
// finds nothing to end.
TEST(TtsPieceRouter, ALateMessageForAPieceThatHasEndedFindsNoStream) {
  Harness h;
  h.start({"one.", "two.", "three."});
  const uint32_t first = h.runOne(2);
  ASSERT_EQ(h.queue.size(), 1u);  // the second piece is in flight

  EXPECT_NE(first, h.stream);
  EXPECT_FALSE(h.router.onFinal(first, TtsFinishReason::Completed).has_value());
  EXPECT_FALSE(h.router.onChunk(first, 2).has_value());
  EXPECT_EQ(h.router.streams(), 1u);

  h.runOne(2);
  h.runOne(2);
  EXPECT_EQ(h.client.chunkIndices, (std::vector<uint32_t>{0, 1, 2, 3, 4, 5}));
  EXPECT_EQ(h.client.finals,
            std::vector<TtsFinishReason>{TtsFinishReason::Completed});
}

TEST(TtsPieceRouter, OnlyTheLastPieceEndsTheStream) {
  Harness h;
  h.start({"one.", "two."});
  h.runOne(2);
  EXPECT_TRUE(h.client.finals.empty());
  h.runOne(2);
  EXPECT_EQ(h.client.finals.size(), 1u);
}

TEST(TtsPieceRouter, AnErrorInAPieceEndsTheStreamAndDropsTheRest) {
  for (const auto reason :
       {TtsFinishReason::Error, TtsFinishReason::Cancelled}) {
    Harness h;
    h.start({"one.", "two.", "three."});
    h.runOne(2);
    const uint32_t second = h.runOne(1, reason);
    EXPECT_EQ(h.client.finals, std::vector<TtsFinishReason>{reason});
    EXPECT_EQ(h.client.chunkIndices, (std::vector<uint32_t>{0, 1, 2}));
    EXPECT_EQ(h.queue.size(), 0u);  // the third piece never goes out
    EXPECT_EQ(h.router.streams(), 0u);
    // Anything late from that piece is not routed.
    EXPECT_FALSE(h.router.onChunk(second, 5).has_value());
    EXPECT_FALSE(
        h.router.onFinal(second, TtsFinishReason::Completed).has_value());
  }
}

// A piece can come back with no audio: the model has nothing to say for a
// lone symbol or an ellipsis. That piece is skipped; the rest of the text is
// still spoken.
TEST(TtsPieceRouter, APieceWithNoAudioDoesNotEndTheStream) {
  for (const size_t empty : {0u, 1u, 2u}) {  // first, middle, last piece
    Harness h;
    h.start({"one.", "two.", "three."});
    for (size_t k = 0; k < 3; ++k) {
      EXPECT_TRUE(h.client.finals.empty()) << "before piece " << k;
      ASSERT_EQ(h.queue.size(), 1u) << "piece " << k << " was not sent";
      if (k == empty) {
        h.runOne(0, TtsFinishReason::NoAudio);
      } else {
        h.runOne(2);
      }
    }
    EXPECT_EQ(h.client.finals,
              std::vector<TtsFinishReason>{TtsFinishReason::Completed})
        << "empty piece " << empty;
    EXPECT_EQ(h.client.chunkIndices, (std::vector<uint32_t>{0, 1, 2, 3}));
    EXPECT_EQ(h.router.streams(), 0u);
  }
}

// As an unsplit request without audio ends: with an error. But only once
// every piece has had its turn.
TEST(TtsPieceRouter, AStreamWithNoAudioAtAllEndsWithAnError) {
  Harness h;
  h.start({"...", "*", ":)"});
  for (size_t k = 0; k < 3; ++k) {
    EXPECT_TRUE(h.client.finals.empty()) << "before piece " << k;
    ASSERT_EQ(h.queue.size(), 1u) << "piece " << k << " was not sent";
    h.runOne(0, TtsFinishReason::NoAudio);
  }
  EXPECT_EQ(h.client.finals,
            std::vector<TtsFinishReason>{TtsFinishReason::Error});
  EXPECT_TRUE(h.client.chunkIndices.empty());
  EXPECT_EQ(h.router.streams(), 0u);
}

// A piece left out is text the client never hears, in a stream that still
// ends "completed". The router counts such pieces, and every final of the
// stream says which piece it is about and how many have been left out so far,
// so that the service can put both on record.
TEST(TtsPieceRouter, EveryFinalSaysHowManyPiecesGaveNoAudio) {
  using Counts = std::vector<uint32_t>;
  const std::vector<Counts> afterEachPiece = {
      {1, 1, 1}, {0, 1, 1}, {0, 0, 1}};  // first, middle, last piece empty
  for (const size_t empty : {0u, 1u, 2u}) {
    Harness h;
    h.start({"one.", "two.", "three."});
    for (size_t k = 0; k < 3; ++k) {
      h.runOne(k == empty ? 0 : 2, k == empty ? TtsFinishReason::NoAudio
                                              : TtsFinishReason::Completed);
    }
    EXPECT_EQ(h.client.finals,
              std::vector<TtsFinishReason>{TtsFinishReason::Completed});
    EXPECT_EQ(h.client.piecesNoAudio, 1u) << "empty piece " << empty;
    EXPECT_EQ(h.client.noAudioAtFinal, afterEachPiece[empty]);
    EXPECT_EQ(h.client.pieceOfFinal, (Counts{1, 2, 3}));
  }

  Harness all;  // no piece gives audio: the stream ends with an error
  all.start({"...", "*", ":)"});
  for (size_t k = 0; k < 3; ++k) {
    all.runOne(0, TtsFinishReason::NoAudio);
  }
  EXPECT_EQ(all.client.finals,
            std::vector<TtsFinishReason>{TtsFinishReason::Error});
  EXPECT_EQ(all.client.piecesNoAudio, 3u);
  EXPECT_EQ(all.client.noAudioAtFinal, (Counts{1, 2, 3}));

  Harness none;  // every piece speaks: nothing to report
  none.start({"one.", "two."});
  none.runOne(2);
  none.runOne(2);
  EXPECT_EQ(none.client.piecesNoAudio, 0u);
  EXPECT_EQ(none.client.noAudioAtFinal, (Counts{0, 0}));
}

// A stream that ends early, for any other reason, still says what it left
// out before that: after an error in a later piece, and when the next piece
// can never be pushed, from onFinal() and from retry().
TEST(TtsPieceRouter, AStreamThatEndsEarlyStillSaysWhatItLeftOut) {
  Harness failed;
  failed.start({"...", "two.", "three."});
  failed.runOne(0, TtsFinishReason::NoAudio);
  failed.runOne(1, TtsFinishReason::Error);
  EXPECT_EQ(failed.client.finals,
            std::vector<TtsFinishReason>{TtsFinishReason::Error});
  EXPECT_EQ(failed.client.piecesNoAudio, 1u);

  Harness unsendable;
  unsendable.queue.tooLarge = "huge.";
  unsendable.start({"...", "*", "huge.", "four."});
  unsendable.runOne(0, TtsFinishReason::NoAudio);
  unsendable.runOne(0, TtsFinishReason::NoAudio);  // "huge." is due next
  EXPECT_EQ(unsendable.client.finals,
            std::vector<TtsFinishReason>{TtsFinishReason::Error});
  EXPECT_EQ(unsendable.client.piecesNoAudio, 2u);
  EXPECT_EQ(unsendable.client.pieceOfFinal, (std::vector<uint32_t>{1, 2}));

  Harness held;
  held.start({"...", "huge.", "three."});
  held.queue.capacity = 0;
  held.runOne(0, TtsFinishReason::NoAudio);  // "huge." does not fit: held
  ASSERT_EQ(held.router.held(), 1u);
  held.queue.capacity = 64;
  held.queue.tooLarge = "huge.";
  const auto ended = held.router.retry();
  ASSERT_EQ(ended.size(), 1u);
  EXPECT_EQ(ended[0].streamId, held.stream);
  EXPECT_TRUE(ended[0].streamEnds);
  EXPECT_EQ(ended[0].reason, TtsFinishReason::Error);
  EXPECT_EQ(ended[0].piece, 2u);  // the piece that could not be sent
  EXPECT_EQ(ended[0].pieces, 3u);
  EXPECT_EQ(ended[0].piecesNoAudio, 1u);
  EXPECT_EQ(held.router.streams(), 0u);
}

TEST(TtsPieceRouter, AFailureAfterAPieceWithNoAudioStillEndsTheStream) {
  for (const auto reason :
       {TtsFinishReason::Error, TtsFinishReason::Cancelled}) {
    Harness h;
    h.start({"...", "two.", "three."});
    h.runOne(0, TtsFinishReason::NoAudio);
    h.runOne(1, reason);
    EXPECT_EQ(h.client.finals, std::vector<TtsFinishReason>{reason});
    EXPECT_EQ(h.queue.size(), 0u);  // the third piece never goes out
    EXPECT_EQ(h.router.streams(), 0u);
  }
}

TEST(TtsPieceRouter, CancelMidPieceCancelsThePieceInFlightAndDropsTheRest) {
  Harness h;
  h.start({"one.", "two.", "three."});
  h.runOne(2);
  auto second = h.queue.pop();
  ASSERT_TRUE(second.has_value());
  h.chunk(second->task_id, 0);

  // The client goes away in the middle of the second piece.
  EXPECT_EQ(h.router.cancel(h.stream),
            std::optional<uint32_t>(second->task_id));
  EXPECT_EQ(h.router.streams(), 0u);

  // What the engine still sends for that piece goes nowhere, and the third
  // piece is never pushed.
  h.chunk(second->task_id, 1);
  h.final(second->task_id, TtsFinishReason::Cancelled);
  EXPECT_EQ(h.client.chunkIndices, (std::vector<uint32_t>{0, 1, 2}));
  EXPECT_TRUE(h.client.finals.empty());
  EXPECT_EQ(h.queue.size(), 0u);
  EXPECT_EQ(h.queue.pushed.size(), 2u);
  // A second cancel is not for a split stream any more.
  EXPECT_FALSE(h.router.cancel(h.stream).has_value());
}

TEST(TtsPieceRouter, CancelDuringTheFirstPieceNamesThatPiece) {
  Harness h;
  h.start({"one.", "two."});
  const uint32_t first = h.queue.items.front().task_id;
  EXPECT_EQ(h.router.cancel(h.stream), std::optional<uint32_t>(first));
  EXPECT_FALSE(h.router.onFinal(first, TtsFinishReason::Cancelled).has_value());
}

TEST(TtsPieceRouter, AFullQueueHoldsTheNextPieceInsteadOfEndingTheStream) {
  Harness h;
  h.start({"one.", "two.", "three."});
  auto first = h.queue.pop();
  ASSERT_TRUE(first.has_value());
  h.queue.capacity = 0;  // other requests have filled the queue
  h.chunk(first->task_id, 0);
  h.final(first->task_id, TtsFinishReason::Completed);

  EXPECT_TRUE(h.client.finals.empty());  // no error, no end
  EXPECT_EQ(h.router.held(), 1u);
  EXPECT_TRUE(h.router.retry().empty());
  EXPECT_EQ(h.router.held(), 1u);  // still full: still held, in order

  h.queue.capacity = 64;
  EXPECT_TRUE(h.router.retry().empty());
  EXPECT_EQ(h.router.held(), 0u);
  ASSERT_EQ(h.queue.size(), 1u);
  EXPECT_EQ(h.queue.items.front().text, "two.");
  h.runOne(2);
  h.runOne(1);
  EXPECT_EQ(h.client.chunkIndices, (std::vector<uint32_t>{0, 1, 2, 3}));
  EXPECT_EQ(h.client.finals,
            std::vector<TtsFinishReason>{TtsFinishReason::Completed});
}

TEST(TtsPieceRouter, CancelWhileTheNextPieceIsHeldDropsIt) {
  Harness h;
  h.start({"one.", "two."});
  h.queue.capacity = 1;  // the first piece fills it until the engine takes it
  auto first = h.queue.pop();
  h.queue.capacity = 0;
  h.final(first->task_id, TtsFinishReason::Completed);
  ASSERT_EQ(h.router.held(), 1u);

  EXPECT_TRUE(h.router.cancel(h.stream).has_value());
  h.queue.capacity = 64;
  EXPECT_TRUE(h.router.retry().empty());
  EXPECT_EQ(h.router.held(), 0u);
  EXPECT_EQ(h.queue.size(), 0u);
}

TEST(TtsPieceRouter, HeldPiecesGoOutInTheOrderTheyWereHeld) {
  FakeQueue queue;
  uint32_t nextId = 1000;
  TtsPieceRouter router([&](const TtsTask& t) { return queue.tryPush(t); },
                        [&] { return nextId++; });
  for (uint32_t s : {1u, 2u, 3u}) {
    ASSERT_TRUE(queue.tryPush(router.start(s, pieces({"a.", "b."}))));
  }
  std::vector<uint32_t> firstIds;
  while (auto t = queue.pop()) {
    firstIds.push_back(t->task_id);
  }
  queue.capacity = 0;
  for (uint32_t id : firstIds) {
    ASSERT_FALSE(router.onFinal(id, TtsFinishReason::Completed)->streamEnds);
  }
  EXPECT_EQ(router.held(), 3u);
  queue.capacity = 2;
  EXPECT_TRUE(router.retry().empty());
  EXPECT_EQ(router.held(), 1u);
  queue.pop();
  queue.pop();
  EXPECT_TRUE(router.retry().empty());
  EXPECT_EQ(router.held(), 0u);
  // Pushed: three first pieces, then the second pieces of streams 1, 2, 3.
  ASSERT_EQ(queue.pushed.size(), 6u);
  EXPECT_LT(queue.pushed[3], queue.pushed[4]);
  EXPECT_LT(queue.pushed[4], queue.pushed[5]);
}

// The task queue throws for a piece larger than one of its messages. That
// must end the piece's stream, and only that stream: the caller is the audio
// thread, which serves every other stream too.
TEST(TtsPieceRouter, APieceThatCannotBePushedEndsItsStreamWithAnError) {
  Harness h;
  h.queue.tooLarge = "two.";
  h.start({"one.", "two.", "three."});
  auto first = h.queue.pop();
  ASSERT_TRUE(first.has_value());
  h.chunk(first->task_id, 0);

  std::optional<TtsPieceRouter::Final> end;
  ASSERT_NO_THROW(
      end = h.router.onFinal(first->task_id, TtsFinishReason::Completed));
  ASSERT_TRUE(end.has_value());
  EXPECT_EQ(end->streamId, h.stream);
  EXPECT_TRUE(end->streamEnds);
  EXPECT_EQ(end->reason, TtsFinishReason::Error);
  EXPECT_EQ(h.router.streams(), 0u);
  EXPECT_EQ(h.router.held(), 0u);
  EXPECT_EQ(h.queue.size(), 0u);  // neither "two." nor "three." went out
  EXPECT_FALSE(h.router.cancel(h.stream).has_value());
}

TEST(TtsPieceRouter, AHeldPieceThatCannotBePushedEndsOnlyItsOwnStream) {
  FakeQueue queue;
  uint32_t nextId = 1000;
  TtsPieceRouter router([&](const TtsTask& t) { return queue.tryPush(t); },
                        [&] { return nextId++; });
  ASSERT_TRUE(queue.tryPush(router.start(1, pieces({"a.", "b."}))));
  ASSERT_TRUE(queue.tryPush(router.start(2, pieces({"a.", "huge."}))));
  ASSERT_TRUE(queue.tryPush(router.start(3, pieces({"a.", "c."}))));
  std::vector<uint32_t> firstIds;
  while (auto t = queue.pop()) {
    firstIds.push_back(t->task_id);
  }
  queue.capacity = 0;  // every second piece is held
  for (uint32_t id : firstIds) {
    ASSERT_FALSE(router.onFinal(id, TtsFinishReason::Completed)->streamEnds);
  }
  ASSERT_EQ(router.held(), 3u);

  queue.capacity = 64;
  queue.tooLarge = "huge.";
  std::vector<TtsPieceRouter::Final> ended;
  ASSERT_NO_THROW(ended = router.retry());
  ASSERT_EQ(ended.size(), 1u);
  EXPECT_EQ(ended[0].streamId, 2u);
  EXPECT_EQ(ended[0].reason, TtsFinishReason::Error);
  EXPECT_EQ(router.held(), 0u);
  EXPECT_EQ(router.streams(), 2u);
  EXPECT_FALSE(router.cancel(2).has_value());  // stream 2 is closed
  ASSERT_EQ(queue.size(), 2u);  // the held pieces of streams 1 and 3
  EXPECT_EQ(queue.pop()->text, "b.");
  EXPECT_EQ(queue.pop()->text, "c.");
}

TEST(TtsPieceRouter, RequestsThatWereNotSplitAreLeftAlone) {
  Harness h;
  EXPECT_FALSE(h.router.onChunk(42, 0).has_value());
  EXPECT_FALSE(h.router.onFinal(42, TtsFinishReason::Completed).has_value());
  EXPECT_FALSE(h.router.cancel(42).has_value());
  h.start({"one.", "two."});
  EXPECT_FALSE(h.router.onChunk(42, 0).has_value());
  EXPECT_FALSE(h.router.cancel(42).has_value());
}

TEST(TtsPieceRouter, ForgetUndoesAStartWhoseFirstPushFailed) {
  Harness h;
  const TtsTask first = h.router.start(h.stream, pieces({"one.", "two."}));
  h.router.forget(h.stream);
  EXPECT_EQ(h.router.streams(), 0u);
  EXPECT_FALSE(
      h.router.onFinal(first.task_id, TtsFinishReason::Completed).has_value());
}

// Many streams, pieces played out by two engine threads while a third thread
// cancels some streams: every stream that was not cancelled sees one final and
// gapless chunk indices; a cancelled stream never sees a final.
TEST(TtsPieceRouter, ManyStreamsOnTwoWorkersStayConsistent) {
  FakeQueue queue;
  queue.capacity = 8;  // small, so pieces are held and retried
  std::atomic<uint32_t> nextId{100000};
  TtsPieceRouter router([&](const TtsTask& t) { return queue.tryPush(t); },
                        [&] { return nextId++; });
  constexpr uint32_t kStreams = 200;
  std::mutex clientMutex;
  std::vector<std::vector<uint32_t>> chunks(kStreams + 1);
  std::vector<int> finals(kStreams + 1, 0);

  std::vector<std::pair<uint32_t, TtsTask>> firsts;
  for (uint32_t s = 1; s <= kStreams; ++s) {
    firsts.emplace_back(s, router.start(s, pieces({"a.", "b.", "c.", "d."})));
  }
  std::atomic<bool> stop{false};
  auto engine = [&] {
    while (!stop.load()) {
      (void)router.retry();
      auto t = queue.pop();
      if (!t) {
        std::this_thread::yield();
        continue;
      }
      for (uint32_t i = 0; i < 3; ++i) {
        if (auto r = router.onChunk(t->task_id, i)) {
          std::lock_guard<std::mutex> lock(clientMutex);
          chunks[r->streamId].push_back(r->chunkIndex);
        }
      }
      if (auto r = router.onFinal(t->task_id, TtsFinishReason::Completed)) {
        if (r->streamEnds) {
          std::lock_guard<std::mutex> lock(clientMutex);
          ++finals[r->streamId];
        }
      }
    }
  };
  std::thread w1(engine);
  std::thread w2(engine);
  std::vector<bool> cancelled(kStreams + 1, false);
  for (auto& [s, first] : firsts) {
    while (!queue.tryPush(first)) {
      std::this_thread::yield();
    }
    if (s % 5 == 0) {
      cancelled[s] = router.cancel(s).has_value();
    }
  }
  for (int i = 0; i < 20000 && router.streams() > 0; ++i) {
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  stop = true;
  w1.join();
  w2.join();
  EXPECT_EQ(router.streams(), 0u);
  EXPECT_EQ(router.held(), 0u);
  for (uint32_t s = 1; s <= kStreams; ++s) {
    if (cancelled[s]) {
      EXPECT_EQ(finals[s], 0) << s;
      continue;
    }
    EXPECT_EQ(finals[s], 1) << s;
    ASSERT_EQ(chunks[s].size(), 12u) << s;
    for (uint32_t i = 0; i < 12; ++i) {
      EXPECT_EQ(chunks[s][i], i) << s;
    }
  }
}

// The same, with a third piece the queue throws for in every seventh stream:
// those streams end once, with an error, after the audio of two pieces, from
// onFinal() or from retry() as the small queue has it; the others complete.
TEST(TtsPieceRouter, PiecesThatCannotBePushedAmongManyStreams) {
  FakeQueue queue;
  queue.capacity = 8;
  queue.tooLarge = "huge.";
  std::atomic<uint32_t> nextId{100000};
  TtsPieceRouter router([&](const TtsTask& t) { return queue.tryPush(t); },
                        [&] { return nextId++; });
  constexpr uint32_t kStreams = 210;
  std::mutex clientMutex;
  std::vector<std::vector<uint32_t>> chunks(kStreams + 1);
  std::vector<std::vector<TtsFinishReason>> finals(kStreams + 1);

  std::vector<std::pair<uint32_t, TtsTask>> firsts;
  for (uint32_t s = 1; s <= kStreams; ++s) {
    firsts.emplace_back(
        s, router.start(
               s, pieces({"a.", "b.", s % 7 == 0 ? "huge." : "c.", "d."})));
  }
  std::atomic<bool> stop{false};
  auto engine = [&] {
    while (!stop.load()) {
      for (const auto& ended : router.retry()) {
        std::lock_guard<std::mutex> lock(clientMutex);
        finals[ended.streamId].push_back(ended.reason);
      }
      auto t = queue.pop();
      if (!t) {
        std::this_thread::yield();
        continue;
      }
      for (uint32_t i = 0; i < 3; ++i) {
        if (auto r = router.onChunk(t->task_id, i)) {
          std::lock_guard<std::mutex> lock(clientMutex);
          chunks[r->streamId].push_back(r->chunkIndex);
        }
      }
      if (auto r = router.onFinal(t->task_id, TtsFinishReason::Completed)) {
        if (r->streamEnds) {
          std::lock_guard<std::mutex> lock(clientMutex);
          finals[r->streamId].push_back(r->reason);
        }
      }
    }
  };
  std::thread w1(engine);
  std::thread w2(engine);
  std::vector<bool> cancelled(kStreams + 1, false);
  for (auto& [s, first] : firsts) {
    while (!queue.tryPush(first)) {
      std::this_thread::yield();
    }
    if (s % 5 == 0) {
      cancelled[s] = router.cancel(s).has_value();
    }
  }
  for (int i = 0; i < 20000 && router.streams() > 0; ++i) {
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  stop = true;
  w1.join();
  w2.join();
  EXPECT_EQ(router.streams(), 0u);
  EXPECT_EQ(router.held(), 0u);
  for (uint32_t s = 1; s <= kStreams; ++s) {
    if (cancelled[s]) {
      EXPECT_TRUE(finals[s].empty()) << s;
      continue;
    }
    const bool tooLarge = s % 7 == 0;
    EXPECT_EQ(
        finals[s],
        std::vector<TtsFinishReason>{tooLarge ? TtsFinishReason::Error
                                              : TtsFinishReason::Completed})
        << s;
    const uint32_t want = tooLarge ? 6 : 12;
    ASSERT_EQ(chunks[s].size(), want) << s;
    for (uint32_t i = 0; i < want; ++i) {
      EXPECT_EQ(chunks[s][i], i) << s;
    }
  }
}

}  // namespace
}  // namespace tt::services
