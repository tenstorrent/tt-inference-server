// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "ipc/tts_ipc.hpp"

#include <gtest/gtest.h>
#include <unistd.h>

#include <chrono>
#include <sstream>
#include <string>
#include <thread>

namespace tt::ipc::tts {
namespace {

using domain::tts::TtsFinishReason;

TtsAudioChunkMessage overTheWire(const TtsAudioChunkMessage& message) {
  std::stringstream wire;
  message.serialize(wire);
  return TtsAudioChunkMessage::deserialize(wire);
}

TEST(TtsIpcFinish, EveryFinishReasonComesBackAsItWasSent) {
  for (const auto reason :
       {TtsFinishReason::Completed, TtsFinishReason::Cancelled,
        TtsFinishReason::Error, TtsFinishReason::NoAudio}) {
    const auto got =
        overTheWire(TtsAudioChunkMessage::finish(41, reason, "why"));
    EXPECT_TRUE(got.isFinal());
    EXPECT_EQ(got.task_id, 41u);
    EXPECT_EQ(got.error, "why");
    EXPECT_EQ(got.finishReason(), reason);
  }
}

// A task without audio has not succeeded: whatever reads only the error flag
// still sees an error. The no-audio flag tells the service which error.
TEST(TtsIpcFinish, NoAudioIsAnErrorWithItsOwnFlag) {
  const auto noAudio =
      overTheWire(TtsAudioChunkMessage::finish(1, TtsFinishReason::NoAudio));
  EXPECT_TRUE(noAudio.isError());
  EXPECT_TRUE(noAudio.isNoAudio());
  EXPECT_FALSE(noAudio.isCancelled());

  const auto error =
      overTheWire(TtsAudioChunkMessage::finish(1, TtsFinishReason::Error));
  EXPECT_TRUE(error.isError());
  EXPECT_FALSE(error.isNoAudio());
  EXPECT_EQ(error.finishReason(), TtsFinishReason::Error);
}

// A cancel wins, as it does over an error.
TEST(TtsIpcFinish, ACancelledFinalIsCancelledWhateverElseIsSet) {
  auto message = TtsAudioChunkMessage::finish(1, TtsFinishReason::NoAudio);
  message.flags |= TtsAudioChunkMessage::FLAG_CANCELLED;
  EXPECT_EQ(overTheWire(message).finishReason(), TtsFinishReason::Cancelled);
}

// A queue of its own for each test, removed with it.
struct AudioQueue {
  std::string name = "tt_tts_ipc_test_" + std::to_string(::getpid());
  TtsAudioChunkQueue queue{name, 8};
  ~AudioQueue() { queue.remove(); }
};

using Pop = TtsAudioChunkQueue::Pop;
using std::chrono::milliseconds;

TEST(TtsAudioQueuePopWithin, TimesOutOnAQuietQueue) {
  AudioQueue q;
  TtsAudioChunkMessage out;
  out.task_id = 99;
  const auto start = std::chrono::steady_clock::now();
  EXPECT_EQ(q.queue.popWithin(out, milliseconds(30)), Pop::TimedOut);
  const auto waited = std::chrono::steady_clock::now() - start;
  EXPECT_GE(waited, milliseconds(20));
  EXPECT_LT(waited, milliseconds(5000));
  EXPECT_EQ(out.task_id, 99u);  // untouched
}

TEST(TtsAudioQueuePopWithin, TakesAMessageThatIsWaiting) {
  AudioQueue q;
  TtsAudioChunkMessage in;
  in.task_id = 7;
  in.chunkIndex = 3;
  in.samplesBf16 = {1, 2, 3};
  ASSERT_TRUE(q.queue.push(in));
  TtsAudioChunkMessage out;
  EXPECT_EQ(q.queue.popWithin(out, milliseconds(5000)), Pop::Message);
  EXPECT_EQ(out.task_id, 7u);
  EXPECT_EQ(out.chunkIndex, 3u);
  EXPECT_EQ(out.samplesBf16, in.samplesBf16);
  EXPECT_EQ(q.queue.popWithin(out, milliseconds(1)), Pop::TimedOut);
}

TEST(TtsAudioQueuePopWithin, WakesForAMessageThatComesWhileItWaits) {
  AudioQueue q;
  std::thread worker([&q] {
    std::this_thread::sleep_for(milliseconds(50));
    q.queue.push(TtsAudioChunkMessage::finish(12));
  });
  TtsAudioChunkMessage out;
  const auto start = std::chrono::steady_clock::now();
  EXPECT_EQ(q.queue.popWithin(out, milliseconds(10000)), Pop::Message);
  EXPECT_LT(std::chrono::steady_clock::now() - start, milliseconds(5000));
  worker.join();
  EXPECT_TRUE(out.isFinal());
  EXPECT_EQ(out.task_id, 12u);
}

TEST(TtsAudioQueuePopWithin, ReportsTheEndMarker) {
  AudioQueue q;
  q.queue.shutdown();
  TtsAudioChunkMessage out;
  EXPECT_EQ(q.queue.popWithin(out, milliseconds(5000)), Pop::Done);
}

}  // namespace
}  // namespace tt::ipc::tts
