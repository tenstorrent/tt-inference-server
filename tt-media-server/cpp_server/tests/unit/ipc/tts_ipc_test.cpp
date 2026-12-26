// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "ipc/tts_ipc.hpp"

#include <gtest/gtest.h>

#include <sstream>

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

}  // namespace
}  // namespace tt::ipc::tts
