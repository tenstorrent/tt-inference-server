// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "api/response_writer/tts_response_gate.hpp"

#include <gtest/gtest.h>

namespace tt::api {
namespace {

using End = TtsResponseGate::End;
using tt::domain::tts::TtsFinishReason;

TEST(TtsResponseGate, CompletedWithoutAudioIsAnErrorStatus) {
  TtsResponseGate gate;
  EXPECT_EQ(gate.onFinish(TtsFinishReason::Completed), End::ErrorStatus);
  EXPECT_FALSE(gate.isCommitted());
}

TEST(TtsResponseGate, EmptyChunksDoNotSendThe200) {
  TtsResponseGate gate;
  EXPECT_FALSE(gate.onAudio(0));
  EXPECT_FALSE(gate.onAudio(0));
  EXPECT_EQ(gate.onFinish(TtsFinishReason::Completed), End::ErrorStatus);
}

TEST(TtsResponseGate, ErrorOrCancelBeforeAudioIsAnErrorStatus) {
  for (auto reason : {TtsFinishReason::Error, TtsFinishReason::Cancelled}) {
    TtsResponseGate gate;
    EXPECT_EQ(gate.onFinish(reason), End::ErrorStatus);
  }
}

TEST(TtsResponseGate, FirstAudioSendsThe200Once) {
  TtsResponseGate gate;
  EXPECT_TRUE(gate.onAudio(960));
  EXPECT_FALSE(gate.onAudio(960));
  EXPECT_TRUE(gate.isCommitted());
  EXPECT_EQ(gate.samples(), 1920u);
  EXPECT_EQ(gate.onFinish(TtsFinishReason::Completed), End::Close);
}

TEST(TtsResponseGate, FailureAfterAudioClosesTheStream) {
  for (auto reason : {TtsFinishReason::Error, TtsFinishReason::Cancelled}) {
    TtsResponseGate gate;
    ASSERT_TRUE(gate.onAudio(1));
    EXPECT_EQ(gate.onFinish(reason), End::Drop);
  }
}

TEST(TtsResponseGate, OnlyTheFirstFinishCounts) {
  TtsResponseGate gate;
  EXPECT_EQ(gate.onFinish(TtsFinishReason::Error), End::ErrorStatus);
  EXPECT_EQ(gate.onFinish(TtsFinishReason::Completed), End::Ignore);
  EXPECT_FALSE(gate.onAudio(960)) << "audio after the end must not send a 200";
}

TEST(TtsResponseGate, AClientThatLeftEndsTheStream) {
  TtsResponseGate gate;
  ASSERT_TRUE(gate.onAudio(1));
  gate.markEnded();
  EXPECT_EQ(gate.onFinish(TtsFinishReason::Cancelled), End::Ignore);
}

}  // namespace
}  // namespace tt::api
