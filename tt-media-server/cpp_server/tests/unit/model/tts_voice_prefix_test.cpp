// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "utils/tts_prompt_compiler.hpp"

namespace {

namespace compiler = tt::utils::tts_prompt_compiler;

// Stand-in ids; the layout is what compilePromptTokens produces:
// [BOS] <|audio_prompt_start|> speech... <|audio_prompt_end|>
// [<|voice_prompt_start|> description <|voice_prompt_end|>] <|bot|> text ...
constexpr uint32_t kBos = 1;
constexpr uint32_t kAudioStart = 10;
constexpr uint32_t kAudioEnd = 11;
constexpr uint32_t kVoiceStart = 12;
constexpr uint32_t kVoiceEnd = 13;
constexpr uint32_t kBot = 14;
const compiler::VoicePrefixTokenIds kIds{kAudioStart, kAudioEnd};

TEST(TtsVoicePrefixTest, EndsAtAudioPromptEndBeforeTheDescription) {
  const std::vector<uint32_t> prompt = {kBos,       kAudioStart, 500, 501,
                                        kAudioEnd,  kVoiceStart, 900, kVoiceEnd,
                                        kBot,       700,         701};
  EXPECT_EQ(compiler::voicePrefixLength(prompt, kIds), 5U);
}

TEST(TtsVoicePrefixTest, EndsAtAudioPromptEndWithoutADescription) {
  const std::vector<uint32_t> prompt = {kBos, kAudioStart, 500, kAudioEnd,
                                        kBot, 700};
  EXPECT_EQ(compiler::voicePrefixLength(prompt, kIds), 4U);
}

TEST(TtsVoicePrefixTest, StartsAtTheFirstTokenWithoutBos) {
  const std::vector<uint32_t> prompt = {kAudioStart, 500, kAudioEnd, kBot, 700};
  EXPECT_EQ(compiler::voicePrefixLength(prompt, kIds), 3U);
}

TEST(TtsVoicePrefixTest, IsEmptyWithoutSpeechIds) {
  EXPECT_EQ(compiler::voicePrefixLength(
                {kBos, kVoiceStart, 900, kVoiceEnd, kBot, 700}, kIds),
            0U);
  EXPECT_EQ(compiler::voicePrefixLength({kBos, kBot, 700}, kIds), 0U);
  EXPECT_EQ(compiler::voicePrefixLength({}, kIds), 0U);
}

// Only a block that opens the prompt counts: the same tokens later on (for
// example spelled out in the text) do not make a voice prefix.
TEST(TtsVoicePrefixTest, IgnoresAudioPromptTokensAfterTheHead) {
  EXPECT_EQ(compiler::voicePrefixLength(
                {kBos, kBot, 700, kAudioStart, 500, kAudioEnd}, kIds),
            0U);
}

TEST(TtsVoicePrefixTest, IsEmptyWhenTheBlockIsNotClosed) {
  EXPECT_EQ(compiler::voicePrefixLength({kBos, kAudioStart, 500, 501}, kIds),
            0U);
}

}  // namespace
