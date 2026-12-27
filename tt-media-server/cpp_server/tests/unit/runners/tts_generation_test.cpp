// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "runtime/runners/blaze_runner/tts_generation.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

namespace tt::runners::blaze {
namespace {

config::TtsConfig configWith(uint32_t percent, uint32_t base,
                             uint32_t fixedCap) {
  config::TtsConfig config;
  config.maxNewTokensTextPercent = percent;
  config.maxNewTokensTextBase = base;
  config.maxNewTokens = fixedCap;
  return config;
}

TEST(TtsGeneration, TheLimitByTextIsOffUnlessConfigured) {
  const config::TtsConfig config;
  EXPECT_EQ(config.maxNewTokensTextPercent, 0U);
  EXPECT_EQ(toSchedulerGeneration({}, config, "Hello, world! 42").maxNewTokens,
            0U);
}

// 0 is what the scheduler reads as "no limit of its own for this request":
// with the limit off, nothing about the text reaches it.
TEST(TtsGeneration, WithTheLimitOffTheSchedulerGetsNoLimitForAnyText) {
  const config::TtsConfig off = configWith(0, 150, 6000);
  for (const std::string text :
       {"", "a", "Hello, world! 42", "4096 8192 16384."}) {
    EXPECT_EQ(toSchedulerGeneration({}, off, text).maxNewTokens, 0U) << text;
  }
  EXPECT_EQ(toSchedulerGeneration({}, off, std::string(5000, '9')).maxNewTokens,
            0U);
}

TEST(TtsGeneration, WithTheLimitOnEachTextGetsItsOwn) {
  const config::TtsConfig on = configWith(225, 150, 6000);
  EXPECT_EQ(toSchedulerGeneration({}, on, "").maxNewTokens, 150U);
  EXPECT_EQ(toSchedulerGeneration({}, on, "Hello, world. 12").maxNewTokens,
            483U);
  EXPECT_EQ(toSchedulerGeneration({}, on, "4096 8192 16384.").maxNewTokens,
            954U);
  // Never above the fixed cap.
  EXPECT_EQ(toSchedulerGeneration({}, on, std::string(5000, '9')).maxNewTokens,
            6000U);
}

// Each piece of a split text is a task of its own with its own text: the
// limit of a piece comes from that piece, not from the whole text.
TEST(TtsGeneration, APieceIsLimitedByItsOwnText) {
  const config::TtsConfig on = configWith(225, 150, 6000);
  const std::string first = "One short sentence.";
  const std::string second = "Then 1024, 2048 and 4096.";
  const uint32_t a = toSchedulerGeneration({}, on, first).maxNewTokens;
  const uint32_t b = toSchedulerGeneration({}, on, second).maxNewTokens;
  const uint32_t whole =
      toSchedulerGeneration({}, on, first + " " + second).maxNewTokens;
  EXPECT_EQ(a, 150U + 210U);
  EXPECT_EQ(b, 150U + 853U);
  EXPECT_LT(a, b);
  EXPECT_LT(b, whole);
}

// Everything else in the request is what it was, with the limit on or off.
TEST(TtsGeneration, TheLimitChangesNothingElseInTheRequest) {
  domain::tts::TtsGenerationParams generation;
  generation.ignoreEos = true;
  generation.stopTokenIds = {7, 11, 13};
  for (const uint32_t percent : {0U, 225U}) {
    config::TtsConfig config = configWith(percent, 150, 6000);
    config.temperature = 0.7F;
    config.topP = 0.9F;
    config.topK = 40;
    config.repetitionPenalty = 1.1F;
    config.frequencyPenalty = 0.2F;
    const auto out = toSchedulerGeneration(generation, config, "Some text.");
    EXPECT_TRUE(out.ignoreEos);
    EXPECT_EQ(out.stopTokens, (std::vector<uint32_t>{7, 11, 13}));
    EXPECT_EQ(out.temperature, 0.7F);
    EXPECT_EQ(out.topP, 0.9F);
    EXPECT_EQ(out.topK, 40U);
    EXPECT_EQ(out.repetitionPenalty, 1.1F);
    EXPECT_EQ(out.frequencyPenalty, 0.2F);
  }
}

}  // namespace
}  // namespace tt::runners::blaze
