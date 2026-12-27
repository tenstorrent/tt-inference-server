// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>

#include "config/settings.hpp"

namespace tt::config {
namespace {

constexpr const char* kPercent = "TTS_MAX_NEW_TOKENS_TEXT_PERCENT";
constexpr const char* kBase = "TTS_MAX_NEW_TOKENS_TEXT_BASE";

void set(const char* name, const char* value) {
  if (value == nullptr) {
    ::unsetenv(name);
  } else {
    ::setenv(name, value, 1);
  }
}

// ttsEngineConfig() reads the environment once per process, so each case
// sets the variables the way a deployment does and reads them back through
// that function in a child process of its own.
void expectLimit(const char* percent, const char* base, uint32_t wantPercent,
                 uint32_t wantBase) {
  EXPECT_EXIT(
      {
        set(kPercent, percent);
        set(kBase, base);
        const auto cfg = ttsEngineConfig();
        std::fprintf(stderr, "percent %u base %u\n",
                     cfg.maxNewTokensTextPercent, cfg.maxNewTokensTextBase);
        std::exit(cfg.maxNewTokensTextPercent == wantPercent &&
                          cfg.maxNewTokensTextBase == wantBase
                      ? 0
                      : 1);
      },
      ::testing::ExitedWithCode(0), "")
      << kPercent << "=" << (percent ? percent : "(unset)") << " " << kBase
      << "=" << (base ? base : "(unset)") << " should give " << wantPercent
      << " and " << wantBase;
}

// A value the server must not start with: ttsEngineConfig() throws and the
// message names the variable.
void expectRefused(const char* name, const char* value) {
  EXPECT_EXIT(
      {
        set(kPercent, nullptr);
        set(kBase, nullptr);
        set(name, value);
        try {
          const auto cfg = ttsEngineConfig();
          std::fprintf(stderr, "accepted as %u and %u\n",
                       cfg.maxNewTokensTextPercent, cfg.maxNewTokensTextBase);
          std::exit(0);
        } catch (const std::exception& e) {
          std::fprintf(stderr, "%s\n", e.what());
          std::exit(3);
        }
      },
      ::testing::ExitedWithCode(3), name)
      << name << "=\"" << value << "\" should be refused at start-up";
}

TEST(TtsTokenLimitConfig, OffUnlessTheEnvironmentTurnsItOn) {
  expectLimit(nullptr, nullptr, 0, 150);
  expectLimit("", "", 0, 150);
  expectLimit("0", nullptr, 0, 150);
}

TEST(TtsTokenLimitConfig, ThePercentageSetsTheLimit) {
  expectLimit("250", nullptr, 250, 150);
  expectLimit("225", nullptr, 225, 150);
  expectLimit("100", nullptr, 100, 150);
  expectLimit("1000", nullptr, 1000, 150);
}

TEST(TtsTokenLimitConfig, TheBaseCanBeChanged) {
  expectLimit("250", "300", 250, 300);
  expectLimit("250", "0", 250, 0);
  expectLimit(nullptr, "75", 0, 75);
}

// Under 100 percent the limit is below the estimate itself.
TEST(TtsTokenLimitConfig, APercentageUnderOneHundredIsRefused) {
  for (const char* value : {"1", "50", "99"}) {
    expectRefused(kPercent, value);
  }
}

// Read loosely, a typo gives the default and turns the limit off without a
// word, and a negative number wraps to a limit no text reaches.
TEST(TtsTokenLimitConfig, AValueThatIsNotACountIsRefused) {
  for (const char* value : {"-1", "abc", "250x", "2 50", " 250", "+250", "2.5",
                            "1e3", "0x100", "250%", "99999999999"}) {
    expectRefused(kPercent, value);
    expectRefused(kBase, value);
  }
}

// The message says what the variable must be.
TEST(TtsTokenLimitConfig, TheRefusalStatesTheRule) {
  EXPECT_EXIT(
      {
        set(kPercent, "99");
        try {
          ttsEngineConfig();
          std::exit(0);
        } catch (const std::exception& e) {
          std::fprintf(stderr, "%s\n", e.what());
          std::exit(3);
        }
      },
      ::testing::ExitedWithCode(3),
      "TTS_MAX_NEW_TOKENS_TEXT_PERCENT=\"99\" must be 0 \\(off\\) or a "
      "percentage of the estimate for the text, at least 100");
}

}  // namespace
}  // namespace tt::config
