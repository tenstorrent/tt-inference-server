// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <exception>

#include "config/settings.hpp"

namespace tt::config {
namespace {

// The server builds TtsService from ttsEngineConfig(), which reads the
// environment once per process. So these set TTS_SPLIT_CHARS the way a
// deployment does and read it back through that same function, each in a
// child process of its own.
void expectSplitChars(const char* env, size_t want) {
  EXPECT_EXIT(
      {
        if (env == nullptr) {
          ::unsetenv("TTS_SPLIT_CHARS");
        } else {
          ::setenv("TTS_SPLIT_CHARS", env, 1);
        }
        std::exit(ttsEngineConfig().splitChars == want ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "")
      << "TTS_SPLIT_CHARS=" << (env ? env : "(unset)") << " should give "
      << want;
}

// A value the server must not start with: ttsEngineConfig() throws, as it
// does for every other setting it refuses, and the message names the setting.
void expectRefused(const char* env) {
  EXPECT_EXIT(
      {
        ::setenv("TTS_SPLIT_CHARS", env, 1);
        try {
          const size_t got = ttsEngineConfig().splitChars;
          std::fprintf(stderr, "accepted as %zu\n", got);
          std::exit(0);
        } catch (const std::exception& e) {
          std::fprintf(stderr, "%s\n", e.what());
          std::exit(3);
        }
      },
      ::testing::ExitedWithCode(3), "TTS_SPLIT_CHARS")
      << "TTS_SPLIT_CHARS=\"" << env << "\" should be refused at start-up";
}

TEST(TtsSplitConfig, OffUnlessTheEnvironmentTurnsItOn) {
  expectSplitChars(nullptr, 0);
  expectSplitChars("", 0);
  expectSplitChars("0", 0);
}

TEST(TtsSplitConfig, TtsSplitCharsSetsTheLimit) {
  expectSplitChars("450", 450);
  expectSplitChars("250", 250);
  expectSplitChars("20", 20);
  expectSplitChars("100000", 100000);
}

// Read loosely, a negative number wraps to a limit no text reaches and a
// typo gives the default: both leave the split off without a word.
TEST(TtsSplitConfig, AValueThatIsNotACountOfCharactersIsRefused) {
  for (const char* env : {"-1", "-250", "abc", "250x", "2 50", " 250", "+250",
                          "1e3", "0x100", "2.5", "99999999999999999999999"}) {
    expectRefused(env);
  }
}

// Every piece is a request of its own: a limit of a few characters makes
// hundreds of them from one text, each a word or less.
TEST(TtsSplitConfig, ALimitTooSmallForASentenceIsRefused) {
  for (const char* env : {"1", "2", "19"}) {
    expectRefused(env);
  }
}

}  // namespace
}  // namespace tt::config
