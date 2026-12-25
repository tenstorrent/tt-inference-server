// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include <gtest/gtest.h>

#include <cstdlib>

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

TEST(TtsSplitConfig, OffUnlessTheEnvironmentTurnsItOn) {
  expectSplitChars(nullptr, 0);
  expectSplitChars("", 0);
  expectSplitChars("0", 0);
}

TEST(TtsSplitConfig, TtsSplitCharsSetsTheLimit) {
  expectSplitChars("450", 450);
  expectSplitChars("250", 250);
}

}  // namespace
}  // namespace tt::config
