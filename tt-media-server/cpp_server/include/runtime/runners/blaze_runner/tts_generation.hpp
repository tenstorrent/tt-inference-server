// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <string_view>

#include "config/runner_config.hpp"
#include "domain/tts/tts_types.hpp"
#include "runtime/runners/blaze_runner/tts_scheduler_interface.hpp"
#include "utils/tts_length_limit.hpp"

namespace tt::runners::blaze {

// What the scheduler is told about one request: the task's own generation
// knobs, the sampling from the configuration and, when the limit by text is
// on (TTS_MAX_NEW_TOKENS_TEXT_PERCENT), the most speech tokens this text may
// generate. `text` is the text of this task, which for a split text is one
// piece. With the limit off maxNewTokens stays 0, which leaves the
// scheduler's own cap in place.
inline tts_scheduler::GenerationParams toSchedulerGeneration(
    const domain::tts::TtsGenerationParams& generation,
    const config::TtsConfig& config, std::string_view text) {
  tts_scheduler::GenerationParams out;
  out.maxNewTokens = utils::tts_length_limit::limitFor(
      config.maxNewTokensTextPercent, config.maxNewTokensTextBase,
      config.maxNewTokens, text);
  out.ignoreEos = generation.ignoreEos;
  out.stopTokens = generation.stopTokenIds;
  out.temperature = config.temperature;
  out.topP = config.topP;
  out.topK = config.topK;
  out.repetitionPenalty = config.repetitionPenalty;
  out.frequencyPenalty = config.frequencyPenalty;
  return out;
}

}  // namespace tt::runners::blaze
