// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <string>

#include "config/runner_config.hpp"
#include "domain/video_generate_request.hpp"
#include "runtime/runners/video_runner.hpp"

namespace tt::runners {

/** Device-free video runner. Returns a `mock://video/<task_id>` reference
 *  so the HTTP and IPC path can be exercised before a DiT runner exists. */
class MockVideoRunner : public IVideoRunner {
 public:
  explicit MockVideoRunner(config::VideoConfig config);

  const char* runnerType() const override { return "MockVideoRunner"; }
  std::string run(const tt::domain::VideoGenerateRequest& request) override;
  /** Test hook: TT_VIDEO_MOCK_WARMUP_MS keeps the service "not ready". */
  bool warmup() override;
  /** Mock stage times: 80 % of TT_VIDEO_MOCK_DELAY_MS for the denoising and
   *  10 % for the VAE decode, so the stage metrics can be checked without a
   *  chip. */
  std::optional<tt::domain::video::VideoStageTimings> lastStageTimings()
      const override {
    return stageTimings;
  }

 private:
  config::VideoConfig videoConfig;
  std::optional<tt::domain::video::VideoStageTimings> stageTimings;
};

}  // namespace tt::runners
