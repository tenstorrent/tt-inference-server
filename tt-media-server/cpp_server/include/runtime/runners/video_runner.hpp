// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <optional>
#include <string>

#include "domain/video/video_stage_timings.hpp"
#include "domain/video_generate_request.hpp"
#include "runtime/runners/media_runner.hpp"

namespace tt::runners {

/** A runner that turns a video request into an mp4 path. Besides the path it
 *  can say how long the denoising and the VAE decode of its last run took. */
class IVideoRunner
    : public IMediaRunner<tt::domain::VideoGenerateRequest, std::string> {
 public:
  /** Stage timings of the last `run()`; empty when the runner does not time
   *  its stages (or the stages never closed). Read it from the thread that
   *  called `run()`, before the next `run()`. */
  virtual std::optional<tt::domain::video::VideoStageTimings> lastStageTimings()
      const {
    return std::nullopt;
  }
};

}  // namespace tt::runners
