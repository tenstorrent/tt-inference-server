// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <json/json.h>

#include <cmath>
#include <optional>
#include <string>

#include "domain/base_response.hpp"
#include "domain/video/video_stage_timings.hpp"

namespace tt::domain::video {

/**
 * Video result. `videoPath` is what the runner produced: a filesystem mp4 path
 * from a device runner, `mock://video/<task>` from the mock runner without
 * `TT_VIDEO_MOCK_WRITE_FILE`.
 */
struct VideoResponse : BaseResponse {
  using BaseResponse::BaseResponse;

  std::string videoPath;
  double generationTimeSeconds = 0.0;
  /** Submit -> result popped; for the task metrics (see VideoService). */
  double e2eSeconds = 0.0;
  /** Denoising and VAE times when the runner timed them. Carried between the
   *  worker and the server in the response json; not part of the API. */
  std::optional<VideoStageTimings> stages;
  std::string error;

  Json::Value toOpenaiJson() const {
    Json::Value json;
    json["video_path"] = videoPath;
    if (generationTimeSeconds > 0.0) {
      json["generation_time"] =
          std::round(generationTimeSeconds * 100.0) / 100.0;
    }
    if (stages && stages->any()) json["stages"] = stages->toJson();
    return json;
  }
};

}  // namespace tt::domain::video
