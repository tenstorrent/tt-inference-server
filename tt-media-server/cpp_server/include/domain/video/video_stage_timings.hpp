// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <json/json.h>

#include <optional>
#include <string>

namespace tt::domain::video {

/**
 * How long the two device stages of one video took: the whole sampling loop
 * (denoising) and the latent-to-pixel decode (VAE). They are measured where the
 * model runs, so in worker mode they travel to the server inside the task's
 * response json (`stages`) and are exported as histograms there.
 *
 * `device` and `resolution` are the metric labels, as the Python runner's
 * `device_id` and `resolution`. A label that is missing or could not be read is
 * "unknown".
 */
struct VideoStageTimings {
  std::optional<double> denoiseSeconds;
  std::optional<double> vaeSeconds;
  std::string device = "unknown";
  std::string resolution = "unknown";

  /** True when at least one stage was timed. */
  bool any() const { return denoiseSeconds || vaeSeconds; }

  /** A stage time is a sample only when finite and within [0, 1e9] s; a
   *  negative or non-finite one is a measuring error. */
  static std::optional<double> validSeconds(std::optional<double> value) {
    if (!value || !(*value >= 0.0) || *value > 1e9) return std::nullopt;
    return value;
  }

  static std::string formatResolution(int width, int height) {
    if (width <= 0 || height <= 0) return "unknown";
    return std::to_string(width) + "x" + std::to_string(height);
  }

  Json::Value toJson() const {
    Json::Value json(Json::objectValue);
    if (denoiseSeconds) json["denoise_seconds"] = *denoiseSeconds;
    if (vaeSeconds) json["vae_seconds"] = *vaeSeconds;
    json["device_id"] = device;
    json["resolution"] = resolution;
    return json;
  }

  /** Reads the `stages` object of a response json; nullopt when it is
   *  missing, malformed or holds no timing. */
  static std::optional<VideoStageTimings> fromJson(const Json::Value& json) {
    if (!json.isObject()) return std::nullopt;
    VideoStageTimings timings;
    auto seconds = [&json](const char* key) -> std::optional<double> {
      if (!json.isMember(key) || !json[key].isNumeric()) return std::nullopt;
      return validSeconds(json[key].asDouble());
    };
    timings.denoiseSeconds = seconds("denoise_seconds");
    timings.vaeSeconds = seconds("vae_seconds");
    if (!timings.any()) return std::nullopt;
    if (json.isMember("device_id") && json["device_id"].isString() &&
        !json["device_id"].asString().empty()) {
      timings.device = json["device_id"].asString();
    }
    if (json.isMember("resolution") && json["resolution"].isString() &&
        !json["resolution"].asString().empty()) {
      timings.resolution = json["resolution"].asString();
    }
    return timings;
  }
};

}  // namespace tt::domain::video
