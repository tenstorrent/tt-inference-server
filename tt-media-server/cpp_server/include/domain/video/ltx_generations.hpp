// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <json/json.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

#include "domain/video/video_deployment.hpp"

/**
 * The Python server's generations API for LTX-2.3 distilled
 * (open_ai_api/generations.py, domain/ltx23_distilled_request.py), on this
 * server's video job machinery.
 *
 *   POST /v1/generations/lightricks/ltx-2.3-fast   submit, 202 + the job
 *   GET  /v1/jobs/{id}                             the job; `outputs` once done
 *   GET  /v1/jobs/{id}/content/0                   the mp4, with sound
 *
 * The functions here only translate: a generations request into the body the
 * `/v1/videos/generations` path takes, and a video job record into the
 * generations `Job`. The controller (api/video_controller.cpp) does the rest.
 */
namespace tt::domain::video {

inline constexpr const char* kLtxModelId = "lightricks/ltx-2.3-fast";
inline constexpr const char* kLtxRunner = "tt-ltx-2.3-distilled";

// The one shape the pipeline is built for (LtxModel in
// runtime/dit/models_ltx.cpp): 1920x1088, 6 s at 25 fps, which is 153 frames
// because the frame count must be 8k + 1.
inline constexpr const char* kLtxAspectRatio = "16:9";
inline constexpr const char* kLtxSize = "1080p";
inline constexpr int kLtxWidth = 1920;
inline constexpr int kLtxHeight = 1088;
inline constexpr int kLtxDuration = 6;
inline constexpr int kLtxFps = 25;
inline constexpr int kLtxFrames = 153;

// The AAC track the pipeline encodes into the mp4: its vocoder's 48 kHz
// stereo. The Python server probes the file for these; they are fixed here.
inline constexpr int kLtxAudioSampleRate = 48000;
inline constexpr int kLtxAudioChannels = 2;

// MAX_SEED of domain/generation_request.py.
inline constexpr int64_t kGenerationsSeedMax = 2147483647;

/** Whether the served runner (`MODEL_RUNNER`) is LTX-2.3 distilled. */
inline bool servesLtx() {
  const char* runner = std::getenv("MODEL_RUNNER");
  return lowerCase(runner != nullptr ? runner : "") == kLtxRunner;
}

/** A refused request with every problem in it, as pydantic's ValidationError
 *  lists them: `detail` is `[{loc, msg, type}, ...]`. */
class ValidationErrors : public std::runtime_error {
 public:
  explicit ValidationErrors(Json::Value detail)
      : std::runtime_error("request validation failed"),
        detail_(std::move(detail)) {}
  const Json::Value& detail() const { return detail_; }

 private:
  Json::Value detail_;
};

namespace detail {

inline void addError(Json::Value& errors, const std::string& field,
                     const std::string& msg, const std::string& type) {
  Json::Value error;
  error["loc"].append("body");
  error["loc"].append(field);
  error["msg"] = msg;
  error["type"] = type;
  errors.append(error);
}

/** A `Literal[...]` field with a default: absent passes, anything but the one
 *  value is an error. */
inline void checkLiteral(const Json::Value& body, const char* name,
                         const Json::Value& allowed, const std::string& shown,
                         Json::Value& errors) {
  if (!body.isMember(name)) return;
  const Json::Value& value = body[name];
  const bool same =
      allowed.isString()
          ? value.isString() && value.asString() == allowed.asString()
          : value.isIntegral() && !value.isBool() &&
                value.asInt64() == allowed.asInt64();
  if (!same)
    addError(errors, name, "Input should be " + shown, "literal_error");
}

inline int64_t randomSeed() {
  static thread_local std::mt19937_64 rng{std::random_device{}()};
  return std::uniform_int_distribution<int64_t>(0, kGenerationsSeedMax)(rng);
}

}  // namespace detail

/** A generations submit body as the body of `/v1/videos/generations`. Throws
 *  ValidationErrors with every missing, unknown or invalid field. A request
 *  without a seed gets a random one here, so the job reports the seed it was
 *  made with. */
inline Json::Value ltxBody(const Json::Value& body) {
  static const char* const kFields[] = {"prompt",   "aspect_ratio", "size",
                                        "duration", "fps",          "seed"};
  Json::Value errors(Json::arrayValue);
  if (!body.isObject()) {
    Json::Value error;
    error["loc"].append("body");
    error["msg"] = "Input should be a valid dictionary";
    error["type"] = "dict_type";
    errors.append(error);
    throw ValidationErrors(errors);
  }
  for (const auto& name : body.getMemberNames()) {
    if (std::find(std::begin(kFields), std::end(kFields), name) ==
        std::end(kFields)) {
      detail::addError(errors, name, "Extra inputs are not permitted",
                       "extra_forbidden");
    }
  }

  if (!body.isMember("prompt")) {
    detail::addError(errors, "prompt", "Field required", "missing");
  } else if (!body["prompt"].isString()) {
    detail::addError(errors, "prompt", "Input should be a valid string",
                     "string_type");
  } else if (body["prompt"].asString().empty()) {
    detail::addError(errors, "prompt",
                     "String should have at least 1 character",
                     "string_too_short");
  }
  detail::checkLiteral(body, "aspect_ratio", kLtxAspectRatio,
                       std::string("'") + kLtxAspectRatio + "'", errors);
  detail::checkLiteral(body, "size", kLtxSize,
                       std::string("'") + kLtxSize + "'", errors);
  detail::checkLiteral(body, "duration", kLtxDuration,
                       std::to_string(kLtxDuration), errors);
  detail::checkLiteral(body, "fps", kLtxFps, std::to_string(kLtxFps), errors);

  const bool hasSeed = body.isMember("seed") && !body["seed"].isNull();
  if (hasSeed) {
    const Json::Value& seed = body["seed"];
    if (!seed.isIntegral() || seed.isBool()) {
      detail::addError(errors, "seed", "Input should be a valid integer",
                       "int_type");
    } else if (seed.asInt64() < 0) {
      detail::addError(errors, "seed",
                       "Input should be greater than or equal to 0",
                       "greater_than_equal");
    } else if (seed.asInt64() > kGenerationsSeedMax) {
      detail::addError(errors, "seed",
                       "Input should be less than or equal to " +
                           std::to_string(kGenerationsSeedMax),
                       "less_than_equal");
    }
  }
  if (!errors.empty()) throw ValidationErrors(errors);

  Json::Value out;
  out["prompt"] = body["prompt"];
  out["seed"] = static_cast<Json::Int64>(hasSeed ? body["seed"].asInt64()
                                                 : detail::randomSeed());
  out["aspect_ratio"] = kLtxAspectRatio;
  out["width"] = kLtxWidth;
  out["height"] = kLtxHeight;
  out["fps"] = kLtxFps;
  out["num_frames"] = kLtxFrames;
  // A generations job is always polled: never the synchronous mp4 reply.
  out["async"] = true;
  return out;
}

/** A video job record (`VideoJob::toPublicJson()`) as the generations `Job`:
 *  `expires_at` once it is final, `outputs` once it is completed, with the
 *  download path relative to the server's base URL. */
inline Json::Value ltxGenerationsJob(const Json::Value& job,
                                     int64_t retentionSeconds) {
  const std::string id = job["id"].asString();
  const std::string status = job["status"].asString();
  Json::Value out;
  out["id"] = id;
  out["model"] = kLtxModelId;
  out["status"] = status;
  out["created_at"] = job["created_at"];
  if (job.isMember("completed_at")) {
    out["completed_at"] = job["completed_at"];
    out["expires_at"] = static_cast<Json::Int64>(job["completed_at"].asInt64() +
                                                 retentionSeconds);
  }
  if (job.isMember("error")) out["error"] = job["error"];
  if (status == "completed") {
    const Json::Value& params = job["request_parameters"];
    Json::Value output;
    output["type"] = "video";
    output["url"] = "v1/jobs/" + id + "/content/0";
    output["content_type"] = "video/mp4";
    output["seed"] = params["seed"];
    output["prompt"] = params["prompt"];
    output["width"] = kLtxWidth;
    output["height"] = kLtxHeight;
    output["fps"] = kLtxFps;
    output["num_frames"] = kLtxFrames;
    output["duration"] = static_cast<double>(kLtxFrames) / kLtxFps;
    output["audio"]["codec"] = "aac";
    output["audio"]["sample_rate"] = kLtxAudioSampleRate;
    output["audio"]["channels"] = kLtxAudioChannels;
    out["outputs"].append(output);
  }
  return out;
}

}  // namespace tt::domain::video
