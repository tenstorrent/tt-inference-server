// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <json/json.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "domain/video/generations_request.hpp"
#include "domain/video_generate_request.hpp"

/**
 * The Python server's generations API for Wan2.2 I2V
 * (open_ai_api/generations.py, domain/wan22_i2v_a14b_request.py), on this
 * server's video job machinery.
 *
 *   POST /v1/generations/wan-ai/wan2.2-i2v-a14b   submit, 202 + the job
 *   GET  /v1/jobs/{id}                            the job; `outputs` once done
 *   GET  /v1/jobs/{id}/content/0                  the mp4
 *
 * The functions here only translate: a generations request into the body the
 * `/v1/videos/generations/i2v` path takes, and a video job record into the
 * generations `Job`. The controller (api/video_controller.cpp) does the rest.
 */
namespace tt::domain::video {

inline constexpr const char* kWanI2VModelId = "wan-ai/wan2.2-i2v-a14b";

// The generations API runs the model's reference defaults: it takes no step
// count (WAN22_I2V_A14B_NUM_STEPS) and plays at a fixed 16 fps.
inline constexpr int kWanI2VSteps = 40;
inline constexpr int kWanFps = 16;
inline constexpr int kWanFrames = 81;

/** The runner whose generations route this is (Python GENERATION_MODELS):
 *  the I2V fine-tunes have none. */
inline constexpr const char* kWanI2VRunner = "tt-wan2.2-i2v";

/** (width, height): tt-metal's WAN_DEFAULT_RESOLUTION, all a mesh without a
 *  served-size entry builds. */
inline const std::vector<std::pair<int, int>> kWanDefaultSizes = {{832, 480}};

inline bool servesWanGenerations() {
  const char* runner = std::getenv("MODEL_RUNNER");
  return lowerCase(runner != nullptr ? runner : "") == kWanI2VRunner;
}

// sample_neg_prompt in Wan2.2's wan/configs/shared_config.py: what a request
// without a negative_prompt gets (WAN_NEGATIVE_PROMPT in the Python server).
inline constexpr const char* kWanNegativePrompt =
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整"
    "体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部"
    "，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走";

/** (width, height) of a size tier and ratio: Wan2.2's reference sizes;
 *  {0, 0} when either is unknown. */
inline std::pair<int, int> wanSize(const std::string& size,
                                   const std::string& ratio) {
  if (size == "480p") {
    if (ratio == "16:9") return {832, 480};
    if (ratio == "9:16") return {480, 832};
  } else if (size == "720p") {
    if (ratio == "16:9") return {1280, 720};
    if (ratio == "9:16") return {720, 1280};
  }
  return {0, 0};
}

/** A generations submit body as the body of `/v1/videos/generations/i2v`.
 *  Throws ValidationErrors with every missing, unknown or invalid field, as
 *  Python's Wan22i2vA14bRequest; a size not in `served` (width, height) is a
 *  `size` error, like Python's `media_errors()` for a size the mesh does not
 *  serve.
 *  Throws MediaRequestError (413) for an inline frame over 30 MB. A request
 *  without a seed gets a random one, so the job reports the seed it was made
 *  with. */
inline Json::Value wanI2VBody(
    const Json::Value& body,
    const std::vector<std::pair<int, int>>& served = kWanDefaultSizes) {
  Json::Value errors(Json::arrayValue);
  if (!detail::checkFields(
          body,
          {"prompt", "negative_prompt", "first_frame", "last_frame",
           "aspect_ratio", "size", "frames", "seed"},
          errors)) {
    throw ValidationErrors(errors);
  }
  detail::checkPrompt(body, errors);
  if (body.isMember("negative_prompt") && !body["negative_prompt"].isString()) {
    detail::addError(errors, "negative_prompt",
                     "Input should be a valid string", "string_type");
  }
  const auto ratio =
      detail::checkOneOf(body, "aspect_ratio", {"16:9", "9:16"}, true, errors);
  const auto size =
      detail::checkOneOf(body, "size", {"480p", "720p"}, true, errors);
  detail::checkIntRange(body, "frames", kWanFrames, kWanFrames, errors);
  const auto seed = detail::checkSeed(body, errors);
  std::optional<std::string> first, last;
  if (!body.isMember("first_frame")) {
    detail::addError(errors, "first_frame", "Field required", "missing");
  } else {
    first = detail::mediaValue(body["first_frame"], "image", "first_frame",
                               std::nullopt, errors);
  }
  if (body.isMember("last_frame") && !body["last_frame"].isNull()) {
    last = detail::mediaValue(body["last_frame"], "image", "last_frame",
                              std::nullopt, errors);
  }
  if (!errors.empty()) throw ValidationErrors(errors);
  const auto [width, height] = wanSize(*size, *ratio);
  if (std::find(served.begin(), served.end(), std::make_pair(width, height)) ==
      served.end()) {
    // tt-metal's validate_request message, with Python's list repr.
    std::string list;
    for (const auto& [w, h] : served) {
      list += (list.empty() ? "(" : ", (") + std::to_string(w) + ", " +
              std::to_string(h) + ")";
    }
    detail::addError(errors, "size",
                     "unsupported size " + std::to_string(width) + "x" +
                         std::to_string(height) + "; this deployment serves [" +
                         list + "]",
                     "value_error");
    throw ValidationErrors(errors);
  }
  detail::checkMediaSize(*first, "image");
  if (last) detail::checkMediaSize(*last, "image");

  Json::Value out;
  out["prompt"] = body["prompt"];
  out["negative_prompt"] = body.isMember("negative_prompt")
                               ? body["negative_prompt"]
                               : Json::Value(kWanNegativePrompt);
  out["seed"] = static_cast<Json::Int64>(seed.value_or(detail::randomSeed()));
  out["num_inference_steps"] = kWanI2VSteps;
  out["aspect_ratio"] = *ratio;
  out["width"] = width;
  out["height"] = height;
  out["fps"] = kWanFps;
  out["num_frames"] = kWanFrames;

  // A URL stays as it is: the controller fetches it before the job is queued.
  Json::Value entry;
  entry["image"] = *first;
  entry["frame_pos"] = 0;
  out["image_prompts"].append(entry);
  if (last) {
    entry["image"] = *last;
    entry["frame_pos"] = kWanFrames - 1;
    out["image_prompts"].append(entry);
  }
  // A generations job is always polled: never the synchronous mp4 reply.
  out["async"] = true;
  return out;
}

/** A video job record (`VideoJob::toPublicJson()`) as the generations `Job`:
 *  `expires_at` once it is final, `outputs` once it is completed. The output
 *  URL is `url` (a presigned output store URL) or, when that is empty, the
 *  download path relative to the server's base URL. */
inline Json::Value wanGenerationsJob(const Json::Value& job,
                                     int64_t retentionSeconds,
                                     const std::string& url = {}) {
  const std::string id = job["id"].asString();
  const std::string status = job["status"].asString();
  Json::Value out;
  out["id"] = id;
  out["model"] = kWanI2VModelId;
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
    output["url"] = url.empty() ? "v1/jobs/" + id + "/content/0" : url;
    output["content_type"] = "video/mp4";
    if (params["seed"].isIntegral()) output["seed"] = params["seed"];
    output["prompt"] = params["prompt"];
    output["width"] = params["width"].isNull()
                          ? Json::Value(kWanDefaultSizes.front().first)
                          : params["width"];
    output["height"] = params["height"].isNull()
                           ? Json::Value(kWanDefaultSizes.front().second)
                           : params["height"];
    output["fps"] = kWanFps;
    output["num_frames"] = kWanFrames;
    output["duration"] = static_cast<double>(kWanFrames) / kWanFps;
    // Wan2.2 makes no sound.
    output["audio"] = Json::nullValue;
    out["outputs"].append(output);
  }
  return out;
}

}  // namespace tt::domain::video
