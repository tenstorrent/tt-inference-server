// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <json/json.h>

#include <algorithm>
#include <string>
#include <utility>

#include "domain/video/video_media.hpp"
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

// The one size this server's I2V pipeline is built for: 480p 16:9, 832x480
// (kWan22I2VWidth/Height in runtime/dit/dit_models.hpp; a test pins both).
inline constexpr const char* kWanServedSize = "480p";
inline constexpr const char* kWanServedRatio = "16:9";
inline constexpr int kWanServedWidth = 832;
inline constexpr int kWanServedHeight = 480;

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

namespace detail {

inline const std::string& requiredString(const Json::Value& body,
                                         const char* name,
                                         std::string& storage) {
  if (!body.isMember(name) || body[name].isNull()) {
    throw MediaRequestError(422, std::string("Field required: ") + name);
  }
  if (!body[name].isString()) {
    throw MediaRequestError(422, std::string(name) + " must be a string");
  }
  storage = body[name].asString();
  return storage;
}

/** A media field as the `image` of an `image_prompts` entry: Python's `Media`
 *  is a URL or a data URI. A URL stays as it is (the controller fetches it
 *  under the media URL policy before the job is queued); a data URI becomes
 *  its bare base64. */
inline std::string frameImage(const Json::Value& body, const char* name) {
  std::string value;
  requiredString(body, name, value);
  if (isMediaUrl(value)) return value;
  if (value.rfind("data:", 0) != 0 || value.find(',') == std::string::npos) {
    throw MediaRequestError(
        422,
        std::string(name) + " must be a data URI (data:image/...;base64,)");
  }
  return value.substr(value.find(',') + 1);
}

}  // namespace detail

/** A generations submit body as the body of `/v1/videos/generations/i2v`.
 *  Throws MediaRequestError (status and message to answer): 422 for a missing,
 *  unknown or invalid field. A size other than the served
 *  one is a 422, like Python's `media_errors()` for a size the mesh does not
 *  serve. */
inline Json::Value wanI2VBody(const Json::Value& body) {
  static const char* const kFields[] = {
      "prompt", "negative_prompt", "first_frame", "last_frame", "aspect_ratio",
      "size",   "frames",          "seed"};
  if (!body.isObject()) {
    throw MediaRequestError(422, "Invalid JSON body");
  }
  for (const auto& name : body.getMemberNames()) {
    if (std::find(std::begin(kFields), std::end(kFields), name) ==
        std::end(kFields)) {
      throw MediaRequestError(422, "Extra inputs are not permitted: " + name);
    }
  }

  std::string prompt, ratio, size;
  detail::requiredString(body, "prompt", prompt);
  if (prompt.empty()) throw MediaRequestError(422, "prompt must not be empty");
  detail::requiredString(body, "aspect_ratio", ratio);
  detail::requiredString(body, "size", size);
  if (ratio != "16:9" && ratio != "9:16") {
    throw MediaRequestError(422, "aspect_ratio must be '16:9' or '9:16'");
  }
  if (size != "480p" && size != "720p") {
    throw MediaRequestError(422, "size must be '480p' or '720p'");
  }
  if (size != kWanServedSize || ratio != kWanServedRatio) {
    throw MediaRequestError(
        422, "This deployment serves only size=" + std::string(kWanServedSize) +
                 " with aspect_ratio=" + kWanServedRatio + " (" +
                 std::to_string(kWanServedWidth) + "x" +
                 std::to_string(kWanServedHeight) + ")");
  }
  if (body.isMember("frames") && !body["frames"].isNull() &&
      !(body["frames"].isIntegral() &&
        body["frames"].asInt64() == kWanFrames)) {
    throw MediaRequestError(
        422, "frames must be " + std::to_string(kWanFrames) + " for now");
  }

  Json::Value out;
  out["prompt"] = prompt;
  out["negative_prompt"] =
      (body.isMember("negative_prompt") && !body["negative_prompt"].isNull())
          ? body["negative_prompt"]
          : Json::Value(kWanNegativePrompt);
  if (!out["negative_prompt"].isString()) {
    throw MediaRequestError(422, "negative_prompt must be a string");
  }
  if (body.isMember("seed") && !body["seed"].isNull()) {
    if (!body["seed"].isIntegral()) {
      throw MediaRequestError(422, "seed must be an integer");
    }
    out["seed"] = body["seed"];
  }
  out["num_inference_steps"] = kWanI2VSteps;
  out["aspect_ratio"] = ratio;
  out["width"] = kWanServedWidth;
  out["height"] = kWanServedHeight;
  out["fps"] = kWanFps;
  out["num_frames"] = kWanFrames;

  Json::Value first;
  first["image"] = detail::frameImage(body, "first_frame");
  first["frame_pos"] = 0;
  out["image_prompts"].append(first);
  if (body.isMember("last_frame") && !body["last_frame"].isNull()) {
    Json::Value last;
    last["image"] = detail::frameImage(body, "last_frame");
    last["frame_pos"] = kWanFrames - 1;
    out["image_prompts"].append(last);
  }
  // A generations job is always polled: never the synchronous mp4 reply.
  out["async"] = true;
  return out;
}

/** A video job record (`VideoJob::toPublicJson()`) as the generations `Job`:
 *  `outputs` once it is completed. The output URL is `url` (a presigned
 *  output store URL) or, when that is empty, the download path relative to
 *  the server's base URL. */
inline Json::Value wanGenerationsJob(const Json::Value& job,
                                     const std::string& url = {}) {
  const std::string id = job["id"].asString();
  const std::string status = job["status"].asString();
  Json::Value out;
  out["id"] = id;
  out["model"] = kWanI2VModelId;
  out["status"] = status;
  out["created_at"] = job["created_at"];
  if (job.isMember("completed_at")) out["completed_at"] = job["completed_at"];
  if (job.isMember("error")) out["error"] = job["error"];
  if (status == "completed") {
    const Json::Value& params = job["request_parameters"];
    Json::Value output;
    output["type"] = "video";
    output["url"] = url.empty() ? "v1/jobs/" + id + "/content/0" : url;
    output["content_type"] = "video/mp4";
    if (params["seed"].isIntegral()) output["seed"] = params["seed"];
    output["prompt"] = params["prompt"];
    output["width"] = params["width"].isNull() ? Json::Value(kWanServedWidth)
                                               : params["width"];
    output["height"] = params["height"].isNull() ? Json::Value(kWanServedHeight)
                                                 : params["height"];
    output["fps"] = kWanFps;
    output["num_frames"] = kWanFrames;
    output["duration"] = static_cast<double>(kWanFrames) / kWanFps;
    out["outputs"].append(output);
  }
  return out;
}

}  // namespace tt::domain::video
