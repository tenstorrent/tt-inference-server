// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <json/json.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <utility>

#include "domain/video/video_deployment.hpp"
#include "domain/video/video_media.hpp"
#include "domain/video_generate_request.hpp"

/**
 * The Python server's generations API for MiniMax-H3 Ref2VA and FL2VA
 * (open_ai_api/generations.py, domain/minimax_h3_request.py), on this server's
 * video job machinery.
 *
 *   POST /v1/generations/lightx2v/minimax-h3-ref2va-lightx2v     (LightX2V)
 *   POST /v1/generations/minimaxai/minimax-h3-ref2va             (base)
 *   POST /v1/generations/lightx2v/minimax-h3-fl2va-lightx2v      (FL2VA)
 *   POST /v1/generations/minimaxai/minimax-h3-fl2va
 *   GET  /v1/jobs/{id}                  the job; `outputs` once done
 *   GET  /v1/jobs/{id}/content/0        the mp4 with its soundtrack
 *
 * Like wan_generations.hpp, the functions here only translate: a generations
 * request into the body of `/v1/videos/generations/ref2va`, and a video job
 * record into the generations `Job`. The controller does the rest.
 *
 * What this does not check is checked where the Ref2VA route checks it
 * (reference counts, media rules, the MiniMax-H3 limits at submit).
 */
namespace tt::domain::video {

inline constexpr const char* kMiniMaxRef2vaLightx2vModelId =
    "lightx2v/minimax-h3-ref2va-lightx2v";
inline constexpr const char* kMiniMaxRef2vaModelId =
    "minimaxai/minimax-h3-ref2va";
inline constexpr const char* kMiniMaxFl2vaLightx2vModelId =
    "lightx2v/minimax-h3-fl2va-lightx2v";
inline constexpr const char* kMiniMaxFl2vaModelId =
    "minimaxai/minimax-h3-fl2va";

/** The model id a MiniMax-H3 deployment reports in its jobs: by the served
 *  runner (`MODEL_RUNNER`), the LightX2V adapter being its own model. */
inline std::string miniMaxModelId() {
  const char* runner = std::getenv("MODEL_RUNNER");
  const std::string name = lowerCase(runner != nullptr ? runner : "");
  const std::string suffix = "-lightx2v";
  const bool light =
      name.size() >= suffix.size() &&
      name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
  if (name.rfind("tt-minimax-h3-fl2va", 0) == 0) {
    return light ? kMiniMaxFl2vaLightx2vModelId : kMiniMaxFl2vaModelId;
  }
  return light ? kMiniMaxRef2vaLightx2vModelId : kMiniMaxRef2vaModelId;
}

namespace detail {

/** One Media (a URL or a data URI) as a `references` source: `{"url"}` for a
 *  URL (fetched before the job is queued, under the media URL policy), else
 *  `{"b64"}` with the data URI's prefix removed. */
inline Json::Value referenceSource(const Json::Value& value,
                                   const std::string& field) {
  if (!value.isString() || value.asString().empty()) {
    throw MediaRequestError(422, field + " entries must be non-empty strings");
  }
  const std::string text = value.asString();
  Json::Value source;
  if (isMediaUrl(text)) {
    source["url"] = text;
    return source;
  }
  if (text.rfind("data:", 0) != 0 || text.find(',') == std::string::npos) {
    throw MediaRequestError(
        422, field + " entries must be a URL or a data URI (data:...;base64,)");
  }
  source["b64"] = text.substr(text.find(',') + 1);
  return source;
}

/** `size` is the tier of Python's `H3Size`: only "768p" is served (the shape
 *  comes from `aspect_ratio`). */
inline void checkSize(const Json::Value& body) {
  if (!body.isMember("size") || body["size"].isNull()) return;
  if (!body["size"].isString() || body["size"].asString() != "768p") {
    throw MediaRequestError(422, "size must be '768p'");
  }
}

/** The request's `seed`, or a random one in [0, 2^31 - 1] when it has none, as
 *  the Python server picks it. Throws MediaRequestError(422) for a non-integer.
 */
inline Json::Value seedOrRandom(const Json::Value& body) {
  if (body.isMember("seed") && !body["seed"].isNull()) {
    if (!body["seed"].isIntegral()) {
      throw MediaRequestError(422, "seed must be an integer");
    }
    return body["seed"];
  }
  static thread_local std::mt19937 generator{std::random_device{}()};
  return Json::Value(std::uniform_int_distribution<Json::Int>(
      0, std::numeric_limits<int32_t>::max())(generator));
}

}  // namespace detail

/** A Ref2VA generations submit body as the body of
 *  `/v1/videos/generations/ref2va`. Throws MediaRequestError: 422 for a
 *  missing, unknown or malformed field. */
inline Json::Value miniMaxRef2vaBody(const Json::Value& body) {
  static const char* const kFields[] = {"prompt",   "aspect_ratio", "size",
                                        "duration", "seed",         "images",
                                        "videos",   "audios"};
  if (!body.isObject()) throw MediaRequestError(422, "Invalid JSON body");
  for (const auto& name : body.getMemberNames()) {
    if (std::find(std::begin(kFields), std::end(kFields), name) ==
        std::end(kFields)) {
      throw MediaRequestError(422, "Extra inputs are not permitted: " + name);
    }
  }
  if (!body.isMember("prompt") || !body["prompt"].isString() ||
      body["prompt"].asString().empty()) {
    throw MediaRequestError(422, "prompt must be a non-empty string");
  }

  Json::Value out;
  out["prompt"] = body["prompt"];
  if (body.isMember("aspect_ratio") && !body["aspect_ratio"].isNull()) {
    if (!body["aspect_ratio"].isString()) {
      throw MediaRequestError(422, "aspect_ratio must be a string");
    }
    out["aspect_ratio"] = body["aspect_ratio"];
  }
  detail::checkSize(body);
  if (body.isMember("duration") && !body["duration"].isNull()) {
    if (!body["duration"].isIntegral()) {
      throw MediaRequestError(422, "duration must be an integer (seconds)");
    }
    out["duration"] = body["duration"];
  }
  out["seed"] = detail::seedOrRandom(body);

  Json::Value references(Json::objectValue);
  for (const char* group : {"images", "videos", "audios"}) {
    if (!body.isMember(group) || body[group].isNull()) continue;
    if (!body[group].isArray()) {
      throw MediaRequestError(422, std::string(group) + " must be a list");
    }
    Json::Value list(Json::arrayValue);
    for (const auto& item : body[group]) {
      list.append(detail::referenceSource(item, group));
    }
    references[group] = list;
  }
  out["references"] = references;
  // A generations job is always polled: never the synchronous mp4 reply.
  out["async"] = true;
  return out;
}

/** A FL2VA generations submit body as the body of
 *  `/v1/videos/generations/i2v`: `first_frame` and `last_frame` become
 *  `image_prompts` entries at frame_pos 0 and -1. Throws MediaRequestError: 422
 *  for a missing, unknown or malformed field, or an `aspect_ratio` that does
 * not fit the frames (with a frame only `adaptive`; without frames never
 *  `adaptive`), as in Python's MiniMaxH3FL2VARequest. */
inline Json::Value miniMaxFl2vaBody(const Json::Value& body) {
  static const char* const kFields[] = {
      "prompt", "aspect_ratio", "size",      "duration",
      "seed",   "first_frame",  "last_frame"};
  if (!body.isObject()) throw MediaRequestError(422, "Invalid JSON body");
  for (const auto& name : body.getMemberNames()) {
    if (std::find(std::begin(kFields), std::end(kFields), name) ==
        std::end(kFields)) {
      throw MediaRequestError(422, "Extra inputs are not permitted: " + name);
    }
  }
  if (!body.isMember("prompt") || !body["prompt"].isString() ||
      body["prompt"].asString().empty()) {
    throw MediaRequestError(422, "prompt must be a non-empty string");
  }

  Json::Value out;
  out["prompt"] = body["prompt"];

  Json::Value prompts(Json::arrayValue);
  for (const auto& [field, framePos] :
       {std::pair<const char*, int>{"first_frame", 0},
        std::pair<const char*, int>{"last_frame", -1}}) {
    if (!body.isMember(field) || body[field].isNull()) continue;
    const Json::Value source = detail::referenceSource(body[field], field);
    Json::Value entry;
    // The I2V body carries a URL or base64 text in `image`.
    entry["image"] = source.isMember("url") ? source["url"] : source["b64"];
    entry["frame_pos"] = framePos;
    prompts.append(entry);
  }
  const bool hasFrames = !prompts.empty();
  if (hasFrames) out["image_prompts"] = prompts;

  std::string ratio = hasFrames ? "adaptive" : "";
  if (body.isMember("aspect_ratio") && !body["aspect_ratio"].isNull()) {
    if (!body["aspect_ratio"].isString()) {
      throw MediaRequestError(422, "aspect_ratio must be a string");
    }
    ratio = body["aspect_ratio"].asString();
  }
  if (hasFrames && ratio != "adaptive") {
    throw MediaRequestError(
        422,
        "aspect_ratio must be 'adaptive' when first_frame or last_frame "
        "is given");
  }
  if (!hasFrames && ratio == "adaptive") {
    throw MediaRequestError(
        422, "aspect_ratio 'adaptive' needs first_frame or last_frame");
  }
  // `adaptive` follows the frame's shape: the runner is sent no ratio.
  if (!ratio.empty() && ratio != "adaptive") out["aspect_ratio"] = ratio;

  detail::checkSize(body);
  if (body.isMember("duration") && !body["duration"].isNull()) {
    if (!body["duration"].isIntegral()) {
      throw MediaRequestError(422, "duration must be an integer (seconds)");
    }
    out["duration"] = body["duration"];
  }
  out["seed"] = detail::seedOrRandom(body);
  // A generations job is always polled: never the synchronous mp4 reply.
  out["async"] = true;
  return out;
}

/** A video job record (`VideoJob::toPublicJson()`) as the generations `Job`:
 *  `outputs` once it is completed. The output URL is `url` (a presigned
 *  output store URL) or, when that is empty, the download path relative to
 *  the server's base URL. */
inline Json::Value miniMaxGenerationsJob(const Json::Value& job,
                                         const std::string& url = {}) {
  const std::string id = job["id"].asString();
  const std::string status = job["status"].asString();
  Json::Value out;
  out["id"] = id;
  out["model"] = miniMaxModelId();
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
    if (params["duration"].isNumeric()) output["duration"] = params["duration"];
    out["outputs"].append(output);
  }
  return out;
}

}  // namespace tt::domain::video
