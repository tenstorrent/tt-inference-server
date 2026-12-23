// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <json/json.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "domain/video/generations_request.hpp"
#include "domain/video/h3_admission.hpp"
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
 *   POST /v1/generations/videorebirthai/minimax-h3-ref2va-hyperflow
 *   POST /v1/generations/videorebirthai/minimax-h3-fl2va-hyperflow
 *   GET  /v1/jobs/{id}                  the job; `outputs` once done
 *   GET  /v1/jobs/{id}/content/0        the mp4 with its soundtrack
 *
 * Like wan_generations.hpp, the functions here only translate: a generations
 * request into the body of `/v1/videos/generations/ref2va` (or `i2v`), and a
 * video job record into the generations `Job`. The controller does the rest.
 *
 * The schema is checked here, as Python's MiniMaxH3*Request does; the media
 * (decoding, probing, the MiniMax-H3 limits) where the Ref2VA and I2V routes
 * check it, at submit.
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
inline constexpr const char* kMiniMaxRef2vaHyperflowModelId =
    "videorebirthai/minimax-h3-ref2va-hyperflow";
inline constexpr const char* kMiniMaxFl2vaHyperflowModelId =
    "videorebirthai/minimax-h3-fl2va-hyperflow";

// What a MiniMax-H3 output is (tt-metal models/tt_dit/pipelines/minimax_h3):
// 24 fps, 5 s unless asked, on a canvas with a short edge of 768 (the "768p"
// tier); the soundtrack is the audio VAE's 32 kHz stereo, AAC in the mp4.
inline constexpr int kH3Fps = 24;
inline constexpr int kH3DefaultDuration = 5;
inline constexpr const char* kH3Size = "768p";
inline constexpr int kH3ShortEdge = 768;
inline constexpr const char* kH3DefaultRatio = "16:9";
inline constexpr int kH3AudioSampleRate = 32000;
inline constexpr int kH3AudioChannels = 2;

/** The output (width, height) for a shape: Python's `h3_canvas` (tt-metal's
 *  `resolve_canvas_size`). The short edge is 768, the area at most 768x1344,
 *  each side the nearest multiple of 32 (ties to even, as Python rounds). */
inline std::pair<int, int> h3Canvas(double width, double height) {
  const double ratio = width / height;
  double w = ratio >= 1 ? kH3ShortEdge * ratio : kH3ShortEdge;
  double h = ratio >= 1 ? kH3ShortEdge : kH3ShortEdge / ratio;
  if (w * h > static_cast<double>(h3::kMaxPixels)) {
    const double scale = std::sqrt(h3::kMaxPixels / (w * h));
    w *= scale;
    h *= scale;
  }
  auto snap = [](double side) {
    const int m = h3::kCanvasMultiple;
    return std::max(m, static_cast<int>(std::nearbyint(side / m)) * m);
  };
  return {snap(w), snap(h)};
}

/** The frames of `seconds` at 24 fps, up to the next 17n + 5 the video VAE
 *  encodes. */
inline int h3NumFrames(int seconds) {
  int frames = seconds * kH3Fps;
  while (frames % 17 != 5) ++frames;
  return frames;
}

// What a MiniMax-H3 output is (tt-metal models/tt_dit/pipelines/minimax_h3):
// 24 fps, 5 s unless asked, on a canvas with a short edge of 768 (the "768p"
// tier); the soundtrack is the audio VAE's 32 kHz stereo, AAC in the mp4.
inline constexpr int kH3Fps = 24;
inline constexpr int kH3DefaultDuration = 5;
inline constexpr const char* kH3Size = "768p";
inline constexpr int kH3ShortEdge = 768;
inline constexpr const char* kH3DefaultRatio = "16:9";
inline constexpr int kH3AudioSampleRate = 32000;
inline constexpr int kH3AudioChannels = 2;

/** The output (width, height) for a shape: Python's `h3_canvas` (tt-metal's
 *  `resolve_canvas_size`). The short edge is 768, the area at most 768x1344,
 *  each side the nearest multiple of 32 (ties to even, as Python rounds). */
inline std::pair<int, int> h3Canvas(double width, double height) {
  const double ratio = width / height;
  double w = ratio >= 1 ? kH3ShortEdge * ratio : kH3ShortEdge;
  double h = ratio >= 1 ? kH3ShortEdge : kH3ShortEdge / ratio;
  if (w * h > static_cast<double>(h3::kMaxPixels)) {
    const double scale = std::sqrt(h3::kMaxPixels / (w * h));
    w *= scale;
    h *= scale;
  }
  auto snap = [](double side) {
    const int m = h3::kCanvasMultiple;
    return std::max(m, static_cast<int>(std::nearbyint(side / m)) * m);
  };
  return {snap(w), snap(h)};
}

/** The frames of `seconds` at 24 fps, up to the next 17n + 5 the video VAE
 *  encodes. */
inline int h3NumFrames(int seconds) {
  int frames = seconds * kH3Fps;
  while (frames % 17 != 5) ++frames;
  return frames;
}

/** The model id a MiniMax-H3 deployment reports in its jobs: by the served
 *  runner (`MODEL_RUNNER`), each adapter being its own model. */
inline std::string miniMaxModelId() {
  const char* runner = std::getenv("MODEL_RUNNER");
  const std::string name = lowerCase(runner != nullptr ? runner : "");
  if (name == "tt-minimax-h3-fl2va-hyperflow") {
    return kMiniMaxFl2vaHyperflowModelId;
  }
  if (name == "tt-minimax-h3-ref2va-hyperflow") {
    return kMiniMaxRef2vaHyperflowModelId;
  }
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

/** Python's `H3Ratio` (or `H3KeyframesRatio` with `adaptive`): `16x9`,
 *  `16/9` and ` 16 : 9 ` are `16:9`; a ratio that is not served is an error.
 *  The value, or nullopt when it is absent or invalid. */
inline std::optional<std::string> h3Ratio(const Json::Value& body,
                                          bool adaptive, Json::Value& errors) {
  if (!body.isMember("aspect_ratio") || body["aspect_ratio"].isNull()) {
    return std::nullopt;
  }
  const Json::Value& value = body["aspect_ratio"];
  if (!value.isString() || (value.asString() == "adaptive" && !adaptive)) {
    std::vector<std::string> allowed;
    if (adaptive) allowed.push_back("adaptive");
    for (const auto& r : h3::kAspectRatios) {
      allowed.push_back(std::to_string(r[0]) + ":" + std::to_string(r[1]));
    }
    checkOneOf(body, "aspect_ratio", allowed, false, errors);
    return std::nullopt;
  }
  if (value.asString() == "adaptive") return value.asString();
  try {
    const auto [w, h] = h3::parseAspectRatio(value.asString());
    return std::to_string(w) + ":" + std::to_string(h);
  } catch (const std::invalid_argument& e) {
    addError(errors, "aspect_ratio", std::string("Value error, ") + e.what(),
             "value_error");
    return std::nullopt;
  }
}

/** What every MiniMax-H3 request has: a prompt that is not blank, the "768p"
 *  tier, 4 to 15 s, a seed. Returns the seed given. */
inline std::optional<int64_t> checkH3Fields(const Json::Value& body,
                                            Json::Value& errors) {
  checkPrompt(body, errors, /*notBlank=*/true);
  checkOneOf(body, "size", {kH3Size}, false, errors);
  checkIntRange(body, "duration", h3::kMinDurationS, h3::kMaxDurationS, errors);
  return checkSeed(body, errors);
}

/** The fields every MiniMax-H3 job runs with, defaults included, so its
 *  record says what the output is. */
inline void h3Out(const Json::Value& body, std::optional<int64_t> seed,
                  Json::Value& out) {
  out["prompt"] = body["prompt"];
  out["duration"] = body.isMember("duration") && !body["duration"].isNull()
                        ? body["duration"]
                        : Json::Value(kH3DefaultDuration);
  out["seed"] = static_cast<Json::Int64>(seed.value_or(randomSeed()));
  // A generations job is always polled: never the synchronous mp4 reply.
  out["async"] = true;
}

}  // namespace detail

/** A Ref2VA generations submit body as the body of
 *  `/v1/videos/generations/ref2va`. Throws ValidationErrors with every
 *  missing, unknown or invalid field, as Python's MiniMaxH3Ref2VARequest
 *  (and then its reference counts), or MediaRequestError (413) for an inline
 *  file over its cap. Each video keeps its own soundtrack flag. */
inline Json::Value miniMaxRef2vaBody(const Json::Value& body) {
  Json::Value errors(Json::arrayValue);
  if (!detail::checkFields(body,
                           {"prompt", "aspect_ratio", "size", "duration",
                            "seed", "images", "videos", "audios", "use_audio"},
                           errors)) {
    throw ValidationErrors(errors);
  }
  const auto seed = detail::checkH3Fields(body, errors);
  const auto ratio = detail::h3Ratio(body, /*adaptive=*/false, errors);

  struct Group {
    const char* field;
    const char* kind;
    int max;
  };
  Json::Value references(Json::objectValue);
  for (const Group& group :
       {Group{"images", "image", h3::kMaxReferenceImages},
        Group{"videos", "video", h3::kMaxReferenceVideos},
        Group{"audios", "audio", h3::kMaxReferenceAudios}}) {
    if (!body.isMember(group.field)) continue;
    const Json::Value& items = body[group.field];
    if (!items.isArray()) {
      detail::addError(errors, group.field, "Input should be a valid list",
                       "list_type");
      continue;
    }
    if (items.size() > static_cast<Json::ArrayIndex>(group.max)) {
      detail::addError(errors, group.field,
                       "List should have at most " + std::to_string(group.max) +
                           " items after validation, not " +
                           std::to_string(items.size()),
                       "too_long");
      continue;
    }
    Json::Value list(Json::arrayValue);
    for (Json::ArrayIndex i = 0; i < items.size(); ++i) {
      const auto value = detail::mediaValue(items[i], group.kind, group.field,
                                            static_cast<int>(i), errors);
      if (!value) continue;
      Json::Value source;
      source[isMediaUrl(*value) ? "url" : "b64"] = *value;
      list.append(source);
    }
    references[group.field] = list;
  }
  if (!errors.empty()) throw ValidationErrors(errors);
  // Read through a const reference: a missing group must not become null.
  const Json::Value& groups = references;
  if (body.isMember("use_audio")) {
    const auto& flags = body["use_audio"];
    if (!flags.isArray()) {
      detail::addError(errors, "use_audio", "Input should be a valid list",
                       "list_type");
    } else if (flags.size() != groups["videos"].size()) {
      detail::addError(errors, "", "use_audio needs one entry per video",
                       "value_error");
    } else {
      for (Json::ArrayIndex i = 0; i < flags.size(); ++i) {
        if (!flags[i].isBool()) {
          detail::addError(errors, "use_audio", "Expected a boolean",
                           "bool_type", static_cast<int>(i));
        } else {
          references["videos"][i]["use_audio"] = flags[i];
        }
      }
    }
    if (!errors.empty()) throw ValidationErrors(errors);
  }
  try {
    checkReferenceCounts(groups["images"].size(), groups["videos"].size(),
                         groups["audios"].size());
  } catch (const std::invalid_argument& e) {
    detail::addError(errors, "", std::string("Value error, ") + e.what(),
                     "value_error");
    throw ValidationErrors(errors);
  }
  for (const Group& group :
       {Group{"images", "image", 0}, Group{"videos", "video", 0},
        Group{"audios", "audio", 0}}) {
    for (const auto& source : groups[group.field]) {
      detail::checkMediaSize(source["b64"].asString(), group.kind);
    }
  }

  Json::Value out;
  detail::h3Out(body, seed, out);
  out["aspect_ratio"] = ratio.value_or(kH3DefaultRatio);
  out["references"] = references;
  return out;
}

/** A FL2VA generations submit body as the body of
 *  `/v1/videos/generations/i2v`: `first_frame` and `last_frame` become
 *  `image_prompts` entries at frame_pos 0 and -1. Throws ValidationErrors
 *  with every missing, unknown or invalid field, as Python's
 *  MiniMaxH3FL2VARequest, then for an `aspect_ratio` that does not fit the
 *  frames (with a frame only `adaptive`; without frames never `adaptive`);
 *  MediaRequestError (413) for an inline frame over 30 MB. */
inline Json::Value miniMaxFl2vaBody(const Json::Value& body) {
  Json::Value errors(Json::arrayValue);
  if (!detail::checkFields(body,
                           {"prompt", "aspect_ratio", "size", "duration",
                            "seed", "first_frame", "last_frame"},
                           errors)) {
    throw ValidationErrors(errors);
  }
  const auto seed = detail::checkH3Fields(body, errors);
  const auto ratio = detail::h3Ratio(body, /*adaptive=*/true, errors);
  Json::Value prompts(Json::arrayValue);
  for (const auto& [field, framePos] :
       {std::pair<const char*, int>{"first_frame", 0},
        std::pair<const char*, int>{"last_frame", -1}}) {
    if (!body.isMember(field) || body[field].isNull()) continue;
    const auto value =
        detail::mediaValue(body[field], "image", field, std::nullopt, errors);
    if (!value) continue;
    Json::Value entry;
    // The I2V body carries a URL or base64 text in `image`.
    entry["image"] = *value;
    entry["frame_pos"] = framePos;
    prompts.append(entry);
  }
  if (!errors.empty()) throw ValidationErrors(errors);

  const bool hasFrames = !prompts.empty();
  if (hasFrames && ratio && *ratio != "adaptive") {
    detail::addError(errors, "",
                     "Value error, aspect_ratio must be 'adaptive' when "
                     "first_frame or last_frame is given",
                     "value_error");
  } else if (!hasFrames && ratio == "adaptive") {
    detail::addError(errors, "",
                     "Value error, aspect_ratio adaptive needs a first_frame "
                     "or last_frame",
                     "value_error");
  }
  if (!errors.empty()) throw ValidationErrors(errors);
  for (const auto& entry : prompts) {
    detail::checkMediaSize(entry["image"].asString(), "image");
  }

  Json::Value out;
  detail::h3Out(body, seed, out);
  if (hasFrames) {
    // `adaptive` follows the frame's shape: the runner is sent no ratio.
    out["image_prompts"] = prompts;
  } else {
    out["aspect_ratio"] = ratio.value_or(kH3DefaultRatio);
  }
  return out;
}

/** A video job record (`VideoJob::toPublicJson()`) as the generations `Job`:
 *  `expires_at` once it is final, `outputs` once it is completed, using the
 *  presigned output store URL or, when empty, the relative download path.
 *  The output's size follows its aspect ratio or, for `adaptive` requests,
 *  the first keyframe (`keyframe_width`, `keyframe_height` in the record). */
inline Json::Value miniMaxGenerationsJob(const Json::Value& job,
                                         int64_t retentionSeconds,
                                         const std::string& url = {}) {
  const std::string id = job["id"].asString();
  const std::string status = job["status"].asString();
  Json::Value out;
  out["id"] = id;
  out["model"] = miniMaxModelId();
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
    std::pair<int, int> shape{16, 9};
    if (params["keyframe_width"].isIntegral() &&
        params["keyframe_height"].isIntegral()) {
      shape = {params["keyframe_width"].asInt(),
               params["keyframe_height"].asInt()};
    } else if (params["aspect_ratio"].isString()) {
      try {
        shape = h3::parseAspectRatio(params["aspect_ratio"].asString());
      } catch (const std::invalid_argument&) {
        // Not a ratio the model serves, so not one a job ran with.
      }
    }
    const auto size = h3Canvas(shape.first, shape.second);
    const int frames =
        h3NumFrames(params["duration"].isNumeric() ? params["duration"].asInt()
                                                   : kH3DefaultDuration);
    Json::Value output;
    output["type"] = "video";
    output["url"] = url.empty() ? "v1/jobs/" + id + "/content/0" : url;
    output["content_type"] = "video/mp4";
    if (params["seed"].isIntegral()) output["seed"] = params["seed"];
    output["prompt"] = params["prompt"];
    output["width"] = size.first;
    output["height"] = size.second;
    output["fps"] = kH3Fps;
    output["num_frames"] = frames;
    output["duration"] = static_cast<double>(frames) / kH3Fps;
    output["audio"]["codec"] = "aac";
    output["audio"]["sample_rate"] = kH3AudioSampleRate;
    output["audio"]["channels"] = kH3AudioChannels;
    out["outputs"].append(output);
  }
  return out;
}

}  // namespace tt::domain::video
