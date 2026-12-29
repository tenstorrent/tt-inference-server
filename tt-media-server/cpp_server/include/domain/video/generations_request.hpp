// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <json/json.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "domain/video/video_media.hpp"

/**
 * What every model of the Python server's generations API shares
 * (domain/generation_request.py, model_services/generation_service.py): a
 * refused request lists every problem as pydantic's ValidationError does, and
 * a request without a seed gets one, so its output reports the seed it was
 * made with. The per-model translators (wan_, minimax_, ltx_generations.hpp)
 * are built from these.
 */
namespace tt::domain::video {

// MAX_SEED of domain/generation_request.py.
inline constexpr int64_t kGenerationsSeedMax = 2147483647;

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

/** One error at `("body", field[, index])`; an empty `field` is the body as a
 *  whole, where pydantic puts what a model validator refuses. */
inline void addError(Json::Value& errors, const std::string& field,
                     const std::string& msg, const std::string& type,
                     std::optional<int> index = std::nullopt) {
  Json::Value error;
  error["loc"].append("body");
  if (!field.empty()) error["loc"].append(field);
  if (index) error["loc"].append(*index);
  error["msg"] = msg;
  error["type"] = type;
  errors.append(error);
}

/** pydantic's `extra="forbid"`: false (and one error) when the body is not an
 *  object, else one error per field not in `fields`. */
inline bool checkFields(const Json::Value& body,
                        const std::vector<std::string>& fields,
                        Json::Value& errors) {
  if (!body.isObject()) {
    addError(errors, "", "Input should be a valid dictionary", "dict_type");
    return false;
  }
  for (const auto& name : body.getMemberNames()) {
    if (std::find(fields.begin(), fields.end(), name) == fields.end()) {
      addError(errors, name, "Extra inputs are not permitted",
               "extra_forbidden");
    }
  }
  return true;
}

/** `prompt: str = Field(min_length=1)`; `notBlank` adds MiniMax-H3's rule
 *  that it is not only spaces. */
inline void checkPrompt(const Json::Value& body, Json::Value& errors,
                        bool notBlank = false) {
  if (!body.isMember("prompt")) {
    addError(errors, "prompt", "Field required", "missing");
    return;
  }
  const Json::Value& prompt = body["prompt"];
  if (!prompt.isString()) {
    addError(errors, "prompt", "Input should be a valid string", "string_type");
    return;
  }
  const std::string text = prompt.asString();
  if (text.empty()) {
    addError(errors, "prompt", "String should have at least 1 character",
             "string_too_short");
  } else if (notBlank &&
             std::all_of(text.begin(), text.end(),
                         [](unsigned char c) { return std::isspace(c); })) {
    addError(errors, "prompt", "Value error, prompt must not be empty",
             "value_error");
  }
}

/** An optional integer field from `min` to `max` (pydantic's ge/le); null
 *  is the default. */
inline void checkIntRange(const Json::Value& body, const char* name,
                          int64_t min, int64_t max, Json::Value& errors) {
  if (!body.isMember(name) || body[name].isNull()) return;
  const Json::Value& value = body[name];
  if (!value.isIntegral() || value.isBool()) {
    addError(errors, name, "Input should be a valid integer", "int_type");
  } else if (!value.isInt64() || value.asInt64() > max) {
    addError(errors, name,
             "Input should be less than or equal to " + std::to_string(max),
             "less_than_equal");
  } else if (value.asInt64() < min) {
    addError(errors, name,
             "Input should be greater than or equal to " + std::to_string(min),
             "greater_than_equal");
  }
}

/** `seed: Optional[Seed]`: the seed given, or nullopt when there is none (or
 *  it is invalid, which adds an error). */
inline std::optional<int64_t> checkSeed(const Json::Value& body,
                                        Json::Value& errors) {
  if (!body.isMember("seed") || body["seed"].isNull()) return std::nullopt;
  const Json::Value::ArrayIndex before = errors.size();
  checkIntRange(body, "seed", 0, kGenerationsSeedMax, errors);
  if (errors.size() != before) return std::nullopt;
  return body["seed"].asInt64();
}

/** A string field that must be one of `allowed` (pydantic's `Literal`): the
 *  value, or nullopt when it is absent (an error if `required`) or invalid. */
inline std::optional<std::string> checkOneOf(
    const Json::Value& body, const char* name,
    const std::vector<std::string>& allowed, bool required,
    Json::Value& errors) {
  if (!body.isMember(name)) {
    if (required) addError(errors, name, "Field required", "missing");
    return std::nullopt;
  }
  const Json::Value& value = body[name];
  if (value.isString() && std::find(allowed.begin(), allowed.end(),
                                    value.asString()) != allowed.end()) {
    return value.asString();
  }
  std::string shown;
  for (size_t i = 0; i < allowed.size(); ++i) {
    shown += (i == 0 ? "" : i + 1 == allowed.size() ? " or " : ", ");
    shown += "'" + allowed[i] + "'";
  }
  addError(errors, name, "Input should be " + shown, "literal_error");
  return std::nullopt;
}

/** One `Media` value (`kind` is "image", "video" or "audio"): an http(s) URL
 *  as it is, which the controller fetches under the media URL policy, or a
 *  `data:<kind>/...;base64,` URI as its bare base64. Anything else, bare
 *  base64 included, is an error and nullopt. */
inline std::optional<std::string> mediaValue(const Json::Value& value,
                                             const std::string& kind,
                                             const std::string& field,
                                             std::optional<int> index,
                                             Json::Value& errors) {
  if (!value.isString()) {
    addError(errors, field, "Input should be a valid string", "string_type",
             index);
    return std::nullopt;
  }
  const std::string text = value.asString();
  if (isMediaUrl(text)) return text;
  const std::string head = lowerCase(text.substr(0, 64));
  const std::string prefix = "data:" + kind + "/";
  const auto marker = head.find(";base64,");
  const bool subtype =
      marker != std::string::npos && marker > prefix.size() &&
      std::all_of(head.begin() + prefix.size(), head.begin() + marker,
                  [](unsigned char c) {
                    return std::isalnum(c) || c == '.' || c == '+' || c == '-';
                  });
  if (head.rfind(prefix, 0) != 0 || !subtype) {
    addError(errors, field,
             "Value error, must be an https:// URL or a base64 data URI "
             "(data:" +
                 kind + "/...;base64,...)",
             "value_error", index);
    return std::nullopt;
  }
  return text.substr(marker + 8);
}

/** Python's per-file cap of an inline input (`MEDIA_MAX_BYTES`): over it is
 *  a 413, as Python answers it, not one of the 422 problems. */
inline void checkMediaSize(const std::string& base64, const std::string& kind) {
  const size_t maxBytes = kind == "video"   ? kMaxVideoBytes
                          : kind == "audio" ? kMaxAudioBytes
                                            : kMaxImageBytes;
  if (!isMediaUrl(base64) && base64.size() > base64Length(maxBytes)) {
    throw MediaRequestError(413, std::string(kind == "video" ? "A " : "An ") +
                                     kind + " input is over " +
                                     std::to_string(maxBytes) + " bytes");
  }
}

inline int64_t randomSeed() {
  static thread_local std::mt19937_64 rng{std::random_device{}()};
  return std::uniform_int_distribution<int64_t>(0, kGenerationsSeedMax)(rng);
}

}  // namespace detail

/** A 422 of the media checks (`checkRequestMedia`, a URL that could not be
 *  fetched) as a ValidationError `detail`, at the generations field it is
 *  about. The checks name the slot of the translated body their message is
 *  about ("image_prompts[1] ...", "references.videos[0] ...", "audios[0]
 *  ..."): an image_prompts entry is `first_frame` at frame_pos 0, else
 *  `last_frame`; a reference is its list and index. A message about no slot is
 *  about the body. */
inline Json::Value mediaErrorDetail(const std::string& message,
                                    const Json::Value& translated) {
  std::string field;
  std::optional<int> index;
  std::string rest = message;
  if (rest.rfind("references.", 0) == 0) rest = rest.substr(11);
  const auto open = rest.find('[');
  const auto close = rest.find(']');
  if (open != std::string::npos && close != std::string::npos && open < close &&
      close - open > 1 && close - open <= 4 &&
      std::all_of(rest.begin() + open + 1, rest.begin() + close,
                  [](unsigned char c) { return std::isdigit(c); })) {
    const std::string slot = rest.substr(0, open);
    const int position = std::stoi(rest.substr(open + 1, close - open - 1));
    if (slot == "image_prompts") {
      const Json::Value& entry = translated["image_prompts"][position];
      field = entry["frame_pos"].asInt() == 0 ? "first_frame" : "last_frame";
    } else if (slot == "images" || slot == "videos" || slot == "audios") {
      field = slot;
      index = position;
    }
  }
  Json::Value errors(Json::arrayValue);
  detail::addError(errors, field, message, "value_error", index);
  return errors;
}

}  // namespace tt::domain::video
