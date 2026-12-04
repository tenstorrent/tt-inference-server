// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <cmath>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tt::domain::video::h3 {

// MiniMax-H3's served envelope: what the model is warmed for. The owner is the
// model's policy module in tt-metal (models/tt_dit/pipelines/minimax_h3/
// policy.py and packing.py); the Python server's submit check
// (`admit_request`) uses it, and so do the C++ model and the C++ submit check,
// from this one header, so the two cannot drift apart.
constexpr int kAspectRatios[][2] = {{21, 9}, {16, 9}, {4, 3},
                                    {1, 1},  {3, 4},  {9, 16}};
constexpr int kMinDurationS = 4;
constexpr int kMaxDurationS = 15;
constexpr int kCanvasMultiple = 32;
constexpr long kMaxPixels = 768L * 1344L;
constexpr double kMinAspect = 0.25;  // 1:4
constexpr double kMaxAspect = 4.0;   // 4:1
constexpr int kMaxAudioChannels = 2;
constexpr int kMaxReferenceImages = 9;
constexpr int kMaxReferenceVideos = 3;
constexpr int kMaxReferenceAudios = 3;
constexpr int kMaxReferences = 12;

inline std::string supportedRatios() {
  std::string s;
  for (const auto& r : kAspectRatios) {
    s += (s.empty() ? "" : ", ") + std::to_string(r[0]) + ":" +
         std::to_string(r[1]);
  }
  return s;
}

namespace detail {

inline std::string stripSpaces(const std::string& s) {
  const auto a = s.find_first_not_of(" \t\r\n\f\v");
  if (a == std::string::npos) return {};
  const auto b = s.find_last_not_of(" \t\r\n\f\v");
  return s.substr(a, b - a + 1);
}

inline bool allDigits(const std::string& s) {
  return !s.empty() && s.find_first_not_of("0123456789") == std::string::npos;
}

/** The digits without leading zeros, as Python's `int()` would print them. */
inline std::string normalizedNumber(const std::string& digits) {
  const auto first = digits.find_first_not_of('0');
  return first == std::string::npos ? "0" : digits.substr(first);
}

}  // namespace detail

/** `"16:9"` (also `"16x9"`, `"16/9"`) -> `{16, 9}`, restricted to the served
 *  set (rejects instead of rounding). Python `minimax_h3_parse_aspect_ratio`;
 *  the same messages. Throws std::invalid_argument. */
inline std::pair<int, int> parseAspectRatio(const std::string& value) {
  std::string text = detail::stripSpaces(value);
  for (char& c : text) {
    if (c == 'x' || c == '/') c = ':';
  }
  const auto colon = text.find(':');
  std::string left, right;
  bool ok = colon != std::string::npos &&
            text.find(':', colon + 1) == std::string::npos;
  if (ok) {
    left = detail::stripSpaces(text.substr(0, colon));
    right = detail::stripSpaces(text.substr(colon + 1));
    ok = detail::allDigits(left) && detail::allDigits(right);
  }
  if (!ok) {
    throw std::invalid_argument("aspect_ratio must look like 'W:H' (got '" +
                                value + "'); supported: " + supportedRatios());
  }
  // Compared as numbers without leading zeros, so a very long number is
  // "not served" (as in Python) and not an overflow.
  const std::string w = detail::normalizedNumber(left);
  const std::string h = detail::normalizedNumber(right);
  for (const auto& r : kAspectRatios) {
    if (std::to_string(r[0]) == w && std::to_string(r[1]) == h) {
      return {r[0], r[1]};
    }
  }
  throw std::invalid_argument(
      "aspect_ratio " + w + ":" + h +
      " is not served; supported: " + supportedRatios());
}

/** `seconds` must be one of the served whole-second durations. Python
 *  `validate_duration`. Throws std::invalid_argument. */
inline void validateDuration(double seconds) {
  const bool whole = std::isfinite(seconds) && seconds == std::trunc(seconds);
  if (!whole || seconds < kMinDurationS || seconds > kMaxDurationS) {
    char shown[48];
    std::snprintf(shown, sizeof(shown), "%g", seconds);
    throw std::invalid_argument(
        "duration must be a whole number of seconds from " +
        std::to_string(kMinDurationS) + " to " + std::to_string(kMaxDurationS) +
        "; got " + shown);
  }
}

/** An explicit `height` x `width`: Python `_validate_explicit_canvas`. */
inline void validateExplicitCanvas(int height, int width) {
  const std::string canvas =
      "canvas " + std::to_string(height) + "x" + std::to_string(width);
  // Before the ratio below: 0 / 0 is NaN, which no comparison rejects.
  if (height <= 0 || width <= 0) {
    throw std::invalid_argument(canvas + " must have positive sides");
  }
  if (height % kCanvasMultiple != 0 || width % kCanvasMultiple != 0) {
    throw std::invalid_argument(canvas + " must be a multiple of " +
                                std::to_string(kCanvasMultiple) +
                                " on both axes");
  }
  if (static_cast<long>(height) * width > kMaxPixels) {
    throw std::invalid_argument(canvas + " exceeds the " +
                                std::to_string(kMaxPixels) + "-pixel area cap");
  }
  const double aspect = static_cast<double>(width) / height;
  if (aspect < kMinAspect || aspect > kMaxAspect) {
    throw std::invalid_argument(canvas +
                                " is outside the 1:4 to 4:1 aspect ratio "
                                "range");
  }
}

/** A keyframe (`image_prompts` entry): Python
 * `_validate_keyframe_aspect_ratio`. */
inline void validateKeyframeAspectRatio(const std::string& name, int width,
                                        int height) {
  const double aspect = static_cast<double>(width) / height;
  if (aspect < kMinAspect || aspect > kMaxAspect) {
    throw std::invalid_argument(name + " is " + std::to_string(width) + "x" +
                                std::to_string(height) +
                                "; its aspect ratio must be from 1:4 to 4:1");
  }
}

/** A reference image or video: Python `check_reference_aspect_ratio`. */
inline void checkReferenceAspectRatio(const std::string& name, int width,
                                      int height) {
  if (width > 4 * height || height > 4 * width) {
    throw std::invalid_argument(name + " must be within 1:4 and 4:1, got " +
                                std::to_string(width) + "x" +
                                std::to_string(height));
  }
}

/** The per-request reference limits, from the kinds ("image", "video",
 *  "audio") of the references in the request: Python `check_reference_kinds`.
 *  Audio alone leaves the picture nothing to condition on.
 *  Throws std::invalid_argument. */
inline void checkReferenceKinds(const std::vector<std::string>& kinds) {
  if (kinds.empty()) {
    throw std::invalid_argument(
        "ref2va needs at least one reference; use a t2va call for text-only "
        "requests");
  }
  const struct {
    const char* kind;
    int limit;
  } limits[] = {{"image", kMaxReferenceImages},
                {"video", kMaxReferenceVideos},
                {"audio", kMaxReferenceAudios}};
  for (const auto& [kind, limit] : limits) {
    int count = 0;
    for (const std::string& k : kinds) count += (k == kind);
    if (count > limit) {
      throw std::invalid_argument("H3 accepts at most " +
                                  std::to_string(limit) + " " + kind +
                                  " references, got " + std::to_string(count));
    }
  }
  if (kinds.size() > static_cast<size_t>(kMaxReferences)) {
    throw std::invalid_argument(
        "H3 accepts at most " + std::to_string(kMaxReferences) +
        " references in total, got " + std::to_string(kinds.size()));
  }
  bool onlyAudio = true;
  for (const std::string& k : kinds) onlyAudio = onlyAudio && k == "audio";
  if (onlyAudio) {
    throw std::invalid_argument(
        "an audio reference must be paired with at least one image or video "
        "reference");
  }
}

/** What the submit check knows about one Ref2VA reference after decoding or
 *  probing it (Python `MiniMaxH3ReferenceInfo`). `size` is width x height. */
struct ReferenceInfo {
  std::string name;
  std::string kind;  // "image", "video" or "audio"
  std::optional<std::pair<int, int>> size;
  std::optional<double> fps;
  std::optional<int> audioChannels;
};

/** Python `admit_request`: rejects a request the model is not warmed for, from
 *  metadata alone, before it is queued. The reference limits
 *  (`checkReferenceKinds`) come first.
 *  `references` is nullopt for a request without references.
 *  Throws std::invalid_argument. */
inline void admitRequest(
    const std::optional<std::string>& aspectRatio,
    const std::optional<double>& durationSeconds,
    const std::optional<int>& height, const std::optional<int>& width,
    const std::vector<std::pair<std::string, std::pair<int, int>>>& keyframes,
    const std::optional<std::vector<ReferenceInfo>>& references) {
  if (aspectRatio) parseAspectRatio(*aspectRatio);
  if (durationSeconds) validateDuration(*durationSeconds);
  if (height.has_value() != width.has_value()) {
    throw std::invalid_argument("pass both height and width, or neither");
  }
  if (height) validateExplicitCanvas(*height, *width);
  for (const auto& [name, size] : keyframes) {
    validateKeyframeAspectRatio(name, size.first, size.second);
  }
  if (!references) return;
  std::vector<std::string> kinds;
  for (const ReferenceInfo& reference : *references) {
    kinds.push_back(reference.kind);
  }
  checkReferenceKinds(kinds);
  if (!keyframes.empty()) {
    throw std::invalid_argument(
        "references (ref2va) and keyframes (fl2va) are different tasks");
  }
  for (const ReferenceInfo& reference : *references) {
    if (reference.size) {
      checkReferenceAspectRatio(reference.name, reference.size->first,
                                reference.size->second);
    }
    if (reference.kind == "video" && !(reference.fps && *reference.fps > 0)) {
      throw std::invalid_argument(reference.name + " reports no frame rate");
    }
    if (reference.kind == "audio" && !reference.audioChannels) {
      throw std::invalid_argument(reference.name + " has no audio stream");
    }
    if (reference.audioChannels && *reference.audioChannels != 1 &&
        *reference.audioChannels != kMaxAudioChannels) {
      throw std::invalid_argument(reference.name + " has " +
                                  std::to_string(*reference.audioChannels) +
                                  " audio channels; must be mono or stereo");
    }
  }
}

}  // namespace tt::domain::video::h3
