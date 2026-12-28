// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <optional>
#include <string>

namespace tt::domain::video {

/** Which kind of video request the served model takes. Same split as Python
 *  `I2V_MODEL_RUNNERS`, `REF2VA_MODEL_RUNNERS` and the MiniMax-H3 checks in
 *  open_ai_api/video.py. */
enum class VideoDeployment {
  Text,       // text-to-video (Wan2.2 T2V, Mochi, LTX, ...)
  ImageOnly,  // Wan2.2 I2V and its fine-tunes: image_prompts are required
  Fl2va,      // MiniMax-H3 first/last frame: image_prompts optional (0 and -1)
  Ref2va,     // MiniMax-H3 references
  H3Text,     // MiniMax-H3 t2va: ignores image_prompts
};

inline std::string lowerCase(std::string value) {
  std::transform(
      value.begin(), value.end(), value.begin(),
      [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

inline VideoDeployment classifyVideoRunner(const std::string& runnerName) {
  const std::string name = lowerCase(runnerName);
  if (name == "tt-wan2.2-i2v" || name == "tt-wan2.2-i2v-prodia" ||
      name == "tt-wan2.2-i2v-anisora" || name == "tt-wan2.2-i2v-distill" ||
      name == "tt-wan2.2-i2v-lora" || name == "tt-wan2.2-i2v-lightning") {
    return VideoDeployment::ImageOnly;
  }
  if (name == "tt-minimax-h3-ref2va" ||
      name == "tt-minimax-h3-ref2va-lightx2v" ||
      name == "tt-minimax-h3-ref2va-hyperflow" ||
      name == "tt-minimax-h3-ref2va-fasth3-omni") {
    return VideoDeployment::Ref2va;
  }
  if (name == "tt-minimax-h3-fl2va" || name == "tt-minimax-h3-fl2va-lightx2v" ||
      name == "tt-minimax-h3-fl2va-hyperflow") {
    return VideoDeployment::Fl2va;
  }
  if (name == "tt-minimax-h3-t2va" || name == "tt-minimax-h3-t2va-fasth3") {
    return VideoDeployment::H3Text;
  }
  return VideoDeployment::Text;
}

/** The served runner: `MODEL_RUNNER`, the same variable the Python server
 *  reads. Also set for the mock runner, so the rules can be tested without a
 *  device. */
inline VideoDeployment servedVideoDeployment() {
  const char* runner = std::getenv("MODEL_RUNNER");
  return classifyVideoRunner(runner != nullptr ? runner : "");
}

/** Whether the deployment serves the generations API (`/v1/generations/...`
 *  and `/v1/jobs`), the only API whose jobs carry an output URL. */
inline bool servesGenerationsApi(VideoDeployment d) {
  return d == VideoDeployment::ImageOnly || d == VideoDeployment::Ref2va ||
         d == VideoDeployment::Fl2va || d == VideoDeployment::H3Text;
}

inline bool isMiniMaxH3(VideoDeployment d) {
  return d == VideoDeployment::Fl2va || d == VideoDeployment::Ref2va ||
         d == VideoDeployment::H3Text;
}

/** Which route a request came in on. */
enum class VideoRoute { Text, I2V, Ref2va };

/** nullopt = the route fits the deployment; else the 422 message. The texts
 *  are Python's (open_ai_api/video.py `reject_*` dependencies). */
inline std::optional<std::string> routeRefusal(VideoRoute route,
                                               VideoDeployment d) {
  switch (route) {
    case VideoRoute::Text:
      if (d == VideoDeployment::Ref2va) {
        return "This deployment requires multimodal references. Use POST "
               "/generations/ref2va with a references object.";
      }
      if (d == VideoDeployment::ImageOnly) {
        return "This deployment requires image conditioning. Use POST "
               "/generations/i2v with at least one image_prompts entry, or "
               "POST /generations/i2v/upload to send the image as a file.";
      }
      return std::nullopt;
    case VideoRoute::I2V:
      if (d == VideoDeployment::Ref2va) {
        return "This deployment is MiniMax-H3 Ref2VA. Use POST "
               "/generations/ref2va with a references object (images, videos, "
               "audios).";
      }
      if (d == VideoDeployment::H3Text) {
        return "This deployment is MiniMax-H3 T2VA and ignores image_prompts. "
               "Use POST /generations, or deploy "
               "MODEL_RUNNER=tt-minimax-h3-fl2va for first/last-frame "
               "conditioning.";
      }
      return std::nullopt;
    case VideoRoute::Ref2va:
      if (d == VideoDeployment::Ref2va) return std::nullopt;
      return "This deployment does not serve Ref2VA. Set "
             "MODEL_RUNNER=tt-minimax-h3-ref2va, or use POST /generations "
             "(t2va) / /generations/i2v (fl2va).";
  }
  return std::nullopt;
}

}  // namespace tt::domain::video
