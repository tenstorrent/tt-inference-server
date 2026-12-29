// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <fcntl.h>
#include <json/json.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "domain/video/h3_admission.hpp"
#include "domain/video/video_deployment.hpp"
#include "domain/video_generate_request.hpp"

namespace tt::domain::video {

// Python open_ai_api/video.py and domain/video_i2v_generate_request.py,
// domain/video_ref2va_generate_request.py.
constexpr size_t kMaxImageBytes = 30'000'000;
constexpr size_t kMaxVideoBytes = 50'000'000;
constexpr size_t kMaxAudioBytes = 15'000'000;
constexpr size_t base64Length(size_t bytes) { return 4 * ((bytes + 2) / 3); }
constexpr size_t kMaxBase64ImageLen = base64Length(kMaxImageBytes);
constexpr size_t kMaxBase64VideoLen = base64Length(kMaxVideoBytes);
constexpr size_t kMaxBase64AudioLen = base64Length(kMaxAudioBytes);
/** The request body cap for inline media (URL assets are not in the body). */
constexpr size_t kMaxInlineMediaLen = 64'000'000;
/** `/generations/i2v/upload`: the uploaded file. */
constexpr size_t kMaxUploadBytes = kMaxImageBytes;

// MiniMax-H3 (tt-metal models/tt_dit/pipelines/minimax_h3).
constexpr int kH3KeyframeMinSide = 256;
constexpr int kH3KeyframeMaxSide = 5760;
constexpr int kH3MaxReferenceImages = 9;
constexpr int kH3MaxReferenceVideos = 3;
constexpr int kH3MaxReferenceAudios = 3;
constexpr int kH3MaxReferences = 12;
constexpr double kH3RefClipMinSeconds = 2.0;
constexpr double kH3RefClipMaxSeconds = 15.0;
constexpr double kH3RefCombinedMaxSeconds = 15.0;

/** A request the media rules refuse, with the HTTP status to answer. */
class MediaRequestError : public std::runtime_error {
 public:
  MediaRequestError(int status, const std::string& message)
      : std::runtime_error(message), status_(status) {}
  int status() const { return status_; }

 private:
  int status_;
};

inline bool isMediaUrl(const std::string& value) {
  const std::string head = lowerCase(value.substr(0, 8));
  return head.rfind("http://", 0) == 0 || head.rfind("https://", 0) == 0;
}

/** Standard base64 like the Python path (`ImageManager.base64_to_pil_image`): a
 *  leading `data:...,` prefix is skipped and missing `=` padding is accepted.
 *  Line breaks and spaces are skipped, anything else outside the alphabet is an
 *  error (nullopt), as is padding that does not fit the length. */
inline std::optional<std::vector<uint8_t>> base64Decode(
    const std::string& text) {
  static const std::string alphabet =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::vector<uint8_t> out;
  out.reserve(text.size() / 4 * 3);
  uint32_t buffer = 0;
  int bits = 0;
  size_t padding = 0;
  size_t symbols = 0;
  size_t start = 0;
  if (text.rfind("data:", 0) == 0) {
    const size_t comma = text.find(',');
    if (comma == std::string::npos) return std::nullopt;
    start = comma + 1;
  }
  for (size_t i = start; i < text.size(); ++i) {
    const char c = text[i];
    if (c == '\n' || c == '\r' || c == ' ' || c == '\t') continue;
    if (c == '=') {
      ++padding;
      continue;
    }
    if (padding != 0) return std::nullopt;  // data after the padding
    const size_t pos = alphabet.find(c);
    if (pos == std::string::npos) return std::nullopt;
    buffer = (buffer << 6) | static_cast<uint32_t>(pos);
    bits += 6;
    ++symbols;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((buffer >> bits) & 0xFF));
    }
  }
  // One symbol more than a multiple of 4 cannot be the end of any input;
  // padding, when present, has to complete the last group.
  if (padding > 2 || symbols == 0 || symbols % 4 == 1 ||
      (padding != 0 && (symbols + padding) % 4 != 0)) {
    return std::nullopt;
  }
  return out;
}

inline uint32_t be32(const std::vector<uint8_t>& b, size_t at) {
  return (uint32_t(b[at]) << 24) | (uint32_t(b[at + 1]) << 16) |
         (uint32_t(b[at + 2]) << 8) | uint32_t(b[at + 3]);
}
inline uint32_t le16(const std::vector<uint8_t>& b, size_t at) {
  return uint32_t(b[at]) | (uint32_t(b[at + 1]) << 8);
}
inline uint32_t le24(const std::vector<uint8_t>& b, size_t at) {
  return uint32_t(b[at]) | (uint32_t(b[at + 1]) << 8) |
         (uint32_t(b[at + 2]) << 16);
}
inline uint32_t le32(const std::vector<uint8_t>& b, size_t at) {
  return le24(b, at) | (uint32_t(b[at + 3]) << 24);
}

/** (width, height) of a PNG, JPEG, WebP, GIF or BMP, read from its header the
 *  way PIL's `Image.open(...).size` does (no pixel decoding). nullopt when the
 *  bytes are none of these or are truncated. */
inline std::optional<std::pair<int, int>> imageSize(
    const std::vector<uint8_t>& b) {
  auto has = [&](size_t n) { return b.size() >= n; };
  auto tag = [&](size_t at, const char* t) {
    for (size_t i = 0; t[i] != '\0'; ++i) {
      if (b[at + i] != static_cast<uint8_t>(t[i])) return false;
    }
    return true;
  };
  if (has(24) && b[0] == 0x89 && tag(1, "PNG") && tag(12, "IHDR")) {
    return std::make_pair(int(be32(b, 16)), int(be32(b, 20)));
  }
  if (has(4) && b[0] == 0xFF && b[1] == 0xD8) {
    size_t at = 2;
    while (at + 9 < b.size()) {
      if (b[at] != 0xFF) {
        ++at;
        continue;
      }
      const uint8_t marker = b[at + 1];
      if (marker == 0xFF) {
        ++at;
        continue;
      }
      const bool sof = marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 &&
                       marker != 0xC8 && marker != 0xCC;
      if (sof) {
        const int height = int((b[at + 5] << 8) | b[at + 6]);
        const int width = int((b[at + 7] << 8) | b[at + 8]);
        return std::make_pair(width, height);
      }
      if (marker == 0xD8 || (marker >= 0xD0 && marker <= 0xD7) ||
          marker == 0x01) {
        at += 2;
        continue;
      }
      at += 2 + size_t((b[at + 2] << 8) | b[at + 3]);
    }
    return std::nullopt;
  }
  if (has(30) && tag(0, "RIFF") && tag(8, "WEBP")) {
    if (tag(12, "VP8X")) {
      return std::make_pair(int(le24(b, 24)) + 1, int(le24(b, 27)) + 1);
    }
    if (tag(12, "VP8L") && b[20] == 0x2F) {
      const int width = 1 + int(b[21] | ((b[22] & 0x3F) << 8));
      const int height =
          1 + int((b[22] >> 6) | (b[23] << 2) | ((b[24] & 0x0F) << 10));
      return std::make_pair(width, height);
    }
    if (tag(12, "VP8 ")) {
      return std::make_pair(int(le16(b, 26) & 0x3FFF),
                            int(le16(b, 28) & 0x3FFF));
    }
    return std::nullopt;
  }
  if (has(10) && (tag(0, "GIF87a") || tag(0, "GIF89a"))) {
    return std::make_pair(int(le16(b, 6)), int(le16(b, 8)));
  }
  if (has(26) && b[0] == 'B' && b[1] == 'M') {
    // A negative height is a top-down bitmap. INT32_MIN has no absolute value
    // in 32 bits (and no real image has it), so it is refused.
    const auto height = static_cast<int32_t>(le32(b, 22));
    if (height == std::numeric_limits<int32_t>::min()) return std::nullopt;
    return std::make_pair(int(le32(b, 18)), std::abs(height));
  }
  return std::nullopt;
}

/** What ffprobe says about a reference clip (python `ReferenceMediaProbe`). */
struct ClipProbe {
  double durationSeconds = 0;
  std::optional<std::pair<int, int>> size;
  std::optional<double> fps;
  std::optional<int> audioChannels;
};

/** The probe's JSON (`ffprobe -print_format json -show_format -show_streams`)
 *  as a ClipProbe. Throws std::invalid_argument when there is no duration. */
inline ClipProbe clipProbeFromJson(const Json::Value& root) {
  ClipProbe probe;
  const Json::Value& format = root["format"];
  double duration = 0;
  if (format.isObject() && format.isMember("duration")) {
    try {
      duration = std::stod(format["duration"].asString());
    } catch (const std::exception&) {
      duration = 0;
    }
  }
  if (!(duration > 0)) {
    throw std::invalid_argument("media container reports no duration");
  }
  probe.durationSeconds = duration;
  for (const auto& stream : root["streams"]) {
    const std::string type = stream.get("codec_type", "").asString();
    if (type == "video" && !probe.size) {
      probe.size = std::make_pair(stream.get("width", 0).asInt(),
                                  stream.get("height", 0).asInt());
      const std::string rate = stream.get("avg_frame_rate", "").asString();
      const auto slash = rate.find('/');
      if (slash != std::string::npos) {
        const double num = std::atof(rate.substr(0, slash).c_str());
        const double den = std::atof(rate.substr(slash + 1).c_str());
        if (den > 0 && num > 0) probe.fps = num / den;
      }
    } else if (type == "audio" && !probe.audioChannels) {
      probe.audioChannels = stream.get("channels", 0).asInt();
    }
  }
  return probe;
}

/** Runs ffprobe on the bytes (through a temporary file) and returns its
 *  stdout, or nullopt when it cannot be started, fails or takes over 30 s. */
inline std::optional<std::string> runFfprobe(
    const std::vector<uint8_t>& bytes) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path file =
      fs::temp_directory_path(ec) /
      ("tt-video-probe-" + std::to_string(::getpid()) + "-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  {
    std::ofstream out(file, std::ios::binary);
    if (!out) return std::nullopt;
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    if (!out) {
      fs::remove(file, ec);
      return std::nullopt;
    }
  }
  struct Cleanup {
    fs::path path;
    ~Cleanup() {
      std::error_code e;
      fs::remove(path, e);
    }
  } cleanup{file};

  // O_CLOEXEC: a child spawned by a concurrent probe must not inherit the
  // write end, or this reader would not see EOF until that child exits. The
  // dup2 onto stdout below clears the flag on the copy ffprobe keeps.
  int fds[2];
  if (::pipe2(fds, O_CLOEXEC) != 0) return std::nullopt;
  posix_spawn_file_actions_t actions;
  ::posix_spawn_file_actions_init(&actions);
  ::posix_spawn_file_actions_adddup2(&actions, fds[1], STDOUT_FILENO);
  ::posix_spawn_file_actions_addclose(&actions, fds[0]);
  ::posix_spawn_file_actions_addclose(&actions, fds[1]);
  ::posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null",
                                     O_RDONLY, 0);
  ::posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null",
                                     O_WRONLY, 0);
  const std::string path = file.string();
  std::vector<char*> argv = {
      const_cast<char*>("ffprobe"), const_cast<char*>("-v"),
      const_cast<char*>("error"),
      // The bytes are user-supplied and ffprobe sniffs
      // the container: a playlist inside must not make
      // it open http:, tcp: or other protocols.
      const_cast<char*>("-protocol_whitelist"), const_cast<char*>("file"),
      const_cast<char*>("-print_format"), const_cast<char*>("json"),
      const_cast<char*>("-show_format"), const_cast<char*>("-show_streams"),
      const_cast<char*>(path.c_str()), nullptr};
  pid_t pid = 0;
  const int rc =
      ::posix_spawnp(&pid, "ffprobe", &actions, nullptr, argv.data(), environ);
  ::posix_spawn_file_actions_destroy(&actions);
  ::close(fds[1]);
  if (rc != 0) {
    ::close(fds[0]);
    return std::nullopt;
  }
  std::string output;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  ::fcntl(fds[0], F_SETFL, ::fcntl(fds[0], F_GETFL) | O_NONBLOCK);
  bool timedOut = false;
  for (;;) {
    char buf[4096];
    const ssize_t n = ::read(fds[0], buf, sizeof(buf));
    if (n > 0) {
      output.append(buf, static_cast<size_t>(n));
      continue;
    }
    if (n == 0) break;
    if (std::chrono::steady_clock::now() > deadline) {
      timedOut = true;
      break;
    }
    ::usleep(2000);
  }
  ::close(fds[0]);
  if (timedOut) ::kill(pid, SIGKILL);
  int status = 0;
  ::waitpid(pid, &status, 0);
  if (timedOut || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    return std::nullopt;
  }
  return output;
}

/** Probes an encoded audio or video clip. Throws std::invalid_argument with
 *  Python's wording when it cannot be read. */
inline ClipProbe probeClip(const std::vector<uint8_t>& bytes) {
  const auto output = runFfprobe(bytes);
  if (!output) throw std::invalid_argument("media could not be probed");
  Json::Value root;
  Json::CharReaderBuilder builder;
  std::string errors;
  std::istringstream in(*output);
  if (!Json::parseFromStream(builder, in, &root, &errors)) {
    throw std::invalid_argument("media could not be probed");
  }
  return clipProbeFromJson(root);
}

/** 2 to 15 s per clip and at most 15 s together, for videos and for audios
 *  (python `check_reference_clip_durations`). */
inline void checkReferenceClipDurations(
    const std::vector<double>& videoSeconds,
    const std::vector<double>& audioSeconds) {
  auto check = [](const char* kind, const std::vector<double>& seconds) {
    double combined = 0;
    for (size_t i = 0; i < seconds.size(); ++i) {
      if (seconds[i] < kH3RefClipMinSeconds ||
          seconds[i] > kH3RefClipMaxSeconds) {
        std::ostringstream message;
        message << kind << "[" << i << "] is " << seconds[i] << " s; each "
                << kind << " clip must be " << kH3RefClipMinSeconds << "\u2013"
                << kH3RefClipMaxSeconds << " s";
        throw std::invalid_argument(message.str());
      }
      combined += seconds[i];
    }
    if (combined > kH3RefCombinedMaxSeconds) {
      std::ostringstream message;
      message << "combined " << kind << " duration is " << combined
              << " s; must be \u2264 " << kH3RefCombinedMaxSeconds << " s";
      throw std::invalid_argument(message.str());
    }
  };
  if (audioSeconds.size() > kH3MaxReferenceAudios) {
    throw std::invalid_argument(
        "H3 accepts at most " + std::to_string(kH3MaxReferenceAudios) +
        " audio references, got " + std::to_string(audioSeconds.size()));
  }
  check("videos", videoSeconds);
  check("audios", audioSeconds);
}

/** The per-request reference limits (python `check_reference_kinds`). */
inline void checkReferenceCounts(size_t images, size_t videos, size_t audios) {
  const size_t total = images + videos + audios;
  if (total == 0) {
    throw std::invalid_argument(
        "ref2va needs at least one reference; use a t2va call for text-only "
        "requests");
  }
  auto limit = [](const char* kind, size_t count, int max) {
    if (count > static_cast<size_t>(max)) {
      throw std::invalid_argument("H3 accepts at most " + std::to_string(max) +
                                  " " + kind + " references, got " +
                                  std::to_string(count));
    }
  };
  limit("image", images, kH3MaxReferenceImages);
  limit("video", videos, kH3MaxReferenceVideos);
  limit("audio", audios, kH3MaxReferenceAudios);
  if (total > static_cast<size_t>(kH3MaxReferences)) {
    throw std::invalid_argument(
        "H3 accepts at most " + std::to_string(kH3MaxReferences) +
        " references in total, got " + std::to_string(total));
  }
  if (images == 0 && videos == 0) {
    throw std::invalid_argument(
        "an audio reference must be paired with at least one image or video "
        "reference");
  }
}

namespace detail {

// A soundtrack counts against the audio limits, but its video is still
// just one input for the total reference limit.
struct ReferenceDurations {
  std::vector<double> videos;
  std::vector<double> audios;

  void add(ClipProbe& probe, bool isVideo, bool useAudio) {
    if (isVideo) {
      videos.push_back(probe.durationSeconds);
      if (!useAudio) probe.audioChannels.reset();
    }
    if (!isVideo || probe.audioChannels) {
      audios.push_back(probe.durationSeconds);
    }
  }
};

inline std::vector<uint8_t> decodeImage(const std::string& b64,
                                        const std::string& name,
                                        std::pair<int, int>* size) {
  const auto bytes = base64Decode(b64);
  const auto dims = bytes ? imageSize(*bytes) : std::nullopt;
  if (!dims || dims->first <= 0 || dims->second <= 0) {
    throw MediaRequestError(
        422, name +
                 " is not a decodable image (supported formats: PNG, JPEG, "
                 "WebP, etc.)");
  }
  *size = *dims;
  return *bytes;
}

inline void checkCap(const std::string& name, const std::string& b64,
                     size_t cap) {
  if (b64.size() > cap) {
    throw MediaRequestError(
        422, name + " base64 length " + std::to_string(b64.size()) +
                 " exceeds the " + std::to_string(cap) + "-char cap");
  }
}

}  // namespace detail

/** Python's submit-time media rules for a parsed request: sizes, counts,
 *  decoding and probing, so an unreadable asset is a 4xx now and not a failed
 *  job later. Throws MediaRequestError (status and message to answer).
 *  Returns the decoded size of each image_prompts entry, in order.
 *
 *  On a MiniMax-H3 deployment the request is then admitted against the
 *  model's served envelope (aspect ratio, duration, canvas, keyframe and
 *  reference shapes), like Python's `admit_request`, so a request the model
 *  is not warmed for is a 422 now and not a failed job later. */
inline std::vector<std::pair<int, int>> checkRequestMedia(
    const VideoGenerateRequest& request, VideoDeployment deployment,
    std::optional<size_t> inlineMediaChars = std::nullopt) {
  const Json::Value* prompts =
      request.imagePrompts ? &*request.imagePrompts : nullptr;
  const Json::Value* refs = request.references ? &*request.references : nullptr;

  // Total of the inline payloads (413), before anything is decoded.
  size_t total = 0;
  if (prompts != nullptr) {
    for (const auto& entry : *prompts)
      total += entry["image"].asString().size();
  }
  if (refs != nullptr) {
    for (const char* kind : {"images", "videos", "audios"}) {
      for (const auto& source : (*refs)[kind]) {
        total += source["b64"].asString().size();
      }
    }
  }
  // Media fetched from a URL is not in the request body, so it does not count:
  // the caller that downloaded some passes the total of what was inline.
  if (inlineMediaChars) total = *inlineMediaChars;
  if (total > kMaxInlineMediaLen) {
    throw MediaRequestError(413, "Inline media totals " +
                                     std::to_string(total) +
                                     " base64 chars, over the " +
                                     std::to_string(kMaxInlineMediaLen) +
                                     "-char cap; send large assets by URL");
  }

  if (deployment == VideoDeployment::Fl2va && prompts != nullptr) {
    if (prompts->size() > 2) {
      throw MediaRequestError(
          422,
          "MiniMax-H3 FL2VA accepts at most two image_prompts (frame_pos 0 = "
          "first keyframe, -1 = last keyframe)");
    }
    for (const auto& entry : *prompts) {
      const int framePos = entry["frame_pos"].asInt();
      if (framePos != 0 && framePos != -1) {
        throw MediaRequestError(
            422,
            "MiniMax-H3 FL2VA image_prompts[].frame_pos must be 0 "
            "(first) or -1 (last); got [" +
                std::to_string(framePos) + "]");
      }
    }
  }

  std::pair<int, int> size{0, 0};
  // What the admission needs: the decoded keyframes and, for Ref2VA, what each
  // reference turned out to be.
  std::vector<std::pair<std::string, std::pair<int, int>>> keyframes;
  std::optional<std::vector<h3::ReferenceInfo>> referenceInfos;
  if (prompts != nullptr) {
    int index = 0;
    for (const auto& entry : *prompts) {
      const std::string name = "image_prompts[" + std::to_string(index) + "]";
      detail::checkCap(name + ".image", entry["image"].asString(),
                       kMaxBase64ImageLen);
      detail::decodeImage(entry["image"].asString(), name, &size);
      if (isMiniMaxH3(deployment) &&
          (std::min(size.first, size.second) < kH3KeyframeMinSide ||
           std::max(size.first, size.second) > kH3KeyframeMaxSide)) {
        throw MediaRequestError(
            422, name + " is " + std::to_string(size.first) + "x" +
                     std::to_string(size.second) + "; each side must be from " +
                     std::to_string(kH3KeyframeMinSide) + " to " +
                     std::to_string(kH3KeyframeMaxSide) + " pixels");
      }
      keyframes.emplace_back(name, size);
      ++index;
    }
  }

  if (refs != nullptr) {
    try {
      checkReferenceCounts((*refs)["images"].size(), (*refs)["videos"].size(),
                           (*refs)["audios"].size());
    } catch (const std::invalid_argument& e) {
      throw MediaRequestError(422, e.what());
    }
    struct Group {
      const char* key;
      size_t cap;
    };
    detail::ReferenceDurations durations;
    referenceInfos.emplace();
    for (const Group& group : {Group{"images", kMaxBase64ImageLen},
                               Group{"videos", kMaxBase64VideoLen},
                               Group{"audios", kMaxBase64AudioLen}}) {
      int index = 0;
      for (const auto& source : (*refs)[group.key]) {
        const std::string name = std::string("references.") + group.key + "[" +
                                 std::to_string(index) + "]";
        const std::string b64 = source["b64"].asString();
        detail::checkCap(name, b64, group.cap);
        if (std::string(group.key) == "images") {
          detail::decodeImage(b64, name, &size);
          referenceInfos->push_back(
              {name, "image", size, std::nullopt, std::nullopt});
        } else {
          const auto bytes = base64Decode(b64);
          if (!bytes) {
            throw MediaRequestError(422, name +
                                             " could not be read (media could "
                                             "not be probed)");
          }
          try {
            ClipProbe probe = probeClip(*bytes);
            const bool isVideo = std::string(group.key) == "videos";
            const bool useAudio = source.get("use_audio", true).asBool();
            durations.add(probe, isVideo, useAudio);
            // Python gives an audio reference no size and no frame rate.
            referenceInfos->push_back({name, isVideo ? "video" : "audio",
                                       isVideo ? probe.size : std::nullopt,
                                       isVideo ? probe.fps : std::nullopt,
                                       probe.audioChannels});
          } catch (const std::invalid_argument& e) {
            throw MediaRequestError(
                422, name + " could not be read (" + e.what() + ")");
          }
        }
        ++index;
      }
    }
    try {
      checkReferenceClipDurations(durations.videos, durations.audios);
    } catch (const std::invalid_argument& e) {
      throw MediaRequestError(422, e.what());
    }
  }

  if (isMiniMaxH3(deployment)) {
    try {
      h3::admitRequest(request.aspectRatio, request.duration, request.height,
                       request.width, keyframes, referenceInfos);
    } catch (const std::invalid_argument& e) {
      throw MediaRequestError(422, e.what());
    }
  }
  std::vector<std::pair<int, int>> sizes;
  for (const auto& keyframe : keyframes) sizes.push_back(keyframe.second);
  return sizes;
}

}  // namespace tt::domain::video
