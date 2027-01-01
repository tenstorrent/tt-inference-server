// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include <cctype>
#include <cmath>
#include <filesystem>
#include <set>

#include "domain/video/h3_admission.hpp"
#include "runtime/dit/dit_env.hpp"
#include "runtime/dit/dit_models.hpp"

namespace tt::dit {

namespace {

// The served envelope (aspect ratios, durations) is in
// domain/video/h3_admission.hpp, shared with the submit-time check of the
// server; the model's own policy module in tt-metal owns it
// (models/tt_dit/pipelines/minimax_h3/policy.py).
constexpr int DEFAULT_DURATION_S = 5;
constexpr int FPS = 24;
constexpr int FRAMES_PER_CHUNK = 17;
constexpr int LATENTS_PER_CHUNK = 5;

constexpr long TRACE_REGION_BYTES = 1'175'000'000;
constexpr int L1_SMALL_BYTES_BH = 65536;
constexpr int L1_SMALL_BYTES_WH = 32768;
constexpr int MAX_PAYLOAD_BYTES_BH = 8192;
constexpr int MAX_PAYLOAD_BYTES_WH = 4096;

/** "16:9" (or "16x9", "16/9") -> {16, 9}, restricted to the served set. */
std::pair<int, int> parseAspectRatio(const std::string& value) {
  try {
    return tt::domain::video::h3::parseAspectRatio(value);
  } catch (const std::invalid_argument& e) {
    throw RequestError(e.what());
  }
}

/** Frames for `seconds` at 24 fps, snapped up to the next 17n + 5 the video
 *  VAE can encode. */
int numFramesFor(int seconds) {
  int frames = seconds * FPS;
  while (frames % FRAMES_PER_CHUNK != LATENTS_PER_CHUNK) ++frames;
  return frames;
}

/** A base64 string as the adapter's decode_base64 will decode it: an optional
 *  `data:...,` prefix, the standard alphabet, padding only at the end (and
 *  optional: JSON transport may have stripped it), line breaks ignored. */
bool looksLikeBase64(const std::string& value) {
  std::string text = value;
  if (text.compare(0, 5, "data:") == 0) {
    const auto comma = text.find(',');
    if (comma == std::string::npos) return false;
    text.erase(0, comma + 1);
  }
  size_t size = 0, padding = 0;
  for (char c : text) {
    if (c == '\n' || c == '\r') continue;
    if (c == '=') {
      ++padding;
    } else if (padding > 0 || !(std::isalnum(static_cast<unsigned char>(c)) ||
                                c == '+' || c == '/')) {
      return false;
    }
    ++size;
  }
  if (size == 0 || padding > 2) return false;
  // Padded: whole quads. Unpadded: one char left over can not encode a byte.
  return padding > 0 ? size % 4 == 0 : size % 4 != 1;
}

/** One references.<kind>[index] entry: an object with a base64 string `b64`.
 *  Everything else is the client's mistake and reaches it as a RequestError,
 *  not as a JSON exception from deep inside the call. */
void requireBase64Source(const Json::Value& source, int index,
                         const char* kind) {
  const std::string where =
      std::string("references.") + kind + "[" + std::to_string(index) + "]";
  if (!source.isObject()) throw RequestError(where + " must be an object");
  const Json::Value& b64 = source["b64"];
  if (b64.isNull() || (b64.isString() && b64.asString().empty())) {
    throw RequestError(where +
                       " needs b64 (URLs are not supported by this server)");
  }
  if (!b64.isString() || !looksLikeBase64(b64.asString())) {
    throw RequestError(where + ".b64 must be a base64 string");
  }
}

/** An explicit canvas (both sides or neither) and the duration: the checks
 *  every MiniMax task shares, as the server's submit check makes them. */
void requireServedCanvas(const DiTRequest& r) {
  try {
    if (r.height.has_value() != r.width.has_value()) {
      throw std::invalid_argument("pass both height and width, or neither");
    }
    if (r.height)
      tt::domain::video::h3::validateExplicitCanvas(*r.height, *r.width);
  } catch (const std::invalid_argument& e) {
    throw RequestError(e.what());
  }
}

}  // namespace

MiniMaxModel::MiniMaxModel(RunnerConfig config, ModelSpec spec)
    : DiTModel(std::move(config), std::move(spec)) {}

DeviceParams MiniMaxModel::deviceParams(const HostEnv& host) const {
  // Derived from the pipeline's per-mesh preset so the two cannot disagree: a
  // Ring topology gets the ring fabric, and trace_denoise (preset, or
  // MINIMAX_H3_TRACE_DENOISE) reserves the trace region.
  const MiniMaxPreset preset =
      host.minimaxPreset ? host.minimaxPreset(mesh()) : MiniMaxPreset{};
  DeviceParams p;
  p.ring = preset.ring;
  p.routerPayloadBytes =
      host.blackhole ? MAX_PAYLOAD_BYTES_BH : MAX_PAYLOAD_BYTES_WH;
  p.l1SmallBytes = l1SmallBytes().value_or(host.blackhole ? L1_SMALL_BYTES_BH
                                                          : L1_SMALL_BYTES_WH);
  const auto envTrace = envBoolOrNull("MINIMAX_H3_TRACE_DENOISE");
  if (envTrace.value_or(preset.traceDenoise)) {
    p.traceRegionBytes = TRACE_REGION_BYTES;
  }
  return p;
}

Json::Value MiniMaxModel::adapterOptions(const HostEnv& host) const {
  Json::Value o;
  o["pipeline"] = "h3";
  o["task"] = task();
  // A local snapshot directory, or null to let the pipeline read
  // MINIMAX_H3_DIFFUSERS_DIR (the default checkpoint is a repo id).
  std::error_code ec;
  o["weights_dir"] = std::filesystem::is_directory(checkpoint(), ec)
                         ? Json::Value(checkpoint())
                         : Json::Value();
  o["dit_fsdp"] = ditFsdp().value_or(!host.blackhole);
  const auto trace = envBoolOrNull("MINIMAX_H3_TRACE_DENOISE");
  const auto bucket = envBoolOrNull("MINIMAX_H3_BUCKET_DENOISE");
  o["trace_denoise"] = trace ? Json::Value(*trace) : Json::Value();
  o["bucket_denoise"] = bucket ? Json::Value(*bucket) : Json::Value();
  addPipelineOptions(o);
  return o;
}

void MiniMaxModel::validate(const DiTRequest& r) const {
  requireServedCanvas(r);
}

Json::Value MiniMaxModel::buildCall(const DiTRequest& r) const {
  const auto ratio = r.aspectRatio ? parseAspectRatio(*r.aspectRatio)
                                   : std::pair<int, int>{16, 9};
  int seconds = DEFAULT_DURATION_S;
  if (r.duration) {
    try {
      tt::domain::video::h3::validateDuration(*r.duration);
    } catch (const std::invalid_argument& e) {
      throw RequestError(e.what());
    }
    seconds = static_cast<int>(*r.duration);
  }
  Json::Value call;
  call["prompt"] = r.prompt;
  call["num_frames"] = numFramesFor(seconds);
  // A keyframe decides the output's shape, so the pipeline refuses an
  // aspect_ratio next to one (validate() has already refused the client's).
  if (r.imagePrompts.empty()) {
    call["aspect_ratio"].append(ratio.first);
    call["aspect_ratio"].append(ratio.second);
  }
  call["height"] = r.height ? Json::Value(*r.height) : Json::Value();
  call["width"] = r.width ? Json::Value(*r.width) : Json::Value();
  call["num_inference_steps"] = numInferenceSteps();
  call["seed"] = static_cast<Json::Int64>(seed(r));
  addCallInputs(call, r);
  return call;
}

void MiniMaxFL2VAModel::validate(const DiTRequest& r) const {
  MiniMaxModel::validate(r);
  if (!r.imagePrompts.empty() && r.aspectRatio) {
    throw RequestError(
        "aspect_ratio must not be set with a keyframe; the output follows the "
        "keyframe's shape");
  }
  if (r.imagePrompts.size() > 2) {
    throw RequestError(
        "MiniMax-H3 FL2VA accepts at most two image_prompts (frame_pos 0 = "
        "first keyframe, -1 = last keyframe)");
  }
  std::set<int> seen;
  for (const auto& p : r.imagePrompts) {
    if (p.framePos != 0 && p.framePos != -1) {
      throw RequestError(
          "MiniMax-H3 FL2VA image_prompts[].frame_pos must be 0 or -1; got " +
          std::to_string(p.framePos));
    }
    if (!seen.insert(p.framePos).second) {
      throw RequestError("duplicate frame_pos in image_prompts");
    }
    if (!looksLikeBase64(p.image)) {
      throw RequestError("image_prompts[].image must be a base64 string");
    }
  }
}

void MiniMaxFL2VAModel::addCallInputs(Json::Value& call,
                                      const DiTRequest& r) const {
  for (const auto& p : r.imagePrompts) {
    if (p.framePos == 0) call["first_image"] = p.image;
    if (p.framePos == -1) call["last_image"] = p.image;
  }
}

void MiniMaxRef2VAModel::validate(const DiTRequest& r) const {
  MiniMaxModel::validate(r);
  // Keyframes are never forwarded to the Ref2VA pipeline, and buildCall would
  // drop aspect_ratio on their account.
  if (!r.imagePrompts.empty()) {
    throw RequestError("MiniMax-H3 Ref2VA does not accept image_prompts");
  }
  const Json::Value& refs = r.references;
  std::vector<std::string> kinds;
  for (const char* kind : {"images", "videos", "audios"}) {
    if (!refs.isObject() || !refs[kind].isArray()) continue;
    int index = 0;
    for (const auto& source : refs[kind]) {
      requireBase64Source(source, index++, kind);
      std::string singular = kind;
      singular.pop_back();  // images -> image
      kinds.push_back(singular);
    }
  }
  if (kinds.empty()) {
    throw RequestError(
        "MiniMax-H3 Ref2VA needs references (images, videos and/or audios)");
  }
  try {
    tt::domain::video::h3::checkReferenceKinds(kinds);
  } catch (const std::invalid_argument& e) {
    throw RequestError(e.what());
  }
}

void MiniMaxRef2VAModel::addCallInputs(Json::Value& call,
                                       const DiTRequest& r) const {
  // Packed in this order: images, then videos, then audios.
  for (const char* kind : {"images", "videos", "audios"}) {
    Json::Value list(Json::arrayValue);
    if (r.references.isObject() && r.references[kind].isArray()) {
      for (const auto& source : r.references[kind]) {
        list.append(source["b64"]);
        if (std::string(kind) == "videos") {
          call["references"]["use_audio"].append(source.get("use_audio", true));
        }
      }
    }
    call["references"][kind] = list;
  }
}

namespace {

/** MINIMAX_H3_LORA_PATH, which must name a file: the pipeline would only fail
 *  on it after the base weights are loaded. */
std::string requireAdapterFile(const std::string& modelName,
                               const std::string& adapter) {
  const auto lora = envString("MINIMAX_H3_LORA_PATH");
  std::error_code ec;
  if (!lora || !std::filesystem::is_regular_file(*lora, ec)) {
    throw std::invalid_argument(
        modelName + " needs MINIMAX_H3_LORA_PATH set to the " + adapter +
        " adapter's .safetensors file; got '" + lora.value_or("") + "'");
  }
  return *lora;
}

}  // namespace

void addLightX2VOptions(Json::Value& options, const std::string& modelName,
                        double videoShift, double audioShift) {
  options["lora_path"] = requireAdapterFile(modelName, "lightx2v Turbo");
  options["video_shift"] = envString("MINIMAX_H3_VIDEO_SHIFT")
                               ? std::stod(*envString("MINIMAX_H3_VIDEO_SHIFT"))
                               : videoShift;
  options["audio_shift"] = envString("MINIMAX_H3_AUDIO_SHIFT")
                               ? std::stod(*envString("MINIMAX_H3_AUDIO_SHIFT"))
                               : audioShift;
}

void addHyperFlowOptions(Json::Value& options, const std::string& modelName) {
  options["lora_path"] = requireAdapterFile(modelName, "HyperFlow");
}

void MiniMaxFastH3Model::validate(const DiTRequest& r) const {
  MiniMaxModel::validate(r);
  if (!r.imagePrompts.empty()) {
    throw RequestError(
        "MiniMax-H3 T2VA FastH3 does not accept image_prompts; FastH3 was "
        "distilled for text to video only");
  }
}

void MiniMaxFastH3Model::addPipelineOptions(Json::Value& options) const {
  const auto lora = envString("MINIMAX_H3_LORA_PATH");
  std::error_code ec;
  if (!lora || !std::filesystem::is_regular_file(*lora, ec)) {
    throw std::invalid_argument(
        spec().logName +
        " needs MINIMAX_H3_LORA_PATH set to the FastH3 adapter's "
        ".safetensors file; got '" +
        lora.value_or("") + "'");
  }
  options["pipeline"] = "fast";
  options["lora_path"] = *lora;
}

void MiniMaxFastH3OmniModel::addPipelineOptions(Json::Value& options) const {
  const auto exportDir = envString("MINIMAX_H3_PDD_EXPORT");
  std::error_code ec;
  if (!exportDir || !std::filesystem::is_directory(*exportDir, ec)) {
    throw std::invalid_argument(
        spec().logName +
        " needs MINIMAX_H3_PDD_EXPORT set to the PDD export directory; got '" +
        exportDir.value_or("") + "'");
  }
  options["pipeline"] = "pdd";
  options["pdd_export_dir"] = *exportDir;
}

}  // namespace tt::dit
