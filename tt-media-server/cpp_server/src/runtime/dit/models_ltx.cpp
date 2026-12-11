// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include <cmath>
#include <filesystem>

#include "runtime/dit/device_params.hpp"
#include "runtime/dit/dit_models.hpp"
#include "runtime/dit/media_export.hpp"

namespace tt::dit {

namespace {

constexpr int LTX_TEMPORAL_COMPRESSION = 8;
constexpr int LTX_L1_SMALL_BYTES = 32768;
constexpr long LTX_TRACE_REGION_BYTES = 500'000'000;
constexpr const char* LTX_ASPECT_RATIO = "16:9";

}  // namespace

int ltxSnapNumFrames(long n) {
  if (n < 1) return 1;
  const long k =
      std::lround(static_cast<double>(n - 1) / LTX_TEMPORAL_COMPRESSION);
  return static_cast<int>(k * LTX_TEMPORAL_COMPRESSION + 1);
}

Json::Value LtxModel::adapterOptions(const HostEnv&) const {
  Json::Value o;
  o["checkpoint"] = checkpoint();
  o["traced"] = traced();
  o["num_frames"] = LTX_NUM_FRAMES;
  o["height"] = LTX_HEIGHT;
  o["width"] = LTX_WIDTH;
  o["fps"] = LTX_FPS;
  return o;
}

DeviceParams LtxModel::deviceParams(const HostEnv& host) const {
  // Wan2.2's ring fabric, plus L1_SMALL for the audio vocoder (without it the
  // pipeline fails with "bank size is 0 B") and a trace region for the two
  // traced stages.
  DeviceParams p = wan22DeviceParams(mesh(), host.blackhole);
  p.l1SmallBytes = LTX_L1_SMALL_BYTES;
  if (traced()) p.traceRegionBytes = LTX_TRACE_REGION_BYTES;
  return p;
}

void LtxModel::validate(const DiTRequest& r) const {
  // num_inference_steps is not checked: the server fills in its default and
  // the distilled schedule has a fixed step count.
  const std::string detail = "this deployment serves " +
                             std::to_string(LTX_NUM_FRAMES) + " frames at " +
                             std::to_string(LTX_HEIGHT) + "x" +
                             std::to_string(LTX_WIDTH) + ", 25 fps";
  if (r.aspectRatio && *r.aspectRatio != LTX_ASPECT_RATIO) {
    throw RequestError("aspect_ratio=" + *r.aspectRatio + " is not served; " +
                       detail);
  }
  if (r.fps && *r.fps != LTX_FPS) {
    throw RequestError("fps=" + std::to_string(*r.fps) + " is not served; " +
                       detail);
  }
  if (r.height && *r.height != LTX_HEIGHT) {
    throw RequestError("height=" + std::to_string(*r.height) +
                       " is not served; " + detail);
  }
  if (r.width && *r.width != LTX_WIDTH) {
    throw RequestError("width=" + std::to_string(*r.width) +
                       " is not served; " + detail);
  }
  std::optional<int> frames = r.numFrames;
  if (r.duration) {
    const int fromDuration =
        ltxSnapNumFrames(std::lround(*r.duration * LTX_FPS));
    if (frames && *frames != fromDuration) {
      throw RequestError(
          "duration implies num_frames=" + std::to_string(fromDuration) +
          ", which contradicts num_frames=" + std::to_string(*frames));
    }
    frames = fromDuration;
  }
  if (frames && *frames != LTX_NUM_FRAMES) {
    throw RequestError("num_frames=" + std::to_string(*frames) +
                       " is not served; " + detail);
  }
}

Json::Value LtxModel::buildCall(const DiTRequest& r) const {
  Json::Value call;
  call["prompt"] = r.prompt;
  call["output_path"] =
      (std::filesystem::path(config().outputDir) / (uuid4() + ".mp4")).string();
  call["num_frames"] = LTX_NUM_FRAMES;
  call["height"] = LTX_HEIGHT;
  call["width"] = LTX_WIDTH;
  call["seed"] = static_cast<Json::Int64>(seed(r));
  call["fps"] = LTX_FPS;
  return call;
}

}  // namespace tt::dit
