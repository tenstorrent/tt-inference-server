// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include <algorithm>
#include <cctype>
#include <set>
#include <stdexcept>

#include "runtime/dit/device_params.hpp"
#include "runtime/dit/dit_env.hpp"
#include "runtime/dit/dit_models.hpp"

namespace tt::dit {

namespace {

Json::Value imagePromptsJson(const std::vector<ImagePrompt>& prompts) {
  Json::Value list(Json::arrayValue);
  for (const auto& p : prompts) {
    Json::Value item;
    item["image"] = p.image;
    item["frame_pos"] = p.framePos;
    list.append(item);
  }
  return list;
}

// The adapter files in LORA_HIGH_PATH and LORA_LOW_PATH; either may be unset.
void setLoraPathsFromEnv(Json::Value& options) {
  if (const auto v = envString("LORA_HIGH_PATH")) options["lora_high"] = *v;
  if (const auto v = envString("LORA_LOW_PATH")) options["lora_low"] = *v;
}

/** A Hugging Face repo and the two adapter files in it, for a deployment
 *  with no local copy; all three or none. */
void setLoraDownloadFromEnv(Json::Value& options) {
  const auto repo = envString("LORA_DOWNLOAD_REPO");
  const auto high = envString("LORA_DOWNLOAD_HIGH");
  const auto low = envString("LORA_DOWNLOAD_LOW");
  if (!repo || !high || !low) return;
  options["download_repo"] = *repo;
  options["download_high"] = *high;
  options["download_low"] = *low;
}

}  // namespace

std::pair<int, int> wan22Resolution(MeshShape mesh) {
  return isLargeMesh(mesh) ? std::make_pair(720, 1280)
                           : std::make_pair(480, 832);
}

WanModel::WanModel(RunnerConfig config, ModelSpec spec)
    : DiTModel(std::move(config), std::move(spec)) {
  std::tie(height_, width_) = wan22Resolution(mesh());
}

int WanModel::stepsFor(const DiTRequest& request) const {
  return fixedSteps() > 0 ? fixedSteps() : DiTModel::stepsFor(request);
}

Json::Value WanModel::adapterOptions(const HostEnv&) const {
  Json::Value o;
  o["checkpoint"] = checkpoint();
  o["height"] = height_;
  o["width"] = width_;
  o["num_frames"] = kWan22NumFrames;
  return o;
}

// Fields the Wan2.2 pipelines do not read (`references`, and `image_prompts` on
// the text-to-video runner) are ignored, like any other extra field of a
// request. The Python server does the same: only its image-to-video route
// takes images.
Json::Value WanModel::buildCall(const DiTRequest& r) const {
  Json::Value call;
  call["prompts"].append(r.prompt);
  call["num_inference_steps"] = steps(r);
  call["guidance_scale"] = guidanceScale();
  call["guidance_scale_2"] = guidanceScale2();
  call["seed"] = static_cast<Json::Int64>(seed(r));
  call["traced"] = traced();
  if (usesNegativePrompt() && r.negativePrompt && !r.negativePrompt->empty()) {
    call["negative_prompts"].append(*r.negativePrompt);
  }
  return call;
}

DeviceParams WanModel::deviceParams(const HostEnv& host) const {
  DeviceParams p = wan22DeviceParams(mesh(), host.blackhole);
  if (largeBhTraceRegion() > 0 && isLargeMesh(mesh()) && host.blackhole) {
    p.traceRegionBytes = largeBhTraceRegion();
  }
  return p;
}

Json::Value WanI2VModel::buildCall(const DiTRequest& r) const {
  Json::Value call = WanModel::buildCall(r);
  call["image_prompts"] = imagePromptsJson(r.imagePrompts);
  if (r.width.has_value() != r.height.has_value()) {
    throw RequestError("Wan2.2 I2V requires both width and height");
  }
  // With neither dimension set, the pipeline uses its default size.
  if (r.width && r.height) {
    const auto sizes =
        wan22I2VServedSizes(mesh(), isBlackholeDevice(config().device));
    const auto size = std::make_pair(*r.width, *r.height);
    if (std::find(sizes.begin(), sizes.end(), size) == sizes.end()) {
      throw RequestError("unsupported Wan2.2 I2V size " +
                         std::to_string(*r.width) + "x" +
                         std::to_string(*r.height) + " for " + config().device);
    }
    call["width"] = *r.width;
    call["height"] = *r.height;
  }
  return call;
}

namespace {
const MeshShape QUAD_MESH{4, 32};
}  // namespace

std::vector<std::pair<int, int>> wan22I2VServedSizes(MeshShape mesh,
                                                     bool blackhole) {
  if (blackhole && mesh == QUAD_MESH) return {{1280, 720}, {720, 1280}};
  if (blackhole && mesh == MeshShape{4, 8}) {
    return {{1280, 720}, {720, 1280}, {832, 480}, {480, 832}};
  }
  if (blackhole && mesh == MeshShape{2, 2}) return {{832, 480}, {480, 832}};
  return {{832, 480}};
}

bool isBlackholeDevice(const std::string& device) {
  std::string d = device;
  std::transform(d.begin(), d.end(), d.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return d.rfind("bh-", 0) == 0 || d.rfind("blackhole", 0) == 0 ||
         d.rfind("p150", 0) == 0 || d.rfind("p300", 0) == 0 ||
         d == "galaxy_quad";
}

Json::Value WanI2VModel::adapterOptions(const HostEnv& host) const {
  Json::Value o = WanModel::adapterOptions(host);
  // Without a size the pipeline builds every size tt-metal's policy serves on
  // the mesh. Naming sizes drops the preset's spatial buckets, so they are
  // named only where the policy must be narrowed.
  o.removeMember("height");
  o.removeMember("width");
  if (host.blackhole && mesh() == QUAD_MESH) {
    for (const auto& [width, height] :
         wan22I2VServedSizes(mesh(), host.blackhole)) {
      Json::Value size(Json::arrayValue);
      size.append(width);
      size.append(height);
      o["resolutions"].append(size);
    }
  }
  return o;
}

DeviceParams WanI2VModel::deviceParams(const HostEnv& host) const {
  // The controller only sees DEVICE. Reject a mismatched mesh policy
  // before opening the device or warming a different set of resolutions.
  const auto sizes =
      wan22I2VServedSizes(mesh(), isBlackholeDevice(config().device));
  if (sizes != wan22I2VServedSizes(mesh(), host.blackhole)) {
    throw std::runtime_error("Wan2.2 I2V DEVICE=" + config().device +
                             " disagrees with the detected hardware. Check "
                             "DEVICE (galaxy vs bh-galaxy).");
  }
  DeviceParams p = WanModel::deviceParams(host);
  // Where a trace region is reserved, one per spatial bucket; sizes of the
  // same area share a bucket.
  if (p.traceRegionBytes) {
    std::set<long> areas;
    for (const auto& [width, height] : sizes) {
      areas.insert(static_cast<long>(width) * height);
    }
    p.traceRegionBytes = static_cast<long>(areas.size()) *
                         traceRegionPerBucket(*p.traceRegionBytes);
  }
  return p;
}

std::vector<DiTRequest> WanI2VModel::warmupRequests(const HostEnv& host) const {
  // Each size is traced with and without a last frame: conditioning on it
  // makes the VAE encode every frame, which compiles anew.
  std::vector<DiTRequest> runs;
  for (const auto& [width, height] :
       wan22I2VServedSizes(mesh(), host.blackhole)) {
    for (const bool lastFrame : {false, true}) {
      DiTRequest r = warmupRequest();
      r.width = width;
      r.height = height;
      if (lastFrame) {
        r.imagePrompts.push_back(
            {r.imagePrompts.front().image, kWan22NumFrames - 1});
      }
      runs.push_back(std::move(r));
    }
  }
  return runs;
}

Json::Value WanI2VA14BModel::buildCall(const DiTRequest& r) const {
  Json::Value call = WanI2VModel::buildCall(r);
  call["flow_shift"] = WAN22_I2V_A14B_FLOW_SHIFT;
  return call;
}

namespace {
const MeshShape QUAD_MESH{4, 32};
}  // namespace

std::vector<std::pair<int, int>> wan22I2VServedSizes(MeshShape mesh,
                                                     bool blackhole) {
  if (blackhole && mesh == QUAD_MESH) return {{1280, 720}, {720, 1280}};
  if (blackhole && mesh == MeshShape{4, 8}) {
    return {{1280, 720}, {720, 1280}, {832, 480}, {480, 832}};
  }
  if (blackhole && mesh == MeshShape{2, 2}) return {{832, 480}, {480, 832}};
  return {{832, 480}};
}

bool isBlackholeDevice(const std::string& device) {
  std::string d = device;
  std::transform(d.begin(), d.end(), d.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return d.rfind("bh-", 0) == 0 || d.rfind("blackhole", 0) == 0 ||
         d.rfind("p150", 0) == 0 || d.rfind("p300", 0) == 0 ||
         d == "galaxy_quad";
}

Json::Value WanI2VA14BModel::adapterOptions(const HostEnv& host) const {
  Json::Value o = WanI2VModel::adapterOptions(host);
  // Without a size the pipeline builds every size tt-metal's policy serves on
  // the mesh. Naming sizes drops the preset's spatial buckets, so they are
  // named only where the policy must be narrowed.
  o.removeMember("height");
  o.removeMember("width");
  if (host.blackhole && mesh() == QUAD_MESH) {
    for (const auto& [width, height] :
         wan22I2VServedSizes(mesh(), host.blackhole)) {
      Json::Value size(Json::arrayValue);
      size.append(width);
      size.append(height);
      o["resolutions"].append(size);
    }
  }
  return o;
}

Json::Value WanI2VA14BModel::buildCall(const DiTRequest& r) const {
  Json::Value call = WanI2VModel::buildCall(r);
  call["flow_shift"] = WAN22_I2V_A14B_FLOW_SHIFT;
  // Neither: the pipeline's default, the first size it serves.
  if (r.width && r.height) {
    call["width"] = *r.width;
    call["height"] = *r.height;
  }
  return call;
}

DeviceParams WanI2VA14BModel::deviceParams(const HostEnv& host) const {
  // The controller only sees DEVICE. Reject a mismatched mesh policy
  // before opening the device or warming a different set of resolutions.
  const auto sizes =
      wan22I2VServedSizes(mesh(), isBlackholeDevice(config().device));
  if (sizes != wan22I2VServedSizes(mesh(), host.blackhole)) {
    throw std::runtime_error("Wan2.2 I2V DEVICE=" + config().device +
                             " disagrees with the detected hardware. Check "
                             "DEVICE (galaxy vs bh-galaxy).");
  }
  DeviceParams p = WanI2VModel::deviceParams(host);
  // Where a trace region is reserved, one per spatial bucket; sizes of the
  // same area share a bucket.
  if (p.traceRegionBytes) {
    std::set<long> areas;
    for (const auto& [width, height] : sizes) {
      areas.insert(static_cast<long>(width) * height);
    }
    p.traceRegionBytes =
        static_cast<long>(areas.size()) * WAN22_TRACE_REGION_BYTES_PER_BUCKET;
  }
  return p;
}

std::vector<DiTRequest> WanI2VA14BModel::warmupRequests(
    const HostEnv& host) const {
  // Each size is traced with and without a last frame: conditioning on it
  // makes the VAE encode every frame, which compiles anew.
  std::vector<DiTRequest> runs;
  for (const auto& [width, height] :
       wan22I2VServedSizes(mesh(), host.blackhole)) {
    for (const bool lastFrame : {false, true}) {
      DiTRequest r = warmupRequest();
      r.width = width;
      r.height = height;
      if (lastFrame) {
        r.imagePrompts.push_back(
            {r.imagePrompts.front().image, kWan22NumFrames - 1});
      }
      runs.push_back(std::move(r));
    }
  }
  return runs;
}

std::vector<std::pair<std::string, std::string>> WanAniSoraModel::envDefaults()
    const {
  // Switches of the fast image-encode path, read when the pipeline is built;
  // a deployment can still pin any of them to "0".
  return {{"WAN_ANISORA_FAST_VAE_ENCODER", "1"},
          {"WAN_ANISORA_ENCODER_T_OUT_1", "1"},
          {"WAN_ANISORA_ONDEVICE_COND", "1"}};
}

std::vector<std::pair<std::string, std::string>> WanDistillModel::envDefaults()
    const {
  return {{"WAN_DISTILL_FAST_VAE_ENCODER", "1"},
          {"WAN_DISTILL_ENCODER_T_OUT_1", "1"},
          {"WAN_DISTILL_ONDEVICE_COND", "1"}};
}

Json::Value WanLoraModel::adapterOptions(const HostEnv& host) const {
  Json::Value o = WanI2VModel::adapterOptions(host);
  setLoraPathsFromEnv(o);
  // A single local adapter is valid. Never pair it with a downloaded one.
  if (o.isMember("lora_high") || o.isMember("lora_low")) return o;
  setLoraDownloadFromEnv(o);
  // Without an adapter the pipeline would run the base weights under the LoRA
  // name.
  if (!o.isMember("download_repo")) {
    throw std::runtime_error(
        "tt-wan2.2-i2v-lora needs LORA_HIGH_PATH or LORA_LOW_PATH (an adapter "
        "file), or LORA_DOWNLOAD_REPO with LORA_DOWNLOAD_HIGH and "
        "LORA_DOWNLOAD_LOW; none is set");
  }
  return o;
}

Json::Value WanLightningModel::adapterOptions(const HostEnv& host) const {
  Json::Value o = WanI2VModel::adapterOptions(host);
  setLoraPathsFromEnv(o);
  o["cfg_enabled"] = false;
  o["boundary_ratio"] = WAN22_LIGHTNING_BOUNDARY_RATIO;
  // The adapter downloads the adapters from this repo for the paths not set.
  o["download_repo"] = "lightx2v/Wan2.2-Lightning";
  o["download_high"] =
      "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors";
  o["download_low"] =
      "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors";
  return o;
}

}  // namespace tt::dit
