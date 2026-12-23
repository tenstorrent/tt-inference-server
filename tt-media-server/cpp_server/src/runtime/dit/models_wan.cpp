// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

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
  return call;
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
