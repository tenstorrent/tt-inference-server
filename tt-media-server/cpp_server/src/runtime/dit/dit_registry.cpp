// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

// MODEL_RUNNER -> model. One row per runner of the Python server that this
// server runs: Wan2.2 T2V and I2V, MiniMax-H3, Mochi-1, LTX-2.3 distilled and
// the I2V fine-tunes (AniSora, Distill, LoRA, Lightning).

#include <algorithm>

#include "runtime/dit/device_params.hpp"
#include "runtime/dit/dit_models.hpp"

namespace tt::dit {

namespace {

using Meshes = std::map<std::string, MeshShape>;

const char* const WAN_T2V = "Wan-AI/Wan2.2-T2V-A14B-Diffusers";
const char* const WAN_I2V = "Wan-AI/Wan2.2-I2V-A14B-Diffusers";
const char* const H3 = "MiniMaxAI/MiniMax-H3";
const char* const LTX_DISTILLED =
    "Lightricks/LTX-2.3:ltx-2.3-22b-distilled-1.1.safetensors";
const char* const MOCHI = "genmo/mochi-1-preview";

const Meshes WAN_MESHES = {{"n150", {1, 1}},   {"t3k", {2, 4}},
                           {"galaxy", {4, 8}}, {"bh-galaxy", {4, 8}},
                           {"p150x4", {1, 4}}, {"p150x8", {2, 4}},
                           {"p300x2", {2, 2}}, {"galaxy_quad", {4, 32}}};
const Meshes MOCHI_MESHES = {{"t3k", {2, 4}},         {"galaxy", {4, 8}},
                             {"bh-galaxy", {4, 8}},   {"p150x4", {1, 4}},
                             {"p150x8", {2, 4}},      {"p300x2", {2, 2}},
                             {"galaxy_quad", {4, 32}}};
Meshes withoutN150(Meshes m) {
  m.erase("n150");
  return m;
}
// One 4x8 Galaxy ring, under both names the Python server's config knows it by.
const Meshes LTX_MESHES = {{"galaxy", {4, 8}}, {"bh-galaxy", {4, 8}}};
// The I2V fine-tunes are deployed on Blackhole Galaxy-class meshes only.
const Meshes BH_GALAXY_MESHES = {{"bh-galaxy", {4, 8}},
                                 {"galaxy_quad", {4, 32}}};

const Meshes H3_MESHES = {
    {"galaxy", {4, 8}}, {"bh-galaxy", {4, 8}}, {"galaxy_quad", {4, 32}}};

ModelSpec video(std::string log, Meshes meshes, std::string checkpoint) {
  ModelSpec s;
  s.logName = std::move(log);
  s.meshes = std::move(meshes);
  s.checkpoint = std::move(checkpoint);
  return s;
}

template <class T>
std::unique_ptr<DiTModel> make(const RunnerConfig& c, ModelSpec spec) {
  return std::make_unique<T>(c, std::move(spec));
}

struct Entry {
  const char* name;
  std::unique_ptr<DiTModel> (*create)(const RunnerConfig&);
};

const Entry ENTRIES[] = {
    // Wan2.2
    {"tt-wan2.2",
     [](const RunnerConfig& c) {
       auto s = video("Wan22", WAN_MESHES, WAN_T2V);
       s.untracedDevices = {"t3k"};  // traced output is noise on a T3K
       return make<WanModel>(c, s);
     }},
    {"tt-wan2.2-i2v",
     [](const RunnerConfig& c) {
       auto s = video("Wan22-I2V", withoutN150(WAN_MESHES), WAN_I2V);
       s.untracedDevices = {"t3k"};  // same pipeline, same mesh as T2V
       return make<WanI2VA14BModel>(c, s);
     }},
    // MiniMax-H3
    {"tt-minimax-h3-fl2va",
     [](const RunnerConfig& c) {
       return make<MiniMaxFL2VAModel>(c,
                                      video("MiniMaxH3-FL2VA", H3_MESHES, H3));
     }},
    {"tt-minimax-h3-ref2va",
     [](const RunnerConfig& c) {
       return make<MiniMaxRef2VAModel>(
           c, video("MiniMaxH3-Ref2VA", H3_MESHES, H3));
     }},
    {"tt-minimax-h3-fl2va-lightx2v",
     [](const RunnerConfig& c) -> std::unique_ptr<DiTModel> {
       return std::make_unique<LightX2VModel<MiniMaxFL2VAModel>>(
           c, video("MiniMaxH3-FL2VA-LightX2V", H3_MESHES, H3), 6.0, 3.0);
     }},
    {"tt-minimax-h3-ref2va-lightx2v",
     [](const RunnerConfig& c) -> std::unique_ptr<DiTModel> {
       return std::make_unique<LightX2VModel<MiniMaxRef2VAModel>>(
           c, video("MiniMaxH3-Ref2VA-LightX2V", H3_MESHES, H3), 12.0, 3.0);
     }},
    {"tt-minimax-h3-t2va-fasth3",
     [](const RunnerConfig& c) {
       return make<MiniMaxFastH3Model>(
           c, video("MiniMaxH3-T2VA-FastH3", H3_MESHES, H3));
     }},
    {"tt-minimax-h3-ref2va-fasth3-omni",
     [](const RunnerConfig& c) {
       return make<MiniMaxFastH3OmniModel>(
           c, video("MiniMaxH3-Ref2VA-FastH3-Omni", H3_MESHES, H3));
     }},
    {"tt-wan2.2-i2v-anisora",
     [](const RunnerConfig& c) {
       auto s = video("Wan22-I2V-AniSora", BH_GALAXY_MESHES, WAN_I2V);
       s.warmupPrompt = "An anime girl smiling, soft lighting";
       return make<WanAniSoraModel>(c, s);
     }},
    {"tt-wan2.2-i2v-distill",
     [](const RunnerConfig& c) {
       return make<WanDistillModel>(
           c, video("Wan22-I2V-Distill", BH_GALAXY_MESHES, WAN_I2V));
     }},
    {"tt-wan2.2-i2v-lora",
     [](const RunnerConfig& c) {
       auto s = video("Wan22-I2V-LoRA", BH_GALAXY_MESHES, WAN_I2V);
       s.warmupPrompt = "A golden retriever running on a sandy beach";
       return make<WanLoraModel>(c, s);
     }},
    {"tt-wan2.2-i2v-lightning",
     [](const RunnerConfig& c) {
       return make<WanLightningModel>(
           c, video("Wan22-I2V-Lightning", BH_GALAXY_MESHES, WAN_I2V));
     }},
    // Mochi-1
    {"tt-mochi-1",
     [](const RunnerConfig& c) {
       return make<MochiModel>(c, video("Mochi1", MOCHI_MESHES, MOCHI));
     }},
    {"tt-minimax-h3-fl2va-hyperflow",
     [](const RunnerConfig& c) {
       return make<HyperFlowModel<MiniMaxFL2VAModel>>(
           c, video("MiniMaxH3-FL2VA-HyperFlow", H3_MESHES, H3));
     }},
    {"tt-minimax-h3-ref2va-hyperflow",
     [](const RunnerConfig& c) {
       return make<HyperFlowModel<MiniMaxRef2VAModel>>(
           c, video("MiniMaxH3-Ref2VA-HyperFlow", H3_MESHES, H3));
     }},
    // LTX-2.3
    {"tt-ltx-2.3-distilled",
     [](const RunnerConfig& c) {
       auto s = video("LTX-2.3-distilled", LTX_MESHES, LTX_DISTILLED);
       s.defaultFps = LTX_FPS;
       return make<LtxModel>(c, s);
     }},
};

}  // namespace

std::vector<std::string> supportedRunners() {
  std::vector<std::string> names;
  for (const auto& e : ENTRIES) names.push_back(e.name);
  std::sort(names.begin(), names.end());
  return names;
}

std::unique_ptr<DiTModel> createModel(const RunnerConfig& config) {
  for (const auto& e : ENTRIES) {
    if (config.modelRunner == e.name) return e.create(config);
  }
  std::string known;
  for (const auto& name : supportedRunners()) {
    known += (known.empty() ? "" : ", ") + name;
  }
  throw std::invalid_argument("MODEL_RUNNER='" + config.modelRunner +
                              "' has no model; supported: " + known);
}

}  // namespace tt::dit
