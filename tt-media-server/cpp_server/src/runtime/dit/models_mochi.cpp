// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "runtime/dit/dit_models.hpp"

namespace tt::dit {

namespace {

constexpr double MOCHI_GUIDANCE_SCALE = 3.5;

}  // namespace

Json::Value MochiModel::adapterOptions(const HostEnv&) const {
  Json::Value o;
  o["checkpoint"] = checkpoint();
  return o;
}

Json::Value MochiModel::buildCall(const DiTRequest& r) const {
  Json::Value call;
  call["prompts"].append(r.prompt);
  call["negative_prompts"].append(r.negativePrompt.value_or(""));
  call["num_inference_steps"] = steps(r);
  call["guidance_scale"] = MOCHI_GUIDANCE_SCALE;
  call["seed"] = static_cast<Json::Int64>(seed(r));
  return call;
}

}  // namespace tt::dit
