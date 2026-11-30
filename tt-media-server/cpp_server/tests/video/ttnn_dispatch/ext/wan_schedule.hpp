// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// The noise schedule of Wan2.2 (diffusers UniPCMultistepScheduler with use_flow_sigmas, final_sigmas_type zero, no dynamic shift, no
// terminal shift): UniPCMultistepScheduler.set_timesteps and tt_dit's Schedule.from_scheduler, in plain C++. Pure arithmetic, no device.
// Included by ttnn_wan_cpp.cpp inside its anonymous namespace.

#include <cmath>
#include <tuple>

namespace wanblocks {

// sigmas (length steps + 1, rounded to float32 as the scheduler stores them), alphas (1 - sigma), timesteps (length steps)
inline std::tuple<std::vector<double>, std::vector<double>, std::vector<double>> make_flow_schedule(
    uint32_t steps, double shift, uint32_t num_train_timesteps) {
  // np.linspace(1, 1 / N, steps + 1)[:-1]: start + i * step, step = (stop - start) / steps
  const double start = 1.0, stop = 1.0 / num_train_timesteps;
  const double step = (stop - start) / steps;
  std::vector<double> s(steps);
  for (uint32_t i = 0; i < steps; ++i) s[i] = static_cast<double>(i) * step + start;
  // flow shift: shift * s / (1 + (shift - 1) * s)
  for (auto& v : s) v = shift * v / (1.0 + (shift - 1.0) * v);
  // keep log(alpha) finite at the first step
  const double eps = 1e-6;
  if (std::fabs(s[0] - 1.0) < eps) s[0] -= eps;
  // timesteps = (sigmas * N) as int64 (truncated toward zero), reported as floats
  std::vector<double> timesteps(steps);
  for (uint32_t i = 0; i < steps; ++i) timesteps[i] = static_cast<double>(static_cast<int64_t>(s[i] * num_train_timesteps));
  // final sigma zero, everything stored as float32
  std::vector<double> sigmas(steps + 1);
  for (uint32_t i = 0; i < steps; ++i) sigmas[i] = static_cast<double>(static_cast<float>(s[i]));
  sigmas[steps] = 0.0;
  std::vector<double> alphas(steps + 1);
  for (uint32_t i = 0; i <= steps; ++i) alphas[i] = 1.0 - sigmas[i];
  return {sigmas, alphas, timesteps};
}

}  // namespace wanblocks
