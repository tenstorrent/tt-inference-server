// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// One denoising step of the Wan2.2 pipeline in C++: WanPipeline._step with the UniPC solver of tt_dit (solvers/unipc.py).
//   timestep and guidance tensors -> model input in bf16 -> inner_step with the prompt (cond), with the negative prompt
//   (uncond) -> lerp(uncond, cond, guidance) -> solver step.
// The loop over steps, the choice of transformer, the first-iteration preparation (latents, rope) and the schedule itself
// (sigmas, alphas from the diffusers scheduler) stay in Python; the schedule arrives as two arrays. Included by
// ttnn_wan_cpp.cpp inside its anonymous namespace after wan_blocks.hpp.

#include <cmath>
#include <limits>

namespace wanblocks {

// The UniPC solver (order 1 or 2), mirroring UniPCSolver line for line: same operations in the same order, the scalar
// coefficients computed in double like Python's floats and handed to ttnn as float.
struct Unipc {
  uint32_t order = 2;
  bool bh2 = false;
  std::vector<double> sigmas, alphas;
  struct State {
    std::vector<Tensor> clean_preds;
    Tensor corrected;
    int oldest = 0;
  };
  std::map<std::string, State> states;

  void set_schedule(std::vector<double> s, std::vector<double> a, uint32_t ord, bool use_bh2) {
    sigmas = std::move(s);
    alphas = std::move(a);
    order = ord;
    bh2 = use_bh2;
    for (auto& [k, st] : states) st.oldest = 0;  // a new run starts from the oldest slot again
  }

  static double lg(double x) { return x != 0 ? std::log(x) : -std::numeric_limits<double>::infinity(); }
  double b(double h) const { return bh2 ? -std::expm1(-h) : h; }
  static uint32_t taper(uint32_t order, int step, int num_steps) {
    return static_cast<uint32_t>(std::min<int>({static_cast<int>(order), step + 1, num_steps - step}));
  }
  static Tensor scale(const Tensor& t, double c) { return ttnn::multiply(t, static_cast<float>(c)); }

  static std::vector<Tensor> ordered(const std::vector<Tensor>& v, int oldest) {
    std::vector<Tensor> out(v.begin() + oldest, v.end());
    out.insert(out.end(), v.begin(), v.begin() + oldest);
    return out;
  }

  Tensor step(int step, const Tensor& latent, const Tensor& velocity_pred) {
    const int nsteps = static_cast<int>(sigmas.size()) - 1;
    auto clean_pred = ttnn::subtract(latent, scale(velocity_pred, sigmas[step]));
    const std::string key = shape_key(latent);
    auto it = states.find(key);
    if (it == states.end()) {
      State st;
      for (uint32_t i = 0; i < order; ++i) st.clean_preds.push_back(ttnn::empty_like(latent));
      st.corrected = ttnn::empty_like(latent);
      it = states.emplace(key, std::move(st)).first;
    }
    State& state = it->second;
    auto clean_preds = ordered(state.clean_preds, state.oldest);

    Tensor corrected = latent;
    if (step != 0) {
      auto with_new = clean_preds;
      with_new.push_back(clean_pred);
      corrected = correct(taper(order, step - 1, nsteps), state.corrected, step - 1, with_new);
    }
    ttnn::copy(corrected, state.corrected);
    corrected = Tensor();

    ttnn::copy(clean_pred, state.clean_preds[state.oldest]);
    const int oldest = (state.oldest + 1) % static_cast<int>(order);
    clean_preds = ordered(state.clean_preds, oldest);
    clean_pred = Tensor();

    auto predicted = predict(taper(order, step, nsteps), state.corrected, step, clean_preds);
    state.oldest = oldest;
    return predicted;
  }

  Tensor predict(uint32_t ord, const Tensor& latent_in, int step, const std::vector<Tensor>& cp) const {
    const double sigma_curr = sigmas[step], sigma_next = sigmas[step + 1];
    const double alpha_curr = alphas[step], alpha_next = alphas[step + 1];
    const double lam_curr = lg(alpha_curr) - lg(sigma_curr);
    const double lam_next = lg(alpha_next) - lg(sigma_next);
    const double h = lam_next - lam_curr;
    const double coeff_latent = sigma_next / sigma_curr;
    const double coeff_curr = -alpha_next * std::expm1(-h);
    auto latent = ttnn::add(scale(latent_in, coeff_latent), scale(cp[cp.size() - 1], coeff_curr));
    if (ord == 1) return latent;
    const double lam_prev = lg(alphas[step - 1]) - lg(sigmas[step - 1]);
    const double r = (lam_curr - lam_prev) / h;
    const double w = alpha_next * b(h) * 0.5 / r;
    return ttnn::add(latent, scale(ttnn::subtract(cp[cp.size() - 1], cp[cp.size() - 2]), w));
  }

  Tensor correct(uint32_t ord, const Tensor& latent_in, int step, const std::vector<Tensor>& cp) const {
    const double sigma_curr = sigmas[step], sigma_next = sigmas[step + 1];
    const double alpha_curr = alphas[step], alpha_next = alphas[step + 1];
    const double lam_curr = lg(alpha_curr) - lg(sigma_curr);
    const double lam_next = lg(alpha_next) - lg(sigma_next);
    const double h = lam_next - lam_curr;
    const double coeff_latent = sigma_next / sigma_curr;
    const double coeff_clean = -alpha_next * std::expm1(-h);
    const size_t n = cp.size();
    auto latent = ttnn::add(scale(latent_in, coeff_latent), scale(cp[n - 2], coeff_clean));
    if (ord == 1) {
      const double w = alpha_next * b(h) * 0.5;
      return ttnn::add(latent, scale(ttnn::subtract(cp[n - 1], cp[n - 2]), w));
    }
    const double exp_neg_h = std::expm1(-h);
    const double lam_prev = lg(alphas[step - 1]) - lg(sigmas[step - 1]);
    const double r_1 = (lam_curr - lam_prev) / h;
    const double g1 = (h + exp_neg_h) / (h * h);
    const double g2 = (h * h - 2 * h - 2 * exp_neg_h) / (h * h);
    double w_prev, w_pred;
    if (std::isinf(r_1)) {
      w_prev = 0.0;
      w_pred = alpha_next * h * g1;
    } else {
      const double det = h * (1 + r_1);
      const double c_1 = (h * g1 - g2) / det;
      const double c_2 = (g2 + r_1 * h * g1) / det;
      w_prev = alpha_next * h * c_1 / r_1;
      w_pred = alpha_next * h * c_2;
    }
    auto first = ttnn::add(latent, scale(ttnn::subtract(cp[n - 2], cp[n - 3]), w_prev));
    return ttnn::add(first, scale(ttnn::subtract(cp[n - 1], cp[n - 2]), w_pred));
  }
};

// A float32 tile tensor of the given logical shape, replicated over the mesh (what tt_dit's float32_tensor builds).
inline Tensor replicated_float32(const ttnn::MeshDevice& mesh, const std::vector<float>& values, const std::vector<uint32_t>& shape) {
  tt::tt_metal::TensorSpec spec(
      ttnn::Shape(shape),
      tt::tt_metal::TensorLayout(
          ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
  return Tensor::from_vector(std::vector<float>(values), spec, const_cast<ttnn::MeshDevice*>(&mesh));
}

// WanPipeline._step for the plain (untraced, not DBCache) T2V path.
inline Tensor denoise_step(
    WanBlocks& blocks, Unipc& solver, int step, double t, const Tensor& latent, const Tensor& prompt,
    const std::optional<Tensor>& negative_prompt, const nb::object& N, const Tensor& rope_cos, const Tensor& rope_sin,
    const Tensor& trans_mat, bool cfg_enabled, double guidance_scale, uint32_t batch) {
  auto timestep = replicated_float32(*blocks.c.mesh, std::vector<float>(batch, static_cast<float>(t)), {batch, 1, 1, 1});
  auto guidance = replicated_float32(*blocks.c.mesh, {static_cast<float>(guidance_scale)}, {1, 1, 1, 1});
  Tensor model_input = latent.dtype() == ttnn::DataType::FLOAT32 ? ttnn::typecast(latent, ttnn::DataType::BFLOAT16) : latent;
  auto cond = blocks.forward_step(timestep, model_input, prompt, N, rope_cos, rope_sin, trans_mat, false);
  Tensor velocity = cond;
  if (cfg_enabled) {
    auto uncond = blocks.forward_step(timestep, model_input, *negative_prompt, N, rope_cos, rope_sin, trans_mat, false);
    velocity = ttnn::lerp(uncond, cond, guidance);
  }
  return solver.step(step, latent, velocity);
}

}  // namespace wanblocks
