// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// The host side of the Wan2.2 pipeline in plain C++ (no device): what tt_dit does with torch between the noise and the device, and between the
// device and the video. Latents are row-major float32 arrays [B, C, F, H, W].
//   patchify_pad    WanTransformer3DModel.preprocess_spatial_input_host: patchify (1 x 2 x 2) and pad the sequence
//   rope_features   WanRotaryPosEmbed (diffusers, float64 trigonometry) permuted to [1, 1, N, head_dim] and padded like the latents
//   unpatchify      postprocess_spatial_output_host: the reverse of patchify, the padding tokens cut
//   vae_input       WanVAEDecoderAdapter.decode before the upload: denormalise (x * std + mean), channels last, pad channels, height, width
// Included by ttnn_wan_cpp.cpp inside its anonymous namespace.

#include <cmath>
#include <cstring>

namespace wanhost {

// [B, C, F, H, W] -> [1, B, padded_n, pF*pH*pW*C]; the padding tokens are zeros
inline std::vector<float> patchify_pad(
    const float* x, uint32_t B, uint32_t C, uint32_t F, uint32_t H, uint32_t W, uint32_t pF, uint32_t pH, uint32_t pW,
    uint32_t padded_n) {
  const uint32_t pf = F / pF, ph = H / pH, pw = W / pW, N = pf * ph * pw, I = pF * pH * pW * C;
  if (padded_n < N) throw std::runtime_error("patchify_pad: padded_n is smaller than the number of patches");
  std::vector<float> out(static_cast<size_t>(B) * padded_n * I, 0.0f);
  for (uint32_t b = 0; b < B; ++b)
    for (uint32_t f = 0; f < pf; ++f)
      for (uint32_t h = 0; h < ph; ++h)
        for (uint32_t w = 0; w < pw; ++w) {
          const size_t token = (static_cast<size_t>(f) * ph + h) * pw + w;
          float* dst = out.data() + (static_cast<size_t>(b) * padded_n + token) * I;
          size_t k = 0;
          for (uint32_t a = 0; a < pF; ++a)
            for (uint32_t bb = 0; bb < pH; ++bb)
              for (uint32_t c2 = 0; c2 < pW; ++c2)
                for (uint32_t c = 0; c < C; ++c)
                  dst[k++] = x[((((static_cast<size_t>(b) * C + c) * F + (f * pF + a)) * H + (h * pH + bb)) * W) + (w * pW + c2)];
        }
  return out;
}

// [1, B, N(+padding), pF*pH*pW*C] -> [B, C, F, H, W]
inline std::vector<float> unpatchify(
    const float* x, uint32_t B, uint32_t padded_n, uint32_t C, uint32_t F, uint32_t H, uint32_t W, uint32_t pF, uint32_t pH,
    uint32_t pW) {
  const uint32_t pf = F / pF, ph = H / pH, pw = W / pW, I = pF * pH * pW * C;
  std::vector<float> out(static_cast<size_t>(B) * C * F * H * W);
  for (uint32_t b = 0; b < B; ++b)
    for (uint32_t f = 0; f < pf; ++f)
      for (uint32_t h = 0; h < ph; ++h)
        for (uint32_t w = 0; w < pw; ++w) {
          const size_t token = (static_cast<size_t>(f) * ph + h) * pw + w;
          const float* src = x + (static_cast<size_t>(b) * padded_n + token) * I;
          size_t k = 0;
          for (uint32_t a = 0; a < pF; ++a)
            for (uint32_t bb = 0; bb < pH; ++bb)
              for (uint32_t c2 = 0; c2 < pW; ++c2)
                for (uint32_t c = 0; c < C; ++c)
                  out[((((static_cast<size_t>(b) * C + c) * F + (f * pF + a)) * H + (h * pH + bb)) * W) + (w * pW + c2)] = src[k++];
        }
  return out;
}

// cos and sin tables of WanRotaryPosEmbed for a latent of F x H x W (before patchify), as [1, 1, padded_n, head_dim], zero padded
inline std::pair<std::vector<float>, std::vector<float>> rope_features(
    uint32_t head_dim, uint32_t F, uint32_t H, uint32_t W, uint32_t pF, uint32_t pH, uint32_t pW, uint32_t padded_n,
    double theta = 10000.0) {
  const uint32_t ppf = F / pF, pph = H / pH, ppw = W / pW, N = ppf * pph * ppw;
  if (padded_n < N) throw std::runtime_error("rope_features: padded_n is smaller than the number of patches");
  const uint32_t h_dim = 2 * (head_dim / 6), w_dim = h_dim, t_dim = head_dim - h_dim - w_dim;
  // table[dim_index][position][column]: cos(pos * freq_j) repeated twice per frequency, in float64 then float32
  auto table = [&](uint32_t dim, uint32_t positions, bool is_cos) {
    std::vector<float> t(static_cast<size_t>(positions) * dim);
    for (uint32_t pos = 0; pos < positions; ++pos)
      for (uint32_t j = 0; j < dim / 2; ++j) {
        const double freq = 1.0 / std::pow(theta, static_cast<double>(2 * j) / static_cast<double>(dim));
        const double ang = static_cast<double>(pos) * freq;
        const float v = static_cast<float>(is_cos ? std::cos(ang) : std::sin(ang));
        t[static_cast<size_t>(pos) * dim + 2 * j] = v;
        t[static_cast<size_t>(pos) * dim + 2 * j + 1] = v;
      }
    return t;
  };
  std::pair<std::vector<float>, std::vector<float>> out;
  for (int which = 0; which < 2; ++which) {
    const bool is_cos = which == 0;
    auto tf = table(t_dim, ppf, is_cos), th = table(h_dim, pph, is_cos), tw = table(w_dim, ppw, is_cos);
    std::vector<float> r(static_cast<size_t>(padded_n) * head_dim, 0.0f);
    for (uint32_t f = 0; f < ppf; ++f)
      for (uint32_t h = 0; h < pph; ++h)
        for (uint32_t w = 0; w < ppw; ++w) {
          float* dst = r.data() + ((static_cast<size_t>(f) * pph + h) * ppw + w) * head_dim;
          std::memcpy(dst, tf.data() + static_cast<size_t>(f) * t_dim, t_dim * sizeof(float));
          std::memcpy(dst + t_dim, th.data() + static_cast<size_t>(h) * h_dim, h_dim * sizeof(float));
          std::memcpy(dst + t_dim + h_dim, tw.data() + static_cast<size_t>(w) * w_dim, w_dim * sizeof(float));
        }
    (is_cos ? out.first : out.second) = std::move(r);
  }
  return out;
}

struct VaeInput {
  std::vector<float> data;  // [B, T, Hpad, Wpad, Cpad]
  uint32_t B, T, Hpad, Wpad, Cpad, logical_h, logical_w;
};

// latents [B, C, T, H, W] -> x * std + mean per channel (two float32 roundings like torch), channels last, zero pad of channels (to a multiple of
// `channel_unit`), height (to a multiple of h_factor) and width (to a multiple of w_factor)
inline VaeInput vae_input(
    const float* x, uint32_t B, uint32_t C, uint32_t T, uint32_t H, uint32_t W, const std::vector<float>& mean,
    const std::vector<float>& stdv, uint32_t channel_unit, uint32_t h_factor, uint32_t w_factor) {
  VaeInput r;
  r.B = B;
  r.T = T;
  r.Cpad = (C % channel_unit == 0) ? C : C + (channel_unit - C % channel_unit);
  r.Hpad = H + (h_factor - H % h_factor) % h_factor;
  r.Wpad = W + (w_factor - W % w_factor) % w_factor;
  r.logical_h = H;
  r.logical_w = W;
  r.data.assign(static_cast<size_t>(B) * T * r.Hpad * r.Wpad * r.Cpad, 0.0f);
  for (uint32_t b = 0; b < B; ++b)
    for (uint32_t c = 0; c < C; ++c)
      for (uint32_t t = 0; t < T; ++t)
        for (uint32_t h = 0; h < H; ++h)
          for (uint32_t w = 0; w < W; ++w) {
            const float v = x[((((static_cast<size_t>(b) * C + c) * T + t) * H + h) * W) + w];
            const float scaled = v * stdv[c];  // rounded to float32 before the mean is added, as the two torch ops do
            const float out = scaled + mean[c];
            r.data[((((static_cast<size_t>(b) * T + t) * r.Hpad + h) * r.Wpad + w) * r.Cpad) + c] = out;
          }
  return r;
}

}  // namespace wanhost
