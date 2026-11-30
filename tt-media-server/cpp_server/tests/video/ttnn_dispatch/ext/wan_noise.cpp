// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// torch.manual_seed(seed); torch.randn(shape, dtype=float32) on the CPU, in C++, bit for bit: the Mersenne Twister of torch's default CPU
// generator and the AVX2 Box-Muller fill of ATen/native/cpu/DistributionTemplates.h (blocks of 16, log/sin/cos from torch's avx_mathfun.h,
// the last block of a size that is not a multiple of 16 recomputed from fresh uniforms). Needs AVX2 and FMA. Sizes >= 16 only (small tensors
// take a serial path that is not ported). Checked against torch 2.14 on an AVX2/AVX512 Xeon; a torch build that picks another CPU
// capability for its normal kernel would not match.
#include "wan_noise.hpp"

#include <immintrin.h>

#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

// torch is built with GCC, which fuses the multiplies and adds of these intrinsic sequences into FMAs. This file is compiled with
// -ffp-contract=fast (see CMakeLists.txt) so that clang fuses them the same way; a #pragma cannot do it for intrinsics.
#define CPU_CAPABILITY_AVX2 1
#include "avx_mathfun_torch.h"

namespace wannoise {

std::vector<float> torch_randn_f32(uint64_t seed, uint64_t size) {
  if (size < 16) throw std::runtime_error("torch_randn_f32: sizes below 16 are not ported");
  std::mt19937 gen(static_cast<uint32_t>(seed & 0xffffffffu));
  auto uniform = [&]() -> float {
    const uint32_t v = gen();
    constexpr uint32_t mask = (1u << 24) - 1;
    constexpr double divisor = 1.0 / static_cast<double>(1u << 24);
    const double x = static_cast<double>(v & mask) * divisor;
    return static_cast<float>(x * (1.0 - 0.0) + 0.0);
  };
  std::vector<float> data(size);
  for (uint64_t i = 0; i < size; ++i) data[i] = uniform();

  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 two_pi = _mm256_set1_ps(static_cast<float>(2.0f * 3.14159265358979323846));
  const __m256 minus_two = _mm256_set1_ps(-2.0f);
  const __m256 mean = _mm256_set1_ps(0.0f), stdv = _mm256_set1_ps(1.0f);
  auto fill16 = [&](float* d) {
    const __m256 u1 = _mm256_sub_ps(one, _mm256_loadu_ps(d));
    const __m256 u2 = _mm256_loadu_ps(d + 8);
    const __m256 radius = _mm256_sqrt_ps(_mm256_mul_ps(minus_two, log256_ps(u1)));
    const __m256 theta = _mm256_mul_ps(two_pi, u2);
    __m256 sintheta, costheta;
    sincos256_ps(theta, &sintheta, &costheta);
    const __m256 n1 = _mm256_mul_ps(radius, costheta);
    const __m256 n2 = _mm256_mul_ps(radius, sintheta);
    _mm256_storeu_ps(d, _mm256_fmadd_ps(n1, stdv, mean));
    _mm256_storeu_ps(d + 8, _mm256_fmadd_ps(n2, stdv, mean));
  };
  for (int64_t i = 0; i + 15 < static_cast<int64_t>(size); i += 16) fill16(data.data() + i);
  if (size % 16 != 0) {
    float* tail = data.data() + size - 16;
    for (int i = 0; i < 16; ++i) tail[i] = uniform();
    fill16(tail);
  }
  return data;
}

}  // namespace wannoise
