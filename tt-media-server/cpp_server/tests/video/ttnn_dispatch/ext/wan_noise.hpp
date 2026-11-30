// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// torch.manual_seed(seed); torch.randn(shape, dtype=float32) on the CPU, in C++, bit for bit (see wan_noise.cpp).
#pragma once

#include <cstdint>
#include <vector>

namespace wannoise {

// sizes >= 16 only; needs AVX2 and FMA
std::vector<float> torch_randn_f32(uint64_t seed, uint64_t size);

}  // namespace wannoise
