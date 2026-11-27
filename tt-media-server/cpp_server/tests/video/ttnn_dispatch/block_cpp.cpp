// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// One Wan2.2 transformer block's op sequence from C++ (twin of block_py.py, same shapes and op order).
// Random (all-ones) weights, no CCL: it measures the host cost of the block's own ops with real sizes.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/transformer/nlp_create_qkv_heads/nlp_create_qkv_heads.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/layernorm/layernorm.hpp>
#include <ttnn/operations/transformer/concatenate_heads/concatenate_heads.hpp>
#include <ttnn/operations/transformer/sdpa/sdpa.hpp>
#include <ttnn/types.hpp>

using tt::tt_metal::distributed::MeshDevice;
using tt::tt_metal::distributed::MeshDeviceConfig;
using tt::tt_metal::distributed::MeshShape;
using Clock = std::chrono::steady_clock;

namespace {
constexpr uint32_t N = 16384, D_FULL = 5120, D = 1280, HEADS = 10, HD = 128, FFN = 3456, L = 512;

struct Weights {
  ttnn::Tensor x, x_full, prompt, w_qkv, w_out, w_q2, w_kv2, w_ff1, w_ff2, scale, shift, gate;
};

Weights build(MeshDevice& mesh) {
  auto t = [&](std::vector<uint32_t> shape) {
    return ttnn::ones(ttnn::Shape(shape), ttnn::DataType::BFLOAT16, ttnn::TILE_LAYOUT, mesh);
  };
  return Weights{t({1, 1, N, D}),      t({1, 1, N, D_FULL}),    t({1, 1, L, D_FULL}), t({1, 1, D_FULL, 3 * D}),
                 t({1, 1, D, D}),      t({1, 1, D_FULL, D}),    t({1, 1, D_FULL, 2 * D}), t({1, 1, D_FULL, FFN}),
                 t({1, 1, FFN, D}),    t({1, 1, 1, D}),         t({1, 1, 1, D}),      t({1, 1, 1, D})};
}

ttnn::Tensor block(const Weights& w) {
  auto x = w.x;
  // norm1 + modulation
  auto n1 = ttnn::layer_norm(x, 1e-6f);
  n1 = ttnn::add(ttnn::multiply(n1, w.scale), w.shift);
  // self attention
  auto qkv = ttnn::matmul(w.x_full, w.w_qkv);
  auto [q, k, v] = ttnn::experimental::nlp_create_qkv_heads(qkv, std::nullopt, HEADS, HEADS, false);
  auto a = ttnn::transformer::scaled_dot_product_attention(q, k, v, std::nullopt, false);
  a = ttnn::transformer::concatenate_heads(a);
  a = ttnn::matmul(a, w.w_out);
  x = ttnn::addcmul(x, a, w.gate);
  // cross attention
  auto n2 = ttnn::layer_norm(x, 1e-6f);
  auto q2 = ttnn::matmul(w.x_full, w.w_q2);
  auto kv2 = ttnn::matmul(w.prompt, w.w_kv2);
  q2 = ttnn::reshape(q2, ttnn::Shape({1, N, HEADS, HD}));
  q2 = ttnn::transpose(q2, 1, 2);
  kv2 = ttnn::reshape(kv2, ttnn::Shape({1, L, 2 * HEADS, HD}));
  kv2 = ttnn::transpose(kv2, 1, 2);
  auto k2 = ttnn::slice(kv2, ttsl::SmallVector<uint32_t>{0, 0, 0, 0}, ttsl::SmallVector<uint32_t>{1, HEADS, L, HD},
                        ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
  auto v2 = ttnn::slice(kv2, ttsl::SmallVector<uint32_t>{0, HEADS, 0, 0}, ttsl::SmallVector<uint32_t>{1, 2 * HEADS, L, HD},
                        ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
  auto a2 = ttnn::transformer::scaled_dot_product_attention(q2, k2, v2, std::nullopt, false);
  a2 = ttnn::transformer::concatenate_heads(a2);
  a2 = ttnn::matmul(a2, w.w_out);
  x = ttnn::add(x, ttnn::reshape(a2, ttnn::Shape({1, 1, N, D})));
  // FFN
  auto n3 = ttnn::layer_norm(x, 1e-6f);
  n3 = ttnn::add(ttnn::multiply(n3, w.scale), w.shift);
  auto h = ttnn::matmul(w.x_full, w.w_ff1);
  h = ttnn::gelu(h);
  h = ttnn::matmul(h, w.w_ff2);
  return ttnn::addcmul(x, h, w.gate);
}
}  // namespace

int main(int argc, char** argv) {
  int blocks = 40, repeat = 3;
  for (int i = 1; i + 1 < argc; ++i) {
    if (!std::strcmp(argv[i], "--blocks")) blocks = std::atoi(argv[i + 1]);
    if (!std::strcmp(argv[i], "--repeat")) repeat = std::atoi(argv[i + 1]);
  }
  auto mesh = MeshDevice::create(MeshDeviceConfig(MeshShape(2, 4)), DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1,
                               ttnn::device::create_cluster_aware_dispatch_config());
  const auto w = build(*mesh);
  for (int i = 0; i < 2; ++i) block(w);  // compile
  mesh->mesh_command_queue().finish();
  for (int rep = 0; rep < repeat; ++rep) {
    const auto t0 = Clock::now();
    for (int i = 0; i < blocks; ++i) {
      auto out = block(w);
    }
    const auto t1 = Clock::now();
    mesh->mesh_command_queue().finish();
    const auto t2 = Clock::now();
    auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::printf("{\"rep\": %d, \"blocks\": %d, \"host_ms_per_block\": %.4f, \"total_ms_per_block\": %.4f}\n", rep, blocks,
                ms(t0, t1) / blocks, ms(t0, t2) / blocks);
    std::fflush(stdout);
  }
  mesh->close();
  return 0;
}
