// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// Host cost of one ttnn operation call from C++ (the same cases as micro_py.py).
// See micro_py.py for what host_us and total_us mean.

#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/layernorm/layernorm.hpp>
#include <hostdevcommon/common_values.hpp>
#include <ttnn/types.hpp>

using tt::tt_metal::distributed::MeshDevice;
using tt::tt_metal::distributed::MeshDeviceConfig;
using tt::tt_metal::distributed::MeshShape;

namespace {

struct Case {
  const char* name;
  std::vector<uint32_t> shape_a;
  std::vector<uint32_t> shape_b;  // empty: same as a
  int n;
};

using Clock = std::chrono::steady_clock;

double microseconds(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration<double, std::micro>(to - from).count();
}

}  // namespace

int main(int argc, char** argv) {
  int repeat = 3;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--repeat") == 0) repeat = std::atoi(argv[i + 1]);
  }
  const std::vector<Case> cases = {
      {"add_tiny", {1, 1, 32, 32}, {}, 3000},
      {"multiply_tiny", {1, 1, 32, 32}, {}, 3000},
      {"layer_norm_tiny", {1, 1, 32, 1024}, {}, 3000},
      {"matmul_tiny", {1, 1, 32, 32}, {1, 1, 32, 32}, 3000},
      {"matmul_1k", {1, 1, 1024, 1024}, {1, 1, 1024, 1024}, 1000},
      {"add_4k", {1, 1, 4096, 4096}, {}, 300},
      {"matmul_4k", {1, 1, 4096, 4096}, {1, 1, 4096, 4096}, 100},
  };

  auto mesh = MeshDevice::create(MeshDeviceConfig(MeshShape(2, 4)), DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1,
                               ttnn::device::create_cluster_aware_dispatch_config());
  for (const auto& c : cases) {
    auto make = [&](const std::vector<uint32_t>& shape) {
      return ttnn::ones(ttnn::Shape(shape), ttnn::DataType::BFLOAT16, ttnn::TILE_LAYOUT, *mesh);
    };
    const auto a = make(c.shape_a);
    const auto b = make(c.shape_b.empty() ? c.shape_a : c.shape_b);
    const std::string name = c.name;
    std::function<ttnn::Tensor()> fn;
    if (name.rfind("add", 0) == 0) {
      fn = [&] { return ttnn::add(a, b); };
    } else if (name.rfind("multiply", 0) == 0) {
      fn = [&] { return ttnn::multiply(a, b); };
    } else if (name.rfind("layer_norm", 0) == 0) {
      fn = [&] { return ttnn::layer_norm(a, 1e-5f); };
    } else {
      fn = [&] { return ttnn::matmul(a, b); };
    }
    for (int i = 0; i < 20; ++i) fn();  // compile
    mesh->mesh_command_queue().finish();
    for (int rep = 0; rep < repeat; ++rep) {
      const auto t0 = Clock::now();
      for (int i = 0; i < c.n; ++i) {
        auto out = fn();
      }
      const auto t1 = Clock::now();
      mesh->mesh_command_queue().finish();
      const auto t2 = Clock::now();
      std::printf("{\"case\": \"%s\", \"rep\": %d, \"n\": %d, \"host_us\": %.3f, \"total_us\": %.3f}\n", c.name, rep, c.n,
                  microseconds(t0, t1) / c.n, microseconds(t0, t2) / c.n);
      std::fflush(stdout);
    }
  }
  mesh->close();
  return 0;
}
