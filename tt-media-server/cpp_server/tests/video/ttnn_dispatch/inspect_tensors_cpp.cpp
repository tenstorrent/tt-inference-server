// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// Print how C++ creates the benchmark tensors (twin of inspect_tensors_py.py).
#include <iostream>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/device.hpp>
#include <ttnn/distributed/api.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <hostdevcommon/common_values.hpp>
#include <ttnn/types.hpp>

using tt::tt_metal::distributed::MeshDevice;
using tt::tt_metal::distributed::MeshDeviceConfig;
using tt::tt_metal::distributed::MeshShape;

int main() {
  auto mesh = MeshDevice::create(MeshDeviceConfig(MeshShape(2, 4)), DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1,
                               ttnn::device::create_cluster_aware_dispatch_config());
  auto a = ttnn::ones(ttnn::Shape({1, 1, 4096, 4096}), ttnn::DataType::BFLOAT16, ttnn::TILE_LAYOUT, *mesh);
  std::cout << "CPP shape " << a.logical_shape() << " padded " << a.padded_shape() << " dtype " << static_cast<int>(a.dtype())
            << " layout " << static_cast<int>(a.layout()) << "\n";
  std::cout << "CPP memory_config " << a.memory_config() << "\n";
  std::cout << "CPP storage_type " << static_cast<int>(a.storage_type()) << " tile " << a.tensor_spec().tile().get_height() << "x"
            << a.tensor_spec().tile().get_width() << "\n";
  const auto g = mesh->compute_with_storage_grid_size();
  const auto d = mesh->dram_grid_size();
  std::cout << "CPP grid " << g.x << "x" << g.y << " dram " << d.x << "x" << d.y << "\n";
  mesh->close();
  return 0;
}
