# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Print how Python creates the benchmark tensors (twin of inspect_tensors_cpp.cpp)."""
import ttnn

mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 4))
try:
    a = ttnn.ones((1, 1, 4096, 4096), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
    print("PY shape", a.shape, "dtype", a.dtype, "layout", a.layout, "tile", a.tile)
    print("PY memory_config", a.memory_config())
    print("PY is_sharded", a.is_sharded(), "storage", a.storage_type())
    print("PY num devices", len(ttnn.get_device_tensors(a)))
    print("PY grid", mesh.compute_with_storage_grid_size(), "dram", mesh.dram_grid_size())
finally:
    ttnn.close_mesh_device(mesh)
