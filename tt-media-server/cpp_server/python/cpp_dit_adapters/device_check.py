# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Deep canary probe: a small computation on every chip of the mesh.

Each chip gets its own 32x32 bfloat16 tile, doubles it on the device, and the
host reads every result back and checks it. That proves, per chip, the
host-to-device write, a compute kernel run and the device-to-host read. The
values change on every call, so a chip that did not run (stale memory) cannot
pass. It does not exercise the links between chips (no collective). On a mesh
across hosts every rank runs it with the same seed and checks its own chips.

A wrong value or a ttnn error raises; a hung device does not return, and the
canary monitor's deep-probe timeout turns that into a miss. The first call
compiles the add kernel (about a second); later calls hit the program cache and
take milliseconds. Must run on the thread that runs the model, never next to a
request.
"""

from __future__ import annotations

import itertools

_calls = itertools.count(1)


def _expected_and_input(num_chips: int, base: int):
    import torch

    # Integers up to 256 are exact in bfloat16, and so are even ones up to
    # 512: inputs are below 132 (base < 100, up to 32 chips), results even.
    values = torch.arange(num_chips, dtype=torch.float32) + float(base)
    host = values.reshape(num_chips, 1, 1, 1).expand(num_chips, 1, 32, 32)
    host = host.to(torch.bfloat16).contiguous()
    return host, host.float() * 2


def wrong_chips(results: dict, expected) -> list[int]:
    """Indices of the chips (of those read) whose tile differs from the expected one.
    `results` maps a chip's index in the mesh to its tile. A chip returns its shard
    with the leading dimension kept, (1, 1, 32, 32), so tiles are compared by value in
    the expected shape; a tile with a different number of values is wrong."""
    import torch

    def same(tile, want) -> bool:
        if tile.numel() != want.numel():
            return False
        return torch.equal(tile.reshape(want.shape).float(), want)

    return sorted(
        chip for chip, tile in results.items() if not same(tile, expected[chip])
    )


def _mesh_size(mesh_device) -> int:
    shape = getattr(mesh_device, "shape", None)
    if shape is not None and hasattr(shape, "mesh_size"):
        return int(shape.mesh_size())
    return int(mesh_device.get_num_devices())


def _local_tiles(mesh_device, tensor) -> dict:
    """The tiles of the chips this process can read: all of them on one host,
    only this rank's chips on a mesh across hosts (as tt_dit's
    local_device_to_torch does)."""
    import ttnn

    view = mesh_device.get_view() if ttnn.using_distributed_env() else None
    coords = list(tensor.tensor_topology().mesh_coords())
    device_tensors = ttnn.get_device_tensors(tensor)
    return {
        index: ttnn.to_torch(device_tensor)
        for index, (coord, device_tensor) in enumerate(zip(coords, device_tensors))
        if view is None or view.is_local(coord)
    }


def check_mesh_compute(mesh_device, seed: int | None = None) -> int:
    """Run the check on `mesh_device` and return how many chips this process
    checked; raise RuntimeError on a wrong result.

    On a mesh across hosts every rank must call it with the same `seed` (the
    input of all chips depends on it), and each rank checks its own chips."""
    import ttnn

    num_chips = _mesh_size(mesh_device)
    base = (next(_calls) if seed is None else int(seed)) % 100
    host, expected = _expected_and_input(num_chips, base)
    tile = ttnn.from_torch(
        host,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
    )
    try:
        doubled = ttnn.add(tile, tile)
        try:
            results = _local_tiles(mesh_device, doubled)
        finally:
            ttnn.deallocate(doubled)
    finally:
        ttnn.deallocate(tile)
    if not results:
        raise RuntimeError("device check: no chip of this process was found")
    bad = wrong_chips(results, expected)
    if bad:
        raise RuntimeError(
            f"device check: wrong result on chip(s) {bad} of {num_chips}"
        )
    return len(results)
