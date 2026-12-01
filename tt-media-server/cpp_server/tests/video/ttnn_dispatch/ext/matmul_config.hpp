// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// get_matmul_config of tt_dit's utils/matmul.py in C++, for the call the Wan2.2 block makes: no default block size, no
// heuristic and no nearest-blocking (use_heuristic False, num_k_shards -1). Same algorithm:
//   1. the exact (M, K, N) entry of the table of the core grid;
//   2. otherwise the entry of the same (K, N) whose M puts the same number of M tiles on each core (nearest M wins ties);
//   3. otherwise 8x8x8 with subblock 2x2, the M and N blocks cut to the subblock when there are fewer tiles than a block.
// The tables are generated from the Python module (gen_matmul_tables.py).

#pragma once

#include <cstdint>
#include <cstdlib>

#include "matmul_tables.hpp"

namespace wanblocks {

struct MatmulBlocking {
  uint32_t bm = 8, bk = 8, bn = 8, sh = 2, sw = 2;
  bool from_table = false;
};

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

inline MatmulBlocking lookup_matmul_blocking(uint32_t M, uint32_t K, uint32_t N, uint32_t grid_x, uint32_t grid_y) {
  MatmulBlocking out;
  const MatmulTableRow* best = nullptr;
  bool grid_known = false;
  const uint32_t target = grid_x ? ceil_div(ceil_div(M, 32), grid_x) : 0;
  for (const auto& r : kMatmulTable) {
    if (r.gx != grid_x || r.gy != grid_y) continue;
    grid_known = true;
    if (r.k != K || r.n != N) continue;
    if (r.m == M) {  // exact
      return {r.bm, r.bk, r.bn, r.sh, r.sw, true};
    }
    if (ceil_div(ceil_div(r.m, 32), grid_x) == target) {
      if (best == nullptr || std::abs(static_cast<int64_t>(r.m) - M) < std::abs(static_cast<int64_t>(best->m) - M)) best = &r;
    }
  }
  if (best != nullptr) return {best->bm, best->bk, best->bn, best->sh, best->sw, true};
  (void)grid_known;
  // unknown shape: 8x8x8 with a 2x2 subblock, cut to the subblock when there are fewer tiles than a block
  if (ceil_div(M, 32) < out.bm) out.bm = out.sh;
  if (ceil_div(N, 32) < out.bn) out.bn = out.sw;
  return out;
}

inline ttnn::experimental::prim::MinimalMatmulConfig get_matmul_config(
    uint32_t M, uint32_t K, uint32_t N, uint32_t grid_x, uint32_t grid_y) {
  const auto b = lookup_matmul_blocking(M, K, N, grid_x, grid_y);
  ttnn::experimental::prim::MinimalMatmulConfig cfg;
  cfg.M_block_size = b.bm;
  cfg.K_block_size = b.bk;
  cfg.N_block_size = b.bn;
  cfg.subblock_h = b.sh;
  cfg.subblock_w = b.sw;
  cfg.compute_with_storage_grid_size = tt::tt_metal::CoreCoord{grid_x, grid_y};
  return cfg;
}

}  // namespace wanblocks
