// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// The configuration functions of tt_dit's utils/matmul.py, utils/agmm_rules.py and utils/mmrs_rules.py that the Ring (galaxy) path of the Wan2.2
// block needs, in C++: get_agmm_config (with the v3 rules and _ring_safe_k_block), get_fused_mmrs_config (with the v2.3 rules and
// FusedMMRSConfig.get_params), get_fabric_agmm_config and agmm_worker_grid. Pure arithmetic and table lookups, no device; tested against the
// Python functions in test_galaxy_configs.py. `is_blackhole` is passed in (Python reads it from the device architecture).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "matmul_config.hpp"

namespace wanblocks {

struct Pair {
  uint32_t a = 0, b = 0;
};

inline int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// ---------------------------------------------------------------------------------------------------------------- agmm_rules.py
namespace agmm {
constexpr int TILE = 32, MN_MIN = 2, MN_MAX = 16, K_MIN = 2, L1_BUDGET_KB = 1400;

inline int estimate_l1_kb(int m, int k, int n, bool addcmul) {
  int kb = 2 * m * k * 2 + 2 * k * n * 2 + 2 * m * n * 2 + m * n * 4 + n * 2;
  if (addcmul) kb += m * n * 2 + n * 2;
  return kb;
}

inline std::vector<int> k_candidates(int k_per_device_tiles) {
  std::vector<int> out;
  for (int d = K_MIN; d <= k_per_device_tiles; ++d)
    if (k_per_device_tiles % d == 0) out.push_back(d);
  return out;
}

inline std::set<int> mn_candidates(int per_core_tiles) {
  std::set<int> s;
  for (int e = MN_MIN; e <= MN_MAX; e += 2) s.insert(e);
  for (int d = MN_MIN; d <= MN_MAX; ++d)
    if (per_core_tiles % d == 0) s.insert(d);
  return s;
}

inline Pair pick_subblock(int m, int n) {
  const int max_dest = 4;
  if (m % 2 == 0 && n % 2 == 0) return {2, 2};
  Pair best{1, 1};
  int best_product = 1;
  for (int h = 1; h <= std::min(m, max_dest); ++h) {
    if (m % h) continue;
    for (int w = 1; w <= std::min(n, max_dest); ++w) {
      if (n % w) continue;
      if (h * w <= max_dest && h * w > best_product) {
        best = {static_cast<uint32_t>(h), static_cast<uint32_t>(w)};
        best_product = h * w;
      }
    }
  }
  return best;
}

struct Layout {
  uint32_t gx, gy;
  bool transposed;
};

inline Layout pick_layout(int64_t M, int64_t N, uint32_t gx, uint32_t gy, bool fuse_swiglu) {
  const int64_t m_tiles = cdiv(M, TILE), n_tiles = cdiv(N, TILE);
  const uint32_t fw_x = gx, fw_y = gy - 1;      // muxes on the free bottom row
  const uint32_t nw_x = gx - 1, nw_y = gy;      // muxes in the free last column
  if (M > N) return {fw_x, fw_y, true};
  if (m_tiles <= 20 && n_tiles >= 100) return {fw_x, fw_y, false};
  const int64_t score_narrow = cdiv(m_tiles, nw_y) * cdiv(n_tiles, nw_x);
  const int64_t score_wide = cdiv(m_tiles, fw_y) * cdiv(n_tiles, fw_x);
  const double tie = fuse_swiglu ? 1.15 : 1.02;
  if (static_cast<double>(score_wide) <= tie * static_cast<double>(score_narrow)) return {fw_x, fw_y, false};
  return {nw_x, nw_y, false};
}

inline std::vector<int> n_candidates(int per_core_n, bool fuse_swiglu) {
  std::vector<int> out;
  for (int j = 1; j <= per_core_n; ++j) {
    std::vector<int> group;
    for (int n = 2; n <= std::min(per_core_n, MN_MAX); ++n) {
      if (cdiv(per_core_n, n) == j && (j == 1 || per_core_n - (j - 1) * n >= cdiv(n, 2)) && !(fuse_swiglu && n % 2))
        group.push_back(n);
    }
    std::stable_sort(group.begin(), group.end(), [](int x, int y) {
      if ((x % 2) != (y % 2)) return (x % 2) < (y % 2);
      return x > y;
    });
    out.insert(out.end(), group.begin(), group.end());
  }
  return out;
}

// returns 0 for None
inline int m_search(int per_core_m, int k_blk, int n_blk, const std::set<int>& m_univ, int demand, bool addcmul, int budget) {
  if (per_core_m <= 2) return estimate_l1_kb(2, k_blk, n_blk, addcmul) <= budget ? 2 : 0;
  int i = per_core_m <= 6 ? 1 : 2;
  while (i <= per_core_m) {
    int m = std::max<int>(2, static_cast<int>(cdiv(per_core_m, i)));
    if (m % 2 && per_core_m % m != 0 && m + 1 <= MN_MAX && cdiv(per_core_m, m + 1) == i &&
        static_cast<double>(cdiv(per_core_m, m + 1) * (m + 1)) <= 1.25 * per_core_m)
      m += 1;
    if (m <= 10 && m_univ.count(m) && estimate_l1_kb(m, k_blk, n_blk, addcmul) <= budget) return m >= demand ? m : 0;
    if (!m_univ.count(m) || m > 10) {
      std::vector<int> ds;
      for (int d : m_univ)
        if (per_core_m % d == 0 && d >= 2 && d <= 10) ds.push_back(d);
      std::sort(ds.rbegin(), ds.rend());
      for (int d : ds)
        if (d >= std::max(demand, 6) && estimate_l1_kb(d, k_blk, n_blk, addcmul) <= budget) return d;
    }
    ++i;
  }
  return 0;
}

struct Blocks {
  int m, k, n;
  Pair sub;
};

inline std::optional<Blocks> pick_blocks(int per_core_m, int per_core_n, int k_per_device_tiles, bool fuse_swiglu, bool addcmul, int budget) {
  std::vector<int> kc;
  for (int d : k_candidates(k_per_device_tiles))
    if (d >= 6 && d <= 8) kc.push_back(d);
  if (kc.empty()) return std::nullopt;
  const int k_blk = *std::max_element(kc.begin(), kc.end());
  const auto m_univ = mn_candidates(per_core_m);
  const auto n_univ = mn_candidates(per_core_n);
  std::vector<int> ncs;
  for (int n : n_candidates(per_core_n, fuse_swiglu))
    if (n_univ.count(n)) ncs.push_back(n);
  for (bool relax : {false, true}) {
    for (int n_blk : ncs) {
      const int demand = relax ? 2 : std::min(n_blk >= per_core_n ? 3 : 6, per_core_m);
      const int m_blk = m_search(per_core_m, k_blk, n_blk, m_univ, demand, addcmul, budget);
      if (m_blk) return Blocks{m_blk, k_blk, n_blk, pick_subblock(m_blk, n_blk)};
    }
  }
  return std::nullopt;
}

struct V3 {
  uint32_t gx, gy;
  bool transposed;
  int m, k, n;
  Pair sub;
};

inline std::optional<V3> pick_v3(int64_t M, int64_t K, int64_t N, uint32_t cluster, uint32_t fx, uint32_t fy, bool fuse_swiglu, bool addcmul) {
  if (K % TILE) return std::nullopt;
  const int64_t k_tiles = K / TILE;
  if (k_tiles % cluster) return std::nullopt;
  const auto lay = pick_layout(M, N, fx, fy, fuse_swiglu);
  const int64_t m_tiles = cdiv(M, TILE), n_tiles = cdiv(N, TILE);
  const int per_core_m = static_cast<int>(cdiv(m_tiles, lay.transposed ? lay.gx : lay.gy));
  const int per_core_n = static_cast<int>(cdiv(n_tiles, lay.transposed ? lay.gy : lay.gx));
  const auto b = pick_blocks(per_core_m, per_core_n, static_cast<int>(k_tiles / cluster), fuse_swiglu, addcmul, L1_BUDGET_KB);
  if (!b) return std::nullopt;
  return V3{lay.gx, lay.gy, lay.transposed, b->m, b->k, b->n, b->sub};
}
}  // namespace agmm

// ---------------------------------------------------------------------------------------------------------------- mmrs_rules.py
namespace mmrs {
constexpr int TILE = 32, MAX_K_CHUNKS = 28, K_MIN = 2, K_MAX = 16, WIDE_N_PCM = 24, L1_BUDGET_KB = 1400;

inline int estimate_l1_kb(int m, int k, int n) {
  return 2 * m * k * 2 + 2 * k * n * 2 + 2 * m * n * 2 + m * n * 4 + n * 2 + m * n * 2 + n * 2;
}

inline Pair pick_subblock(int m, int n) {
  if (m % 2 == 0 && n % 2 == 0) return {2, 2};
  Pair best{1, 1};
  int best_product = 1;
  for (int h = 1; h <= std::min(m, 4); ++h) {
    if (m % h) continue;
    for (int w = 1; w <= std::min(n, 4); ++w) {
      if (n % w) continue;
      if (h * w <= 4 && h * w > best_product) {
        best = {static_cast<uint32_t>(h), static_cast<uint32_t>(w)};
        best_product = h * w;
      }
    }
  }
  return best;
}

struct V23 {
  uint32_t mm_x = 12, mm_y = 8;
  int m, k, n;
  Pair sub;
};

inline std::optional<V23> pick_v23(int64_t M, int64_t K, int64_t N, uint32_t fx, uint32_t fy) {
  if (fx != 12 || fy != 10) return std::nullopt;
  if (K % TILE || N % TILE) return std::nullopt;
  const int64_t m_tiles = cdiv(M, TILE), k_tiles = K / TILE, n_tiles = N / TILE;
  const int64_t pc_m = M > N ? cdiv(m_tiles, 12) : cdiv(m_tiles, 8);
  int m_blk = static_cast<int>(std::max<int64_t>(2, std::min<int64_t>(6, cdiv(pc_m, 2))));
  if (m_blk % 2) m_blk = std::min(6, m_blk + 1);
  std::vector<int> divs;
  for (int d = K_MIN; d <= K_MAX; ++d)
    if (k_tiles % d == 0) divs.push_back(d);
  if (divs.empty()) return std::nullopt;
  int k_blk = divs.back();
  for (int d : divs)
    if (k_tiles / d <= MAX_K_CHUNKS) {
      k_blk = d;
      break;
    }
  int n_blk;
  if (n_tiles <= 128) {
    if (pc_m < WIDE_N_PCM) {
      n_blk = 6;
    } else {
      n_blk = 16;
      while (estimate_l1_kb(m_blk, k_blk, n_blk) > L1_BUDGET_KB) {
        int lower = 0;
        for (int d : divs)
          if (d < k_blk) lower = d;
        if (!lower) break;
        k_blk = lower;
      }
    }
  } else {
    n_blk = 8;
  }
  V23 v;
  v.m = m_blk;
  v.k = k_blk;
  v.n = n_blk;
  v.sub = pick_subblock(m_blk, n_blk);
  return v;
}
}  // namespace mmrs

// ------------------------------------------------------------------------------------------------------------------ matmul.py
using MmConfig = ttnn::experimental::prim::MinimalMatmulConfig;

inline MmConfig make_mm_config(uint32_t m, uint32_t k, uint32_t n, uint32_t sh, uint32_t sw, uint32_t gx, uint32_t gy) {
  MmConfig c;
  c.M_block_size = m;
  c.K_block_size = k;
  c.N_block_size = n;
  c.subblock_h = sh;
  c.subblock_w = sw;
  c.compute_with_storage_grid_size = tt::tt_metal::CoreCoord{gx, gy};
  return c;
}

inline Pair agmm_worker_grid(uint32_t fx, uint32_t fy, bool transpose, uint32_t num_links) {
  uint32_t gx = transpose ? fx : fx - 1, gy = transpose ? fy - 1 : fy;
  if (!num_links) return {gx, gy};
  uint32_t axis = transpose ? gx : gy;
  while (axis > num_links && cdiv(axis, cdiv(axis, num_links)) != num_links) --axis;
  return transpose ? Pair{axis, gy} : Pair{gx, axis};
}

// _same_m_per_core_match as a predicate, with M parallelised over `m_cores`
inline bool same_m_per_core_hit(uint32_t M, uint32_t K, uint32_t N, uint32_t gx, uint32_t gy, uint32_t m_cores) {
  if (!m_cores) return false;
  const int64_t target = cdiv(cdiv(M, 32), m_cores);
  for (const auto& r : kMatmulTable) {
    if (r.gx != gx || r.gy != gy || r.k != K || r.n != N || r.m == M) continue;
    if (cdiv(cdiv(r.m, 32), m_cores) == target) return true;
  }
  return false;
}

inline bool exact_table_hit(uint32_t M, uint32_t K, uint32_t N, uint32_t gx, uint32_t gy) {
  for (const auto& r : kMatmulTable)
    if (r.gx == gx && r.gy == gy && r.m == M && r.k == K && r.n == N) return true;
  return false;
}

struct AgmmChoice {
  Pair grid;
  MmConfig config;
  uint32_t workers;
};

inline MmConfig ring_safe_k_block(const MmConfig& c, uint32_t K, uint32_t cluster) {
  const int64_t k_tiles_per_device = K / 32 / std::max<uint32_t>(cluster, 1);
  const int64_t k_block = c.K_block_size;
  if (k_tiles_per_device <= 0 || k_tiles_per_device % k_block == 0) return c;
  int64_t safe = 1;
  for (int64_t d = 1; d <= std::min(k_block, k_tiles_per_device); ++d)
    if (k_tiles_per_device % d == 0) safe = d;
  MmConfig out = c;
  out.K_block_size = static_cast<uint32_t>(safe);
  return out;
}

// get_agmm_config for the call the Wan block makes: no explicit core_grid, default_block_size or heuristic.
inline AgmmChoice get_agmm_config(uint32_t M, uint32_t K, uint32_t N, uint32_t fx, uint32_t fy, uint32_t cluster, uint32_t num_links,
                                  bool fuse_swiglu, bool use_addcmul, bool force_transpose, bool is_blackhole) {
  const bool transpose = force_transpose || M > N;
  const Pair lg = agmm_worker_grid(fx, fy, transpose, num_links);
  const uint32_t legacy_workers = static_cast<uint32_t>(cdiv(transpose ? lg.a : lg.b, num_links));
  const uint32_t m_cores = transpose ? lg.a : lg.b;
  const bool table_hit = exact_table_hit(M, K, N, lg.a, lg.b) || same_m_per_core_hit(M, K, N, lg.a, lg.b, m_cores);
  if (table_hit) return {lg, get_matmul_config(M, K, N, lg.a, lg.b), legacy_workers};
  std::optional<agmm::V3> v3;
  if (is_blackhole && transpose == (M > N)) v3 = agmm::pick_v3(M, K, N, cluster, fx, fy, fuse_swiglu, use_addcmul);
  if (!v3) {
    auto c = ring_safe_k_block(get_matmul_config(M, K, N, lg.a, lg.b), K, cluster);
    return {lg, c, legacy_workers};
  }
  const auto c = make_mm_config(v3->m, v3->k, v3->n, v3->sub.a, v3->sub.b, v3->gx, v3->gy);
  const uint32_t in0_axis = v3->transposed ? v3->gx : v3->gy;
  return {Pair{v3->gx, v3->gy}, c, static_cast<uint32_t>(cdiv(in0_axis, num_links))};
}

// ---- fused matmul + reduce-scatter
struct FusedMmrs {
  uint32_t gx, gy, m, k, n, sh, sw;
  int32_t num_buffers = -1;  // -1: None
  uint32_t chunk_width = 1;
  int32_t workers = -1;  // -1: None
  int32_t window = 2;    // -1: None
};

struct FusedMmrsParams {
  uint32_t rs_offset_x, rs_offset_y, num_links;
  MmConfig config;
  int32_t num_buffers;  // -1: None
  uint32_t chunk_width;
  uint32_t workers;
  int32_t window;  // -1: None
};

inline FusedMmrs default_fused_mmrs(bool is_blackhole) {
  return is_blackhole ? FusedMmrs{12, 8, 8, 4, 8, 2, 1, -1, 1, -1, 2} : FusedMmrs{8, 7, 2, 8, 8, 1, 1, -1, 1, -1, 2};
}

inline std::optional<FusedMmrs> resolve_fused_mmrs(uint32_t M, uint32_t K, uint32_t N, uint32_t dx, uint32_t dy, bool is_blackhole) {
  for (const auto& r : kMmrsTable)
    if (r.dx == dx && r.dy == dy && r.M == M && r.K == K && r.N == N)
      return FusedMmrs{r.gx, r.gy, r.m, r.k, r.n, r.sh, r.sw, -1, 1, r.workers, 2};
  if (is_blackhole && M % 32 == 0) {
    if (const auto v = mmrs::pick_v23(M, K, N, dx, dy))
      return FusedMmrs{v->mm_x, v->mm_y, static_cast<uint32_t>(v->m), static_cast<uint32_t>(v->k), static_cast<uint32_t>(v->n), v->sub.a, v->sub.b, -1, 1, -1, 2};
  }
  return std::nullopt;
}

// get_fused_mmrs_config(M, K, N, device_core_grid, num_links) = resolve (or the default) + FusedMMRSConfig.get_params(core_grid, num_links, M=M)
inline FusedMmrsParams get_fused_mmrs_params(uint32_t M, uint32_t K, uint32_t N, uint32_t dx, uint32_t dy, uint32_t num_links, bool is_blackhole) {
  const FusedMmrs c = resolve_fused_mmrs(M, K, N, dx, dy, is_blackhole).value_or(default_fused_mmrs(is_blackhole));
  int32_t window = c.window;
  if (window >= 0) {
    const int64_t mt_per_core = cdiv(cdiv(M, 32), c.gy);
    const int64_t blocks_per_core = cdiv(mt_per_core, c.m);
    window = blocks_per_core <= 1 ? -1 : static_cast<int32_t>(std::min<int64_t>(window, blocks_per_core));
  }
  int64_t workers;
  if (c.workers >= 0) {
    workers = c.workers;
  } else {
    const int64_t capacity = static_cast<int64_t>(dy - c.gy) * dx;
    const int64_t d = 2 * static_cast<int64_t>(num_links);
    workers = (capacity >= 0 ? capacity / d : -((-capacity + d - 1) / d)) - 1;  // Python floor division
  }
  if (workers < 1) throw std::runtime_error("fused MM/RS would run fewer than one reduce-scatter worker per link: give the config an explicit worker count");
  return {0, c.gy, num_links, make_mm_config(c.m, c.k, c.n, c.sh, c.sw, c.gx, c.gy), c.num_buffers, c.chunk_width, static_cast<uint32_t>(workers), window};
}

// get_matmul_core_grid: the compute grid, clamped to 11x10 on a Blackhole galaxy (power constraint)
inline tt::tt_metal::CoreCoord matmul_core_grid(const ttnn::MeshDevice& mesh) {
  auto g = mesh.compute_with_storage_grid_size();
  if (mesh.arch() == tt::ARCH::BLACKHOLE && mesh.num_devices() >= 32)
    g = tt::tt_metal::CoreCoord{std::min<size_t>(g.x, 11), std::min<size_t>(g.y, 10)};
  return g;
}

// ---- fabric-bound strided all-gather matmul
struct FabricAgmm {
  uint32_t mm_x, mm_y, ag_off_x, ag_off_y, m, k, n, sh, sw, workers, buffers;
};

inline std::optional<FabricAgmm> get_fabric_agmm_config(int64_t M, int64_t K, int64_t N, int64_t chunks, uint32_t dx, uint32_t dy) {
  if (const char* e = std::getenv("DISABLE_FABRIC_AGMM"); e && (std::string(e) == "1" || std::string(e) == "true" || std::string(e) == "True"))
    return std::nullopt;
  const FabricTableRow* hit = nullptr;
  for (const auto& r : kFabricTable)
    if (r.dx == dx && r.dy == dy && r.M == M && r.K == K && r.N == N && r.chunks == chunks) hit = &r;
  if (!hit && M != -1)
    for (const auto& r : kFabricTable)
      if (r.dx == dx && r.dy == dy && r.M == -1 && r.K == K && r.N == N && r.chunks == chunks) hit = &r;
  if (!hit) return std::nullopt;
  return FabricAgmm{hit->mm_x, hit->mm_y, hit->ag_off_x, hit->ag_off_y, static_cast<uint32_t>(hit->m), static_cast<uint32_t>(hit->k), static_cast<uint32_t>(hit->n), hit->sh, hit->sw, hit->workers, hit->buffers};
}

}  // namespace wanblocks
