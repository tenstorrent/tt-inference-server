// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// The whole Wan2.2 transformer block, and the loop over all blocks, as C++ calls. Included by ttnn_wan_cpp.cpp inside
// its anonymous namespace (after the single-operation functions it reuses).
//
// What stays in Python: the weights (the C++ side reads `.data` of each Parameter on every call, because the pipeline
// frees and reloads them between calls), the matmul and SDPA program configs (chosen once from Python's block-size
// tables, the same arguments as the Python path), the semaphores and the persistent buffers (created by CCLManager).
// What is in C++: the order of every device call of the block, the CCL ping-pong cycling (a CclScope reads the
// manager's state when it first needs a buffer or a semaphore set, cycles it locally and writes it back when the
// scope ends, so Python and C++ calls interleave correctly), and the whole dataflow.
//
// Mirrors WanTransformerBlock.forward and WanAttention.forward for the T3K configuration: Topology.Linear,
// tensor parallel > 1, sequence parallel > 1, FSDP weights, minimal_matmul linears, prompt attention without a ring.
// Anything else throws, and the shim does not install the C++ loop.

#include <chrono>
#include <memory>
#include <map>
#include <set>
#include <tt-metalium/distributed.hpp>
#include <memory>
#include <sstream>
#include <string>

namespace wanblocks {

using ttnn::Tensor;

// Reads the Parameter's current device tensor (the pipeline reloads weights between calls).
inline Tensor param(const nb::object& p) { return nb::cast<Tensor>(p.attr("data")); }
inline std::optional<Tensor> param_opt(const nb::object& p) {
  if (p.is_none()) return std::nullopt;
  return param(p);
}

inline std::string shape_key(const Tensor& t) {
  std::ostringstream os;
  const auto& s = t.logical_shape();
  for (size_t i = 0; i < s.rank(); ++i) os << s[i] << ",";
  return os.str();
}

inline nb::list shape_list(const Tensor& t) {
  nb::list l;
  const auto& s = t.logical_shape();
  for (size_t i = 0; i < s.rank(); ++i) l.append(static_cast<int64_t>(s[i]));
  return l;
}

// The persistent CCL buffers of the block loop. When CCLManager already holds the pair for a shape (the Python pipeline
// ran something with that shape before) the pair is shared with it, so the memory is not allocated twice (DRAM is nearly
// full); otherwise the C++ code allocates it itself, with the same allocations CCLManager makes (a pair of ping-pong
// buffers per all-gather / reduce-scatter shape, a pair of stats buffers per fused-norm shape), so the first pass does
// not need Python. A pair shared with the manager has its ping-pong index read from it at the start of every pass and
// written back at the end. The store lives as long as WanBlocks.
struct BufferEntry {
  std::vector<Tensor> bufs;
  int idx = 0;
  nb::object args;  // set when the pair belongs to CCLManager
};
struct RsBufferEntry {
  std::vector<Tensor> inter, out;
  int idx = 0;
  nb::object args;
};
struct CclStore {
  std::map<std::string, BufferEntry> ag, stats;
  std::map<std::string, RsBufferEntry> rs;
  std::map<std::string, BufferEntry> np;  // neighbor-pad output buffers (zero-filled by the manager)
};

inline Tensor allocate_dram_tile(const ttnn::MeshDevice& mesh, const std::vector<uint32_t>& shape, ttnn::DataType dtype) {
  tt::tt_metal::TensorSpec spec(
      ttnn::Shape(shape),
      tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
  try {
    return ttnn::create_device_tensor(spec, const_cast<ttnn::MeshDevice*>(&mesh));
  } catch (const std::exception& e) {
    std::ostringstream os;
    os << "wan block: allocating a persistent buffer of shape [";
    for (auto d : shape) os << d << ",";
    os << "] dtype " << static_cast<int>(dtype) << " failed: " << std::string(e.what()).substr(0, 300);
    throw std::runtime_error(os.str());
  }
}

inline std::vector<uint32_t> shape_vec(const Tensor& t) {
  std::vector<uint32_t> v;
  const auto& s = t.logical_shape();
  for (size_t i = 0; i < s.rank(); ++i) v.push_back(static_cast<uint32_t>(s[i]));
  return v;
}

inline nb::list to_list(const std::vector<uint32_t>& v) {
  nb::list l;
  for (auto d : v) l.append(static_cast<int64_t>(d));
  return l;
}

// The CCL calls of one pass. Buffers come from the persistent CclStore; the semaphore sets are CCLManager's (created
// when the manager is built), read through `bridge` (wan_cpp_shim.CclBridge) when first needed, cycled here, and their
// indices written back with flush() when the pass ends, so Python calls before and after continue the same ping-pong.
class CclScope {
 public:
  CclScope(
      CclStore& store,
      nb::object bridge,
      const ttnn::MeshDevice& mesh,
      ttnn::ccl::Topology topology,
      uint32_t num_links,
      std::optional<tt::tt_metal::SubDeviceId> subdevice) :
      store_(store), bridge_(std::move(bridge)), mesh_(mesh), topology_(topology), num_links_(num_links), subdevice_(subdevice) {}

  uint32_t mesh_size(uint32_t axis) const { return mesh_.shape()[axis]; }
  ttnn::ccl::Topology topology() const { return topology_; }
  uint32_t num_links() const { return num_links_; }
  std::optional<tt::tt_metal::SubDeviceId> subdevice() const { return subdevice_; }

  // CCLManager.all_gather_persistent_buffer for a rank-4 tensor.
  Tensor all_gather(const Tensor& t, int dim, uint32_t axis) {
    if (mesh_size(axis) == 1) return t;
    if (t.logical_shape().rank() != 4) throw std::runtime_error("wan block: all_gather expects a rank-4 tensor");
    if (dim < 0) dim += 4;
    auto buffer = ag_buffer_for(t, dim, axis, t.dtype());
    auto sems = ag_semaphores(axis);
    return ttnn::experimental::all_gather_async(
        t, buffer, dim, sems, num_links_, std::nullopt, topology_, std::nullopt, axis, false, std::nullopt, false,
        std::nullopt, std::nullopt, std::nullopt, false, std::nullopt);
  }

  // CCLManager.all_gather for any rank <= 4 (reshaped to rank 4 and back, as the manager does), optionally with the
  // hyper-parameters of get_ag_hyperparams and with or without a persistent buffer (a barrier semaphore without).
  Tensor all_gather_ex(const Tensor& t, int dim, uint32_t axis, bool persistent, bool hyper) {
    if (mesh_size(axis) == 1) return t;
    const size_t rank = t.logical_shape().rank();
    if (dim < 0) dim += static_cast<int>(rank);
    Tensor x = t;
    if (rank < 4) {
      std::vector<uint32_t> sh(4 - rank, 1);
      for (size_t i = 0; i < rank; ++i) sh.push_back(t.logical_shape()[i]);
      x = ttnn::reshape(t, ttnn::Shape(sh));
      dim += static_cast<int>(4 - rank);
    }
    std::optional<uint32_t> chunks, workers, buffers;
    if (hyper) {
      if (x.logical_shape()[2] > 512) {
        chunks = 16; workers = 3; buffers = 2;
      } else {
        chunks = 10; workers = 2; buffers = 2;
      }
    }
    std::optional<Tensor> buffer;
    std::optional<tt::tt_metal::GlobalSemaphore> barrier;
    if (persistent) {
      buffer = ag_buffer_for(x, dim, axis, x.dtype());
    } else {
      barrier = nb::cast<tt::tt_metal::GlobalSemaphore>(bridge_.attr("barrier_semaphore")(axis));
    }
    auto sems = ag_semaphores(axis);
    auto out = ttnn::experimental::all_gather_async(
        x, buffer, dim, sems, num_links_, std::nullopt, topology_, std::nullopt, axis, false, barrier, false, chunks,
        workers, buffers, false, std::nullopt);
    if (rank < 4) {
      std::vector<uint32_t> sh;
      for (size_t i = 4 - rank; i < 4; ++i) sh.push_back(out.logical_shape()[i]);
      out = ttnn::reshape(out, ttnn::Shape(sh));
    }
    return out;
  }

  // CCLManager.reduce_scatter with persistent buffers for any rank <= 4.
  Tensor reduce_scatter_any(const Tensor& t, int dim, uint32_t axis) {
    if (mesh_size(axis) == 1) return t;
    const size_t rank = t.logical_shape().rank();
    if (dim < 0) dim += static_cast<int>(rank);
    Tensor x = t;
    if (rank < 4) {
      std::vector<uint32_t> sh(4 - rank, 1);
      for (size_t i = 0; i < rank; ++i) sh.push_back(t.logical_shape()[i]);
      x = ttnn::reshape(t, ttnn::Shape(sh));
      dim += static_cast<int>(4 - rank);
    }
    auto out = reduce_scatter(x, dim, axis);
    if (rank < 4) {
      std::vector<uint32_t> sh;
      for (size_t i = 4 - rank; i < 4; ++i) sh.push_back(out.logical_shape()[i]);
      out = ttnn::reshape(out, ttnn::Shape(sh));
    }
    return out;
  }

  // CCLManager.reduce_scatter with persistent buffers, rank-4 tensor.
  Tensor reduce_scatter(const Tensor& t, int dim, uint32_t axis) {
    if (mesh_size(axis) == 1) return t;
    if (t.logical_shape().rank() != 4) throw std::runtime_error("wan block: reduce_scatter expects a rank-4 tensor");
    if (dim < 0) dim += 4;
    auto buffers = rs_buffers_for(shape_vec(t), dim, axis);
    auto sems = rs_semaphores(axis);
    return ttnn::experimental::reduce_scatter_minimal_async(
        t, buffers, dim, sems, std::nullopt, num_links_, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, topology_,
        std::nullopt, axis, 2, 2, 2, std::nullopt);
  }

  // CCLManager.get_ag_ping_pong_buffer: the current buffer of a pair, then the other one.
  std::optional<Tensor> ag_buffer_for(const Tensor& like, int dim, uint32_t axis, ttnn::DataType dtype) {
    const std::string key = "ag|" + shape_key(like) + "|" + std::to_string(dim) + "|" + std::to_string(axis) + "|" +
                            std::to_string(static_cast<int>(dtype));
    auto it = store_.ag.find(key);
    if (it == store_.ag.end()) {
      BufferEntry e;
      nb::object found = bridge_.attr("ag_lookup")(shape_list(like), dim, axis, nb::cast(dtype));
      if (!found.is_none()) {
        nb::tuple r = nb::cast<nb::tuple>(found);
        e.bufs = nb::cast<std::vector<Tensor>>(r[0]);
        e.idx = nb::cast<int>(r[1]);
        e.args = nb::make_tuple("ag", shape_list(like), dim, axis, nb::cast(dtype));
      } else {
        auto out_shape = shape_vec(like);
        out_shape[dim] *= mesh_size(axis);
        sync();
        for (int i = 0; i < 2; ++i) e.bufs.push_back(allocate_dram_tile(mesh_, out_shape, dtype));
        sync();
      }
      it = store_.ag.emplace(key, std::move(e)).first;
    }
    auto& e = it->second;
    touch(key, e);
    const Tensor& out = e.bufs[e.idx];
    e.idx = 1 - e.idx;
    return out;
  }
  std::vector<tt::tt_metal::GlobalSemaphore> ag_semaphores(uint32_t axis) { return sems("ag", axis, 2); }

  // CCLManager.get_rs_ping_pong_buffer: [intermediate, output] of the current pair.
  std::vector<Tensor> rs_buffers_for(const std::vector<uint32_t>& shape, int dim, uint32_t axis) {
    const std::string key = rs_key(shape, dim, axis);
    auto it = store_.rs.find(key);
    if (it == store_.rs.end()) it = create_rs(key, shape, dim, axis);
    auto& e = it->second;
    touch(key, e);
    std::vector<Tensor> pair{e.inter[e.idx], e.out[e.idx]};
    e.idx = 1 - e.idx;
    return pair;
  }
  std::vector<tt::tt_metal::GlobalSemaphore> rs_semaphores(uint32_t axis) { return sems("rs", axis, 3); }

  // CCLManager.reduce_scatter without persistent buffers (use_persistent_buffer=False): a barrier semaphore instead.
  Tensor reduce_scatter_no_buffers(const Tensor& t, int dim, uint32_t axis) {
    if (mesh_size(axis) == 1) return t;
    if (t.logical_shape().rank() != 4) throw std::runtime_error("wan step: reduce_scatter expects a rank-4 tensor");
    if (dim < 0) dim += 4;
    auto barrier = nb::cast<tt::tt_metal::GlobalSemaphore>(bridge_.attr("barrier_semaphore")(axis));
    auto sems = rs_semaphores(axis);
    return ttnn::experimental::reduce_scatter_minimal_async(
        t, std::nullopt, dim, sems, barrier, num_links_, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, topology_, std::nullopt,
        axis, 2, 2, 2, std::nullopt);
  }

  // CCLManager.get_np_ping_pong_buffer: the zero-filled output buffer of a neighbor pad (the manager makes the pair).
  Tensor np_buffer(
      const std::vector<uint32_t>& in_shape, const std::vector<int>& dims, const std::vector<uint32_t>& pad_left,
      const std::vector<uint32_t>& pad_right, ttnn::DataType dtype, uint32_t t_front) {
    std::vector<uint32_t> out_shape = in_shape;
    for (size_t i = 0; i < dims.size(); ++i) out_shape[dims[i]] += pad_left[i] + pad_right[i];
    if (t_front > 0) out_shape[dims[0] - 1] += t_front;
    std::ostringstream os;
    os << "np|";
    for (auto d : out_shape) os << d << ",";
    os << "|" << static_cast<int>(dtype);
    const std::string key = os.str();
    auto it = store_.np.find(key);
    if (it == store_.np.end()) {
      nb::list sh, dl, pl, pr;
      for (auto d : in_shape) sh.append(d);
      for (auto d : dims) dl.append(d);
      for (auto d : pad_left) pl.append(d);
      for (auto d : pad_right) pr.append(d);
      nb::tuple r = nb::cast<nb::tuple>(bridge_.attr("np_buffers")(sh, dl, pl, pr, nb::cast(dtype), t_front));
      BufferEntry e;
      e.bufs = nb::cast<std::vector<Tensor>>(r[0]);
      e.idx = nb::cast<int>(r[1]);
      e.args = nb::make_tuple("np", r[2], nb::cast(dtype));
      it = store_.np.emplace(key, std::move(e)).first;
    }
    auto& e = it->second;
    touch(key, e);
    const Tensor& out = e.bufs[e.idx];
    e.idx = 1 - e.idx;
    return out;
  }
  tt::tt_metal::GlobalSemaphore np_semaphore(uint32_t axis) { return sems("np", axis, 1)[0]; }
  tt::tt_metal::GlobalSemaphore barrier_semaphore(uint32_t axis) { return sems("barrier", axis, 1)[0]; }

  // Makes sure the reduce-scatter pair of the feed-forward exists before anything else of the pass is alive. It is by far
  // the largest persistent allocation (2 x [2, 1, M, D] per device) and DRAM is nearly full once a pass is running, so
  // it has to be placed while the memory is still in one piece.
  void reserve_reduce_scatter(const Tensor& spatial, uint32_t axis) {
    auto shape = shape_vec(spatial);
    shape.back() *= mesh_size(axis);
    const std::string key = rs_key(shape, 3, axis);
    if (store_.rs.find(key) == store_.rs.end()) create_rs(key, shape, 3, axis);
  }

  // CCLManager.get_fused_norm_stats_buffer: a pair per fused-norm shape, created with the op's own create_stats_buffer
  // (the same arguments the norm modules pass), rotated on every call. Empty when the op needs no all-gather scratch.
  std::optional<Tensor> stats_buffer(
      bool is_rms, const Tensor& x, uint32_t heads, const std::optional<Tensor>& weight,
      const std::optional<Tensor>& trans_mat, const std::optional<Tensor>& rope_cos, const std::optional<Tensor>& rope_sin,
      uint32_t axis) {
    std::ostringstream os;
    os << "st|" << (is_rms ? "rms" : "ln") << "|" << shape_key(x) << "|" << heads << "|" << rope_cos.has_value() << "|";
    if (weight && is_rms) os << shape_key(*weight);
    const std::string key = os.str();
    auto it = store_.stats.find(key);
    if (it == store_.stats.end()) {
      BufferEntry e;
      nb::object wshape = (weight && is_rms) ? nb::object(shape_list(*weight)) : nb::none();
      nb::object found =
          bridge_.attr("stats_lookup")(is_rms ? "rms" : "ln", shape_list(x), heads, rope_cos.has_value(), wshape);
      if (!found.is_none()) {
        nb::tuple r = nb::cast<nb::tuple>(found);
        e.bufs = nb::cast<std::vector<Tensor>>(r[0]);
        e.idx = nb::cast<int>(r[1]);
        e.args = nb::make_tuple("st", is_rms ? "rms" : "ln", shape_list(x), heads, rope_cos.has_value(), wshape);
      } else {
        for (int i = 0; i < 2; ++i) {
          std::optional<Tensor> b =
              is_rms ? ttnn::experimental::dit_fused_distributed_rmsnorm_create_stats_buffer(
                           x, axis, mesh_, heads, false, num_links_, weight, trans_mat, rope_cos, rope_sin)
                     : ttnn::experimental::dit_fused_distributed_layernorm_create_stats_buffer(x, axis, mesh_, 1, num_links_);
          if (!b) break;
          e.bufs.push_back(*b);
        }
        if (!e.bufs.empty()) sync();
      }
      it = store_.stats.emplace(key, std::move(e)).first;
    }
    auto& e = it->second;
    touch(key, e);
    if (e.bufs.empty()) return std::nullopt;  // the op needs no all-gather scratch
    const Tensor& out = e.bufs[e.idx];
    e.idx = (e.idx + 1) % static_cast<int>(e.bufs.size());
    return out;
  }

  // CCLManager.get_rs_ping_pong_buffer(..., return_intermediate=False)[1]: only the output of the pair (the fused matmul +
  // reduce-scatter of the Ring path needs no intermediate). `consume` False only makes sure the pair exists.
  std::optional<Tensor> rs_output_for(const std::vector<uint32_t>& shape, uint32_t axis, bool consume) {
    const std::string key = rs_key(shape, 3, axis);
    auto it = store_.rs.find(key);
    if (it == store_.rs.end()) {
      RsBufferEntry e;
      nb::object found = bridge_.attr("rs_out_lookup")(to_list(shape), 3, axis);
      if (!found.is_none()) {
        nb::tuple r = nb::cast<nb::tuple>(found);
        e.out = nb::cast<std::vector<Tensor>>(r[0]);
        e.idx = nb::cast<int>(r[1]);
        e.args = nb::make_tuple("rs", to_list(shape), 3, axis);
      } else {
        auto out_shape = shape;
        out_shape[3] /= mesh_size(axis);
        sync();
        for (int i = 0; i < 2; ++i) e.out.push_back(allocate_dram_tile(mesh_, out_shape, ttnn::DataType::BFLOAT16));
        sync();
      }
      it = store_.rs.emplace(key, std::move(e)).first;
    }
    if (!consume) return std::nullopt;
    auto& e = it->second;
    touch(key, e);
    Tensor out = e.out[e.idx];
    e.idx = 1 - e.idx;
    return out;
  }

  // CCLManager.get_strided_ag_mm_semaphore: a 2-deep pool per (axis, workers per link), rotated on every call.
  std::vector<tt::tt_metal::GlobalSemaphore> strided_semaphores(uint32_t axis, uint32_t workers) {
    const std::string key = std::to_string(axis) + "," + std::to_string(workers);
    auto it = strided_.find(key);
    if (it == strided_.end()) {
      nb::tuple r = nb::cast<nb::tuple>(bridge_.attr("strided_pool")(axis, workers));
      StridedEntry s;
      s.axis = axis;
      s.workers = workers;
      nb::list pools = nb::cast<nb::list>(r[0]);
      for (auto pool : pools) s.pools.push_back(nb::cast<std::vector<tt::tt_metal::GlobalSemaphore>>(pool));
      s.idx = nb::cast<int>(r[1]);
      it = strided_.emplace(key, std::move(s)).first;
    }
    auto& s = it->second;
    auto out = s.pools[s.idx];
    s.idx = 1 - s.idx;
    return out;
  }

  // CCLManager.get_mm_progress_counters_buffer / get_mm_credit_counters_buffer (one array each, shared). The credit array is only
  // allocated when a windowed matmul asks for it, as in Python.
  Tensor mm_progress() {
    if (!progress_) progress_ = nb::cast<Tensor>(bridge_.attr("mm_progress")());
    return *progress_;
  }
  Tensor mm_credit() {
    if (!credit_) credit_ = nb::cast<Tensor>(bridge_.attr("mm_credit")());
    return *credit_;
  }

  // Writes the cycled indices (semaphore sets and manager-backed buffer pairs) back to the manager.
  void flush() {
    nb::list records;
    for (auto& [k, s] : sems_) records.append(nb::make_tuple(nb::make_tuple(s.kind, s.axis), s.idx));
    for (auto& [k, s] : strided_) records.append(nb::make_tuple(nb::make_tuple("strided", nb::make_tuple(s.axis, s.workers)), s.idx));
    for (const auto& k : touched_) {
      if (auto a = store_.ag.find(k); a != store_.ag.end()) {
        records.append(nb::make_tuple(a->second.args, a->second.idx));
      } else if (auto r = store_.rs.find(k); r != store_.rs.end()) {
        records.append(nb::make_tuple(r->second.args, r->second.idx));
      } else if (auto st = store_.stats.find(k); st != store_.stats.end()) {
        records.append(nb::make_tuple(st->second.args, st->second.idx));
      } else if (auto n = store_.np.find(k); n != store_.np.end()) {
        records.append(nb::make_tuple(n->second.args, n->second.idx));
      }
    }
    bridge_.attr("flush")(records);
  }

 private:
  struct SemEntry {
    std::string kind;
    uint32_t axis = 0;
    std::vector<tt::tt_metal::GlobalSemaphore> flat;
    int idx = 0;
  };

  struct StridedEntry {
    uint32_t axis = 0, workers = 0;
    std::vector<std::vector<tt::tt_metal::GlobalSemaphore>> pools;
    int idx = 0;
  };

  void sync() { tt::tt_metal::distributed::Synchronize(const_cast<ttnn::MeshDevice&>(mesh_), std::nullopt); }

  // First use of a manager-backed pair in this pass: take the manager's current index.
  template <class Entry>
  void touch(const std::string& key, Entry& e) {
    if (e.args.is_none() || !e.args.is_valid()) return;
    if (touched_.insert(key).second) e.idx = nb::cast<int>(bridge_.attr("get_index")(e.args));
  }

  static std::string rs_key(const std::vector<uint32_t>& shape, int dim, uint32_t axis) {
    std::ostringstream os;
    os << "rs|";
    for (auto d : shape) os << d << ",";
    os << "|" << dim << "|" << axis;
    return os.str();
  }

  std::map<std::string, RsBufferEntry>::iterator create_rs(
      const std::string& key, const std::vector<uint32_t>& shape, int dim, uint32_t axis) {
    RsBufferEntry e;
    nb::object found = bridge_.attr("rs_lookup")(to_list(shape), dim, axis);
    if (!found.is_none()) {
      nb::tuple r = nb::cast<nb::tuple>(found);
      e.inter = nb::cast<std::vector<Tensor>>(r[0]);
      e.out = nb::cast<std::vector<Tensor>>(r[1]);
      e.idx = nb::cast<int>(r[2]);
      e.args = nb::make_tuple("rs", to_list(shape), dim, axis);
      return store_.rs.emplace(key, std::move(e)).first;
    }
    auto out_shape = shape;
    out_shape[dim] /= mesh_size(axis);
    auto inter_shape = shape;
    if (topology_ == ttnn::ccl::Topology::Linear) inter_shape[0] *= 2;
    sync();
    for (int i = 0; i < 2; ++i) {
      e.inter.push_back(allocate_dram_tile(mesh_, inter_shape, ttnn::DataType::BFLOAT16));
      e.out.push_back(allocate_dram_tile(mesh_, out_shape, ttnn::DataType::BFLOAT16));
    }
    sync();
    return store_.rs.emplace(key, std::move(e)).first;
  }

  std::vector<tt::tt_metal::GlobalSemaphore> sems(const std::string& kind, uint32_t axis, size_t n) {
    const std::string key = kind + std::to_string(axis);
    auto it = sems_.find(key);
    if (it == sems_.end()) {
      nb::tuple r = nb::cast<nb::tuple>(bridge_.attr("semaphores")(kind, axis));
      SemEntry s;
      s.kind = kind;
      s.axis = axis;
      s.flat = nb::cast<std::vector<tt::tt_metal::GlobalSemaphore>>(r[0]);
      s.idx = nb::cast<int>(r[1]);
      it = sems_.emplace(key, std::move(s)).first;
    }
    auto& s = it->second;
    std::vector<tt::tt_metal::GlobalSemaphore> out(s.flat.begin() + s.idx * n, s.flat.begin() + (s.idx + 1) * n);
    s.idx = (s.idx + 1) % 2;
    return out;
  }

  CclStore& store_;
  nb::object bridge_;
  const ttnn::MeshDevice& mesh_;
  ttnn::ccl::Topology topology_;
  uint32_t num_links_;
  std::optional<tt::tt_metal::SubDeviceId> subdevice_;
  std::map<std::string, SemEntry> sems_;
  std::map<std::string, StridedEntry> strided_;
  std::optional<Tensor> progress_, credit_;
  std::set<std::string> touched_;
};

// One all-gather matmul of the Ring path: all_gather_minimal_matmul_async, or the strided variant when the shape is in the
// fabric table (ColParallelLinear._forward_fabric_agmm).
struct AgPlan {
  bool strided = false;
  ttnn::experimental::prim::MinimalMatmulConfig cfg;
  uint32_t workers = 1, buffers = 1;
  bool force_transpose = true;
  int32_t chunks = 1;
  std::vector<uint32_t> chunk_sizes;
  uint32_t ag_x = 0, ag_y = 0;  // strided: core grid offset of the all-gather workers
};

// The fused matmul + reduce-scatter of the feed-forward output (RowParallelLinear.forward_fused_addcmul).
struct MmrsPlan {
  uint32_t rs_x = 0, rs_y = 0, num_links = 1;
  ttnn::experimental::prim::MinimalMatmulConfig cfg;
  std::optional<uint32_t> buffers, window;
  uint32_t chunk_width = 1, workers = 1;
};

// Everything that does not change from block to block (configs and constants chosen by Python at setup).
struct Common {
  uint32_t tp_axis = 0, sp_axis = 0, n_local_heads = 0, sdpa_worker_grid_x = 0;
  float norm_eps = 1e-6f, ln_eps = 1e-6f;
  std::optional<ttnn::DataType> sdpa_input_dtype;
  ttnn::ccl::Topology topology = ttnn::ccl::Topology::Linear;
  uint32_t num_links = 1;
  std::optional<tt::tt_metal::SubDeviceId> subdevice;
  nb::object mesh_obj;  // keeps the mesh alive; the C++ reference below points into it
  const ttnn::MeshDevice* mesh = nullptr;
  nb::object bridge;
  Tensor ln_reciprocals;
  ttnn::operations::transformer::SDPAProgramConfig ring_program_config, sdpa_program_config;
  std::optional<ttnn::DeviceComputeKernelConfig> mm_ck, sdpa_ck, ff_ck, rms_ck, ln_ck;
  std::optional<ttnn::experimental::prim::MinimalMatmulConfig> cfg_qkv, cfg_out1, cfg_q2, cfg_kv2, cfg_out2, cfg_ff1,
      cfg_ff2;
  std::optional<ttnn::operations::unary::UnaryWithParam> ff1_activation;

  // Ring (galaxy) path: the projections are fused all-gather matmuls and the feed-forward output a fused matmul +
  // reduce-scatter. The plans (program configs, worker counts) are chosen by Python at setup, as the Python layers choose them.
  bool ring = false;
  bool fsdp = true;  // weights fractured on the sequence-parallel axis and gathered before use
  AgPlan p_qkv, p_out1, p_q2, p_out2, p_ff1;
  MmrsPlan p_ff2;
};

struct Block {
  nb::object scale_shift_table;
  nb::object norm2_w, norm2_b;
  // attn1 (self)
  nb::object a1_qkv_w, a1_qkv_b, a1_nq_w, a1_nk_w, a1_out_w, a1_out_b, a1_dummy;
  // attn2 (cross)
  nb::object a2_q_w, a2_q_b, a2_kv_w, a2_kv_b, a2_nq_w, a2_nk_w, a2_out_w, a2_out_b, a2_dummy;
  // feed-forward
  nb::object ff1_w, ff1_b, ff2_w, ff2_b;
};

// ColParallelLinear / RowParallelLinear weight with FSDP: unsqueeze_to_4D, all-gather on the FSDP axis, reshape to 2D.
inline Tensor fsdp_weight(CclScope& ccl, const Tensor& w, int gather_dim, uint32_t sp_axis) {
  if (ccl.mesh_size(sp_axis) <= 1) return w;
  auto gathered = ccl.all_gather(ttnn::unsqueeze_to_4D(w), gather_dim, sp_axis);
  const auto& s = gathered.logical_shape();
  return ttnn::reshape(gathered, ttnn::Shape({s[s.rank() - 2], s[s.rank() - 1]}));
}

inline Tensor fsdp_weight(const Common& c, CclScope& ccl, const Tensor& w, int gather_dim) {
  if (!c.fsdp) return w;
  return fsdp_weight(ccl, w, gather_dim, c.sp_axis);
}

// The all-gather matmul of one projection on the Ring path: ColParallelLinear.forward with parallel_config (or
// WanAttention._to_out_fused_addcmul). `x` is fractured on the tensor-parallel axis; the op gathers it. Returns the matmul
// outputs (one per chunk).
inline std::vector<Tensor> agmm_apply(
    const Common& c, CclScope& ccl, const Tensor& x, const Tensor& w, const std::optional<Tensor>& bias, const AgPlan& p,
    const std::optional<ttnn::operations::unary::UnaryWithParam>& activation, std::optional<float> scalar,
    const std::optional<Tensor>& addcmul_a, const std::optional<Tensor>& addcmul_b,
    const std::optional<ttnn::DeviceComputeKernelConfig>& ck) {
  const auto dram = ttnn::DRAM_MEMORY_CONFIG;
  if (p.strided) {
    // _forward_fabric_agmm: the op gathers on dim 3 of a rank-4 input
    const size_t rank = x.logical_shape().rank();
    Tensor x4 = rank == 4 ? x : ttnn::unsqueeze_to_4D(x);
    auto buffer = ccl.ag_buffer_for(x4, 3, c.tp_axis, x4.dtype());
    auto sems = ccl.strided_semaphores(c.tp_axis, p.workers);
    auto outs = ttnn::experimental::strided_all_gather_minimal_matmul_async(
        x4, w, buffer, 3, sems, tt::tt_metal::CoreCoord{p.ag_x, p.ag_y}, ccl.num_links(), dram, ccl.topology(), c.tp_axis, bias,
        activation, p.cfg, dram, ck, p.workers, p.buffers, true, std::nullopt, std::nullopt, std::nullopt, 1,
        ttnn::experimental::prim::MMSignalAggregatorMode::Auto, false);
    Tensor out = outs[1];
    if (rank != 4) {
      const auto& s = out.logical_shape();
      std::vector<uint32_t> dims;
      for (size_t i = s.rank() - rank; i < s.rank(); ++i) dims.push_back(s[i]);
      out = ttnn::reshape(out, ttnn::Shape(dims));
    }
    return {out};
  }
  auto buffer = ccl.ag_buffer_for(x, 3, c.tp_axis, x.dtype());
  auto sems = ccl.ag_semaphores(c.tp_axis);
  return ttnn::all_gather_minimal_matmul_async(
      x, w, bias, scalar, addcmul_a, addcmul_b, activation, p.cfg, sems, ccl.topology(), std::nullopt, std::nullopt, ck,
      buffer, ccl.num_links(), c.tp_axis, std::nullopt, p.force_transpose, p.workers, p.buffers, p.chunks, -1, std::nullopt,
      std::vector<tt::tt_metal::GlobalSemaphore>{}, std::nullopt, std::nullopt, false, p.chunk_sizes);
}

inline std::variant<uint32_t, Tensor> as_variant(const nb::object& n) {
  if (nb::isinstance<nb::int_>(n)) return nb::cast<uint32_t>(n);
  return nb::cast<Tensor>(n);
}

// WanAttention.forward for one attention (is_self selects which), then, for self-attention, the fused output
// projection with the gated residual; for cross-attention the plain output projection.
Tensor attention_forward(
    const Common& c, CclScope& ccl, const Block& b, bool is_self, const Tensor& spatial_1BND, const nb::object& N,
    const std::optional<Tensor>& prompt, const std::optional<Tensor>& mask, const std::optional<Tensor>& rope_cos,
    const std::optional<Tensor>& rope_sin, const std::optional<Tensor>& trans_mat,
    const std::optional<Tensor>& addcmul_residual, const std::optional<Tensor>& addcmul_gate) {
  // use_nonfused_agmm: Linear topology and tensor parallel > 1 -> gather the activation first (Ring: the projections gather)
  auto x = c.ring ? spatial_1BND : ccl.all_gather(spatial_1BND, 3, c.tp_axis);

  Tensor q, k, v;
  const std::optional<ttnn::DataType> norm_dtype = is_self ? c.sdpa_input_dtype : std::nullopt;
  if (is_self) {
    auto w = fsdp_weight(c, ccl, param(b.a1_qkv_w), 2);
    auto outs = c.ring ? agmm_apply(c, ccl, x, w, param_opt(b.a1_qkv_b), c.p_qkv, std::nullopt, std::nullopt, std::nullopt, std::nullopt, c.mm_ck)
                       : ttnn::experimental::minimal_matmul_split(
                             x, w, 3, -1, param_opt(b.a1_qkv_b), std::nullopt, c.cfg_qkv, std::nullopt, std::nullopt, c.mm_ck, false);
    q = outs[0];
    k = outs[1];
    v = outs[2];
  } else {
    auto wq = fsdp_weight(c, ccl, param(b.a2_q_w), 2);
    q = c.ring ? agmm_apply(c, ccl, x, wq, param_opt(b.a2_q_b), c.p_q2, std::nullopt, std::nullopt, std::nullopt, std::nullopt, c.mm_ck)[0]
               : ttnn::experimental::minimal_matmul(
                     x, wq, param_opt(b.a2_q_b), std::nullopt, c.cfg_q2, std::nullopt, std::nullopt, c.mm_ck, false);
    auto wkv = fsdp_weight(c, ccl, param(b.a2_kv_w), 2);
    auto outs = ttnn::experimental::minimal_matmul_split(
        *prompt, wkv, 2, -1, param_opt(b.a2_kv_b), std::nullopt, c.cfg_kv2, std::nullopt, std::nullopt, c.mm_ck,
        false);
    k = outs[0];
    v = outs[1];
  }

  auto rms = [&](const Tensor& in, const Tensor& weight) {
    auto stats = ccl.stats_buffer(true, in, c.n_local_heads, weight, trans_mat, rope_cos, rope_sin, c.tp_axis);
    auto sems = ccl.ag_semaphores(c.tp_axis);
    return ttnn::experimental::dit_fused_distributed_rmsnorm(
        in, c.tp_axis, *c.mesh, sems, ccl.topology(), c.norm_eps, c.n_local_heads, false, weight, std::nullopt,
        trans_mat, rope_cos, rope_sin, norm_dtype, stats, ccl.num_links(), std::nullopt, std::nullopt, c.rms_ck,
        std::nullopt);
  };
  q = rms(q, param(is_self ? b.a1_nq_w : b.a2_nq_w));
  k = rms(k, param(is_self ? b.a1_nk_w : b.a2_nk_w));

  Tensor attn;
  if (is_self) {
    // ring SDPA over the sequence-parallel axis (attention_core_ring creates the heads of V itself)
    const auto v_dtype = c.sdpa_input_dtype ? *c.sdpa_input_dtype : v.dtype();
    auto buf_k = ccl.ag_buffer_for(k, 2, c.sp_axis, k.dtype());
    auto buf_v = ccl.ag_buffer_for(k, 2, c.sp_axis, v_dtype);
    auto sems = ccl.ag_semaphores(c.sp_axis);
    Tensor bk = *buf_k, bv = *buf_v;
    auto dummy = param(b.a1_dummy);
    attn = attention_core_ring(
        q, k, v, dummy, bk, bv, sems, c.ring_program_config, c.sdpa_ck, c.n_local_heads, as_variant(N),
        ccl.num_links(), c.sp_axis, *c.mesh, ccl.topology(), ccl.subdevice(), c.sdpa_worker_grid_x,
        c.sdpa_input_dtype);
  } else {
    auto [v_heads, unused_k, unused_v] = ttnn::experimental::nlp_create_qkv_heads(
        v, std::nullopt, c.n_local_heads, std::optional<uint32_t>(0), false);
    auto sdpa = ttnn::transformer::scaled_dot_product_attention(
        q, k, v_heads, mask, false, std::nullopt, std::nullopt, std::nullopt, c.sdpa_program_config, c.sdpa_ck);
    attn = ttnn::unsqueeze(ttnn::transformer::concatenate_heads(sdpa), 0);
  }

  // output projection: gather the heads over tensor parallel first
  if (c.ring) {
    if (is_self) {
      auto w = fsdp_weight(c, ccl, param(b.a1_out_w), 2);
      return agmm_apply(c, ccl, attn, w, param_opt(b.a1_out_b), c.p_out1, std::nullopt, 1.0f, addcmul_residual, addcmul_gate, c.mm_ck)[0];
    }
    auto w = fsdp_weight(c, ccl, param(b.a2_out_w), 2);
    return agmm_apply(c, ccl, attn, w, param_opt(b.a2_out_b), c.p_out2, std::nullopt, std::nullopt, std::nullopt, std::nullopt, c.mm_ck)[0];
  }
  auto attn_g = ccl.all_gather(attn, 3, c.tp_axis);
  if (is_self) {
    auto w = fsdp_weight(c, ccl, param(b.a1_out_w), 2);
    return ttnn::experimental::dit_minimal_matmul_addcmul_fused(
        attn_g, w, 1.0f, *addcmul_residual, *addcmul_gate, param_opt(b.a1_out_b), c.cfg_out1, std::nullopt,
        std::nullopt, c.mm_ck);
  }
  auto w = fsdp_weight(c, ccl, param(b.a2_out_w), 2);
  return ttnn::experimental::minimal_matmul(
      attn_g, w, param_opt(b.a2_out_b), std::nullopt, c.cfg_out2, std::nullopt, std::nullopt, c.mm_ck, false);
}

// WanTransformerBlock.forward (Linear topology branch).
Tensor block_forward(
    const Common& c, CclScope& ccl, const Block& b, const Tensor& spatial, const Tensor& prompt, const Tensor& temb,
    const nb::object& N, const Tensor& rope_cos, const Tensor& rope_sin, const Tensor& trans_mat,
    const std::optional<Tensor>& mask) {
  auto mod = block_modulation(param(b.scale_shift_table), temb);
  const Tensor &shift_msa = mod[0], &scale1_msa = mod[1], &gate_msa = mod[2];
  const Tensor &c_shift = mod[3], &c_scale1 = mod[4], &c_gate = mod[5];

  auto layernorm = [&](const Tensor& in, const std::optional<Tensor>& weight, const std::optional<Tensor>& bias) {
    auto stats = ccl.stats_buffer(false, in, 1, std::nullopt, std::nullopt, std::nullopt, std::nullopt, c.tp_axis);
    auto sems = ccl.ag_semaphores(c.tp_axis);
    return ttnn::experimental::dit_fused_distributed_layernorm(
        in, c.tp_axis, *c.mesh, sems, ccl.topology(), c.ln_eps, 1, weight, bias, std::nullopt, std::nullopt,
        std::nullopt, std::nullopt, stats, ccl.num_links(), std::nullopt, std::nullopt, c.ln_ck, c.ln_reciprocals);
  };

  auto normed = layernorm(spatial, scale1_msa, shift_msa);
  auto x = attention_forward(
      c, ccl, b, true, normed, N, std::nullopt, std::nullopt, rope_cos, rope_sin, trans_mat, spatial, gate_msa);

  normed = layernorm(x, param_opt(b.norm2_w), param_opt(b.norm2_b));
  auto attn2 = attention_forward(
      c, ccl, b, false, normed, N, prompt, mask, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt);
  x = ttnn::add(x, attn2);

  normed = layernorm(x, c_scale1, c_shift);
  if (c.ring) {
    // Ring: ff1 is a fused all-gather matmul; ff2 a matmul fused with the reduce-scatter and the gated residual
    auto w1 = fsdp_weight(c, ccl, param(b.ff1_w), 2);
    auto h = agmm_apply(c, ccl, normed, w1, param_opt(b.ff1_b), c.p_ff1, c.ff1_activation, std::nullopt, std::nullopt, std::nullopt, c.ff_ck)[0];
    auto w2 = fsdp_weight(c, ccl, param(b.ff2_w), 3);
    const auto& wp = w2.padded_shape();
    std::vector<uint32_t> pre_rs;
    for (size_t i = 0; i + 1 < h.logical_shape().rank(); ++i) pre_rs.push_back(h.logical_shape()[i]);  // Python: x.shape (logical)
    pre_rs.push_back(wp[wp.rank() - 1]);
    auto rs_out = ccl.rs_output_for(pre_rs, c.tp_axis, true);
    auto sems = ccl.rs_semaphores(c.tp_axis);
    const Tensor progress = ccl.mm_progress();
    const auto& m = c.p_ff2;
    const auto dram = ttnn::DRAM_MEMORY_CONFIG;
    auto outs = ttnn::experimental::minimal_matmul_strided_reduce_scatter_async(
        h, w2, 3, sems, tt::tt_metal::CoreCoord{m.rs_x, m.rs_y}, *c.ff_ck, m.num_links, m.window ? ttnn::L1_MEMORY_CONFIG : dram, dram, dram,
        ccl.topology(), c.tp_axis, param_opt(b.ff2_b), std::nullopt, m.cfg, std::nullopt, true, std::nullopt, m.workers, m.buffers,
        m.chunk_width, rs_out, 1.0f, x, c_gate, std::nullopt, progress, m.window, m.window ? std::optional<Tensor>(ccl.mm_credit()) : std::nullopt);
    return outs[1];
  }
  auto gathered = ccl.all_gather(normed, 3, c.tp_axis);

  // feed-forward: ff1 (column parallel, gelu_tanh fused), ff2 (row parallel, reduce-scatter)
  auto w1 = fsdp_weight(c, ccl, param(b.ff1_w), 2);
  auto h = ttnn::experimental::minimal_matmul(
      gathered, w1, param_opt(b.ff1_b), c.ff1_activation, c.cfg_ff1, std::nullopt, std::nullopt, c.ff_ck, false);
  auto w2 = fsdp_weight(c, ccl, param(b.ff2_w), 3);
  auto o = ttnn::experimental::minimal_matmul(
      h, w2, param_opt(b.ff2_b), std::nullopt, c.cfg_ff2, std::nullopt, std::nullopt, c.ff_ck, false);
  o = ccl.reduce_scatter(o, -1, c.tp_axis);
  return ttnn::addcmul(x, o, c_gate, 1.0f, std::nullopt, std::nullopt);
}

// One linear of the pass outside the blocks, as tt_dit's `_linear` runs it: ttnn.linear with a 1D program config for
// small row counts, minimal_matmul with a block config otherwise. The choice and the configs are made by Python at setup.
struct LinPlan {
  std::optional<ttnn::operations::matmul::MatmulProgramConfig> prog1d;
  std::optional<ttnn::experimental::prim::MinimalMatmulConfig> cfg;
  std::optional<ttnn::DeviceComputeKernelConfig> ck;
  std::optional<ttnn::DataType> dtype;
};

inline Tensor plan_linear(const Tensor& x, const Tensor& w, const std::optional<Tensor>& bias, const LinPlan& p) {
  if (p.prog1d) {
    return ttnn::linear(x, w, bias, false, false, std::nullopt, p.dtype, p.prog1d, std::nullopt, p.ck);
  }
  return ttnn::experimental::minimal_matmul(x, w, bias, std::nullopt, p.cfg, std::nullopt, p.dtype, p.ck, false);
}

// The parts of WanTransformer3DModel.inner_step around the blocks.
struct Step {
  Tensor time_proj_factor;
  nb::object te1_w, te1_b, te2_w, te2_b, tp_w, tp_b;  // time embedder linears and time projection (Parameters)
  nb::object patch_w, patch_b, scale_shift_table;       // patch embedding, model scale_shift_table
  nb::object out_w, out_b;                              // proj_out
  LinPlan te1, te2, tproj, outp;
  std::optional<ttnn::DeviceComputeKernelConfig> patch_ck, norm_out_ck;
};

// The 40 blocks of one transformer pass.
struct WanBlocks {
  Common c;
  std::vector<Block> blocks;
  std::unique_ptr<Step> step;
  nb::object store_obj;  // the CclStore, shared by the WanBlocks of every transformer (like CCLManager's cache)
  CclStore* store = nullptr;

  // Makes sure the persistent reduce-scatter pair of the feed-forward exists (the Ring path needs only its outputs).
  void reserve(CclScope& ccl, const Tensor& spatial) {
    if (c.ring) {
      auto shape = shape_vec(spatial);
      shape.back() *= ccl.mesh_size(c.tp_axis);
      ccl.rs_output_for(shape, c.tp_axis, false);
    } else {
      ccl.reserve_reduce_scatter(spatial, c.tp_axis);
    }
  }

  Tensor forward(
      const Tensor& spatial, const Tensor& prompt, const Tensor& temb, const nb::object& N, const Tensor& rope_cos,
      const Tensor& rope_sin, const Tensor& trans_mat, const std::optional<Tensor>& mask) {
    CclScope ccl(*store, c.bridge, *c.mesh, c.topology, c.num_links, c.subdevice);
    reserve(ccl, spatial);
    Tensor x = spatial;
    for (const auto& b : blocks) x = block_forward(c, ccl, b, x, prompt, temb, N, rope_cos, rope_sin, trans_mat, mask);
    ccl.flush();
    return x;
  }

  // inner_step: timestep conditioning, patch embedding, the 40 blocks, output norm, projection and the final gather.
  Tensor forward_step(
      const Tensor& timestep, const Tensor& spatial_1BNI, const Tensor& prompt, const nb::object& N,
      const Tensor& rope_cos, const Tensor& rope_sin, const Tensor& trans_mat, bool gather_output) {
    if (!step) throw std::runtime_error("wan step: not configured");
    const Step& st = *step;
    CclScope ccl(*store, c.bridge, *c.mesh, c.topology, c.num_links, c.subdevice);

    // prepare_timestep_conditioning: sinusoidal embedding, time embedder, time projection
    auto emb = ttnn::multiply(ttnn::multiply(timestep, 1.0f), st.time_proj_factor);
    auto cos_emb = ttnn::cos(emb);
    auto sin_emb = ttnn::sin(emb);
    auto tsp = ttnn::concat(std::vector<Tensor>{cos_emb, sin_emb}, -1);
    auto h = plan_linear(tsp, param(st.te1_w), param_opt(st.te1_b), st.te1);
    h = ttnn::silu(h);
    auto temb = plan_linear(h, param(st.te2_w), param_opt(st.te2_b), st.te2);
    auto tproj = plan_linear(ttnn::silu(temb), param(st.tp_w), param_opt(st.tp_b), st.tproj);
    tproj = ccl.reduce_scatter_no_buffers(tproj, -1, c.tp_axis);
    {
      auto sq = ttnn::squeeze(tproj, -2);
      const auto& sh = sq.logical_shape();
      std::vector<uint32_t> dims;
      for (size_t i = 0; i + 1 < sh.rank(); ++i) dims.push_back(sh[i]);
      dims.push_back(6);
      dims.push_back(sh[sh.rank() - 1] / 6);
      tproj = ttnn::reshape(sq, ttnn::Shape(dims));
    }

    // patch embedding (WanPatchEmbed: unfolded conv as a matmul)
    Tensor x = ttnn::experimental::minimal_matmul(
        spatial_1BNI, param(st.patch_w), param_opt(st.patch_b), std::nullopt, std::nullopt, std::nullopt, std::nullopt,
        st.patch_ck, false);

    reserve(ccl, x);
    for (const auto& b : blocks) x = block_forward(c, ccl, b, x, prompt, tproj, N, rope_cos, rope_sin, trans_mat, std::nullopt);

    // output: modulation, norm, gather over tensor parallel, projection, gather over sequence parallel
    auto scale_shift = ttnn::add(param(st.scale_shift_table), temb);
    auto chunks = ttnn::chunk(scale_shift, 2, 2);
    auto shift = chunks[0];
    auto scale_plus_one = ttnn::add(chunks[1], 1.0f);
    auto stats = ccl.stats_buffer(false, x, 1, std::nullopt, std::nullopt, std::nullopt, std::nullopt, c.tp_axis);
    auto sems = ccl.ag_semaphores(c.tp_axis);
    auto normed = ttnn::experimental::dit_fused_distributed_layernorm(
        x, c.tp_axis, *c.mesh, sems, ccl.topology(), c.ln_eps, 1, scale_plus_one, shift, std::nullopt, std::nullopt,
        std::nullopt, ttnn::DataType::FLOAT32, stats, ccl.num_links(), std::nullopt, std::nullopt, st.norm_out_ck,
        c.ln_reciprocals);
    normed = ccl.all_gather(normed, 3, c.tp_axis);
    auto out = plan_linear(normed, param(st.out_w), param_opt(st.out_b), st.outp);
    if (gather_output) out = ccl.all_gather(out, 2, c.sp_axis);
    ccl.flush();
    return out;
  }

  // The same pass with the device idle before every block: returns the output and, per block, the seconds until the
  // last device call of the block returned to the host (the dispatch cost, with no waiting for a full queue).
  std::pair<Tensor, std::vector<double>> forward_timed(
      const Tensor& spatial, const Tensor& prompt, const Tensor& temb, const nb::object& N, const Tensor& rope_cos,
      const Tensor& rope_sin, const Tensor& trans_mat, const std::optional<Tensor>& mask) {
    CclScope ccl(*store, c.bridge, *c.mesh, c.topology, c.num_links, c.subdevice);
    reserve(ccl, spatial);
    Tensor x = spatial;
    std::vector<double> seconds;
    auto& mesh = const_cast<ttnn::MeshDevice&>(*c.mesh);
    for (const auto& b : blocks) {
      tt::tt_metal::distributed::Synchronize(mesh, std::nullopt);
      const auto t0 = std::chrono::steady_clock::now();
      x = block_forward(c, ccl, b, x, prompt, temb, N, rope_cos, rope_sin, trans_mat, mask);
      seconds.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    tt::tt_metal::distributed::Synchronize(mesh, std::nullopt);
    ccl.flush();
    return {x, seconds};
  }
};

inline nb::object get(const nb::dict& d, const char* key) { return d[key]; }

inline std::shared_ptr<WanBlocks> make_wan_blocks(const nb::dict& common, const std::vector<nb::dict>& blocks) {
  auto w = std::make_shared<WanBlocks>();
  auto& c = w->c;
  auto cast_opt_cfg = [&](const char* key) {
    return nb::cast<std::optional<ttnn::experimental::prim::MinimalMatmulConfig>>(get(common, key));
  };
  auto cast_ck = [&](const char* key) {
    return nb::cast<std::optional<ttnn::DeviceComputeKernelConfig>>(get(common, key));
  };
  c.tp_axis = nb::cast<uint32_t>(get(common, "tp_axis"));
  c.sp_axis = nb::cast<uint32_t>(get(common, "sp_axis"));
  c.n_local_heads = nb::cast<uint32_t>(get(common, "n_local_heads"));
  c.sdpa_worker_grid_x = nb::cast<uint32_t>(get(common, "sdpa_worker_grid_x"));
  c.norm_eps = nb::cast<float>(get(common, "norm_eps"));
  c.ln_eps = nb::cast<float>(get(common, "ln_eps"));
  c.sdpa_input_dtype = nb::cast<std::optional<ttnn::DataType>>(get(common, "sdpa_input_dtype"));
  c.topology = nb::cast<ttnn::ccl::Topology>(get(common, "topology"));
  c.num_links = nb::cast<uint32_t>(get(common, "num_links"));
  c.subdevice = nb::cast<std::optional<tt::tt_metal::SubDeviceId>>(get(common, "subdevice_id"));
  c.mesh_obj = get(common, "mesh_device");
  c.mesh = &nb::cast<const ttnn::MeshDevice&>(c.mesh_obj);
  c.bridge = get(common, "bridge");
  w->store_obj = get(common, "store");
  w->store = nb::cast<CclStore*>(w->store_obj);
  c.ln_reciprocals = nb::cast<Tensor>(get(common, "ln_reciprocals"));
  c.ring_program_config = nb::cast<ttnn::operations::transformer::SDPAProgramConfig>(get(common, "ring_program_config"));
  c.sdpa_program_config = nb::cast<ttnn::operations::transformer::SDPAProgramConfig>(get(common, "sdpa_program_config"));
  c.mm_ck = cast_ck("mm_ck");
  c.sdpa_ck = cast_ck("sdpa_ck");
  c.ff_ck = cast_ck("ff_ck");
  c.rms_ck = cast_ck("rms_ck");
  c.ln_ck = cast_ck("ln_ck");
  c.cfg_qkv = cast_opt_cfg("cfg_qkv");
  c.cfg_out1 = cast_opt_cfg("cfg_out1");
  c.cfg_q2 = cast_opt_cfg("cfg_q2");
  c.cfg_kv2 = cast_opt_cfg("cfg_kv2");
  c.cfg_out2 = cast_opt_cfg("cfg_out2");
  c.cfg_ff1 = cast_opt_cfg("cfg_ff1");
  c.cfg_ff2 = cast_opt_cfg("cfg_ff2");
  c.ff1_activation = nb::cast<std::optional<ttnn::operations::unary::UnaryWithParam>>(get(common, "ff1_activation"));
  c.fsdp = common.contains("fsdp") ? nb::cast<bool>(common["fsdp"]) : true;
  if (common.contains("ring") && nb::cast<bool>(common["ring"])) {
    c.ring = true;
    auto ag_plan = [&](const char* name) {
      nb::dict d = nb::cast<nb::dict>(common[name]);
      AgPlan p;
      p.strided = nb::cast<bool>(d["strided"]);
      p.cfg = nb::cast<ttnn::experimental::prim::MinimalMatmulConfig>(d["cfg"]);
      p.workers = nb::cast<uint32_t>(d["workers"]);
      p.buffers = nb::cast<uint32_t>(d["buffers"]);
      p.force_transpose = nb::cast<bool>(d["force_transpose"]);
      p.chunks = nb::cast<int32_t>(d["chunks"]);
      p.chunk_sizes = nb::cast<std::vector<uint32_t>>(d["chunk_sizes"]);
      p.ag_x = nb::cast<uint32_t>(d["ag_x"]);
      p.ag_y = nb::cast<uint32_t>(d["ag_y"]);
      return p;
    };
    c.p_qkv = ag_plan("p_qkv");
    c.p_out1 = ag_plan("p_out1");
    c.p_q2 = ag_plan("p_q2");
    c.p_out2 = ag_plan("p_out2");
    c.p_ff1 = ag_plan("p_ff1");
    nb::dict d = nb::cast<nb::dict>(common["p_ff2"]);
    c.p_ff2.rs_x = nb::cast<uint32_t>(d["rs_x"]);
    c.p_ff2.rs_y = nb::cast<uint32_t>(d["rs_y"]);
    c.p_ff2.num_links = nb::cast<uint32_t>(d["num_links"]);
    c.p_ff2.cfg = nb::cast<ttnn::experimental::prim::MinimalMatmulConfig>(d["cfg"]);
    c.p_ff2.buffers = nb::cast<std::optional<uint32_t>>(d["buffers"]);
    c.p_ff2.window = nb::cast<std::optional<uint32_t>>(d["window"]);
    c.p_ff2.chunk_width = nb::cast<uint32_t>(d["chunk_width"]);
    c.p_ff2.workers = nb::cast<uint32_t>(d["workers"]);
  }

  if (common.contains("step")) {
    nb::dict sd = nb::cast<nb::dict>(common["step"]);
    auto st = std::make_unique<Step>();
    auto plan = [&](const char* name) {
      nb::dict d = nb::cast<nb::dict>(sd[name]);
      LinPlan p;
      p.prog1d = nb::cast<std::optional<ttnn::operations::matmul::MatmulProgramConfig>>(d["prog1d"]);
      p.cfg = nb::cast<std::optional<ttnn::experimental::prim::MinimalMatmulConfig>>(d["cfg"]);
      p.ck = nb::cast<std::optional<ttnn::DeviceComputeKernelConfig>>(d["ck"]);
      p.dtype = nb::cast<std::optional<ttnn::DataType>>(d["dtype"]);
      return p;
    };
    st->time_proj_factor = nb::cast<Tensor>(sd["time_proj_factor"]);
    st->te1_w = sd["te1_w"]; st->te1_b = sd["te1_b"]; st->te2_w = sd["te2_w"]; st->te2_b = sd["te2_b"];
    st->tp_w = sd["tp_w"]; st->tp_b = sd["tp_b"]; st->patch_w = sd["patch_w"]; st->patch_b = sd["patch_b"];
    st->scale_shift_table = sd["scale_shift_table"]; st->out_w = sd["out_w"]; st->out_b = sd["out_b"];
    st->te1 = plan("te1"); st->te2 = plan("te2"); st->tproj = plan("tproj"); st->outp = plan("outp");
    st->patch_ck = nb::cast<std::optional<ttnn::DeviceComputeKernelConfig>>(sd["patch_ck"]);
    st->norm_out_ck = nb::cast<std::optional<ttnn::DeviceComputeKernelConfig>>(sd["norm_out_ck"]);
    w->step = std::move(st);
  }
  for (const auto& d : blocks) {
    Block b;
    b.scale_shift_table = get(d, "scale_shift_table");
    b.norm2_w = get(d, "norm2_w");
    b.norm2_b = get(d, "norm2_b");
    b.a1_qkv_w = get(d, "a1_qkv_w");
    b.a1_qkv_b = get(d, "a1_qkv_b");
    b.a1_nq_w = get(d, "a1_nq_w");
    b.a1_nk_w = get(d, "a1_nk_w");
    b.a1_out_w = get(d, "a1_out_w");
    b.a1_out_b = get(d, "a1_out_b");
    b.a1_dummy = get(d, "a1_dummy");
    b.a2_q_w = get(d, "a2_q_w");
    b.a2_q_b = get(d, "a2_q_b");
    b.a2_kv_w = get(d, "a2_kv_w");
    b.a2_kv_b = get(d, "a2_kv_b");
    b.a2_nq_w = get(d, "a2_nq_w");
    b.a2_nk_w = get(d, "a2_nk_w");
    b.a2_out_w = get(d, "a2_out_w");
    b.a2_out_b = get(d, "a2_out_b");
    b.a2_dummy = get(d, "a2_dummy");
    b.ff1_w = get(d, "ff1_w");
    b.ff1_b = get(d, "ff1_b");
    b.ff2_w = get(d, "ff2_w");
    b.ff2_b = get(d, "ff2_b");
    w->blocks.push_back(std::move(b));
  }
  return w;
}

}  // namespace wanblocks
