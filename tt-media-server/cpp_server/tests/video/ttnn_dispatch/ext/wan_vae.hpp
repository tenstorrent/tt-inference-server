// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// The Wan VAE decoder in C++, built bottom-up. This file: WanCausalConv3d.forward (tt_dit models/vae/vae_wan2_1.py) with its
// halo exchange (neighbor pad over the height and width mesh axes), the causal zero padding in time (with or without the cache of
// the previous chunk), the width mask and the conv3d itself. Included by ttnn_wan_cpp.cpp inside its anonymous namespace.

#include <array>

namespace wanblocks {

struct CausalConv3d {
  nb::object weight_obj, bias_obj, mesh_obj, bridge, store_obj, mask_provider;
  const ttnn::MeshDevice* mesh = nullptr;
  CclStore* store = nullptr;
  ttnn::ccl::Topology topology = ttnn::ccl::Topology::Linear;
  uint32_t num_links = 1;
  uint32_t out_channels = 0;
  std::array<uint32_t, 3> kernel{}, stride{}, internal_padding{}, external_padding{};
  ttnn::experimental::prim::Conv3dConfig conv_config;
  std::optional<ttnn::DeviceComputeKernelConfig> ck;
  ttnn::DataType dtype = ttnn::DataType::BFLOAT16;
  uint32_t h_factor = 1, w_factor = 1, h_axis = 0, w_axis = 1;
  std::map<std::pair<uint32_t, uint32_t>, Tensor> masks;

  Tensor forward_in_scope(
      CclScope& ccl, Tensor x, uint32_t logical_h, const std::optional<Tensor>& cache_x, uint32_t logical_w) {
    int64_t t_front = external_padding[0];
    if (cache_x && t_front > 0) {
      x = ttnn::concat(std::vector<Tensor>{*cache_x, x}, 1);
      t_front -= cache_x->logical_shape()[1];
    }
    const bool h_pad = external_padding[1] > 0 && h_factor > 1;
    const bool w_pad = external_padding[2] > 0 && w_factor > 1;

    // zero the width-padding columns before the halo exchange (neighbor pad cannot mask them)
    if (logical_w > 0 && w_factor > 1 && x.logical_shape()[3] * w_factor > logical_w) {
      const std::pair<uint32_t, uint32_t> key{x.logical_shape()[3], logical_w};
      auto it = masks.find(key);
      if (it == masks.end()) {
        it = masks.emplace(key, nb::cast<Tensor>(mask_provider(key.first, key.second))).first;
      }
      x = ttnn::multiply(x, it->second);
    }

    const bool fuse_t_front = t_front > 0 && h_pad;
    if (t_front > 0 && !fuse_t_front) {
      const auto& s = x.logical_shape();
      auto flat = ttnn::reshape(x, ttnn::Shape({s[0], s[1], s[2] * s[3], s[4]}));
      flat = ttnn::pad(flat, ttsl::SmallVector<std::array<uint32_t, 2>>{{0, 0}, {static_cast<uint32_t>(t_front), 0}, {0, 0}, {0, 0}}, 0.0f);
      x = ttnn::reshape(flat, ttnn::Shape({s[0], s[1] + static_cast<uint32_t>(t_front), s[2], s[3], s[4]}));
    }

    if (h_pad || w_pad) {
      std::vector<int32_t> dims;
      std::vector<uint32_t> pad_left, pad_right, axes;
      std::vector<tt::tt_metal::GlobalSemaphore> sems;
      std::vector<size_t> links;
      auto num_links_for = [&](int dim) {
        uint32_t upper = 1;
        for (int i = 0; i < dim; ++i) upper *= x.logical_shape()[i];
        return static_cast<size_t>(std::min(upper, num_links));
      };
      if (h_pad) {
        dims.push_back(2);
        pad_left.push_back(external_padding[1]);
        pad_right.push_back(external_padding[1]);
        axes.push_back(h_axis);
        sems.push_back(ccl.np_semaphore(h_axis));
        links.push_back(num_links_for(2));
      }
      if (w_pad) {
        dims.push_back(3);
        pad_left.push_back(external_padding[2]);
        pad_right.push_back(external_padding[2]);
        axes.push_back(w_axis);
        sems.push_back(ccl.np_semaphore(w_axis));
        links.push_back(num_links_for(3));
      }
      const uint32_t fused_logical_h =
          (h_pad && x.logical_shape()[2] * h_factor > logical_h) ? logical_h : 0;
      const uint32_t fused_t_front = fuse_t_front ? static_cast<uint32_t>(t_front) : 0;
      auto barrier = ccl.barrier_semaphore(axes[0]);
      std::vector<uint32_t> in_shape = shape_vec(x);
      std::vector<int> dims_i(dims.begin(), dims.end());
      auto buffer = ccl.np_buffer(in_shape, dims_i, pad_left, pad_right, x.dtype(), fused_t_front);
      x = ttnn::experimental::neighbor_pad_async(
          x, dims, pad_left, pad_right, "zeros", axes, sems, std::vector<tt::tt_metal::GlobalSemaphore>{barrier}, links,
          std::nullopt, ttnn::ccl::Topology::Linear, buffer, fused_logical_h, fused_t_front);
    }

    return ttnn::experimental::conv3d(
        x, param(weight_obj), const_cast<ttnn::MeshDevice*>(mesh), param(bias_obj), conv_config, dtype, out_channels,
        kernel, stride, internal_padding, std::array<uint32_t, 3>{1, 1, 1}, "zeros", 1, std::nullopt, ck);
  }

  Tensor forward(const Tensor& x, uint32_t logical_h, const std::optional<Tensor>& cache_x, uint32_t logical_w) {
    CclScope ccl(*store, bridge, *mesh, topology, num_links, std::nullopt);
    auto out = forward_in_scope(ccl, x, logical_h, cache_x, logical_w);
    ccl.flush();
    return out;
  }
};

inline std::shared_ptr<CausalConv3d> make_causal_conv3d(const nb::dict& d) {
  auto c = std::make_shared<CausalConv3d>();
  c->weight_obj = d["weight"];
  c->bias_obj = d["bias"];
  c->mesh_obj = d["mesh_device"];
  c->mesh = &nb::cast<const ttnn::MeshDevice&>(c->mesh_obj);
  c->bridge = d["bridge"];
  c->store_obj = d["store"];
  c->store = nb::cast<CclStore*>(c->store_obj);
  c->mask_provider = d["mask_provider"];
  c->topology = nb::cast<ttnn::ccl::Topology>(d["topology"]);
  c->num_links = nb::cast<uint32_t>(d["num_links"]);
  c->out_channels = nb::cast<uint32_t>(d["out_channels"]);
  c->kernel = nb::cast<std::array<uint32_t, 3>>(d["kernel_size"]);
  c->stride = nb::cast<std::array<uint32_t, 3>>(d["stride"]);
  c->internal_padding = nb::cast<std::array<uint32_t, 3>>(d["internal_padding"]);
  c->external_padding = nb::cast<std::array<uint32_t, 3>>(d["external_padding"]);
  c->conv_config = nb::cast<ttnn::experimental::prim::Conv3dConfig>(d["conv_config"]);
  c->ck = nb::cast<std::optional<ttnn::DeviceComputeKernelConfig>>(d["compute_kernel_config"]);
  c->dtype = nb::cast<ttnn::DataType>(d["dtype"]);
  c->h_factor = nb::cast<uint32_t>(d["h_factor"]);
  c->w_factor = nb::cast<uint32_t>(d["w_factor"]);
  c->h_axis = nb::cast<uint32_t>(d["h_axis"]);
  c->w_axis = nb::cast<uint32_t>(d["w_axis"]);
  return c;
}


// The cache of the previous chunk, one slot per cached conv of the decoder (feat_cache and feat_idx of the Python decoder).
struct FeatCache {
  std::vector<std::optional<Tensor>> slots;
  std::vector<char> rep;  // the "Rep" marker of the upsample3d first chunk (a string in the Python cache)
  uint32_t idx = 0;
  void reset(uint32_t n) {
    slots.assign(n, std::nullopt);
    rep.assign(n, 0);
    idx = 0;
  }
  void begin_chunk() { idx = 0; }
};

inline Tensor slice_frames(const Tensor& x, uint32_t t_start) {
  const auto& s = x.logical_shape();
  ttsl::SmallVector<int32_t> begins{0, static_cast<int32_t>(t_start), 0, 0, 0};
  ttsl::SmallVector<int32_t> ends{
      static_cast<int32_t>(s[0]), static_cast<int32_t>(s[1]), static_cast<int32_t>(s[2]), static_cast<int32_t>(s[3]),
      static_cast<int32_t>(s[4])};
  ttsl::SmallVector<int32_t> step{1, 1, 1, 1, 1};
  return ttnn::slice(x, begins, ends, step);
}

// WanResidualBlock: [shortcut linear] ; RMS norm + SiLU ; causal conv ; RMS norm + SiLU ; causal conv ; add.
struct ResidualBlock {
  nb::object norm1_w, norm2_w, sc_w, sc_b;
  std::shared_ptr<CausalConv3d> conv1, conv2;
  float eps = 1e-12f;
  bool has_shortcut = false;
  std::optional<ttnn::DeviceComputeKernelConfig> norm_ck, mm_ck;

  Tensor rms_silu(const Tensor& x, const nb::object& w) const {
    return ttnn::experimental::dit_rms_norm_unary_fused(
        x, eps, param(w), std::nullopt, std::nullopt, std::nullopt, std::nullopt, norm_ck,
        ttnn::operations::unary::UnaryWithParam{ttnn::operations::unary::UnaryOpType::SILU});
  }

  // Linear.forward as _linear runs it for rows above 128: minimal_matmul with the block config of the tables
  Tensor shortcut(const Tensor& x) const {
    const auto ps = x.padded_shape();
    uint64_t total_rows = 1;
    for (size_t i = 0; i + 1 < ps.rank(); ++i) total_rows *= ps[i];
    if (total_rows <= 128) throw std::runtime_error("wan vae: the 1D linear path is not ported");
    auto w = param(sc_w);
    const auto g = conv1->mesh->compute_with_storage_grid_size();
    auto cfg = get_matmul_config(ps[ps.rank() - 2], ps[ps.rank() - 1], w.padded_shape()[w.padded_shape().rank() - 1], g.x, g.y);
    return ttnn::experimental::minimal_matmul(
        x, w, param_opt(sc_b), std::nullopt, cfg, std::nullopt, std::nullopt, mm_ck, false);
  }

  Tensor forward_in_scope(
      CclScope& ccl, const Tensor& x_tile, uint32_t logical_h, FeatCache* fc, uint32_t logical_w) {
    Tensor h = has_shortcut ? shortcut(x_tile) : x_tile;
    Tensor x = ttnn::to_layout(rms_silu(x_tile, norm1_w), ttnn::Layout::ROW_MAJOR);
    auto run_conv = [&](CausalConv3d& conv, const Tensor& in) {
      if (fc == nullptr) return conv.forward_in_scope(ccl, in, logical_h, std::nullopt, logical_w);
      const uint32_t idx = fc->idx;
      const uint32_t t = in.logical_shape()[1];
      Tensor cache_x = slice_frames(in, t - 2);
      if (cache_x.logical_shape()[1] < 2 && fc->slots[idx]) {
        const auto& prev = *fc->slots[idx];
        cache_x = ttnn::concat(std::vector<Tensor>{slice_frames(prev, prev.logical_shape()[1] - 1), cache_x}, 1);
      }
      Tensor out = conv.forward_in_scope(ccl, in, logical_h, fc->slots[idx], logical_w);
      fc->slots[idx] = cache_x;
      fc->idx++;
      return out;
    };
    Tensor c1 = run_conv(*conv1, x);
    x = rms_silu(c1, norm2_w);
    Tensor c2 = run_conv(*conv2, x);
    return ttnn::add(h, ttnn::to_layout(c2, ttnn::Layout::TILE));
  }

  Tensor forward(const Tensor& x_tile, uint32_t logical_h, FeatCache* fc, uint32_t logical_w) {
    CclScope ccl(*conv1->store, conv1->bridge, *conv1->mesh, conv1->topology, conv1->num_links, std::nullopt);
    auto out = forward_in_scope(ccl, x_tile, logical_h, fc, logical_w);
    ccl.flush();
    return out;
  }
};

inline std::shared_ptr<ResidualBlock> make_residual_block(const nb::dict& d) {
  auto b = std::make_shared<ResidualBlock>();
  b->norm1_w = d["norm1_w"];
  b->norm2_w = d["norm2_w"];
  b->has_shortcut = !d["sc_w"].is_none();
  b->sc_w = d["sc_w"];
  b->sc_b = d["sc_b"];
  b->conv1 = nb::cast<std::shared_ptr<CausalConv3d>>(d["conv1"]);
  b->conv2 = nb::cast<std::shared_ptr<CausalConv3d>>(d["conv2"]);
  b->eps = nb::cast<float>(d["eps"]);
  b->norm_ck = nb::cast<std::optional<ttnn::DeviceComputeKernelConfig>>(d["norm_ck"]);
  b->mm_ck = nb::cast<std::optional<ttnn::DeviceComputeKernelConfig>>(d["mm_ck"]);
  return b;
}


inline Tensor slice_range(const Tensor& x, uint32_t t0, uint32_t t1) {
  const auto& s = x.logical_shape();
  ttsl::SmallVector<int32_t> begins{0, static_cast<int32_t>(t0), 0, 0, 0};
  ttsl::SmallVector<int32_t> ends{
      static_cast<int32_t>(s[0]), static_cast<int32_t>(t1), static_cast<int32_t>(s[2]), static_cast<int32_t>(s[3]),
      static_cast<int32_t>(s[4])};
  ttsl::SmallVector<int32_t> step{1, 1, 1, 1, 1};
  return ttnn::slice(x, begins, ends, step);
}

// zero frames in front of the time axis: reshape to (B, T, H*W, C), pad, reshape back
inline Tensor pad_front_frames(const Tensor& x, uint32_t pad_t) {
  const auto& s = x.logical_shape();
  auto flat = ttnn::reshape(x, ttnn::Shape({s[0], s[1], s[2] * s[3], s[4]}));
  flat = ttnn::pad(flat, ttsl::SmallVector<std::array<uint32_t, 2>>{{0, 0}, {pad_t, 0}, {0, 0}, {0, 0}}, 0.0f);
  return ttnn::reshape(flat, ttnn::Shape({s[0], s[1] + pad_t, s[2], s[3], s[4]}));
}

// (B, T, H, W, 2C) -> (B, 2T, H, W, C): the temporal doubling of upsample3d
inline Tensor double_time(const Tensor& x, uint32_t C) {
  const auto& s = x.logical_shape();
  auto a = ttnn::reshape(x, ttnn::Shape({s[0], s[1], s[2], s[3], 2, C}));
  a = ttnn::permute(a, ttsl::SmallVector<int64_t>{0, 1, 4, 2, 3, 5});
  return ttnn::reshape(a, ttnn::Shape({s[0], s[1] * 2, s[2], s[3], C}));
}

struct ResampleResult {
  Tensor x;
  uint32_t logical_h, logical_w;
};

// WanResample for the decoder: mode upsample2d or upsample3d (the downsample modes belong to the encoder).
struct Resample {
  std::shared_ptr<CausalConv3d> conv, time_conv;  // time_conv only for upsample3d
  bool is_3d = false;

  ResampleResult forward_in_scope(
      CclScope& ccl, Tensor x, uint32_t logical_h, FeatCache* fc, uint32_t logical_w) {
    const auto& s0 = x.logical_shape();
    const uint32_t B = s0[0], T = s0[1], H = s0[2], W = s0[3], C = s0[4];
    if (is_3d) {
      if (fc != nullptr) {
        const uint32_t idx = fc->idx;
        if (!fc->slots[idx] && !fc->rep[idx]) {
          fc->idx++;
          if (T > 2) {
            auto x_first = slice_range(x, 0, 1);
            auto x_rest = slice_range(x, 1, T);
            auto x_time_rest = time_conv->forward_in_scope(ccl, x_rest, logical_h, std::nullopt, logical_w);
            auto doubled = double_time(x_time_rest, C);
            x = ttnn::concat(std::vector<Tensor>{x_first, doubled}, 1);
            const uint32_t rest_t = x_rest.logical_shape()[1];
            const uint32_t cache_start = rest_t > 2 ? rest_t - 2 : 0;
            Tensor cache_x = slice_range(x_rest, cache_start, rest_t);
            if (cache_x.logical_shape()[1] < 2) cache_x = pad_front_frames(cache_x, 2 - cache_x.logical_shape()[1]);
            fc->slots[idx] = cache_x;
          } else {
            fc->rep[idx] = 1;
          }
        } else {
          const bool is_rep = fc->rep[idx] != 0;
          const uint32_t t_start = T >= 2 ? T - 2 : 0;  // x[:, T-2:], or the whole chunk when it has one frame
          Tensor cache_x = slice_range(x, t_start, T);
          if (cache_x.logical_shape()[1] < 2 && fc->slots[idx] && !is_rep) {
            const auto& prev = *fc->slots[idx];
            cache_x = ttnn::concat(
                std::vector<Tensor>{slice_range(prev, prev.logical_shape()[1] - 1, prev.logical_shape()[1]), cache_x}, 1);
          }
          if (cache_x.logical_shape()[1] < 2 && is_rep) cache_x = pad_front_frames(cache_x, 1);
          Tensor x_time = is_rep ? time_conv->forward_in_scope(ccl, x, logical_h, std::nullopt, logical_w)
                                 : time_conv->forward_in_scope(ccl, x, logical_h, fc->slots[idx], logical_w);
          fc->slots[idx] = cache_x;
          fc->rep[idx] = 0;
          fc->idx++;
          x = double_time(x_time, C);
        }
      } else {
        auto x_first = slice_range(x, 0, 1);
        if (T > 2) {
          auto x_rest = slice_range(x, 1, T);
          auto x_time_rest = time_conv->forward_in_scope(ccl, x_rest, logical_h, std::nullopt, logical_w);
          x = ttnn::concat(std::vector<Tensor>{x_first, double_time(x_time_rest, C)}, 1);
        }
      }
    }
    // upsample (x2, nearest) then the spatial conv at the upsampled resolution
    const uint32_t T2 = x.logical_shape()[1];
    auto nhwc = ttnn::reshape(x, ttnn::Shape({B * T2, H, W, C}));
    auto up = ttnn::upsample(nhwc, 2);
    logical_h *= 2;
    if (logical_w > 0) logical_w *= 2;
    const uint32_t H2 = up.logical_shape()[1], W2 = up.logical_shape()[2];
    auto up5 = ttnn::reshape(up, ttnn::Shape({B, T2, H2, W2, C}));
    return {conv->forward_in_scope(ccl, up5, logical_h, std::nullopt, logical_w), logical_h, logical_w};
  }

  std::tuple<Tensor, uint32_t, uint32_t> forward(const Tensor& x, uint32_t logical_h, FeatCache* fc, uint32_t logical_w) {
    CclScope ccl(*conv->store, conv->bridge, *conv->mesh, conv->topology, conv->num_links, std::nullopt);
    auto r = forward_in_scope(ccl, x, logical_h, fc, logical_w);
    ccl.flush();
    return {r.x, r.logical_h, r.logical_w};
  }
};

inline std::shared_ptr<Resample> make_resample(const nb::dict& d) {
  auto r = std::make_shared<Resample>();
  r->conv = nb::cast<std::shared_ptr<CausalConv3d>>(d["conv"]);
  r->is_3d = nb::cast<bool>(d["is_3d"]);
  if (r->is_3d) r->time_conv = nb::cast<std::shared_ptr<CausalConv3d>>(d["time_conv"]);
  return r;
}

}  // namespace wanblocks
