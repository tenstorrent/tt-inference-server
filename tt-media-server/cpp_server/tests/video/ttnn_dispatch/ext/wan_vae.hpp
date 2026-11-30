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

}  // namespace wanblocks
