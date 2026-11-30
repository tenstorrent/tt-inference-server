// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// The umT5 text encoder of the Wan2.2 pipeline in C++ (tt_dit encoders/t5/model_t5.py and the tail of
// pipelines/wan/text_encoder.py _encode): embedding, 24 layers of self-attention with a relative position bias and a gated
// GELU feed-forward, the final norm, the mask, the gather over the data-parallel axis, repeat and reshape. The tokenizer, the
// upload of the tokens and the mask (sharded over the data-parallel axis) and the relative position ids stay in Python.
// Included by ttnn_wan_cpp.cpp inside its anonymous namespace after wan_blocks.hpp.


namespace wanblocks {

struct T5Layer {
  nb::object q_w, k_w, v_w, o_w, attn_norm_w, ff_norm_w, wi0_w, wi1_w, wo_w, rel_w;
};

struct T5Encoder {
  nb::object mesh_obj, bridge, store_obj;
  const ttnn::MeshDevice* mesh = nullptr;
  CclStore* store = nullptr;
  ttnn::ccl::Topology topology = ttnn::ccl::Topology::Ring;
  uint32_t num_links = 1, tp_axis = 0, dp_axis = 1, local_heads = 0;
  float eps = 1e-6f;
  nb::object tok_w, final_norm_w;
  Tensor position_ids;
  std::vector<T5Layer> layers;
  std::optional<ttnn::experimental::prim::MinimalMatmulConfig> cfg_qkvo, cfg_wi, cfg_wo;
  std::optional<ttnn::operations::unary::UnaryWithParam> gelu;
  std::optional<ttnn::DeviceComputeKernelConfig> lin_ck, wo_ck, norm_ck, hifi4_ck;

  // T5RMSNorm.forward: fp32 round trip around the fused RMS norm
  Tensor rms(const Tensor& x, const nb::object& w) const {
    auto xf = ttnn::typecast(x, ttnn::DataType::FLOAT32);
    auto y = ttnn::experimental::dit_rms_norm_unary_fused(
        xf, eps, param(w), std::nullopt, std::nullopt, std::nullopt, std::nullopt, norm_ck, std::nullopt);
    return ttnn::typecast(y, ttnn::DataType::BFLOAT16);
  }
  Tensor lin(const Tensor& x, const nb::object& w, const std::optional<ttnn::experimental::prim::MinimalMatmulConfig>& cfg,
             const std::optional<ttnn::operations::unary::UnaryWithParam>& act = std::nullopt, bool row_parallel = false) const {
    return ttnn::experimental::minimal_matmul(
        x, param(w), std::nullopt, act, cfg, std::nullopt, std::nullopt, row_parallel ? wo_ck : lin_ck, false);
  }

  Tensor encode(const Tensor& tokens, const Tensor& mask, uint32_t batch_size, uint32_t num_videos) {
    CclScope ccl(*store, bridge, *mesh, topology, num_links, std::nullopt);
    Tensor hidden = ttnn::embedding(tokens, param(tok_w), std::nullopt, ttnn::Layout::TILE);

    // attention mask: (mask - 1) * inf, shaped for the scores
    Tensor amask = ttnn::multiply(ttnn::subtract(mask, 1.0f), std::numeric_limits<float>::infinity());
    if (amask.logical_shape().rank() == 2) {
      amask = ttnn::reshape(amask, ttnn::Shape({amask.logical_shape()[0], 1, 1, amask.logical_shape()[1]}));
    }
    const uint32_t seq = hidden.logical_shape()[hidden.logical_shape().rank() - 2];

    for (const auto& l : layers) {
      // relative position bias of this layer (UMT5 has one per layer) plus the mask
      auto r = ttnn::embedding(position_ids, param(l.rel_w), std::nullopt, ttnn::Layout::TILE);
      auto bias = ttnn::unsqueeze(ttnn::permute(r, ttsl::SmallVector<int64_t>{2, 0, 1}), 0);
      bias = ttnn::add(bias, amask);

      // self-attention
      auto residual = hidden;
      auto h = rms(hidden, l.attn_norm_w);
      auto q = lin(h, l.q_w, cfg_qkvo);
      auto k = lin(h, l.k_w, cfg_qkvo);
      auto v = lin(h, l.v_w, cfg_qkvo);
      auto qkv = ttnn::concat(std::vector<Tensor>{q, k, v}, -1);
      auto [qh, kh, vh] = ttnn::transformer::split_query_key_value_and_split_heads(
          qkv, std::nullopt, local_heads, std::nullopt, true, std::nullopt);
      auto scores = ttnn::matmul(qh, kh);
      scores = ttnn::add(scores, bias);
      scores = ttnn::typecast(scores, ttnn::DataType::FLOAT32);
      auto weights = ttnn::softmax(scores, -1, std::nullopt, hifi4_ck);
      weights = ttnn::typecast(weights, ttnn::DataType::BFLOAT16);
      auto out = ttnn::matmul(weights, vh);
      out = ttnn::transformer::concatenate_heads(out);
      out = ttnn::unsqueeze(out, 0);
      const uint32_t orig_rows = out.logical_shape()[2];
      out = ccl.all_gather_ex(out, 3, tp_axis, true, true);
      auto dense = lin(out, l.o_w, cfg_qkvo);
      dense = ccl.all_gather_ex(dense, 3, tp_axis, true, true);
      if (dense.logical_shape()[2] != orig_rows) throw std::runtime_error("wan t5: unexpected attention output shape");
      {
        const auto& sh = dense.logical_shape();
        dense = ttnn::reshape(dense, ttnn::Shape({sh[1], sh[2], sh[3]}));
      }
      auto x1 = ttnn::add(dense, residual);

      // feed-forward: gated GELU, row-parallel output projection, gather
      auto n = rms(x1, l.ff_norm_w);
      auto g = lin(n, l.wi0_w, cfg_wi, gelu);
      auto lw = lin(n, l.wi1_w, cfg_wi);
      auto gl = ttnn::multiply(g, lw);
      auto y = lin(gl, l.wo_w, cfg_wo, std::nullopt, true);
      y = ccl.reduce_scatter_any(y, -1, tp_axis);
      y = ttnn::unsqueeze(y, 0);
      y = ccl.all_gather_ex(y, 3, tp_axis, true, true);
      y = ttnn::squeeze(y, 0);
      hidden = ttnn::add(y, x1);
    }

    auto out = rms(hidden, final_norm_w);
    out = ttnn::multiply(out, ttnn::unsqueeze(mask, -1));  // zero the padding tokens
    out = ccl.all_gather_ex(out, 0, dp_axis, false, true);
    out = ttnn::repeat(out, ttnn::Shape({1, num_videos, 1}));
    ccl.flush();
    return ttnn::reshape(out, ttnn::Shape({1, batch_size * num_videos, seq, out.logical_shape()[out.logical_shape().rank() - 1]}));
  }
};

inline std::shared_ptr<T5Encoder> make_t5_encoder(const nb::dict& d, const std::vector<nb::dict>& layers) {
  auto e = std::make_shared<T5Encoder>();
  e->mesh_obj = d["mesh_device"];
  e->mesh = &nb::cast<const ttnn::MeshDevice&>(e->mesh_obj);
  e->bridge = d["bridge"];
  e->store_obj = d["store"];
  e->store = nb::cast<CclStore*>(e->store_obj);
  e->topology = nb::cast<ttnn::ccl::Topology>(d["topology"]);
  e->num_links = nb::cast<uint32_t>(d["num_links"]);
  e->tp_axis = nb::cast<uint32_t>(d["tp_axis"]);
  e->dp_axis = nb::cast<uint32_t>(d["dp_axis"]);
  e->local_heads = nb::cast<uint32_t>(d["local_heads"]);
  e->eps = nb::cast<float>(d["eps"]);
  e->tok_w = d["tok_w"];
  e->final_norm_w = d["final_norm_w"];
  e->position_ids = nb::cast<Tensor>(d["position_ids"]);
  e->cfg_qkvo = nb::cast<std::optional<ttnn::experimental::prim::MinimalMatmulConfig>>(d["cfg_qkvo"]);
  e->cfg_wi = nb::cast<std::optional<ttnn::experimental::prim::MinimalMatmulConfig>>(d["cfg_wi"]);
  e->cfg_wo = nb::cast<std::optional<ttnn::experimental::prim::MinimalMatmulConfig>>(d["cfg_wo"]);
  e->gelu = nb::cast<std::optional<ttnn::operations::unary::UnaryWithParam>>(d["gelu"]);
  e->lin_ck = nb::cast<std::optional<ttnn::DeviceComputeKernelConfig>>(d["lin_ck"]);
  e->wo_ck = nb::cast<std::optional<ttnn::DeviceComputeKernelConfig>>(d["wo_ck"]);
  e->norm_ck = nb::cast<std::optional<ttnn::DeviceComputeKernelConfig>>(d["norm_ck"]);
  e->hifi4_ck = nb::cast<std::optional<ttnn::DeviceComputeKernelConfig>>(d["hifi4_ck"]);
  for (const auto& ld : layers) {
    T5Layer l;
    l.q_w = ld["q_w"]; l.k_w = ld["k_w"]; l.v_w = ld["v_w"]; l.o_w = ld["o_w"];
    l.attn_norm_w = ld["attn_norm_w"]; l.ff_norm_w = ld["ff_norm_w"];
    l.wi0_w = ld["wi0_w"]; l.wi1_w = ld["wi1_w"]; l.wo_w = ld["wo_w"]; l.rel_w = ld["rel_w"];
    e->layers.push_back(std::move(l));
  }
  return e;
}

}  // namespace wanblocks
