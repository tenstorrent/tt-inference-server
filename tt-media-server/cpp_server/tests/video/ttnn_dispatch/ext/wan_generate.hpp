// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// WanPipeline.__call__ for the plain Wan2.2 T2V case, in C++: prompts to tokens, the text encoder, the noise schedule, the noise, the latents and
// rope tables on the device, the loop over the denoising steps with the choice of transformer, the gather of the latents, the VAE decode and the
// uint8 video on the host. Everything it calls is C++ already (wan_tokenizer, wan_t5, wan_schedule, wan_noise, wan_host, wan_device_io,
// wan_blocks, wan_denoise, wan_vae). What is handed in from outside, as callables, is the loading of weights (dynamic_load) and the building of
// the C++ block objects, which still go through Python's modules.
// Included by ttnn_wan_cpp.cpp inside its anonymous namespace after the headers above.

namespace wangen {

struct TextEmbedder {  // WanTimeTextImageEmbedding.text_embedder (PixArtAlphaTextProjection): linear with fused GELU, linear
  nb::object w1, b1, w2, b2;
  std::optional<ttnn::DeviceComputeKernelConfig> ck1, ck2;
  std::optional<ttnn::operations::unary::UnaryWithParam> act;
};

struct Generator {
  nb::object mesh_obj, bridge_obj, store_obj;
  const ttnn::MeshDevice* mesh = nullptr;
  wanblocks::CclStore* store = nullptr;
  ttnn::ccl::Topology topology = ttnn::ccl::Topology::Linear;
  uint32_t num_links = 1;
  uint32_t tp_axis = 1, sp_axis = 0, dp_axis = 0, h_axis = 1, w_axis = 0, h_factor = 4, w_factor = 2;
  uint32_t pF = 1, pH = 2, pW = 2, out_channels = 16, head_dim = 128, z_dim = 16;
  uint32_t scale_t = 4, scale_s = 8, num_frames = 81, width = 832, height = 480, max_len = 512;
  uint32_t t_chunk = 0, channel_unit = 32, num_train_timesteps = 1000;
  double boundary_ratio = 0.875;
  std::vector<float> vae_mean, vae_std;
  std::shared_ptr<wantok::Tokenizer> tokenizer;
  std::shared_ptr<wanblocks::T5Encoder> t5;
  std::shared_ptr<wanblocks::Decoder> decoder;
  wanblocks::Unipc solver;
  nb::callable prepare_transformer, prepare_text_encoder, reload_vae, build_blocks, transient_enter, transient_exit;
  TextEmbedder text[2];
  std::map<int, std::shared_ptr<wanblocks::WanBlocks>> blocks;
  double last_denoise_s = 0, last_vae_s = 0;  // seconds of the sampling loop (up to the latents on the host) and of the VAE decode of the last generation

  using Tensor = ttnn::Tensor;

  Tensor text_condition(const TextEmbedder& te, const Tensor& embeds) const {
    auto lin = [&](const Tensor& x, const nb::object& w, const nb::object& b, const std::optional<ttnn::operations::unary::UnaryWithParam>& act,
                   const std::optional<ttnn::DeviceComputeKernelConfig>& ck) {
      const auto ps = x.padded_shape();
      uint64_t rows = 1;
      for (size_t i = 0; i + 1 < ps.rank(); ++i) rows *= ps[i];
      if (rows <= 128) throw std::runtime_error("generate: the 1D linear path of the text embedder is not ported");
      auto wt = wanblocks::param(w);
      const auto wp = wt.padded_shape();
      const auto g = wanblocks::matmul_core_grid(*mesh);
      auto cfg = wanblocks::get_matmul_config(ps[ps.rank() - 2], ps[ps.rank() - 1], wp[wp.rank() - 1], g.x, g.y);
      return ttnn::experimental::minimal_matmul(x, wt, wanblocks::param_opt(b), act, cfg, std::nullopt, std::nullopt, ck, false);
    };
    auto h = lin(embeds, te.w1, te.b1, te.act, te.ck1);
    return lin(h, te.w2, te.b2, std::nullopt, te.ck2);
  }

  // float_to_uint8 of tt_dit: [-1, 1] -> [0, 255] on the device
  static Tensor to_uint8(const Tensor& t) {
    auto x = ttnn::to_layout(t, ttnn::Layout::TILE);
    x = ttnn::add(x, 1.0f);
    x = ttnn::multiply(x, 0.5f * 255.0f);
    x = ttnn::clamp(x, std::optional<std::variant<float, int32_t>>(0.0f), std::optional<std::variant<float, int32_t>>(255.0f));
    x = ttnn::to_layout(x, ttnn::Layout::ROW_MAJOR);
    return ttnn::typecast(x, ttnn::DataType::UINT8);
  }

  std::vector<int> dims_for(std::initializer_list<std::pair<uint32_t, int>> shard) const {
    std::vector<int> d(2, -1);
    for (auto [axis, dim] : shard) d[axis] = dim;
    return d;
  }

  // returns uint8 [B, T, H, W, C] and its shape
  std::pair<std::vector<uint8_t>, std::vector<uint32_t>> generate(
      const std::string& prompt, const std::string& negative_prompt, uint32_t steps, double guidance, double guidance_2,
      double flow_shift, uint64_t seed) {
    using namespace wanblocks;
    const uint32_t B = 1;  // one prompt, one video
    // ---- prompts: clean, tokenize, upload, encode (pos and neg together, as the pipeline does)
    const std::string clean[2] = {wantok::prompt_clean(prompt), wantok::prompt_clean(negative_prompt)};
    const uint32_t dp_size = mesh->shape()[dp_axis];
    std::vector<std::string> all_prompts{clean[0], clean[1]};
    while (all_prompts.size() % dp_size != 0) all_prompts.push_back(" ");
    const uint32_t P = all_prompts.size();
    std::vector<uint32_t> ids;
    std::vector<float> mask_f;
    for (const auto& p : all_prompts) {
      auto [t, m] = tokenizer->encode_t5(p, max_len, 1, 0);
      for (auto v : t) ids.push_back(static_cast<uint32_t>(v));
      for (auto v : m) mask_f.push_back(static_cast<float>(v));
    }
    prepare_text_encoder();
    auto tokens = wandevio::upload<uint32_t>(*mesh, ids, {P, max_len}, ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, dims_for({{dp_axis, 0}}));
    auto mask = wandevio::upload<float>(*mesh, mask_f, {P, max_len}, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, dims_for({{dp_axis, 0}}));
    Tensor all_embeds = t5->encode(tokens, mask, P, 1);  // [1, P, 512, 4096]
    auto take = [&](uint32_t i) {
      const auto& s = all_embeds.logical_shape();
      ttsl::SmallVector<int32_t> begins{0, static_cast<int32_t>(i), 0, 0};
      ttsl::SmallVector<int32_t> ends{static_cast<int32_t>(s[0]), static_cast<int32_t>(i + 1), static_cast<int32_t>(s[2]), static_cast<int32_t>(s[3])};
      ttsl::SmallVector<int32_t> step{1, 1, 1, 1};
      return ttnn::slice(all_embeds, begins, ends, step);
    };
    Tensor prompt_embeds = take(0), negative_embeds = take(1);

    // ---- schedule and noise
    auto [sigmas, alphas, timesteps] = wanblocks_schedule(steps, flow_shift);
    solver.set_schedule(sigmas, alphas, 2, true);
    const uint32_t F = (num_frames - 1) / scale_t + 1, H = height / scale_s, W = width / scale_s;
    auto noise = wannoise::torch_randn_f32(seed, static_cast<uint64_t>(B) * z_dim * F * H * W);
    const uint32_t pf = F / pF, ph = H / pH, pw = W / pW, N = pf * ph * pw;
    const uint32_t divisor = 32 * mesh->shape()[sp_axis];
    const uint32_t padded_n = (N + divisor - 1) / divisor * divisor;
    auto patches = wanhost::patchify_pad(noise.data(), B, z_dim, F, H, W, pF, pH, pW, padded_n);
    const auto sp_dims = dims_for({{sp_axis, 2}});
    Tensor latent = wandevio::upload<float>(*mesh, patches, {1, B, padded_n, pF * pH * pW * z_dim}, ttnn::DataType::FLOAT32, ttnn::Layout::TILE, sp_dims);
    auto [cos_h, sin_h] = wanhost::rope_features(head_dim, F, H, W, pF, pH, pW, padded_n);
    Tensor rope_cos = wandevio::upload<float>(*mesh, cos_h, {1, 1, padded_n, head_dim}, ttnn::DataType::FLOAT32, ttnn::Layout::TILE, sp_dims);
    Tensor rope_sin = wandevio::upload<float>(*mesh, sin_h, {1, 1, padded_n, head_dim}, ttnn::DataType::FLOAT32, ttnn::Layout::TILE, sp_dims);
    std::vector<float> rot(32 * 32, 0.0f);
    for (int i = 0; i < 32; i += 2) {
      rot[i * 32 + (i + 1)] = 1.0f;
      rot[(i + 1) * 32 + i] = -1.0f;
    }
    Tensor trans_mat = wandevio::upload<float>(*mesh, rot, {1, 1, 32, 32}, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, dims_for({}));
    Tensor seq_len = wandevio::upload<uint32_t>(*mesh, std::vector<uint32_t>{N}, {1}, ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, dims_for({}));
    nb::object n_obj = nb::cast(seq_len);

    // ---- denoising
    const auto t_denoise0 = std::chrono::steady_clock::now();
    const double boundary = boundary_ratio * num_train_timesteps;
    bool prepared[2] = {false, false};
    Tensor prompt_buf[2], neg_buf[2];
    const double gs[2] = {guidance, guidance_2};
    for (uint32_t i = 0; i < timesteps.size(); ++i) {
      const double t = timesteps[i];
      const bool warmup_t2 = (i == 1 && timesteps.size() == 2);
      const int idx = (t >= boundary && !warmup_t2) ? 0 : 1;
      prepare_transformer(idx);
      if (!prepared[idx]) {
        prompt_buf[idx] = text_condition(text[idx], prompt_embeds);
        neg_buf[idx] = text_condition(text[idx], negative_embeds);
        prepared[idx] = true;
      }
      auto it = blocks.find(idx);
      if (it == blocks.end()) {
        it = blocks.emplace(idx, nb::cast<std::shared_ptr<WanBlocks>>(build_blocks(idx, latent, prompt_buf[idx], B))).first;
      }
      latent = denoise_step(*it->second, solver, static_cast<int>(i), t, latent, prompt_buf[idx], neg_buf[idx], n_obj, rope_cos, rope_sin,
                            trans_mat, true, gs[idx], B);
    }

    // ---- the latents back to the host: gather over the sequence axis, one device, unpatchify
    auto& any_blocks = *blocks.begin()->second;
    CclScope scope(*store, any_blocks.c.bridge, *mesh, topology, num_links, any_blocks.c.subdevice);
    Tensor gathered = scope.all_gather_ex(latent, 2, sp_axis, true, false);
    scope.flush();
    auto [lat_bytes, lat_shape] = wandevio::download_first_f32(gathered);
    const auto t_vae0 = std::chrono::steady_clock::now();
    last_denoise_s = std::chrono::duration<double>(t_vae0 - t_denoise0).count();
    // [1, B, Npad, I] -> [B, C, F, H, W]
    auto latents_host = wanhost::unpatchify(lat_bytes.data(), B, lat_shape[2], out_channels, F, H, W, pF, pH, pW);

    // ---- VAE
    auto vin = wanhost::vae_input(latents_host.data(), B, z_dim, F, H, W, vae_mean, vae_std, channel_unit, h_factor, w_factor);
    Tensor z = wandevio::upload<float>(
        *mesh, vin.data, {B, F, vin.Hpad, vin.Wpad, vin.Cpad}, ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR,
        dims_for({{h_axis, 2}, {w_axis, 3}}));
    transient_enter();
    reload_vae();
    auto [video, new_h, new_w] = decoder->forward(z, vin.logical_h, t_chunk, vin.logical_w);
    Tensor u8 = to_uint8(video);
    auto [bytes, shape] = wandevio::download_concat<uint8_t>(u8, *mesh, dims_for({{h_axis, 3}, {w_axis, 4}}));
    transient_exit();
    last_vae_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_vae0).count();
    // [B, C, T, Hpad, Wpad] -> [B, T, H, W, C] trimmed to the logical size
    const uint32_t C = shape[1], T = shape[2], Hp = shape[3], Wp = shape[4];
    std::vector<uint8_t> out(static_cast<size_t>(B) * T * new_h * new_w * C);
    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t c = 0; c < C; ++c)
        for (uint32_t t = 0; t < T; ++t)
          for (uint32_t h = 0; h < new_h; ++h)
            for (uint32_t w = 0; w < new_w; ++w)
              out[((((static_cast<size_t>(b) * T + t) * new_h + h) * new_w + w) * C) + c] =
                  bytes[((((static_cast<size_t>(b) * C + c) * T + t) * Hp + h) * Wp) + w];
    return {out, {B, T, new_h, new_w, C}};
  }

  static std::tuple<std::vector<double>, std::vector<double>, std::vector<double>> wanblocks_schedule(uint32_t steps, double shift) {
    return wanblocks::make_flow_schedule(steps, shift, 1000);
  }
};

inline std::shared_ptr<Generator> make_generator(const nb::dict& d) {
  auto g = std::make_shared<Generator>();
  auto u32 = [&](const char* k) { return nb::cast<uint32_t>(d[k]); };
  g->mesh_obj = d["mesh_device"];
  g->mesh = &nb::cast<const ttnn::MeshDevice&>(g->mesh_obj);
  g->bridge_obj = d["bridge"];
  g->store_obj = d["store"];
  g->store = nb::cast<wanblocks::CclStore*>(g->store_obj);
  g->topology = nb::cast<ttnn::ccl::Topology>(d["topology"]);
  g->num_links = u32("num_links");
  g->tp_axis = u32("tp_axis"); g->sp_axis = u32("sp_axis"); g->dp_axis = u32("dp_axis");
  g->h_axis = u32("h_axis"); g->w_axis = u32("w_axis"); g->h_factor = u32("h_factor"); g->w_factor = u32("w_factor");
  g->pF = u32("pF"); g->pH = u32("pH"); g->pW = u32("pW");
  g->out_channels = u32("out_channels"); g->head_dim = u32("head_dim"); g->z_dim = u32("z_dim");
  g->scale_t = u32("scale_t"); g->scale_s = u32("scale_s"); g->num_frames = u32("num_frames");
  g->width = u32("width"); g->height = u32("height"); g->max_len = u32("max_len");
  g->t_chunk = u32("t_chunk"); g->channel_unit = u32("channel_unit"); g->num_train_timesteps = u32("num_train_timesteps");
  g->boundary_ratio = nb::cast<double>(d["boundary_ratio"]);
  g->vae_mean = nb::cast<std::vector<float>>(d["vae_mean"]);
  g->vae_std = nb::cast<std::vector<float>>(d["vae_std"]);
  g->tokenizer = std::make_shared<wantok::Tokenizer>(nb::cast<std::string>(d["tokenizer_model"]));
  g->t5 = nb::cast<std::shared_ptr<wanblocks::T5Encoder>>(d["t5"]);
  g->decoder = nb::cast<std::shared_ptr<wanblocks::Decoder>>(d["decoder"]);
  g->prepare_transformer = nb::cast<nb::callable>(d["prepare_transformer"]);
  g->prepare_text_encoder = nb::cast<nb::callable>(d["prepare_text_encoder"]);
  g->reload_vae = nb::cast<nb::callable>(d["reload_vae"]);
  g->build_blocks = nb::cast<nb::callable>(d["build_blocks"]);
  g->transient_enter = nb::cast<nb::callable>(d["transient_enter"]);
  g->transient_exit = nb::cast<nb::callable>(d["transient_exit"]);
  for (int i = 0; i < 2; ++i) {
    nb::dict td = nb::cast<nb::dict>(nb::cast<nb::list>(d["text"])[i]);
    auto& te = g->text[i];
    te.w1 = td["w1"]; te.b1 = td["b1"]; te.w2 = td["w2"]; te.b2 = td["b2"];
    te.ck1 = nb::cast<std::optional<ttnn::DeviceComputeKernelConfig>>(td["ck1"]);
    te.ck2 = nb::cast<std::optional<ttnn::DeviceComputeKernelConfig>>(td["ck2"]);
    te.act = nb::cast<std::optional<ttnn::operations::unary::UnaryWithParam>>(td["act"]);
  }
  return g;
}

}  // namespace wangen
