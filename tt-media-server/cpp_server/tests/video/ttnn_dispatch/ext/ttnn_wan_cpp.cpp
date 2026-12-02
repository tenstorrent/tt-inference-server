// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// Wan2.2 transformer pieces that run their ttnn operations with direct C++ calls. Python (tt_dit) keeps the model,
// the weights and the CCL state; it hands the tensors to these functions, so a piece is one crossing instead of
// several. Every function mirrors the Python code it replaces line by line (see wan_cpp_shim.py).

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <atomic>
#include <exception>
#include <mutex>
#include <optional>
#include <thread>
#include <type_traits>
#include <variant>
#include <vector>

#include <ttnn/operations/data_movement/permute/permute.hpp>
#include <ttnn/operations/data_movement/repeat/repeat.hpp>
#include <ttnn/operations/embedding/embedding.hpp>
#include <ttnn/operations/experimental/transformer/dit_rms_norm_unary_fused/dit_rms_norm_unary_fused.hpp>
#include <ttnn/operations/normalization/softmax/softmax.hpp>
#include <ttnn/operations/transformer/split_query_key_value_and_split_heads/split_query_key_value_and_split_heads.hpp>
#include <ttnn/distributed/api.hpp>
#include <ttnn/distributed/distributed_tensor.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/ccl/mesh_partition/mesh_partition.hpp>
#include <ttnn/operations/eltwise/unary/unary_composite.hpp>
#include <ttnn/operations/pool/upsample/upsample.hpp>
#include <ttnn/operations/core/to_layout/to_layout_op.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/pad/pad.hpp>
#include <ttnn/operations/experimental/ccl/neighbor_pad_async/neighbor_pad_async.hpp>
#include <ttnn/operations/experimental/conv3d/conv3d.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/tensor/serialization.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/squeeze/squeeze.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/data_movement/chunk/chunk.hpp>
#include <ttnn/operations/data_movement/unsqueeze/unsqueeze.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/experimental/ccl/dit_fused_distributed_rmsnorm/dit_fused_distributed_rmsnorm.hpp>
#include <ttnn/operations/experimental/ccl/all_gather_async/all_gather_async.hpp>
#include <ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/reduce_scatter_minimal_async.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/operations/experimental/ccl/all_gather_minimal_matmul_async/all_gather_minimal_matmul_async.hpp>
#include <ttnn/operations/experimental/ccl/minimal_matmul_strided_reduce_scatter_async/minimal_matmul_strided_reduce_scatter_async.hpp>
#include <ttnn/operations/experimental/ccl/strided_all_gather_minimal_matmul_async/strided_all_gather_minimal_matmul_async.hpp>
#include <ttnn/operations/experimental/minimal_matmul/minimal_matmul.hpp>
#include <ttnn/operations/experimental/minimal_matmul/minimal_matmul_split.hpp>
#include <ttnn/operations/experimental/transformer/dit_minimal_matmul_addcmul_fused/dit_minimal_matmul_addcmul_fused.hpp>
#include <ttnn/operations/experimental/transformer/nlp_create_qkv_heads/nlp_create_qkv_heads.hpp>
#include <ttnn/operations/transformer/concatenate_heads/concatenate_heads.hpp>
#include <ttnn/operations/transformer/sdpa/sdpa.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "wan_noise.hpp"
#include "wan_tokenizer.hpp"

namespace nb = nanobind;

namespace {

// WanTransformerBlock.forward, first lines:
//   shifted = scale_shift_table + temb
//   shift_msa, scale_msa, gate_msa, c_shift, c_scale, c_gate = ttnn.chunk(shifted, 6, dim=2)
//   gate_msa, c_gate = typecast(gate_msa, bf16), typecast(c_gate, bf16)    # addcmul is less accurate with an fp32 gate
//   the two norms later take (1.0 + scale) as their dynamic weight, so it is computed here
// Returns {shift_msa, 1 + scale_msa, gate_msa(bf16), c_shift, 1 + c_scale, c_gate(bf16)}.
std::vector<ttnn::Tensor> block_modulation(const ttnn::Tensor& scale_shift_table, const ttnn::Tensor& temb) {
  const auto shifted = ttnn::add(scale_shift_table, temb);
  auto chunks = ttnn::chunk(shifted, 6, 2);
  if (chunks.size() != 6) {
    throw std::runtime_error("block_modulation: expected 6 chunks of the timestep embedding");
  }
  return {chunks[0],
          ttnn::add(chunks[1], 1.0f),
          ttnn::typecast(chunks[2], ttnn::DataType::BFLOAT16),
          chunks[3],
          ttnn::add(chunks[4], 1.0f),
          ttnn::typecast(chunks[5], ttnn::DataType::BFLOAT16)};
}

// WanAttention.forward, self-attention with sequence parallelism (ring SDPA), from "create_heads(v)" to the
// unsqueeze after concatenate_heads:
//   v_BHNE = nlp_create_qkv_heads(v_1BNF, num_heads=n_local_heads, num_kv_heads=0, transpose_k_heads=False)[0]
//   v and the dummy joint tensor are cast to sdpa_input_dtype when it is set and they differ
//   spatial, _, _ = ring_joint_scaled_dot_product_attention(q, k, v, dummy, dummy, dummy, persistent_output_buffer_k=buf_k,
//       persistent_output_buffer_v=buf_v, joint_strategy="rear", logical_n=N, program_config=..., compute_kernel_config=...,
//       dim=2, multi_device_global_semaphore=..., num_links=..., cluster_axis=..., mesh_device=..., topology=...,
//       subdevice_id=..., ccl_core_grid_offset=(ccl_x, 0), use_column_major_ccl=True)
//   spatial_1BND = unsqueeze(concatenate_heads(spatial), 0)
ttnn::Tensor attention_core_ring(
    const ttnn::Tensor& q_BHNE,
    const ttnn::Tensor& k_BHNE,
    const ttnn::Tensor& v_1BNF,
    const ttnn::Tensor& dummy_joint,
    ttnn::Tensor& persistent_output_buffer_k,
    ttnn::Tensor& persistent_output_buffer_v,
    const std::vector<tt::tt_metal::GlobalSemaphore>& semaphores,
    const ttnn::operations::transformer::SDPAProgramConfig& program_config,
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config,
    uint32_t n_local_heads,
    const std::variant<uint32_t, ttnn::Tensor>& logical_n,
    uint32_t num_links,
    uint32_t cluster_axis,
    const ttnn::MeshDevice& mesh_device,
    ttnn::ccl::Topology topology,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    uint32_t ccl_core_grid_offset_x,
    std::optional<ttnn::DataType> sdpa_input_dtype) {
  auto [v_BHNE, v_unused_k, v_unused_v] = ttnn::experimental::nlp_create_qkv_heads(
      v_1BNF, std::nullopt, n_local_heads, std::optional<uint32_t>(0), false);
  auto dummy = dummy_joint;
  auto v = v_BHNE;
  if (sdpa_input_dtype.has_value()) {
    if (v.dtype() != *sdpa_input_dtype) v = ttnn::typecast(v, *sdpa_input_dtype);
    if (dummy.dtype() != *sdpa_input_dtype) dummy = ttnn::typecast(dummy, *sdpa_input_dtype);
  }
  // N arrives as an int or, in the pipeline, as a uint32 device tensor (so that a trace can change it).
  const ttnn::transformer::LogicalLength logical_n_length = std::visit(
      [](const auto& n) -> ttnn::transformer::LogicalLength {
        if constexpr (std::is_same_v<std::decay_t<decltype(n)>, uint32_t>) {
          return static_cast<std::size_t>(n);
        } else {
          return n;
        }
      },
      logical_n);
  auto outputs = ttnn::transformer::ring_joint_scaled_dot_product_attention(
      q_BHNE,
      k_BHNE,
      v,
      dummy,
      dummy,
      dummy,
      persistent_output_buffer_k,
      persistent_output_buffer_v,
      "rear",
      logical_n_length,
      ttnn::transformer::LogicalLength{static_cast<std::size_t>(0)},
      program_config,
      2,
      semaphores,
      num_links,
      cluster_axis,
      mesh_device,
      topology,
      subdevice_id,
      tt::tt_metal::CoreCoord{ccl_core_grid_offset_x, 0},
      false,
      false,
      false,
      std::nullopt,
      compute_kernel_config,
      ttnn::ccl::CoreAllocationStrategy::COL_MAJOR);
  auto spatial = ttnn::transformer::concatenate_heads(std::get<0>(outputs));
  return ttnn::unsqueeze(spatial, 0);
}

// ttnn.experimental.minimal_matmul_split with the same arguments and defaults, called through C++ directly. This is
// the call ColParallelLinear.forward makes for a fused projection with `chunks` (QKV of self-attention, KV of
// cross-attention). Python still picks the matmul config from its block-size tables and hands it in.
std::vector<ttnn::Tensor> minimal_matmul_split(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    int32_t chunks,
    int32_t dim,
    const std::optional<ttnn::Tensor>& bias_tensor,
    std::optional<ttnn::operations::unary::UnaryWithParam> fused_activation,
    const std::optional<ttnn::experimental::prim::MinimalMatmulConfig>& config,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    std::optional<ttnn::DataType> dtype,
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config,
    bool fuse_swiglu) {
  return ttnn::experimental::minimal_matmul_split(
      input_tensor, weight_tensor, chunks, dim, bias_tensor, fused_activation, config, memory_config, dtype,
      compute_kernel_config, fuse_swiglu);
}

// ttnn.experimental.dit_minimal_matmul_addcmul_fused with the same arguments and defaults, called through C++ directly:
// output = addcmul_a + scalar * (input @ weight + bias) * addcmul_b. This is the output projection (to_out) of the
// attention blocks, with the gated residual fused into the matmul. Python still picks the matmul config.
ttnn::Tensor dit_minimal_matmul_addcmul_fused(
    const ttnn::Tensor& matmul_input_tensor,
    const ttnn::Tensor& matmul_weight_tensor,
    float scalar,
    const ttnn::Tensor& addcmul_input_tensor1,
    const ttnn::Tensor& addcmul_input_tensor2,
    const std::optional<ttnn::Tensor>& bias_tensor,
    const std::optional<ttnn::experimental::prim::MinimalMatmulConfig>& config,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    std::optional<ttnn::DataType> dtype,
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config) {
  return ttnn::experimental::dit_minimal_matmul_addcmul_fused(
      matmul_input_tensor, matmul_weight_tensor, scalar, addcmul_input_tensor1, addcmul_input_tensor2, bias_tensor,
      config, memory_config, dtype, compute_kernel_config);
}

// The remaining device calls of the transformer, each with the same arguments and defaults as the Python op.
// CCLManager.all_gather / reduce_scatter keep their reshapes, hyper-parameters, buffers and semaphores in Python and
// make this one call; _linear makes the minimal_matmul call; the block makes addcmul; cross-attention makes sdpa.
ttnn::Tensor all_gather_async(
    const ttnn::Tensor& input_tensor,
    const std::optional<ttnn::Tensor>& persistent_output_buffer,
    int32_t dim,
    const std::vector<tt::tt_metal::GlobalSemaphore>& multi_device_global_semaphore,
    std::optional<uint32_t> num_links,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    ttnn::ccl::Topology topology,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    std::optional<uint32_t> cluster_axis,
    bool use_optimal_ccl_for_llama,
    const std::optional<tt::tt_metal::GlobalSemaphore>& barrier_semaphore,
    bool use_all_gather_async_via_broadcast,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel,
    bool reverse_order,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grid) {
  return ttnn::experimental::all_gather_async(
      input_tensor, persistent_output_buffer, dim, multi_device_global_semaphore, num_links, memory_config, topology,
      subdevice_id, cluster_axis, use_optimal_ccl_for_llama, barrier_semaphore, use_all_gather_async_via_broadcast,
      chunks_per_sync, num_workers_per_link, num_buffers_per_channel, reverse_order, sub_core_grid);
}

ttnn::Tensor reduce_scatter_minimal_async(
    const ttnn::Tensor& input_tensor,
    const std::optional<std::vector<ttnn::Tensor>>& persistent_output_buffers,
    int32_t dim,
    const std::vector<tt::tt_metal::GlobalSemaphore>& multi_device_global_semaphore,
    const std::optional<tt::tt_metal::GlobalSemaphore>& barrier_semaphore,
    std::optional<uint32_t> num_links,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    const std::optional<ttnn::MemoryConfig>& intermediate_memory_config,
    ttnn::ccl::Topology topology,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    std::optional<uint32_t> cluster_axis,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel,
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config) {
  return ttnn::experimental::reduce_scatter_minimal_async(
      input_tensor, persistent_output_buffers, dim, multi_device_global_semaphore, barrier_semaphore, num_links,
      memory_config, intermediate_memory_config, topology, subdevice_id, cluster_axis, chunks_per_sync,
      num_workers_per_link, num_buffers_per_channel, compute_kernel_config);
}

// Single-tensor input only (the list form, used by one RowParallelLinear branch, stays in Python).
ttnn::Tensor minimal_matmul(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    const std::optional<ttnn::Tensor>& bias_tensor,
    std::optional<ttnn::operations::unary::UnaryWithParam> fused_activation,
    const std::optional<ttnn::experimental::prim::MinimalMatmulConfig>& config,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    std::optional<ttnn::DataType> dtype,
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config,
    bool fuse_swiglu) {
  return ttnn::experimental::minimal_matmul(
      input_tensor, weight_tensor, bias_tensor, fused_activation, config, memory_config, dtype, compute_kernel_config,
      fuse_swiglu);
}

ttnn::Tensor addcmul(const ttnn::Tensor& a, const ttnn::Tensor& b, const ttnn::Tensor& c, float value,
                     const std::optional<ttnn::MemoryConfig>& memory_config) {
  return ttnn::addcmul(a, b, c, value, memory_config, std::nullopt);
}

// The first ten arguments of ttnn.transformer.scaled_dot_product_attention (all the Wan call sites use); the windowed
// and sink arguments keep their defaults.
ttnn::Tensor scaled_dot_product_attention(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& v,
    const std::optional<ttnn::Tensor>& attn_mask,
    bool is_causal,
    std::optional<float> scale,
    std::optional<uint32_t> sliding_window_size,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config,
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config) {
  return ttnn::transformer::scaled_dot_product_attention(
      q, k, v, attn_mask, is_causal, scale, sliding_window_size, memory_config, program_config, compute_kernel_config);
}

// ttnn.experimental.dit_fused_distributed_rmsnorm and ...layernorm with the same arguments and defaults, called through C++
// directly. DistributedRMSNorm.forward / DistributedLayerNorm.forward make this one device call; the weight handling, the
// stats-buffer cache and the semaphores stay in Python and arrive as arguments.
ttnn::Tensor dit_fused_distributed_rmsnorm(
    const ttnn::Tensor& input_tensor,
    std::optional<uint32_t> cluster_axis,
    const ttnn::MeshDevice& mesh_device,
    const std::vector<tt::tt_metal::GlobalSemaphore>& multi_device_global_semaphore,
    ttnn::ccl::Topology topology,
    float epsilon,
    uint32_t num_heads_per_device,
    bool per_head_norm,
    const std::optional<ttnn::Tensor>& weight,
    const std::optional<ttnn::Tensor>& bias,
    const std::optional<ttnn::Tensor>& transformation_mat,
    const std::optional<ttnn::Tensor>& rope_cos,
    const std::optional<ttnn::Tensor>& rope_sin,
    const std::optional<ttnn::DataType>& dtype,
    const std::optional<ttnn::Tensor>& persistent_output_buffer,
    std::optional<size_t> num_preferred_links,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<ttnn::Tensor>& affine_tile_row_map) {
  return ttnn::experimental::dit_fused_distributed_rmsnorm(
      input_tensor, cluster_axis, mesh_device, multi_device_global_semaphore, topology, epsilon, num_heads_per_device,
      per_head_norm, weight, bias, transformation_mat, rope_cos, rope_sin, dtype, persistent_output_buffer,
      num_preferred_links, subdevice_id, memory_config, compute_kernel_config, affine_tile_row_map);
}

ttnn::Tensor dit_fused_distributed_layernorm(
    const ttnn::Tensor& input_tensor,
    std::optional<uint32_t> cluster_axis,
    const ttnn::MeshDevice& mesh_device,
    const std::vector<tt::tt_metal::GlobalSemaphore>& multi_device_global_semaphore,
    ttnn::ccl::Topology topology,
    float epsilon,
    uint32_t num_heads_per_device,
    const std::optional<ttnn::Tensor>& weight,
    const std::optional<ttnn::Tensor>& bias,
    const std::optional<ttnn::Tensor>& transformation_mat,
    const std::optional<ttnn::Tensor>& rope_cos,
    const std::optional<ttnn::Tensor>& rope_sin,
    const std::optional<ttnn::DataType>& dtype,
    const std::optional<ttnn::Tensor>& persistent_output_buffer,
    std::optional<size_t> num_preferred_links,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<ttnn::Tensor>& reciprocals) {
  return ttnn::experimental::dit_fused_distributed_layernorm(
      input_tensor, cluster_axis, mesh_device, multi_device_global_semaphore, topology, epsilon, num_heads_per_device,
      weight, bias, transformation_mat, rope_cos, rope_sin, dtype, persistent_output_buffer, num_preferred_links,
      subdevice_id, memory_config, compute_kernel_config, reciprocals);
}

#include "matmul_config.hpp"
#include "wan_blocks.hpp"
#include "wan_galaxy_configs.hpp"
#include "wan_denoise.hpp"
#include "wan_device_io.hpp"
#include "wan_host.hpp"
#include "wan_schedule.hpp"
#include "wan_t5.hpp"
#include "wan_vae.hpp"
#include "wan_generate.hpp"

// Loads many .tensorbin files onto the mesh (what Parameter.load does one by one from Python), with the GIL released. With
// threads > 1 the files are loaded by that many threads at once.
std::vector<ttnn::Tensor> load_tensors(const std::vector<std::string>& paths, ttnn::MeshDevice* mesh, uint32_t threads) {
  nb::gil_scoped_release release;
  std::vector<std::optional<ttnn::Tensor>> loaded(paths.size());
  std::atomic<size_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  auto work = [&]() {
    for (size_t i = next++; i < paths.size(); i = next++) {
      try {
        loaded[i] = ttnn::load_tensor_flatbuffer(paths[i], mesh);
      } catch (...) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!error) error = std::current_exception();
        next = paths.size();
      }
    }
  };
  if (threads <= 1) {
    work();
  } else {
    std::vector<std::thread> pool;
    for (uint32_t t = 0; t < threads; ++t) pool.emplace_back(work);
    for (auto& t : pool) t.join();
  }
  if (error) std::rethrow_exception(error);
  std::vector<ttnn::Tensor> out;
  out.reserve(loaded.size());
  for (auto& t : loaded) out.push_back(std::move(*t));
  return out;
}

}  // namespace

NB_MODULE(ttnn_wan_cpp, m) {
  m.doc() = "Wan2.2 transformer pieces with direct ttnn C++ calls";
  // Smoke test of the type sharing: a ttnn.Tensor goes in and a ttnn.Tensor comes out.
  m.def("add", [](const ttnn::Tensor& a, const ttnn::Tensor& b) { return ttnn::add(a, b); }, nb::arg("a"), nb::arg("b"));
  m.def("block_modulation", &block_modulation, nb::arg("scale_shift_table"), nb::arg("temb"));
  m.def("minimal_matmul_split", &minimal_matmul_split, nb::arg("input_tensor"), nb::arg("weight_tensor"), nb::arg("chunks") = 3,
        nb::arg("dim") = -1, nb::arg("bias_tensor").none() = nb::none(), nb::arg("fused_activation").none() = nb::none(),
        nb::arg("config").none() = nb::none(), nb::arg("memory_config").none() = nb::none(), nb::arg("dtype").none() = nb::none(),
        nb::arg("compute_kernel_config").none() = nb::none(), nb::arg("fuse_swiglu") = false);
  m.def("dit_minimal_matmul_addcmul_fused", &dit_minimal_matmul_addcmul_fused, nb::arg("matmul_input_tensor"),
        nb::arg("matmul_weight_tensor"), nb::arg("scalar"), nb::arg("addcmul_input_tensor1"), nb::arg("addcmul_input_tensor2"),
        nb::arg("bias_tensor").none() = nb::none(), nb::arg("config").none() = nb::none(),
        nb::arg("memory_config").none() = nb::none(), nb::arg("dtype").none() = nb::none(),
        nb::arg("compute_kernel_config").none() = nb::none());
  m.def("all_gather_async", &all_gather_async, nb::arg("input_tensor"), nb::arg("persistent_output_buffer").none() = nb::none(),
        nb::arg("dim"), nb::arg("multi_device_global_semaphore"), nb::arg("num_links").none() = nb::none(),
        nb::arg("memory_config").none() = nb::none(), nb::arg("topology") = ttnn::ccl::Topology::Ring,
        nb::arg("subdevice_id").none() = nb::none(), nb::arg("cluster_axis").none() = nb::none(),
        nb::arg("use_optimal_ccl_for_llama") = false, nb::arg("barrier_semaphore").none() = nb::none(),
        nb::arg("use_all_gather_async_via_broadcast") = false, nb::arg("chunks_per_sync").none() = nb::none(),
        nb::arg("num_workers_per_link").none() = nb::none(), nb::arg("num_buffers_per_channel").none() = nb::none(),
        nb::arg("reverse_order") = false, nb::arg("sub_core_grid").none() = nb::none());
  m.def("reduce_scatter_minimal_async", &reduce_scatter_minimal_async, nb::arg("input_tensor"),
        nb::arg("persistent_output_buffers").none() = nb::none(), nb::arg("dim"), nb::arg("multi_device_global_semaphore"),
        nb::arg("barrier_semaphore").none() = nb::none(), nb::arg("num_links").none() = nb::none(),
        nb::arg("memory_config").none() = nb::none(), nb::arg("intermediate_memory_config").none() = nb::none(),
        nb::arg("topology") = ttnn::ccl::Topology::Ring, nb::arg("subdevice_id").none() = nb::none(),
        nb::arg("cluster_axis").none() = nb::none(), nb::arg("chunks_per_sync").none() = nb::none(),
        nb::arg("num_workers_per_link").none() = nb::none(), nb::arg("num_buffers_per_channel").none() = nb::none(),
        nb::arg("compute_kernel_config").none() = nb::none());
  m.def("minimal_matmul", &minimal_matmul, nb::arg("input_tensor"), nb::arg("weight_tensor"),
        nb::arg("bias_tensor").none() = nb::none(), nb::arg("fused_activation").none() = nb::none(),
        nb::arg("config").none() = nb::none(), nb::arg("memory_config").none() = nb::none(),
        nb::arg("dtype").none() = nb::none(), nb::arg("compute_kernel_config").none() = nb::none(),
        nb::arg("fuse_swiglu") = false);
  m.def("addcmul", &addcmul, nb::arg("input_a"), nb::arg("input_b"), nb::arg("input_c"), nb::arg("value") = 1.0f,
        nb::arg("memory_config").none() = nb::none());
  m.def("scaled_dot_product_attention", &scaled_dot_product_attention, nb::arg("input_tensor_q"), nb::arg("input_tensor_k"),
        nb::arg("input_tensor_v"), nb::arg("attn_mask").none() = nb::none(), nb::arg("is_causal") = true,
        nb::arg("scale").none() = nb::none(), nb::arg("sliding_window_size").none() = nb::none(),
        nb::arg("memory_config").none() = nb::none(), nb::arg("program_config").none() = nb::none(),
        nb::arg("compute_kernel_config").none() = nb::none());
  m.def("dit_fused_distributed_rmsnorm", &dit_fused_distributed_rmsnorm, nb::arg("input_tensor"), nb::arg("cluster_axis").none(),
        nb::arg("mesh_device"), nb::arg("multi_device_global_semaphore"), nb::arg("topology") = ttnn::ccl::Topology::Ring,
        nb::arg("epsilon") = 1e-5f, nb::arg("num_heads_per_device") = 1, nb::arg("per_head_norm") = false,
        nb::arg("weight").none() = nb::none(), nb::arg("bias").none() = nb::none(),
        nb::arg("transformation_mat").none() = nb::none(), nb::arg("rope_cos").none() = nb::none(),
        nb::arg("rope_sin").none() = nb::none(), nb::arg("dtype").none() = nb::none(),
        nb::arg("persistent_output_buffer").none() = nb::none(), nb::arg("num_preferred_links").none() = nb::none(),
        nb::arg("subdevice_id").none() = nb::none(), nb::arg("memory_config").none() = nb::none(),
        nb::arg("compute_kernel_config").none() = nb::none(), nb::arg("affine_tile_row_map").none() = nb::none());
  m.def("dit_fused_distributed_layernorm", &dit_fused_distributed_layernorm, nb::arg("input_tensor"),
        nb::arg("cluster_axis").none(), nb::arg("mesh_device"), nb::arg("multi_device_global_semaphore"),
        nb::arg("topology") = ttnn::ccl::Topology::Ring, nb::arg("epsilon") = 1e-5f, nb::arg("num_heads_per_device") = 1,
        nb::arg("weight").none() = nb::none(), nb::arg("bias").none() = nb::none(),
        nb::arg("transformation_mat").none() = nb::none(), nb::arg("rope_cos").none() = nb::none(),
        nb::arg("rope_sin").none() = nb::none(), nb::arg("dtype").none() = nb::none(),
        nb::arg("persistent_output_buffer").none() = nb::none(), nb::arg("num_preferred_links").none() = nb::none(),
        nb::arg("subdevice_id").none() = nb::none(), nb::arg("memory_config").none() = nb::none(),
        nb::arg("compute_kernel_config").none() = nb::none(), nb::arg("reciprocals").none() = nb::none());
  nb::class_<wangen::Generator>(m, "Generator")
      .def(
          "generate",
          [](wangen::Generator& g, const std::string& prompt, const std::string& negative, uint32_t steps, double guidance,
             double guidance_2, double flow_shift, uint64_t seed) {
            auto r = g.generate(prompt, negative, steps, guidance, guidance_2, flow_shift, seed);
            return std::make_tuple(nb::bytes(reinterpret_cast<const char*>(r.first.data()), r.first.size()), r.second, g.last_denoise_s, g.last_vae_s);
          },
          nb::arg("prompt"), nb::arg("negative_prompt"), nb::arg("steps"), nb::arg("guidance"), nb::arg("guidance_2"),
          nb::arg("flow_shift"), nb::arg("seed"));
  m.def("make_generator", &wangen::make_generator, nb::arg("common"));
  nb::class_<wanblocks::CclStore>(m, "CclStore").def(nb::init<>());
  nb::class_<wanblocks::WanBlocks>(m, "WanBlocks")
      .def(
          "forward",
          [](wanblocks::WanBlocks& w, const ttnn::Tensor& spatial, const ttnn::Tensor& prompt, const ttnn::Tensor& temb,
             const nb::object& n, const ttnn::Tensor& rope_cos, const ttnn::Tensor& rope_sin,
             const ttnn::Tensor& trans_mat, const std::optional<ttnn::Tensor>& mask) {
            return w.forward(spatial, prompt, temb, n, rope_cos, rope_sin, trans_mat, mask);
          },
          nb::arg("spatial"), nb::arg("prompt"), nb::arg("temb"), nb::arg("N"), nb::arg("rope_cos"), nb::arg("rope_sin"),
          nb::arg("trans_mat"), nb::arg("cross_attn_mask").none() = nb::none())
      .def(
          "forward_step",
          [](wanblocks::WanBlocks& w, const ttnn::Tensor& timestep, const ttnn::Tensor& spatial, const ttnn::Tensor& prompt,
             const nb::object& n, const ttnn::Tensor& rope_cos, const ttnn::Tensor& rope_sin, const ttnn::Tensor& trans_mat,
             bool gather_output) { return w.forward_step(timestep, spatial, prompt, n, rope_cos, rope_sin, trans_mat, gather_output); },
          nb::arg("timestep"), nb::arg("spatial_1BNI"), nb::arg("prompt"), nb::arg("N"), nb::arg("rope_cos"),
          nb::arg("rope_sin"), nb::arg("trans_mat"), nb::arg("gather_output") = true)
      .def(
          "forward_timed",
          [](wanblocks::WanBlocks& w, const ttnn::Tensor& spatial, const ttnn::Tensor& prompt, const ttnn::Tensor& temb,
             const nb::object& n, const ttnn::Tensor& rope_cos, const ttnn::Tensor& rope_sin,
             const ttnn::Tensor& trans_mat, const std::optional<ttnn::Tensor>& mask) {
            return w.forward_timed(spatial, prompt, temb, n, rope_cos, rope_sin, trans_mat, mask);
          },
          nb::arg("spatial"), nb::arg("prompt"), nb::arg("temb"), nb::arg("N"), nb::arg("rope_cos"), nb::arg("rope_sin"),
          nb::arg("trans_mat"), nb::arg("cross_attn_mask").none() = nb::none());
  m.def("get_matmul_config", &wanblocks::get_matmul_config, nb::arg("M"), nb::arg("K"), nb::arg("N"), nb::arg("grid_x"),
        nb::arg("grid_y"));
  m.attr("matmul_tables_source_sha256") = kMatmulTablesSourceSha256;
  // the configuration functions of the Ring path, as plain tuples so a test can compare them with the Python ones
  m.def("get_agmm_config", [](uint32_t M, uint32_t K, uint32_t N, uint32_t fx, uint32_t fy, uint32_t cluster, uint32_t links, bool swiglu,
                              bool addcmul, bool force_transpose, bool bh) {
    const auto c = wanblocks::get_agmm_config(M, K, N, fx, fy, cluster, links, swiglu, addcmul, force_transpose, bh);
    return std::vector<uint32_t>{c.grid.a, c.grid.b, c.config.M_block_size, c.config.K_block_size, c.config.N_block_size, c.config.subblock_h,
                                 c.config.subblock_w, c.workers};
  });
  m.def("get_fused_mmrs_params", [](uint32_t M, uint32_t K, uint32_t N, uint32_t dx, uint32_t dy, uint32_t links, bool bh) {
    const auto p = wanblocks::get_fused_mmrs_params(M, K, N, dx, dy, links, bh);
    const auto g = p.config.compute_with_storage_grid_size;
    return std::vector<int64_t>{p.rs_offset_x, p.rs_offset_y, p.num_links, p.config.M_block_size, p.config.K_block_size, p.config.N_block_size,
                                p.config.subblock_h, p.config.subblock_w, static_cast<int64_t>(g.x), static_cast<int64_t>(g.y), p.num_buffers,
                                p.chunk_width, p.workers, p.window};
  });
  m.def("get_fabric_agmm_config", [](int64_t M, int64_t K, int64_t N, int64_t chunks, uint32_t dx, uint32_t dy) -> std::optional<std::vector<uint32_t>> {
    const auto c = wanblocks::get_fabric_agmm_config(M, K, N, chunks, dx, dy);
    if (!c) return std::nullopt;
    return std::vector<uint32_t>{c->mm_x, c->mm_y, c->ag_off_x, c->ag_off_y, c->m, c->k, c->n, c->sh, c->sw, c->workers, c->buffers};
  });
  m.def("load_tensors", &load_tensors, nb::arg("paths"), nb::arg("mesh_device"), nb::arg("threads") = 1);
  nb::class_<wanblocks::Unipc>(m, "Unipc")
      .def(nb::init<>())
      .def("set_schedule", &wanblocks::Unipc::set_schedule, nb::arg("sigmas"), nb::arg("alphas"), nb::arg("order"),
           nb::arg("bh2"));
  m.def(
      "denoise_step",
      [](wanblocks::WanBlocks& blocks, wanblocks::Unipc& solver, int step, double t, const ttnn::Tensor& latent,
         const ttnn::Tensor& prompt, const std::optional<ttnn::Tensor>& negative_prompt, const nb::object& n,
         const ttnn::Tensor& rope_cos, const ttnn::Tensor& rope_sin, const ttnn::Tensor& trans_mat, bool cfg_enabled,
         double guidance_scale, uint32_t batch) {
        return wanblocks::denoise_step(blocks, solver, step, t, latent, prompt, negative_prompt, n, rope_cos, rope_sin,
                                       trans_mat, cfg_enabled, guidance_scale, batch);
      },
      nb::arg("blocks"), nb::arg("solver"), nb::arg("step"), nb::arg("t"), nb::arg("latent"), nb::arg("prompt"),
      nb::arg("negative_prompt").none(), nb::arg("N"), nb::arg("rope_cos"), nb::arg("rope_sin"), nb::arg("trans_mat"),
      nb::arg("cfg_enabled"), nb::arg("guidance_scale"), nb::arg("batch"));
  nb::class_<wanblocks::T5Encoder>(m, "T5Encoder")
      .def("encode", &wanblocks::T5Encoder::encode, nb::arg("tokens"), nb::arg("mask"), nb::arg("batch_size"),
           nb::arg("num_videos"));
  m.def("make_t5_encoder", &wanblocks::make_t5_encoder, nb::arg("common"), nb::arg("layers"));
  nb::class_<wanblocks::CausalConv3d>(m, "CausalConv3d")
      .def("forward", &wanblocks::CausalConv3d::forward, nb::arg("x"), nb::arg("logical_h"),
           nb::arg("cache_x").none() = nb::none(), nb::arg("logical_w") = 0);
  nb::class_<wanblocks::FeatCache>(m, "FeatCache")
      .def(nb::init<>())
      .def("reset", &wanblocks::FeatCache::reset, nb::arg("n"))
      .def("begin_chunk", &wanblocks::FeatCache::begin_chunk);
  nb::class_<wanblocks::ResidualBlock>(m, "ResidualBlock")
      .def("forward", &wanblocks::ResidualBlock::forward, nb::arg("x"), nb::arg("logical_h"),
           nb::arg("feat_cache").none() = nb::none(), nb::arg("logical_w") = 0);
  nb::class_<wanblocks::Resample>(m, "Resample")
      .def("forward", &wanblocks::Resample::forward, nb::arg("x"), nb::arg("logical_h"),
           nb::arg("feat_cache").none() = nb::none(), nb::arg("logical_w") = 0);
  m.def("make_resample", &wanblocks::make_resample, nb::arg("common"));
  nb::class_<wanblocks::AttentionBlock>(m, "AttentionBlock")
      .def("forward", &wanblocks::AttentionBlock::forward, nb::arg("x"), nb::arg("logical_h"), nb::arg("logical_w") = 0);
  m.def("make_attention_block", &wanblocks::make_attention_block, nb::arg("common"));
  nb::class_<wanblocks::MidBlock>(m, "MidBlock")
      .def("forward", &wanblocks::MidBlock::forward, nb::arg("x"), nb::arg("logical_h"),
           nb::arg("feat_cache").none() = nb::none(), nb::arg("logical_w") = 0);
  m.def("make_mid_block", &wanblocks::make_mid_block, nb::arg("common"));
  nb::class_<wanblocks::UpBlock>(m, "UpBlock");
  m.def("make_up_block", &wanblocks::make_up_block, nb::arg("common"));
  nb::class_<wanblocks::Decoder>(m, "Decoder")
      .def("forward", &wanblocks::Decoder::forward, nb::arg("z"), nb::arg("logical_h"), nb::arg("t_chunk_size"),
           nb::arg("logical_w") = 0);
  m.def("make_decoder", &wanblocks::make_decoder, nb::arg("common"));
  // ---- host to device and back (tests and the C++ pipeline) ----
  m.def(
      "upload_f32",
      [](const ttnn::MeshDevice& mesh, nb::bytes data, const std::vector<uint32_t>& shape, const std::string& dtype,
         const std::string& layout, const std::vector<int>& dims) {
        const float* p = reinterpret_cast<const float*>(data.c_str());
        std::vector<float> v(p, p + data.size() / sizeof(float));
        return wandevio::upload<float>(
            mesh, v, shape, dtype == "bfloat16" ? ttnn::DataType::BFLOAT16 : ttnn::DataType::FLOAT32,
            layout == "row_major" ? ttnn::Layout::ROW_MAJOR : ttnn::Layout::TILE, dims);
      },
      nb::arg("mesh_device"), nb::arg("data"), nb::arg("shape"), nb::arg("dtype"), nb::arg("layout"), nb::arg("dims"));
  m.def(
      "upload_u32",
      [](const ttnn::MeshDevice& mesh, const std::vector<uint32_t>& data, const std::vector<uint32_t>& shape, const std::string& layout,
         const std::vector<int>& dims) {
        return wandevio::upload<uint32_t>(
            mesh, data, shape, ttnn::DataType::UINT32, layout == "row_major" ? ttnn::Layout::ROW_MAJOR : ttnn::Layout::TILE, dims);
      },
      nb::arg("mesh_device"), nb::arg("data"), nb::arg("shape"), nb::arg("layout"), nb::arg("dims"));
  m.def(
      "download_first_f32",
      [](const ttnn::Tensor& t) {
        auto r = wandevio::download_first_f32(t);
        return std::make_pair(nb::bytes(reinterpret_cast<const char*>(r.first.data()), r.first.size() * sizeof(float)), r.second);
      },
      nb::arg("tensor"));
  m.def(
      "download_concat_u8",
      [](const ttnn::Tensor& t, const ttnn::MeshDevice& mesh, const std::vector<int>& dims) {
        auto r = wandevio::download_concat<uint8_t>(t, mesh, dims);
        return std::make_pair(nb::bytes(reinterpret_cast<const char*>(r.first.data()), r.first.size()), r.second);
      },
      nb::arg("tensor"), nb::arg("mesh_device"), nb::arg("dims"));
  m.def(
      "download_concat_f32",
      [](const ttnn::Tensor& t, const ttnn::MeshDevice& mesh, const std::vector<int>& dims) {
        auto r = wandevio::download_concat<float>(t, mesh, dims);
        return std::make_pair(nb::bytes(reinterpret_cast<const char*>(r.first.data()), r.first.size() * sizeof(float)), r.second);
      },
      nb::arg("tensor"), nb::arg("mesh_device"), nb::arg("dims"));
  // ---- host side of the pipeline (no device) ----
  m.def(
      "host_patchify_pad",
      [](nb::bytes latents, uint32_t B, uint32_t C, uint32_t F, uint32_t H, uint32_t W, uint32_t pF, uint32_t pH, uint32_t pW,
         uint32_t padded_n) {
        auto out = wanhost::patchify_pad(reinterpret_cast<const float*>(latents.c_str()), B, C, F, H, W, pF, pH, pW, padded_n);
        return nb::bytes(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(float));
      },
      nb::arg("latents"), nb::arg("B"), nb::arg("C"), nb::arg("F"), nb::arg("H"), nb::arg("W"), nb::arg("pF"), nb::arg("pH"),
      nb::arg("pW"), nb::arg("padded_n"));
  m.def(
      "host_unpatchify",
      [](nb::bytes x, uint32_t B, uint32_t padded_n, uint32_t C, uint32_t F, uint32_t H, uint32_t W, uint32_t pF, uint32_t pH,
         uint32_t pW) {
        auto out = wanhost::unpatchify(reinterpret_cast<const float*>(x.c_str()), B, padded_n, C, F, H, W, pF, pH, pW);
        return nb::bytes(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(float));
      },
      nb::arg("x"), nb::arg("B"), nb::arg("padded_n"), nb::arg("C"), nb::arg("F"), nb::arg("H"), nb::arg("W"), nb::arg("pF"),
      nb::arg("pH"), nb::arg("pW"));
  m.def(
      "host_rope_features",
      [](uint32_t head_dim, uint32_t F, uint32_t H, uint32_t W, uint32_t pF, uint32_t pH, uint32_t pW, uint32_t padded_n) {
        auto r = wanhost::rope_features(head_dim, F, H, W, pF, pH, pW, padded_n);
        return std::make_pair(
            nb::bytes(reinterpret_cast<const char*>(r.first.data()), r.first.size() * sizeof(float)),
            nb::bytes(reinterpret_cast<const char*>(r.second.data()), r.second.size() * sizeof(float)));
      },
      nb::arg("head_dim"), nb::arg("F"), nb::arg("H"), nb::arg("W"), nb::arg("pF"), nb::arg("pH"), nb::arg("pW"), nb::arg("padded_n"));
  m.def(
      "host_vae_input",
      [](nb::bytes latents, uint32_t B, uint32_t C, uint32_t T, uint32_t H, uint32_t W, const std::vector<float>& mean,
         const std::vector<float>& stdv, uint32_t channel_unit, uint32_t h_factor, uint32_t w_factor) {
        auto r = wanhost::vae_input(
            reinterpret_cast<const float*>(latents.c_str()), B, C, T, H, W, mean, stdv, channel_unit, h_factor, w_factor);
        return std::make_tuple(
            nb::bytes(reinterpret_cast<const char*>(r.data.data()), r.data.size() * sizeof(float)), r.Hpad, r.Wpad, r.Cpad,
            r.logical_h, r.logical_w);
      },
      nb::arg("latents"), nb::arg("B"), nb::arg("C"), nb::arg("T"), nb::arg("H"), nb::arg("W"), nb::arg("mean"), nb::arg("std"),
      nb::arg("channel_unit"), nb::arg("h_factor"), nb::arg("w_factor"));
  nb::class_<wantok::Tokenizer>(m, "Tokenizer")
      .def(nb::init<const std::string&>(), nb::arg("model_path"))
      .def("encode", &wantok::Tokenizer::encode, nb::arg("text"))
      .def("encode_t5", &wantok::Tokenizer::encode_t5, nb::arg("text"), nb::arg("max_length") = 512, nb::arg("eos_id") = 1, nb::arg("pad_id") = 0);
  m.def("prompt_clean", &wantok::prompt_clean, nb::arg("text"));
  m.def(
      "torch_randn",
      [](uint64_t seed, const std::vector<uint64_t>& shape) {
        uint64_t n = 1;
        for (auto d : shape) n *= d;
        auto v = wannoise::torch_randn_f32(seed, n);
        return nb::bytes(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
      },
      nb::arg("seed"), nb::arg("shape"));
  m.def("make_flow_schedule", &wanblocks::make_flow_schedule, nb::arg("steps"), nb::arg("shift"), nb::arg("num_train_timesteps") = 1000);
  m.def("make_residual_block", &wanblocks::make_residual_block, nb::arg("common"));
  m.def("make_causal_conv3d", &wanblocks::make_causal_conv3d, nb::arg("common"));
  m.def("make_wan_blocks", &wanblocks::make_wan_blocks, nb::arg("common"), nb::arg("blocks"));
  m.def("attention_core_ring", &attention_core_ring, nb::arg("q"), nb::arg("k"), nb::arg("v_1BNF"), nb::arg("dummy_joint"),
        nb::arg("persistent_output_buffer_k"), nb::arg("persistent_output_buffer_v"), nb::arg("semaphores"),
        nb::arg("program_config"), nb::arg("compute_kernel_config").none(), nb::arg("n_local_heads"), nb::arg("logical_n"),
        nb::arg("num_links"), nb::arg("cluster_axis"), nb::arg("mesh_device"), nb::arg("topology"),
        nb::arg("subdevice_id").none(), nb::arg("ccl_core_grid_offset_x"), nb::arg("sdpa_input_dtype").none());
}
