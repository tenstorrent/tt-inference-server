// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// Host to device and device to host for the Wan2.2 pipeline, from C++: what tt_dit does with torch and `from_torch` / `ConcatMesh2dToTensor`.
// `dims` has one entry per mesh axis: the tensor dimension that axis shards, or -1 when the tensor is replicated over it (the `dims` of
// ShardTensor2dMesh with None as -1). Included by ttnn_wan_cpp.cpp inside its anonymous namespace.



namespace wandevio {

template <class T>
ttnn::Tensor upload(
    const ttnn::MeshDevice& mesh, const std::vector<T>& data, const std::vector<uint32_t>& shape, ttnn::DataType dtype,
    ttnn::Layout layout, const std::vector<int>& dims) {
  tt::tt_metal::distributed::MeshMapperConfig cfg;
  for (int d : dims) {
    if (d < 0) cfg.placements.push_back(tt::tt_metal::distributed::MeshMapperConfig::Replicate{});
    else cfg.placements.push_back(tt::tt_metal::distributed::MeshMapperConfig::Shard{d});
  }
  auto& m = const_cast<ttnn::MeshDevice&>(mesh);
  auto mapper = ttnn::distributed::create_mesh_mapper(m, cfg);
  tt::tt_metal::TensorLayout tl(dtype, tt::tt_metal::PageConfig(layout), ttnn::DRAM_MEMORY_CONFIG);
  size_t n = 1;
  for (auto d : shape) n *= d;
  if (n != data.size()) throw std::runtime_error("upload: the data does not match the shape");
  return ttnn::distributed::create_distributed_tensor<T>(
      ttsl::Span<const T>(data.data(), data.size()), ttnn::Shape(shape), tl, *mapper, std::ref(m));
}

// the tensor of one device (the first one) as host floats, row-major, with its shape
inline std::pair<std::vector<float>, std::vector<uint32_t>> download_first_f32(const ttnn::Tensor& t) {
  auto shards = ttnn::distributed::get_device_tensors(t);
  auto host = shards.at(0).cpu();
  std::vector<uint32_t> shape;
  for (size_t i = 0; i < host.logical_shape().rank(); ++i) shape.push_back(host.logical_shape()[i]);
  return {host.to_vector<float>(), shape};
}

// all devices concatenated per `dims` (one per mesh axis, both axes shard something), as host bytes of the tensor's own type
template <class T>
std::pair<std::vector<T>, std::vector<uint32_t>> download_concat(const ttnn::Tensor& t, const ttnn::MeshDevice& mesh, const std::vector<int>& dims) {
  tt::tt_metal::distributed::MeshComposerConfig cfg;
  for (int d : dims) cfg.dims.push_back(d);
  auto& m = const_cast<ttnn::MeshDevice&>(mesh);
  auto composer = ttnn::distributed::create_mesh_composer(m, cfg);
  auto host = ttnn::distributed::aggregate_tensor(t, *composer);
  std::vector<uint32_t> shape;
  for (size_t i = 0; i < host.logical_shape().rank(); ++i) shape.push_back(host.logical_shape()[i]);
  return {host.to_vector<T>(), shape};
}

}  // namespace wandevio
