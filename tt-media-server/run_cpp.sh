# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# Start the C++ server.
#
# Note on LD_PRELOAD removal (engine-split Phase 3c):
# The previous version preloaded ./tt-llm-engine/build-full/libtt_llm_engine.so.0
# when LLM_DEVICE_BACKEND=pipeline_manager. That path no longer exists — the
# engine .so now lives at /opt/tt-llm-engine/lib/libtt_llm_engine.so.0 (shipped
# by the prebuilt tt-llm-engine image) and is linked into tt_media_server_cpp
# via find_package (cpp_server/CMakeLists.txt) plus runtime LD_LIBRARY_PATH
# (set in Dockerfile.blaze runtime stage). There is now a single canonical
# copy of the .so, so the preload override that distinguished build-tree from
# install-tree copies is no longer needed.
#
# Multihost on ONE machine (video service). TT_VIDEO_MULTIHOST_RANKS=2 starts the
# server under `tt-run` as 2 MPI ranks that each see only their own chips, as if
# the mesh spanned 2 hosts: rank 0 serves HTTP and runs the model in lockstep with
# the follower rank (see cpp_server/docs/VIDEO_SERVICE.md, "Multihost"). It tests
# the multihost code path on one Blackhole Galaxy; it is not a faster launch.
#   TT_VIDEO_MULTIHOST_RANKS            2 (halves of the galaxy)
#   TT_VIDEO_MULTIHOST_DEVICE_TOPOLOGY  mesh of the whole galaxy, default "8, 4"
#   TT_VIDEO_MULTIHOST_HOST_TOPOLOGY    hosts of that mesh, default "2, 1"
#   TT_VIDEO_MULTIHOST_CARDS_0 / _1     PCIe ids of rank 0 / rank 1, default 0..15 / 16..31
#   TT_VIDEO_MULTIHOST_DRY_RUN=1        write the descriptor and bindings, print the
#                                       command, start nothing
# DEVICE_IDS is rewritten to the chips of rank 0: a rank's chips come from tt-run, and
# the server would otherwise override its binding.

if [ "${TT_VIDEO_MULTIHOST_RANKS:-1}" != "1" ] && [ -n "${TT_VIDEO_MULTIHOST_RANKS:-}" ]; then
  if [ "${TT_VIDEO_MULTIHOST_RANKS}" != "2" ]; then
    echo "TT_VIDEO_MULTIHOST_RANKS must be 2 (halves of one Blackhole Galaxy), got ${TT_VIDEO_MULTIHOST_RANKS}" >&2
    return 2 2>/dev/null || exit 2
  fi
  MH_DIR="${TT_VIDEO_MULTIHOST_DIR:-$(mktemp -d /tmp/tt-multihost-XXXXXX)}"
  MH_DEVICE_TOPOLOGY="${TT_VIDEO_MULTIHOST_DEVICE_TOPOLOGY:-8, 4}"
  MH_HOST_TOPOLOGY="${TT_VIDEO_MULTIHOST_HOST_TOPOLOGY:-2, 1}"
  MH_CARDS_0="${TT_VIDEO_MULTIHOST_CARDS_0:-$(seq -s, 0 15)}"
  MH_CARDS_1="${TT_VIDEO_MULTIHOST_CARDS_1:-$(seq -s, 16 31)}"

  cat > "$MH_DIR/mesh_graph_descriptor.textproto" <<MGDEOF
mesh_descriptors {
  name: "M0"
  arch: BLACKHOLE
  device_topology { dims: [ $MH_DEVICE_TOPOLOGY ] dim_types: [ LINE, LINE ] }
  host_topology   { dims: [ $MH_HOST_TOPOLOGY ] }
  channels { count: 2 policy: RELAXED }
}

top_level_instance { mesh { mesh_descriptor: "M0" mesh_id: 0 } }
MGDEOF

  cat > "$MH_DIR/rank_bindings.yaml" <<BINDEOF
rank_bindings:
  - rank: 0
    mesh_id: 0
    env_overrides:
      TT_VISIBLE_DEVICES: "$MH_CARDS_0"
  - rank: 1
    mesh_id: 0
    env_overrides:
      TT_VISIBLE_DEVICES: "$MH_CARDS_1"
mesh_graph_desc_path: "$MH_DIR/mesh_graph_descriptor.textproto"
BINDEOF

  export DEVICE_IDS="($MH_CARDS_0)"
  MH_CMD="cd '$PWD/cpp_server' && exec ./build/tt_media_server_cpp -p 8000"
  echo "multihost: 2 ranks, descriptor and bindings in $MH_DIR" >&2
  echo "multihost: rank 0 chips $MH_CARDS_0, rank 1 chips $MH_CARDS_1" >&2
  if [ "${TT_VIDEO_MULTIHOST_DRY_RUN:-0}" = "1" ]; then
    echo "multihost (dry run): tt-run --rank-binding $MH_DIR/rank_bindings.yaml --mpi-args \"--tag-output\" bash -c \"$MH_CMD\"" >&2
    return 0 2>/dev/null || exit 0
  fi
  exec tt-run --rank-binding "$MH_DIR/rank_bindings.yaml" --mpi-args "--tag-output" bash -c "$MH_CMD"
fi

cd cpp_server
./build/tt_media_server_cpp -p 8000
