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
# Multihost on ONE machine (video service). TT_VIDEO_MULTIHOST_RANKS=2 or 4 starts the
# server under `tt-run` as that many MPI ranks that each see only their own chips, as if
# the mesh spanned that many hosts: rank 0 serves HTTP and runs the model in lockstep
# with the follower ranks (see cpp_server/docs/VIDEO_SERVICE.md, "Multihost"). It tests
# the multihost code path on one Blackhole Galaxy; it is not a faster launch.
# The galaxy is the (4, 8) mesh the C++ server opens. Its four rows of 8 chips are the rows
# tt-metal maps that mesh to when one process opens it (PCIe ids in mesh order, measured on a
# Blackhole Galaxy); every rank must hold whole rows of that mapping, or the topology mapper
# finds no placement. 4 ranks take one row each (host topology 4x1), 2 ranks two rows each (2x1).
#   TT_VIDEO_MULTIHOST_RANKS            2 or 4
#   TT_VIDEO_MULTIHOST_DEVICE_TOPOLOGY  mesh of the whole galaxy, default "4, 8"
#   TT_VIDEO_MULTIHOST_DIM_TYPES        RING or LINE per axis of that mesh, default "RING, RING"
#   TT_VIDEO_MULTIHOST_HOST_TOPOLOGY    hosts of that mesh, default "2, 1" (2 ranks), "4, 1" (4)
#   TT_VIDEO_MULTIHOST_CARDS_0 .. _3    PCIe ids of each rank, in mesh order
#   TT_VIDEO_MULTIHOST_DRY_RUN=1        write the descriptor and bindings, print the
#                                       command, start nothing
# DEVICE_IDS is rewritten to the chips of rank 0: a rank's chips come from tt-run, and
# the server would otherwise override its binding.

if [ "${TT_VIDEO_MULTIHOST_RANKS:-1}" != "1" ] && [ -n "${TT_VIDEO_MULTIHOST_RANKS:-}" ]; then
  MH_RANKS="${TT_VIDEO_MULTIHOST_RANKS}"
  if [ "$MH_RANKS" != "2" ] && [ "$MH_RANKS" != "4" ]; then
    echo "TT_VIDEO_MULTIHOST_RANKS must be 2 or 4 (rows of one Blackhole Galaxy), got $MH_RANKS" >&2
    return 2 2>/dev/null || exit 2
  fi
  MH_DIR="${TT_VIDEO_MULTIHOST_DIR:-$(mktemp -d /tmp/tt-multihost-XXXXXX)}"
  MH_DEVICE_TOPOLOGY="${TT_VIDEO_MULTIHOST_DEVICE_TOPOLOGY:-4, 8}"
  # A galaxy mesh is opened with FABRIC_1D_RING (see DeviceParams), which asks for a
  # torus, so the mesh graph descriptor must say RING on both axes; with LINE tt-metal
  # refuses the fabric ("FabricConfig FABRIC_1D_RING requests topology TORUS_XY which
  # requires more connectivity than MGD provides MESH") and every rank exits.
  MH_DIM_TYPES="${TT_VIDEO_MULTIHOST_DIM_TYPES:-RING, RING}"
  # the four rows of the galaxy, one per rank of a 4-rank launch
  MH_ROW_0="0,1,2,3,27,26,25,24"
  MH_ROW_1="4,5,6,7,31,30,29,28"
  MH_ROW_2="12,13,14,15,23,22,21,20"
  MH_ROW_3="8,9,10,11,19,18,17,16"
  if [ "$MH_RANKS" = "4" ]; then
    MH_HOST_TOPOLOGY="${TT_VIDEO_MULTIHOST_HOST_TOPOLOGY:-4, 1}"
    MH_CARDS_0="${TT_VIDEO_MULTIHOST_CARDS_0:-$MH_ROW_0}"
    MH_CARDS_1="${TT_VIDEO_MULTIHOST_CARDS_1:-$MH_ROW_1}"
    MH_CARDS_2="${TT_VIDEO_MULTIHOST_CARDS_2:-$MH_ROW_2}"
    MH_CARDS_3="${TT_VIDEO_MULTIHOST_CARDS_3:-$MH_ROW_3}"
  else
    MH_HOST_TOPOLOGY="${TT_VIDEO_MULTIHOST_HOST_TOPOLOGY:-2, 1}"
    MH_CARDS_0="${TT_VIDEO_MULTIHOST_CARDS_0:-$MH_ROW_0,$MH_ROW_1}"
    MH_CARDS_1="${TT_VIDEO_MULTIHOST_CARDS_1:-$MH_ROW_2,$MH_ROW_3}"
  fi

  cat > "$MH_DIR/mesh_graph_descriptor.textproto" <<MGDEOF
mesh_descriptors {
  name: "M0"
  arch: BLACKHOLE
  device_topology { dims: [ $MH_DEVICE_TOPOLOGY ] dim_types: [ $MH_DIM_TYPES ] }
  host_topology   { dims: [ $MH_HOST_TOPOLOGY ] }
  channels { count: 2 policy: RELAXED }
}

top_level_instance { mesh { mesh_descriptor: "M0" mesh_id: 0 } }
MGDEOF

  {
    echo "rank_bindings:"
    for i in $(seq 0 $((MH_RANKS - 1))); do
      eval "cards=\$MH_CARDS_$i"
      echo "  - rank: $i"
      echo "    mesh_id: 0"
      # the host of the mesh this rank is (row-major over the host topology); tt-metal's
      # one-galaxy example sets it for every rank
      echo "    mesh_host_rank: $i"
      echo "    env_overrides:"
      echo "      TT_VISIBLE_DEVICES: \"$cards\""
    done
    echo "mesh_graph_desc_path: \"$MH_DIR/mesh_graph_descriptor.textproto\""
  } > "$MH_DIR/rank_bindings.yaml"

  export DEVICE_IDS="($MH_CARDS_0)"
  MH_CMD="cd '$PWD/cpp_server' && exec ./build/tt_media_server_cpp -p 8000"
  echo "multihost: $MH_RANKS ranks, descriptor and bindings in $MH_DIR" >&2
  echo "multihost: rank 0 chips $MH_CARDS_0" >&2
  if [ "${TT_VIDEO_MULTIHOST_DRY_RUN:-0}" = "1" ]; then
    echo "multihost (dry run): tt-run --rank-binding $MH_DIR/rank_bindings.yaml --mpi-args \"--tag-output\" bash -c \"$MH_CMD\"" >&2
    return 0 2>/dev/null || exit 0
  fi
  exec tt-run --rank-binding "$MH_DIR/rank_bindings.yaml" --mpi-args "--tag-output" bash -c "$MH_CMD"
fi

cd cpp_server
./build/tt_media_server_cpp -p 8000
