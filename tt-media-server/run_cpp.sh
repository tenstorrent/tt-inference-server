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

# Multihost across machines (video service). TT_VIDEO_MULTIHOST_HOSTS="h0,h1,h2,h3" starts the
# server under `tt-run`, one MPI rank per host, as ONE mesh over those hosts: rank 0 serves HTTP and
# runs the model in lockstep with the other ranks (see cpp_server/docs/VIDEO_SERVICE.md, "Multihost").
# The quad (DEVICE=galaxy_quad, a 4x32 mesh over four Blackhole Galaxies) is four hosts. tt-run
# discovers which host sits where in the physical ring, so the order of the list does not matter.
# This script runs where tt-run reaches every host over ssh without a password, as the user the ranks
# run as: on the quad that is a controller container next to one sshd worker container per host
# (vllm-tt-metal/multihost_entrypoint.sh, sshd on port 2200).
#   TT_VIDEO_MULTIHOST_HOSTS          hostnames, comma-separated, one rank each
#   TT_VIDEO_MULTIHOST_MGD            mesh graph descriptor; default for 4 hosts: tt-metal's
#                                     32x4_quad_bh_galaxy_torus_xy
#   TT_VIDEO_MULTIHOST_TCP_INTERFACE  network interface MPI uses between the hosts
#   TT_VIDEO_MULTIHOST_MPI_ARGS       more mpirun arguments, e.g. "--prefix /opt/openmpi-v5.0.7-ulfm"
#   TT_VIDEO_MULTIHOST_ENV            names of more variables to hand to every rank (a secret such as
#                                     OPENAI_API_KEY then shows in the process list of every host)
#   TT_VIDEO_MULTIHOST_DRY_RUN=1      print the command, start nothing
# tt-run hands TT_*, ARCH_* and MESH_* variables to the ranks by itself. A rank is started by sshd, which
# gives it none of the container's environment, so the variables the server needs are re-exported here.
if [ -n "${TT_VIDEO_MULTIHOST_HOSTS:-}" ]; then
  MH_HOSTS="${TT_VIDEO_MULTIHOST_HOSTS// /}"
  MH_HOST_COUNT=$(echo "$MH_HOSTS" | tr ',' '\n' | grep -c .)
  MH_MGD="${TT_VIDEO_MULTIHOST_MGD:-}"
  if [ -z "$MH_MGD" ]; then
    if [ "$MH_HOST_COUNT" != "4" ]; then
      echo "TT_VIDEO_MULTIHOST_MGD is required unless there are four hosts (the quad), got $MH_HOST_COUNT" >&2
      return 2 2>/dev/null || exit 2
    fi
    MH_MGD="${TT_METAL_HOME:-/home/container_app_user/tt-metal}/tt_metal/fabric/mesh_graph_descriptors/32x4_quad_bh_galaxy_torus_xy_graph_descriptor.textproto"
  fi
  MH_TTRUN="tt-run"
  if ! command -v tt-run >/dev/null 2>&1 && [ -x "${PYTHON_ENV_DIR:-}/bin/tt-run" ]; then
    MH_TTRUN="$PYTHON_ENV_DIR/bin/tt-run"
  fi
  MH_EXPORTS=""
  for MH_NAME in PATH LD_LIBRARY_PATH PYTHONPATH PYTHON_ENV_DIR MODEL_SERVICE MODEL_RUNNER MODEL DEVICE \
                 DEVICE_IDS MODEL_WEIGHTS_DIR CACHE_ROOT HF_HOME HF_HUB_OFFLINE SERVER_MODE ${TT_VIDEO_MULTIHOST_ENV:-}; do
    if [ -n "${!MH_NAME+x}" ]; then
      MH_EXPORTS="$MH_EXPORTS export $MH_NAME=$(printf '%q' "${!MH_NAME}");"
    fi
  done
  # a rank's working directory is its own; the server and the virtual environment are at the same
  # place on every host because every host runs the same image
  MH_CMD="$MH_EXPORTS [ -f \"\$PYTHON_ENV_DIR/bin/activate\" ] && . \"\$PYTHON_ENV_DIR/bin/activate\"; cd '$PWD/cpp_server' && exec ./build/tt_media_server_cpp -p 8000"
  MH_ARGS=(-m "$MH_MGD" --hosts "$MH_HOSTS")
  if [ -n "${TT_VIDEO_MULTIHOST_TCP_INTERFACE:-}" ]; then
    MH_ARGS+=(--tcp-interface "$TT_VIDEO_MULTIHOST_TCP_INTERFACE")
  fi
  MH_ARGS+=(--mpi-args "${TT_VIDEO_MULTIHOST_MPI_ARGS:+$TT_VIDEO_MULTIHOST_MPI_ARGS }--tag-output")
  echo "multihost: $MH_HOST_COUNT hosts ($MH_HOSTS), mesh graph descriptor $MH_MGD" >&2
  if [ "${TT_VIDEO_MULTIHOST_DRY_RUN:-0}" = "1" ]; then
    echo "multihost (dry run):$(printf ' %q' "$MH_TTRUN" "${MH_ARGS[@]}" bash -c "$MH_CMD")" >&2
    return 0 2>/dev/null || exit 0
  fi
  exec "$MH_TTRUN" "${MH_ARGS[@]}" bash -c "$MH_CMD"
fi

# Multihost on ONE machine (video service). TT_VIDEO_MULTIHOST_RANKS=2 or 4 starts the server under
# `tt-run` as that many MPI ranks that each see only their own chips, as if the mesh spanned that many
# hosts. It runs the multihost code path on one Blackhole Galaxy; it is not a faster launch.
# The galaxy is the (4, 8) mesh the C++ server opens. Every rank must hold whole rows of the mapping
# tt-metal gives that mesh when one process opens it, or the topology mapper finds no placement. That
# mapping differs between hosts and tt-metal versions, so it is read from the device before the launch.
# 4 ranks take one row each (host topology 4x1), 2 ranks two rows each (2x1).
#   TT_VIDEO_MULTIHOST_RANKS            2 or 4
#   TT_VIDEO_MULTIHOST_ROW_0 .. _3      device ids of each mesh row, in mesh order; skips the read
#   TT_VIDEO_MULTIHOST_DIR              existing directory to keep bindings and logs, including dry runs
#   TT_VIDEO_MULTIHOST_DRY_RUN=1        write the descriptor and bindings, print the command, start nothing
# DEVICE_IDS is rewritten to the chips of rank 0: a rank's chips come from tt-run, and the server
# would otherwise override its binding.
mh_run_one_host() {
  MH_RANKS="$TT_VIDEO_MULTIHOST_RANKS"
  if [ "$MH_RANKS" != "2" ] && [ "$MH_RANKS" != "4" ]; then
    echo "TT_VIDEO_MULTIHOST_RANKS must be 2 or 4 (rows of one Blackhole Galaxy), got $MH_RANKS" >&2
    return 2
  fi
  MH_DIR="${TT_VIDEO_MULTIHOST_DIR:-}"
  if [ -z "$MH_DIR" ]; then
    MH_DIR=$(mktemp -d /tmp/tt-multihost-XXXXXX) || return 1
    trap 'rm -rf -- "$MH_DIR"' EXIT
  fi
  # A galaxy mesh is opened with FABRIC_1D_RING, which asks for a torus: with LINE axes tt-metal
  # refuses the fabric and every rank exits.
  mh_write_mgd() {
    cat > "$1" <<MGDEOF
mesh_descriptors {
  name: "M0"
  arch: BLACKHOLE
  device_topology { dims: [ 4, 8 ] dim_types: [ RING, RING ] }
  host_topology   { dims: [ $2 ] }
  channels { count: 2 policy: RELAXED }
}

top_level_instance { mesh { mesh_descriptor: "M0" mesh_id: 0 } }
MGDEOF
  }
  MH_ROW_0="${TT_VIDEO_MULTIHOST_ROW_0:-}"
  MH_ROW_1="${TT_VIDEO_MULTIHOST_ROW_1:-}"
  MH_ROW_2="${TT_VIDEO_MULTIHOST_ROW_2:-}"
  MH_ROW_3="${TT_VIDEO_MULTIHOST_ROW_3:-}"
  if [ -z "$MH_ROW_0" ] || [ -z "$MH_ROW_1" ] || [ -z "$MH_ROW_2" ] || [ -z "$MH_ROW_3" ]; then
    mh_write_mgd "$MH_DIR/one_process_mgd.textproto" "1, 1"
    cat > "$MH_DIR/mesh_rows.py" <<'ROWSEOF'
import ttnn

ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(4, 8))
ids = list(mesh.get_device_ids())
ttnn.close_mesh_device(mesh)
for row in range(4):
    print("MH_ROW_%d=%s" % (row, ",".join(str(i) for i in ids[row * 8 : row * 8 + 8])))
ROWSEOF
    MH_PYTHON="python3"
    if [ -x "${PYTHON_ENV_DIR:-}/bin/python3" ]; then
      MH_PYTHON="$PYTHON_ENV_DIR/bin/python3"
    fi
    MH_ROWS=$(cd "${TT_METAL_HOME:-.}" && TT_MESH_GRAPH_DESC_PATH="$MH_DIR/one_process_mgd.textproto" \
      "$MH_PYTHON" "$MH_DIR/mesh_rows.py" 2>"$MH_DIR/mesh_rows.log" | grep '^MH_ROW_[0-3]=[0-9,]*$')
    if [ "$(echo "$MH_ROWS" | grep -c .)" != "4" ]; then
      echo "multihost: could not read the mesh rows from the device" >&2
      tail -n 20 "$MH_DIR/mesh_rows.log" >&2
      return 2
    fi
    eval "$MH_ROWS"
  fi
  echo "multihost: mesh rows $MH_ROW_0 | $MH_ROW_1 | $MH_ROW_2 | $MH_ROW_3" >&2
  if [ "$MH_RANKS" = "4" ]; then
    MH_HOST_TOPOLOGY="4, 1"
    MH_CARDS_0="$MH_ROW_0"
    MH_CARDS_1="$MH_ROW_1"
    MH_CARDS_2="$MH_ROW_2"
    MH_CARDS_3="$MH_ROW_3"
  else
    MH_HOST_TOPOLOGY="2, 1"
    MH_CARDS_0="$MH_ROW_0,$MH_ROW_1"
    MH_CARDS_1="$MH_ROW_2,$MH_ROW_3"
  fi
  mh_write_mgd "$MH_DIR/mesh_graph_descriptor.textproto" "$MH_HOST_TOPOLOGY"

  {
    echo "rank_bindings:"
    for i in $(seq 0 $((MH_RANKS - 1))); do
      eval "cards=\$MH_CARDS_$i"
      echo "  - rank: $i"
      echo "    mesh_id: 0"
      # row-major over the host topology
      echo "    mesh_host_rank: $i"
      echo "    env_overrides:"
      echo "      TT_VISIBLE_DEVICES: \"$cards\""
    done
    echo "mesh_graph_desc_path: \"$MH_DIR/mesh_graph_descriptor.textproto\""
  } > "$MH_DIR/rank_bindings.yaml"

  export DEVICE_IDS="($MH_CARDS_0)"
  MH_TTRUN="tt-run"
  if ! command -v tt-run >/dev/null 2>&1 && [ -x "${PYTHON_ENV_DIR:-}/bin/tt-run" ]; then
    MH_TTRUN="$PYTHON_ENV_DIR/bin/tt-run"
  fi
  MH_CMD="cd '$PWD/cpp_server' && exec ./build/tt_media_server_cpp -p 8000"
  echo "multihost: $MH_RANKS ranks on one host, descriptor and bindings in $MH_DIR" >&2
  if [ "${TT_VIDEO_MULTIHOST_DRY_RUN:-0}" = "1" ]; then
    echo "multihost (dry run): $MH_TTRUN --rank-binding $MH_DIR/rank_bindings.yaml --mpi-args \"--tag-output\" bash -c \"$MH_CMD\"" >&2
    return 0
  fi
  MH_ARGS=(--rank-binding "$MH_DIR/rank_bindings.yaml" --mpi-args "--tag-output" bash -c "$MH_CMD")
  if [ -n "${TT_VIDEO_MULTIHOST_DIR:-}" ]; then
    exec "$MH_TTRUN" "${MH_ARGS[@]}"
  fi
  # Keep the shell alive for the EXIT trap and forward shutdown to tt-run.
  "$MH_TTRUN" "${MH_ARGS[@]}" &
  MH_PID=$!
  trap 'kill -TERM "$MH_PID" 2>/dev/null || :; wait "$MH_PID" || :' TERM INT HUP
  wait "$MH_PID"
}

if [ -n "${TT_VIDEO_MULTIHOST_RANKS:-}" ] && [ "$TT_VIDEO_MULTIHOST_RANKS" != "1" ]; then
  if [ "${BASH_SOURCE[0]}" != "$0" ]; then
    # Keep traps local when this script is sourced.
    (mh_run_one_host)
    return $?
  fi
  mh_run_one_host
  exit $?
fi

cd cpp_server
if [ "${MODEL:-${HF_MODEL_ID:-}}" = "meta-llama/Llama-3.2-1B-Instruct" ]; then
    # Generic images omit these optional gated assets. Fetch only the selected
    # model before starting the server, or reuse a complete offline cache.
    export MODEL="meta-llama/Llama-3.2-1B-Instruct"
    ./scripts/fetch_tokenizers.sh ./tokenizers "${MODEL}" || exit 1
fi
./build/tt_media_server_cpp -p 8000
