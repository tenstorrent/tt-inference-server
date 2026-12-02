# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Runs pieces of the Wan2.2 transformer block through the C++ extension, without editing tt-metal.

install() replaces WanTransformerBlock.forward by a copy whose first lines (the timestep modulation) call
ttnn_wan_cpp.block_modulation. The copy is the original line for line otherwise. It is installed only if the original
forward is still the one this copy was made from (the sha256 below); if tt_dit changed it, the original stays and a
warning is printed, so a changed model can never run an outdated copy.
"""

import hashlib
import inspect
import warnings

import ttnn

EXPECTED_ORIGINAL_SHA256_PREFIX = "7cff85dd4a30bc0f"


def _forward_cpp(
    self,
    spatial_1BND,
    prompt_1BLP,
    temb_1BTD,
    N,
    rope_cos,
    rope_sin,
    trans_mat,
    cross_attn_mask=None,
):
    import ttnn_wan_cpp

    assert temb_1BTD.shape[2] == 6, "wan2.2 14b expects 6 chunks in timestep embedding"

    # C++: scale_shift_table + temb, the six chunks, bf16 gates, and (1 + scale) for both norms
    (
        shift_msa_1B1D,
        scale_plus_one_msa_1B1D,
        gate_msa_1B1D,
        c_shift_msa_1B1D,
        c_scale_plus_one_msa_1B1D,
        c_gate_msa_1B1D,
    ) = ttnn_wan_cpp.block_modulation(self.scale_shift_table.data, temb_1BTD)

    spatial_normed_1BND = self.norm1(spatial_1BND, dynamic_weight=scale_plus_one_msa_1B1D, dynamic_bias=shift_msa_1B1D)

    spatial_1BND = self.attn1(
        spatial_1BND=spatial_normed_1BND,
        N=N,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        trans_mat=trans_mat,
        addcmul_residual=spatial_1BND,
        addcmul_gate=gate_msa_1B1D,
    )

    spatial_normed_1BND = self.norm2(spatial_1BND)

    attn_output_1BND = self.attn2(
        spatial_1BND=spatial_normed_1BND,
        N=N,
        prompt_1BLP=prompt_1BLP,
        cross_attn_mask=cross_attn_mask,
    )
    spatial_1BND = spatial_1BND + attn_output_1BND

    spatial_normed_1BND = self.norm3(spatial_1BND, dynamic_weight=c_scale_plus_one_msa_1B1D, dynamic_bias=c_shift_msa_1B1D)

    if self.ccl_manager.topology == ttnn.Topology.Linear:
        if self.parallel_config.tensor_parallel.factor > 1:
            spatial_normed_1BND = self.ccl_manager.all_gather_persistent_buffer(
                spatial_normed_1BND, dim=3, mesh_axis=self.parallel_config.tensor_parallel.mesh_axis
            )

        spatial_ff_1BND = self.ffn(spatial_normed_1BND, compute_kernel_config=self.ff_compute_kernel_config)
        spatial_1BND = ttnn_wan_cpp.addcmul(spatial_1BND, spatial_ff_1BND, c_gate_msa_1B1D)
    else:
        spatial_1BND = self.ffn.forward_fused_addcmul(
            spatial_normed_1BND,
            spatial_1BND,
            c_gate_msa_1B1D,
            scalar=1.0,
            compute_kernel_config=self.ff_compute_kernel_config,
            parallel_config=self.parallel_config,
        )

    return spatial_1BND


def install() -> bool:
    from models.tt_dit.models.transformers.wan2_2.transformer_wan import WanTransformerBlock

    sha = hashlib.sha256(inspect.getsource(WanTransformerBlock.forward).encode()).hexdigest()
    if not sha.startswith(EXPECTED_ORIGINAL_SHA256_PREFIX):
        warnings.warn(f"WanTransformerBlock.forward changed (sha {sha[:16]}); the C++ shim is not installed")
        return False
    _originals.setdefault("block", WanTransformerBlock.forward)
    WanTransformerBlock.forward = _forward_cpp
    return True


# --- WanAttention.forward: the ring-SDPA core of self-attention in C++ -----------------------------------------------

EXPECTED_ATTENTION_SHA256_PREFIX = "fd3c2187afff7528"

_ATTENTION_PATCHES = [
    # 1. before the heads of V are made: take the C++ path when it applies
    (
        "        v_BHNE = create_heads(v_1BNF)\n",
        "        import ttnn_wan_cpp\n"
        "\n"
        "        _sp_axis = self.parallel_config.sequence_parallel.mesh_axis\n"
        "        _cpp_fast = (\n"
        "            prompt_1BLP is None\n"
        "            and self.parallel_config.sequence_parallel.factor > 1\n"
        "            and not self.use_exp_ring_sdpa\n"
        "        )\n"
        "        if not _cpp_fast:\n"
        "            import sys as _sys\n"
        "\n"
        "            _k = (type(N).__name__, prompt_1BLP is None, self.parallel_config.sequence_parallel.factor, self.use_exp_ring_sdpa)\n"
        "            _sys.modules['wan_cpp_shim'].SKIPS[_k] = _sys.modules['wan_cpp_shim'].SKIPS.get(_k, 0) + 1\n"
        "        if _cpp_fast:\n"
        "            spatial_1BND = ttnn_wan_cpp.attention_core_ring(\n"
        "                q_BHNE,\n"
        "                k_BHNE,\n"
        "                v_1BNF,\n"
        "                self.dummy_joint_input,\n"
        "                self.ccl_manager.get_ag_ping_pong_buffer(k_BHNE.shape, 2, _sp_axis, dtype=k_BHNE.dtype),\n"
        "                self.ccl_manager.get_ag_ping_pong_buffer(\n"
        "                    k_BHNE.shape, 2, _sp_axis, dtype=sdpa_input_dtype if sdpa_input_dtype is not None else v_1BNF.dtype\n"
        "                ),\n"
        "                self.ccl_manager.get_ag_ping_pong_semaphore(_sp_axis),\n"
        "                self.ring_sdpa_program_config,\n"
        "                self.sdpa_compute_kernel_config,\n"
        "                self.n_local_heads,\n"
        "                N,\n"
        "                self.ccl_manager.num_links,\n"
        "                _sp_axis,\n"
        "                self.mesh_device,\n"
        "                self.ccl_manager.topology,\n"
        "                self.ccl_manager.ccl_sub_device_id,\n"
        "                self.sdpa_worker_grid[0],\n"
        "                sdpa_input_dtype,\n"
        "            )\n"
        "        else:\n"
        "            v_BHNE = create_heads(v_1BNF)\n",
    ),
    # 2. the original self/cross attention choice is skipped when the C++ path ran
    (
        "        if prompt_1BLP is None:\n            # Self attention\n",
        "        if _cpp_fast:\n            pass\n        elif prompt_1BLP is None:\n            # Self attention\n",
    ),
    # 3. concatenate_heads and unsqueeze are already done in C++
    (
        "        spatial_1BND = ttnn.transformer.concatenate_heads(spatial_BHNE)\n        spatial_1BND = ttnn.unsqueeze(spatial_1BND, 0)\n",
        "        if not _cpp_fast:\n"
        "            spatial_1BND = ttnn.transformer.concatenate_heads(spatial_BHNE)\n"
        "            spatial_1BND = ttnn.unsqueeze(spatial_1BND, 0)\n",
    ),
]

_originals = {}
SKIPS = {}  # why the C++ ring attention path was not taken: (type of N, is self-attention, sp factor, exp ring) -> count


def install_attention() -> bool:
    import textwrap

    from models.tt_dit.models.transformers.wan2_2 import attention_wan
    from models.tt_dit.models.transformers.wan2_2.attention_wan import WanAttention

    source = inspect.getsource(WanAttention.forward)
    sha = hashlib.sha256(source.encode()).hexdigest()
    if not sha.startswith(EXPECTED_ATTENTION_SHA256_PREFIX):
        warnings.warn(f"WanAttention.forward changed (sha {sha[:16]}); the C++ attention shim is not installed")
        return False
    for old, new in _ATTENTION_PATCHES:
        if source.count(old) != 1:
            warnings.warn("WanAttention.forward patch point not found exactly once; the C++ attention shim is not installed")
            return False
        source = source.replace(old, new)
    # the two plain (non-ring) SDPA calls: self-attention without sequence parallelism and cross-attention
    if source.count("ttnn.transformer.scaled_dot_product_attention(") != 2:
        warnings.warn("WanAttention.forward: expected two plain SDPA calls; the C++ attention shim is not installed")
        return False
    source = source.replace("ttnn.transformer.scaled_dot_product_attention(", "ttnn_wan_cpp.scaled_dot_product_attention(")
    namespace = {}
    exec(textwrap.dedent(source), attention_wan.__dict__, namespace)  # noqa: S102 - our own patched copy of tt_dit's source
    _originals.setdefault("attention", WanAttention.forward)
    WanAttention.forward = namespace["forward"]
    return True


# --- CCLManager.all_gather / reduce_scatter and the plain linear: the remaining device calls ------------------------------

_REST_PATCHES = [
    # (module, owner class name or None, function name, expected sha256 prefix, call to replace, C++ replacement)
    (
        "models.tt_dit.parallel.manager",
        "CCLManager",
        "all_gather",
        "1543badac3cd398b",
        "tensor = ttnn.experimental.all_gather_async(",
        "tensor = _ttnn_wan_cpp.all_gather_async(",
    ),
    (
        "models.tt_dit.parallel.manager",
        "CCLManager",
        "reduce_scatter",
        "4a87e520bc7caeb3",
        "tensor = ttnn.experimental.reduce_scatter_minimal_async(",
        "tensor = _ttnn_wan_cpp.reduce_scatter_minimal_async(",
    ),
    (
        "models.tt_dit.models.transformers.wan2_2.attention_wan",
        "WanAttention",
        "_to_out_fused_addcmul",
        "90f4f3d9e382418e",
        "output = ttnn.experimental.dit_minimal_matmul_addcmul_fused(",
        "output = _ttnn_wan_cpp.dit_minimal_matmul_addcmul_fused(",
    ),
    (
        "models.tt_dit.layers.linear",
        None,
        "_linear",
        "db04503424e17f7b",
        "return ttnn.experimental.minimal_matmul(",
        "return _ttnn_wan_cpp.minimal_matmul(",
    ),
]


def install_rest() -> bool:
    """Calls the C++ all_gather_async, reduce_scatter_minimal_async and minimal_matmul (same arguments).

    All-or-nothing: if any of the three functions changed, none is patched.
    """
    import importlib
    import textwrap

    import ttnn_wan_cpp

    prepared = []
    for module_name, class_name, func_name, sha_prefix, needle, replacement in _REST_PATCHES:
        module = importlib.import_module(module_name)
        owner = getattr(module, class_name) if class_name else module
        original = getattr(owner, func_name)
        source = inspect.getsource(original)
        sha = hashlib.sha256(source.encode()).hexdigest()
        if not sha.startswith(sha_prefix) or source.count(needle) != 1:
            warnings.warn(f"{func_name} changed (sha {sha[:16]}); the C++ shim for it is not installed")
            return False
        prepared.append((module, owner, func_name, original, textwrap.dedent(source.replace(needle, replacement))))
    for module, owner, func_name, original, patched in prepared:
        module._ttnn_wan_cpp = ttnn_wan_cpp
        namespace = {}
        exec(patched, module.__dict__, namespace)  # noqa: S102 - our own patched copy of tt_dit's source
        _originals.setdefault(f"rest:{module.__name__}:{owner.__name__}:{func_name}", (owner, func_name, original))
        setattr(owner, func_name, namespace[func_name])
    return True


def uninstall() -> None:
    for key in [k for k in _originals if k.startswith("rest:")]:
        owner, func_name, original = _originals.pop(key)
        setattr(owner, func_name, original)
    from models.tt_dit.models.transformers.wan2_2.attention_wan import WanAttention
    from models.tt_dit.models.transformers.wan2_2.transformer_wan import WanTransformerBlock

    if "attention" in _originals:
        WanAttention.forward = _originals.pop("attention")
    if "block" in _originals:
        WanTransformerBlock.forward = _originals.pop("block")
    if "linear" in _originals:
        from models.tt_dit.layers.linear import ColParallelLinear

        ColParallelLinear.forward = _originals.pop("linear")
    for key in [k for k in _originals if k.startswith("norm:")]:
        from models.tt_dit.layers import normalization

        getattr(normalization, key[5:]).forward = _originals.pop(key)


# --- ColParallelLinear.forward: the fused-projection matmul called through C++ -----------------------------------------

EXPECTED_LINEAR_SHA256_PREFIX = "f26138bb6f2dd3e0"
# (call to replace, its C++ replacement); each must occur exactly once in ColParallelLinear.forward
_LINEAR_PATCHES = [
    ("outputs = ttnn.experimental.minimal_matmul_split(", "outputs = _ttnn_wan_cpp.minimal_matmul_split("),
    (
        "output = ttnn.experimental.dit_minimal_matmul_addcmul_fused(",
        "output = _ttnn_wan_cpp.dit_minimal_matmul_addcmul_fused(",
    ),
]


def install_linear_split() -> bool:
    """Calls ttnn_wan_cpp.minimal_matmul_split (same arguments) where ColParallelLinear.forward calls the Python op.

    Python still computes the matmul config from its block-size tables and passes it in.
    """
    import textwrap

    import ttnn_wan_cpp
    from models.tt_dit.layers import linear
    from models.tt_dit.layers.linear import ColParallelLinear

    source = inspect.getsource(ColParallelLinear.forward)
    sha = hashlib.sha256(source.encode()).hexdigest()
    if not sha.startswith(EXPECTED_LINEAR_SHA256_PREFIX) or any(source.count(n) != 1 for n, _ in _LINEAR_PATCHES):
        warnings.warn(f"ColParallelLinear.forward changed (sha {sha[:16]}); the C++ linear shim is not installed")
        return False
    linear._ttnn_wan_cpp = ttnn_wan_cpp
    for needle, replacement in _LINEAR_PATCHES:
        source = source.replace(needle, replacement)
    namespace = {}
    exec(textwrap.dedent(source), linear.__dict__, namespace)  # noqa: S102
    _originals.setdefault("linear", ColParallelLinear.forward)
    ColParallelLinear.forward = namespace["forward"]
    return True


# --- DistributedRMSNorm / DistributedLayerNorm: the fused distributed norm called through C++ -----------------------------

_NORM_PATCHES = [
    # (class name, expected sha256 prefix of forward, the call to replace, its C++ replacement)
    (
        "DistributedRMSNorm",
        "824a15654f38cac7",
        "return ttnn.experimental.dit_fused_distributed_rmsnorm(",
        "return _ttnn_wan_cpp.dit_fused_distributed_rmsnorm(",
    ),
    (
        "DistributedLayerNorm",
        "8b1d7ebd09c1aaf3",
        "ttnn.experimental.dit_fused_distributed_layernorm(",
        "_ttnn_wan_cpp.dit_fused_distributed_layernorm(",
    ),
]


def install_norms() -> bool:
    """Calls the C++ fused distributed norm (same arguments) where the two norm classes call the Python op.

    Weights, the stats-buffer cache and the semaphores stay in Python and are passed in. All-or-nothing: if either class
    changed, neither is patched.
    """
    import textwrap

    import ttnn_wan_cpp
    from models.tt_dit.layers import normalization

    prepared = []
    for class_name, sha_prefix, needle, replacement in _NORM_PATCHES:
        cls = getattr(normalization, class_name)
        source = inspect.getsource(cls.forward)
        sha = hashlib.sha256(source.encode()).hexdigest()
        if not sha.startswith(sha_prefix) or source.count(needle) != 1:
            warnings.warn(f"{class_name}.forward changed (sha {sha[:16]}); the C++ norm shim is not installed")
            return False
        prepared.append((cls, class_name, textwrap.dedent(source.replace(needle, replacement))))
    normalization._ttnn_wan_cpp = ttnn_wan_cpp
    for cls, class_name, patched in prepared:
        namespace = {}
        exec(patched, normalization.__dict__, namespace)  # noqa: S102 - our own patched copy of tt_dit's source
        _originals.setdefault("norm:" + class_name, cls.forward)
        cls.forward = namespace["forward"]
    return True


# --- The whole 40-block loop of WanTransformer3DModel in one C++ call --------------------------------------------------
#
# WanBlocks (wan_blocks.hpp) runs every device call of all blocks. Python keeps the weights, the program configs and the
# CCLManager state; CclBridge below hands the manager's ping-pong buffers, semaphores and indices to the C++ side when a
# scope starts using them and takes the indices back when it ends, so a Python call after the loop continues the same
# ping-pong. The persistent buffers are allocated by the C++ code itself on first use, so every pass runs in C++.

EXPECTED_MODEL_SHA256_PREFIXES = {"forward": None, "inner_step": None}  # filled in by install_blocks from the source below

_BLOCK_LOOP_FORWARD = """        for idx, block in enumerate(self.blocks):
            spatial_1BND = block(
                spatial_1BND=spatial_1BND,
                prompt_1BLP=prompt_1BLP,
                temb_1BTD=timestep_proj_1BTD,
                N=N,
                rope_cos=rope_cos_1HND,
                rope_sin=rope_sin_1HND,
                trans_mat=trans_mat,
            )
"""
_BLOCK_LOOP_INNER = _BLOCK_LOOP_FORWARD.replace("for idx, block in enumerate(self.blocks):", "for block in self.blocks:")
_BLOCK_LOOP_CALL = (
    "        spatial_1BND = _wan_cpp_blocks(\n"
    "            self, spatial_1BND, prompt_1BLP, timestep_proj_1BTD, N, rope_cos_1HND, rope_sin_1HND, trans_mat\n"
    "        )\n"
)


class CclBridge:
    """Gives the C++ CclScope the CCLManager's state and takes the cycled indices back."""

    def __init__(self, manager):
        self.m = manager

    def _ag_key(self, shape, dim, axis, dtype):
        m = self.m
        d = m.get_dim(dim, shape)
        out = list(shape)
        out[d] = out[d] * m.mesh_device.shape[axis]
        return ("ag", tuple(out), d, axis, dtype)

    def _rs_key(self, shape, dim, axis):
        return (tuple(shape), self.m.get_dim(dim, shape), axis)

    def ag_lookup(self, shape, dim, axis, dtype):
        key = self._ag_key(shape, dim, axis, dtype)
        if key not in self.m._ping_pong_buffer_cache:
            return None
        return self.m._ping_pong_buffer_cache[key], self.m._ping_pong_buffer_indices[key]

    def rs_lookup(self, shape, dim, axis):
        key = self._rs_key(shape, dim, axis)
        if key not in self.m._ping_pong_buffer_cache:
            return None
        pairs = self.m._ping_pong_buffer_cache[key]
        return [p[0] for p in pairs], [p[1] for p in pairs], self.m._ping_pong_buffer_indices[key]

    def rs_out_lookup(self, shape, dim, axis):
        """Only the outputs of a reduce-scatter pair (the fused matmul + reduce-scatter allocates no intermediate)."""
        key = self._rs_key(shape, dim, axis)
        if key not in self.m._ping_pong_buffer_cache:
            return None
        return [p[1] for p in self.m._ping_pong_buffer_cache[key]], self.m._ping_pong_buffer_indices[key]

    def strided_pool(self, axis, workers):
        m = self.m
        key = (axis, workers)
        if key not in m._strided_ag_mm_sem_cache:
            m.get_strided_ag_mm_semaphore(axis, workers)  # creates the pool (and rotates the index: put it back)
            m._strided_ag_mm_sem_idx[key] = 1 - m._strided_ag_mm_sem_idx[key]
        return m._strided_ag_mm_sem_cache[key], m._strided_ag_mm_sem_idx[key]

    def mm_progress(self):
        return self.m.get_mm_progress_counters_buffer()

    def mm_credit(self):
        return self.m.get_mm_credit_counters_buffer()

    def semaphores(self, kind, axis):
        m = self.m
        if kind == "ag":
            return m.ag_ping_pong_semaphores[axis], m.ag_ping_pong_idx[axis]
        if kind == "np":
            return m.np_ping_pong_semaphores[axis], m.np_ping_pong_idx[axis]
        if kind == "barrier":
            return m.barrier_semaphores[axis], m.barrier_idx[axis]
        return m.rs_ping_pong_semaphores[axis], m.rs_ping_pong_idx[axis]

    def np_buffers(self, in_shape, dims, pad_left, pad_right, dtype, t_front):
        m = self.m
        out = list(in_shape)
        for i, d in enumerate(dims):
            out[d] += pad_left[i] + pad_right[i]
        if t_front > 0:
            out[dims[0] - 1] += t_front
        key = ("np", tuple(out), dtype)
        if key not in m._ping_pong_buffer_cache:
            m.get_np_ping_pong_buffer(in_shape, dims, pad_left, pad_right, dtype=dtype, t_front_pad=t_front)
        return m._ping_pong_buffer_cache[key], m._ping_pong_buffer_indices[key], out

    def _stats_key(self, kind, shape, heads, rope, wshape):
        if kind == "ln":
            return ("ln", tuple(shape))
        return ("rms", tuple(shape), heads, False, rope, tuple(wshape) if wshape is not None else None)

    def stats_lookup(self, kind, shape, heads, rope, wshape):
        entry = self.m._fused_norm_stats_buffer_cache.get(self._stats_key(kind, shape, heads, rope, wshape))
        if entry is None:
            return None
        bufs = entry["bufs"]
        return ([] if bufs[0] is None else bufs), entry["idx"]

    def barrier_semaphore(self, axis):
        return self.m.get_barrier_semaphore(axis)

    def get_index(self, args):
        m = self.m
        if args[0] == "ag":
            return m._ping_pong_buffer_indices[self._ag_key(*args[1:])]
        if args[0] == "rs":
            return m._ping_pong_buffer_indices[self._rs_key(*args[1:])]
        if args[0] == "np":
            return m._ping_pong_buffer_indices[("np", tuple(args[1]), args[2])]
        return m._fused_norm_stats_buffer_cache[self._stats_key(*args[1:])]["idx"]

    def flush(self, records):
        m = self.m
        for args, idx in records:
            if len(args) == 2 and args[0] == "strided":
                m._strided_ag_mm_sem_idx[tuple(args[1])] = idx
            elif len(args) == 2:  # semaphores: (kind, axis)
                {"ag": m.ag_ping_pong_idx, "rs": m.rs_ping_pong_idx, "np": m.np_ping_pong_idx, "barrier": m.barrier_idx}[args[0]][args[1]] = idx
            elif args[0] == "np":
                m._ping_pong_buffer_indices[("np", tuple(args[1]), args[2])] = idx
            elif args[0] == "ag":
                m._ping_pong_buffer_indices[self._ag_key(*args[1:])] = idx
            elif args[0] == "rs":
                m._ping_pong_buffer_indices[self._rs_key(*args[1:])] = idx
            else:
                m._fused_norm_stats_buffer_cache[self._stats_key(*args[1:])]["idx"] = idx


class _Holder:
    def __init__(self, data):
        self.data = data


_blocks_cache = {}  # (id(model), spatial shape, prompt shape) -> (model, WanBlocks)
_ccl_stores = {}  # id(CCLManager) -> (manager, CclStore): one pool of persistent buffers for all transformers of a manager


def _padded(t):
    return list(t.padded_shape)


_tables_current = None


def _cpp_tables_current() -> bool:
    """True when the matmul tables compiled into the extension are those of the current tt_dit utils/matmul.py."""
    global _tables_current
    if _tables_current is None:
        import ttnn_wan_cpp
        from models.tt_dit.utils import matmul

        _tables_current = ttnn_wan_cpp.matmul_tables_source_sha256 == hashlib.sha256(inspect.getsource(matmul).encode()).hexdigest()
        if not _tables_current:
            warnings.warn("utils/matmul.py changed since gen_matmul_tables.py ran; the matmul configs come from Python")
    return _tables_current


def _ring_plans(model, spatial, M, w_qkv, w_out1, w_q2, w_out2, w_ff1, w_ff2, full_grid, matmul_config):
    """The program configs the Python layers pick on the Ring path: ColParallelLinear.forward (all-gather matmul, or the strided
    fabric variant for shapes in the fabric table), WanAttention._to_out_fused_addcmul and RowParallelLinear.forward_fused_addcmul."""
    from models.common.utility_functions import is_blackhole
    from models.tt_dit.utils.matmul import get_agmm_config, get_fabric_agmm_config, get_fused_mmrs_config

    b0 = model.blocks[0]
    a1, a2 = b0.attn1, b0.attn2
    ccl = b0.ccl_manager
    tp = b0.parallel_config.tensor_parallel
    buffers = 24 if is_blackhole() else 48
    unit_batch = all(d == 1 for d in _padded(spatial)[:-2])

    def plan(strided, cfg, workers, buffers_, chunks=1, chunk_sizes=(), ag=(0, 0)):
        return {"strided": strided, "cfg": cfg, "workers": workers, "buffers": buffers_, "force_transpose": True, "chunks": chunks,
                "chunk_sizes": list(chunk_sizes), "ag_x": ag[0], "ag_y": ag[1]}

    def col(layer, w):
        K, N = w[-2], w[-1]
        chunks = layer.chunks or 1
        fabric = get_fabric_agmm_config(M, K, N, chunks, full_grid)
        if fabric is not None and layer.chunks in (None, 1) and unit_batch:
            cfg = ttnn.MinimalMatmulConfig(
                M_block_size=fabric.M_block_size, K_block_size=fabric.K_block_size, N_block_size=fabric.N_block_size,
                subblock_h=fabric.subblock_h, subblock_w=fabric.subblock_w, compute_with_storage_grid_size=fabric.mm_core_grid)
            return plan(True, cfg, fabric.num_workers_per_link, fabric.num_buffers_per_channel, ag=fabric.ag_core_grid_offset)
        _, cfg, workers = get_agmm_config(
            M, K, N, full_grid=full_grid, cluster_size=tp.factor, num_links=ccl.num_links, core_grid=None, default_block_size=None,
            use_heuristic=False, fuse_swiglu=layer.fuse_swiglu, use_addcmul=False, force_transpose=True)
        sizes = [s // tp.factor for s in layer.chunk_sizes] if layer.chunk_sizes else []
        return plan(False, cfg, workers, buffers, chunks, sizes)

    out = {
        "p_qkv": col(a1.to_qkv, w_qkv), "p_q2": col(a2.to_q, w_q2), "p_out2": col(a2.to_out, w_out2), "p_ff1": col(b0.ffn.ff1, w_ff1),
        # WanAttention._to_out_fused_addcmul: its own grid (one row less than the device), blocking from get_matmul_config
        "p_out1": plan(False, matmul_config(M, w_out1[-2], w_out1[-1], ttnn.CoreCoord(full_grid.x, full_grid.y - 1)), full_grid.x // ccl.num_links, buffers),
    }
    params = get_fused_mmrs_config(M, w_ff2[-2], w_ff2[-1], full_grid, ccl.num_links)
    off = params["reduce_scatter_core_grid_offset"]
    out["p_ff2"] = {"rs_x": off.x, "rs_y": off.y, "num_links": params["num_links"], "cfg": params["config"],
                    "buffers": params["num_buffers_per_channel"], "window": params["mm_window_blocks"],
                    "chunk_width": params["chunk_width_in_mm_blocks"], "workers": params["num_workers_per_link"]}
    return out


def _build_blocks(model, spatial, prompt, timestep=None):
    import ttnn_wan_cpp
    from models.tt_dit.utils.matmul import get_matmul_config, get_matmul_core_grid

    b0 = model.blocks[0]
    a1, a2 = b0.attn1, b0.attn2
    ccl = b0.ccl_manager
    pc = b0.parallel_config
    mesh = b0.mesh_device
    tp, sp = pc.tensor_parallel, pc.sequence_parallel
    ring = ccl.topology == ttnn.Topology.Ring
    fsdp = a1.to_out.fsdp_mesh_axis is not None
    layers = (a1.to_qkv, a1.to_out, a2.to_q, a2.to_out, b0.ffn.ff1, b0.ffn.ff2)
    if not (
        ccl.topology in (ttnn.Topology.Linear, ttnn.Topology.Ring)
        and tp.factor > 1
        and sp.factor > 1
        and not a1.use_exp_ring_sdpa
        and b0.norm2 is not None
        and all((l.fsdp_mesh_axis == sp.mesh_axis) if fsdp else (l.fsdp_mesh_axis is None) for l in layers)
        and not any(getattr(l, "pin_output_bf16", False) or getattr(l, "activation_dtype", None) is not None for l in layers)
    ):
        return None
    sp_f = mesh.shape[sp.mesh_axis]
    M = _padded(spatial)[-2]
    cfg_source = {"cpp": 0, "python": 0}

    def matmul_config(M_, K_, N_, core_grid):
        """The block's matmul config: from the C++ tables when they are the ones of the current utils/matmul.py."""
        if _cpp_tables_current():
            cfg = ttnn_wan_cpp.get_matmul_config(M_, K_, N_, core_grid.x, core_grid.y)
            cfg_source["cpp"] += 1
            return cfg
        cfg_source["python"] += 1
        return get_matmul_config(M_, K_, N_, core_grid, None)

    grid = get_matmul_core_grid(mesh)
    full_grid = mesh.compute_with_storage_grid_size()
    dim = b0.dim

    def gathered(w, gather_dim):
        s = _padded(w.data)
        if fsdp:
            s[gather_dim - 2] *= sp_f
        return s

    w_qkv = gathered(a1.to_qkv.weight, 2)
    w_out1 = gathered(a1.to_out.weight, 2)
    w_q2 = gathered(a2.to_q.weight, 2)
    w_kv2 = gathered(a2.to_kv.weight, 2)
    w_out2 = gathered(a2.to_out.weight, 2)
    w_ff1 = gathered(b0.ffn.ff1.weight, 2)
    w_ff2 = gathered(b0.ffn.ff2.weight, 3)
    if M <= 128:
        return None  # the plain linear would use the 1D matmul path, which is not ported
    P = _padded(prompt)[-2]
    common = {
        "tp_axis": tp.mesh_axis,
        "sp_axis": sp.mesh_axis,
        "n_local_heads": a1.n_local_heads,
        "sdpa_worker_grid_x": a1.sdpa_worker_grid[0],
        "norm_eps": a1.norm_q.norm_eps,
        "ln_eps": b0.norm1.norm_eps,
        "sdpa_input_dtype": getattr(a1, "_sdpa_input_dtype", None),
        "topology": ccl.topology,
        "num_links": ccl.num_links,
        "subdevice_id": ccl.ccl_sub_device_id,
        "mesh_device": mesh,
        "bridge": CclBridge(ccl),
        "store": _ccl_stores.setdefault(id(ccl), (ccl, ttnn_wan_cpp.CclStore()))[1],
        "ln_reciprocals": b0.norm1._ensure_fused_ln_recip(spatial),
        "ring_program_config": a1.ring_sdpa_program_config,
        "sdpa_program_config": a2.sdpa_program_config,
        "mm_ck": a1.mm_compute_kernel_config,
        "sdpa_ck": a1.sdpa_compute_kernel_config,
        "ff_ck": b0.ff_compute_kernel_config,
        "rms_ck": a1.norm_q.compute_kernel_config,
        "ln_ck": b0.norm1.compute_kernel_config,
        "cfg_qkv": matmul_config(M, dim, w_qkv[-1], grid),
        "cfg_out1": matmul_config(M, dim, w_out1[-1], full_grid),
        "cfg_q2": matmul_config(M, dim, w_q2[-1], grid),
        "cfg_kv2": matmul_config(P, _padded(prompt)[-1], w_kv2[-1], grid),
        "cfg_out2": matmul_config(M, dim, w_out2[-1], grid),
        "cfg_ff1": matmul_config(M, dim, w_ff1[-1], grid),
        "cfg_ff2": matmul_config(M, w_ff2[-2], w_ff2[-1], grid),
        "ff1_activation": b0.ffn.ff1.fused_activation_fn,
    }
    common["fsdp"] = fsdp
    if ring:
        common["ring"] = True
        common.update(_ring_plans(model, spatial, M, w_qkv, w_out1, w_q2, w_out2, w_ff1, w_ff2, full_grid, matmul_config))
    if timestep is not None:
        common["step"] = _build_step(model, timestep, spatial, prompt, M, grid, matmul_config)
    blocks = []
    for blk in model.blocks:
        x1, x2 = blk.attn1, blk.attn2
        blocks.append(
            {
                "scale_shift_table": blk.scale_shift_table,
                "norm2_w": blk.norm2.weight,
                "norm2_b": blk.norm2.bias,
                "a1_qkv_w": x1.to_qkv.weight,
                "a1_qkv_b": x1.to_qkv.bias,
                "a1_nq_w": x1.norm_q.weight,
                "a1_nk_w": x1.norm_k.weight,
                "a1_out_w": x1.to_out.weight,
                "a1_out_b": x1.to_out.bias,
                "a1_dummy": _Holder(x1.dummy_joint_input),
                "a2_q_w": x2.to_q.weight,
                "a2_q_b": x2.to_q.bias,
                "a2_kv_w": x2.to_kv.weight,
                "a2_kv_b": x2.to_kv.bias,
                "a2_nq_w": x2.norm_q.weight,
                "a2_nk_w": x2.norm_k.weight,
                "a2_out_w": x2.to_out.weight,
                "a2_out_b": x2.to_out.bias,
                "a2_dummy": _Holder(x2.dummy_joint_input),
                "ff1_w": blk.ffn.ff1.weight,
                "ff1_b": blk.ffn.ff1.bias,
                "ff2_w": blk.ffn.ff2.weight,
                "ff2_b": blk.ffn.ff2.bias,
            }
        )
    return ttnn_wan_cpp.make_wan_blocks(common, blocks)


BLOCK_LOOP_STATS = {"python_blocks": 0, "cpp_blocks": 0, "not_eligible": 0}


# Host-time measurement: with TIMING the device is idle before every block, so the time until the last call of the block
# returns is its dispatch cost (no waiting for a full queue). FORCE_PYTHON runs the Python blocks.
TIMING = False
FORCE_PYTHON = False
TIMES = {"py": [], "cpp": []}


def _python_blocks_timed(model, spatial, prompt, temb, N, rope_cos, rope_sin, trans_mat):
    import time

    mesh = model.blocks[0].mesh_device
    seconds = []
    for block in model.blocks:
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        spatial = block(
            spatial_1BND=spatial,
            prompt_1BLP=prompt,
            temb_1BTD=temb,
            N=N,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            trans_mat=trans_mat,
        )
        seconds.append(time.perf_counter() - t0)
    ttnn.synchronize_device(mesh)
    TIMES["py"].append(seconds)
    return spatial


def _python_blocks(model, spatial, prompt, temb, N, rope_cos, rope_sin, trans_mat):
    for block in model.blocks:
        spatial = block(
            spatial_1BND=spatial,
            prompt_1BLP=prompt,
            temb_1BTD=temb,
            N=N,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            trans_mat=trans_mat,
        )
    return spatial


def memlog(tag, mesh):
    """Prints how much DRAM is allocated per bank (MB), for comparing where the memory goes (WAN_MEMLOG=1)."""
    import os

    if os.environ.get("WAN_MEMLOG"):
        v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        print(f"MEMLOG {tag}: allocated {v.total_bytes_allocated_per_bank / 2**20:.1f} MB/bank, free {v.total_bytes_free_per_bank / 2**20:.1f}, "
              f"largest free block {v.largest_contiguous_bytes_free_per_bank / 2**20:.1f}", flush=True)


def _wan_cpp_blocks(model, spatial, prompt, temb, N, rope_cos, rope_sin, trans_mat):
    key = (id(model), tuple(spatial.shape), tuple(prompt.shape))
    memlog(f"before blocks (model {id(model) % 1000})", model.blocks[0].mesh_device)
    entry = _blocks_cache.get(key)
    if entry is None or entry[0] is not model:
        # first pass for this shape: pick the program configs (the same arguments the Python path uses) and build the C++
        # blocks; the persistent buffers are allocated by the C++ code on first use, so this pass already runs in C++
        built = _build_blocks(model, spatial, prompt)
        if built is None:
            BLOCK_LOOP_STATS["not_eligible"] += 1
        entry = (model, built)
        _blocks_cache[key] = entry
    if entry[1] is None:
        BLOCK_LOOP_STATS["python_blocks"] += 1
        return _python_blocks(model, spatial, prompt, temb, N, rope_cos, rope_sin, trans_mat)
    if FORCE_PYTHON:
        fn = _python_blocks_timed if TIMING else _python_blocks
        return fn(model, spatial, prompt, temb, N, rope_cos, rope_sin, trans_mat)
    BLOCK_LOOP_STATS["cpp_blocks"] += 1
    if TIMING:
        out, seconds = entry[1].forward_timed(spatial, prompt, temb, N, rope_cos, rope_sin, trans_mat, None)
        TIMES["cpp"].append(seconds)
        return out
    return entry[1].forward(spatial, prompt, temb, N, rope_cos, rope_sin, trans_mat, None)


def _build_step(model, timestep, spatial_in, prompt, M, grid, matmul_config):
    """What the C++ inner_step needs besides the blocks: weights (as Parameters), compute configs and the matmul plans."""
    import math

    from models.tt_dit.utils.matmul import get_1d_matmul_config

    ce = model.condition_embedder
    te, tproj_layer = ce.time_embedder, ce.time_proj
    factor = ce.timesteps_proj.time_proj_factor
    probe = ttnn.multiply(timestep, factor)  # only to read the padded shape the embedding has
    rows_total = math.prod(_padded(probe)[:-1])
    ttnn.deallocate(probe)

    def plan(weight, ck, rows_total_, dtype=None, M_=None):
        w = _padded(weight.data)
        K_, N_ = w[-2], w[-1]
        if rows_total_ <= 128:  # _linear: ttnn.linear with a 1D program config
            return {"prog1d": get_1d_matmul_config(rows_total_, K_, N_, grid), "cfg": None, "ck": ck, "dtype": dtype}
        return {"prog1d": None, "cfg": matmul_config(M_ if M_ is not None else rows_total_, K_, N_, grid), "ck": ck, "dtype": dtype}

    return {
        "time_proj_factor": factor,
        "te1_w": te.linear_1.weight, "te1_b": te.linear_1.bias,
        "te2_w": te.linear_2.weight, "te2_b": te.linear_2.bias,
        "tp_w": tproj_layer.weight, "tp_b": tproj_layer.bias,
        "patch_w": model.patch_embedding.proj_weight, "patch_b": model.patch_embedding.proj_bias,
        "scale_shift_table": model.scale_shift_table,
        "out_w": model.proj_out.weight, "out_b": model.proj_out.bias,
        "te1": plan(te.linear_1.weight, te.linear_1.compute_config, rows_total),
        "te2": plan(te.linear_2.weight, te.linear_2.compute_config, rows_total),
        "tproj": plan(tproj_layer.weight, tproj_layer.compute_config, rows_total),
        "outp": plan(model.proj_out.weight, model.hifi4_compute_kernel_config, M, model.output_dtype, M),
        "patch_ck": model.patch_embedding.compute_kernel_config,
        "norm_out_ck": model.norm_out.compute_kernel_config,
    }


def _wan_cpp_inner_step(model, fallback, spatial_1BNI, prompt_1BLP, rope_cos, rope_sin, trans_mat, N, timestep, gather_output=True):
    key = (id(model), tuple(spatial_1BNI.shape), tuple(prompt_1BLP.shape), "step")
    entry = _blocks_cache.get(key)
    if entry is None or entry[0] is not model:
        built = _build_blocks(model, spatial_1BNI, prompt_1BLP, timestep=timestep)
        entry = (model, built)
        _blocks_cache[key] = entry
    if entry[1] is None:
        return fallback(model, spatial_1BNI, prompt_1BLP, rope_cos, rope_sin, trans_mat, N, timestep, gather_output=gather_output)
    BLOCK_LOOP_STATS["cpp_steps"] = BLOCK_LOOP_STATS.get("cpp_steps", 0) + 1
    return entry[1].forward_step(timestep, spatial_1BNI, prompt_1BLP, N, rope_cos, rope_sin, trans_mat, gather_output)


def install_step() -> bool:
    """Replaces WanTransformer3DModel.inner_step by one C++ call: timestep conditioning, patch embedding, blocks, output."""
    from models.tt_dit.models.transformers.wan2_2.transformer_wan import WanTransformer3DModel

    fallback = WanTransformer3DModel.inner_step
    _originals.setdefault("model:inner_step", fallback)

    def inner_step(self, spatial_1BNI, prompt_1BLP, rope_cos_1HND, rope_sin_1HND, trans_mat, N, timestep, gather_output=True):
        return _wan_cpp_inner_step(self, fallback, spatial_1BNI, prompt_1BLP, rope_cos_1HND, rope_sin_1HND, trans_mat, N, timestep, gather_output)

    WanTransformer3DModel.inner_step = inner_step
    return True


# --- WanPipeline._step: one whole denoising step in C++ ---------------------------------------------------------------------
#
# denoise_step (wan_denoise.hpp) does the timestep and guidance tensors, the bf16 model input, the two inner steps, the CFG
# lerp and the UniPC solver step. The loop over steps, the choice of transformer, the first-iteration preparation and the
# schedule (sigmas and alphas from the diffusers scheduler, handed over at step 0) stay in Python. Used only for the plain
# path: not traced, not DBCache, UniPC solver, constant timestep per batch.

STEP_STATS = {"cpp": 0, "python": 0}


def install_denoise() -> bool:
    from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline

    original = WanPipeline._step
    _originals.setdefault("pipe:_step", original)

    def _step(
        self,
        *,
        step,
        t,
        transformer_idx,
        padded_sequence_length,
        permuted_latent_tt,
        mask,
        cond_latents,
        rope_args,
        latents_batch_size,
        cfg_enabled,
        traced,
    ):
        import ttnn_wan_cpp
        from models.tt_dit.utils.tensor import float32_tensor

        eligible = (
            not traced
            and not self._expand_timesteps
            and cond_latents is None
            and type(self._solver).__name__ == "UniPCSolver"
        )
        if eligible:
            ts = self.transformer_states[transformer_idx]
            prompt = ts.prompt_buffer
            key = (id(ts.model), tuple(permuted_latent_tt.shape), tuple(prompt.shape), "step")
            entry = _blocks_cache.get(key)
            if entry is None or entry[0] is not ts.model:
                import torch

                probe_timestep = float32_tensor(torch.zeros((latents_batch_size, 1, 1, 1)), device=self.mesh_device)
                entry = (ts.model, _build_blocks(ts.model, permuted_latent_tt, prompt, timestep=probe_timestep))
                ttnn.deallocate(probe_timestep)
                _blocks_cache[key] = entry
            if entry[1] is not None:
                solver = getattr(self, "_cpp_unipc", None)
                if solver is None:
                    solver = self._cpp_unipc = ttnn_wan_cpp.Unipc()
                if step == 0:
                    s = self._solver
                    solver.set_schedule(list(s.sigmas), list(s.alphas), s.order, s.variant.value == "bh2")
                STEP_STATS["cpp"] += 1
                return ttnn_wan_cpp.denoise_step(
                    entry[1],
                    solver,
                    step,
                    float(t),
                    permuted_latent_tt,
                    prompt,
                    ts.negative_prompt_buffer if cfg_enabled else None,
                    self._sequence_length,
                    rope_args["rope_cos_1HND"],
                    rope_args["rope_sin_1HND"],
                    rope_args["trans_mat"],
                    bool(cfg_enabled),
                    float(ts.guidance_scale),
                    int(latents_batch_size),
                )
        STEP_STATS["python"] += 1
        return original(
            self,
            step=step,
            t=t,
            transformer_idx=transformer_idx,
            padded_sequence_length=padded_sequence_length,
            permuted_latent_tt=permuted_latent_tt,
            mask=mask,
            cond_latents=cond_latents,
            rope_args=rope_args,
            latents_batch_size=latents_batch_size,
            cfg_enabled=cfg_enabled,
            traced=traced,
        )

    WanPipeline._step = _step
    return True


# --- The umT5 text encoder of the Wan pipeline in C++ ------------------------------------------------------------------------
#
# T5Encoder (wan_t5.hpp) runs the embedding, the layers, the final norm, the mask, the gather over the data-parallel axis,
# repeat and reshape. The tokenizer, the upload of tokens and mask and the relative position ids stay in Python.

T5_STATS = {"cpp": 0, "python": 0}
_t5_cache = {}  # id(TextEncoder) -> (encoder, T5Encoder or None)

_T5_TAIL = """        prompt_embeds = self._tt_encoder(tt_prompt, attention_mask=tt_mask)[-1]

        # use the mask to zero out the padding tokens.
        prompt_embeds = prompt_embeds * ttnn.unsqueeze(tt_mask, -1)

        prompt_embeds = self._ccl_manager.all_gather(prompt_embeds, dim=0, mesh_axis=DP_axis, use_hyperparams=True)

        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = ttnn.repeat(prompt_embeds, (1, num_videos_per_prompt, 1))
        return ttnn.reshape(prompt_embeds, (1, batch_size * num_videos_per_prompt, seq_len, -1))
"""
_T5_CALL = "        return _wan_cpp_t5(self, tt_prompt, tt_mask, DP_axis, batch_size, num_videos_per_prompt)\n"


def _build_t5(enc, tt_prompt, dp_axis):
    import ttnn_wan_cpp
    from models.tt_dit.encoders.t5.model_t5 import _compute_relative_position_bias
    from models.tt_dit.utils.matmul import get_matmul_core_grid

    m = enc._tt_encoder
    ccl = enc._ccl_manager
    mesh = enc._device
    pc = enc._encoder_parallel_config
    cfg = m.config
    tp = pc.tensor_parallel
    layers = list(m.encoder.layers)
    if ccl.topology != ttnn.Topology.Linear and tp.factor <= 1:
        return None
    grid = get_matmul_core_grid(mesh)
    l0 = layers[0]
    seq = tt_prompt.shape[-1]

    def w(p):
        return _padded(p.data)

    M = seq  # rows of the hidden states (padded[-2]); the batch per device is 1 for the Wan prompt pair
    if _padded(tt_prompt)[0] * seq <= 128:
        return None  # the plain linear would use the 1D matmul path, which is not ported here
    qw, wi, wo = w(l0.self_attn.q_proj.weight), w(l0.ff.dense_gated_dense.wi0.weight), w(l0.ff.dense_gated_dense.wo.weight)
    common = {
        "mesh_device": mesh,
        "bridge": CclBridge(ccl),
        "store": _ccl_stores.setdefault(id(ccl), (ccl, ttnn_wan_cpp.CclStore()))[1],
        "topology": ccl.topology,
        "num_links": ccl.num_links,
        "tp_axis": tp.mesh_axis,
        "dp_axis": dp_axis,
        "local_heads": cfg.num_heads // tp.factor,
        "eps": cfg.layer_norm_eps,
        "tok_w": m.token_embeddings.weight,
        "final_norm_w": m.final_layer_norm.weight,
        "position_ids": _compute_relative_position_bias(
            seq_length=seq,
            device=mesh,
            relative_attention_num_buckets=cfg.relative_attention_num_buckets,
            relative_attention_max_distance=cfg.relative_attention_max_distance,
        ),
        "cfg_qkvo": ttnn_wan_cpp.get_matmul_config(M, qw[-2], qw[-1], grid.x, grid.y),
        "cfg_wi": ttnn_wan_cpp.get_matmul_config(M, wi[-2], wi[-1], grid.x, grid.y),
        "cfg_wo": ttnn_wan_cpp.get_matmul_config(M, wo[-2], wo[-1], grid.x, grid.y),
        "gelu": l0.ff.dense_gated_dense.wi0.fused_activation_fn,
        "lin_ck": l0.self_attn.q_proj.compute_config,
        "wo_ck": l0.ff.dense_gated_dense.wo.compute_config,
        "norm_ck": l0.self_attn.layer_norm.compute_kernel_config,
        "hifi4_ck": l0.self_attn.hifi4_compute_config,
    }
    layer_dicts = [
        {
            "q_w": l.self_attn.q_proj.weight, "k_w": l.self_attn.k_proj.weight,
            "v_w": l.self_attn.v_proj.weight, "o_w": l.self_attn.o_proj.weight,
            "attn_norm_w": l.self_attn.layer_norm.weight, "ff_norm_w": l.ff.layer_norm.weight,
            "wi0_w": l.ff.dense_gated_dense.wi0.weight, "wi1_w": l.ff.dense_gated_dense.wi1.weight,
            "wo_w": l.ff.dense_gated_dense.wo.weight, "rel_w": l.self_attn.relative_attention_bias.weight,
        }
        for l in layers
    ]
    if not all(l.self_attn.use_relative_position_bias for l in layers):
        return None  # only UMT5 (a bias table in every layer) is ported
    return ttnn_wan_cpp.make_t5_encoder(common, layer_dicts)


def _wan_cpp_t5(enc, tt_prompt, tt_mask, dp_axis, batch_size, num_videos):
    entry = _t5_cache.get(id(enc))
    if entry is None or entry[0] is not enc:
        entry = (enc, _build_t5(enc, tt_prompt, dp_axis))
        _t5_cache[id(enc)] = entry
    if entry[1] is not None:
        T5_STATS["cpp"] += 1
        return entry[1].encode(tt_prompt, tt_mask, batch_size, num_videos)
    T5_STATS["python"] += 1
    prompt_embeds = enc._tt_encoder(tt_prompt, attention_mask=tt_mask)[-1]
    prompt_embeds = prompt_embeds * ttnn.unsqueeze(tt_mask, -1)
    prompt_embeds = enc._ccl_manager.all_gather(prompt_embeds, dim=0, mesh_axis=dp_axis, use_hyperparams=True)
    _, seq_len, _ = prompt_embeds.shape
    prompt_embeds = ttnn.repeat(prompt_embeds, (1, num_videos, 1))
    return ttnn.reshape(prompt_embeds, (1, batch_size * num_videos, seq_len, -1))


def install_t5() -> bool:
    import textwrap

    from models.tt_dit.pipelines.wan import text_encoder as te_mod

    source = inspect.getsource(te_mod.TextEncoder._encode)
    if source.count(_T5_TAIL) != 1:
        warnings.warn("TextEncoder._encode: tail not found exactly once; the C++ text encoder is not installed")
        return False
    te_mod._wan_cpp_t5 = _wan_cpp_t5
    namespace = {}
    exec(textwrap.dedent(source.replace(_T5_TAIL, _T5_CALL)), te_mod.__dict__, namespace)  # noqa: S102
    _originals.setdefault("t5:_encode", te_mod.TextEncoder._encode)
    te_mod.TextEncoder._encode = namespace["_encode"]
    return True


def install_blocks() -> bool:
    """Replaces the block loop of WanTransformer3DModel.forward and .inner_step by one C++ call per transformer pass."""
    import textwrap

    from models.tt_dit.models.transformers.wan2_2 import transformer_wan
    from models.tt_dit.models.transformers.wan2_2.transformer_wan import WanTransformer3DModel

    prepared = []
    for name, needle in (("forward", _BLOCK_LOOP_FORWARD), ("inner_step", _BLOCK_LOOP_INNER)):
        source = inspect.getsource(getattr(WanTransformer3DModel, name))
        if source.count(needle) != 1:
            warnings.warn(f"WanTransformer3DModel.{name}: block loop not found exactly once; the C++ loop is not installed")
            return False
        prepared.append((name, textwrap.dedent(source.replace(needle, _BLOCK_LOOP_CALL))))
    transformer_wan._wan_cpp_blocks = _wan_cpp_blocks
    for name, patched in prepared:
        namespace = {}
        exec(patched, transformer_wan.__dict__, namespace)  # noqa: S102 - our own patched copy of tt_dit's source
        _originals.setdefault("model:" + name, getattr(WanTransformer3DModel, name))
        setattr(WanTransformer3DModel, name, namespace[name])
    return True


_orig_uninstall = uninstall


def uninstall() -> None:  # noqa: F811 - extends the function above
    _orig_uninstall()
    from models.tt_dit.models.transformers.wan2_2.transformer_wan import WanTransformer3DModel

    if "gen:__call__" in _originals:
        from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline

        WanPipeline.__call__ = _originals.pop("gen:__call__")
        _generators.clear()
    if "sched:set_schedule" in _originals:
        from models.tt_dit.solvers.unipc import UniPCSolver

        UniPCSolver.set_schedule = _originals.pop("sched:set_schedule")
    if "vae:forward" in _originals:
        from models.tt_dit.models.vae.vae_wan2_1 import WanDecoder

        WanDecoder.forward = _originals.pop("vae:forward")
        _vae_cache.clear()
    if "t5:_encode" in _originals:
        from models.tt_dit.pipelines.wan import text_encoder as te_mod

        te_mod.TextEncoder._encode = _originals.pop("t5:_encode")
        _t5_cache.clear()
    if "pipe:_step" in _originals:
        from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline

        WanPipeline._step = _originals.pop("pipe:_step")
    for key in [k for k in _originals if k.startswith("model:")]:
        setattr(WanTransformer3DModel, key[6:], _originals.pop(key))
    _blocks_cache.clear()
    _ccl_stores.clear()


# --- The Wan VAE decoder, bottom-up: WanCausalConv3d ----------------------------------------------------------------------------


def build_causal_conv3d(layer):
    """A C++ CausalConv3d (wan_vae.hpp) with the weights, configs and mesh layout of a tt_dit WanCausalConv3d."""
    import ttnn_wan_cpp
    from types import SimpleNamespace

    from models.tt_dit.models.vae.vae_wan2_1 import _get_w_mask

    ccl, pc = layer.ccl_manager, layer.parallel_config

    def mask_provider(sharded_w, logical_w):
        probe = SimpleNamespace(shape=(1, 1, 1, sharded_w, 1))
        return _get_w_mask(layer._w_mask_cache, probe, logical_w, pc, layer.mesh_device, layer.dtype)

    return ttnn_wan_cpp.make_causal_conv3d(
        {
            "weight": layer.weight,
            "bias": layer.bias,
            "mesh_device": layer.mesh_device,
            "bridge": CclBridge(ccl),
            "store": _ccl_stores.setdefault(id(ccl), (ccl, ttnn_wan_cpp.CclStore()))[1],
            "mask_provider": mask_provider,
            "topology": ccl.topology,
            "num_links": ccl.num_links,
            "out_channels": layer.out_channels,
            "kernel_size": list(layer.kernel_size),
            "stride": list(layer.stride),
            "internal_padding": list(layer.internal_padding),
            "external_padding": list(layer.external_padding),
            "conv_config": layer.conv_config,
            "compute_kernel_config": layer.compute_kernel_config,
            "dtype": layer.dtype,
            "h_factor": pc.height_parallel.factor,
            "w_factor": pc.width_parallel.factor,
            "h_axis": pc.height_parallel.mesh_axis,
            "w_axis": pc.width_parallel.mesh_axis,
        }
    )


def build_residual_block(layer):
    """A C++ ResidualBlock (wan_vae.hpp) with the weights and configs of a tt_dit WanResidualBlock."""
    import ttnn_wan_cpp

    sc = layer.conv_shortcut
    return ttnn_wan_cpp.make_residual_block(
        {
            "norm1_w": layer.norm1.weight,
            "norm2_w": layer.norm2.weight,
            "sc_w": sc.weight if sc is not None else None,
            "sc_b": sc.bias if sc is not None else None,
            "conv1": build_causal_conv3d(layer.conv1),
            "conv2": build_causal_conv3d(layer.conv2),
            "eps": layer.norm1.norm_eps,
            "norm_ck": layer.norm_compute_kernel_config,
            "mm_ck": layer.matmul_compute_kernel_config,
        }
    )


def build_resample(layer):
    """A C++ Resample (wan_vae.hpp) for a tt_dit WanResample in upsample2d or upsample3d mode."""
    import ttnn_wan_cpp

    assert layer.is_upsample, "only the decoder's upsample modes are ported"
    return ttnn_wan_cpp.make_resample(
        {
            "conv": build_causal_conv3d(layer.conv),
            "is_3d": layer.is_3d,
            "time_conv": build_causal_conv3d(layer.time_conv) if layer.is_3d else None,
        }
    )


def build_attention_block(layer, ctx_conv):
    """A C++ AttentionBlock for a tt_dit WanAttentionBlock; ctx_conv is any C++ CausalConv3d of the same decoder (mesh, bridge, store)."""
    import ttnn_wan_cpp

    pc = layer.parallel_config
    return ttnn_wan_cpp.make_attention_block(
        {
            "norm_w": layer.norm.weight,
            "qkv_w": layer.to_qkv.weight,
            "qkv_b": layer.to_qkv.bias,
            "proj_w": layer.proj.weight,
            "proj_b": layer.proj.bias,
            "any_conv": ctx_conv,
            "h_factor": pc.height_parallel.factor,
            "w_factor": pc.width_parallel.factor,
            "h_axis": pc.height_parallel.mesh_axis,
            "w_axis": pc.width_parallel.mesh_axis,
            "w_only": layer.sdpa_t_fracture_w_only,
            "sdpa_program_config": layer.sdpa_program_config,
            "sdpa_ck": layer.sdpa_compute_kernel_config,
            "hifi4_ck": layer.hifi4_compute_kernel_config,
            "mm_ck": layer.mm_compute_kernel_config,
        }
    )


def build_mid_block(layer, ctx_conv):
    import ttnn_wan_cpp

    return ttnn_wan_cpp.make_mid_block(
        {
            "resnets": [build_residual_block(r) for r in layer.resnets],
            "attentions": [build_attention_block(a, ctx_conv) for a in layer.attentions],
        }
    )


def build_up_block(layer):
    import ttnn_wan_cpp

    return ttnn_wan_cpp.make_up_block(
        {
            "resnets": [build_residual_block(r) for r in layer.resnets],
            "upsampler": build_resample(layer.upsamplers) if layer.upsamplers is not None else None,
        }
    )


def build_decoder(dec):
    """A C++ Decoder for a tt_dit WanDecoder (post_quant_conv, the time chunks, the whole decoder3d, clamp)."""
    import ttnn_wan_cpp

    d3 = dec.decoder
    conv_in = build_causal_conv3d(d3.conv_in)
    return ttnn_wan_cpp.make_decoder(
        {
            "pq_w": dec.post_quant_conv.weight,
            "pq_b": dec.post_quant_conv.bias,
            "pq_ck": dec.post_quant_conv.compute_config,
            "norm_out_w": d3.norm_out.weight,
            "eps": d3.norm_out.norm_eps,
            "cached_conv_count": dec.cached_conv_count,
            "conv_in": conv_in,
            "conv_out": build_causal_conv3d(d3.conv_out),
            "mid": build_mid_block(d3.mid_block, conv_in),
            "ups": [build_up_block(u) for u in d3.up_blocks],
        }
    )


_vae_cache = {}  # id(WanDecoder) -> (decoder, C++ Decoder)


def install_vae() -> bool:
    """Replaces WanDecoder.forward (the whole VAE decoder from the latents to the clamped video) by one C++ call."""
    from models.tt_dit.models.vae.vae_wan2_1 import WanDecoder

    original = WanDecoder.forward
    _originals.setdefault("vae:forward", original)

    def forward(self, z_BTHWC, logical_h, t_chunk_size=1, logical_w=0):
        if self.dtype != ttnn.bfloat16:
            return original(self, z_BTHWC, logical_h, t_chunk_size, logical_w)
        entry = _vae_cache.get(id(self))
        if entry is None or entry[0] is not self:
            entry = (self, build_decoder(self))
            _vae_cache[id(self)] = entry
        STEP_STATS["vae"] = STEP_STATS.get("vae", 0) + 1
        return entry[1].forward(z_BTHWC, logical_h, 0 if t_chunk_size is None else t_chunk_size, logical_w)

    WanDecoder.forward = forward
    return True


# --- The noise schedule of the UniPC solver in C++ ----------------------------------------------------------------------------------


SCHEDULE_STATS = {"cpp": 0, "python": 0}


def install_schedule() -> bool:
    """UniPCSolver.set_schedule computes sigmas, alphas and timesteps in C++ instead of through the diffusers scheduler.

    Only for the Wan scheduler setup (flow sigmas, final sigma zero, no dynamic or terminal shift, no karras, exponential or beta sigmas);
    any other setup, or extra arguments, runs the original.
    """
    from models.tt_dit.solvers.schedule import Schedule
    from models.tt_dit.solvers.unipc import UniPCSolver, _State

    original = UniPCSolver.set_schedule
    _originals.setdefault("sched:set_schedule", original)

    def set_schedule(self, num_inference_steps=None, *, shift=None, **kwargs):
        import ttnn_wan_cpp

        c = self._scheduler.config
        supported = (
            not kwargs
            and num_inference_steps
            and c.use_flow_sigmas
            and not c.use_dynamic_shifting
            and not (c.use_karras_sigmas or c.use_exponential_sigmas or c.use_beta_sigmas)
            and c.shift_terminal is None
            and c.final_sigmas_type == "zero"
        )
        if not supported:
            SCHEDULE_STATS["python"] += 1
            return original(self, num_inference_steps, shift=shift, **kwargs)
        value = self._default_shift if shift is None else shift
        self._scheduler.register_to_config(flow_shift=value)  # the same side effect as the original
        sigmas, alphas, timesteps = ttnn_wan_cpp.make_flow_schedule(int(num_inference_steps), float(value), int(c.num_train_timesteps))
        self._schedule = Schedule(
            sigmas=tuple(sigmas), alphas=tuple(alphas), timesteps=tuple(timesteps), num_train_timesteps=int(c.num_train_timesteps)
        )
        self._states = {shape: _State(s.clean_preds, s.corrected, 0) for shape, s in self._states.items()}
        if self._state is not None:
            self._state = self._states[tuple(self._state.corrected.shape)]
        SCHEDULE_STATS["cpp"] += 1

    UniPCSolver.set_schedule = set_schedule
    return True


# --- WanPipeline.__call__ in C++ ------------------------------------------------------------------------------------------------------


GENERATE_STATS = {"cpp": 0, "python": 0}
_generators = {}  # id(pipeline) -> (pipeline, Generator)


def build_generator(pipe, width, height):
    """A C++ Generator for the plain T2V call of a tt_dit WanPipeline: the objects it needs, and callables for what still goes through Python
    (loading the weights of the two transformers, the text encoder and the VAE; building the C++ block objects)."""
    import glob
    import os

    import torch

    import ttnn_wan_cpp
    from models.tt_dit.utils.conv3d import aligned_channels
    from models.tt_dit.utils.tensor import float32_tensor

    mesh = pipe.mesh_device
    dit_ccl = pipe.dit_ccl_manager
    pc = pipe.parallel_config
    vpc = pipe.vae_parallel_config
    tp_axis, sp_axis = pc.tensor_parallel.mesh_axis, pc.sequence_parallel.mesh_axis
    dp_axis = 1 - tp_axis
    vae = pipe._vaes[(width, height)]
    te = pipe._text_encoder

    # the text encoder: tokenizer model file next to the checkpoint, the C++ encoder built against a probe of the tokens
    tokenizer_dir = os.path.dirname(glob.glob(os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub",
                                                            "models--" + pipe.checkpoint_name.replace("/", "--"), "snapshots", "*", "tokenizer", "spiece.model"))[0])
    dims_dp = [-1, -1]
    dims_dp[dp_axis] = 0
    dp_size = mesh.shape[dp_axis]
    n_prompts = -(-2 // dp_size) * dp_size  # positive and negative prompt, padded with blanks to a multiple of the data-parallel axis
    probe_tokens = ttnn_wan_cpp.upload_u32(mesh, [0] * (n_prompts * te._max_sequence_length), [n_prompts, te._max_sequence_length], "row_major", dims_dp)
    t5 = _build_t5(te, probe_tokens, dp_axis)
    assert t5 is not None, "the C++ text encoder does not apply to this configuration"
    decoder = build_decoder(vae._decoder)

    def text(idx):
        m = pipe.transformer_states[idx].model.condition_embedder.text_embedder
        return {
            "w1": m.linear_1.weight, "b1": m.linear_1.bias, "w2": m.linear_2.weight, "b2": m.linear_2.bias,
            "ck1": m.linear_1.compute_config, "ck2": m.linear_2.compute_config, "act": m.linear_1.fused_activation_fn,
        }

    def build_blocks(idx, latent, prompt, batch):
        model = pipe.transformer_states[idx].model
        probe = float32_tensor(torch.zeros((batch, 1, 1, 1)), device=mesh)
        built = _build_blocks(model, latent, prompt, timestep=probe)
        ttnn.deallocate(probe)
        assert built is not None, "the C++ blocks do not apply to this configuration"
        return built

    ctx = {}

    def transient_enter():
        ctx["c"] = pipe.vae_ccl_manager.transient_ping_pong_buffers()
        ctx["c"].__enter__()

    def transient_exit():
        ctx.pop("c").__exit__(None, None, None)

    ps = pipe.transformer.patch_size
    t_chunk = vae._t_chunk_size
    return ttnn_wan_cpp.make_generator(
        {
            "mesh_device": mesh,
            "bridge": CclBridge(dit_ccl),
            "store": _ccl_stores.setdefault(id(dit_ccl), (dit_ccl, ttnn_wan_cpp.CclStore()))[1],
            "topology": dit_ccl.topology,
            "num_links": dit_ccl.num_links,
            "tp_axis": tp_axis, "sp_axis": sp_axis, "dp_axis": dp_axis,
            "h_axis": vpc.height_parallel.mesh_axis, "w_axis": vpc.width_parallel.mesh_axis,
            "h_factor": vpc.height_parallel.factor, "w_factor": vpc.width_parallel.factor,
            "pF": ps[0], "pH": ps[1], "pW": ps[2],
            "out_channels": pipe.transformer.out_channels, "head_dim": pipe.transformer.blocks[0].attn1.head_dim,
            "z_dim": pipe._vae.config.z_dim,
            "scale_t": pipe.vae_scale_factor_temporal, "scale_s": pipe.vae_scale_factor_spatial,
            "num_frames": pipe._num_frames, "width": width, "height": height, "max_len": te._max_sequence_length,
            "t_chunk": 0 if t_chunk is None else t_chunk, "channel_unit": aligned_channels(1),
            "num_train_timesteps": int(pipe._solver.scheduler.config.num_train_timesteps),
            "boundary_ratio": float(pipe._boundary_ratio),
            "vae_mean": [float(v) for v in vae._latents_mean.flatten()],
            "vae_std": [float(v) for v in vae._latents_std.flatten()],
            "tokenizer_model": os.path.join(tokenizer_dir, "spiece.model"),
            "t5": t5, "decoder": decoder,
            "prepare_transformer": pipe._prepare_transformer,
            "prepare_text_encoder": pipe._prepare_text_encoder,
            "reload_vae": vae.reload_weights,
            "build_blocks": build_blocks,
            "transient_enter": transient_enter, "transient_exit": transient_exit,
            "text": [text(0), text(1)],
        }
    )


def install_generate() -> bool:
    """WanPipeline.__call__ runs the plain T2V case (one prompt, untraced, no DBCache, uint8 output) as one C++ call."""
    import torch

    from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline

    original = WanPipeline.__call__
    _originals.setdefault("gen:__call__", original)
    allowed = {"prompts", "negative_prompts", "num_inference_steps", "guidance_scale", "guidance_scale_2", "flow_shift", "seed", "output_type", "traced", "cache_config", "boundary_ratio", "num_videos_per_prompt", "on_event"}  # on_event (stage timing callback): not emitted by the C++ path

    def __call__(self, **kwargs):
        prompts = kwargs.get("prompts")
        ok = (
            set(kwargs) <= allowed
            and self.model_type == "t2v"
            and prompts is not None
            and len(prompts) == 1
            and not kwargs.get("traced", False)
            and kwargs.get("cache_config", None) is None
            and kwargs.get("boundary_ratio") is None
            and kwargs.get("num_videos_per_prompt") in (None, 1)
            and kwargs.get("output_type", "uint8") == "uint8"
            and self._cfg_enabled
            and self._expand_timesteps is False
            and type(self._solver).__name__ == "UniPCSolver"
            and len(self._resolutions) >= 1
            and self._num_frames % self.vae_scale_factor_temporal == 1
        )
        if not ok:
            GENERATE_STATS["python"] += 1
            return original(self, **kwargs)
        width, height = self._resolutions[0]
        entry = _generators.get(id(self))
        if entry is None or entry[0] is not self:
            entry = (self, build_generator(self, width, height))
            _generators[id(self)] = entry
        negs = kwargs.get("negative_prompts")
        negative = negs[0] if negs is not None else self.DEFAULT_NEGATIVE_PROMPT
        g1 = float(kwargs.get("guidance_scale", 4.0))
        g2 = kwargs.get("guidance_scale_2", 3.0)
        g2 = g1 if g2 is None else float(g2)
        shift = kwargs.get("flow_shift")
        shift = float(self._solver._default_shift if shift is None else shift)
        GENERATE_STATS["cpp"] += 1
        data, shape, t_denoise, t_vae = entry[1].generate(prompts[0], negative, int(kwargs["num_inference_steps"]), g1, g2, shift, int(kwargs.get("seed", 0)))
        import numpy as np

        self._ttnn_stage_seconds = {"denoising": t_denoise, "vae": t_vae}  # read by the media server adapter (its StageTimer)
        return torch.from_numpy(np.frombuffer(data, dtype=np.uint8).reshape(shape).copy())

    WanPipeline.__call__ = __call__
    return True
