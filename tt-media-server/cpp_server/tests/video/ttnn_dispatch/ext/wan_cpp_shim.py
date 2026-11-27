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
