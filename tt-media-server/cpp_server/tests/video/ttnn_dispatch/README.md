# Moving the Wan2.2 transformer from Python ttnn calls to C++ calls, one piece at a time

Branch `abulatovicTT/ttnn-cpp-block` (from `cpp-dit-runners`). Status: work in progress.

## What we are doing and why

The C++ video server runs Wan2.2 through the Python pipeline in `tt-metal/models/tt_dit`. The ttnn operations
(matmul, attention, norms, CCL) are C++ already; Python only decides which ones to call, in what order, with which
tensors, and calls them through nanobind one at a time. The goal is to take Python out of that path where it can be
taken out, **without rewriting the model at once**: move the operation calls of one piece of the model into one C++
function, call that function from the unchanged Python model, check that the video is bit-identical, and repeat with the
next piece. When every piece is in C++, the Python model code is no longer needed at run time.

## What the measurements said (so the work is judged by the right yardstick)

Measured on a T3K, Wan2.2 T2V, 4 steps (reports `2026-11-23-ttnn-python-vs-cpp-dispatch-t3k.md`, not committed):

| | Result |
|---|---|
| Cost of one ttnn call from Python against C++ (same device setup) | about 3 to 4 us more in Python, on about 29 us |
| Calls per generation without trace | 28,783 (about 0.1 s of 78 s in the Python layer) |
| One whole transformer-block op sequence, 40 times | Python 207.4 ms, C++ 207.3 ms (same) |
| Trace on, galaxy-like regime | the denoising loop is one call per step; what is left on the host is mostly the VAE decoder |

So the goal of this branch is **not** a speed-up of today's 78 s run. It is to move the model into C++ in safe steps (no
Python interpreter or GIL in the server, memory and trace under C++ control, simpler deployment) and to have a
measurement after every step, so a step that costs speed is seen at once.

## What changes, and what does not

| | |
|---|---|
| `tt-metal` | **not edited at all** (it is the model team's repository). |
| New C++ extension `ttnn_wan_cpp` | a nanobind module that takes and returns the Python `ttnn.Tensor` objects and calls ttnn C++ functions directly. Built with the same nanobind source, compiler (clang++-20) and flags as tt-metal's `_ttnn`, which is what makes the Tensor type shared. |
| Python shim `wan_cpp_shim.py` | replaces `WanTransformerBlock.forward` and `WanAttention.forward` at run time with versions that call the C++ functions. Installed only when the sha256 of the original source matches the one the shim was written against; any change in tt_dit leaves the original untouched and prints a warning. |
| Weights, CCL manager, semaphores, persistent buffers, scheduler, VAE | stay in Python for now and are passed to the C++ functions as arguments. |
| The server (`cpp_server`) | unchanged. |

## The pieces, and where each stands

Calls that reach the C++ functions in one whole generation (T3K, 4 steps, 28,783 ttnn calls in total from Python without the
shim; 10,332 of them go through C++ with all shims installed, 36 %):

| Piece (Python code it replaces) | C++ function | Calls | Status |
|---|---|---|---|
| Timestep modulation at the start of a block | `block_modulation` | 320 | done, bit-identical |
| Core of self-attention with ring SDPA (`N` is an int or a uint32 device tensor) | `attention_core_ring` | 320 | done, bit-identical |
| Fused QKV / KV projection matmul | `minimal_matmul_split` | 640 | done, bit-identical |
| Output projection fused with addcmul (`WanAttention._to_out_fused_addcmul`) | `dit_minimal_matmul_addcmul_fused` | 320 | done, bit-identical |
| `norm_q`/`norm_k` with rope (fused distributed rmsnorm) | `dit_fused_distributed_rmsnorm` | 1,280 | done, bit-identical |
| Block norms (fused distributed layernorm) | `dit_fused_distributed_layernorm` | 968 | done, bit-identical |
| Cross-attention core and non-ring self-attention | `scaled_dot_product_attention` | 320 | done, bit-identical |
| All-gather and reduce-scatter of `CCLManager` | `all_gather_async`, `reduce_scatter_minimal_async` | 3,964 / 352 | done, bit-identical |
| Plain linear and gated residual | `minimal_matmul`, `addcmul` | 1,528 / 320 | done, bit-identical |
| `get_matmul_config` tables (`ext/matmul_config.hpp`, generated `matmul_tables.hpp`) | `get_matmul_config` | block setup | done: 4,856 shapes equal to Python, 0 differences; whole pipeline bit-identical |
| Whole block as one C++ function, and the loop over the 40 blocks (`WanBlocks`, `ext/wan_blocks.hpp`) | `WanBlocks.forward` | all 8 passes per generation, from the very first call | done for the T3K configuration (Linear topology, TP 4, SP 2, FSDP), bit-identical |
| `inner_step` around the blocks: sinusoidal timestep embedding, time embedder, time projection (reduce-scatter without persistent buffers), patch embedding, output norm, gather, `proj_out` | `WanBlocks.forward_step` | 8 of 8 steps per generation | done for the T3K configuration, bit-identical |
| One denoising step (`WanPipeline._step`): timestep and guidance tensors, bf16 model input, cond and uncond `inner_step`, CFG `lerp`, UniPC solver step | `denoise_step`, `Unipc` (`ext/wan_denoise.hpp`) | 4 of 4 steps per generation | done for the plain path, bit-identical |
| umT5 text encoder (embedding, 24 layers, final norm, mask, gather, repeat) | `T5Encoder` (`ext/wan_t5.hpp`) | 1 of 1 encode per generation | done, bit-identical (tokenizer, token/mask upload and relative position ids stay in Python) |
| Trace capture and replay in C++ | not started | | cannot be checked on this T3K (`dynamic_load` moves the weights) |
| VAE decoder, scheduler, text encoder | not started | | the VAE decode is the largest host cost that remains with trace on |

What still runs through Python between these calls: `add`, `load_tensor` (weight loading), `reshape`, `permute`,
`typecast`, `chunk`, `unsqueeze` and the model code that orders the calls (about 18,400 of the 28,783 calls).

Each piece is accepted only if the whole pipeline output is bit-identical to the original run (same seed, prompt, steps)
and the time is not worse.

### Whole-pipeline result of the two pieces (T3K, 4 steps, seed 7, untraced, one run each)

| Call | Time | Same video as the original |
|---|---|---|
| original | 77.80 s | (reference) |
| C++ modulation | 77.87 s | yes, bit-identical |
| C++ attention core | 77.90 s | yes, bit-identical |
| both | 78.09 s | yes, bit-identical |
| original again | 77.88 s | yes, bit-identical |

A second run with the QKV piece added (same setup, seven calls; the machine was noisier, so the whole range moved):

| Call | Time | Same video as the original |
|---|---|---|
| original | 78.02 s | (reference) |
| C++ modulation | 78.20 s | yes |
| C++ attention core | 81.75 s | yes |
| modulation + attention | 78.68 s | yes |
| C++ QKV projection | 78.14 s | yes |
| all three | 79.92 s | yes |
| original again | 79.98 s | yes |

All seven videos are bit-identical. The time moved by up to 3.7 s between calls, including the two unmodified calls (78.02 and
79.98 s), so these are run-to-run variations of the machine, not an effect of the C++ pieces; no speed change can be claimed
in either direction.

The C++ attention core receives the CCL persistent buffers, the global semaphores, the SDPA program config, the compute
kernel config, the mesh device, the topology and the sub-device id from Python, so these types all cross the boundary.
The times are within 0.3 s (0.4 %) of each other, one run per variant: no speed change can be claimed in either direction,
and the run with both pieces being 0.2 s slower is inside what one run can show.

## Files

| File | What it is |
|---|---|
| `ext/ttnn_wan_cpp.cpp` | the C++ functions and the nanobind module |
| `ext/CMakeLists.txt` | builds the extension against tt-metal's build tree |
| `ext/wan_cpp_shim.py` | installs the C++ functions into tt_dit at run time (`install()`, `install_attention()`, `uninstall()`) |
| `ext/test_block_modulation.py` | the C++ modulation against the Python lines it replaces: bit-exact, and the host time of each |
| `ext/test_shim_pipeline.py` | whole pipeline calls, original against each shim combination: bit-identity and time |
| `block_py.py`, `block_cpp.cpp` | a block-shaped op sequence in Python and in C++ (host cost comparison, no real weights, no CCL) |
| `CMakeLists.txt` | builds the standalone C++ benchmark programs |

## How to build and run (T3K)

```
TTM=/localdev/abulatovic/tt-metal
cmake -S ext -B build_ext -G Ninja \
  -DPython_EXECUTABLE=$TTM/python_env/bin/python3 \
  -Dnanobind_DIR=$TTM/.cpmcache/nanobind/<hash from build_Release>/cmake \
  -DCMAKE_PREFIX_PATH=$TTM/build_Release \
  -DTT-Metalium_DIR=$TTM/build_Release/lib/cmake/tt-metalium -DTT-NN_DIR=$TTM/build_Release/lib/cmake/tt-nn \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++-20 -DTTNN_SOURCE_INCLUDE=$TTM/ttnn/cpp
ninja -C build_ext
source $TTM/python_env/bin/activate
export TT_METAL_HOME=$TTM TT_METAL_RUNTIME_ROOT=$TTM HF_HUB_OFFLINE=1 TT_DIT_CACHE_DIR=<tt_dit cache>
export PYTHONPATH=$TTM:$PWD/build_ext:$PWD/ext
python ext/test_shim_pipeline.py result.json
```

The `nanobind_DIR` hash is the one of the nanobind checkout in `$TTM/.cpmcache/nanobind/`; use the same one tt-metal was built with.

## Things to know

- **Device setup must match Python's.** A C++ program that opens the mesh with `MeshDevice::create` defaults gets a compute grid
  of 8x7 and a different dispatch, and looks 8 to 38 % slower. Use `ttnn::device::create_cluster_aware_dispatch_config()`
  (grid 8x8). This misled the first comparison; see the corrected report.
- **The shim is a text patch of tt_dit's source.** It is guarded by sha256 and by "each patch point found exactly once", so a
  changed tt_dit disables it instead of running a stale copy. When tt_dit changes, the shim and its expected hashes have to be
  updated together with the C++ function.
- **Trace.** On a T3K, `traced=True` currently gives noise on the second call because `dynamic_load` moves the weights after
  the trace is captured (found, not fixed; see the report). The shim is tested untraced. On a galaxy (`dynamic_load` off) the
  trace works and the C++ pieces apply there too, but nothing here was run on a galaxy.
- **No galaxy numbers.** Everything measured is from a T3K.

### Whole-pipeline result with every shim installed (T3K, 4 steps, seed 7, untraced, 27 Nov)

| Call | Time | Same video as the original |
|---|---|---|
| original | 78.34 s | reference |
| all C++ pieces (10,332 calls) | 78.50 s | yes, bit-identical |
| original again | 78.26 s | yes, bit-identical |

### The whole block loop in C++ (T3K, 27 Nov)

`WanBlocks` (`ext/wan_blocks.hpp`) runs the device calls of all 40 blocks in C++. Python keeps the weights (read from
each `Parameter.data` on every call, because the pipeline reloads them), the matmul and SDPA program configs (chosen once
from Python's tables with the same arguments) and the `CCLManager`. A `CclScope` reads the manager's ping-pong buffers,
semaphore sets and indices when it first needs them, cycles them in C++, and writes the indices back when the pass ends,
so Python calls before and after the loop continue the same ping-pong. `install_blocks()` replaces the block loops of
`WanTransformer3DModel.forward` and `.inner_step` (sha-guarded text patch like the others). If the configuration is not
the T3K one (Ring topology, no FSDP, 1D-matmul sizes) it is not installed for that model and the Python blocks run.

Whole pipeline, 6 calls in one process, video of every call bit-identical to the first plain call:

| Call | Time |
|---|---|
| original / original again | 78.46 s, 78.26 s |
| C++ block loop | 78.18 s |
| timing call, Python blocks / C++ blocks | 78.30 s, 78.50 s |
| original again | 78.12 s |

Host cost of one block with the device idle before it (time until the last device call of the block returned), 6 passes
of 40 blocks each:

| | per block (median) | per pass of 40 blocks | per generation (8 passes) |
|---|---|---|---|
| Python blocks | 3.44 to 3.64 ms | 141 to 153 ms | about 1.2 s |
| C++ loop | 2.36 to 2.50 ms | 98 to 103 ms | about 0.8 s |

The C++ loop takes about a third less host time than the Python blocks (about 1.1 ms per block, 46 ms per pass, about
0.4 s per generation). The 2.4 ms that remains is the ttnn dispatch itself (about 110 device calls per block). On this
T3K the generation is device-bound (78 s), so the saving is not visible in the total time.

### No Python block on the first pass (30 Nov)

The C++ code now makes the persistent CCL buffers itself (`CclStore`, `ext/wan_blocks.hpp`): when `CCLManager` already holds the
pair for a shape the pair is shared with it (its ping-pong index is read at the start of a pass and written back at the end),
otherwise C++ allocates it with the same allocations the manager makes (ping-pong pairs for all-gather and reduce-scatter,
stats pairs from `dit_fused_distributed_*_create_stats_buffer`). One `CclStore` serves both transformers of a manager.
Every pass of the first call already runs in C++ (8 of 8).

Two things found on the way, both about DRAM, which is nearly full (about 870 of 1020 MB per bank before the blocks, and the
persistent buffers are about 175 MB per bank):

- The buffers must exist once, not once per owner. C++ and the manager must share a pair, and the two transformers must share
  the pool (a second pool per transformer ran out of DRAM).
- The reduce-scatter pair is by far the largest (2 x [2, 1, M, D] per device). It is allocated before anything else of the
  first pass (`reserve_reduce_scatter`), while the memory is still in one piece.

Test (`WAN_OWN_BUFFERS_ONLY=1`): the manager's buffers are freed first, so C++ has to allocate all of its own (DRAM 690 -> 868 MB
per bank); the video of that first call is bit-identical to plain Python. The normal test (5 calls, all videos bit-identical,
79.3 to 79.8 s on a noisier machine day) passes too.

### The matmul config tables in C++ (30 Nov)

`get_matmul_config` of `utils/matmul.py` (exact table entry, then the entry with the same M tiles per core, then 8x8x8 with a 2x2
subblock) is in C++ (`ext/matmul_config.hpp`); the 307 table rows of the 7 core grids are generated from the Python module by
`gen_matmul_tables.py` into `matmul_tables.hpp`, together with the sha256 of the source. `test_matmul_config.py` (no device) compares
it with Python on every table key, its neighbours, unknown K and random shapes: 4,856 shapes, 0 differences (a first version had 5,
because ties between equally near M must keep the first table entry, so the generator keeps the dict order). The shim uses the C++
tables only while the sha matches the current `utils/matmul.py`, otherwise it falls back to Python and warns. Limits: configs added at
run time with `register_matmul_configs` are not in the generated table; the heuristic and nearest-blocking branches are not ported
(the block does not use them). Whole pipeline with the C++ configs: 5 calls, all videos bit-identical.

### The whole inner_step in C++ (30 Nov)

`WanBlocks.forward_step` (`ext/wan_blocks.hpp`, `install_step()` in the shim) runs `WanTransformer3DModel.inner_step` as one C++
call: `prepare_timestep_conditioning` (sinusoidal embedding with cos/sin/concat, the two time-embedder linears with silu, the time
projection with a reduce-scatter that uses a barrier semaphore and no persistent buffers, squeeze and unflatten), the patch
embedding, the 40 blocks, the output modulation, the distributed layernorm with fp32 output, the gather over tensor parallel,
`proj_out` and the gather over sequence parallel. The three small linears of the timestep path run as `ttnn.linear` with a 1D
program config (rows <= 128, as `_linear` does); those 1D configs are still chosen in Python at setup (`get_1d_matmul_config`), the
`proj_out` block config comes from the C++ tables. Whole pipeline, 5 calls: all 8 steps of the first call in C++, every video
bit-identical (78.7 to 79.3 s on this day's machine).

Still Python around it: `combined_step` and the pipeline loop, the scheduler, weight loading, the 1D config choice, VAE and text
encoder.

### Weight loading from C++: measured, no gain (30 Nov)

`ttnn_wan_cpp.load_tensors(paths, mesh, threads)` loads many `.tensorbin` files with the GIL released (`bench_load_weights.py`
times it). The 855 tensors of one Wan2.2 transformer on the T3K (page cache warm): Python `ttnn.load_tensor` loop 1.97 s (twice:
1.99, 1.95), C++ one thread 1.91 s (1.92), C++ four threads 1.77 s. That is 3 to 10 % at best, 0.06 to 0.2 s per load, and a
generation loads a transformer twice. The time is the upload to the device, not Python, so a C++ weight store was not written:
it would also have to take over the load, eviction and reload lifecycle of `dynamic_load` for no measurable time.

### One denoising step in C++ (30 Nov)

`denoise_step` (`ext/wan_denoise.hpp`, `install_denoise()` in the shim) is `WanPipeline._step` for the plain path: the float32 timestep
and guidance tensors (built with `Tensor::from_vector`, replicated over the mesh), the bf16 model input, `forward_step` with the prompt
and with the negative prompt, `lerp(uncond, cond, guidance)` and the UniPC solver step. `Unipc` mirrors `solvers/unipc.py` line for line
(order 1 and 2, BH1 and BH2, the same operations in the same order; the scalar coefficients are computed in double like Python's floats
and handed to ttnn as float). It is used only when the step is untraced, not DBCache, the solver is UniPC and the timestep is
constant per batch; otherwise the original `_step` runs.

What stays in Python: the loop over steps and the choice of transformer, the first-iteration preparation (latents upload, rope
features), the schedule itself (sigmas and alphas come from the diffusers scheduler and are handed to C++ at step 0) and the initial
noise. The noise cannot move: it comes from torch's random generator, which C++ would not reproduce bit for bit.

Whole pipeline, 5 calls: all 4 steps of the first call in C++, every video bit-identical (78.7 to 79.3 s).

### Text encoder and VAE: measured before porting, the gain is below 0.3 % (30 Nov)

`count_wan_stages.py` times the two stages that are still Python and counts their ttnn calls (one warm-up generation, one measured
one, T3K, 4 steps, 79.1 s in total):

| Stage | Wall time | ttnn calls | Time inside the calls | Python call layer (calls x 3.4 us) | All host dispatch (calls x ~29 us, upper bound) |
|---|---|---|---|---|---|
| text encoder (umT5) | 0.12 s | 906 | 0.08 s | 3 ms | 26 ms |
| VAE decode | 3.05 s | 6,709 | 2.70 s | 23 ms | 195 ms |

The VAE host is mostly waiting for the conv3d on the chips (2.70 of 3.05 s inside ttnn calls). Moving both stages to C++ would save
about 0.03 s (the Python layer) and at most 0.22 s (all host dispatch, if it could be hidden completely): 0.04 to 0.3 % of 79 s. The
VAE decoder alone is 2,138 lines of Python (conv3d blockings, causal caches, group norms) and the umT5 encoder is a second model, so it
was not ported: weeks of work for a gain smaller than the run-to-run noise of the machine (about 0.3 s). Worth doing only if the goal is
a server with no Python interpreter at all, not for speed.

### The umT5 text encoder in C++ (30 Nov)

`T5Encoder` (`ext/wan_t5.hpp`, `install_t5()`) runs the encoder of `pipelines/wan/text_encoder.py` after the tokens and the mask are on the
device: embedding, 24 layers (RMS norm with an fp32 round trip, q/k/v, split heads, scores plus relative position bias plus mask, fp32 softmax,
output projection with two gathers; gated GELU feed-forward with a row-parallel projection and reduce-scatter), the final norm, the mask, the
gather over the data-parallel axis (barrier semaphore, no persistent buffer), repeat and reshape. `CclScope` gained `all_gather_ex` and
`reduce_scatter_any` for rank 3 tensors and the hyper-parameters of `get_ag_hyperparams`. The tokenizer, the upload of tokens and mask and the
relative position ids stay in Python; the VAE decoder is not ported.

Whole pipeline, 5 calls: the very first call runs the text encoder and all 4 denoising steps in C++; every video is bit-identical (78.7 to
79.3 s, one 80.1 s call on a noisier minute of the machine).

### PCC of one real block against torch (30 Nov)

`ext/test_block_pcc.py` runs block 0 of Wan2.2 with real weights (same setup and inputs as tt_dit's `test_wan_transformer_block`: 2x4 mesh,
sp axis 0, tp axis 1, 1 link, Linear, FSDP, seed 0) three ways: the torch reference (diffusers, fp32, CPU), tt_dit's Python block and the
C++ block (`WanBlocks` with one block). tt_dit's own thresholds for this test are PCC >= 0.9995 and relative RMSE <= 0.032.

| Input | Tokens | PCC Python vs torch | PCC C++ vs torch | Relative RMSE C++ vs torch | C++ vs Python |
|---|---|---|---|---|---|
| `short_seq` | 4,000 | 0.999969 | 0.999969 | 0.0097 | bit-identical (PCC 1.0, RMSE 0) |
| `14b-480p` | 32,760 | 0.999922 | 0.999922 | 0.0144 | bit-identical (PCC 1.0, RMSE 0) |

The C++ block has the same accuracy as the Python block against the torch reference (both above the thresholds), and its output equals the
Python block's output bit for bit.

### The Wan VAE decoder in C++, step 1: WanCausalConv3d (30 Nov)

`ext/wan_vae.hpp` has `CausalConv3d.forward` (`WanCausalConv3d.forward` of `models/vae/vae_wan2_1.py`): concatenation with the cache of the
previous chunk, the width mask, the causal zero padding in time (fused into the neighbor pad when there is a height halo, a standalone
`pad` otherwise), the halo exchange (`neighbor_pad_async` over the height and width mesh axes with the manager's zero-filled persistent
buffers and the np and barrier semaphores, cycled in C++) and `conv3d`. `CclScope` gained `np_buffer`, `np_semaphore` and
`barrier_semaphore`.

`ext/test_vae_conv.py` (one layer, 96 to 96 channels, kernel 3, padding 1, the T3K VAE layout: height over mesh axis 1 with factor 4,
width over axis 0 with factor 2): the C++ output equals tt_dit's Python layer bit for bit in all three cases: plain, with the cache of the
previous chunk, and with padded rows and columns (logical size smaller than the padded one).

Next in the decoder: the residual block, the mid block, the upsample, the attention block, then the whole decoder with the time chunks.

### The Wan VAE decoder in C++, step 2: WanResidualBlock (30 Nov)

`ResidualBlock` and `FeatCache` (`ext/wan_vae.hpp`): the optional shortcut linear (a `minimal_matmul` with the block config of the C++ tables;
the 1D path is not ported), RMS norm with fused SiLU, the two causal convs with the feature cache of the previous chunk (slot per cached conv,
shared index like `feat_cache` and `feat_idx`), the second norm, the residual add. `ext/test_vae_resblock.py` on a T3K: 96 to 96 and 96 to 192
channels (with the shortcut), two chunks in a row (the first with an empty cache, the second with the cache of the first) and without a cache:
all four cases bit-identical to tt_dit's `WanResidualBlock`.

Next: the mid block, the upsample, the attention block, then the whole decoder with the time chunks.

### The Wan VAE decoder in C++, step 3: WanResample (upsample) (30 Nov)

`Resample` (`ext/wan_vae.hpp`): upsample2d and upsample3d of the decoder. upsample3d: the temporal doubling (`time_conv`, reshape to
(B, T, H, W, 2, C), permute, reshape to (B, 2T, H, W, C)) with every case of the feature cache: an empty cache with one frame (the "Rep" marker,
kept as a flag next to the cache slot), the Rep path (zero frame in front), a real cache, an empty cache with more than two frames (frame 0
passes through, the rest goes through `time_conv`, the last frames are cached and zero-padded in front when fewer than two), and the no-cache mode
(T = 1, 2, 3). Then the nearest x2 upsample and the spatial conv at the upsampled resolution (`WanConv2d` is the same C++ layer as the causal
conv without cache and without time padding). `ext/test_vae_resample.py` on a T3K: seven cases, all bit-identical to tt_dit's `WanResample`,
including the returned logical height and width.

The downsample modes belong to the encoder, which the T2V pipeline does not use, and are not ported.
Next: the attention block, the mid block, the up block, then the whole decoder with the time chunks.

### The whole Wan VAE decoder in C++ (30 Nov)

Steps 4 to 6 of the decoder, all in `ext/wan_vae.hpp`: `AttentionBlock` (gather H and W, slice the padding, split T over the devices with
`mesh_partition`, RMS norm, qkv, one-head SDPA, projection, gather T, re-pad, scatter, residual), `MidBlock`, `UpBlock`, and `Decoder`
(`WanDecoder.forward`: `post_quant_conv`, the time chunks with the feature cache (frame 0 alone, then groups of `t_chunk_size`), `conv_in`, the mid
block, the up blocks, the output norm, `conv_out`, permute, concat, clamp). `install_vae()` replaces `WanDecoder.forward` by one C++ call.
Not ported: the fp32 path (the decoder runs in bf16), the 1D linear path (rows <= 128) and the encoder.

Tests on a T3K:
- `ext/test_vae_attention.py`: the attention block is bit-identical to `WanAttentionBlock` with T = 3, T = 1 and with padded rows and columns.
- `ext/test_shim_pipeline.py`: whole pipeline, 5 calls. The very first call runs the text encoder, the 4 denoising steps and the VAE decoder in C++
  (no Python block before it); every video is bit-identical to the Python pipeline (79.2 to 79.5 s).

### VAE decode: C++ against Python, and a bug the pipeline test could not see (30 Nov)

`ext/bench_vae_stage.py` times the VAE decode stage of a whole generation in one process, three generations with the Python decoder and then four
with the C++ decoder (T3K, 832x480, 81 frames, bf16):

| | VAE decode stage |
|---|---|
| Python decoder | 3.053, 3.059, 3.059 s |
| C++ decoder | 3.058 (first, builds the decoder), 3.057, 3.052, 3.060 s |

No difference: the stage is the conv3d and attention on the chips (2.70 of 3.05 s were spent inside ttnn calls waiting). The host dispatch of
the 6,709 calls that the C++ decoder takes out of Python is at most 0.2 s and hidden behind the device.

The benchmark found a bug: the pipeline decodes inside `CCLManager.transient_ping_pong_buffers()`, which frees the buffers first made during a
decode when it ends, and the C++ decoder kept them in its store between decodes, so the second decode failed with a `KeyError` in the
manager. Every variant of the pipeline test decodes only once, so it did not show. Each decode now has a `CclStore` of its own, dropped at the
end of the call.

### Taking Python out of the host side: schedule, noise, host prep (1 Dec)

Pure C++ (no device), each one compared with the Python/torch code it replaces, bit for bit:

| Piece | File | Check |
|---|---|---|
| Noise schedule of the UniPC scheduler (flow sigmas, shift, timesteps, alphas) | `wan_schedule.hpp`, `install_schedule()` | `test_schedule.py`: 60 combinations (12 step counts x 5 shifts), sigmas, alphas and timesteps identical |
| `torch.manual_seed(s); torch.randn(shape)` | `wan_noise.cpp`, `avx_mathfun_torch.h` | `test_noise.py`: 70 cases (Wan latent shapes, odd sizes, 7 seeds), identical |
| Patchify and pad, unpatchify, rope cos/sin tables, VAE input (denormalise, channels last, padding) | `wan_host.hpp` | `test_host.py`: 23 cases against torch and diffusers, identical |

Two things found on the way, both about the last bit of floating point:

- The compiler fuses a multiply and an add into one FMA, which rounds once. Python's doubles never do that, so with FMA the schedule differed in
  one timestep out of 60 (666 against 667). The module is now built with `-ffp-contract=off`.
- `torch.randn` on this CPU takes torch's AVX2 Box-Muller path with the polynomial log, sin and cos of `avx_mathfun.h` (not libm) and GCC's fused
  multiply-adds. The C++ copy uses the same header and is built with `-ffp-contract=fast`, in a file of its own because a pragma cannot do it for
  intrinsics. It reproduces torch only for a torch that picks this kernel (checked with torch 2.14); sizes below 16 are not ported.

Whole pipeline with the schedule in C++ and the module built with `-ffp-contract=off` (5 calls): the first call runs the text encoder, the 4 denoising
steps, the VAE decoder and the noise schedule in C++; every video bit-identical to the Python pipeline (79.1 to 79.6 s).

### The UMT5 tokenizer and prompt_clean in C++ (1 Dec)

`ext/wan_tokenizer.hpp`: a reader of `spiece.model` (the protobuf wire format, no protobuf library), the sentencepiece normalizer (this model has
the `identity` rule and an empty character map; the nmt_nfkc map with the darts-clone double-array trie is ported too), the unigram Viterbi encoder with
byte fallback, the T5 wrapper (eos 1, pad 0, truncation to 511 + eos, 512 tokens and the attention mask) and a subset of tt_dit's `prompt_clean`
(plain text, HTML entities, fullwidth ASCII, curly quotes, Latin ligatures, whitespace). `darts.h` is darts-clone (BSD, copied with its licence).
The sentencepiece C++ library itself was not built: its CMake downloads protobuf from GitHub, which the session's permission check refused.

`ext/test_tokenizer.py` (no device), 713 texts: the default Chinese negative prompt, prompts, Unicode, emoji, entities, 300 random character strings:
`prompt_clean` identical to tt_dit's (0 differences), token ids identical to Python sentencepiece (0), the T5 wrapper identical to the Hugging Face
`T5Tokenizer` call of the pipeline (1 difference: a single unbroken string of 3,000 characters, which the Hugging Face wrapper splits differently).
Not supported: ftfy's mojibake repair and Unicode NFC (they only matter for text that is already broken), and `<extra_id_N>` split by the wrapper.

### Host to device and back from C++ (1 Dec)

`ext/wan_device_io.hpp`: `upload` (a host array, the shape, dtype, layout and, per mesh axis, the dimension it shards or -1 for replicated; built on
`create_distributed_tensor`), `download_first_f32` (the first device's tensor) and `download_concat` (all devices concatenated, `aggregate_tensor`).
`ext/test_device_io.py` on a T3K: the same data uploaded with the C++ functions and with tt_dit's torch path gives tensors with the same dtype, layout and
shape and the same values device by device for the tokens (uint32, row-major, batch sharded), the mask (bf16), the latents and rope tables (fp32, sequence
sharded), the rotation matrix (replicated) and the VAE input (bf16, height and width sharded); the two downloads equal `ttnn.to_torch` with the composers.

## Whole `WanPipeline.__call__` in C++ (30 Nov)

`wan_generate.hpp` (`Generator`) runs the plain T2V call as one C++ call: prompt cleaning and tokenizer, text encoder, flow schedule, initial
noise, patchify/rope upload, the denoising loop with the transformer switch, the VAE decoder and the uint8 conversion. Python only supplies
the already built objects and loads the weights (`_prepare_transformer`, `_prepare_text_encoder`, `vae.reload_weights`). `install_generate()`
patches `WanPipeline.__call__` for one prompt, untraced, no cache, uint8 and falls back to the original otherwise. Test: `ext/test_generate.py`
(T3K, 832x480, 81 frames, 4 steps, seed 7): the uint8 video of both C++ calls equals the Python one (max diff 0), and Python again equals it.
Time: Python 79.5 / 79.9 s, C++ 81.7 / 81.5 s. C++ is about 2 s slower; not yet investigated (candidates: host noise and tokenizer on
the critical path, weight reload not overlapped).

## Ring path for a Blackhole galaxy (1 Dec) — written, NOT run on a galaxy

Target: the tt_dit preset `_PRESETS_BH[(4, 8)]` (Ring, 2 links, TP 4 on axis 0, SP 8 on axis 1, no FSDP, no dynamic load). Only a T3K was
available, so none of this has run on its hardware. What exists:
- `wan_galaxy_configs.hpp`: C++ `get_agmm_config` (v3 rules), `get_fused_mmrs_params` (v2.3 rules), `get_fabric_agmm_config`, tables generated
  by `gen_matmul_tables.py`; `test_galaxy_configs.py` compares them with the Python functions on 33,858 shapes (Wormhole and patched
  Blackhole branches), 0 mismatches.
- `wan_blocks.hpp`: `c.ring` branch: projections as `all_gather_minimal_matmul_async` (or the strided variant for fabric-table shapes),
  to_out with the fused addcmul, feed-forward output as `minimal_matmul_strided_reduce_scatter_async`; new buffer/semaphore handling in
  `CclScope` (outputs-only RS pair, strided semaphore pool, progress/credit counters). Plans are chosen by Python at setup (`_ring_plans`).
- `matmul_core_grid` (11x10 clamp on a Blackhole galaxy) in the VAE linears and the text embedder; the prompts are padded to the data-parallel axis.
- Not covered: `exp_ring` SDPA (TP 4 / SP 32 quad galaxy), the 1D matmul path, anything not in the single-galaxy preset.
- Checked here: it compiles; the Linear path on a T3K is unchanged (video bit-identical to Python, 2 C++ calls); an independent read of every Ring
  call against the Python layers found no argument discrepancy (two small points fixed). The fused matmul + reduce-scatter accepts only Ring, so it
  cannot be exercised on the T3K. `ext/test_generate.py` opens 4x8 with the ring fabric when it sees 32 devices.
