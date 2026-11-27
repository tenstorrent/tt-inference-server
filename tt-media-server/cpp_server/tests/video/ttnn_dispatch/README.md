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
| Whole block as one C++ function, then the 40-block loop | not started | | the CCL buffer and semaphore ping-pong state, the weights and the matmul config tables live in Python and would have to move |
| Trace capture and replay in C++ | not started | | |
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
