# LLM Models

This page lists all supported large language model models and their device compatibility.

[Search other models by model type](../../../README.md#models-by-model-type)

## Supported Models

Models with status: TOP_PERF, COMPLETE, or FUNCTIONAL.

| Model Name | [Dual WH Galaxy](https://tenstorrent.com/hardware/galaxy) | [Quad WH Galaxy](https://tenstorrent.com/hardware/galaxy) | [WH Galaxy](https://tenstorrent.com/hardware/galaxy) | [BH Galaxy](https://tenstorrent.com/hardware/galaxy) | [BH LoudBox](https://tenstorrent.com/hardware/tt-loudbox) | [BH 4xP150](https://tenstorrent.com/hardware/tt-quietbox) | [BH P300](https://tenstorrent.com/hardware/blackhole) | [BH QuietBox 2](https://tenstorrent.com/hardware/tt-quietbox) | [P150](https://tenstorrent.com/hardware/blackhole) | [WH LoudBox/QuietBox](https://tenstorrent.com/hardware/tt-loudbox) | [N150](https://tenstorrent.com/hardware/wormhole) | [N300](https://tenstorrent.com/hardware/wormhole) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Llama-3.3-70B-Instruct](Llama-3.3-70B-Instruct_galaxy.md) | - | - | [🟢 Complete](Llama-3.3-70B-Instruct_galaxy.md) | - | [🟡 Functional](Llama-3.3-70B-Instruct_p150x8.md) | [🟡 Functional](Llama-3.3-70B-Instruct_p150x4.md) | - | [🟡 Functional](Llama-3.3-70B-Instruct_p300x2.md) | - | [🟡 Functional](Llama-3.3-70B-Instruct_t3k.md) | - | - |
| [Qwen3-32B](Qwen3-32B_galaxy.md) | - | - | [🟢 Complete](Qwen3-32B_galaxy.md) | [🟡 Functional](Qwen3-32B_blackhole_galaxy.md) | [🟡 Functional](Qwen3-32B_p150x8.md) | - | - | [🟡 Functional](Qwen3-32B_p300x2.md) | - | [🟡 Functional](Qwen3-32B_t3k.md) | - | - |
| [Llama-3.1-8B](Llama-3.1-8B_galaxy.md) | - | - | [🟡 Functional](Llama-3.1-8B_galaxy.md) | - | [🟡 Functional](Llama-3.1-8B_p150x8.md) | - | [🟡 Functional](Llama-3.1-8B_p300.md) | [🟡 Functional](Llama-3.1-8B_p300x2.md) | [🛠️ Experimental](Llama-3.1-8B_p150.md) | [🟢 Complete](Llama-3.1-8B_t3k.md) | [🟢 Complete](Llama-3.1-8B_n150.md) | [🟢 Complete](Llama-3.1-8B_n300.md) |
| [gemma-4-12B-it](gemma-4-12B-it_blackhole_galaxy.md) | - | - | - | [🟢 Complete](gemma-4-12B-it_blackhole_galaxy.md) | - | - | [🟢 Complete](gemma-4-12B-it_p300.md) | [🟢 Complete](gemma-4-12B-it_p300x2.md) | [🟢 Complete](gemma-4-12B-it_p150.md) | - | - | - |
| [gemma-4-31B-it](gemma-4-31B-it_blackhole_galaxy.md) | - | - | - | [🟢 Complete](gemma-4-31B-it_blackhole_galaxy.md) | - | - | - | [🟢 Complete](gemma-4-31B-it_p300x2.md) | - | - | - | - |
| [K2-Horizon-7B](K2-Horizon-7B_p300x2.md) | - | - | - | - | - | - | - | [🟢 Complete](K2-Horizon-7B_p300x2.md) | - | - | - | - |
| [Mistral-7B-Instruct-v0.3](Mistral-7B-Instruct-v0.3_t3k.md) | - | - | - | - | - | - | - | - | - | [🟢 Complete](Mistral-7B-Instruct-v0.3_t3k.md) | [🟢 Complete](Mistral-7B-Instruct-v0.3_n150.md) | [🟢 Complete](Mistral-7B-Instruct-v0.3_n300.md) |
| [Muse-Glimmer-30B](Muse-Glimmer-30B_p300x2.md) | - | - | - | - | - | - | - | [🟢 Complete](Muse-Glimmer-30B_p300x2.md) | - | - | - | - |
| [NemoChonk-Nano-95B-A7B-Preview](NemoChonk-Nano-95B-A7B-Preview_p300x2.md) | - | - | - | - | - | - | - | [🟢 Complete](NemoChonk-Nano-95B-A7B-Preview_p300x2.md) | - | - | - | - |
| [Qwen3.8-27B](Qwen3.8-27B_p300x2.md) | - | - | - | - | - | - | - | [🟢 Complete](Qwen3.8-27B_p300x2.md) | - | - | - | - |
| [gemma-4-26B-A4B-it](gemma-4-26B-A4B-it_p300x2.md) | - | - | - | - | - | - | - | [🟡 Functional](gemma-4-26B-A4B-it_p300x2.md) | - | - | - | - |
| [granite-4.2-30b](granite-4.2-30b_p300x2.md) | - | - | - | - | - | - | - | [🟡 Functional](granite-4.2-30b_p300x2.md) | - | - | - | - |
| [Inkling-2-Mini](Inkling-2-Mini_p300x2.md) | - | - | - | - | - | - | - | [🟡 Functional](Inkling-2-Mini_p300x2.md) | - | - | - | - |
| [K2-Horizon-MoVA-36B-A4B](K2-Horizon-MoVA-36B-A4B_p300x2.md) | - | - | - | - | - | - | - | [🟡 Functional](K2-Horizon-MoVA-36B-A4B_p300x2.md) | - | - | - | - |
| [Llama-3.1-8B-Instruct](Llama-3.1-8B-Instruct_p300x2.md) | - | - | - | - | - | - | - | [🟡 Functional](Llama-3.1-8B-Instruct_p300x2.md) | - | - | - | - |
| [Llama-3.2-1B](Llama-3.2-1B_t3k.md) | - | - | - | - | - | - | - | - | - | [🟡 Functional](Llama-3.2-1B_t3k.md) | [🟡 Functional](Llama-3.2-1B_n150.md) | [🟡 Functional](Llama-3.2-1B_n300.md) |
| [Llama-3.2-3B](Llama-3.2-3B_t3k.md) | - | - | - | - | - | - | - | - | - | [🟡 Functional](Llama-3.2-3B_t3k.md) | [🟡 Functional](Llama-3.2-3B_n150.md) | [🟡 Functional](Llama-3.2-3B_n300.md) |
| [Nanbeige4.3-33B](Nanbeige4.3-33B_p300x2.md) | - | - | - | - | - | - | - | [🟡 Functional](Nanbeige4.3-33B_p300x2.md) | - | - | - | - |
| [NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16_p300x2.md) | - | - | - | - | - | - | - | [🟡 Functional](NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16_p300x2.md) | - | - | - | - |
| [Ornith-1.5-9B](Ornith-1.5-9B_p300x2.md) | - | - | - | - | - | - | - | [🟡 Functional](Ornith-1.5-9B_p300x2.md) | - | - | - | - |
| [Qwen2.5-72B](Qwen2.5-72B_galaxy.md) | - | - | [🟡 Functional](Qwen2.5-72B_galaxy.md) | - | - | - | - | - | - | [🟡 Functional](Qwen2.5-72B_t3k.md) | - | - |
| [Qwen3-8B](Qwen3-8B_galaxy.md) | - | - | [🟡 Functional](Qwen3-8B_galaxy.md) | - | - | - | - | - | - | [🟡 Functional](Qwen3-8B_t3k.md) | [🟡 Functional](Qwen3-8B_n150.md) | [🟡 Functional](Qwen3-8B_n300.md) |
| [Qwen3.6-27B](Qwen3.6-27B_p150x4.md) | - | - | - | - | - | [🛠️ Experimental](Qwen3.6-27B_p150x4.md) | - | [🟡 Functional](Qwen3.6-27B_p300x2.md) | - | - | - | - |
| [Qwen3.6-35B-A3B](Qwen3.6-35B-A3B_p300x2.md) | - | - | - | - | - | - | - | [🟡 Functional](Qwen3.6-35B-A3B_p300x2.md) | - | - | - | - |
| [QwQ-32B](QwQ-32B_galaxy.md) | - | - | [🟡 Functional](QwQ-32B_galaxy.md) | - | - | - | - | - | - | [🟡 Functional](QwQ-32B_t3k.md) | - | - |

## Experimental Models

Models with EXPERIMENTAL status are under active development and may have stability or performance issues.

| Model Name | [Dual WH Galaxy](https://tenstorrent.com/hardware/galaxy) | [Quad WH Galaxy](https://tenstorrent.com/hardware/galaxy) | [WH Galaxy](https://tenstorrent.com/hardware/galaxy) | [BH Galaxy](https://tenstorrent.com/hardware/galaxy) | [BH LoudBox](https://tenstorrent.com/hardware/tt-loudbox) | [BH 4xP150](https://tenstorrent.com/hardware/tt-quietbox) | [BH P300](https://tenstorrent.com/hardware/blackhole) | [BH QuietBox 2](https://tenstorrent.com/hardware/tt-quietbox) | [P150](https://tenstorrent.com/hardware/blackhole) | [WH LoudBox/QuietBox](https://tenstorrent.com/hardware/tt-loudbox) | [N150](https://tenstorrent.com/hardware/wormhole) | [N300](https://tenstorrent.com/hardware/wormhole) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [gpt-oss-120b](gpt-oss-120b_galaxy.md) | - | - | [🛠️ Experimental](gpt-oss-120b_galaxy.md) | [🛠️ Experimental](gpt-oss-120b_blackhole_galaxy.md) | - | - | - | [🛠️ Experimental](gpt-oss-120b_p300x2.md) | - | [🛠️ Experimental](gpt-oss-120b_t3k.md) | - | - |
| [AFM-4.5B](AFM-4.5B_t3k.md) | - | - | - | - | - | - | - | - | - | [🛠️ Experimental](AFM-4.5B_t3k.md) | - | [🛠️ Experimental](AFM-4.5B_n300.md) |
| [DeepSeek-R1-0528](DeepSeek-R1-0528_dual_galaxy.md) | [🛠️ Experimental](DeepSeek-R1-0528_dual_galaxy.md) | [🛠️ Experimental](DeepSeek-R1-0528_quad_galaxy.md) | [🛠️ Experimental](DeepSeek-R1-0528_galaxy.md) | - | - | - | - | - | - | - | - | - |
| [diffusiongemma-26B-A4B-it](diffusiongemma-26B-A4B-it_p300x2.md) | - | - | - | - | - | - | - | [🛠️ Experimental](diffusiongemma-26B-A4B-it_p300x2.md) | - | - | - | - |
| [Kolibri-1-BF16](Kolibri-1-BF16_p300x2.md) | - | - | - | - | - | - | - | [🛠️ Experimental](Kolibri-1-BF16_p300x2.md) | - | - | - | - |
| [Ornith-1.5-35B-A3B](Ornith-1.5-35B-A3B_p300x2.md) | - | - | - | - | - | - | - | [🛠️ Experimental](Ornith-1.5-35B-A3B_p300x2.md) | - | - | - | - |
| [Qwen3.5-27B](Qwen3.5-27B_p150x4.md) | - | - | - | - | - | [🛠️ Experimental](Qwen3.5-27B_p150x4.md) | - | - | - | - | - | - |
