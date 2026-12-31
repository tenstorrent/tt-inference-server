# gemma-4-12B-it Tenstorrent Support on BH P300

#### Useful links

- [BH P300 details](https://tenstorrent.com/hardware/blackhole)
- [Search other llm models](./README.md)
- [Search other models by model type](../../../README.md#models-by-model-type)

`gemma-4-12B-it` is also supported on hardware:

- [BH Galaxy](gemma-4-12B-it_blackhole_galaxy.md)
- [BH QuietBox 2](gemma-4-12B-it_p300x2.md)
- [P150](gemma-4-12B-it_p150.md)

## Quickstart - Deploy gemma-4-12B-it Inference Server on BH P300

See [prerequisites](../../prerequisites.md) for system software setup, e.g. for first-run or when experiencing issues.

This model is supported by [vLLM (tt-metal integration fork)](../../../vllm-tt-metal/README.md) inference engine.

**docker run command**

```bash
docker run \
  --env "HF_TOKEN=$HF_TOKEN" \
  --ipc host \
  --publish 8000:8000 \
  --device /dev/tenstorrent \
  --mount type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G \
  --volume volume_id_gemma-4-12B-it:/home/container_app_user/cache_root \
  ghcr.io/tenstorrent/tt-inference-server/agentic-models-vllm-server:0.29.0-57d4ca8d9112-f6fe76b \
  --model google/gemma-4-12B-it \
  --tt-device p300
```

**via run.py command**

```bash
python3 run.py --model google/gemma-4-12B-it --device p300 --workflow server --docker-server
```
For details on the run.py command, see the [run.py CLI Options](../../workflows_user_guide.md#runpy-cli-options) section of the User Guide.

## Model Parameters

| Parameter | Value |
|-----------|-------|
| Weights | [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) |
| Model Status | 🟢 Complete |
| Max Batch Size | 16 |
| Max Context Length | 262144 |
| Implementation Code | [gemma4-12b-p300](https://github.com/tenstorrent/agentic-models/tree/31009bba43ef5669383f69d9f891a493d68026bd/src/agentic_models/models/gemma_4_12b_it_p300/vllm) |
| tt-metal Commit | `57d4ca8d9112119828b9c47dbc014116b570aa8c` |
| vLLM Commit | `f6fe76b` |
| Docker Image | `ghcr.io/tenstorrent/tt-inference-server/agentic-models-vllm-server:0.29.0-57d4ca8d9112-f6fe76b` |
