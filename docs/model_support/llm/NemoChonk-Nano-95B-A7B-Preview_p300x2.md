# NemoChonk-Nano-95B-A7B-Preview Tenstorrent Support on BH QuietBox 2

#### Useful links

- [BH QuietBox 2 details](https://tenstorrent.com/hardware/tt-quietbox)
- [Search other llm models](./README.md)
- [Search other models by model type](../../../README.md#models-by-model-type)

## Quickstart - Deploy NemoChonk-Nano-95B-A7B-Preview Inference Server on BH QuietBox 2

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
  --volume volume_id_NemoChonk-Nano-95B-A7B-Preview:/home/container_app_user/cache_root \
  ghcr.io/tenstorrent/tt-inference-server/agentic-models-vllm-server:0.29.0-57d4ca8d9112-f6fe76b \
  --model mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --tt-device p300x2
```

**via run.py command**

```bash
python3 run.py --model mistralai/NemoChonk-Nano-95B-A7B-Preview --device p300x2 --workflow server --docker-server
```
For details on the run.py command, see the [run.py CLI Options](../../workflows_user_guide.md#runpy-cli-options) section of the User Guide.

## Model Parameters

| Parameter | Value |
|-----------|-------|
| Weights | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| Model Status | 🟢 Complete |
| Max Batch Size | 16 |
| Max Context Length | 73728 |
| Implementation Code | [nemochonk-nano-qb2](https://github.com/tenstorrent/agentic-models/tree/31009bba43ef5669383f69d9f891a493d68026bd/src/agentic_models/models/nemochonk_nano_95b_a7b_preview/vllm) |
| tt-metal Commit | `57d4ca8d9112119828b9c47dbc014116b570aa8c` |
| vLLM Commit | `f6fe76b` |
| Docker Image | `ghcr.io/tenstorrent/tt-inference-server/agentic-models-vllm-server:0.29.0-57d4ca8d9112-f6fe76b` |
