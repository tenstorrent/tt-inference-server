# Ornith-1.5-35B-A3B Tenstorrent Support on BH QuietBox 2

#### Useful links

- [BH QuietBox 2 details](https://tenstorrent.com/hardware/tt-quietbox)
- [Search other llm models](./README.md)
- [Search other models by model type](../../../README.md#models-by-model-type)

## Quickstart - Deploy Ornith-1.5-35B-A3B Inference Server on BH QuietBox 2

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
  --volume volume_id_Ornith-1.5-35B-A3B:/home/container_app_user/cache_root \
  ghcr.io/tenstorrent/tt-inference-server/agentic-models-vllm-server:0.27.0-37178622051a-f6fe76b \
  --model ornith-ai/Ornith-1.5-35B-A3B \
  --tt-device p300x2
```

**via run.py command**

```bash
python3 run.py --model ornith-ai/Ornith-1.5-35B-A3B --device p300x2 --workflow server --docker-server
```
For details on the run.py command, see the [run.py CLI Options](../../workflows_user_guide.md#runpy-cli-options) section of the User Guide.

## Model Parameters

| Parameter | Value |
|-----------|-------|
| Weights | [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) |
| Model Status | 🛠️ Experimental |
| Max Batch Size | 32 |
| Max Context Length | 262144 |
| Implementation Code | [ornith15-35b-a3b-qb2](https://github.com/tenstorrent/agentic-models/tree/4a7b956f71de4390acbbdd2e31aacf0fb67d85e4/src/agentic_models/models/ornith_1_5_35b_a3b/vllm) |
| tt-metal Commit | `37178622051a06321789c9962d1c4b9b753a8131` |
| vLLM Commit | `f6fe76b` |
| Docker Image | `ghcr.io/tenstorrent/tt-inference-server/agentic-models-vllm-server:0.27.0-37178622051a-f6fe76b` |
