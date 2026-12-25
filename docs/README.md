# Developer Documentation

Directory of development docs for working on tt-inference-server.

## Getting Started

- [Workflows User Guide](workflows_user_guide.md) - Main entry point for using the `run.py` CLI, including requirements, CLI options, serving LLMs, benchmarks, evals, and reports
- [Workflow Runner](../workflows/README.md) - Detailed reference for the workflow runner CLI, execution modes, client-side scripts, and model configuration

## Development

- [Development](development.md) - Git workflows, branching strategy, pre-commit setup, and release process
- [Add Support for New Model](add_support_for_new_model.md) - Step-by-step guide for adding new model support, including evals and benchmark targets
- [Model Id Naming Contract](model_id_naming.md) - How a model id becomes a filename, artifact name or job name, and how to read one back; shared with tt-shield

## Testing & Debugging

- [Running vLLM Parameter Tests](run_vllm_param_tests.md) - How to run vLLM parameter-specific tests for development and debugging
- [Running TT-Triage](running_tt_triage.md) - Using the TT-Triage debugging tool to diagnose system hangs on Tenstorrent hardware

## Benchmarking & Performance

- [Performance Benchmarks](../reference_config/benchmarking/README.md) - The `benchmarks` workflow: sweep, warmup, targets and grading, outputs, acceptance procedure
- [Benchmarking Tools](benchmarking_tools.md) - The client tools (vLLM, AIPerf, GenAI-Perf, GuideLLM) and how their metrics differ

## Model Configuration

- [Run Model on Specific Commit](run_model_on_commit.md) - How to run a model on a specific tt-metal or other dependency commit
- [Qwen4-35B-A3B on QB2 (B=8)](models/qwen4_35b_a3b_qb2.md) - Getting started on the four-chip QuietBox 2: catalogue server boot, the measured B=8/K=3 spec, and how to run and read an AgentX arm
- [Experimental Models](experimental_models.md) - List of models with experimental status under active development

## Deployment

- [Multi-Host Deployment](multihost_deployment.md) - Guide for distributed inference across multiple systems (like Dual/Quad Galaxy)
