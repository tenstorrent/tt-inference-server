# TT non-LLM inference server

This server is built to serve non-LLM models. Currently supported models:

1. SDXL-trace
2. SDXL-image-to-image
3. SDXL-edit
4. SD3.5
5. Flux1
6. Mochi1
7. Wan2.2
8. Motif-Image-6B-Preview
9. Qwen-Image
10. Whisper
11. Microsoft Resnet (Forge)
12. VLLM with TT Plugin
13. bge-large-en-v1.5
14. Qwen3-Embedding-8B

# Repo structure

1. Config - config files that can be overridden by environment variables.
2. Domain - Domain and transfer objects
3. Model services - Services for processing models, scheduler for models and a runner
4. Open_ai_api - controllers in OpenAI flavor
5. Resolver - creator of scheduler and model, depending on the config creates singleton instances of scheduler and model service
6. Security - Auth features
7. Tests - general end to end tests
8. Model runners - runners for devices and models. Runner_fabric is responsible for creating a needed runner

More details about each folder will be provided below

# Request flow: validation at submit, then a job

![Request flow: every check runs at submit and answers with an HTTP code and message; an accepted request becomes a job that a device worker runs on the model pipeline](docs/request-flow.svg)

A request is checked in the server before anything is queued (schema, model readiness, media, the model's own policy, room in the queue) and rejected with an HTTP code and message; once accepted it becomes a job that a device worker runs on the model pipeline, and its outputs or error are read back from the job record. Endpoint names follow the per-model generation API design (#5466).

# API Versioning

All API endpoints use the `/v1` prefix to match the OpenAI API standard. Legacy paths without the `/v1` prefix are still supported during a deprecation period but will be removed after **2026-06-30**.

## Versioned vs legacy paths

| Primary (use this)                                          | Legacy (deprecated)                                  | Method | Description                                |
|-------------------------------------------------------------|------------------------------------------------------|--------|--------------------------------------------|
| `/v1/images/generations`                                    | `/image/generations`                                 | POST   | Text-to-image generation                   |
| `/v1/images/image-to-image`                                 | `/image/image-to-image`                              | POST   | Image-to-image (SDXL img2img)              |
| `/v1/images/edits`                                          | `/image/edits`                                       | POST   | Image editing (SDXL edit)                  |
| `/v1/audio/transcriptions`                                  | `/audio/transcriptions`                              | POST   | Speech-to-text                             |
| `/v1/audio/translations`                                    | `/audio/translations`                                | POST   | Speech-to-English (translation)            |
| `/v1/audio/speech`                                          | `/audio/speech`                                      | POST   | Text-to-speech                             |
| `/v1/videos/generations`                                    | `/video/generations`                                 | POST   | Text-to-video generation                   |
| `/v1/videos/generations/i2v`                                | `/video/generations/i2v`                             | POST   | Image-to-video generation (Wan2.2 I2V)     |
| `/v1/videos/generations/{job_id}`                           | `/video/generations/{job_id}`                        | GET    | Get video job metadata                     |
| `/v1/videos/generations/{job_id}/download`                  | `/video/generations/{job_id}/download`               | GET    | Download generated video                   |
| `/v1/videos/generations/{job_id}/cancel`                    | `/video/generations/{job_id}/cancel`                 | POST   | Cancel video job (record is kept)          |
| `/v1/videos/generations/{job_id}`                           | `/video/generations/{job_id}`                        | DELETE | Delete finished video job and its file     |
| `/v1/videos/jobs`                                           | `/video/jobs`                                        | GET    | List all video jobs                        |
| `/v1/cnn/search-image`                                      | `/cnn/search-image`                                  | POST   | CNN image search                           |
| `/v1/fine_tuning/catalog`                                   | n/a                                                  | GET    | Available fine-tuning catalog              |
| `/v1/fine_tuning/jobs`                                      | n/a                                                  | POST   | Create fine-tuning job                     |
| `/v1/fine_tuning/jobs`                                      | n/a                                                  | GET    | List fine-tuning jobs                      |
| `/v1/fine_tuning/jobs/{job_id}`                             | n/a                                                  | GET    | Get fine-tuning job metadata               |
| `/v1/fine_tuning/jobs/{job_id}/cancel`                      | n/a                                                  | POST   | Cancel fine-tuning job                     |
| `/v1/fine_tuning/jobs/{job_id}/metrics`                     | n/a                                                  | GET    | Get training metrics                       |
| `/v1/fine_tuning/jobs/{job_id}/logs`                        | n/a                                                  | GET    | Get job logs                               |
| `/v1/fine_tuning/jobs/{job_id}/checkpoints`                 | n/a                                                  | GET    | List checkpoints for a job                 |
| `/v1/fine_tuning/jobs/{job_id}/checkpoints/{checkpoint_id}` | n/a                                                  | GET    | Download checkpoint as a zip               |
| `/v1/tokenize`                                              | `/tokenize`                                          | POST   | Tokenize text                              |
| `/v1/detokenize`                                            | `/detokenize`                                        | POST   | Detokenize token ids back to text          |

The following endpoints were already on `/v1` and have no legacy path:

| Endpoint                       | Method | Description                                                     |
|--------------------------------|--------|-----------------------------------------------------------------|
| `/v1/completions`              | POST   | OpenAI-compatible text completions (vLLM)                       |
| `/v1/chat/completions`         | POST   | OpenAI-compatible chat completions (vLLM)                       |
| `/v1/embeddings`               | POST   | OpenAI-compatible text embeddings                               |

## Deprecation headers

Requests to legacy paths return three extra HTTP headers per RFC 8594 and RFC 8288:

```
Deprecation: true
Sunset: 2026-06-30
Link: </v1/images/generations>; rel="successor-version"
```

- **`Deprecation: true`** -- signals the endpoint is deprecated.
- **`Sunset: 2026-06-30`** -- the date after which the legacy path will be removed.
- **`Link`** -- points to the replacement `/v1/...` endpoint.

## Maintenance and observability endpoints

These endpoints are always registered (regardless of `MODEL_SERVICE`) and do not use the `/v1` prefix:

| Endpoint            | Method | Description                                                                                  |
|---------------------|--------|----------------------------------------------------------------------------------------------|
| `/tt-liveness`      | GET    | Service liveness + model readiness payload (Tenstorrent-specific)                            |
| `/health`           | GET    | OpenAI/vLLM-compatible health check. 200 when ready, 405 while loading, 503 after a failed startup |
| `/tt-deep-reset`    | POST   | Schedules a deep reset of the service and its model                                          |
| `/tt-reset-device`  | POST   | Schedules a reset for a single device. Requires `device_id` query parameter                  |
| `/metrics`          | GET    | Prometheus metrics (path configurable via `PROMETHEUS_ENDPOINT`)                              |
| `/docs`             | GET    | Swagger UI (only when `ENVIRONMENT=development`)                                             |
| `/redoc`            | GET    | ReDoc UI (only when `ENVIRONMENT=development`)                                               |
| `/openapi.json`     | GET    | OpenAPI schema (only when `ENVIRONMENT=development`)                                         |
| `/static/*`         | GET    | Static assets served from `tt-media-server/static/`                                           |

`/health` (while not ready) and `/tt-liveness` carry the startup state: `ever_ready`, `startup_failed`, `startup_seconds` and, after a failed startup, `error` and `startup_error`.

Examples:

```bash
# Liveness (no auth required)
curl 'http://127.0.0.1:8000/tt-liveness'

# Health (200 when model is ready, 405 while loading, 503 after a failed startup)
curl -i 'http://127.0.0.1:8000/health'

# Schedule a deep reset of the service and its model
curl -X POST 'http://127.0.0.1:8000/tt-deep-reset'

# Reset a specific device by ID
curl -X POST 'http://127.0.0.1:8000/tt-reset-device?device_id=0'

# Prometheus metrics scrape
curl 'http://127.0.0.1:8000/metrics'
```

# Installation instructions

To just run a server build a docker file and run it.

For development running:

1. Setup tt-metal and all the needed variables for it
2. Make sure you're in tt-metal's python env
3. Clone tt-inference-server repo and switch to dev branch
4. ```sudo apt update && sudo apt install -y ffmpeg && uv pip install -r requirements.txt``` from tt-media-server
5. ```export ENVIRONMENT=development``` to enable the `/docs`, `/redoc` and `/openapi.json` endpoints (they are disabled by default)
6. ```uvicorn main:app --lifespan on --port 8000``` (lifespan methods are needed to init device and close the devices)

## SDXL setup

### Standard SDXL Setup
1. ```export MODEL_RUNNER=tt-sdxl-trace```
2. Run the server ```uvicorn main:app --lifespan on --port 8000```

### SDXL with Tensor Parallelism (TP2)
1. ```export TP2=true```
2. ```export MODEL_RUNNER=tt-sdxl-trace```
3. Run the server ```source run_uvicorn.sh```

**Note:** TP2 configuration requires exactly 2 TT devices and is only supported for SDXL models.

### SDXL Image To Image Setup
1. ```export MODEL_RUNNER=tt-sdxl-image-to-image```
2. Run the server ```uvicorn main:app --lifespan on --port 8000```

### SDXL Edit Setup
1. ```export MODEL_RUNNER=tt-sdxl-edit```
2. Run the server ```uvicorn main:app --lifespan on --port 8000```


## SD-3.5 setup

Its easiest to use the [Special Environment Variable Overrides](#special-environment-variable-overrides) to help create the necessary setup for the target device.

### Standard SD-3.5 Setup
1. Set the model special env variable ```export MODEL=stable-diffusion-3.5-large```
2. Set device special env variable ```export DEVICE=galaxy``` or ```export DEVICE=t3k```
3. Run the server ```uvicorn main:app --lifespan on --port 8000```

### SD-3.5 with Custom Device Mesh Configurations

For optimized performance, you can use pre-configured device mesh setups:

#### Base Configuration (8 devices: 2x4 mesh)
```bash
export SD_3_5_BASE=true
export MODEL=stable-diffusion-3.5-large
export DEVICE=galaxy
source run_uvicorn.sh
```

#### Fast Configuration (32 devices: 4x8 mesh)
```bash
export SD_3_5_FAST=true
export MODEL=stable-diffusion-3.5-large
export DEVICE=galaxy
source run_uvicorn.sh
```

**Important Notes:**
- Base configuration requires 8 TT devices arranged in a 2x4 mesh
- Fast configuration requires 32 TT devices arranged in a 4x8 mesh
- Only Galaxy and T3K hardware with sufficient devices is supported
- Choose the configuration based on your hardware availability and performance requirements


## Supported DiT models
The setup for other supported DiT models is very similar to [Standard SD-3.5 Setup](#standard-sd-35-setup). Choose a configuration from the table below, and run the server.

| MODEL | Supported device options|
|-------|--------|
| stable-diffusion-3.5-large | galaxy, t3k |
| flux.1-dev | galaxy, t3k, p300, qbge |
| flux.1-schnell | galaxy, t3k, p300, qbge |
| motif-image-6b-preview | galaxy, t3k |
| qwen-image | galaxy, t3k |
| qwen-image-2512 | galaxy, t3k |
| mochi-1-preview | galaxy, t3k |
| Wan2.2-T2V-A14B-Diffusers | galaxy, t3k, qbge, galaxy_quad |
| Wan2.2-I2V-A14B-Diffusers | galaxy, t3k, p150x4, p150x8, p300x2 |
| MiniMax-H3-FL2VA | galaxy, galaxy_quad |
| MiniMax-H3-Ref2VA | galaxy, galaxy_quad |
| MiniMax-H3-FL2VA-LightX2V | galaxy, galaxy_quad |
| MiniMax-H3-Ref2VA-LightX2V | galaxy, galaxy_quad |
| MiniMax-H3-FL2VA-HyperFlow | galaxy, galaxy_quad |
| MiniMax-H3-Ref2VA-HyperFlow | galaxy, galaxy_quad |
| MiniMax-H3-T2VA-FastH3 | galaxy, galaxy_quad |
| MiniMax-H3-Ref2VA-FastH3-Omni | galaxy, galaxy_quad |

A server can start from compiled kernels and converted weights that CI produced; see [Image with prebuilt kernels and weights](#image-with-prebuilt-kernels-and-weights).

## Basic Single Host Deployment

```bash
MODEL=<MODEL> DEVICE=<DEVICE> uvicorn main:app --lifespan on --port 8000
```

## Basic Multi-host (tt-run) Deployment

A mesh that spans several hosts (e.g. a 4x32 mesh across four Blackhole Galaxies, "the quad") starts with the same server command as a single host, wrapped in `tt-run`:

```bash
tt-run --rank-binding <rank_bindings.yaml> \
       --mpi-args "--host <host0>,<host1>,<host2>,<host3> --rankfile <rankfile> --bind-to none --tag-output" \
       bash -c "source <env.sh> && source <media-server>/python_env/bin/activate && cd <media-server> && \
                MODEL=<MODEL> DEVICE=galaxy_quad \
                uvicorn main:app --host 0.0.0.0 --lifespan on --port 8000"
```

## VLLM with TT Plugin Setup

The server supports running large language models using VLLM with the Tenstorrent plugin.

### Prerequisites

1. **Install the TT-VLLM Plugin**

   Follow the installation instructions from the repository:
   https://github.com/tenstorrent/tt-inference-server/tree/dev/tt-vllm-plugin

2. **Required Environment Variables**

   ```bash
   # Specify the Hugging Face model to use
   export HF_MODEL='meta-llama/Llama-3.1-8B-Instruct'

   # Enable VLLM V1 API
   export VLLM_USE_V1=1

   # Set the model runner
   export MODEL_RUNNER=vllm-forge
   ```

3. **Run the Server**

### Testing VLLM Completions

Once the server is running, you can test text completion using curl. The VLLM endpoint supports streaming responses by default. Tokens will be returned as they are generated:


```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/v1/completions' \
  -H 'accept: application/json' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "prompt": "Write a short story about a robot",
    "max_tokens": 500,
    "temperature": 0.8
  }' \
  --no-buffer
```

**Note:** Replace `your-secret-key` with the value of your `API_KEY` environment variable.

## Audio Preprocessing Setup and Model Terms

When setting `allow_audio_preprocessing` for the first time and testing audio models, you must:

**Accept Terms for All Required Models:**
1. Main diarization model: https://hf.co/pyannote/speaker-diarization-3.0
2. Segmentation model: https://hf.co/pyannote/segmentation-3.0

- For Company/University, enter: `Tenstorrent Inc.`
- For Website, enter: `https://tenstorrent.com`

**Hugging Face Token Setup:**
- Create a Hugging Face token on the HF website with read permission.
- Export the token as an environment variable:

```bash
export HF_TOKEN=[copied token]
```

This is required for downloading and using the models during audio preprocessing.


## Testing instructions

If server is running in development mode (ENVIRONMENT=development), OpenAPI endpoint is available on /docs URL.

# Chat completions test call

Available when running an LLM via the VLLM TT plugin (see [VLLM with TT Plugin Setup](#vllm-with-tt-plugin-setup)). OpenAI-compatible endpoint. Set `"stream": true` to receive Server-Sent Events.

```bash
curl -X POST 'http://127.0.0.1:8000/v1/chat/completions' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Hello!"}
    ],
    "max_tokens": 256,
    "temperature": 0.7,
    "stream": false
  }'
```

# Text completions test call

OpenAI-compatible legacy text completion endpoint. Streaming is enabled with `"stream": true`.

```bash
curl -X POST 'http://127.0.0.1:8000/v1/completions' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "prompt": "Once upon a time",
    "max_tokens": 200,
    "temperature": 0.8,
    "stream": true
  }' \
  --no-buffer
```

# Embeddings test call

Available when `MODEL_RUNNER` is set to an embedding runner (e.g. `tt-bge-large-en-v1.5`, `tt-qwen3-embedding-8b`). OpenAI-compatible response shape.

```bash
curl -X POST 'http://127.0.0.1:8000/v1/embeddings' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "BAAI/bge-large-en-v1.5",
    "input": "Hello world"
  }'
```

# Tokenize / detokenize test call

The tokenizer endpoints load the HuggingFace tokenizer for the requested `model` (must be a value present in `SupportedModels`). They do not run on the device and do not require the model to be loaded as the active runner.

```bash
# Tokenize text
curl -X POST 'http://127.0.0.1:8000/v1/tokenize' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "prompt": "Hello world",
    "add_special_tokens": true,
    "return_token_strs": true
  }'

# Detokenize
curl -X POST 'http://127.0.0.1:8000/v1/detokenize' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "tokens": [128000, 9906, 1917]
  }'
```

# Image API

The image router exposes one of three endpoints depending on `MODEL_RUNNER`:

| `MODEL_RUNNER`             | Active endpoint                     |
|----------------------------|-------------------------------------|
| `tt-sdxl-image-to-image`   | `POST /v1/images/image-to-image`    |
| `tt-sdxl-edit`             | `POST /v1/images/edits`             |
| any other image runner     | `POST /v1/images/generations`       |

## Image generation test call

Sample for calling the endpoint for image generation via curl:
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/v1/images/generations' \
  -H 'accept: application/json' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'Content-Type: application/json' \
  -d '{
  "prompt": "Volcano on a beach",
  "negative_prompt": "low quality",
  "num_inference_steps": 20,
  "seed": 0,
  "guidance_scale": 7.0,
  "number_of_images": 1
}'
```

The response includes the list of base64-encoded images and total `generation_time` in seconds.

## Image-to-image test call

Available when `MODEL_RUNNER=tt-sdxl-image-to-image`.

```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/v1/images/image-to-image' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'Content-Type: application/json' \
  -d '{
  "prompt": "Make it look like a watercolor painting",
  "image": "[base64 encoded image]",
  "num_inference_steps": 20,
  "guidance_scale": 7.0,
  "strength": 0.7
}'
```

## Image edit test call

Available when `MODEL_RUNNER=tt-sdxl-edit`.

```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/v1/images/edits' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'Content-Type: application/json' \
  -d '{
  "prompt": "Replace the masked area with a sunset",
  "image": "[base64 encoded image]",
  "mask": "[base64 encoded mask]",
  "num_inference_steps": 20,
  "guidance_scale": 7.0
}'
```

**Note:** Replace `your-secret-key` with the value of your `API_KEY` environment variable.

# Audio transcription and translation test call

The audio transcription and translation API supports multiple audio formats and input methods with automatic format detection and conversion.

The active endpoint depends on the `AUDIO_TASK` environment variable:

| `AUDIO_TASK`     | Active endpoint                  |
|------------------|----------------------------------|
| `transcribe` (default) | `POST /v1/audio/transcriptions` |
| `translate`            | `POST /v1/audio/translations`   |

Both endpoints accept the same payload (base64 JSON or multipart file upload) and produce the same response shape.

- Base64 JSON Request: Send a JSON POST request to `/v1/audio/transcriptions` or `/v1/audio/translations`
Sample for calling the audio transcription/translations endpoint via curl:
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/v1/audio/transcriptions' \
  -H 'accept: application/json' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'Content-Type: application/json' \
  --data-binary @server/tests/test_data.json \
  --no-buffer
```

test_data.json file example:
```bash
{
    "stream": false,
    "file": "[base64 audio file]"
}
```

- File Upload (WAV/MP3): Send a multipart form data POST request to `/v1/audio/transcriptions` or `/v1/audio/translations`
```bash
# WAV file upload
curl -X POST "http://localhost:8000/v1/audio/transcriptions" \
  -H "Authorization: Bearer your-secret-key" \
  -F "file=@/path/to/audio.wav" \
  -F "stream=true" \
  -F "is_preprocessing_enabled=true" \
  -F "perform_diarization=false" \
  -F "temperatures=0.0,0.2,0.4,0.6,0.8,1.0" \
  -F "compression_ratio_threshold=2.4" \
  -F "logprob_threshold=-1.0" \
  -F "no_speech_threshold=0.6" \
  -F "return_timestamps=true" \
  -F "prompt=test" \
  --no-buffer
```

**Note:** Replace `your-secret-key` with the value of your `API_KEY` environment variable.

*Please note that test_data.json is within docker container or within tests folder*


# Text-to-Speech (TTS) test call

The Text-to-Speech API converts text to speech audio using the SpeechT5 model. The response is binary audio (WAV, MP3, OGG) or JSON with base64 audio and metadata.

**Endpoint:** `POST /v1/audio/speech`
**Content-Type:** `application/json`

## Request parameters

| Parameter           | Required | Description |
|--------------------|----------|-------------|
| `text`             | Yes      | Input text to convert to speech. |
| `response_format`  | No       | Output format: `wav` (default), `mp3`, `ogg`, `json`, or `verbose_json`. |

## Response formats

- **`wav`** (default) – Binary WAV (`Content-Type: audio/wav`). No ffmpeg required.
- **`mp3`** – Binary MP3 (`Content-Type: audio/mpeg`). Requires ffmpeg on the server.
- **`ogg`** – Binary OGG (`Content-Type: audio/ogg`). Requires ffmpeg on the server.
- **`json`** / **`verbose_json`** – JSON body with base64-encoded audio (`audio`), `duration`, `sample_rate`, `format`. No ffmpeg required.

If `response_format` is `mp3` or `ogg` but ffmpeg is not in PATH (or encoding fails), the server logs a warning and **falls back to WAV** (HTTP 200, `Content-Type: audio/wav`).

**Prerequisite for MP3/OGG:** Install ffmpeg so the server can encode to MP3/OGG. From tt-media-server: `sudo apt update && sudo apt install -y ffmpeg`. Same as in [For development running](#for-development-running) step 4.

## Content-Disposition and curl -J -O

The server sends `Content-Disposition: attachment; filename=speech.<format>` (e.g. `speech.wav`, `speech.mp3`, `speech.ogg`) so the suggested filename matches the actual format. Use **`curl -J -O`** to save with that filename and avoid extension mismatch (e.g. requesting ogg but saving as `output.mp3`).

## Examples

**Default (WAV):**

```bash
curl -X POST 'http://127.0.0.1:8000/v1/audio/speech' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'Content-Type: application/json' \
  -d '{"text": "Hello, this is a test of the text to speech system."}' \
  --output output.wav \
  --silent \
  --show-error
```

**MP3:**

```bash
curl -X POST 'http://127.0.0.1:8000/v1/audio/speech' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'Content-Type: application/json' \
  -d '{"text": "Hello, this is a test of the text to speech system.", "response_format": "mp3"}' \
  --output output.mp3 \
  --silent \
  --show-error
```

**OGG (or use -J -O to save as speech.ogg from Content-Disposition):**

```bash
curl -X POST 'http://127.0.0.1:8000/v1/audio/speech' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'Content-Type: application/json' \
  -d '{"text": "Hello, this is a test of the text to speech system.", "response_format": "ogg"}' \
  -J -O
```

**JSON response (base64 audio + metadata):**

```bash
curl -X POST 'http://127.0.0.1:8000/v1/audio/speech' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'Content-Type: application/json' \
  -d '{"text": "Hello, this is a test of the text to speech system.", "response_format": "verbose_json"}' \
  --silent
```

**Request body examples (Swagger/OpenAPI):**

```json
{"text": "Hello, this is a test of the text to speech system."}
```

```json
{"text": "Hello world", "response_format": "wav"}
```

```json
{"text": "Hello world", "response_format": "mp3"}
```

```json
{"text": "Hello world", "response_format": "ogg"}
```

```json
{"text": "Hello world", "response_format": "json"}
```

```json
{"text": "Hello world", "response_format": "verbose_json"}
```

# Image search test call

The image search API uses a CNN model to search for similar images. It supports multiple input methods.

- Base64 JSON Request: Send a JSON POST request to `/search-image`
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/search-image' \
  -H 'accept: application/json' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'Content-Type: application/json' \
  -d '{
  "prompt": "[base64 encoded image]",
  "response_format": "json",
  "top_k": 3,
  "min_confidence": 70.0
}'
```

- File Upload: Send a multipart form data POST request to `/v1/cnn/search-image`
```bash
curl -X POST "http://localhost:8000/v1/cnn/search-image" \
  -H "Authorization: Bearer your-secret-key" \
  -F "file=@/path/to/image.jpg" \
  -F "response_format=json" \
  -F "top_k=5" \
  -F "min_confidence=80.0"
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt` / `file` | string / file | required | Base64-encoded image (JSON) or image file (multipart) |
| `response_format` | string | `"json"` | Response format for results |
| `top_k` | integer | `3` | Number of top results to return |
| `min_confidence` | float | `70.0` | Minimum confidence threshold (0-100) |

**Note:** Replace `your-secret-key` with the value of your `API_KEY` environment variable.

# Video generation API

The video API supports both **async** (job-based) and **sync** modes, controlled via the `USE_ASYNC_VIDEO` environment variable:

- `USE_ASYNC_VIDEO=True` (default): the server creates a job and returns metadata with a `job_id`. Use the `GET /v1/videos/generations/{job_id}` and `/download` endpoints to track progress and retrieve the video.
- `USE_ASYNC_VIDEO=False`: the server processes synchronously and streams the MP4 back directly in the same request.

## Submit text-to-video generation job

```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/v1/videos/generations' \
  -H 'accept: application/json' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'Content-Type: application/json' \
  -d '{
  "prompt": "Volcano on a beach",
  "negative_prompt": "low quality",
  "num_inference_steps": 20
}'
```

**Response example (async mode, HTTP 202):**
```json
{
  "id": "video_id_1",
  "object": "video",
  "status": "queued",
  "created_at": 1702860000,
  "model": "Wan2.2-T2V-A14B-Diffusers"
}
```

Save the `id` field from the response (e.g., `video_id_1`) to use as `{video_id}` in subsequent requests.

In sync mode (`USE_ASYNC_VIDEO=False`) the response is the raw MP4 (`Content-Type: video/mp4`) with an `X-Generation-Time` header.

## Submit image-to-video generation job

Available with the Wan2.2 I2V runner. Requires at least one entry in `image_prompts`.

```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/v1/videos/generations/i2v' \
  -H 'accept: application/json' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'Content-Type: application/json' \
  -d '{
  "prompt": "Camera slowly zooms in",
  "negative_prompt": "low quality",
  "num_inference_steps": 20,
  "image_prompts": ["[base64 encoded image]"]
}'
```

## Get video job metadata

```bash
curl -X 'GET' \
  'http://127.0.0.1:8000/v1/videos/generations/{video_id}' \
  -H 'accept: application/json' \
  -H 'Authorization: Bearer your-secret-key'
```

## List all video jobs

```bash
curl -X 'GET' \
  'http://127.0.0.1:8000/v1/videos/jobs' \
  -H 'accept: application/json' \
  -H 'Authorization: Bearer your-secret-key'
```

## Download generated video

The `/v1/videos/generations/{video_id}/download` endpoint for downloading a video file

```bash
curl -X 'GET' \
  'http://127.0.0.1:8000/v1/videos/generations/{video_id}/download' \
  -H 'Authorization: Bearer your-secret-key' \
  -o output.mp4
```

## Cancel video job

Stops a queued or running job. The job record is kept (status moves to `cancelling`, then `cancelled`), so it still appears in `/v1/videos/jobs`.

```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/v1/videos/generations/{video_id}/cancel' \
  -H 'accept: application/json' \
  -H 'Authorization: Bearer your-secret-key'
```

## Delete video job and assets

Permanently removes a **finished** job (`completed`, `failed` or `cancelled`) together with its stored video file. A job that is still queued or running is refused with `409 Conflict`: cancel it first, then delete it once it has reached a terminal state. Unknown ids return `404`.

```bash
curl -X 'DELETE' \
  'http://127.0.0.1:8000/v1/videos/generations/{video_id}' \
  -H 'accept: application/json' \
  -H 'Authorization: Bearer your-secret-key'
```

Response:

```json
{"id": "{video_id}", "object": "video", "deleted": true}
```

**Note:** Replace `your-secret-key` with the value of your `API_KEY` environment variable.

# Fine-tuning API

All fine-tuning endpoints require the API key **and** an organization header (default name `X-TT-Organization`, configurable via `ORG_ID_HEADER`). The org id is used to scope jobs to a tenant.

## Get fine-tuning catalog

Lists available models, datasets, trainers, optimizers, and clusters that this server instance can fine-tune.

```bash
curl -X 'GET' \
  'http://127.0.0.1:8000/v1/fine_tuning/catalog' \
  -H 'Authorization: Bearer your-secret-key'
```

## Create fine-tuning job

```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/v1/fine_tuning/jobs' \
  -H 'accept: application/json' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'X-TT-Organization: my-org' \
  -H 'Content-Type: application/json' \
  -d '{
  "model": "meta-llama/Llama-3.1-8B-Instruct",
  "training_file": "file-abc123",
  "hyperparameters": {
    "n_epochs": 3,
    "batch_size": 4,
    "learning_rate_multiplier": 1.0
  }
}'
```

**Response example:**
```json
{
  "id": "ftjob-abc123",
  "object": "training",
  "status": "queued",
  "created_at": 1702860000,
  "model": "meta-llama/Llama-3.1-8B-Instruct"
}
```

Save the `id` field from the response (e.g., `ftjob-abc123`) to use as `{job_id}` in subsequent requests.

## List fine-tuning jobs

```bash
curl -X 'GET' \
  'http://127.0.0.1:8000/v1/fine_tuning/jobs' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'X-TT-Organization: my-org'
```

## Get fine-tuning job details

```bash
curl -X 'GET' \
  'http://127.0.0.1:8000/v1/fine_tuning/jobs/{job_id}' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'X-TT-Organization: my-org'
```

## Get training metrics

```bash
curl -X 'GET' \
  'http://127.0.0.1:8000/v1/fine_tuning/jobs/{job_id}/metrics' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'X-TT-Organization: my-org'
```

## Get fine-tuning job logs

```bash
curl -X 'GET' \
  'http://127.0.0.1:8000/v1/fine_tuning/jobs/{job_id}/logs' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'X-TT-Organization: my-org'
```

## Cancel fine-tuning job

```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/v1/fine_tuning/jobs/{job_id}/cancel' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'X-TT-Organization: my-org'
```

## List fine-tuning job checkpoints

```bash
curl -X 'GET' \
  'http://127.0.0.1:8000/v1/fine_tuning/jobs/{job_id}/checkpoints' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'X-TT-Organization: my-org'
```

## Download checkpoint adapter weights

Returns a zip archive of the adapter weights for the requested checkpoint.

```bash
curl -X 'GET' \
  'http://127.0.0.1:8000/v1/fine_tuning/jobs/{job_id}/checkpoints/{checkpoint_id}' \
  -H 'Authorization: Bearer your-secret-key' \
  -H 'X-TT-Organization: my-org' \
  -o adapter_{checkpoint_id}.zip
```

**Note:** Replace `your-secret-key` with the value of your `API_KEY` environment variable, and `my-org` with the value clients should send for `X-TT-Organization` (or the header name configured via `ORG_ID_HEADER`).

## Unit Testing Setup in VS Code

To set up and run unit tests in VS Code with pytest support, follow these steps:

### 1. Install Required Extension

Install the **Python Extension Pack** from VS Code extensions marketplace. This provides complete Python development support including testing capabilities.

### 2. Create VS Code Settings File

Create a `.vscode/settings.json` file in your workspace root with the following configuration:

```json
{
    "python.testing.pytestEnabled": true,
    "python.testing.unittestEnabled": false,
    "python.testing.pytestArgs": [
        "--rootdir=.",
        "resolver/",
        "tests/",
        "."
    ],
    "python.testing.cwd": "${workspaceFolder}",
    "python.defaultInterpreterPath": "/opt/venv/bin/python",
    "python.testing.autoTestDiscoverOnSaveEnabled": true,
    "python.languageServer": "Pylance",
    "python-envs.pythonProjects": [],
    "python.envFile": "${workspaceFolder}/.env.test"
}
```

**Note:** Update `python.defaultInterpreterPath` to match your tt-metal Python environment location.

### 3. Create Test Environment File

Create a `.env.test` file in the project root with the following configuration:

```bash
PYTHONPATH=[path to tt-metal]:[path to tt-media-server]
TT_METAL_PATH=[path to tt-metal]
```

**Note:** Update the paths to match your local environment setup.

### 4. Configure Python Interpreter

1. Press `Ctrl+Shift+P` (or `Cmd+Shift+P` on Mac)
2. Search for "Python: Select Interpreter"
3. Choose the Python interpreter from your tt-metal environment

### 5. Running and Debugging Tests

Once configured, you should be able to run and debug (all or some specific) tests directly from VS Code. In order to do that you can open the Testing sidebar or open a test file in the editor.

# Configuration

The TT Inference Server can be configured using environment variables or by modifying the settings file. All parameter names should be **UPPERCASED** when used as environment variables.

## General Configuration

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `LOG_LEVEL` | `"INFO"` | Sets the logging level for the application. Valid values: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `ENVIRONMENT` | `"production"` | Specifies the runtime environment. Set to `"development"` to enable the `/docs`, `/redoc` and `/openapi.json` endpoints |
| `LOG_FILE` | `None` | Optional path to log file. If not set, logs are output to console only |

## Device Configuration

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `DEVICE_IDS` | `"(0),(1),(2),(3),(4),(5),(6),(7),(8),(9),(10),(11),(12),(13),(14),(15),(16),(17),(18),(19),(20),(21),(22),(23),(24),(25),(26),(27),(28),(29),(30),(31)"` | Comma-separated list of device IDs available for inference. Defines which TT devices can be used |
| `IS_GALAXY` | `True` | Boolean flag indicating if running on Galaxy hardware. Used for graph device split and class initialization |
| `DEVICE_MESH_SHAPE` | `(1, 1)` | Tuple defining the device mesh topology. Format: `(rows, columns)` for multi-device setups |
| `RESET_DEVICE_COMMAND` | `"tt-smi -r"` | Command used to reset TT devices when needed |
| `RESET_DEVICE_SLEEP_TIME` | `5.0` | Time in seconds to wait after device reset before attempting reconnection |
| `ALLOW_DEEP_RESET` | `False` | Boolean flag that gates the **internal worker-health auto-recovery** path. When `True`, the scheduler may trigger `deep_restart_workers()` after a worker has exceeded `MAX_WORKER_RESTART_COUNT`. Note: this flag does **not** gate the externally-triggered `/tt-deep-reset` endpoint, which is always available |
| `USE_GREEDY_BASED_ALLOCATION` | `True` | Boolean flag to enable greedy-based device allocation strategy. When enabled with single device mesh shape (1,1), automatically allocates all available devices from the system |

## Model Configuration

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `MODEL_RUNNER` | [`ModelRunners.TT_SDXL_TRACE.value`](config/constants.py ) | Specifies which model runner implementation to use for inference |
| `MODEL_SERVICE` | `None` | Specifies which model service implementation to use for inference. If not set, the default service for the selected model runner will be used |
| `MODEL_WEIGHTS_PATH` | `""` | Path to the main model weights. Used if `HF_HOME` is not set. |
| `PREPROCESSING_MODEL_WEIGHTS_PATH` | `""` | Path to preprocessing model weights (e.g., for audio preprocessing). Used if `HF_HOME` is not set. |
| `TRAINING_MODEL` | `None` | The model the training server trains (`MODEL_SERVICE=training`): a model name of the server, or a HuggingFace model ID / local path that a ttml.jobs preset covers on the device |
| `TRAINING_PRESETS` | `None` | The ttml.jobs presets the training runner trains with, comma-separated, at most one per method (`lora`, `full`); unset, the one preset per method that covers `TRAINING_MODEL` on the device |
| `TRAINING_FULL_KEEP_CHECKPOINTS` | `2` | How many of a full fine-tune's checkpoints a job keeps (0 keeps every one) |
| `CHAT_TEMPLATE_KWARGS` | `{}` | Extra kwargs passed to `tokenizer.apply_chat_template` for chat completions (e.g. Qwen3 thinking mode flags) |
| `SDXL_IMAGE_RESOLUTION` | `(1024, 1024)` | Output resolution for SDXL text-to-image. Must be one of the values in `SDXL_VALID_IMAGE_RESOLUTIONS` |
| `TRACE_REGION_SIZE` | `34541598` | Memory size allocated for model tracing operations (in bytes) |
| `DOWNLOAD_WEIGHTS_FROM_SERVICE` | `True` | Boolean flag to enable downloading weights when initializing service. When enabled, ensures that weights are downloaded once per instance of the server |


## Queue and Batch Configuration

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `MAX_QUEUE_SIZE` | `5000` | Maximum number of requests that can be queued for processing |
| `MAX_BATCH_SIZE` | `1` | Maximum batch size for inference requests. Currently limited to 1 for stability |
| `MAX_BATCH_DELAY_TIME_MS` | `None` | Maximum wait time in milliseconds after the first request before a batch is executed, allowing more requests to accumulate without adding significant latency |
| `USE_DYNAMIC_BATCHER` | `False` | Boolean flag to enable dynamic batching for improved throughput. When enabled, the server attempts to batch multiple requests together for more efficient processing |
| `USE_QUEUE_PER_WORKER` | `False` | Boolean flag to enable per-worker result queues. When enabled, each worker has its own dedicated result queue instead of a shared queue, which can improve performance in high-concurrency scenarios by reducing queue contention |
| `QUEUE_FOR_MULTIPROCESSING` | `TTQueue` | Selects the queue implementation for inter-process communication. Options: `TTQueue` (default, Python's multiprocessing.Queue), `FasterFifo` (high-performance, uses faster-fifo library). |

### Dynamic Batching

The `USE_DYNAMIC_BATCHER` setting controls whether the server uses dynamic batching to improve throughput:

- **When `False` (default)**: While one request is in process, new requests are not added
- **When `True`**: The server attempts to add multiple requests during the inference

**Usage:**
```bash
# Enable dynamic batching for higher throughput scenarios
export USE_DYNAMIC_BATCHER=true
export MAX_BATCH_SIZE=4
export MAX_BATCH_DELAY_TIME_MS=50
```

**Note:** Dynamic batching is currently experimental and may not be supported by all model runners. Check your specific model runner documentation for batching support.

## Worker Management

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `NEW_DEVICE_DELAY_SECONDS` | `0` | Delay in seconds before initializing a new device worker, 0 by default |
| `NEW_RUNNER_DELAY_SECONDS` | `2` | Delay in seconds before initializing a new CPU worker |
| `MOCK_DEVICES_COUNT` | `5` | Number of mock devices to create when running in mock/test mode |
| `MAX_WORKER_RESTART_COUNT` | `5` | Maximum number of times a worker can be restarted before being marked as failed |
| `WORKER_CHECK_SLEEP_TIMEOUT` | `30.0` | Time in seconds between worker health checks |
| `DEFAULT_THROTTLE_LEVEL` | `"5"` | Controls the maximum number of concurrent tasks or requests a worker can handle before throttling is applied |

## Timeout Configuration

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `REQUEST_PROCESSING_TIMEOUT_SECONDS` | `1000` | Default timeout for processing requests in seconds |
| `WEIGHTS_DISTRIBUTION_TIMEOUT_SECONDS` | `1200` | Maximum time in seconds to wait for weights to be distributed to all workers before failing startup |
| `STARTUP_TIMEOUT_SECONDS` | `0` | Seconds after the workers were started before `/health` reports a failed startup when no worker is ready; `0` means no limit |

## Job Management Settings

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `MAX_JOBS` | `10000` | Maximum number of jobs allowed in the job manager. |
| `JOB_CLEANUP_INTERVAL_SECONDS` | `300` | Interval in seconds between automatic job cleanup checks. The background cleanup task runs at this frequency to remove old jobs and cancel stuck jobs |
| `JOB_RETENTION_SECONDS` | `86400` | Duration in seconds to keep completed or failed jobs before automatic removal. Jobs older than this threshold are cleaned up to free memory. Default is 1 day |
| `JOB_MAX_STUCK_TIME_SECONDS` | `10800` | Maximum time in seconds a job can remain in "in_progress" status before being automatically cancelled as stuck. Helps prevent zombie jobs from consuming resources. Default is 3 hours |
| `ENABLE_JOB_PERSISTENCE` | `False` | Boolean flag to enable persistent job storage to database. When enabled, jobs are saved to disk and can survive server restarts |
| `JOB_DATABASE_PATH` | `./jobs.db` | The file system path where the job database is stored. This setting is only applicable when job persistence is enabled |

## Output Store Settings

The generations API can publish each output to an S3-compatible bucket. Uploads happen before a job is `completed`. Each output's `url` is then a presigned GET URL, signed again on every read of the job. An output whose upload fails, after `S3_MAX_ATTEMPTS` tries, keeps the relative `url` of the content route, so the job still completes; the failure is logged and counted in `tt_media_server_output_upload_seconds` with `outcome="failure"`. The local copy stays, so `/v1/jobs/{job_id}/content/{index}` keeps working. Credentials come from the standard AWS chain (`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, a profile, or an instance role); the key needs `PutObject` and `GetObject` on the prefix. The server never deletes objects: give the bucket a lifecycle rule of at least `JOB_RETENTION_SECONDS`.

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `OUTPUT_STORE` | `local` | `local`: the job's directory only. `s3`: also upload to `S3_BUCKET` |
| `S3_BUCKET` | `""` | Bucket for outputs. Required with `OUTPUT_STORE=s3` |
| `S3_PREFIX` | `outputs` | Objects are written to `{S3_PREFIX}/{job_id}/{file}` |
| `S3_ENDPOINT_URL` | unset | For a store other than AWS, e.g. MinIO or RustFS |
| `S3_REGION` | `AWS_REGION`, `AWS_DEFAULT_REGION`, else `us-east-1` | Region of the bucket. Requests and presigned URLs are signed for it, so a wrong region fails every upload |
| `S3_ADDRESSING_STYLE` | `auto` | `auto` puts the bucket in the host name on AWS and in the path when `S3_ENDPOINT_URL` is set. `virtual` for a store of your own that has per-bucket DNS names; `path` to force the path on AWS |
| `S3_URL_EXPIRY_SECONDS` | `3600` | Lifetime of a presigned URL, at most 7 days. Behind a service that stores the URL, set it to `JOB_RETENTION_SECONDS` |
| `S3_MAX_ATTEMPTS` | `3` | Tries per S3 call, the first included |

## VLLM Settings

These settings configure VLLM-based model runners and are grouped under `settings.vllm` in the configuration.

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `VLLM__MODEL` | `meta-llama/Llama-3.2-3B-Instruct` | Hugging Face model identifier for VLLM inference. |
| `VLLM__MIN_CONTEXT_LENGTH` | `32` | Sets the minimum number of tokens that can be processed per sequence. Must be a power of two. Must be less than max_model_length. Min value is 32. |
| `VLLM__MAX_MODEL_LENGTH` | `2048` | Sets the maximum number of tokens that can be processed per sequence, including both input and output tokens. Determines the model's context window size. |
| `VLLM__MAX_NUM_BATCHED_TOKENS` | `max_model_length * max_num_seqs` | Sets the maximum total number of tokens processed in a single iteration across all active sequences. Higher values improve throughput but increase memory usage and latency. |
| `VLLM__MAX_NUM_SEQS` | `1` | Defines the maximum number of sequences that can be batched and processed simultaneously in one iteration. Note: tt-xla currently only supports max_num_seqs=1. |
| `VLLM__GPU_MEMORY_UTILIZATION` | `0.1` | Fraction of GPU memory to use for model weights and KV cache. |
| `MAX_MODEL_LENGTH` | `4096` | Top-level alias used when constructing `VLLMSettings`; if set, takes effect even before nested `VLLM__*` parsing (used as the default for `vllm.max_model_length`) |
| `MAX_NUM_SEQS` | `1` | Top-level alias used when constructing `VLLMSettings`; if set, takes effect even before nested `VLLM__*` parsing (used as the default for `vllm.max_num_seqs`) |
| `GPU_MEMORY_UTILIZATION` | `0.1` | Top-level alias used when constructing `VLLMSettings`; if set, takes effect even before nested `VLLM__*` parsing (used as the default for `vllm.gpu_memory_utilization`) |

## Audio Processing Settings

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `ALLOW_AUDIO_PREPROCESSING` | `True` | Boolean flag to allow audio preprocessing capabilities |
| `AUDIO_CHUNK_DURATION_SECONDS` | Auto-calculated | Duration in seconds for audio chunks during processing. If not set, automatically calculated based on worker count: 3s for 8+ workers, 15s for 4-7 workers, 30s for 1-3 workers. Can be overridden by setting this environment variable |
| `MAX_AUDIO_DURATION_SECONDS` | `60.0` | Maximum allowed audio duration (in seconds) |
| `MAX_AUDIO_DURATION_WITH_PREPROCESSING_SECONDS` | `300.0` | Maximum allowed audio duration (in seconds) when audio preprocessing (e.g., speaker diarization) is enabled |
| `MAX_AUDIO_SIZE_BYTES` | `52428800` | Maximum allowed audio file size (50 MB in bytes) |
| `DEFAULT_SAMPLE_RATE` | `16000` | Default audio sample rate for processing (16 kHz) |
| `AUDIO_TASK` | `"transcribe"` | Specifies the audio processing task: transcription (speech-to-text in original language) or translation (speech-to-English or other supported language) |
| `AUDIO_LANGUAGE` | `"English"` | Specifies the language for audio processing (transcription or translation). Supported languages depend on the selected Whisper model. |

## Video Generation Settings

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `USE_ASYNC_VIDEO` | `True` | When `True`, video generation creates a job and returns metadata; when `False`, the request blocks and the MP4 is streamed back directly |
| `VIDEO_ASYNC_ENCODE` | `False` | When `True`, the device worker encodes MP4s on a background thread so the device starts the next request while ffmpeg runs. Runners that export inside `run()` (Wan Prodia) hand back raw frames instead. Applies to video-service runners only: generation deployments (Wan2.2 I2V A14B, LTX-2.3, MiniMax-H3) encode in the runner and ignore it |
| `TT_VIDEO_EXPORT_CRF` | `"23"` | x264 CRF used when exporting MP4 (lower = higher quality) |
| `TT_VIDEO_EXPORT_PRESET` | `"ultrafast"` | x264 preset used when exporting MP4 (e.g. `ultrafast`, `fast`, `medium`) |
| `MINIMAX_H3_LORA_PATH` | _unset_ | MiniMax-H3 LightX2V, HyperFlow and FastH3 runners: the adapter's `.safetensors` file. Required by those runners |
| `MINIMAX_H3_PDD_EXPORT` | _unset_ | MiniMax-H3 FastH3-Omni runner: the PDD export directory (with `transformer_ref/`). The export fixes the shifts and the step count. Required by that runner |

## Image Generation Settings

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `FLUX3_PROMPT_UPSAMPLER_FROZEN` | `false` | FLUX.3 Image klein: `true` when prompts are upsampled before they reach the server; the pipeline is built without its upsampler and also serves `4K`. With the default (upsampler in the deployment), a `4K` request is refused with 422. `1`/`true` or `0`/`false` |
| `FLUX3_WARMUP_REFERENCE_SHAPES` | _unset_ | FLUX.3 Image klein: extra reference image shapes to warm up, `WxH` separated by commas (e.g. `4032x3024,3024x4032`). A reference of an unwarmed shape compiles the VAE encoder the first time it is seen. |

## Operational TT Settings

These environment variables are typically set automatically by the worker bootstrap (`utils/runner_utils.py`) but can be overridden when needed:

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `TT_METAL_HOME` | _required_ | Path to the tt-metal install. Used by `run_uvicorn.sh` to activate the Python env and by workers to locate cache and mesh descriptors |
| `SERVICE_PORT` | `8000` | Port used by `run_uvicorn.sh` when launching uvicorn |
| `TT_DIT_CACHE_DIR` | `/tmp/TT_DIT_CACHE` | Cache directory used by DiT model runners (set automatically by the runner) |
| `TT_SMI_TIMEOUT` | `30` | Timeout in seconds for `tt-smi` calls performed by `DeviceManager` |
| `TT_SYSTEM_HEALTH_TIMEOUT` | `60` | Timeout in seconds for `Cluster.ReportSystemHealth` based device discovery |
| `TT_VISIBLE_DEVICES` | _set per worker_ | Set internally by the worker bootstrap to expose a single device id to a worker process |
| `TT_MM_THROTTLE_PERF` | _runner-dependent_ | Set internally based on `DEFAULT_THROTTLE_LEVEL`; some DiT runners disable throttling automatically |
| `TT_MESH_GRAPH_DESC_PATH` | _runner-dependent_ | Set internally to point at the correct mesh graph descriptor for the current `device_mesh_shape` |

### Telemetry Settings

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `ENABLE_TELEMETRY` | `True` | Boolean flag to enable or disable telemetry collection. When disabled, no metrics are recorded and background telemetry processes are not started |
| `PROMETHEUS_ENDPOINT` | `"/metrics"` | HTTP endpoint path where Prometheus metrics are exposed for scraping by monitoring systems |

## Authentication Settings

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `API_KEY` | `"your-secret-key"` | Secret key used for API authentication. All requests must include `Authorization: Bearer <API_KEY>` header |
| `ORG_ID_HEADER` | `"X-TT-Organization"` | Name of the HTTP header that fine-tuning endpoints read to scope jobs to a tenant. Requests to `/v1/fine_tuning/*` must include this header |

## Prompt Enhancer (Ideogram 4)

Off by default: an Ideogram 4 deployment serves `structured_prompt` only, and a request with a plain `prompt` is a 422. With `IDEOGRAM_PROMPT_ENHANCER=ideogram-api`, a plain `prompt` is expanded into a structured caption by Ideogram's hosted magic-prompt API while the job is queued, before it reaches the device. A request with `structured_prompt` skips it. If the enhancer fails, the job fails with `prompt_enhancement_error`.

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `IDEOGRAM_PROMPT_ENHANCER` | `"none"` | `none` to serve `structured_prompt` only (a `prompt` request is then a 422), or `ideogram-api` to expand a `prompt` with Ideogram's hosted API |
| `IDEOGRAM_API_KEY` | _required with `ideogram-api`_ | Ideogram API key. An Ideogram 4 deployment with the enhancer on and no key fails at startup. Never logged |
| `IDEOGRAM_MAGIC_PROMPT_URL` | `"https://api.ideogram.ai/v1/ideogram-v4/magic-prompt"` | The magic-prompt endpoint |
| `PROMPT_ENHANCER_TIMEOUT_SECONDS` | `30.0` | Timeout of one call |
| `PROMPT_ENHANCER_MAX_IN_FLIGHT` | `8` | Calls in flight per server process; keep it under the key's in-flight limit |
| `PROMPT_ENHANCER_MAX_RETRIES` | `2` | Retries of a timeout, 429 or 5xx, after `Retry-After` (at most 30 s) or 1 s |

## Hugging Face Configuration

| Environment Variable | Default Value | Description |
|---------------------|---------------|-------------|
| `HF_TOKEN` | `None` | Hugging Face token with read permission for accessing private models and datasets |
| `HF_HOME` | `None` | Directory path for Hugging Face cache and model storage |

## Special Environment Variable Overrides

The server supports special environment variable combinations that can override multiple settings at once:

| Environment Variable | Description |
|---------------------|-------------|
| `MODEL` | Specifies the model to run. Combined with `DEVICE`, overrides configuration based on predefined ModelConfigs |
| `DEVICE` | Specifies the target device type for model execution. Combined with `MODEL`, overrides configuration based on predefined ModelConfigs |

When both `MODEL` and `DEVICE` are set, the server will look up the corresponding configuration in [`ModelConfigs`](config/constants.py ) and apply all associated settings automatically.

## Telemetry

The TT Media Server provides comprehensive Prometheus metrics for monitoring performance and operational health. Telemetry can be enabled/disabled via the `ENABLE_TELEMETRY` environment variable.

### Observability stack

Metrics emission lives with each server; collection and visualization
live in a shared, top-level [`monitoring/`](./monitoring) directory:

- [`telemetry/`](./telemetry) — Python instrumentation that exposes `/metrics`.
- [`cpp_server/`](./cpp_server) — C++ instrumentation that exposes `/metrics`.
- [`monitoring/`](./monitoring) — Prometheus + Grafana + process-exporter
  Docker Compose stack that scrapes whichever server is running. Picks
  the dashboard via `SERVER_SERVICE` (`cpp` | `python`).

Quick start: see [`monitoring/README.md`](./monitoring/README.md).

### Available Metrics

#### Request Processing Metrics

| Metric Name | Type | Description | Labels |
|-------------|------|-------------|---------|
| `tt_media_server_requests_base_counter` | Counter | Total base service requests | `model_type` |
| `tt_media_server_requests_base_duration_seconds` | Histogram | Base service request duration | `model_type` |
| `tt_media_server_requests_base_total` | Counter | Total base service method calls | `model_type` |
| `tt_media_server_requests_base_duration_seconds_total` | Histogram | Total base service method duration | `model_type` |

#### Processing Pipeline Metrics

| Metric Name | Type | Description | Labels |
|-------------|------|-------------|---------|
| `tt_media_server_pre_processing_duration_seconds` | Histogram | Pre-processing stage duration | `model_type`, `preprocessing_enabled` |
| `tt_media_server_post_processing_duration_seconds` | Histogram | Post-processing stage duration | `model_type`, `post_processing_enabled` |

#### Model & Device Metrics

| Metric Name | Type | Description | Labels |
|-------------|------|-------------|---------|
| `tt_media_server_model_inference_duration_seconds` | Histogram | Model inference execution time | `model_type`, `device_id` |
| `tt_media_server_model_inference_total` | Counter | Total model inference operations | `model_type`, `device_id`, `status` |
| `tt_media_server_device_warmup_duration_seconds` | Histogram | Device warmup time | `model_type`, `device_id` |
| `tt_media_server_device_warmup_total` | Counter | Total device warmup operations | `model_type`, `device_id`, `status` |

### Labels Description

Labels are part of the metrics. Example:
tt_media_server_device_warmup_duration_seconds_sum{device_id="2",model_type="tt-sdxl-trace"} 505.4703781604767

- **`model_type`**: The type of model being used (e.g., `SDXL`, `TT_SDXL_IMAGE_TO_IMAGE`)
- **`device_id`**: Logical index of the Tenstorrent device for that worker (devices are ordered by PCI bus address; on Galaxy this stays the same across reset). Not the same as the number in `/dev/tenstorrent/N`.
- **`status`**: Operation status (`success` or `failure`)
- **`preprocessing_enabled`**: Whether preprocessing is enabled (`true` or `false`)
- **`post_processing_enabled`**: Whether post-processing is enabled (`true` or `false`)

### Accessing Metrics

Metrics are available at the configured endpoint (default: `http://localhost:8000/metrics`) in Prometheus format.

## Device Mesh Configuration

The server supports special environment variables for configuring device mesh shapes for specific model configurations:

| Environment Variable | Device Mesh Shape | Description |
|---------------------|-------------------|-------------|
| `SD_3_5_FAST` | `None` | Configures device mesh for SD-3.5 in fast configuration (4x8 mesh = 32 devices total) when set to `"true"` (case-insensitive) |
| `SD_3_5_BASE` | `None` | Configures device mesh for SD-3.5 in base configuration (2x4 mesh = 8 devices total) when set to `"true"` (case-insensitive) |
| `TP2` | `None` | Enables tensor parallelism across 2 devices (2x1 mesh) when set to `"true"` (case-insensitive). **Compatible with SDXL models only** |

### Usage Examples

#### Running SDXL with Tensor Parallelism (TP2)
```bash
# Enable TP2 for SDXL (requires 2 devices)
export TP2=true
export MODEL_RUNNER=tt-sdxl-trace
source run_uvicorn.sh
```

**Note:** TP2 configuration is currently supported only for SDXL models and requires exactly 2 TT devices.

#### Running Stable Diffusion 3.5 Base Configuration
```bash
# SD-3.5 base setup (2x4 mesh = 8 devices)
export SD_3_5_BASE=true
export MODEL=stable-diffusion-3.5-large
export DEVICE=galaxy
source run_uvicorn.sh
```

#### Running Stable Diffusion 3.5 Fast Configuration
```bash
# SD-3.5 fast setup (4x8 mesh = 32 devices)
export SD_3_5_FAST=true
export MODEL=stable-diffusion-3.5-large
export DEVICE=galaxy
source run_uvicorn.sh
```

**Important Notes:**
- These environment variables override the default `DEVICE_MESH_SHAPE` setting
- SD-3.5 configurations require Galaxy hardware with sufficient devices or T3K

## Configuration File

The server also supports configuration via a `.env` file in the project root. Environment variables take precedence over `.env` file settings.

## Configuration Examples

### Basic Configuration
```bash
# Set log level to debug
export LOG_LEVEL=DEBUG

# Configure for specific devices only
# Brackets represent chip pairs that will be grouped together
export DEVICE_IDS="(0,1),(2,3)"
```

### High-Throughput Configuration
```bash
# Increase queue size for high-throughput scenarios
export MAX_QUEUE_SIZE=128

# Set custom timeout for long-running inferences
export REQUEST_PROCESSING_TIMEOUT_SECONDS=300
```

### Production Configuration
```bash
# Configure for production environment
export ENVIRONMENT=production
export LOG_FILE="/var/log/tt-inference-server.log"
export LOG_LEVEL=WARNING
```

### Model and Device Override
```bash
# Use predefined model/device configuration
export MODEL="stable-diffusion-xl-base-1.0"
export DEVICE="n300"
```

### Audio Processing Configuration
```bash
# Configure for longer audio files
export MAX_AUDIO_DURATION_SECONDS=300.0
export MAX_AUDIO_SIZE_BYTES=104857600  # 100 MB
export DEFAULT_SAMPLE_RATE=22050
export ALLOW_AUDIO_PREPROCESSING=true
```

### Authentication Configuration
```bash
# Set custom API key for authentication
export API_KEY="my-secure-secret-key-123"

# For production, use a strong random key
export API_KEY="$(openssl rand -base64 32)"
```

When `API_KEY` is set, all API requests must include the authorization header:
```bash
# Example with custom API key
curl -H "Authorization: Bearer my-secure-secret-key-123" \
     ...
```

### Development Configuration
```bash
# Use mock devices for development
export MOCK_DEVICES_COUNT=2
export DEVICE_IDS="(0),(1)"
export ENVIRONMENT=development
```


# Steps for Onboarding a Model to the Inference Server

If you're integrating a new model into the inference server, here’s a suggested workflow to help guide the process:

1. **Implement a Model Runner** Create a model runner by inheriting the *base_runner* class and implementing its abstract methods. You can find the relevant codebase here: [tt-inference-server/tt-media-server/tt_model_runners at dev · tenstorrent/tt-inference-server ](https://github.com/tenstorrent/tt-inference-server/tree/dev/tt-media-server/tt_model_runners)
(most likely a model runner is a *demo.py* file from a model in tt-metal broken down in methods of a class)
2. **Update Dependencies** If your runner relies on any additional libraries, please make sure to add them to the requirements.txt:  [tt-inference-server/tt-media-server/requirements.txt at dev · tenstorrent/tt-inference-server ](https://github.com/tenstorrent/tt-inference-server/blob/dev/tt-media-server/requirements.txt)
3. **Modify *runner_fabric.py*** Update *runner_fabric.py* to instantiate your runner based on the configuration: [tt-inference-server/tt-media-server/tt_model_runners/runner_fabric.py at dev · tenstorrent/tt-inference-server ](https://github.com/tenstorrent/tt-inference-server/blob/dev/tt-media-server/tt_model_runners/runner_fabric.py)
4. **Add a Dummy Config** Add a basic config entry to help instantiate your runner: [tt-inference-server/tt-media-server/config/settings.py at dev · tenstorrent/tt-inference-server ](https://github.com/tenstorrent/tt-inference-server/blob/dev/tt-media-server/config/settings.py)
Alternatively, you can use an environment variable:
```export MODEL_RUNNER=<your-model-runner-name>```
5. **Write a Unit Test** Please include a unit test in the *tests/* folder to verify your runner works as expected. This step is crucial—without it, it’s difficult to pinpoint issues if something breaks later
6. **Open an Issue for CI Coverage** Kindly submit a GitHub issue for Igor Djuric to review your PR and to help cover end to end running, CI integration, or any missing service steps: [https://github.com/tenstorrent/tt-inference-server/issuesConnect your Github account ](https://github.com/tenstorrent/tt-inference-server/issues)
7. **Share Benchmarks (if available)** If you’ve run any benchmarks or evaluation tests, please share them. They’re very helpful for understanding performance and validating correctness.

# Docker build and run

Docker build sample:

```bash
docker build -t sdxl-inf-server --platform=linux/amd64 -f tt-media-server/Dockerfile .
```

Docker image link:

https://github.com/tenstorrent/tt-inference-server/pkgs/container/tt-inference-server%2Ftt-server-dev-ubuntu-22.04-amd64

Docker run sample:

```bash
docker run \
  -e MODEL_RUNNER=forge \
  --rm -it \
  -p 8000:8000 \
  --user root \
  --entrypoint "/bin/bash" \
  --device /dev/tenstorrent/0 \
  --mount type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G \
  ghcr.io/tenstorrent/tt-inference-server/tt-server-dev-ubuntu-22.04-amd64
```

**Suggestion:** Always take the latest docker image

## Galaxy running settings

Running SDXL on Galaxy:

```bash
sudo docker run -d -it \
  -e MODEL_RUNNER=tt-sdxl-trace \
  -e DEVICE_IDS="(0),(1),(2),(3),(4),(5),(6),(7),(8),(9),(10),(11),(12),(13),(14),(15),(16),(17),(18),(19),(20),(21),(22),(23)" \
  --cap-add=sys_nice \
  --security-opt seccomp=unconfined \
  --mount type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G \
  --device /dev/tenstorrent \
  -p 8000:8000 \
  --user root \
  --device /dev/ipmi0 \
  ghcr.io/tenstorrent/tt-inference-server/tt-server-dev-ubuntu-22.04-amd64
```

**Note:** Sample above will run 24 devices with numbers 0 to 23. Please note it'd be a good practice to mount only the devices you are planning to use to avoid collisions.

Running Whisper on Galaxy:

```bash
sudo docker run -d -it \
  -e MODEL_RUNNER=tt-whisper \
  -e DEVICE_IDS="(24),(25),(26)" \
  --cap-add=sys_nice \
  --security-opt seccomp=unconfined \
  --mount type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G \
  --device /dev/tenstorrent \
  -p 8000:8000 \
  --user root \
  --device /dev/ipmi0 \
  ghcr.io/tenstorrent/tt-inference-server/tt-server-dev-ubuntu-22.04-amd64
```

**Note:** Sample above will run Whisper model on devices 24 to 26 - 3 devices.

## Image with prebuilt kernels and weights

CI can bake the tt-metal kernel cache of a server start into the server image, publish the converted weights to a private Hugging Face repo and write a release file that names both. The baked image is pushed under the same tag and replaces the image the run started from, so a deployment pins the digest from the release file. In the lane that does all of this in one job, around its tests, the image is pushed even when the tests of the run fail; the release file records their result in `tests_outcome` (`success` or `failure`), and the converted weights are published only when the tests pass. `build`, below, runs no tests and has other rules. Only content that is not published yet is uploaded: when the repo already holds the same converted weights, under any tag, nothing is sent and the release file names that version. The option exists for the models whose spec in `workflows/model_specs/` has `prebuilt_artifacts` metadata: it names the variables of the model that change the compiled kernels and the files of the original checkpoint that a start with converted weights still reads. `python3 scripts/prebuilt_artifacts.py model-info --model <model> --device <device> --out <file>` (with `--dev-mode` for the dev catalog) fails for a model without it and else writes what CI takes from the spec: the variant name, the name of the weights repo and the container folders of the converted weights and the original checkpoint. A server started from the image and the weights loads the kernels and the weights instead of compiling and converting them:

- Deploy the image by the digest in the release file (`image.digest`).
- Leave `TT_METAL_CACHE` as baked and mount nothing over it: tt-metal reuses a kernel cache only at the path it was written at. Keep it writable; tt-metal writes into it on every start.
- Do not override the variables listed under `kernel_cache.env` in the release file. Another value makes tt-metal compile again.
- Fetch the weights inside a container of the image, with `HF_TOKEN` set. The release file gives the repo, the variant and the tag and commit under `tt_weights`:

  ```bash
  source "${PYTHON_ENV_DIR}/bin/activate" && python /home/container_app_user/tt_weights_download.py \
    --repo <org>/<name> --revision <tag or commit from the release file> --variant <variant> \
    --dest-cache <TT_DIT_CACHE_DIR> --dest-original <checkpoint folder>
  ```

  `<checkpoint folder>` is the folder the server reads the original checkpoint from. This fetches the converted weights and the part of the original checkpoint the server still reads; the script prints the size of the converted weights first, which can exceed 100 GB. Extra files such as a LoRA land where `hf_extra_files` of the spec puts them, `<checkpoint folder>/<local_subdir>/<filename>`; a server variable that names such a file must point there. A plain Hub download is not enough: the script marks each cache folder complete after verifying it, and the server loads only marked folders. A run on a folder that the same revision already completed re-checks it locally against the manifest saved in it (converted files by name and size plus the completeness marker, original files by sha256) and needs neither the Hub nor the token. Host setup in `run.py` still downloads the full checkpoint, so this download is for deployments that start the container themselves.
- To start the download before the server image is pulled, use the small image of `tt-media-server/Dockerfile.weights-download`. It holds only the script, at `/opt/tt-weights/tt_weights_download.py`, and `huggingface_hub`; it runs as any user id and has no entrypoint, so run `python /opt/tt-weights/tt_weights_download.py` with the options above. Build it from the repo root:

  ```bash
  docker build -f tt-media-server/Dockerfile.weights-download -t tt-weights-download .
  ```
- To tell that nothing was compiled, look at the server log: a start that used the cache has no `compiled <kernel>/<hash>/ in <N> ms` lines. The count is only meaningful when `TT_METAL_LOG_KERNEL_COMPILE` is not `0`. `python3 scripts/prebuilt_artifacts.py kernel-cache check-log --server-log <log>` counts the lines.
- The kernels also depend on the host, so another host may compile again; that start is slow and still works. A start that compiles nothing has been shown on the host that built the cache only.

One job can build the image and another test it. `kernel-cache build-image` with `--model`, `--device`, `--tt-metal-sha`, `--server-sha` and `--weights-manifest` labels the image (`com.tenstorrent.prebuilt.*`) and puts the weights manifest into it, next to the kernel manifest. The later job needs the image reference alone: `image-info --image <ref> --out <file> --extract-dir <dir>` writes what the image was built for and copies the two manifests out, and `release-file` takes them without `--base-image`. After the server start of that job, `kernel-cache check-log` shows that no kernel was compiled, and the download command above with `--check` that the start wrote no converted weights: it fetches nothing, needs no token, compares the fetched files with the saved record (converted files by name and size, original files by sha256) and fails on a file in `<TT_DIT_CACHE_DIR>` that no download recorded.

`build --model <model> --device <device> --base-image <image> --server-sha <commit> --host-volume <dir> --tt-weights-repo auto|none|<org>/<name> --out-dir <dir>` is the building job as one command, on a host with the device (`auto` also needs `--tt-weights-org <org>`). It starts the server from the base image to capture the kernels and the weights, publishes the weights, bakes and labels the image, starts the server from the baked image to check that nothing is compiled, and only then pushes that image and writes `build_record.json` next to the two manifests. Its rules: the weights are published before the bake, so that the image can name them, and before any test; the image is pushed only after the check start passed; the tests are the later job's. It captures what one server start compiles and converts and sends no request, so a model has to warm up at start everything it serves: what a first request would compile or convert is neither baked nor published. It reads `JWT_SECRET` and `HF_TOKEN` for the server and `HF_TT_WEIGHTS_TOKEN` for the upload from the environment; the server never gets the upload token. It works in `<out-dir>/work` and removes that folder at the end. For the testing job, `model-info --host-volume <dir> --override-docker-image <image>` also names the host folders to download the weights into.

`build --host-hf-cache <dir>` has the server read the original checkpoint in a Hugging Face cache of the host instead of downloading it. `<dir>` is the Hugging Face home, the folder that holds `hub/`, as for `run.py --host-hf-cache`, for example `--host-volume /tmp/prebuilt-run --host-hf-cache ~/.cache/huggingface`. Without the option nothing changes: host setup downloads the checkpoint into `--host-volume`.

- Both starts are `run.py --host-volume <dir> --host-hf-cache <dir>`. The server reads the checkpoint repo in a read-only mount of its cache entry and each file of `hf_extra_files` in a read-only mount of that file, from the newest snapshot of its own repo that holds it (`hub/models--<org>--<name>/snapshots/<commit>/<filename>`). Nothing is copied or downloaded. An `hf_extra_files` entry has to name `env_var`, the variable the server reads the path of the file from.
- `--host-volume` gets what the starts write: the converted weights, the caches and the logs. It can be an empty folder of the run that is removed afterwards. A checkpoint it already holds is not read.
- The upload reads the original files in the cache too and publishes what it does after a download: the same paths, an extra file at `<local_subdir>/<filename>`, the same bytes and the same manifest.
- The cache is only read, so it can be shared and mounted read-only.
- The commit of the snapshot `run.py` mounts, the newest snapshot of the checkpoint repo in the cache, is recorded as the source revision of the weights. `--source-revision` is not needed and, when given, has to be that commit. `run.py` resolves the snapshot again at each start, so the build fails when a start read another one: the cache changed meanwhile.
- It stops before any start and names what is missing when `run.py` would not take the cache as complete, as it would then download into the cache: no snapshot of the checkpoint repo, a file the spec requires, or an extra file. Host setup's check for `--host-volume` with `--host-hf-cache` is the only one.
- Disk: host setup asks for `min_disk_gb` of the spec before a download and for nothing once the checkpoint is complete, so a build that reads the cache asks nothing of the disk of `--host-volume`.
- `model-info --host-hf-cache <dir>` tells all of this without a start: its JSON gets `hf_cache`, with `complete` and, for the checkpoint repo and for the repo of each extra file, `missing` and `commit`. A cache lists only what was fetched into it, so a file that no `hf_required_globs` pattern of the spec requires is not missed. `model-info` always writes `min_disk_gb` of the spec, null when it names none: the free space a build that downloads needs.

# Profiling

We use [py-spy](https://github.com/benfred/py-spy) to profile the server.
To profile the server, first run the media server:

```bash
uvicorn main:app --lifespan on --port 8000
```

The console will print the PID of the server and the worker process PID:
```
INFO:     Started server process [1388662]
2025-12-11 11:58:49,925 - INFO - Started worker 0 with PID 1388679
```

Then run the profiler in two separate terminals, once for the server and once for the worker:
```bash
py-spy record -o profile_server.svg --pid <PID>
py-spy record -o profile_worker.svg --pid <PID>
```

Output is a flame chart [see interactive example](./docs/profiling-example.svg).

How to read the flame chart:

| Color | Width | Meaning | Interpretation | Action Needed |
|-------|-------|---------|----------------|---------------|
| **Light/Green** | **Narrow** | Fast function, quick execution | Efficient code, no issues | Perfect! Ignore it |
| **Light/Green** | **Wide** | I/O bound or coordinator function | Lots of waiting (network, disk, async) or delegates work to many children | Check if waiting is necessary. Optimize I/O if possible |
| **Yellow/Orange** | **Narrow** | Moderate CPU work, short duration | Some computation, but not critical | Monitor, usually okay |
| **Yellow/Orange** | **Wide** | Moderate CPU work, long duration | Doing noticeable work across time | Investigate if it can be optimized |
| **Red/Dark** | **Narrow** | CPU-intensive but quick | Hot code, but doesn't run long | Low priority - fast enough despite intensity |
| **Red/Dark** | **Wide** | CPU-intensive AND long-running | BOTTLENECK! | TOP PRIORITY - Optimize this first! |

# Remaining work:

1. Add unit tests
2. Add API tests
3. Cleanup unused things in runners
