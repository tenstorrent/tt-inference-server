# Image and video generation API

Design of the tt-media-server image and video generation API: the runner API
the console calls, not the public one. Each model has one submit endpoint,
`POST /v1/generations/{org}/{model}`, and every job then goes through a common
`/v1/jobs` API (status with outputs, content, cancel, delete).

`{org}/{model}` is the lowercase Hugging Face ID of the upstream model, without
format or quantization suffixes. Models covered:

| Model | Endpoint |
| ----- | -------- |
| Wan2.2 I2V A14B | `POST /v1/generations/wan-ai/wan2.2-i2v-a14b` |
| Qwen-Image-Edit-2511 | `POST /v1/generations/qwen/qwen-image-edit-2511` |
| FLUX.2 klein 4B | `POST /v1/generations/black-forest-labs/flux.2-klein-4b` |
| FLUX.3 Image klein | `POST /v1/generations/black-forest-labs/flux-3-image-klein` |
| Ideogram 4 | `POST /v1/generations/ideogram-ai/ideogram-4` |
| MiniMax-H3 FL2VA | `POST /v1/generations/minimaxai/minimax-h3-fl2va` |
| MiniMax-H3 FL2VA, LightX2V | `POST /v1/generations/lightx2v/minimax-h3-fl2va-lightx2v` |
| MiniMax-H3 FL2VA, HyperFlow | `POST /v1/generations/videorebirthai/minimax-h3-fl2va-hyperflow` |
| MiniMax-H3 T2VA, FastH3 | `POST /v1/generations/fastvideo/minimax-h3-t2va-fasth3` |
| MiniMax-H3 Ref2VA | `POST /v1/generations/minimaxai/minimax-h3-ref2va` |
| MiniMax-H3 Ref2VA, LightX2V | `POST /v1/generations/lightx2v/minimax-h3-ref2va-lightx2v` |
| MiniMax-H3 Ref2VA, HyperFlow | `POST /v1/generations/videorebirthai/minimax-h3-ref2va-hyperflow` |
| MiniMax-H3 Ref2VA, FastH3-Omni | `POST /v1/generations/fastvideo/minimax-h3-ref2va-fasth3-omni` |
| LTX-2.3 22B distilled | `POST /v1/generations/lightricks/ltx-2.3-fast` |

When one upstream repo holds several checkpoints, the checkpoint's name is
appended (`minimax-h3-fl2va`). When the provider's own API names the
checkpoint, we use that name: `lightricks/ltx-2.3-fast` serves the distilled
checkpoint that Lightricks calls LTX-2.3 Fast. Model paths match regardless of
case, so `Lightricks/LTX-2.3-Fast` works too. Variants we derive,
such as distillations, live under `tenstorrent/` and share their base
model's request schema: the same API, a different route.

## Files

- `common.yaml`: the `/v1/jobs` API and everything the models share: schemas
  (`Media`, `VideoMedia`, `AudioMedia`, `Seed`, `ImageFormat`, `Job`,
  outputs, errors), responses and auth. Its description covers the API as a
  whole.
- `models/{org}/{model}.yaml`: one complete OpenAPI file per model, describing
  what that model's deployment serves: its submit endpoint and request schema,
  plus `/v1/jobs` by reference to `common.yaml`.

## Synchronous image routes

An image model can also serve `POST /v1/images/generations`,
`/v1/images/image-to-image` and `/v1/images/edits`, the image service's
routes, for clients that wait for the image instead of polling a job. Its
`GenerationModel` declares an `ImageApi`: each route's body and a `to_request`
hook that turns a body into the model's request, sizes and other checks
included. Each request is one ordinary job, waited for up to 90 s, returned
inline (`{"images": [base64], "generation_time": s}`) and deleted. A wait that
times out, or a client that disconnects, is a 504; it cancels the job only if
no worker has claimed it, and a render carries on at `GET /v1/jobs/{id}`. A
failed job is a 500 and a cancelled one a 409. A route the model does not
declare is a 404. A JPEG is written at the request's `image_quality`.
FLUX.3 Image klein serves all three routes (a mask is a 422); Ideogram 4
serves `/v1/images/generations`.

## Lifecycle

These files are the design. Each model is implemented on its own:

1. Write the model's Pydantic request model and router (and, with the first
   model, the shared job and output models).
2. Generate that deployment's spec (its router plus `/v1/jobs`) and compare it
   by meaning against `models/{org}/{model}.yaml`, with `common.yaml`
   references followed. A text diff won't work: FastAPI lays out OpenAPI
   differently.
3. Replace the YAML with the generated `models/{org}/{model}.openapi.json` and
   have CI regenerate and compare it on every PR, as `cpp_server` does for its
   `resources/openapi.json`.

Until the last model is implemented, a change to a shared schema goes both into
the Pydantic models and into `common.yaml`. Delete `common.yaml` with the last
model.

## Preview

```sh
npx @scalar/cli document serve --watch models/qwen/qwen-image-edit-2511.yaml
```

Use `npx @scalar/cli`, not `scalar`: git ships its own `scalar`. Model files
refer to `common.yaml`; whether the preview follows those references hasn't
been checked.

## Check

```sh
pip install openapi-spec-validator
for f in common.yaml models/*/*.yaml; do openapi-spec-validator "$f"; done
```
