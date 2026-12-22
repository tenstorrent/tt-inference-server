# PUP demo page

A browser page to try the `pup` stage against a real FLUX.3 klein media server and a real PUP service.
Browser → this page's proxy → policy engine → PUP and klein.

## What you need

- A running klein media server (`MEDIA_SERVER_URL`).
- A running PUP service (`PUP_URL`, the `/v1/flux3/upsample` endpoint).
- A built engine: `cargo build` in `policy-engine/`.
- Python 3. No extra packages.

## Run

```bash
cd policy-engine
cargo build
MEDIA_SERVER_URL=http://127.0.0.1:8000 \
PUP_URL=http://pup-host:8100/v1/flux3/upsample \
  examples/pup-demo/start.sh
```

Open `http://localhost:8700`.

The script starts:

| What | Port | Purpose |
|---|---|---|
| Engine `live` | 8080 | Real PUP. |
| Engine `pup-down` | 8081 | PUP address is dead. Shows the fallback and the 503. |
| Demo page | 8700 | The UI and a proxy to both engines. |

Settings (environment):

| Variable | Default | Meaning |
|---|---|---|
| `MEDIA_SERVER_URL` | required | Klein media server. |
| `PUP_URL` | required | PUP upsample endpoint. |
| `API_KEY` | `your-secret-key` | Bearer key the proxy sends to the engine. |
| `LIVE_PORT`, `DOWN_PORT`, `PORT` | 8080, 8081, 8700 | Listen ports. |
| `HOST` | `127.0.0.1` | Demo page address. The proxy sends `API_KEY` on every request, so open it to other hosts only on a trusted network. |
| `POLICY_ENGINE_BIN` | `target/debug/policy-engine` | Engine binary. |

If the engine runs on a remote host, forward the page port:
`ssh -N -L 8700:127.0.0.1:8700 <host>`.

## Use

- **Request:** prompt, size, seed, one optional reference image, and the `prompt_enhancement` field (not sent, `true`/`false`, or object with `enabled` and `required`).
- **Test cases:** each button fills the form and runs it. They cover the default, `pup:false`, `enabled=false` with `required=true` (400), `required` with PUP up, PUP down with fallback, PUP down with `required` (503), two edits with a reference image, and a prompt over 200 words: skipped, and with `required` a 422.
- **Run all cases:** runs every case in order with a caption for each. Good for a recording.
- **Result:** HTTP status, `x-policy-prompt-enhanced` header, the typed and the upsampled prompt, the image, the raw response, the final job record, and a history table.
- **Metrics:**
  - Submit = time until the engine answers. It includes the PUP call.
  - Render = klein job time, from queued to done.
  - Total = from the click to the finished job.
- **Record screen:** records the browser tab to a `.webm` file (Chrome).

The two reference images in this folder are klein outputs, downscaled to JPEG.
