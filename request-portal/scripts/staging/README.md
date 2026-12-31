# Opt-in staging checks

Work from the request-portal directory. Use a trusted build and its matching configuration.
Install confluent-kafka (tested with 2.16.2) in a Python 3 environment. The smoke check also needs curl.
Run the local harness tests with `python3 scripts/staging/checks.py`. The PR gate runs these
credential-free checks when the staging scripts, portal configuration or gate workflow
change. Broker and hardware scenarios remain opt-in.

Supply a comma-separated bootstrap list in `REQUEST_PORTAL_TEST_BROKERS` and readable
PEM paths in `REQUEST_PORTAL_TEST_TLS_CA`, `REQUEST_PORTAL_TEST_TLS_CERT` and
`REQUEST_PORTAL_TEST_TLS_KEY`. Use an approved non-production cluster with mTLS,
three replicas, topic create/describe/delete, read/write and consumer group access.

```sh
cargo build --locked
python3 scripts/staging/run.py smoke
python3 scripts/staging/run.py smoke --run --output /path/to/private/results
```

By default the runner generates configs, starts any loopback fixtures and calls
`request-portal check`. With `--run` it provisions fresh random topic names, runs
the scenario, stops its child processes and requests deletion of those topics.
Use `--keep-topics` to inspect them. Check topics.txt, manifest.jsonl and cleanup.jsonl
after interruptions or partial creation. Consumer groups expire per broker policy.
Each run creates a private directory with summary.html, summary.json, metrics and
scenario evidence. Keep raw logs and configuration private. Review before sharing.

## Selecting a build

Pass `--binary /path/to/request-portal --config /path/to/config/request-portal.yml`
to use another checkout. Feature scenarios require the corresponding portal changes.

| Build | Scenarios |
| --- | --- |
| Base portal | smoke, expired, disabled, load |
| Job routing (#5791) | jobs, nocache, stressjobs |
| Queue-aware routing (#5801) | queue0, queue1, queue2, baseline, recovery, fairness, image, video |
| Dead letters and retry journal (#5810) | dlq, restart, budget1, budget2, budget3, invalid, slow |

Except for image and video, upstreams are synthetic. The jobs suite uses two processors
with two fixtures each. Recovery and restart kill this run's own processor.
The restart check targets a crash during Retry-After. It cannot verify atomic publication
across a crash after broker acknowledgement. Load sends 1,000 mock requests at up to
100 concurrent calls plus four payload probes up to 8 MiB. Check cluster limits first.

## Galaxy

For an existing local authenticated server on port 8000, supply its bearer token via
`REQUEST_PORTAL_MEDIA_KEY` and run `python3 scripts/staging/run.py image --run` or
use video. Both submit one direct request and one via the portal. Install Pillow for
images or ffmpeg for video. The checks expect asynchronous jobs and local content.

Alternatively, from an **exclusive full Blackhole Galaxy Slurm allocation**, run
`scripts/staging/galaxy.sh --exclusive-galaxy image` or use video. This argument
confirms you have the whole device. The wrapper checks the node but cannot verify
site-specific device ownership. It exposes the full device directory to Docker.
Use a trusted, already installed tt-media-server image in MEDIA_IMAGE, a read-only
model cache in HF_HOME (no tokens), and H3_WEIGHTS for video. The image must support
container_app_user and the Python uvicorn entry point. The wrapper generates a temporary
API key, waits for readiness and open device handles, invokes the live scenario and
stops its container on exit. Run one model at a time. Capture stdout in the job log.
