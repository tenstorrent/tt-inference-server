# Opt-in staging checks

Work from the request-portal directory. Use a trusted build and its matching configuration.
Install `pika==1.3.2` in a Python 3 environment. The smoke check also needs curl.
Run the local harness tests with `python3 scripts/staging/checks.py`. The PR gate runs these
credential-free checks when the staging scripts, portal configuration or gate workflow
change. Broker and hardware scenarios remain opt-in.

Set `REQUEST_PORTAL_TEST_AMQP_CA`, `REQUEST_PORTAL_TEST_AMQP_CERT` and
`REQUEST_PORTAL_TEST_AMQP_KEY` to readable PEM paths. For live tests set
`REQUEST_PORTAL_TEST_AMQPS_URL` to a dedicated disposable RabbitMQ vhost.
Use AMQPS with URL-encoded credentials or `?auth_mechanism=external` for
certificate authentication. Grant configure, read and write access only in
that vhost. Both the portal and the observer verify the broker hostname.

```sh
cargo build --locked
python3 scripts/staging/run.py smoke
python3 scripts/staging/run.py smoke --run --output /path/to/private/results
```

By default the runner generates configs, starts any loopback fixtures and calls
`request-portal check`. With `--run` it provisions a randomly named direct
exchange and quorum queues. Where a test inspects messages, separate queues
bind to the same keys to capture copies, including the sender-specific reply
key. These copies may contain bodies. Use synthetic inputs, protect the
vhost and delete all resources afterwards. Load tests use no observers.
Queue depth counts ready messages and does not establish acknowledgement.
The ignored Rust test in [the replay guide](../../DLQ_REPLAY.md) covers
redelivery on channel closure before ACK.

The runner stops its children and deletes its queues and exchange by default.
Use `--keep-topics` to retain them for inspection. Observer queues expire
after an hour of inactivity. Review manifest.jsonl and cleanup.jsonl after
interruptions or partial creation.
Each run creates a private directory with summary.html, summary.json, metrics and
scenario evidence. Keep raw logs and configuration private. Review before sharing.

## Selecting a build

Pass `--binary /path/to/request-portal --config /path/to/config/request-portal.yml`.
Use a RabbitMQ-only build and its matching configuration.

| Build | Scenarios |
| --- | --- |
| Base portal | smoke, expired, disabled, load |
| Job routing (#5791) | jobs, nocache, stressjobs |
| Queue-aware routing (#5801) | queue0, queue1, queue2, baseline, recovery, fairness, image, video |
| Dead letters and retry journal | dlq, restart, budget1, budget2, budget3, invalid, slow, replay |

The replay scenario exercises manual and automatic recovery against a synthetic endpoint, including dry-run, duplicate publication checks and job retrieval. It does not validate cross-host deduplication.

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
