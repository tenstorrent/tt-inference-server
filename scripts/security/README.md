# Trivy image scan

The workflow `.github/workflows/trivy-image-scan.yml` scans container images of
`ghcr.io/tenstorrent` with [Trivy](https://trivy.dev) for two things:

- **vulnerabilities**: known bugs in the packages of the image (Ubuntu packages, Python and Node
  packages, Java libraries, programs written in Go or Rust);
- **secrets**: keys, tokens and passwords, in the files of the image and in its settings
  (environment variables and the commands it was built with).

It writes the findings as a job summary and as files. `scripts/security/trivy_scan.py` does the
choosing and the writing; `trivy_policy.json` says what does not count.

## Start a scan

Actions, "Trivy image scan (vulnerabilities and secrets)", Run workflow.

| Input | What it does |
| --- | --- |
| `images` | Images to scan, separated by spaces or commas: `ghcr.io/tenstorrent/<package>:<tag>`. A tag or a digest is required. Empty: the newest image of each package that `release_model_spec.json` sends users to (the release image of vLLM, media and forge, and the agentic-models release image once it exists). |
| `fail-on` | `none` (default): only report. `critical` or `high`: the run fails when a fixable vulnerability or a secret nobody has cleared is at that severity or worse. |
| `allow-non-public` | Also scan images that are not public. Read the next section first. |

Every Monday at 04:17 UTC the workflow scans the default images and only reports.
Images are scanned two at a time. One scan takes about 8 minutes for an image of 5 GB, because
the secret check reads every file. The job stops after 60 minutes.

## Who can see the results

This repository is public, so the log, the summary and the artifacts of every run are visible to
everyone. The workflow therefore only scans an image that anyone can pull. It asks the registry
without credentials and stops the run for an image that is not public, with a message that says
so. An image that is not public is skipped when it comes from the default list.

`allow-non-public` is for the person who has decided that the findings of that image may be
public, for example because the image is about to be released. Nothing else turns the check off.

To keep the findings of a non-public image private, scan it on a laptop (below) or run the same
steps from a private repository.

What a run publishes never includes secret values. The report step drops the image settings
(they can hold environment variables) and the text around a found secret from the uploaded
report, and the summary shows only the rule, the file and the lines.

## What a run gives you

The job summary of each image, and an artifact `trivy-<image>` that is kept for 30 days:

| File | What it holds |
| --- | --- |
| `summary.md` | The job summary. |
| `findings.csv` | Every finding, one row each: severity, id, where, package, installed and fixed version, whether it counts. Open it in a spreadsheet. |
| `trivy-report.json` | Trivy's full report, without the image settings and the text around secrets. |
| `sbom.cdx.json` | The list of all packages in the image (CycloneDX), for customers and audits. It holds no findings and no image settings. |
| `verdict.json` | The counts and the result of the gate, for scripts. |

The summary has these parts:

- **Vulnerabilities**: how many findings per severity, how many have a fixed version, how many do
  not count.
- **Where they are**: the findings grouped by the place they are in, such as the Python
  environment of the server, a program like `yq`, or the Ubuntu packages. This shows at once which
  part of the image to fix.
- **What to update**: every package with a fixable critical or high finding, and the version to
  update to.
- **Not counted**: findings that the policy file sets aside, with the reason.
- **Secrets**: the secrets that need a look, and the known false alarms with the reason.

A *finding* is one vulnerability in one package version, however many copies of the package the
image holds. *Fixable* means that a fixed version exists.

## Policy: what does not count

`trivy_policy.json` has two lists. A finding in either list is still shown; it only stops
counting for the gate. An entry needs a reason that a reader of the report can check.

- `not_executed_packages`: packages whose findings cannot be reached in a container. Today:
  `linux-libc-dev`, the Linux kernel header files. A container runs on the kernel of the machine
  that starts it, so the kernel bugs listed for these files concern that machine.
- `secret_false_positives`: a rule together with part of a file path. Today: the Anthropic Python
  library, whose help text contains the words `"type": "service_account"`, and a download link in
  scikit-image.

A secret that is not in this list always needs a look. An SSH host key in `/etc/ssh` is such a
case: the build created it, and everybody who pulls a public image gets the same key.

## Scan on a laptop

For an image that is not public, or to try a scan before it goes into a workflow. Trivy reads the
image from the registry; Docker is not needed.

```bash
brew install trivy

# The login needs read access to the package (gh auth login, scope read:packages).
TRIVY_USERNAME="$(gh api user --jq .login)" TRIVY_PASSWORD="$(gh auth token)" \
trivy image --image-src remote --platform linux/amd64 \
  --scanners vuln,secret --image-config-scanners secret --list-all-pkgs \
  --timeout 60m --format json --output trivy-raw.json \
  ghcr.io/tenstorrent/<package>:<tag>

python3 scripts/security/trivy_scan.py report --input trivy-raw.json \
  --image ghcr.io/tenstorrent/<package>:<tag> --out-dir trivy-out --fail-on none
```

`--platform linux/amd64` is needed on an Apple-silicon Mac. `trivy-out/summary.md` is the same
summary as in the workflow. Do not publish `trivy-raw.json`: it holds the image settings.

## Update Trivy

The workflow installs one pinned version and checks the download against its sha256. To move to
a new release, change `TRIVY_VERSION` and `TRIVY_SHA256` in the workflow together; the checksum is
in `trivy_<version>_checksums.txt` of the release, line `Linux-64bit.tar.gz`.

## What a clean result does not mean

- Trivy knows the vulnerabilities in its database on the day of the scan. A new one can be
  published tomorrow; this is why the scan runs every week.
- The secret check finds keys and tokens of known shapes. A plain password in a config file can
  be missed, and so can a secret inside a binary file.
- The scan cannot tell whether the server uses a vulnerable function. "Where they are" and the
  policy file help to judge that; the judging is a person's job.

## Ideas, not built

- A caller in a private repository such as tt-shield that scans internal images (for example the
  agentic-models source image before a release) with private logs.
- A scan step in the Release Automation, right after the release images are published.
- A Slack message or a GitHub issue when a scheduled scan has fixable critical findings.
- Upload to GitHub code scanning (SARIF). Left out because one image makes over a thousand
  alerts, and for an image that is not public they would be visible to everyone.
