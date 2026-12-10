# Release process

This document gives the step by step instructions for making a release using the automation — **Release Automation (promote specs, docs, helm & docker images)**.

The release process runs from GitHub Actions in two workflows: **`release-automation.yml`** (dispatched manually — promotes specs, publishes images, opens the post-release PR, and creates the draft Release), and **`publish-release.yml`** (fires automatically when that PR is merged — fills the Release notes from the PR body and publishes it).

## Summary Diagram

![release-summary-2025-08-14-1106.png](release-summary-2025-08-14-1106.png)

## pre-requisite requirements
permissions requirement:
- Download only
    - [GitHub Personal Access Token](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens) (PAT)
        - Read access to tt-shield repo.
- Full release:
    - [GitHub Personal Access Token](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens) (PAT)
        - Read access to tt-shield repo.
        - Write access to tt-inference-server packages
    - crane CLI (https://github.com/google/go-containerregistry/tree/main/cmd/crane)

> With the automation these are the **pipeline's** requirements, not yours to run locally: the workflow installs `crane` and publishes the images itself. It reads the tt-shield run with a short-lived token from the OSPO Vault (Actions read on tt-shield only, runs from `stable` only) and copies the images with `github.token` (`packages: write`). No stored PAT is used. You only need a local PAT / crane for the **manual fallback** in `README_MANUAL.md`.

## Git Workflow Diagram

Follow the git workflow for release described below in the diagram and step by step instructions below:

![../../docs/ttis-git-workflows-2026-02-10](../../docs/ttis-git-workflows-2026-02-10.png)


## Step 1: release candidates in `models-ci-config.json` on stable branch

The rows with a `release` flag in `models-ci-config.json` are the release **candidates**. The tt-shield `Release` run tests every one of them, whatever the next release will contain.
A candidate does not have to be released: Step 2 lists what a release ships. So a row that is not going to be released can keep its flag.

## Step 2: one pull request to stable — bump `VERSION` and fill `release_input.yaml`

Right before the release, after you picked the finished tt-shield `Release` run, one pull request to `stable` does two things:

1. bumps the `VERSION` file (major/minor/patch syntax);
2. fills `scripts/release/release_input.yaml` with what this release ships.

```yaml
schema: tt-inference-server/release-input/1
version: "0.28.0"              # must equal the VERSION file
models:
  - model: google/gemma-4-12B-it
    engine: vLLM
    impl: gemma4-12b-qb2       # as in models-ci-config.json
    devices: [P300X2]
  - model: google/gemma-4-31B-it
    engine: vLLM               # no impl line = the default implementation
    devices: [P300X2, BH_GALAXY]
```

An entry is released only when it is in both files: listed here, and a release candidate in `models-ci-config.json` with the same model, engine, implementation and device.
Candidates that are not listed are not touched: they keep the pins and image of their last release, and a failed test of one does not block the release.
The file stays empty (`version: ""`, `models: []`) on `main` always. On `stable` it keeps the list of the last release until the pull request of the next release rewrites it; nothing empties it there, and a list left from another version stops the run (4.3). Only the Release Automation reads it; tt-shield never does.

## Step 3: run 'Release Automation (promote specs, docs, helm & docker images)' pipeline

We need to run the pipeline by selecting the `stable` branch. In case we select some other branch pipeline execution will not be allowed.
**stable** branch is the main source of truth for the release.

When `stable` branch is selected we need to provide input values for the following:

`Release version`: e.g. 0.21.0  - we provide this value in order to have the version embedded within the pipeline title execution:

`tt-shield Release run ID`: - we need to find th shield release pipeline ID

`tt-metal commit SHA`: 7 chars commit sha (we intentionally want to compare the metall commith sha as an input with the SHA that will be retrieved through the runId). Needed when `release_input.yaml` lists a model built from this repository.

`vLLM commit SHA`: 7 chars commit sha (we intentionally want to compare the metall commith sha as an input with the SHA that will be retrieved through the runId). Needed when `release_input.yaml` lists a vLLM model built from this repository.

For a release that lists only entries served from the agentic-models image (see "Models served from the agentic-models image" below) both commit fields stay empty: their pins come from the image tag.

Other two fields are optional and mainly used for testing purposes. A test run needs a new tag suffix each time, because a pushed `v*` tag cannot be moved or deleted.

Once the mandatory fields are populated we run the pipeline.

## Step 4: execution of the automation pipeline

Once dispatched, the pipeline runs the following sub-steps in order — **all of Step 4 is automated**. It stops (fails) early if any validation does not hold, so nothing is committed or published on a bad input.

### 4.1 Branch guard
Refuses to run unless the branch is `stable` (the sanctioned release branch). Any other branch fails immediately, before checkout.

### 4.2 Environment setup
Checks out `stable`, sets up Python, and installs the release dependencies plus `helm-docs`.

### 4.3 Resolve & validate inputs
Reads the `VERSION` file as the source of truth and validates the inputs against it:
- the `Release version` input must equal the `VERSION` file (e.g. input `0.21.0` == `VERSION` `0.21.0`);
- `tt-shield Release run ID` is required;
- `tt-metal commit SHA` is required when the release ships any model built from this repository;
- `vLLM commit SHA` is required when the release ships any vLLM model built from this repository.

A mismatch (e.g. input `0.20.0` but `VERSION` says `0.21.0`) fails the run here.

It then reads `release_input.yaml` (`scripts/release/release_input.py plan`) and stops the run when:

| Case | Result |
|---|---|
| `models: []` | Stop: nothing to release. |
| `version` differs from the `VERSION` file | Stop: the list is left from another release. |
| A listed entry has no release candidate in `models-ci-config.json` | Stop, and name the entry and the candidates of that model. |
| A listed entry is served from the agentic-models image and `agentic_image` is not set | Stop. |

The listed entries decide the image families of the release (`vllm`, `media`, `forge`, `agentic`), and every later step uses that one list.

A guard then stops a real run if the tag `v<version><suffix>` already exists: a pushed `v*` tag cannot be moved or deleted. A dry run only warns.

A second guard checks that `main` can finish the release. The last steps of the run (4.15) work on a branch cut from `main`: they run `main`'s release scripts with this release's list. By then the images are published. So the run stops here, before anything is written, when `main` does not have `scripts/release/release_input.py` and `scripts/release/agentic_models.py`, or when `main`'s `promote_dev_spec_to_prod.py` does not know a flag those steps pass (`--release-input`, `--agentic-image`, `--agentic-code-revision`).

### 4.4 Validate commits against the tt-shield run
Reads the images the given tt-shield run actually built and confirms the `tt-metal` / `vLLM` commit inputs match them (the 7-char input must be a prefix of the built 40-char SHA). Guards against a typo'd commit that would pin the wrong build. Runs before any change is made.

When the release lists an entry served from the agentic-models image, one more thing is checked against the tt-shield job `resolve-agentic-models-image`: the run must have tested exactly the image that `agentic_image` names on `stable`. If the two differ, the pipeline stops and prints both images. Two things lead there. The line changed after the chosen run: start a new tt-shield `Release` run and use its ID. Or the run was started on another image (tt-shield input `agentic-models-image`, see "Models served from the agentic-models image" below): set `agentic_image` to the image the run tested, or start a new run with that input empty.

Nothing is asked of the server code inside that image (see "Models served from the agentic-models image" below). The step prints the tt-inference-server commit that code was taken from, and the run summary of 4.11 repeats it.

The same step keeps one more value the tt-shield job read from the image: the agentic-models commit the image was built from (label `com.tenstorrent.agentic-models.revision`). The image tag does not name it. 4.5 writes it into the released entries. An image without the label only gives a warning here.

### 4.5 Promote dev → prod specs
Runs `promote_dev_spec_to_prod.py`: copies the release-listed model specs from `dev` to `prod`, pinning this release's `version`, `tt_metal_commit` and `vllm_commit`.
An entry built from this repository gets the two typed commits. An entry served from the agentic-models image gets the commits in the tag of that image.

An entry served from the agentic-models image also gets `code_revision`, the agentic-models commit that image was built from (from 4.4):

```yaml
- weights:
    - google/gemma-4-12B-it
  version: "0.28.0"
  tt_metal_commit: "37178622051a06321789c9962d1c4b9b753a8131"   # from the image tag
  vllm_commit: "f6fe76b"                                        # from the image tag
  code_revision: "4a7b956f71de4390acbbdd2e31aacf0fb67d85e4"     # from the image itself
  impl: gemma4_12b_qb2
```

The link "Implementation Code" on the docs page and the `code_link` of the released spec use it, so they show the code inside the released image. Without it they use the revision `workflows/model_spec.py` names for the implementation (`code_revision` of its `ImplSpec`). That one is typed once, when the implementation is added, and the image moves on. The first tested image was built 15 commits later. In the seven model packages that was a small difference then (a README in three of them, one added spec file, one kernel header of Qwen3.6-27B); it grows with every new image.

### 4.6 Duplicate guard
Asserts the promotion did not create a **shadowed duplicate** (a stale prod block left behind for the same model+device). If found, the run fails so the dead block never reaches the docs/catalogue. (See the manual pre-flight in `README_MANUAL.md`.)

### 4.7 Regenerate docs and release JSON
Runs `export_model_spec.py` to rebuild `docs/model_support/**` and `release_model_spec.json` from the promoted `prod` catalogue.

### 4.8 Regenerate the Helm chart
Regenerates `charts/tt-inference-server/values.yaml` (helm generator) and the chart docs (`helm-docs`).

### 4.9 Commit the generated files (local)
Commits all generated changes (prod specs, docs, `release_model_spec.json`, Helm files) as `v<version>` (e.g. commit message `v0.21.0`). The commit is **not pushed to `stable`**: `stable` takes changes only by pull request. The `v<version>` branch (4.16) and the tag (4.20) keep it, and its content reaches `main` through the post-release PR (4.15).

### 4.10 Build the release-artifacts zip
Downloads the per-model/device workflow artifacts of the listed entries from the tt-shield run and packs them into `v<version>-release_artifacts.zip` (kept on the runner). A listed entry without a bundle in the run stops the run; a candidate that is not listed needs no bundle. The script does not check that an entry's test passed: when the run holds one bundle for an entry, it is taken whatever the result of its job, so the release owner still decides from the tt-shield results what to list. This same zip is attached to the Release automatically in 4.18 (it is also uploaded as a workflow artifact for the Actions UI).
One bundle per released model/device: `workflow_logs_release_<model>_<device>.zip`. A model/device released with more than one impl keeps that name for its default impl and adds `_<impl>` for each explicit one (e.g. `..._p300x2_llama31-8b-qb2.zip`).
If a leaf's job passed but its logs upload failed, the run has no bundle for it: the build then packs that job's own `report_release_<model>_<runner>_<job id>` artifact as `report_release_<model>_<device>.zip` and prints a `WARNING`. It never takes a bundle from another run.

### 4.11 Resolve source images and map to release images
Finds the `vllm` / `media` / `forge` dev images the tt-shield run built, and computes the destination release image tags. Example:
- source: `ghcr.io/tenstorrent/tt-shield/vllm-tt-metal-src-dev-ubuntu-22.04-amd64:0.21.0-de59f8a…-6b4a3a7-<jobid>`
- target: `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.21.0-de59f8a-6b4a3a7`

A family gets a target only when `release_input.yaml` lists a model of it. The copy (4.12), the catalogue layer (4.13) and the verification (4.14) act on these targets, so they touch the images this release publishes and no other. Example: run 1 of a version copies the vLLM image and fails before the tag; run 2 of the same version and commits lists a media model only. Run 1's vLLM image is still in the registry under the same name, and run 2 leaves it alone.

The agentic-models image is not built by the run. Its source is the digest the run tested, and its target has its own name with the commits of its own tag:
- source: `ghcr.io/tenstorrent/agentic-models/vllm-server@sha256:<digest>`
- target: `ghcr.io/tenstorrent/tt-inference-server/agentic-models-vllm-server:0.28.0-37178622051a-f6fe76b`

When the release lists an agentic-models entry, the run stops here if the tt-shield job gives no image and digest for it, or another image than `agentic_image` names. The released specs name the target image, so this copy is never skipped.

The run summary also names the tt-inference-server commit whose `vllm-tt-metal/src` and `utils` the agentic-models image carries (the image label `com.tenstorrent.tt-inference-server.revision`, read by the tt-shield run). It is a record of what was tested and is published, not a condition.

### 4.12 Publish the images (crane)
Logs in to `ghcr.io` and copies each release-scoped image from the tt-shield registry to the tt-inference-server release registry (only the image families this release actually ships, as listed in `release_input.yaml`).
Before the copy it checks two things about the agentic-models image, in a dry run too:
- It can read the image: the package `agentic-models/vllm-server` must give this repository read access.
- The image runs as user id 1000 (step "Guard: the agentic-models image runs as user id 1000"). The catalogue layer of 4.13 is owned by user id 1000. With another id the home folder in the published image would no longer belong to the user the server runs as. The id is read from the image's build history (`crane config`, no layer is pulled). The run stops when the history states another id, and also when it states none (for example `useradd -m container_app_user` without `-u`, where the system picks the id): the layer would then give the home folder to user id 1000 without knowing whether the server runs as that user, and no later step looks at it.

### 4.13 Re-bake the catalogue into the vLLM image
`crane copy` only re-labels; the source image was built before this release promoted its specs, so its embedded `model_spec.json` is the previous catalogue. This step appends the freshly-promoted catalogue as a new top layer so the published vLLM image serves **this** release's specs (avoids "No model spec found"). vLLM only — media/forge bake no catalogue.
The published agentic-models image gets the same kind of layer, with one difference: its file holds only the entries that name this image (`scripts/release/agentic_models.py image-catalogue`). The server in an image is told the model and the device (`run.py` passes nothing else outside dev mode) and takes the default implementation of the two. In the whole catalogue that default can belong to the other image. Example: `google/gemma-4-12B-it` on `P300X2` defaults to `tt-transformers`, so with the whole catalogue the agentic-models image would start `tt-transformers` and not `gemma4-12b-qb2`, the implementation the release tested on it. Before a file goes into its image (in a dry run too), it is checked against what the release publishes on that image (`scripts/release/agentic_models.py check-image-catalogue`): every released entry that names the image must be in the file with its model, device, engine and implementation, and the image, told the model and the device, must start that entry or another implementation of its own. An implementation of another image (tt-transformers inside the agentic-models image) stops the run. Another implementation of the same image only warns, with the `--impl` value it needs: the image built from this repository ships such entries today (`llama31-8b-qb2` on `P300X2`), and two listed agentic-models entries of one model and device give the same warning.
Both layers hold the folders `home`, `home/container_app_user` and `home/container_app_user/model_specs` with owner 1000: a layer decides the owner of every folder on the path of a file it adds.
Only an image this release copied gets the layer (4.11 names no other). If the registry cannot read it right after the copy, the run stops before anything is tagged: the image would otherwise go out with the catalogue it was built with.

### 4.14 Verify the published image
Pulls the baked catalogue back out of the published vLLM image and runs the check of 4.13 on it once more: every spec pinned to that image is in it, and the image starts it or another implementation of its own. Fails the release if a spec is missing, if the image would start another image's implementation for it, or if the image cannot be read. The published agentic-models image is verified the same way.

### 4.15 Create the post-release branch and draft PR
Branches `post-release-v<version>` from `main`, carries this release's `VERSION` + `models-ci-config.json` onto it, regenerates the specs/docs/Helm there, commits and pushes the branch, then opens a **draft PR** into `main`. The configuration travels whole, the `agentic_image` line included: after the PR, `main` names the image this release published. If `main` named another image, the PR shows that as one changed line, so look at it in the review. `release_input.yaml` is not carried: `main` keeps its empty list. The PR body is pre-filled with the model-spec update table and the list of promoted images — this is the body a reviewer edits and which, once merged, becomes the Release notes (Steps 5–7). If a PR from that branch is already open (a re-run), it is reused and its body refreshed instead of opening a second one.

### 4.16 Push the `v<version>` branch
Cuts a `v<version>` branch at the release commit (4.9) and pushes it, so the released state is preserved as a branch (the tag, 4.20, keeps it too) and the draft Release (4.17) can point at the commit. Uses `git branch` without switching; `stable` is left intact.

### 4.17 Create the draft GitHub Release
Creates a **draft** GitHub Release named `v<version>` for the release commit (`--target`), with an **empty body**. The tag does not exist yet: a draft does not create it, and it is pushed last (4.20). (This automates the former manual "Create Release Object" step.) Skips if a Release for the tag already exists, so a re-run reuses the draft.

### 4.18 Upload the release-artifacts zip as a Release asset
Attaches `v<version>-release_artifacts.zip` (from 4.10) to the draft Release as an asset, uploaded **directly** so it is a single zip — not the double-zipped workflow artifact. (This automates the former manual download-and-upload step.)

### 4.19 Build and upload the release manifest
Builds `v<version>-release-manifest.json` from the exact release scope, promoted
prod catalog, prior prod state, and tt-shield run. Each changed runtime leaf
includes its exact identity and pins, the before-values used by the post-release
PR, and its CI job link when available. The manifest is attached directly to
the draft Release.

### 4.20 Tag the release
Creates the release tag (e.g. `v0.21.0`) at the release commit and pushes it, **without force**: a pushed `v*` tag cannot be moved or deleted. It is the last step that can fail, so a run that fails earlier leaves no tag and can be re-run with the same version: the open post-release PR, the draft Release and its assets are reused. (The guard in 4.3 only stops a version whose tag already exists.)

> **After the pipeline:** the automation has already published the images, opened a **draft PR** into `main`, pushed the `v<version>` branch, created a **draft Release `v<version>`** with the release-artifacts ZIP and release-manifest JSON attached and an empty body, and pushed the tag as its last step (the branch and the tag hold the generated files; `stable` is not changed). What remains is a human **review + merge** (Steps 5–6); **publishing (Step 7) is then automated** by a second workflow.

## Step 5: Review the auto-created PR and draft Release  *(manual)*

The Release Manager / Customer Success team review the automatically-created **draft PR** (`post-release-v<version>` → `main`) — pre-filled with the model-spec update table and the promoted-image list — and the **draft Release `v<version>`** (tag + asset already attached). Edit the PR body as needed; it becomes the Release notes.

## Step 6: Approve and merge the post-release PR  *(manual)*

A reviewer **approves and merges** the post-release PR into `main` (enforced by branch protection on `main` requiring a review). This is the go/no-go gate for the release — and **merging it triggers Step 7 automatically.**

## Step 7: Publish the Release  *(automated — `publish-release.yml`)*

Merging the post-release PR triggers **`.github/workflows/publish-release.yml`**, which:
- writes the **final (merged) PR body** into the Release notes of the draft `v<version>`, and
- flips the Release from **draft → published** and marks it **latest**.

The tag, `v<version>-release_artifacts.zip`, and
`v<version>-release-manifest.json` assets are already in place from Step 4, so
nothing else is attached — no manual publishing needed.

Notes / caveats:
- The trigger is filtered on the **`VERSION`** file, so it fires only when the merged PR changed `VERSION` (every real forward release does). It will **not** fire on a same-version re-release.
- It publishes with `github.token` (`contents: write`). A Release published with `github.token` does **not** start `on: release: [published]` workflows, so a future auto "Update Release Zoo" needs another trigger.
- If the draft Release is missing (e.g. the pipeline's create-Release step failed), it **fails loudly** rather than creating one.

## Step 8: Update Release Zoo  *(manual for now)*

From the `tt-shield` Actions tab, run the `"Update Release Zoo"` action so the page on the Models Dashboard is refreshed.

https://github.com/tenstorrent/tt-shield/actions/workflows/update-release-zoo.yml

> Step 7 publishes with `github.token`, so the `release: published` event does not start other workflows. To automate this step later, use another trigger. It is manual for now.

## Models served from the agentic-models image

Some vLLM implementations live in `tenstorrent/agentic-models`. The vLLM image built from this repository does not carry them, so they are tested and released on the vLLM server image that repository publishes. `models-ci-config.json` says so in two places:

```json
{
  "agentic_image": "ghcr.io/tenstorrent/agentic-models/vllm-server:0.26.1-37178622051a06321789c9962d1c4b9b753a8131-f6fe76b-266522477843083",
  "models": {
    "google/gemma-4-12B-it": {
      "implementations": [
        {
          "inference_engine": "vLLM",
          "ci": { "nightly": { "devices": ["P300X2", "BH_GALAXY"] }, "release": { "devices": ["P300X2", "BH_GALAXY"] } }
        },
        {
          "inference_engine": "vLLM",
          "impl": "gemma4-12b-qb2",
          "image_source": "agentic-models",
          "ci": { "release": { "devices": ["P300X2"] } }
        }
      ]
    }
  }
}
```

- `image_source: agentic-models` marks a row. A row must carry the mark exactly when its implementation lives in `tenstorrent/agentic-models`; the pull-request check `Validate Models CI Config` compares the marks with the catalog (`python3 scripts/release/agentic_models.py`).
- `agentic_image` is the one image all marked rows run on. Only an exact tag is accepted, `<version>-<tt-metal commit>-<vllm-tt-plugin commit>-<build key>`, never `stable`, `latest` or a digest: `run.py` and the release read the tt-metal and vLLM commits from the tag, and the history of this one line shows which image was used on which day.

tt-shield reads both: marked rows leave the vLLM matrix, run on the pinned image and build nothing (tt-shield `.github/workflows/README.md`).

**Switching to a new image** is one pull request that changes the `agentic_image` line. It reaches `main` and `stable` in the usual way, and from the next tt-shield run on that branch every marked row is tested on the new image.

**Trying an image before the line changes** needs no pull request here: tt-shield's `release.yml` has the input `agentic-models-image`. With an image typed there, the marked rows of that one run are tested on it instead of the pinned one (same shape, one exact tag). A release still publishes only what `agentic_image` names. So to release an image that was tested this way, set the line to that image on `stable` before the Release Automation is started; the check of 4.4 then finds that the run tested exactly the pinned image. The post-release PR (4.15) brings the line to `main`.

**For a release** nothing about the image is typed. List the entry in `release_input.yaml`; the pipeline reads `agentic_image` on `stable`, checks that the chosen tt-shield run tested exactly that image, takes the pins from its tag and publishes it as `ghcr.io/tenstorrent/tt-inference-server/agentic-models-vllm-server:<version>-<tt-metal commit>-<vLLM commit>`.

**The image is tested as it is.** It carries its own copy of the server code, `vllm-tt-metal/src` and `utils`, taken from the tt-inference-server commit `tenstorrent/agentic-models` built it with (`inference-server-ref` in their build; the image label `com.tenstorrent.tt-inference-server.revision` names the commit). That commit need not be the one a release is cut from:
- In a test, tt-shield starts the image with `run.py --dev-mode --no-source-mounts`. `--dev-mode` alone would mount the checkout's `vllm-tt-metal/src` and `utils` over the image's copies; `--no-source-mounts` leaves the image's copies in place. So the test runs the server code that is inside the image.
- A release publishes that same image, copied by the digest the run tested, plus the catalogue layer of 4.13. So the published image runs the server code the tests ran.
- The model settings do not come from the image. In a test, `run.py` of the tested checkout reads the row's spec from the dev catalog and hands it to the container. In a release, the entry's spec is promoted from the release branch and baked into the published image (4.5, 4.13). If the image's server code cannot work with them (for example the checkout passes an option the older code does not know), the tt-shield test of that row fails, and the image has to be built again from a newer tt-inference-server commit.

Two conditions for an image that is released:
- The package `agentic-models/vllm-server` must give this repository read access (package settings, "Manage Actions access").
- It must run as user id 1000 (`CONTAINER_APP_UID=1000`, the default of its Dockerfile), and its build history must say so: the Dockerfile creates the user with the id given, `useradd -u ${CONTAINER_APP_UID} … container_app_user`. The release adds the catalogue file to the image as a layer owned by that id (4.12, 4.13).

The first release with such an entry creates the package `tt-inference-server/agentic-models-vllm-server`. A new package does not get the visibility of the other release packages by itself: set it right after that release, or the image cannot be pulled by the people the release is for.

The published image is the tested image plus that one layer. The pipeline reads the file back out of the published image (4.14) but does not start a container from it, the same as for the vLLM image built from this repository.
