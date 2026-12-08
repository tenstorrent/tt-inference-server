# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Contract: the Release Automation releases what release_input.yaml lists.

The workflow cannot run outside GitHub, so these tests run the scripts of its
steps under ``bash -e`` (GitHub's shell) with the step's ``env:`` and stand-ins
for the registry and the release scripts. They cover what changed with the release
input list and the agentic-models image:

* the list decides the image families and which commits must be typed;
* only a family the list ships gets a release name, so the copy, the catalogue
  layer and the verification act on the images this release publishes and on no
  other;
* the agentic-models image is copied by the digest the tt-shield run tested, to
  its own release name, and gets the catalogue layer as one file;
* the catalogue file of each image is checked before it goes in (a dry run too)
  and once more when it is read back: every released entry that names the image
  is in it, and the image starts that entry or another implementation of its own;
* the post-release branch gets the configuration of the release branch whole, the
  image line included, and keeps main's empty list.
"""

import io
import json
import os
import stat
import subprocess
import tarfile
import textwrap
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release-automation.yml"

TT_METAL = "37178622051a06321789c9962d1c4b9b753a8131"
AGENTIC_REPOSITORY = "ghcr.io/tenstorrent/agentic-models/vllm-server"
AGENTIC_IMAGE = f"{AGENTIC_REPOSITORY}:0.26.1-{TT_METAL}-f6fe76b-266522477843083"
NEWER_AGENTIC_IMAGE = f"{AGENTIC_REPOSITORY}:0.26.1-{'5' * 40}-abc1234-99"
DIGEST = "sha256:b9e69338441124b38321a6b81639c031ac1b66c1bd0a8c9f1b5a0e93c2287c29"
# The tt-inference-server commit whose vllm-tt-metal/src and utils the image carries.
SERVER_CODE_COMMIT = "5d0a2cd433a8ec6bdea5ebc7e74ab10a5b2df425"
# The agentic-models commit the tested image was built from (an image label).
IMAGE_CODE_COMMIT = "4a7b956f71de4390acbbdd2e31aacf0fb67d85e4"
AGENTIC_RELEASE_IMAGE = (
    "ghcr.io/tenstorrent/tt-inference-server/agentic-models-vllm-server:"
    "0.28.0-37178622051a-f6fe76b"
)
VLLM_DEV = (
    "ghcr.io/tenstorrent/tt-shield/vllm-tt-metal-src-dev-ubuntu-22.04-amd64:"
    "0.27.0-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbb-1"
)
VLLM_RELEASE = (
    "ghcr.io/tenstorrent/tt-inference-server/"
    "vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.28.0-aaaaaaaaaaaa-bbbbbbb"
)
# Stand-ins for the media and forge images a tt-shield run builds.
MEDIA_DEV = "ghcr.io/tenstorrent/tt-shield/tt-media-inference-server-dev:0.27.0-1"
FORGE_DEV = "ghcr.io/tenstorrent/tt-shield/tt-media-inference-server-forge-dev:0.27.0-1"
MEDIA_RELEASE = "ghcr.io/tenstorrent/tt-media-inference-server:0.28.0-aaaaaaaaaaaa"
FORGE_RELEASE = (
    "ghcr.io/tenstorrent/tt-media-inference-server-forge:0.28.0-aaaaaaaaaaaa"
)

GEMMA = "google/gemma-4-12B-it"
CI_CONFIG = {
    "agentic_image": AGENTIC_IMAGE,
    "models": {
        GEMMA: {
            "implementations": [
                {
                    "inference_engine": "vLLM",
                    "ci": {"release": {"devices": ["P300X2"]}},
                },
                {
                    "inference_engine": "vLLM",
                    "impl": "gemma4-12b-qb2",
                    "image_source": "agentic-models",
                    "ci": {"release": {"devices": ["P300X2"]}},
                },
            ]
        },
        "openai/whisper-large-v3": {
            "inference_engine": "MEDIA",
            "ci": {"release": {"devices": ["P150"]}},
        },
    },
}
AGENTIC_ENTRY = {
    "model": GEMMA,
    "engine": "vLLM",
    "impl": "gemma4-12b-qb2",
    "devices": ["P300X2"],
}
BUILT_ENTRY = {"model": GEMMA, "engine": "vLLM", "devices": ["P300X2"]}
MEDIA_ENTRY = {
    "model": "openai/whisper-large-v3",
    "engine": "MEDIA",
    "devices": ["P150"],
}


def _steps():
    workflow = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)
    return workflow["jobs"]["release-prep"]["steps"]


def _step(name):
    matches = [s for s in _steps() if s.get("name") == name]
    assert len(matches) == 1, name
    return matches[0]


def _script(name):
    """A step's script; refuses one that still splices a GitHub expression into the shell."""
    run = _step(name)["run"]
    assert "${{" not in run, (
        f"step {name!r} uses an expression this test does not evaluate"
    )
    return run


def _environment():
    """The caller's environment without git's own variables.

    A pre-commit hook that runs pytest from a linked worktree exports GIT_DIR and
    GIT_INDEX_FILE. With them, the git commands of a test would act on the
    developer's repository instead of the scratch one the test made.
    """
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def _bash(script, cwd, env, bin_dir=None):
    """Run a step's script as GitHub does without a `shell:` line: `bash -e`, no pipefail."""
    path = f"{bin_dir}:{os.environ['PATH']}" if bin_dir else os.environ["PATH"]
    return subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=cwd,
        env={**_environment(), "PYTHONDONTWRITEBYTECODE": "1", **env, "PATH": path},
        capture_output=True,
        text=True,
    )


def _key_values(path):
    """A GITHUB_ENV / GITHUB_OUTPUT file as a dict (`key<<DELIM` blocks included)."""
    values, lines = {}, path.read_text().splitlines() if path.exists() else []
    i = 0
    while i < len(lines):
        if "<<" in lines[i] and "=" not in lines[i].split("<<", 1)[0]:
            key, delimiter = lines[i].split("<<", 1)
            end = lines.index(delimiter, i + 1)
            values[key] = "\n".join(lines[i + 1 : end])
            i = end + 1
        else:
            key, _, value = lines[i].partition("=")
            values[key] = value
            i += 1
    return values


def _fake_bin(tmp_path, **tools):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name, body in tools.items():
        tool = bin_dir / name
        tool.write_text("#!/usr/bin/env bash\n" + body)
        # A stand-in has to be executable. For its owner only: nobody else runs it.
        tool.chmod(stat.S_IRWXU)
    return bin_dir


# --- wiring ----------------------------------------------------------------------------


def test_tt_metal_commit_is_typed_only_when_a_built_model_is_released():
    inputs = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)["on"][
        "workflow_dispatch"
    ]["inputs"]
    assert inputs["tt-metal-commit"]["required"] == "false"
    assert inputs["vllm-commit"]["required"] == "false"
    assert inputs["version"]["required"] == "true"
    assert inputs["tt-shield-run-id"]["required"] == "true"


def test_form_says_which_release_needs_the_vllm_commit():
    """An entry served from the agentic-models image is an LLM model that needs none."""
    description = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)["on"][
        "workflow_dispatch"
    ]["inputs"]["vllm-commit"]["description"]
    assert "needed for LLM models" not in description
    assert "vLLM model built from this repository" in description
    assert "leave empty for agentic-models entries only" in description


def test_no_step_reads_the_release_scope_from_the_ci_config_on_its_own():
    """The two one-liners that listed every release row are gone: the list decides."""
    text = WORKFLOW.read_text()
    assert "RELEASE_FAMS=$(python3" not in text
    assert "i.get('ci',{}).get('release')" not in text


@pytest.mark.parametrize(
    "script, calls",
    [
        ("promote_dev_spec_to_prod.py", 2),
        ("build_release_artifacts.py", 1),
        ("create_post_release_pr.py", 1),
        ("build_release_manifest.py", 1),
    ],
)
def test_every_release_script_gets_the_list(script, calls):
    runs = [
        s["run"] for s in _steps() if f"scripts/release/{script}" in s.get("run", "")
    ]
    commands = [r for r in runs if f"python3 scripts/release/{script}" in r]
    assert len(commands) == calls
    for run in commands:
        assert '--release-input "${RELEASE_INPUT}"' in run


def test_both_promotions_name_the_released_agentic_models_image():
    """The second one must pin what the first one pinned: the image is handed to both."""
    runs = [
        s["run"]
        for s in _steps()
        if "python3 scripts/release/promote_dev_spec_to_prod.py" in s.get("run", "")
    ]
    assert len(runs) == 2
    assert all('--agentic-image "${AGENTIC_IMAGE}"' in run for run in runs)


def test_both_promotions_get_the_code_commit_of_the_tested_image():
    """The released entries and the ones regenerated on main must link the same code."""
    runs = [
        s["run"]
        for s in _steps()
        if "python3 scripts/release/promote_dev_spec_to_prod.py" in s.get("run", "")
    ]
    assert len(runs) == 2
    assert all(
        '--agentic-code-revision "${AGENTIC_CODE_REVISION}"' in run for run in runs
    )


# --- Resolve inputs ------------------------------------------------------------------------


def _resolve_inputs(
    tmp_path, entries, *, version="0.28.0", list_version="0.28.0", **inputs
):
    """Run the step in a stand-in checkout that holds the three files it reads."""
    work = tmp_path / "work"
    (work / ".github" / "workflows").mkdir(parents=True)
    (work / "scripts" / "release").mkdir(parents=True)
    (work / "VERSION").write_text(f"{version}\n")
    (work / ".github" / "workflows" / "models-ci-config.json").write_text(
        json.dumps(CI_CONFIG)
    )
    (work / "scripts" / "release" / "release_input.yaml").write_text(
        yaml.safe_dump(
            {
                "schema": "tt-inference-server/release-input/1",
                "version": list_version,
                "models": entries,
            }
        )
    )
    # The real planner, pointed at the stand-in files instead of the repository's.
    (work / "scripts" / "release" / "release_input.py").write_text(
        textwrap.dedent(
            f"""\
            import sys
            sys.path.insert(0, {str(REPO_ROOT)!r})
            from scripts.release.release_input import main
            sys.exit(main([sys.argv[1], "--release-input", "scripts/release/release_input.yaml",
                           "--ci-config", ".github/workflows/models-ci-config.json", *sys.argv[2:]]))
            """
        )
    )
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir()
    github_env = tmp_path / "github_env"
    env = {
        "IN_VERSION": inputs.get("in_version", version),
        "IN_TT_METAL_COMMIT": inputs.get("tt_metal_commit", ""),
        "IN_VLLM_COMMIT": inputs.get("vllm_commit", ""),
        "IN_TT_SHIELD_RUN_ID": "46884364953",
        "IN_TAG_SUFFIX": "",
        "IN_POST_RELEASE_SUFFIX": "",
        "GITHUB_ENV": str(github_env),
        "RUNNER_TEMP": str(runner_temp),
    }
    result = _bash(_script("Resolve inputs"), work, env)
    return result, _key_values(github_env), runner_temp


def test_release_with_both_kinds(tmp_path):
    result, env, runner_temp = _resolve_inputs(
        tmp_path,
        [AGENTIC_ENTRY, BUILT_ENTRY],
        tt_metal_commit="a" * 40,
        vllm_commit="b" * 7,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert env["RELEASE_FAMS"] == "agentic vllm"
    assert env["RELEASE_ENTRIES"] == "2"
    assert env["AGENTIC_IMAGE"] == AGENTIC_IMAGE
    assert env["AGENTIC_RELEASE_IMAGE"] == AGENTIC_RELEASE_IMAGE
    assert env["TT_METAL_COMMIT"] == "a" * 40
    assert env["VLLM_COMMIT"] == "b" * 7
    assert env["RELEASE_INPUT"] == str(runner_temp / "release_input.yaml")
    assert (runner_temp / "release_input.yaml").read_text().count("gemma4-12b-qb2") == 1


def test_agentic_only_release_types_no_commit(tmp_path):
    result, env, _ = _resolve_inputs(tmp_path, [AGENTIC_ENTRY])
    assert result.returncode == 0, result.stdout + result.stderr
    assert env["RELEASE_FAMS"] == "agentic"
    assert env["TT_METAL_COMMIT"] == "" and env["VLLM_COMMIT"] == ""
    assert "::warning::" not in result.stdout


def test_commits_typed_for_an_agentic_only_release_are_dropped_with_a_warning(tmp_path):
    """They would pin nothing; passing them on would validate them against the run."""
    result, env, _ = _resolve_inputs(
        tmp_path, [AGENTIC_ENTRY], tt_metal_commit="a" * 40, vllm_commit="b" * 7
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert env["TT_METAL_COMMIT"] == "" and env["VLLM_COMMIT"] == ""
    assert "::warning::" in result.stdout


def test_standard_only_release_is_as_before(tmp_path):
    result, env, _ = _resolve_inputs(
        tmp_path,
        [BUILT_ENTRY, MEDIA_ENTRY],
        tt_metal_commit="a" * 40,
        vllm_commit="b" * 7,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert env["RELEASE_FAMS"] == "media vllm"
    assert env["AGENTIC_IMAGE"] == "" and env["AGENTIC_RELEASE_IMAGE"] == ""
    assert env["TT_METAL_COMMIT"] == "a" * 40


@pytest.mark.parametrize(
    "entries, inputs, error",
    [
        pytest.param(
            [BUILT_ENTRY],
            {"vllm_commit": "b" * 7},
            "tt-metal-commit is empty",
            id="built-without-tt-metal",
        ),
        pytest.param(
            [BUILT_ENTRY],
            {"tt_metal_commit": "a" * 40},
            "vllm-commit is empty",
            id="vllm-without-vllm-commit",
        ),
        pytest.param(
            [MEDIA_ENTRY], {}, "tt-metal-commit is empty", id="media-without-tt-metal"
        ),
        pytest.param(
            [], {"tt_metal_commit": "a" * 40}, "nothing to release", id="empty-list"
        ),
        pytest.param(
            [AGENTIC_ENTRY],
            {"list_version": "0.27.0"},
            "another release",
            id="list-of-another-version",
        ),
        pytest.param(
            [{**AGENTIC_ENTRY, "impl": "gemma4-12b-qb3"}],
            {},
            "no release candidate",
            id="entry-without-candidate",
        ),
        pytest.param(
            [AGENTIC_ENTRY],
            {"in_version": "0.29.0"},
            "does not match the VERSION file",
            id="version-input",
        ),
    ],
)
def test_what_stops_the_run_before_anything_is_written(
    tmp_path, entries, inputs, error
):
    result, env, _ = _resolve_inputs(tmp_path, entries, **inputs)
    assert result.returncode != 0
    assert error in result.stdout + result.stderr
    assert env == {}, "nothing reaches GITHUB_ENV from a run that stops"


def test_media_only_release_needs_no_vllm_commit(tmp_path):
    result, env, _ = _resolve_inputs(tmp_path, [MEDIA_ENTRY], tt_metal_commit="a" * 40)
    assert result.returncode == 0, result.stdout + result.stderr
    assert env["RELEASE_FAMS"] == "media"


# --- image mapping -------------------------------------------------------------------------


def _run_map_images(tmp_path, **env):
    output = tmp_path / "github_output"
    summary = tmp_path / "summary"
    base = {
        "RELEASE_VERSION": "0.28.0",
        "RELEASE_FAMS": "vllm",
        "TT_METAL_COMMIT": "a" * 40,
        "VLLM_COMMIT": "b" * 7,
        "AGENTIC_IMAGE": "",
        "AGENTIC_RELEASE_IMAGE": "",
        "SRC_VLLM": VLLM_DEV,
        "SRC_MEDIA": "None",
        "SRC_FORGE": "None",
        "SRC_AGENTIC": "None",
        "AGENTIC_DIGEST": "None",
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(summary),
    }
    result = _bash(
        _script("Map source -> target docker images to publish"),
        tmp_path,
        {**base, **env},
    )
    return result, _key_values(output)


def _map_images(tmp_path, **env):
    result, outputs = _run_map_images(tmp_path, **env)
    assert result.returncode == 0, result.stdout + result.stderr
    return outputs


def test_agentic_models_image_is_copied_by_digest_to_its_release_name(tmp_path):
    out = _map_images(
        tmp_path,
        RELEASE_FAMS="agentic vllm",
        AGENTIC_IMAGE=AGENTIC_IMAGE,
        AGENTIC_RELEASE_IMAGE=AGENTIC_RELEASE_IMAGE,
        SRC_AGENTIC=AGENTIC_IMAGE,
        AGENTIC_DIGEST=DIGEST,
    )
    assert out["agentic_source"] == f"{AGENTIC_REPOSITORY}@{DIGEST}"
    assert out["agentic_dest"] == AGENTIC_RELEASE_IMAGE
    assert out["vllm_source"] == VLLM_DEV and out["vllm_dest"] == VLLM_RELEASE


def test_image_the_run_tested_is_not_published_when_the_release_lists_no_such_entry(
    tmp_path,
):
    out = _map_images(tmp_path, SRC_AGENTIC=AGENTIC_IMAGE, AGENTIC_DIGEST=DIGEST)
    assert out["agentic_source"] == "None" and out["agentic_dest"] == "None"
    assert out["vllm_dest"] == VLLM_RELEASE


def test_agentic_only_release_publishes_no_built_image(tmp_path):
    out = _map_images(
        tmp_path,
        RELEASE_FAMS="agentic",
        TT_METAL_COMMIT="",
        VLLM_COMMIT="",
        AGENTIC_IMAGE=AGENTIC_IMAGE,
        AGENTIC_RELEASE_IMAGE=AGENTIC_RELEASE_IMAGE,
        SRC_AGENTIC=AGENTIC_IMAGE,
        AGENTIC_DIGEST=DIGEST,
    )
    assert out["vllm_dest"] == "None"
    assert out["agentic_dest"] == AGENTIC_RELEASE_IMAGE


@pytest.mark.parametrize(
    "families, named",
    [
        ("vllm", {"vllm"}),
        ("media", {"media"}),
        ("forge media vllm", {"forge", "media", "vllm"}),
        # Commits typed, but the list ships no built family: no built image.
        ("agentic", set()),
    ],
)
def test_built_image_gets_a_release_name_only_when_the_list_ships_its_family(
    tmp_path, families, named
):
    """The copy, the catalogue layer and the verification act on these names. A name
    for a family the list does not ship let the layer go to an image this release
    does not publish: the one an earlier, failed run of the same version copied."""
    out = _map_images(
        tmp_path, RELEASE_FAMS=families, SRC_MEDIA=MEDIA_DEV, SRC_FORGE=FORGE_DEV
    )
    release_names = {
        "vllm": VLLM_RELEASE,
        "media": MEDIA_RELEASE,
        "forge": FORGE_RELEASE,
    }
    for family, release_name in release_names.items():
        expected = release_name if family in named else "None"
        assert out[f"{family}_dest"] == expected, family


@pytest.mark.parametrize(
    "tested",
    [
        # The second read of the job log gave no image, or no digest.
        {"SRC_AGENTIC": "None", "AGENTIC_DIGEST": "None"},
        {"SRC_AGENTIC": AGENTIC_IMAGE, "AGENTIC_DIGEST": "None"},
        # ... or another image than the one the release publishes.
        {"SRC_AGENTIC": NEWER_AGENTIC_IMAGE, "AGENTIC_DIGEST": DIGEST},
    ],
)
def test_release_with_an_agentic_models_entry_stops_without_its_image_to_copy(
    tmp_path, tested
):
    """The released specs name the image, so the copy is never skipped silently."""
    result, outputs = _run_map_images(
        tmp_path,
        AGENTIC_IMAGE=AGENTIC_IMAGE,
        AGENTIC_RELEASE_IMAGE=AGENTIC_RELEASE_IMAGE,
        **tested,
    )
    assert result.returncode != 0
    assert "::error::" in result.stdout and AGENTIC_IMAGE in result.stdout
    assert outputs == {}, "no publish plan is written"


# --- crane copy ----------------------------------------------------------------------------


def _crane_copy(tmp_path, *, families, dry_run="false", crane_exit=0, **env):
    calls = tmp_path / "crane_calls"
    bin_dir = _fake_bin(tmp_path, crane=f'echo "$*" >> "{calls}"\nexit {crane_exit}\n')
    output = tmp_path / "github_output"
    base = {
        "RELEASE_VERSION": "0.28.0",
        "RELEASE_FAMS": families,
        "DRY_RUN": dry_run,
        "SRC_VLLM": VLLM_DEV,
        "DST_VLLM": VLLM_RELEASE,
        "SRC_MEDIA": "None",
        "DST_MEDIA": "None",
        "SRC_FORGE": "None",
        "DST_FORGE": "None",
        "SRC_AGENTIC": f"{AGENTIC_REPOSITORY}@{DIGEST}",
        "DST_AGENTIC": AGENTIC_RELEASE_IMAGE,
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
    }
    result = _bash(
        _script("crane copy (publish release images)"),
        tmp_path,
        {**base, **env},
        bin_dir,
    )
    copied = calls.read_text().splitlines() if calls.exists() else []
    return result, copied, _key_values(output)


def test_only_the_families_in_the_release_are_copied(tmp_path):
    result, copied, out = _crane_copy(tmp_path, families="agentic")
    assert result.returncode == 0, result.stdout + result.stderr
    assert copied == [f"copy {AGENTIC_REPOSITORY}@{DIGEST} {AGENTIC_RELEASE_IMAGE}"]
    assert out["promoted_images"].split() == [AGENTIC_RELEASE_IMAGE]
    assert "# skip vllm: no vllm models in this release" in result.stdout


def test_release_with_both_kinds_copies_both_images(tmp_path):
    result, copied, out = _crane_copy(tmp_path, families="agentic vllm")
    assert result.returncode == 0, result.stdout + result.stderr
    assert copied == [
        f"copy {VLLM_DEV} {VLLM_RELEASE}",
        f"copy {AGENTIC_REPOSITORY}@{DIGEST} {AGENTIC_RELEASE_IMAGE}",
    ]
    assert out["promoted_images"].split() == [VLLM_RELEASE, AGENTIC_RELEASE_IMAGE]


def test_standard_only_release_copies_as_before(tmp_path):
    result, copied, out = _crane_copy(
        tmp_path, families="vllm", SRC_AGENTIC="None", DST_AGENTIC="None"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert copied == [f"copy {VLLM_DEV} {VLLM_RELEASE}"]
    assert out["promoted_images"].split() == [VLLM_RELEASE]


def test_dry_run_copies_nothing_and_still_lists_the_plan(tmp_path):
    result, copied, out = _crane_copy(tmp_path, families="agentic vllm", dry_run="true")
    assert result.returncode == 0, result.stdout + result.stderr
    assert copied == []
    assert out["promoted_images"].split() == [VLLM_RELEASE, AGENTIC_RELEASE_IMAGE]


def test_failed_copy_stops_the_run(tmp_path):
    result, _, _ = _crane_copy(tmp_path, families="agentic", crane_exit=1)
    assert result.returncode != 0
    assert "::error::crane copy failed" in result.stdout


# --- catalogue re-bake -----------------------------------------------------------------------

REBAKE_STEP = "Re-bake model catalogue into the published vLLM image"
GNU_TAR = (
    "GNU tar"
    in subprocess.run(["tar", "--version"], capture_output=True, text=True).stdout
)
# The step packs its layer with GNU tar (ubuntu-latest). Where `tar` is another one
# (macOS), this stands in for the one call the step makes:
#   tar --owner=<uid> --group=<gid> -C <dir> -cf <layer.tar> <name>
FAKE_GNU_TAR = r"""#!/usr/bin/env python3
import os, sys, tarfile

owner = group = out = None
directory, names, args = ".", [], sys.argv[1:]
while args:
    arg = args.pop(0)
    if arg.startswith("--owner="):
        owner = int(arg.split("=", 1)[1])
    elif arg.startswith("--group="):
        group = int(arg.split("=", 1)[1])
    elif arg == "-C":
        directory = args.pop(0)
    elif arg == "-cf":
        out = args.pop(0)
    elif arg.startswith("-"):
        sys.exit(f"stand-in tar: unknown option {arg}")
    else:
        names.append(arg)


def owned(member):
    member.uid, member.gid, member.uname, member.gname = owner, group, "", ""
    return member


with tarfile.open(out, "w") as layer:
    for name in names:
        layer.add(os.path.join(directory, name), arcname=name, filter=owned)
"""

CATALOGUE_PATH = "home/container_app_user/model_specs/model_spec.json"


def _catalogue_leaf(impl_name, image, default):
    return {
        "impl": {"impl_name": impl_name, "impl_id": impl_name.replace("-", "_")},
        "docker_image": image,
        "device_model_spec": {"default_impl": default},
    }


# gemma-4-12B-it on P300X2 as a release with both implementations has it: the default
# one in the image built from this repository, the other in the agentic-models image.
GENERATED_CATALOGUE = {
    "release_version": "0.28.0",
    "model_specs": {
        GEMMA: {
            "P300X2": {
                "vLLM": {
                    "tt_transformers": _catalogue_leaf(
                        "tt-transformers", VLLM_RELEASE, True
                    ),
                    "gemma4_12b_qb2": _catalogue_leaf(
                        "gemma4-12b-qb2", AGENTIC_RELEASE_IMAGE, False
                    ),
                }
            }
        }
    },
}


def _real_script(work, name):
    """Put the repository's scripts/release/<name> at the path a step calls in `work`."""
    target = work / "scripts" / "release" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        textwrap.dedent(
            f"""\
            import sys
            sys.path.insert(0, {str(REPO_ROOT)!r})
            from scripts.release.{name[:-3]} import main
            sys.exit(main(sys.argv[1:]))
            """
        )
    )


def _rebake(
    tmp_path, *, manifest, dry_run="false", catalogue=None, published=None, **env
):
    """Run the re-bake with a registry stand-in; returns (result, crane calls, layers by image)."""
    work = tmp_path / "work"
    (work / "scripts").mkdir(parents=True)
    (work / "scripts" / "__init__.py").write_text("")
    # Stands in for the catalogue generator: the step needs its file, with the
    # version and the image each entry names.
    generated = tmp_path / "generated.json"
    generated.write_text(
        json.dumps(GENERATED_CATALOGUE if catalogue is None else catalogue)
    )
    # What the release publishes (step 2). The same catalogue unless a test says
    # otherwise: both files are written from the same promoted specs.
    (work / "release_model_spec.json").write_text(
        generated.read_text() if published is None else json.dumps(published)
    )
    (work / "scripts" / "build_docker_images.py").write_text(
        "import shutil\n"
        "def generate_model_specs_json():\n"
        f"    shutil.copy({str(generated)!r}, 'model_spec.json')\n"
    )
    _real_script(work, "agentic_models.py")
    calls = tmp_path / "crane_calls"
    layers = tmp_path / "layers"
    layers.mkdir()
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(manifest))
    bin_dir = _fake_bin(
        tmp_path,
        crane=f"""echo "$*" >> "{calls}"
case "$1" in
  manifest)
    # FAKE_CRANE_UNREADABLE: the images the registry does not answer for.
    case " ${{FAKE_CRANE_UNREADABLE:-}} " in *" $2 "*) echo "MANIFEST_UNKNOWN" >&2; exit 1 ;; esac
    cat "{manifest_file}" ;;
  digest) echo "sha256:{"d" * 64}" ;;
  append)
    # crane append -b <base> -f <layer.tar> -t <image>
    cp "$5" "{layers}/$(echo "$7" | tr '/:' '__').tar" ;;
esac
""",
    )
    if not GNU_TAR:
        (bin_dir / "tar").write_text(FAKE_GNU_TAR)
        (bin_dir / "tar").chmod(stat.S_IRWXU)
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir()
    base = {
        "RELEASE_VERSION": "0.28.0",
        "DRY_RUN": dry_run,
        "DST_VLLM": VLLM_RELEASE,
        "SRC_VLLM": VLLM_DEV,
        "DST_AGENTIC": AGENTIC_RELEASE_IMAGE,
        "SRC_AGENTIC": f"{AGENTIC_REPOSITORY}@{DIGEST}",
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "RUNNER_TEMP": str(runner_temp),
    }
    result = _bash(_script(REBAKE_STEP), work, {**base, **env}, bin_dir)
    crane_calls = calls.read_text().splitlines() if calls.exists() else []
    return result, crane_calls, {p.stem: p for p in layers.glob("*.tar")}


def _layer(layers, image):
    return tarfile.open(layers[image.replace("/", "_").replace(":", "_")])


def _baked(layer):
    return json.load(layer.extractfile(CATALOGUE_PATH))


INDEX = {
    "manifests": [
        {
            "digest": "sha256:" + "1" * 64,
            "platform": {"architecture": "amd64", "os": "linux"},
        },
        {
            "digest": "sha256:" + "2" * 64,
            "platform": {"architecture": "unknown", "os": "unknown"},
        },
    ]
}
SINGLE_IMAGE = {"schemaVersion": 2, "config": {}, "layers": []}


def test_rebake_works_in_the_runner_temp_folder_only():
    """A fixed /tmp path would be shared with whatever else runs on the machine."""
    assert "/tmp" not in _script(REBAKE_STEP)


def test_dry_run_builds_the_catalogue_and_appends_nothing(tmp_path):
    result, crane_calls, layers = _rebake(tmp_path, manifest=INDEX, dry_run="true")
    assert result.returncode == 0, result.stdout + result.stderr
    assert crane_calls == [] and layers == {}
    assert f"would append it to {VLLM_RELEASE}" in result.stdout
    assert f"would append it to {AGENTIC_RELEASE_IMAGE}" in result.stdout
    # The file of the agentic-models image is built in a dry run as well.
    assert f"catalogue of {AGENTIC_RELEASE_IMAGE}: 1 entry" in result.stdout


def test_release_without_either_image_has_nothing_to_rebake(tmp_path):
    result, crane_calls, _ = _rebake(
        tmp_path, manifest=INDEX, DST_VLLM="None", DST_AGENTIC="None"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert crane_calls == []
    assert "No vLLM image published this release" in result.stdout
    assert "No agentic-models image published this release" in result.stdout


def test_both_images_get_the_catalogue_as_a_tree_owned_by_user_1000(tmp_path):
    result, crane_calls, layers = _rebake(tmp_path, manifest=INDEX)
    assert result.returncode == 0, result.stdout + result.stderr
    appends = [c for c in crane_calls if c.startswith("append")]
    assert len(appends) == 2
    # The index's amd64 image is the base: crane append needs a single image.
    assert all(f"@sha256:{'1' * 64}" in c for c in appends)

    for image in (VLLM_RELEASE, AGENTIC_RELEASE_IMAGE):
        layer = _layer(layers, image)
        # Every folder on the path is in the layer, with the owner the image gives
        # it. A layer that left one out would hand that folder to root.
        assert layer.getnames() == [
            "home",
            "home/container_app_user",
            "home/container_app_user/model_specs",
            CATALOGUE_PATH,
        ], image
        assert {(m.uid, m.gid) for m in layer.getmembers()} == {(1000, 1000)}, image
        assert all(m.isdir() for m in layer.getmembers()[:3]), image


def test_agentic_models_image_gets_only_the_entries_that_name_it(tmp_path):
    result, _, layers = _rebake(tmp_path, manifest=INDEX)
    assert result.returncode == 0, result.stdout + result.stderr

    # The image built from this repository: the whole catalogue, as before.
    assert _baked(_layer(layers, VLLM_RELEASE)) == GENERATED_CATALOGUE

    # The agentic-models image: its own entry only, so --model and --tt-device
    # alone start gemma4-12b-qb2 there, not the default tt-transformers.
    own = _baked(_layer(layers, AGENTIC_RELEASE_IMAGE))
    assert own["release_version"] == "0.28.0"
    assert list(own["model_specs"][GEMMA]["P300X2"]["vLLM"]) == ["gemma4_12b_qb2"]


@pytest.mark.parametrize("dry_run", ["true", "false"])
def test_catalogue_without_an_entry_for_the_agentic_models_image_stops_the_step(
    tmp_path, dry_run
):
    only_built = json.loads(json.dumps(GENERATED_CATALOGUE))
    del only_built["model_specs"][GEMMA]["P300X2"]["vLLM"]["gemma4_12b_qb2"]
    result, crane_calls, layers = _rebake(
        tmp_path, manifest=INDEX, dry_run=dry_run, catalogue=only_built
    )
    assert result.returncode != 0
    assert "no entry of the catalogue names the image" in result.stderr
    assert AGENTIC_RELEASE_IMAGE.replace("/", "_").replace(":", "_") not in layers


@pytest.mark.parametrize("dry_run", ["true", "false"])
def test_file_that_lacks_a_released_entry_of_the_image_stops_the_step(
    tmp_path, dry_run
):
    """Checked before the file goes into the image, so a dry run finds it too. Here
    the release publishes a second entry on the agentic-models image that its file
    does not hold."""
    k2 = "IFM/K2-Horizon-MoVA-36B-A4B"
    published = json.loads(json.dumps(GENERATED_CATALOGUE))
    published["model_specs"][k2] = {
        "P300X2": {
            "vLLM": {
                "k2_horizon_mova_qb2": _catalogue_leaf(
                    "k2-horizon-mova-qb2", AGENTIC_RELEASE_IMAGE, True
                )
            }
        }
    }
    result, crane_calls, layers = _rebake(
        tmp_path, manifest=INDEX, dry_run=dry_run, published=published
    )
    assert result.returncode != 0
    assert f"::error::{k2} on P300X2" in result.stdout
    assert AGENTIC_RELEASE_IMAGE.replace("/", "_").replace(":", "_") not in layers


@pytest.mark.parametrize("image", [VLLM_RELEASE, AGENTIC_RELEASE_IMAGE])
def test_published_image_that_cannot_be_read_stops_the_release(tmp_path, image):
    """A release name is set only for an image the copy step published, so it must be
    there. Skipping would release the image with the catalogue it was built with:
    the previous release's in the vLLM image, none in the agentic-models image."""
    result, crane_calls, layers = _rebake(
        tmp_path, manifest=INDEX, FAKE_CRANE_UNREADABLE=image
    )
    assert result.returncode != 0
    assert "::error::" in result.stdout and image in result.stdout
    assert not [c for c in crane_calls if c.startswith("append") and image in c]


def test_retry_whose_list_ships_no_vllm_model_leaves_the_vllm_image_alone(tmp_path):
    """Run 1 of 0.28.0 copied and re-baked the vLLM image, then failed before the tag.
    Run 2, same version and commits, lists a media model only. Run 1's vLLM image is
    still in the registry under the same name: run 2 neither changes nor reads it."""
    (tmp_path / "map").mkdir()
    plan = _map_images(tmp_path / "map", RELEASE_FAMS="media", SRC_MEDIA=MEDIA_DEV)
    images = {
        "DST_VLLM": plan["vllm_dest"],
        "SRC_VLLM": plan["vllm_source"],
        "DST_AGENTIC": plan["agentic_dest"],
        "SRC_AGENTIC": plan["agentic_source"],
    }

    # The registry answers for every name, run 1's vLLM image included.
    (tmp_path / "rebake").mkdir()
    result, crane_calls, layers = _rebake(tmp_path / "rebake", manifest=INDEX, **images)
    assert result.returncode == 0, result.stdout + result.stderr
    assert crane_calls == [] and layers == {}
    assert "No vLLM image published this release" in result.stdout

    (tmp_path / "verify").mkdir()
    result = _verify(tmp_path / "verify", "", **images)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "nothing to verify" in result.stdout
    assert not (tmp_path / "verify" / "crane_calls").exists()


VERIFY_STEP = "Verify published vLLM image resolves every spec pinned to it"


def _verify(tmp_path, unreadable, **env):
    """Run the verification against a registry that does not answer for `unreadable`."""
    calls = tmp_path / "crane_calls"
    bin_dir = _fake_bin(
        tmp_path,
        crane=f"""echo "$*" >> "{calls}"
case " {unreadable} " in *" $2 "*) echo "MANIFEST_UNKNOWN" >&2; exit 1 ;; esac
echo "the test reads no image that the registry answers for" >&2
exit 64
""",
    )
    base = {
        "RELEASE_VERSION": "0.28.0",
        "DST_VLLM": VLLM_RELEASE,
        "DST_AGENTIC": AGENTIC_RELEASE_IMAGE,
    }
    return _bash(_script(VERIFY_STEP), tmp_path, {**base, **env}, bin_dir)


def _gzipped_layer(catalogue):
    """A layer as the registry serves it: a gzipped tar with the catalogue file."""
    raw = json.dumps(catalogue).encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as layer:
        member = tarfile.TarInfo(CATALOGUE_PATH)
        member.size = len(raw)
        layer.addfile(member, io.BytesIO(raw))
    return buffer.getvalue()


def _verify_files(tmp_path, carried, published=GENERATED_CATALOGUE):
    """Run the verification against a registry whose images carry `carried`
    (image -> the catalogue file in its top layer)."""
    work = tmp_path / "work"
    work.mkdir()
    _real_script(work, "agentic_models.py")
    (work / "release_model_spec.json").write_text(json.dumps(published))
    registry = tmp_path / "registry"
    registry.mkdir()
    layer_digest = "sha256:" + "e" * 64
    for image, catalogue in carried.items():
        manifest = {
            "schemaVersion": 2,
            "layers": [{"digest": layer_digest, "size": 900}],
        }
        key = image.replace("/", "_").replace(":", "_")
        (registry / f"{key}.manifest").write_text(json.dumps(manifest))
        blob = f"{image.rsplit(':', 1)[0]}@{layer_digest}"
        key = blob.replace("/", "_").replace(":", "_").replace("@", "_")
        (registry / f"{key}.blob").write_bytes(_gzipped_layer(catalogue))
    bin_dir = _fake_bin(
        tmp_path,
        crane=f"""key=$(echo "$2" | tr '/:@' '___')
case "$1" in
  manifest) cat "{registry}/$key.manifest" ;;
  blob) cat "{registry}/$key.blob" ;;
  *) exit 64 ;;
esac
""",
    )
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir()
    env = {
        "RELEASE_VERSION": "0.28.0",
        "RUNNER_TEMP": str(runner_temp),
        "DST_VLLM": VLLM_RELEASE if VLLM_RELEASE in carried else "None",
        "DST_AGENTIC": (
            AGENTIC_RELEASE_IMAGE if AGENTIC_RELEASE_IMAGE in carried else "None"
        ),
    }
    return _bash(_script(VERIFY_STEP), work, env, bin_dir)


# The file the re-bake gives the agentic-models image: only its own entry.
OWN_CATALOGUE = {
    "release_version": "0.28.0",
    "model_specs": {
        GEMMA: {
            "P300X2": {
                "vLLM": {
                    "gemma4_12b_qb2": _catalogue_leaf(
                        "gemma4-12b-qb2", AGENTIC_RELEASE_IMAGE, False
                    )
                }
            }
        }
    },
}


def test_verification_passes_images_that_start_what_the_release_publishes(tmp_path):
    result = _verify_files(
        tmp_path,
        {VLLM_RELEASE: GENERATED_CATALOGUE, AGENTIC_RELEASE_IMAGE: OWN_CATALOGUE},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"OK - {VLLM_RELEASE}" in result.stdout
    assert f"OK - {AGENTIC_RELEASE_IMAGE}" in result.stdout
    # The re-bake gave the warnings already; the verification gives errors only.
    assert "::warning::" not in result.stdout


@pytest.mark.parametrize(
    "carried",
    [
        # The case of the review: gemma-4-12B-it on P300X2, with tt-transformers only.
        {
            "release_version": "0.28.0",
            "model_specs": {
                GEMMA: {
                    "P300X2": {
                        "vLLM": {
                            "tt_transformers": _catalogue_leaf(
                                "tt-transformers", VLLM_RELEASE, True
                            )
                        }
                    }
                }
            },
        },
        # The whole catalogue: gemma4-12b-qb2 is in it, but the default is tt-transformers.
        GENERATED_CATALOGUE,
    ],
    ids=["other-implementation-only", "whole-catalogue"],
)
def test_verification_stops_an_image_that_would_start_another_implementation(
    tmp_path, carried
):
    """The model and the device are in both files, which was all the gate checked. The
    agentic-models image would start tt-transformers, not gemma4-12b-qb2."""
    result = _verify_files(tmp_path, {AGENTIC_RELEASE_IMAGE: carried})
    assert result.returncode != 0
    assert f"::error::{GEMMA} on P300X2" in result.stdout
    assert "tt-transformers" in result.stdout
    assert f"OK - {AGENTIC_RELEASE_IMAGE}" not in result.stdout


@pytest.mark.parametrize(
    "published",
    [
        {"DST_VLLM": VLLM_RELEASE, "DST_AGENTIC": "None"},
        {"DST_VLLM": "None", "DST_AGENTIC": AGENTIC_RELEASE_IMAGE},
    ],
)
def test_verification_never_skips_a_published_image(tmp_path, published):
    """A release name is set only for an image this release published. If it cannot
    be read, the release has an image nobody checked."""
    image = next(name for name in published.values() if name != "None")
    result = _verify(tmp_path, image, **published)
    assert result.returncode != 0
    assert "::error::" in result.stdout and image in result.stdout
    assert "nothing to verify" not in result.stdout


def test_image_pushed_as_a_single_manifest_is_its_own_base(tmp_path):
    result, crane_calls, _ = _rebake(tmp_path, manifest=SINGLE_IMAGE, DST_VLLM="None")
    assert result.returncode == 0, result.stdout + result.stderr
    (append,) = [c for c in crane_calls if c.startswith("append")]
    assert f"@sha256:{'d' * 64}" in append


# --- post-release branch ----------------------------------------------------------------------


def _git(cwd, *args):
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=cwd,
        env=_environment(),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _config_text(image, models):
    return (
        '{\n    "agentic_image": "'
        + image
        + '",\n    "models": '
        + json.dumps(models)
        + "\n}\n"
    )


def test_post_release_branch_gets_the_whole_configuration_and_keeps_the_empty_list_of_main(
    tmp_path,
):
    """The configuration travels to main as one file, the image line included: main
    then names the image the release published, and a line that differed on main
    is a changed line in the post-release pull request."""
    EMPTY_LIST = (
        'schema: tt-inference-server/release-input/1\nversion: ""\nmodels: []\n'
    )
    origin = tmp_path / "origin"
    config = origin / ".github" / "workflows" / "models-ci-config.json"
    (origin / "scripts" / "release").mkdir(parents=True)
    config.parent.mkdir(parents=True)
    _git(origin, "init", "-q", "-b", "main")

    # main: another image than the released one, the old version, the empty list.
    config.write_text(_config_text(NEWER_AGENTIC_IMAGE, {"on-main": {}}))
    (origin / "VERSION").write_text("0.27.0\n")
    (origin / "scripts" / "release" / "release_input.yaml").write_text(EMPTY_LIST)
    (origin / "scripts" / "release" / "create_post_release_pr.py").write_text(
        "# main\n"
    )
    _git(origin, "add", ".")
    _git(origin, "commit", "-q", "-m", "main")

    # stable: the released image, the bumped version, the filled list.
    _git(origin, "checkout", "-q", "-b", "stable")
    released_config = _config_text(AGENTIC_IMAGE, {"released-on-stable": {}})
    config.write_text(released_config)
    (origin / "VERSION").write_text("0.28.0\n")
    (origin / "scripts" / "release" / "release_input.yaml").write_text(
        EMPTY_LIST.replace('""', '"0.28.0"')
    )
    (origin / "scripts" / "release" / "create_post_release_pr.py").write_text(
        "# stable\n"
    )
    _git(origin, "commit", "-q", "-am", "stable")

    # The clone holds no release script but the pull request one: the step copies
    # files and calls none.
    work = tmp_path / "work"
    _git(tmp_path, "clone", "-q", "--branch", "stable", origin.as_uri(), str(work))
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir()
    github_env = tmp_path / "github_env"

    result = _bash(
        _script("Post-release: branch from main + carry VERSION/config"),
        work,
        {
            "SRC_REF": "stable",
            "RELEASE_VERSION": "0.28.0",
            "POST_RELEASE_SUFFIX": "",
            "RUNNER_TEMP": str(runner_temp),
            "GITHUB_ENV": str(github_env),
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert _git(work, "rev-parse", "--abbrev-ref", "HEAD") == "post-release-v0.28.0"
    assert _key_values(github_env)["POST_RELEASE_BRANCH"] == "post-release-v0.28.0"
    # Carried from stable: the version and the configuration, byte for byte.
    assert (work / "VERSION").read_text() == "0.28.0\n"
    carried = work / ".github" / "workflows" / "models-ci-config.json"
    assert carried.read_text() == released_config
    assert json.loads(carried.read_text())["agentic_image"] == AGENTIC_IMAGE
    # Not carried: the list. main keeps the empty one.
    assert (
        work / "scripts" / "release" / "release_input.yaml"
    ).read_text() == EMPTY_LIST


# --- guards that run before anything is published --------------------------------------------

MAIN_GUARD = "Guard: main can finish this release"
USER_GUARD = "Guard: the agentic-models image runs as user id 1000"


def _step_index(name):
    return [s.get("name") for s in _steps()].index(name)


def test_guards_come_before_the_steps_they_protect():
    assert _step_index(MAIN_GUARD) < _step_index("Step 1 — promote dev specs to prod")
    assert _step_index(USER_GUARD) < _step_index("crane copy (publish release images)")
    step = _step(USER_GUARD)
    # Only when the release publishes that image; a dry run checks it as well.
    assert step["if"] == "steps.image-mapping.outputs.agentic_source != 'None'"
    assert step["env"] == {
        "SRC_AGENTIC": "${{ steps.image-mapping.outputs.agentic_source }}"
    }


PROMOTION_FLAGS = ("--release-input", "--agentic-image", "--agentic-code-revision")


def _main_guard(
    tmp_path,
    *,
    main_scripts=("release_input.py", "agentic_models.py"),
    main_image=NEWER_AGENTIC_IMAGE,
    main_promotion_flags=PROMOTION_FLAGS,
):
    """Run the guard in a clone of `stable` whose origin has the given `main`."""
    origin = tmp_path / "origin"
    config = origin / ".github" / "workflows" / "models-ci-config.json"
    (origin / "scripts" / "release").mkdir(parents=True)
    config.parent.mkdir(parents=True)
    _git(origin, "init", "-q", "-b", "main")
    config.write_text(_config_text(main_image, {"on-main": {}}))
    for name in main_scripts:
        (origin / "scripts" / "release" / name).write_text("# main\n")
    (origin / "scripts" / "release" / "promote_dev_spec_to_prod.py").write_text(
        "".join(f'parser.add_argument("{flag}")\n' for flag in main_promotion_flags)
    )
    _git(origin, "add", ".")
    _git(origin, "commit", "-q", "-m", "main")

    _git(origin, "checkout", "-q", "-b", "stable")
    config.write_text(_config_text(AGENTIC_IMAGE, {"released-on-stable": {}}))
    _git(origin, "add", ".")
    _git(origin, "commit", "-q", "-m", "stable")

    work = tmp_path / "work"
    _git(tmp_path, "clone", "-q", "--branch", "stable", origin.as_uri(), str(work))
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir()
    result = _bash(_script(MAIN_GUARD), work, {"RUNNER_TEMP": str(runner_temp)})
    return result, work


def test_main_that_has_the_release_scripts_lets_the_release_start(tmp_path):
    result, work = _main_guard(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    # The guard only reads main: the checkout is as it was.
    assert _git(work, "rev-parse", "--abbrev-ref", "HEAD") == "stable"
    assert _git(work, "status", "--porcelain") == ""


def test_main_without_the_release_scripts_stops_the_release_at_the_start(tmp_path):
    """Else the job would fail on main's scripts after the images are published."""
    result, _ = _main_guard(tmp_path, main_scripts=("agentic_models.py",))
    assert result.returncode != 0
    assert (
        "::error::main does not have scripts/release/release_input.py" in result.stdout
    )


@pytest.mark.parametrize("unknown", PROMOTION_FLAGS)
def test_main_whose_promotion_lacks_a_flag_stops_the_release_at_the_start(
    tmp_path, unknown
):
    """The post-release step runs main's promotion with these flags, after the images
    are published. A main that does not know one of them would fail there."""
    flags = tuple(flag for flag in PROMOTION_FLAGS if flag != unknown)
    result, _ = _main_guard(tmp_path, main_promotion_flags=flags)
    assert result.returncode != 0
    assert "::error::" in result.stdout and unknown in result.stdout


def test_guard_asks_nothing_of_the_image_line_of_main(tmp_path):
    """The post-release branch gets the configuration of the release branch whole,
    so whatever main's line says is replaced and cannot stop a release."""
    result, _ = _main_guard(tmp_path, main_image=f"{AGENTIC_REPOSITORY}:latest")
    assert result.returncode == 0, result.stdout + result.stderr
    # It does not even take a copy of main's configuration.
    assert list((tmp_path / "runner_temp").iterdir()) == []


def _user_guard(tmp_path, uid=1000, created_by=None):
    work = tmp_path / "work"
    _real_script(work, "agentic_models.py")
    # The image configuration as `crane config` prints it; BuildKit records the
    # build argument the useradd command of the agentic-models Dockerfile saw.
    if created_by is None:
        created_by = (
            f"RUN |1 CONTAINER_APP_UID={uid} /bin/sh -c "
            "useradd -u ${CONTAINER_APP_UID} -s /bin/bash -m "
            "-d /home/container_app_user container_app_user # buildkit"
        )
    config = tmp_path / "image_config.json"
    config.write_text(json.dumps({"history": [{"created_by": created_by}]}))
    calls = tmp_path / "crane_calls"
    bin_dir = _fake_bin(tmp_path, crane=f'echo "$*" >> "{calls}"\ncat "{config}"\n')
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir()
    result = _bash(
        _script(USER_GUARD),
        work,
        {
            "SRC_AGENTIC": f"{AGENTIC_REPOSITORY}@{DIGEST}",
            "RUNNER_TEMP": str(runner_temp),
        },
        bin_dir,
    )
    return result, calls.read_text().splitlines()


def test_image_built_with_user_1000_passes_the_guard(tmp_path):
    result, calls = _user_guard(tmp_path, 1000)
    assert result.returncode == 0, result.stdout + result.stderr
    # The configuration of the digest the run tested; no layer is read.
    assert calls == [f"config {AGENTIC_REPOSITORY}@{DIGEST}"]


def test_image_built_with_another_user_stops_before_anything_is_published(tmp_path):
    result, _ = _user_guard(tmp_path, 1001)
    assert result.returncode != 0
    assert "::error::" in result.stderr and "1001" in result.stderr


def test_image_whose_history_does_not_state_the_user_stops_before_anything_is_published(
    tmp_path,
):
    """useradd without -u: the system picks the id, and the history does not say which."""
    result, _ = _user_guard(
        tmp_path, created_by="RUN /bin/sh -c useradd -m container_app_user # buildkit"
    )
    assert result.returncode != 0
    assert "::error::" in result.stderr and "does not say" in result.stderr


# --- validation against the tt-shield run -------------------------------------------------


def _validate(tmp_path, *, code_commit=IMAGE_CODE_COMMIT, **env):
    """Run the step with a stand-in for resolve_release_source_images.py.

    The stand-in records its arguments and, asked to (--json-out), writes the report
    of a run whose agentic-models image names `code_commit`.
    """
    work = tmp_path / "work"
    (work / "scripts" / "release").mkdir(parents=True)
    recorded = tmp_path / "args.json"
    report = {"detail": {"agentic": {"agentic_models_commit": code_commit}}}
    (work / "scripts" / "release" / "resolve_release_source_images.py").write_text(
        "import json, sys\n"
        f"json.dump(sys.argv[1:], open({str(recorded)!r}, 'w'))\n"
        "if '--json-out' in sys.argv:\n"
        "    path = sys.argv[sys.argv.index('--json-out') + 1]\n"
        f"    json.dump({report!r}, open(path, 'w'))\n"
    )
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir()
    github_env = tmp_path / "github_env"
    base = {
        "TT_SHIELD_RUN_ID": "46884364953",
        "TT_METAL_COMMIT": "",
        "VLLM_COMMIT": "",
        "AGENTIC_IMAGE": "",
        "DRY_RUN": "false",
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_ENV": str(github_env),
    }
    result = _bash(
        _script("Validate input commits against the tt-shield run"),
        work,
        {**base, **env},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    args = json.loads(recorded.read_text())
    return args, _key_values(github_env), result, runner_temp


def _validate_args(tmp_path, **env):
    """The arguments the step gives resolve_release_source_images.py."""
    return _validate(tmp_path, **env)[0]


def test_standard_only_release_validates_the_typed_commits_as_before(tmp_path):
    args = _validate_args(tmp_path, TT_METAL_COMMIT="a" * 40, VLLM_COMMIT="b" * 7)
    assert args == [
        "--run-id",
        "46884364953",
        "--expect",
        f"ttm={'a' * 40},vllm={'b' * 7}",
    ]


def test_release_with_an_agentic_models_entry_also_checks_the_tested_image(tmp_path):
    args, _, _, runner_temp = _validate(tmp_path, AGENTIC_IMAGE=AGENTIC_IMAGE)
    assert args == [
        "--run-id",
        "46884364953",
        "--expect",
        "ttm=,vllm=",
        "--expect-agentic-image",
        AGENTIC_IMAGE,
        # What the check read is kept: the promotion needs one value of it.
        "--json-out",
        str(runner_temp / "tested_images.json"),
    ]


def test_code_commit_of_the_tested_image_is_handed_to_the_promotions(tmp_path):
    """The image tag does not name the agentic-models commit; the run read it from
    the image. The entries served from the image get it for their code links."""
    _, env, result, _ = _validate(tmp_path, AGENTIC_IMAGE=AGENTIC_IMAGE)
    assert env == {"AGENTIC_CODE_REVISION": IMAGE_CODE_COMMIT}
    assert "::warning::" not in result.stdout


def test_image_that_names_no_code_commit_only_warns(tmp_path):
    """An image without the label is released all the same; its entries link at the
    revision the catalogue names for their implementation."""
    _, env, result, _ = _validate(
        tmp_path, AGENTIC_IMAGE=AGENTIC_IMAGE, code_commit=None
    )
    assert env == {"AGENTIC_CODE_REVISION": ""}
    assert "::warning::" in result.stdout
    assert "com.tenstorrent.agentic-models.revision" in result.stdout


def test_standard_only_release_asks_for_no_code_commit(tmp_path):
    args, env, result, _ = _validate(tmp_path, TT_METAL_COMMIT="a" * 40)
    assert "--json-out" not in args
    assert env == {"AGENTIC_CODE_REVISION": ""}
    assert "::warning::" not in result.stdout


def test_dry_run_validates_the_tested_image_as_a_real_release_does(tmp_path):
    """tt-shield tests the image as it is, so there is no comparison of its server
    code for a dry run to excuse."""
    real = _validate_args(tmp_path, AGENTIC_IMAGE=AGENTIC_IMAGE)
    dry = _validate_args(tmp_path / "dry", AGENTIC_IMAGE=AGENTIC_IMAGE, DRY_RUN="true")
    # The last argument is a file in the runner's own temp folder.
    assert dry[:-1] == real[:-1]
    assert dry[-2] == real[-2] == "--json-out"


# --- the images the tt-shield run gives ---------------------------------------------------


def _resolve_source_images(tmp_path, **agentic):
    """Run the step on what resolve_release_source_images.py --json would print."""
    work = tmp_path / "work"
    (work / "scripts" / "release").mkdir(parents=True)
    detail = {
        "image": None,
        "build_job": None,
        "job_id": None,
        "conclusion": None,
        "log_fetch_error": None,
        "digest": None,
        "tt_inference_server_commit": None,
        "agentic_models_commit": None,
        **agentic,
    }
    report = {
        "run_id": "46884364953",
        "repo": "tenstorrent/tt-shield",
        "images": {
            "vllm": VLLM_DEV,
            "media": None,
            "forge": None,
            "agentic": detail["image"],
        },
        "detail": {"agentic": detail},
    }
    (work / "scripts" / "release" / "resolve_release_source_images.py").write_text(
        f"print({json.dumps(report)!r})\n"
    )
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir()
    output, summary = tmp_path / "github_output", tmp_path / "summary"
    result = _bash(
        _script("Resolve source docker images (vllm/media/forge/agentic)"),
        work,
        {
            "TT_SHIELD_RUN_ID": "46884364953",
            "RUNNER_TEMP": str(runner_temp),
            "GITHUB_OUTPUT": str(output),
            "GITHUB_STEP_SUMMARY": str(summary),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return _key_values(output), summary.read_text()


def test_release_summary_names_the_server_code_inside_the_agentic_models_image(
    tmp_path,
):
    """A record only: the run tested the image with that code, and it is published with it."""
    out, summary = _resolve_source_images(
        tmp_path,
        image=AGENTIC_IMAGE,
        digest=DIGEST,
        tt_inference_server_commit=SERVER_CODE_COMMIT,
    )
    assert out == {
        "vllm": VLLM_DEV,
        "media": "None",
        "forge": "None",
        "agentic": AGENTIC_IMAGE,
        "agentic_digest": DIGEST,
    }
    assert f"`{DIGEST}`" in summary
    assert f"tt-inference-server `{SERVER_CODE_COMMIT}`" in summary


def test_release_summary_names_the_code_commit_the_links_use(tmp_path):
    _, summary = _resolve_source_images(
        tmp_path,
        image=AGENTIC_IMAGE,
        digest=DIGEST,
        agentic_models_commit=IMAGE_CODE_COMMIT,
    )
    assert f"agentic-models `{IMAGE_CODE_COMMIT}`" in summary
    assert "code links" in summary


@pytest.mark.parametrize(
    "agentic",
    [{}, {"image": AGENTIC_IMAGE, "digest": DIGEST}],
    ids=["no agentic-models image", "image without the label"],
)
def test_release_summary_says_nothing_of_a_server_code_commit_it_does_not_know(
    tmp_path, agentic
):
    out, summary = _resolve_source_images(tmp_path, **agentic)
    assert out["agentic"] == (agentic.get("image") or "None")
    assert "Server code" not in summary
    assert "code links" not in summary
