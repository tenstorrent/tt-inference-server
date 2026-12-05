# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Promotion with a release input list, and the pins of agentic-models entries.

An entry built from this repository is pinned to the commits typed for the release.
An entry served from the agentic-models image is pinned to the commits in the tag
of the image models-ci-config.json names, so nobody types them.
"""

import json
import textwrap

import pytest
import yaml

from scripts.release.agentic_models import (
    AGENTIC_IMAGE_REPOSITORY,
    agentic_release_image,
    parse_agentic_image,
)
from scripts.release.promote_dev_spec_to_prod import main, promote
from scripts.release.release_input import parse_release_input
from scripts.release.release_scope import load_prod_leaves
from workflows.model_spec import MODEL_SPEC_CATALOG_FILES

TT_METAL = "37178622051a06321789c9962d1c4b9b753a8131"
IMAGE = f"{AGENTIC_IMAGE_REPOSITORY}:0.26.1-{TT_METAL}-f6fe76b-266522477843083"
NEWER_TT_METAL = "58afa8579450ba8afd6df45d05ad01b2860cd32b"
NEWER_IMAGE = f"{AGENTIC_IMAGE_REPOSITORY}:0.26.1-{NEWER_TT_METAL}-abc1234-99"

GEMMA = "google/gemma-4-12B-it"
BUILT = (GEMMA, "P300X2", "vLLM", "tt_transformers")
AGENTIC = (GEMMA, "P300X2", "vLLM", "gemma4_12b_qb2")
OTHER = ("org/other-model", "N150", "vLLM", "tt_transformers")

DEV_LLM = """
    templates:
    - weights: [google/gemma-4-12B-it]
      impl: tt_transformers
      inference_engine: VLLM
      device_model_specs:
        - {device: P300X2, max_concurrency: 32, max_context: 131072, default_impl: true}
    - weights: [google/gemma-4-12B-it]
      impl: gemma4_12b_qb2
      inference_engine: VLLM
      device_model_specs:
        - {device: P300X2, max_concurrency: 32, max_context: 262144, default_impl: false}
    - weights: [org/other-model]
      impl: tt_transformers
      inference_engine: VLLM
      device_model_specs:
        - {device: N150, max_concurrency: 1, max_context: 2048, default_impl: true}
"""

PROD_LLM = """
    templates:
    - weights: [org/other-model]
      impl: tt_transformers
      inference_engine: VLLM
      version: "0.5.0"
      tt_metal_commit: old-metal
      vllm_commit: old-vllm
      device_model_specs:
        - {device: N150, max_concurrency: 1, max_context: 1024, default_impl: true}
"""

MODELS = {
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
    "org/other-model": {
        "inference_engine": "vLLM",
        "ci": {"release": {"devices": ["N150"]}},
    },
}

AGENTIC_ENTRY = {
    "model": GEMMA,
    "engine": "vLLM",
    "impl": "gemma4-12b-qb2",
    "devices": ["P300X2"],
}
BUILT_ENTRY = {"model": GEMMA, "engine": "vLLM", "devices": ["P300X2"]}
TYPED = {"tt_metal_commit": "typed-metal", "vllm_commit": "typed-vllm"}


@pytest.fixture
def repo(tmp_path):
    dev_dir, prod_dir = tmp_path / "dev", tmp_path / "prod"
    dev_dir.mkdir()
    prod_dir.mkdir()
    for filename in MODEL_SPEC_CATALOG_FILES:
        (dev_dir / filename).write_text("templates: []\n")
        (prod_dir / filename).write_text("templates: []\n")
    (dev_dir / "llm.yaml").write_text(textwrap.dedent(DEV_LLM))
    (prod_dir / "llm.yaml").write_text(textwrap.dedent(PROD_LLM))
    return tmp_path, dev_dir, prod_dir


def _ci(tmp_path, *, image=IMAGE, models=MODELS):
    config = {"models": models}
    if image:
        config = {"agentic_image": image, **config}
    path = tmp_path / "ci.json"
    path.write_text(json.dumps(config))
    return path


def _list(*entries, version="0.28.0"):
    return parse_release_input(
        {
            "schema": "tt-inference-server/release-input/1",
            "version": version,
            "models": list(entries),
        }
    )


def _pins(prod_dir):
    return {
        identity: (leaf.pin.version, leaf.pin.tt_metal_commit, leaf.pin.vllm_commit)
        for identity, leaf in load_prod_leaves(prod_dir).items()
    }


def test_agentic_only_release_needs_no_typed_commit(repo):
    tmp_path, dev_dir, prod_dir = repo

    report = promote(
        _ci(tmp_path),
        dev_dir,
        prod_dir,
        version="0.28.0",
        release_input=_list(AGENTIC_ENTRY),
    )

    assert report["actions"] == {AGENTIC: "added"}
    assert _pins(prod_dir) == {
        AGENTIC: ("0.28.0", TT_METAL, "f6fe76b"),
        OTHER: ("0.5.0", "old-metal", "old-vllm"),
    }


def test_released_agentic_leaf_names_the_image_the_release_copies(repo):
    tmp_path, dev_dir, prod_dir = repo
    promote(
        _ci(tmp_path),
        dev_dir,
        prod_dir,
        version="0.28.0",
        release_input=_list(AGENTIC_ENTRY),
    )

    leaf = load_prod_leaves(prod_dir)[AGENTIC]
    assert leaf.pin.docker_image == agentic_release_image(
        "0.28.0", parse_agentic_image(IMAGE)
    )
    assert leaf.pin.docker_image == (
        "ghcr.io/tenstorrent/tt-inference-server/agentic-models-vllm-server:"
        "0.28.0-37178622051a-f6fe76b"
    )


def test_release_with_both_kinds_pins_each_from_its_own_source(repo):
    tmp_path, dev_dir, prod_dir = repo

    report = promote(
        _ci(tmp_path),
        dev_dir,
        prod_dir,
        version="0.28.0",
        release_input=_list(AGENTIC_ENTRY, BUILT_ENTRY),
        **TYPED,
    )

    assert report["actions"] == {BUILT: "added", AGENTIC: "added"}
    pins = _pins(prod_dir)
    assert pins[BUILT] == ("0.28.0", "typed-metal", "typed-vllm")
    assert pins[AGENTIC] == ("0.28.0", TT_METAL, "f6fe76b")
    built_image = load_prod_leaves(prod_dir)[BUILT].pin.docker_image
    assert "vllm-tt-metal-src-release" in built_image


def test_standard_only_release_leaves_the_agentic_candidate_alone(repo):
    tmp_path, dev_dir, prod_dir = repo

    report = promote(
        _ci(tmp_path),
        dev_dir,
        prod_dir,
        version="0.28.0",
        release_input=_list(BUILT_ENTRY),
        **TYPED,
    )

    assert report["actions"] == {BUILT: "added"}
    assert AGENTIC not in _pins(prod_dir)


def test_candidate_that_is_not_listed_keeps_the_pins_of_its_last_release(repo):
    """other-model has a release flag, is in prod at 0.5.0 and is not in the list."""
    tmp_path, dev_dir, prod_dir = repo

    report = promote(
        _ci(tmp_path),
        dev_dir,
        prod_dir,
        version="0.28.0",
        release_input=_list(AGENTIC_ENTRY, BUILT_ENTRY),
        **TYPED,
    )

    assert OTHER in report["retained_identities"]
    assert _pins(prod_dir)[OTHER] == ("0.5.0", "old-metal", "old-vllm")


def test_without_a_list_every_candidate_is_promoted_as_before(repo):
    tmp_path, dev_dir, prod_dir = repo

    report = promote(_ci(tmp_path), dev_dir, prod_dir, version="0.28.0", **TYPED)

    assert set(report["actions"]) == {BUILT, AGENTIC, OTHER}
    pins = _pins(prod_dir)
    assert pins[OTHER] == ("0.28.0", "typed-metal", "typed-vllm")
    assert pins[AGENTIC] == ("0.28.0", TT_METAL, "f6fe76b")


@pytest.mark.parametrize("tt_metal_commit", [None, "", "  "])
def test_built_entry_requires_the_typed_tt_metal_commit(repo, tt_metal_commit):
    tmp_path, dev_dir, prod_dir = repo
    before = (prod_dir / "llm.yaml").read_bytes()

    with pytest.raises(ValueError, match="tt_metal_commit"):
        promote(
            _ci(tmp_path),
            dev_dir,
            prod_dir,
            version="0.28.0",
            release_input=_list(AGENTIC_ENTRY, BUILT_ENTRY),
            tt_metal_commit=tt_metal_commit,
            vllm_commit="typed-vllm",
        )

    assert (prod_dir / "llm.yaml").read_bytes() == before


def test_agentic_entry_requires_a_pinned_image(repo):
    tmp_path, dev_dir, prod_dir = repo
    before = (prod_dir / "llm.yaml").read_bytes()

    with pytest.raises(ValueError, match="agentic_image"):
        promote(
            _ci(tmp_path, image=None),
            dev_dir,
            prod_dir,
            version="0.28.0",
            release_input=_list(AGENTIC_ENTRY),
        )

    assert (prod_dir / "llm.yaml").read_bytes() == before


def test_released_image_can_be_named_when_the_config_line_has_moved_on(repo):
    """The post-release branch is cut from main, whose line can name a newer image."""
    tmp_path, dev_dir, prod_dir = repo

    promote(
        _ci(tmp_path, image=NEWER_IMAGE),
        dev_dir,
        prod_dir,
        version="0.28.0",
        release_input=_list(AGENTIC_ENTRY),
        agentic_image=IMAGE,
    )

    assert _pins(prod_dir)[AGENTIC] == ("0.28.0", TT_METAL, "f6fe76b")


def test_named_image_must_be_an_exact_tag(repo):
    tmp_path, dev_dir, prod_dir = repo
    with pytest.raises(ValueError, match="exact tag"):
        promote(
            _ci(tmp_path),
            dev_dir,
            prod_dir,
            version="0.28.0",
            release_input=_list(AGENTIC_ENTRY),
            agentic_image=f"{AGENTIC_IMAGE_REPOSITORY}:stable",
        )


def test_mark_on_an_entry_built_from_this_repository_stops_the_promotion(repo):
    """Its image name comes from the implementation, its pins would come from the tag."""
    tmp_path, dev_dir, prod_dir = repo
    models = json.loads(json.dumps(MODELS))
    models["org/other-model"]["image_source"] = "agentic-models"
    before = (prod_dir / "llm.yaml").read_bytes()

    with pytest.raises(ValueError, match="image_source"):
        promote(
            _ci(tmp_path, models=models), dev_dir, prod_dir, version="0.28.0", **TYPED
        )

    assert (prod_dir / "llm.yaml").read_bytes() == before


def test_agentic_models_entry_without_the_mark_stops_the_promotion(repo):
    tmp_path, dev_dir, prod_dir = repo
    models = json.loads(json.dumps(MODELS))
    del models[GEMMA]["implementations"][1]["image_source"]

    with pytest.raises(ValueError, match="image_source"):
        promote(
            _ci(tmp_path, models=models), dev_dir, prod_dir, version="0.28.0", **TYPED
        )


def test_second_promotion_is_byte_idempotent(repo):
    tmp_path, dev_dir, prod_dir = repo
    kwargs = dict(
        version="0.28.0", release_input=_list(AGENTIC_ENTRY, BUILT_ENTRY), **TYPED
    )
    promote(_ci(tmp_path), dev_dir, prod_dir, **kwargs)
    first = (prod_dir / "llm.yaml").read_bytes()

    report = promote(_ci(tmp_path), dev_dir, prod_dir, **kwargs)

    assert (prod_dir / "llm.yaml").read_bytes() == first
    assert set(report["actions"].values()) == {"unchanged"}


def test_cli_takes_the_list_and_no_commits_for_an_agentic_only_release(repo, capsys):
    tmp_path, dev_dir, prod_dir = repo
    release_input = tmp_path / "release_input.yaml"
    release_input.write_text(
        yaml.safe_dump(
            {
                "schema": "tt-inference-server/release-input/1",
                "version": "0.28.0",
                "models": [AGENTIC_ENTRY],
            }
        )
    )

    code = main(
        [
            "--ci-config",
            str(_ci(tmp_path)),
            "--dev-dir",
            str(dev_dir),
            "--prod-dir",
            str(prod_dir),
            "--version",
            "0.28.0",
            "--release-input",
            str(release_input),
            # The workflow always passes both flags; they are empty for this release.
            "--tt-metal-commit",
            "",
            "--vllm-commit",
            "",
            "--json",
        ]
    )

    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["added_identities"] == [list(AGENTIC)]
    assert _pins(prod_dir)[AGENTIC] == ("0.28.0", TT_METAL, "f6fe76b")


def test_cli_stops_when_the_list_is_for_another_version(repo, capsys):
    tmp_path, dev_dir, prod_dir = repo
    release_input = tmp_path / "release_input.yaml"
    release_input.write_text(
        yaml.safe_dump(
            {
                "schema": "tt-inference-server/release-input/1",
                "version": "0.27.0",
                "models": [AGENTIC_ENTRY],
            }
        )
    )
    before = (prod_dir / "llm.yaml").read_bytes()

    code = main(
        [
            "--ci-config",
            str(_ci(tmp_path)),
            "--dev-dir",
            str(dev_dir),
            "--prod-dir",
            str(prod_dir),
            "--version",
            "0.28.0",
            "--release-input",
            str(release_input),
            "--json",
        ]
    )

    assert code == 2
    assert "another release" in json.loads(capsys.readouterr().out)["error"]
    assert (prod_dir / "llm.yaml").read_bytes() == before
