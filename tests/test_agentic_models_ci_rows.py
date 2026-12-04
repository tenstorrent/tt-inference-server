# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""models-ci-config.json: the rows served from the agentic-models image, and the image it pins."""

import copy
import json
from pathlib import Path

import jsonschema
import pytest

from scripts.release.agentic_models import (
    AGENTIC_IMAGE_KEY,
    AGENTIC_IMAGE_REPOSITORY,
    AGENTIC_MODELS_IMAGE_SOURCE,
    IMAGE_SOURCE_KEY,
    AgenticImage,
    agentic_image_from_ci_config,
    carry_image_line,
    check_agentic_rows,
    parse_agentic_image,
)
from scripts.release.agentic_models import main as cli
from scripts.release.model_spec_resolver import (
    load_dev_model_spec_sources,
)
from workflows.utils import parse_commits_from_docker_image, parse_image_version

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_CONFIG = REPO_ROOT / ".github" / "workflows" / "models-ci-config.json"
CI_SCHEMA = REPO_ROOT / ".github" / "workflows" / "models-ci-config-schema.json"
DEV_CATALOG = REPO_ROOT / "workflows" / "model_specs" / "dev"

TT_METAL = "37178622051a06321789c9962d1c4b9b753a8131"
TAG = f"0.26.1-{TT_METAL}-f6fe76b-266522477843083"
IMAGE = f"{AGENTIC_IMAGE_REPOSITORY}:{TAG}"

GEMMA = "google/gemma-4-12B-it"

# The seven QB2 models of tenstorrent/tt-inference-server#5626 that the catalog
# serves from agentic-models, as the (model, impl) a CI row names them by.
# None: the row names no impl, the model's default (and only) implementation is served.
CATALOG_ROWS = [
    ("Qwen/Qwen3.6-35B-A3B", "qwen36-35b-a3b-qb2"),
    ("ornith-ai/Ornith-1.5-9B", "ornith15-9b-qb2"),
    ("Qwen/Qwen3.6-27B", "qwen36-27b-qb2"),
    ("ornith-ai/Ornith-1.5-35B-A3B", "ornith15-35b-a3b-qb2"),
    ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "nemotron35-lightning-qb2"),
    (GEMMA, "gemma4-12b-qb2"),
    ("IFM/K2-Horizon-MoVA-36B-A4B", None),
]


@pytest.fixture(scope="module")
def ci_config():
    return json.loads(CI_CONFIG.read_text())


@pytest.fixture(scope="module")
def schema():
    return json.loads(CI_SCHEMA.read_text())


@pytest.fixture(scope="module")
def dev_specs():
    return [source.spec for source in load_dev_model_spec_sources(DEV_CATALOG)]


def _row(devices=("P300X2",), **fields):
    return {
        "inference_engine": "vLLM",
        "ci": {"nightly": {"devices": list(devices)}},
        **fields,
    }


# --- the image line ---------------------------------------------------------------


def test_exact_tag_gives_the_pins():
    assert parse_agentic_image(IMAGE) == AgenticImage(
        reference=IMAGE,
        repository=AGENTIC_IMAGE_REPOSITORY,
        tag=TAG,
        version="0.26.1",
        tt_metal_commit=TT_METAL,
        vllm_commit="f6fe76b",
        build_key="266522477843083",
    )


def test_pins_are_the_ones_run_py_reads_from_the_same_tag():
    """run.py --override-docker-image takes the commits from the tag; a release must pin the same."""
    image = parse_agentic_image(IMAGE)
    assert parse_commits_from_docker_image(IMAGE) == (
        image.tt_metal_commit,
        image.vllm_commit,
    )
    assert parse_image_version(IMAGE) == tuple(int(p) for p in image.version.split("."))


@pytest.mark.parametrize(
    "reference",
    [
        pytest.param(f"{AGENTIC_IMAGE_REPOSITORY}:stable", id="moving-tag-stable"),
        pytest.param(f"{AGENTIC_IMAGE_REPOSITORY}:latest", id="moving-tag-latest"),
        pytest.param(AGENTIC_IMAGE_REPOSITORY, id="no-tag"),
        pytest.param(f"{AGENTIC_IMAGE_REPOSITORY}@sha256:{'a' * 64}", id="digest-only"),
        pytest.param(f"{IMAGE}@sha256:{'a' * 64}", id="tag-and-digest"),
        pytest.param(
            f"ghcr.io/tenstorrent/tt-shield/vllm-server:{TAG}", id="another-package"
        ),
        pytest.param(
            f"{AGENTIC_IMAGE_REPOSITORY}:0.26.1-3717862-f6fe76b-266522477843083",
            id="short-tt-metal-commit",
        ),
        pytest.param(
            f"{AGENTIC_IMAGE_REPOSITORY}:0.26.1-{TT_METAL}-f6fe76b-bfb305b8e17e",
            id="hex-build-key",
        ),
        pytest.param(f"{IMAGE}\n", id="trailing-newline"),
        pytest.param("", id="empty"),
        pytest.param(None, id="none"),
    ],
)
def test_anything_but_an_exact_tag_of_the_package_is_rejected(reference):
    with pytest.raises(ValueError, match=AGENTIC_IMAGE_KEY):
        parse_agentic_image(reference)


def test_config_without_the_line_pins_no_image():
    assert agentic_image_from_ci_config({"models": {}}) is None


def test_config_line_is_parsed():
    config = {AGENTIC_IMAGE_KEY: IMAGE, "models": {}}
    assert agentic_image_from_ci_config(config).reference == IMAGE


# --- the schema ---------------------------------------------------------------------


def test_real_config_is_valid(ci_config, schema):
    jsonschema.validate(instance=ci_config, schema=schema)


def test_schema_accepts_the_mark_in_both_row_shapes_and_the_image_line(schema):
    config = {
        AGENTIC_IMAGE_KEY: IMAGE,
        "models": {
            "single": _row(impl="x-qb2", image_source="agentic-models"),
            "multi": {
                "implementations": [
                    _row(),
                    _row(impl="y-qb2", image_source="agentic-models"),
                ]
            },
        },
    }
    jsonschema.validate(instance=config, schema=schema)


@pytest.mark.parametrize("value", ["tt-inference-server", "AGENTIC", "", None, True])
def test_schema_rejects_an_unknown_image_source(schema, value):
    for models in (
        {"m": _row(image_source=value)},
        {"m": {"implementations": [_row(image_source=value)]}},
    ):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(instance={"models": models}, schema=schema)


@pytest.mark.parametrize(
    "reference",
    [
        f"{AGENTIC_IMAGE_REPOSITORY}:stable",
        f"{AGENTIC_IMAGE_REPOSITORY}:latest",
        AGENTIC_IMAGE_REPOSITORY,
        f"{AGENTIC_IMAGE_REPOSITORY}@sha256:{'a' * 64}",
        f"ghcr.io/tenstorrent/tt-shield/vllm-server:{TAG}",
        f"{AGENTIC_IMAGE_REPOSITORY}:0.26.1-{TT_METAL}-f6fe76b-bfb305b8e17e",
        "",
        7,
    ],
)
def test_schema_rejects_an_image_that_is_not_an_exact_tag(schema, reference):
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(
            instance={AGENTIC_IMAGE_KEY: reference, "models": {}}, schema=schema
        )


def test_schema_still_rejects_other_top_level_keys(schema):
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(
            instance={"agentic_images": IMAGE, "models": {}}, schema=schema
        )


# --- the mark, against the catalog ----------------------------------------------------


def test_real_config_marks_exactly_the_agentic_models_rows(ci_config, dev_specs):
    """Against the catalog, not against a list kept here: which rows the config has
    and when they run is the config's business, and a pull request that changes
    only the config does not run these tests."""
    assert check_agentic_rows(ci_config, dev_specs) == []


def test_real_config_pins_an_exact_image(ci_config):
    """A config without marked rows needs no line (check_agentic_rows decides that);
    a line that is there is an exact tag of the package."""
    image = agentic_image_from_ci_config(ci_config)
    assert image is None or image.repository == AGENTIC_IMAGE_REPOSITORY


def _config_with(ci_config, mutate):
    config = copy.deepcopy(ci_config)
    mutate(config)
    return config


def test_agentic_models_row_without_the_mark_is_reported(ci_config, dev_specs):
    # Its own row, so the test does not depend on which rows the config holds.
    unmarked = _config_with(ci_config, lambda c: _set_row(c, GEMMA, "gemma4-12b-qb2"))
    errors = check_agentic_rows(unmarked, dev_specs)
    assert len(errors) == 1
    assert GEMMA in errors[0]
    assert "gemma4-12b-qb2" in errors[0]
    assert f'"{IMAGE_SOURCE_KEY}": "{AGENTIC_MODELS_IMAGE_SOURCE}"' in errors[0]


def _set_row(config, model, impl, **fields):
    """Put one P300X2 nightly row of (model, impl) in place of the row the config has of it."""
    row = _row(**({"impl": impl} if impl else {}), **fields)
    entry = config["models"].get(model)
    if entry is None or ("implementations" not in entry and entry.get("impl") == impl):
        config["models"][model] = row
    elif "implementations" in entry:
        entry["implementations"] = [
            i for i in entry["implementations"] if i.get("impl") != impl
        ] + [row]
    else:
        config["models"][model] = {"implementations": [entry, row]}


@pytest.mark.parametrize("model, impl", CATALOG_ROWS, ids=lambda v: str(v))
def test_row_of_each_agentic_models_impl_needs_the_mark(
    ci_config, dev_specs, model, impl
):
    unmarked = _config_with(ci_config, lambda c: _set_row(c, model, impl))
    errors = check_agentic_rows(unmarked, dev_specs)
    assert len(errors) == 1
    assert model in errors[0]
    assert "add" in errors[0]

    marked = _config_with(
        ci_config, lambda c: _set_row(c, model, impl, image_source="agentic-models")
    )
    assert check_agentic_rows(marked, dev_specs) == []


def test_default_impl_row_without_the_mark_is_reported(ci_config, dev_specs):
    """K2-Horizon-MoVA names no impl: the catalog's default for the device decides."""
    k2 = "IFM/K2-Horizon-MoVA-36B-A4B"
    errors = check_agentic_rows(
        _config_with(ci_config, lambda c: _set_row(c, k2, None)), dev_specs
    )
    assert len(errors) == 1
    assert k2 in errors[0] and "default impl" in errors[0]


def test_mark_on_a_row_built_from_this_repository_is_reported(ci_config, dev_specs):
    def mark_the_tt_metal_impl(config):
        implementations = config["models"]["google/gemma-4-12B-it"]["implementations"]
        default = next(i for i in implementations if "impl" not in i)
        default[IMAGE_SOURCE_KEY] = AGENTIC_MODELS_IMAGE_SOURCE

    errors = check_agentic_rows(
        _config_with(ci_config, mark_the_tt_metal_impl), dev_specs
    )
    assert errors
    assert all("google/gemma-4-12B-it" in e for e in errors)
    assert any("tt-metal" in e for e in errors)


def test_mark_on_a_model_outside_the_catalog_is_reported(ci_config, dev_specs):
    def add(config):
        config["models"]["nobody/No-Such-Model"] = _row(image_source="agentic-models")

    errors = check_agentic_rows(_config_with(ci_config, add), dev_specs)
    assert len(errors) == 1
    assert "nobody/No-Such-Model" in errors[0]


def test_marked_rows_without_the_image_line_are_reported(ci_config, dev_specs):
    def drop(config):
        del config[AGENTIC_IMAGE_KEY]

    errors = check_agentic_rows(_config_with(ci_config, drop), dev_specs)
    assert len(errors) == 1
    assert AGENTIC_IMAGE_KEY in errors[0]


def test_image_line_that_is_not_an_exact_tag_is_reported(ci_config, dev_specs):
    def move(config):
        config[AGENTIC_IMAGE_KEY] = f"{AGENTIC_IMAGE_REPOSITORY}:stable"

    errors = check_agentic_rows(_config_with(ci_config, move), dev_specs)
    assert len(errors) == 1
    assert "exact tag" in errors[0]


def test_config_without_any_agentic_models_row_needs_no_image(dev_specs):
    """`stable` before the seven models reach it: no mark, no line, nothing to report."""
    config = {"models": {"meta-llama/Llama-3.1-8B-Instruct": _row(devices=("N150",))}}
    assert check_agentic_rows(config, dev_specs) == []


# --- the image line on the post-release branch --------------------------------------------------
# The Release Automation cuts that branch from main and copies stable's
# models-ci-config.json onto it. main's image line can be newer than stable's (the
# image the next tt-shield run tests), so the copy must not take it back to the released image.

NEWER_IMAGE = f"{AGENTIC_IMAGE_REPOSITORY}:0.26.1-{'5' * 40}-abc1234-99"


def _config_text(
    image=None,
    models='"m": {"inference_engine": "vLLM", "ci": {"nightly": {"devices": ["N150"]}}}',
):
    line = f'    "{AGENTIC_IMAGE_KEY}": "{image}",\n' if image else ""
    return "{\n" + line + '    "models": {\n        ' + models + "\n    }\n}\n"


def test_carried_config_keeps_the_image_line_of_main():
    from_stable = _config_text(
        IMAGE,
        models='"released": {"inference_engine": "vLLM", "ci": {"release": {"devices": ["N150"]}}}',
    )
    carried = carry_image_line(
        main_config=_config_text(NEWER_IMAGE), carried_config=from_stable
    )

    assert carried == from_stable.replace(IMAGE, NEWER_IMAGE)
    assert json.loads(carried)["models"] == json.loads(from_stable)["models"]


def test_carried_config_without_a_line_gets_the_line_of_main():
    carried = carry_image_line(
        main_config=_config_text(NEWER_IMAGE), carried_config=_config_text()
    )
    assert carried == _config_text(NEWER_IMAGE)


def test_same_line_on_both_branches_changes_nothing():
    text = _config_text(IMAGE)
    assert carry_image_line(main_config=text, carried_config=text) == text


def test_main_without_a_line_leaves_the_carried_config_alone():
    from_stable = _config_text(IMAGE)
    assert (
        carry_image_line(main_config=_config_text(), carried_config=from_stable)
        == from_stable
    )


def test_only_the_image_line_differs_in_the_real_config():
    text = CI_CONFIG.read_text()
    carried = carry_image_line(
        main_config=_config_text(NEWER_IMAGE), carried_config=text
    )
    changed = [
        (a, b) for a, b in zip(text.splitlines(), carried.splitlines()) if a != b
    ]
    assert len(text.splitlines()) == len(carried.splitlines())
    assert len(changed) == 1 and NEWER_IMAGE in changed[0][1]


def test_line_of_main_that_is_not_an_exact_tag_is_refused():
    with pytest.raises(ValueError, match="exact tag"):
        carry_image_line(
            main_config=_config_text(f"{AGENTIC_IMAGE_REPOSITORY}:stable"),
            carried_config=_config_text(IMAGE),
        )


def test_cli_rewrites_the_carried_file(tmp_path, capsys):
    main_file = tmp_path / "main.json"
    carried_file = tmp_path / "carried.json"
    main_file.write_text(_config_text(NEWER_IMAGE))
    carried_file.write_text(_config_text(IMAGE))

    assert (
        cli(
            [
                "carry-image-line",
                "--main-config",
                str(main_file),
                "--into",
                str(carried_file),
            ]
        )
        == 0
    )

    assert carried_file.read_text() == _config_text(NEWER_IMAGE)
    assert NEWER_IMAGE in capsys.readouterr().out


def test_cli_without_a_command_checks_the_repository_config(capsys):
    assert cli([]) == 0
    assert "consistent" in capsys.readouterr().out
