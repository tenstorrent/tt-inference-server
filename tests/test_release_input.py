# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""release_input.yaml: the list of what one release contains."""

import json
import textwrap
from pathlib import Path

import pytest

from scripts.release import release_input as ri
from scripts.release.agentic_models import AGENTIC_IMAGE_REPOSITORY
from scripts.release.model_spec_resolver import ReleaseCombo, collect_release_combos
from scripts.release.release_input import (
    ReleaseInput,
    ReleaseInputEntry,
    collect_release_scope,
    load_release_input,
    plan,
    release_families,
    select_release_combos,
)
from workflows.workflow_types import DeviceTypes, InferenceEngine

REPO_ROOT = Path(__file__).resolve().parents[1]
TT_METAL = "37178622051a06321789c9962d1c4b9b753a8131"
IMAGE = f"{AGENTIC_IMAGE_REPOSITORY}:0.26.1-{TT_METAL}-f6fe76b-266522477843083"

GEMMA = "google/gemma-4-12B-it"
GEMMA_31 = "google/gemma-4-31B-it"
WHISPER = "openai/whisper-large-v3"

# One candidate of every kind main has: a built vLLM row on two devices, the agentic
# row of the same model, another built row, and a media row.
CI_CONFIG = {
    "agentic_image": IMAGE,
    "models": {
        GEMMA: {
            "implementations": [
                {
                    "inference_engine": "vLLM",
                    "ci": {"release": {"devices": ["P300X2", "BH_GALAXY"]}},
                },
                {
                    "inference_engine": "vLLM",
                    "impl": "gemma4-12b-qb2",
                    "image_source": "agentic-models",
                    "ci": {"release": {"devices": ["P300X2"]}},
                },
            ]
        },
        GEMMA_31: {
            "inference_engine": "vLLM",
            "ci": {
                "release": {"devices": ["P300X2"]},
                "nightly": {"devices": ["P300X2", "BH_GALAXY"]},
            },
        },
        WHISPER: {
            "inference_engine": "MEDIA",
            "ci": {"release": {"devices": ["P150"]}},
        },
        "nightly/Only-Model": {
            "inference_engine": "vLLM",
            "ci": {"nightly": {"devices": ["N150"]}},
        },
    },
}

AGENTIC_COMBO = ReleaseCombo(
    GEMMA,
    InferenceEngine.VLLM,
    DeviceTypes.P300X2,
    impl="gemma4-12b-qb2",
    image_source="agentic-models",
)


def _write(tmp_path, text, name="release_input.yaml"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(text))
    return path


def _load(tmp_path, text):
    return load_release_input(_write(tmp_path, text))


FILLED = """\
    schema: tt-inference-server/release-input/1
    version: "0.28.0"              # must equal the VERSION file
    models:
      - model: google/gemma-4-12B-it
        engine: vLLM
        impl: gemma4-12b-qb2       # the agentic implementation
        devices: [P300X2]
      - model: google/gemma-4-31B-it
        engine: vLLM               # no impl line = the default implementation
        devices: [P300X2]
    """


# --- the mark travels with the release row ----------------------------------------------


def test_release_rows_carry_the_image_source():
    combos = collect_release_combos(CI_CONFIG)
    assert AGENTIC_COMBO in combos
    assert [c.image_source for c in combos] == [
        None,
        None,
        "agentic-models",
        None,
        None,
    ]


def test_unmarked_release_row_is_unchanged():
    """A row without the mark equals a combo built without it, as before the field."""
    assert collect_release_combos(CI_CONFIG)[0] == ReleaseCombo(
        GEMMA, InferenceEngine.VLLM, DeviceTypes.P300X2
    )


# --- reading the file ----------------------------------------------------------------------


def test_filled_file_is_read_as_one_entry_per_device(tmp_path):
    release_input = _load(tmp_path, FILLED)
    assert release_input.version == "0.28.0"
    assert release_input.entries == (
        ReleaseInputEntry(
            GEMMA, InferenceEngine.VLLM, DeviceTypes.P300X2, impl="gemma4-12b-qb2"
        ),
        ReleaseInputEntry(GEMMA_31, InferenceEngine.VLLM, DeviceTypes.P300X2),
    )


def test_device_labels_follow_the_ci_config(tmp_path):
    release_input = _load(
        tmp_path,
        """\
        schema: tt-inference-server/release-input/1
        version: "0.28.0"
        models:
          - model: google/gemma-4-12B-it
            engine: vLLM
            devices: [P300X2, BH_GALAXY]
        """,
    )
    assert [e.device for e in release_input.entries] == [
        DeviceTypes.P300X2,
        DeviceTypes.BLACKHOLE_GALAXY,
    ]


def test_list_lives_next_to_the_release_scripts():
    """Only the scripts in scripts/release read the list, so it is kept with them,
    and in one place only."""
    assert (
        ri.DEFAULT_RELEASE_INPUT
        == REPO_ROOT / "scripts" / "release" / "release_input.yaml"
    )
    assert ri.DEFAULT_RELEASE_INPUT.is_file()
    assert not (REPO_ROOT / "release_input.yaml").exists()


def test_repository_file_loads():
    """Empty on main. On stable it keeps the list of the last release until the next
    one (README_AUTOMATION, Step 2), so this must pass with a filled list too."""
    release_input = load_release_input(ri.DEFAULT_RELEASE_INPUT)
    assert release_input.source == "release_input.yaml"


def test_empty_template_is_what_main_holds(tmp_path):
    release_input = _load(
        tmp_path,
        """
        schema: tt-inference-server/release-input/1
        version: ""
        models: []
        """,
    )
    assert release_input.version == "" and release_input.entries == ()


@pytest.mark.parametrize(
    "text, error",
    [
        pytest.param("- a\n- b\n", "must be a mapping", id="not-a-mapping"),
        pytest.param(
            'version: "0.28.0"\nmodels: []\n', "missing 'schema'", id="no-schema"
        ),
        pytest.param(
            'schema: tt-inference-server/release-input/2\nversion: "0.28.0"\nmodels: []\n',
            "schema must be 'tt-inference-server/release-input/1'",
            id="another-schema",
        ),
        pytest.param(
            "schema: tt-inference-server/release-input/1\nmodels: []\n",
            "missing 'version'",
            id="no-version",
        ),
        pytest.param(
            "schema: tt-inference-server/release-input/1\nversion: 0.28\nmodels: []\n",
            "version must be a quoted string",
            id="version-read-as-a-number",
        ),
        pytest.param(
            'schema: tt-inference-server/release-input/1\nversion: "0.28.0"\n',
            "missing 'models'",
            id="no-models",
        ),
        pytest.param(
            'schema: tt-inference-server/release-input/1\nversion: "0.28.0"\nmodels: {}\n',
            "models must be a list",
            id="models-not-a-list",
        ),
        pytest.param(
            'schema: tt-inference-server/release-input/1\nversion: "0.28.0"\nmodels: []\n'
            "agentic_image: x\n",
            "unknown key 'agentic_image'",
            id="unknown-top-level-key",
        ),
        pytest.param(
            'schema: tt-inference-server/release-input/1\nversion: "0.28.0"\n'
            'version: "0.29.0"\nmodels: []\n',
            "duplicate key",
            id="duplicate-key",
        ),
    ],
)
def test_malformed_file_is_rejected(tmp_path, text, error):
    with pytest.raises(ValueError, match=error):
        load_release_input(_write(tmp_path, text))


def _entry(**fields):
    lines = [
        "schema: tt-inference-server/release-input/1",
        'version: "0.28.0"',
        "models:",
    ]
    first = True
    for key, value in fields.items():
        lines.append(f"  {'- ' if first else '  '}{key}: {value}")
        first = False
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    "text, error",
    [
        pytest.param(
            _entry(engine="vLLM", devices="[P300X2]"), "missing 'model'", id="no-model"
        ),
        pytest.param(
            _entry(model="a/b", devices="[P300X2]"), "missing 'engine'", id="no-engine"
        ),
        pytest.param(
            _entry(model="a/b", engine="vLLM"), "missing 'devices'", id="no-devices"
        ),
        pytest.param(
            _entry(model="a/b", engine="AGENTIC", devices="[P300X2]"),
            "engine 'AGENTIC'",
            id="unknown-engine",
        ),
        pytest.param(
            _entry(model="a/b", engine="vLLM", devices="[]"),
            "devices must be a non-empty list",
            id="no-device",
        ),
        pytest.param(
            _entry(model="a/b", engine="vLLM", devices="ALL"),
            "devices must be a non-empty list",
            id="all-devices",
        ),
        pytest.param(
            _entry(model="a/b", engine="vLLM", devices="[P999]"),
            "Invalid release device 'P999'",
            id="unknown-device",
        ),
        pytest.param(
            _entry(model="a/b", engine="vLLM", devices="[P300X2, P300X2]"),
            "listed twice",
            id="device-twice",
        ),
        pytest.param(
            _entry(model="a/b", engine="vLLM", devices="[BH_GALAXY, BLACKHOLE_GALAXY]"),
            "listed twice",
            id="device-twice-under-two-names",
        ),
        pytest.param(
            _entry(model="a/b", engine="vLLM", impl='""', devices="[P300X2]"),
            "impl must be a non-empty string",
            id="empty-impl",
        ),
        pytest.param(
            _entry(model="a/b", engine="vLLM", device="[P300X2]"),
            "unknown key 'device'",
            id="misspelled-key",
        ),
        pytest.param(
            _entry(
                model="a/b",
                engine="vLLM",
                image_source="agentic-models",
                devices="[P300X2]",
            ),
            "unknown key 'image_source'",
            id="the-mark-is-not-typed-here",
        ),
    ],
)
def test_malformed_entry_is_rejected(tmp_path, text, error):
    with pytest.raises(ValueError, match=error):
        load_release_input(_write(tmp_path, text))


def test_same_entry_in_two_blocks_is_rejected(tmp_path):
    text = """\
        schema: tt-inference-server/release-input/1
        version: "0.28.0"
        models:
          - model: google/gemma-4-31B-it
            engine: vLLM
            devices: [P300X2]
          - model: google/gemma-4-31B-it
            engine: vllm
            devices: [P300X2]
        """
    with pytest.raises(ValueError, match="listed twice"):
        _load(tmp_path, text)


def test_error_names_the_file(tmp_path):
    path = _write(tmp_path, "models: []\n", name="my_list.yaml")
    with pytest.raises(ValueError, match="my_list.yaml"):
        load_release_input(path)


# --- matching the list against the candidates -------------------------------------------------


def test_only_listed_candidates_are_released(tmp_path):
    release_input = _load(tmp_path, FILLED)
    assert collect_release_scope(CI_CONFIG, release_input) == [
        AGENTIC_COMBO,
        ReleaseCombo(GEMMA_31, InferenceEngine.VLLM, DeviceTypes.P300X2),
    ]


def test_scope_keeps_the_order_of_the_ci_config(tmp_path):
    reversed_list = """\
        schema: tt-inference-server/release-input/1
        version: "0.28.0"
        models:
          - model: openai/whisper-large-v3
            engine: MEDIA
            devices: [P150]
          - model: google/gemma-4-12B-it
            engine: vLLM
            devices: [BH_GALAXY]
        """
    scope = collect_release_scope(CI_CONFIG, _load(tmp_path, reversed_list))
    assert [(c.model_name, c.device) for c in scope] == [
        (GEMMA, DeviceTypes.BLACKHOLE_GALAXY),
        (WHISPER, DeviceTypes.P150),
    ]


def test_without_a_list_every_candidate_is_in_scope():
    """The scripts run by hand keep working on the whole release list."""
    assert collect_release_scope(CI_CONFIG) == collect_release_combos(CI_CONFIG)
    assert len(collect_release_scope(CI_CONFIG, None)) == 5


def test_impl_is_part_of_the_match(tmp_path):
    """No impl line means the default implementation, as in models-ci-config.json."""
    default_only = """\
        schema: tt-inference-server/release-input/1
        version: "0.28.0"
        models:
          - model: google/gemma-4-12B-it
            engine: vLLM
            devices: [P300X2]
        """
    scope = collect_release_scope(CI_CONFIG, _load(tmp_path, default_only))
    assert scope == [ReleaseCombo(GEMMA, InferenceEngine.VLLM, DeviceTypes.P300X2)]


def test_empty_list_stops_the_release(tmp_path):
    empty = _load(
        tmp_path,
        'schema: tt-inference-server/release-input/1\nversion: ""\nmodels: []\n',
    )
    with pytest.raises(ValueError, match="nothing to release"):
        collect_release_scope(CI_CONFIG, empty)


@pytest.mark.parametrize(
    "entry, named",
    [
        pytest.param(
            {"model": "nightly/Only-Model", "engine": "vLLM", "devices": "[N150]"},
            "nightly/Only-Model",
            id="no-release-flag",
        ),
        pytest.param(
            {"model": "nobody/No-Such-Model", "engine": "vLLM", "devices": "[P300X2]"},
            "nobody/No-Such-Model",
            id="not-in-the-config",
        ),
        pytest.param(
            {"model": GEMMA_31, "engine": "vLLM", "devices": "[BH_GALAXY]"},
            "BH_GALAXY",
            id="device-without-a-release-flag",
        ),
        pytest.param(
            {"model": GEMMA_31, "engine": "MEDIA", "devices": "[P300X2]"},
            "MEDIA",
            id="another-engine",
        ),
        pytest.param(
            {
                "model": GEMMA,
                "engine": "vLLM",
                "impl": "gemma4-12b-qb3",
                "devices": "[P300X2]",
            },
            "gemma4-12b-qb3",
            id="another-impl",
        ),
    ],
)
def test_listed_entry_without_a_release_candidate_stops_the_release(
    tmp_path, entry, named
):
    with pytest.raises(ValueError) as exc:
        collect_release_scope(CI_CONFIG, _load(tmp_path, _entry(**entry)))
    message = str(exc.value)
    assert "no release candidate" in message
    assert named in message


def test_unmatched_entry_error_shows_the_candidates_of_that_model(tmp_path):
    text = _entry(model=GEMMA, engine="vLLM", impl="gemma4-12b-qb3", devices="[P300X2]")
    with pytest.raises(ValueError) as exc:
        collect_release_scope(CI_CONFIG, _load(tmp_path, text))
    message = str(exc.value)
    assert "impl gemma4-12b-qb2" in message and "default impl" in message


def test_every_unmatched_entry_is_named_at_once(tmp_path):
    text = """\
        schema: tt-inference-server/release-input/1
        version: "0.28.0"
        models:
          - model: nobody/One
            engine: vLLM
            devices: [P300X2]
          - model: nobody/Two
            engine: vLLM
            devices: [P300X2]
        """
    with pytest.raises(ValueError) as exc:
        collect_release_scope(CI_CONFIG, _load(tmp_path, text))
    assert "nobody/One" in str(exc.value) and "nobody/Two" in str(exc.value)


def test_select_release_combos_is_the_same_filter(tmp_path):
    release_input = _load(tmp_path, FILLED)
    assert select_release_combos(
        collect_release_combos(CI_CONFIG), release_input
    ) == collect_release_scope(CI_CONFIG, release_input)


# --- version ---------------------------------------------------------------------------------


def test_version_must_equal_the_version_file(tmp_path):
    release_input = _load(tmp_path, FILLED)
    release_input.require_version("0.28.0")
    with pytest.raises(ValueError) as exc:
        release_input.require_version("0.29.0")
    message = str(exc.value)
    assert "'0.28.0'" in message and "'0.29.0'" in message
    assert "another release" in message


# --- image families ----------------------------------------------------------------------------


def test_agentic_rows_are_their_own_image_family():
    assert release_families(collect_release_combos(CI_CONFIG)) == [
        "agentic",
        "media",
        "vllm",
    ]
    assert release_families([AGENTIC_COMBO]) == ["agentic"]
    assert release_families(
        [ReleaseCombo(GEMMA, InferenceEngine.VLLM, DeviceTypes.P300X2)]
    ) == ["vllm"]
    assert release_families([]) == []


# --- the plan the workflow reads ----------------------------------------------------------------


def _plan(tmp_path, text, version="0.28.0", ci_config=CI_CONFIG):
    ci_path = tmp_path / "models-ci-config.json"
    ci_path.write_text(json.dumps(ci_config))
    return plan(_write(tmp_path, text), ci_path, version)


def test_plan_for_a_release_with_both_kinds(tmp_path):
    assert _plan(tmp_path, FILLED) == {
        "RELEASE_ENTRIES": "2",
        "RELEASE_FAMS": "agentic vllm",
        "AGENTIC_IMAGE": IMAGE,
        "AGENTIC_RELEASE_IMAGE": (
            "ghcr.io/tenstorrent/tt-inference-server/agentic-models-vllm-server:"
            "0.28.0-37178622051a-f6fe76b"
        ),
    }


def test_plan_for_a_standard_only_release_names_no_agentic_image(tmp_path):
    text = _entry(model=GEMMA_31, engine="vLLM", devices="[P300X2]")
    assert _plan(tmp_path, text) == {
        "RELEASE_ENTRIES": "1",
        "RELEASE_FAMS": "vllm",
        "AGENTIC_IMAGE": "",
        "AGENTIC_RELEASE_IMAGE": "",
    }


def test_plan_stops_on_a_list_left_from_another_release(tmp_path):
    with pytest.raises(ValueError, match="another release"):
        _plan(tmp_path, FILLED, version="0.29.0")


def test_plan_stops_when_an_agentic_entry_is_listed_and_no_image_is_pinned(tmp_path):
    config = {k: v for k, v in CI_CONFIG.items() if k != "agentic_image"}
    with pytest.raises(ValueError, match="agentic_image"):
        _plan(tmp_path, FILLED, ci_config=config)


def test_plan_values_are_single_line(tmp_path):
    """They are written to GITHUB_ENV, where a line break would set another variable."""
    for value in _plan(tmp_path, FILLED).values():
        assert "\n" not in value and "\r" not in value


def test_cli_prints_the_plan_as_key_value_lines(tmp_path, capsys):
    ci_path = tmp_path / "models-ci-config.json"
    ci_path.write_text(json.dumps(CI_CONFIG))
    code = ri.main(
        [
            "plan",
            "--release-input",
            str(_write(tmp_path, FILLED)),
            "--ci-config",
            str(ci_path),
            "--version",
            "0.28.0",
        ]
    )
    assert code == 0
    assert capsys.readouterr().out.splitlines() == [
        "RELEASE_ENTRIES=2",
        "RELEASE_FAMS=agentic vllm",
        f"AGENTIC_IMAGE={IMAGE}",
        "AGENTIC_RELEASE_IMAGE=ghcr.io/tenstorrent/tt-inference-server/"
        "agentic-models-vllm-server:0.28.0-37178622051a-f6fe76b",
    ]


def test_cli_reports_a_stop_case_as_an_error_annotation(tmp_path, capsys):
    ci_path = tmp_path / "models-ci-config.json"
    ci_path.write_text(json.dumps(CI_CONFIG))
    empty = _write(
        tmp_path,
        'schema: tt-inference-server/release-input/1\nversion: ""\nmodels: []\n',
    )
    code = ri.main(
        [
            "plan",
            "--release-input",
            str(empty),
            "--ci-config",
            str(ci_path),
            "--version",
            "0.28.0",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert "::error" in captured.err and "nothing to release" in captured.err


def test_missing_file_is_a_stop_case(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        load_release_input(tmp_path / "release_input.yaml")


def test_release_input_type_is_exported():
    assert isinstance(ReleaseInput(version="", entries=()), ReleaseInput)


# --- the other release scripts take the same list ---------------------------------------------


def _write_dev_catalog(tmp_path):
    from workflows.model_spec import MODEL_SPEC_CATALOG_FILES

    dev_dir = tmp_path / "dev"
    dev_dir.mkdir()
    for filename in MODEL_SPEC_CATALOG_FILES:
        (dev_dir / filename).write_text("templates: []\n")
    (dev_dir / "llm.yaml").write_text(
        textwrap.dedent(
            """\
            templates:
            - weights: [google/gemma-4-12B-it]
              impl: tt_transformers
              inference_engine: VLLM
              device_model_specs:
                - {device: P300X2, max_concurrency: 32, max_context: 131072, default_impl: true}
                - {device: BLACKHOLE_GALAXY, max_concurrency: 32, max_context: 131072, default_impl: true}
            - weights: [google/gemma-4-12B-it]
              impl: gemma4_12b_qb2
              inference_engine: VLLM
              device_model_specs:
                - {device: P300X2, max_concurrency: 32, max_context: 262144, default_impl: false}
            - weights: [google/gemma-4-31B-it]
              impl: tt_transformers
              inference_engine: VLLM
              device_model_specs:
                - {device: P300X2, max_concurrency: 32, max_context: 131072, default_impl: true}
            """
        )
    )
    return dev_dir


LLM_ONLY_CONFIG = {
    "agentic_image": IMAGE,
    "models": {k: v for k, v in CI_CONFIG["models"].items() if k in (GEMMA, GEMMA_31)},
}
LISTED = [
    (GEMMA, "P300X2", "vLLM", "gemma4_12b_qb2"),
    (GEMMA_31, "P300X2", "vLLM", "tt_transformers"),
]


def test_release_notes_scope_follows_the_list(tmp_path):
    from scripts.release.create_post_release_pr import resolve_release_scope

    dev_dir = _write_dev_catalog(tmp_path)
    release_input = _load(tmp_path, FILLED)

    listed = resolve_release_scope(LLM_ONLY_CONFIG, dev_dir, release_input)
    assert [item.identity for item in listed] == LISTED
    assert len(resolve_release_scope(LLM_ONLY_CONFIG, dev_dir)) == 4


def test_release_artifacts_scope_follows_the_list(tmp_path):
    """A candidate that is not listed needs no bundle, so its failed test stops nothing."""
    from scripts.release.build_release_artifacts import resolve_configured_scope

    dev_dir = _write_dev_catalog(tmp_path)
    release_input = _load(tmp_path, FILLED)

    targets, expected, _ = resolve_configured_scope(
        LLM_ONLY_CONFIG, dev_dir, release_input=release_input
    )
    assert targets == {
        (GEMMA, "gemma4-12b-qb2"): ["p300x2"],
        (GEMMA_31, None): ["p300x2"],
    }
    assert sorted(expected.values()) == sorted(LISTED)

    every_candidate, _, _ = resolve_configured_scope(LLM_ONLY_CONFIG, dev_dir)
    assert every_candidate == {
        (GEMMA, None): ["p300x2", "blackhole_galaxy"],
        (GEMMA, "gemma4-12b-qb2"): ["p300x2"],
        (GEMMA_31, None): ["p300x2"],
    }


def test_plan_refuses_training_engine_until_release_automation_supports_it(tmp_path):
    ci_path = tmp_path / "models-ci-config.json"
    ci_path.write_text(
        json.dumps(
            {
                "models": {
                    "meta-llama/Llama-3.1-8B-Instruct": {
                        "inference_engine": "TRAINING",
                        "impl": "ttml-training",
                        "ci": {"release": {"devices": ["P150"]}},
                    }
                }
            }
        )
    )
    ri_path = tmp_path / "release_input.yaml"
    ri_path.write_text(
        "schema: tt-inference-server/release-input/1\n"
        'version: "0.30.0"\n'
        "models:\n"
        "  - model: meta-llama/Llama-3.1-8B-Instruct\n"
        "    engine: TRAINING\n"
        "    impl: ttml-training\n"
        "    devices: [P150]\n"
    )
    with pytest.raises(ValueError, match="release-automation.yml does not promote yet"):
        plan(ri_path, ci_path, "0.30.0")
