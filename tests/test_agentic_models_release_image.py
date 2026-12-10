# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""What a release puts into the published agentic-models image, and what it checks first.

The release adds one file to the image the tt-shield run tested: the model
catalogue, as a new layer. Two things about that layer are decided here:

* which entries the file holds: only those that name the image, so that the
  server in it, told a model and a device, starts the implementation the release
  tested on it and not the default one of another image;
* who owns the layer: user id 1000, so the image must run as that user.

The file of each published image is checked before it goes in and again when it
is read back: every released entry that names the image is in it, and the image
starts that entry or another implementation of its own.
"""

import ast
import copy
import json
from pathlib import Path
from typing import Optional

import pytest

from scripts.release import agentic_models as am

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER = REPO_ROOT / "vllm-tt-metal" / "src" / "run_vllm_api_server.py"

GEMMA = "google/gemma-4-12B-it"
K2 = "IFM/K2-Horizon-MoVA-36B-A4B"
LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
VLLM_IMAGE = (
    "ghcr.io/tenstorrent/tt-inference-server/"
    "vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.28.0-aaaaaaaaaaaa-bbbbbbb"
)
AGENTIC_IMAGE = (
    "ghcr.io/tenstorrent/tt-inference-server/"
    "agentic-models-vllm-server:0.28.0-37178622051a-f6fe76b"
)


def _leaf(impl_name, image, default):
    return {
        "impl": {"impl_name": impl_name, "impl_id": impl_name.replace("-", "_")},
        "docker_image": image,
        "device_model_spec": {"default_impl": default},
    }


# The shape scripts/build_docker_images.generate_model_specs_json writes. gemma-4-12B-it
# on P300X2 is the real case: two implementations, the default one in the other image.
CATALOGUE = {
    "schema_version": "0.1.0",
    "release_version": "0.28.0",
    "model_specs": {
        GEMMA: {
            "P300X2": {
                "vLLM": {
                    "tt_transformers": _leaf("tt-transformers", VLLM_IMAGE, True),
                    "gemma4_12b_qb2": _leaf("gemma4-12b-qb2", AGENTIC_IMAGE, False),
                }
            },
            "GALAXY": {
                "vLLM": {"tt_transformers": _leaf("tt-transformers", VLLM_IMAGE, True)}
            },
        },
        K2: {
            "P300X2": {
                "vLLM": {
                    "k2_horizon_mova_qb2": _leaf(
                        "k2-horizon-mova-qb2", AGENTIC_IMAGE, True
                    )
                }
            }
        },
        LLAMA: {
            "N150": {
                "vLLM": {"tt_transformers": _leaf("tt-transformers", VLLM_IMAGE, True)}
            }
        },
    },
}


def _server_lookup():
    """``find_default_impl`` as the server in the image has it, without importing vLLM."""
    wanted = {"find_default_impl", "_resolve_hf_repo"}
    tree = ast.parse(SERVER.read_text())
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {f.name for f in functions} == wanted
    namespace = {"Optional": Optional}
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(SERVER), "exec"),
        namespace,
    )
    return namespace["find_default_impl"]


def _started(catalogue, model, device):
    """The implementation the server starts for --model and --tt-device alone."""
    return _server_lookup()(catalogue["model_specs"], model, device)["impl"][
        "impl_name"
    ]


# --- the entries of the file ---------------------------------------------------------------


def test_whole_catalogue_would_start_the_implementation_of_the_other_image():
    """The reason for the filter, shown with the server's own lookup."""
    assert _started(CATALOGUE, GEMMA, "P300X2") == "tt-transformers"


def test_image_catalogue_starts_the_implementation_the_release_tested_on_the_image():
    own = am.image_catalogue(CATALOGUE, AGENTIC_IMAGE)
    assert _started(own, GEMMA, "P300X2") == "gemma4-12b-qb2"
    assert _started(own, K2, "P300X2") == "k2-horizon-mova-qb2"


def test_image_catalogue_holds_only_the_entries_that_name_the_image():
    before = copy.deepcopy(CATALOGUE)
    own = am.image_catalogue(CATALOGUE, AGENTIC_IMAGE)

    assert own["model_specs"] == {
        GEMMA: {
            "P300X2": {
                "vLLM": {
                    "gemma4_12b_qb2": _leaf("gemma4-12b-qb2", AGENTIC_IMAGE, False)
                }
            }
        },
        K2: CATALOGUE["model_specs"][K2],
    }
    # The rest of the file is as generated, and the generated catalogue is untouched.
    assert own["release_version"] == "0.28.0" and own["schema_version"] == "0.1.0"
    assert CATALOGUE == before


def test_image_that_no_entry_names_is_an_error():
    with pytest.raises(ValueError, match="no entry of the catalogue names the image"):
        am.image_catalogue(CATALOGUE, AGENTIC_IMAGE + "0")


@pytest.mark.parametrize("document", [[], {}, {"model_specs": []}])
def test_document_that_is_not_a_catalogue_is_an_error(document):
    with pytest.raises(ValueError, match="model_specs"):
        am.image_catalogue(document, AGENTIC_IMAGE)


# --- what the image starts ---------------------------------------------------------------------

# The image of an earlier release: the default entry of a model and device can name it.
OLDER_VLLM_IMAGE = (
    "ghcr.io/tenstorrent/tt-inference-server/"
    "vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.17.0-8c48a10-f52987a"
)


def _check(catalogue, image, published=CATALOGUE):
    return am.check_image_catalogue(catalogue, published, image)


def test_file_of_each_image_starts_what_the_release_publishes_on_it():
    """The agentic-models image gets its own entries, the other image the whole catalogue."""
    own = am.image_catalogue(CATALOGUE, AGENTIC_IMAGE)
    assert _check(own, AGENTIC_IMAGE) == ([], [])
    assert _check(CATALOGUE, VLLM_IMAGE) == ([], [])
    # What the server's own lookup starts in each.
    assert _started(own, GEMMA, "P300X2") == "gemma4-12b-qb2"
    assert _started(CATALOGUE, GEMMA, "P300X2") == "tt-transformers"


def test_file_without_the_released_implementation_is_an_error():
    """The case of the review: the file of the agentic-models image has gemma-4-12B-it
    on P300X2, but only with tt-transformers. Model and device alone looked fine."""
    wrong = copy.deepcopy(am.image_catalogue(CATALOGUE, AGENTIC_IMAGE))
    wrong["model_specs"][GEMMA]["P300X2"]["vLLM"] = {
        "tt_transformers": _leaf("tt-transformers", VLLM_IMAGE, True)
    }
    errors, warnings = _check(wrong, AGENTIC_IMAGE)
    (error,) = errors
    assert error.startswith(f"{GEMMA} on P300X2: vLLM implementation gemma4-12b-qb2")
    assert "starts tt-transformers" in error
    assert warnings == []


def test_whole_catalogue_in_the_agentic_models_image_is_an_error():
    """The entry is there, but the image would start the default of the other image."""
    errors, _ = _check(CATALOGUE, AGENTIC_IMAGE)
    (error,) = errors
    assert error.startswith(f"{GEMMA} on P300X2: the image starts tt-transformers")
    assert VLLM_IMAGE in error and "gemma4-12b-qb2" in error


def test_model_and_device_the_file_does_not_have_are_an_error():
    own = copy.deepcopy(am.image_catalogue(CATALOGUE, AGENTIC_IMAGE))
    del own["model_specs"][K2]
    (error,) = _check(own, AGENTIC_IMAGE)[0]
    assert error.startswith(f"{K2} on P300X2: vLLM implementation k2-horizon-mova-qb2")
    assert "no entry for this model and device" in error


def test_second_implementation_of_the_same_image_only_warns():
    """Released today: llama31-8b-qb2 on P300X2 (0.24.0) starts only with --impl, the
    image starts tt-transformers, an entry of an earlier release of the same image. A
    stop would block such a release; the release notes have to say --impl instead."""
    released = {
        "release_version": "0.28.0",
        "model_specs": {
            LLAMA: {
                "P300X2": {
                    "vLLM": {
                        "tt_transformers": _leaf(
                            "tt-transformers", OLDER_VLLM_IMAGE, True
                        ),
                        "llama31_8b_qb2": _leaf("llama31-8b-qb2", VLLM_IMAGE, False),
                    }
                }
            }
        },
    }
    errors, warnings = am.check_image_catalogue(released, released, VLLM_IMAGE)
    assert errors == []
    (warning,) = warnings
    assert warning.startswith(f"{LLAMA} on P300X2: impl llama31-8b-qb2")
    assert "--impl llama31-8b-qb2" in warning and "starts tt-transformers" in warning


def test_first_entry_is_the_one_started_when_none_is_the_default():
    """As the server does: no default flag on any entry, so the first one found."""
    catalogue = {
        "model_specs": {
            GEMMA: {
                "P300X2": {
                    "vLLM": {
                        "first": _leaf("first", AGENTIC_IMAGE, False),
                        "second": _leaf("second", AGENTIC_IMAGE, False),
                    }
                }
            }
        }
    }
    assert _started(catalogue, GEMMA, "P300X2") == "first"
    errors, warnings = am.check_image_catalogue(catalogue, catalogue, AGENTIC_IMAGE)
    assert errors == []
    (warning,) = warnings
    assert "impl second" in warning and "starts first" in warning


# --- the user of the image -----------------------------------------------------------------

# What BuildKit records for the Dockerfile of tenstorrent/agentic-models:
#   ARG CONTAINER_APP_UID=1000
#   RUN useradd -u ${CONTAINER_APP_UID} -s /bin/bash -m -d /home/container_app_user container_app_user && mkdir ...
USERADD = (
    "useradd -u ${CONTAINER_APP_UID} -s /bin/bash -m -d /home/container_app_user "
    "container_app_user     && mkdir -p /home/container_app_user/app "
    "/home/container_app_user/model_specs     && chown -R "
    "container_app_user:container_app_user /home/container_app_user # buildkit"
)


def _history(*created_by):
    return {
        "architecture": "amd64",
        "history": [{"created_by": line} for line in created_by],
    }


@pytest.mark.parametrize(
    "created_by, uid",
    [
        (f"RUN |1 CONTAINER_APP_UID=1000 /bin/sh -c {USERADD}", 1000),
        (f"RUN |1 CONTAINER_APP_UID=1001 /bin/sh -c {USERADD}", 1001),
        (
            f"RUN |2 ARCH_NAME=blackhole CONTAINER_APP_UID=1000 /bin/sh -c {USERADD}",
            1000,
        ),
        (
            "RUN |1 CONTAINER_APP_UID=1000 /bin/sh -c useradd -u $CONTAINER_APP_UID "
            "-m container_app_user # buildkit",
            1000,
        ),
        ("RUN /bin/sh -c useradd -u 1000 -m container_app_user # buildkit", 1000),
        ("RUN /bin/sh -c useradd --uid=1234 -m container_app_user # buildkit", 1234),
        ("RUN /bin/sh -c useradd --uid 1234 -m container_app_user # buildkit", 1234),
        # Created after another command of the same RUN.
        (
            "RUN /bin/sh -c apt-get update && useradd -u 1000 -m container_app_user "
            "&& echo done # buildkit",
            1000,
        ),
    ],
)
def test_user_id_is_read_from_the_build_history(created_by, uid):
    assert am.container_user_id(_history("ENV A=b", created_by, "USER x")) == uid


@pytest.mark.parametrize(
    "image_config",
    [
        {},
        {"history": []},
        {"history": "useradd -u 1000 container_app_user"},
        _history("RUN /bin/sh -c echo hello # buildkit"),
        # Another user of the base image says nothing about container_app_user.
        _history("RUN /bin/sh -c useradd -u 1001 -m ubuntu # buildkit"),
        # No id given: the system picks one, and the history does not say which.
        _history("RUN /bin/sh -c useradd -m container_app_user # buildkit"),
        # A build argument the history does not record.
        _history(f"RUN /bin/sh -c {USERADD}"),
        _history(None),
    ],
)
def test_user_id_is_unknown_when_the_history_does_not_say(image_config):
    assert am.container_user_id(image_config) is None


# The user name and the home folder given through variables, as the Dockerfile of this
# repository writes its own useradd.
NAMED_BY_VARIABLE = (
    "useradd -u ${CONTAINER_APP_UID} -s /bin/bash -d ${HOME_DIR} "
    "${CONTAINER_APP_USERNAME} # buildkit"
)


@pytest.mark.parametrize(
    "created_by, uid",
    [
        pytest.param(
            (
                "ENV CONTAINER_APP_USERNAME=container_app_user HOME_DIR=/home/x",
                f"RUN |1 CONTAINER_APP_UID=15863 /bin/sh -c {NAMED_BY_VARIABLE}",
            ),
            15863,
            id="name-from-an-earlier-ENV",
        ),
        pytest.param(
            (
                "RUN |2 CONTAINER_APP_UID=1000 CONTAINER_APP_USERNAME=container_app_user "
                f"/bin/sh -c {NAMED_BY_VARIABLE}",
            ),
            1000,
            id="name-from-a-build-argument",
        ),
        pytest.param(
            (
                "ARG CONTAINER_APP_UID=15863",
                'ENV CONTAINER_APP_USERNAME="container_app_user"',
                f"RUN |1 CONTAINER_APP_UID=1000 /bin/sh -c {NAMED_BY_VARIABLE}",
            ),
            1000,
            id="build-argument-wins-over-the-default-of-ARG",
        ),
        pytest.param(
            (
                "ARG CONTAINER_APP_UID=1234",
                "ENV CONTAINER_APP_USERNAME=container_app_user",
                f"RUN /bin/sh -c {NAMED_BY_VARIABLE}",
            ),
            1234,
            id="id-from-the-default-of-ARG",
        ),
    ],
)
def test_user_id_is_read_when_the_name_is_a_variable(created_by, uid):
    assert am.container_user_id(_history(*created_by)) == uid


@pytest.mark.parametrize(
    "created_by",
    [
        pytest.param(
            (
                "ENV CONTAINER_APP_USERNAME=ubuntu",
                f"RUN |1 CONTAINER_APP_UID=1001 /bin/sh -c {NAMED_BY_VARIABLE}",
            ),
            id="another-user",
        ),
        pytest.param(
            (f"RUN |1 CONTAINER_APP_UID=1001 /bin/sh -c {NAMED_BY_VARIABLE}",),
            id="name-nowhere-in-the-history",
        ),
        pytest.param(
            (
                f"RUN |1 CONTAINER_APP_UID=1001 /bin/sh -c {NAMED_BY_VARIABLE}",
                "ENV CONTAINER_APP_USERNAME=container_app_user",
            ),
            id="name-set-only-after-the-command",
        ),
    ],
)
def test_variable_that_does_not_name_the_user_says_nothing(created_by):
    assert am.container_user_id(_history(*created_by)) is None


def test_latest_command_that_names_the_user_wins():
    config = _history(
        "RUN /bin/sh -c useradd -u 1001 -m container_app_user # buildkit",
        "RUN /bin/sh -c useradd -u 1000 -m container_app_user # buildkit",
    )
    assert am.container_user_id(config) == 1000


# --- the two commands of the Release Automation ---------------------------------------------


def test_image_catalogue_command_writes_the_file_of_the_image(tmp_path, capsys):
    catalogue = tmp_path / "model_spec.json"
    catalogue.write_text(json.dumps(CATALOGUE))
    out = tmp_path / "model_spec.own.json"

    code = am.main(
        [
            "image-catalogue",
            "--catalogue",
            str(catalogue),
            "--image",
            AGENTIC_IMAGE,
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert json.loads(out.read_text()) == am.image_catalogue(CATALOGUE, AGENTIC_IMAGE)
    captured = capsys.readouterr()
    assert "2 entries" in captured.out and "::warning::" not in captured.out
    # The generated catalogue, which the other image gets whole, is not rewritten.
    assert json.loads(catalogue.read_text()) == CATALOGUE


def _check_image_catalogue(tmp_path, catalogue, image, *flags, published=CATALOGUE):
    file = tmp_path / "catalogue.json"
    file.write_text(json.dumps(catalogue))
    release = tmp_path / "release_model_spec.json"
    release.write_text(json.dumps(published))
    return am.main(
        [
            "check-image-catalogue",
            "--catalogue",
            str(file),
            "--published",
            str(release),
            "--image",
            image,
            *flags,
        ]
    )


def test_check_image_catalogue_command_passes_the_file_of_each_image(tmp_path, capsys):
    own = am.image_catalogue(CATALOGUE, AGENTIC_IMAGE)
    assert _check_image_catalogue(tmp_path, own, AGENTIC_IMAGE) == 0
    assert _check_image_catalogue(tmp_path, CATALOGUE, VLLM_IMAGE) == 0
    out = capsys.readouterr().out
    assert "::error::" not in out and "::warning::" not in out


def test_check_image_catalogue_command_stops_on_a_file_that_starts_another_image(
    tmp_path, capsys
):
    assert _check_image_catalogue(tmp_path, CATALOGUE, AGENTIC_IMAGE) == 1
    assert f"::error::{GEMMA} on P300X2" in capsys.readouterr().out


def test_check_image_catalogue_command_warns_about_an_entry_that_needs_impl(
    tmp_path, capsys
):
    """Not a stop: the image built from this repository ships such entries today."""
    both = copy.deepcopy(CATALOGUE)
    both["model_specs"][GEMMA]["P300X2"]["vLLM"]["tt_transformers"]["docker_image"] = (
        AGENTIC_IMAGE
    )
    own = am.image_catalogue(both, AGENTIC_IMAGE)
    code = _check_image_catalogue(tmp_path, own, AGENTIC_IMAGE, published=both)
    assert code == 0
    assert "::warning::" in capsys.readouterr().out

    # The verification checks the file again once it is in the image; the warning
    # was given when the file was made.
    code = _check_image_catalogue(
        tmp_path, own, AGENTIC_IMAGE, "--errors-only", published=both
    )
    assert code == 0
    assert "::warning::" not in capsys.readouterr().out


def test_image_catalogue_command_stops_when_no_entry_names_the_image(tmp_path, capsys):
    catalogue = tmp_path / "model_spec.json"
    catalogue.write_text(json.dumps({"release_version": "0.28.0", "model_specs": {}}))
    out = tmp_path / "out.json"
    code = am.main(
        [
            "image-catalogue",
            "--catalogue",
            str(catalogue),
            "--image",
            AGENTIC_IMAGE,
            "--out",
            str(out),
        ]
    )
    assert code == 1
    assert "::error::" in capsys.readouterr().err
    assert not out.exists()


def _check_image_user(tmp_path, image_config):
    config = tmp_path / "config.json"
    config.write_text(json.dumps(image_config))
    return am.main(["check-image-user", "--config", str(config)])


def test_image_that_runs_as_user_1000_passes(tmp_path, capsys):
    config = _history(f"RUN |1 CONTAINER_APP_UID=1000 /bin/sh -c {USERADD}")
    assert _check_image_user(tmp_path, config) == 0
    assert "user id 1000" in capsys.readouterr().out


def test_image_that_runs_as_another_user_stops_the_release(tmp_path, capsys):
    config = _history(f"RUN |1 CONTAINER_APP_UID=1001 /bin/sh -c {USERADD}")
    assert _check_image_user(tmp_path, config) == 1
    error = capsys.readouterr().err
    assert error.startswith("::error::")
    assert "1001" in error and "CONTAINER_APP_UID=1000" in error


@pytest.mark.parametrize(
    "image_config",
    [
        {"history": []},
        # No id given: the system picks one (1001 on Ubuntu 24.04, whose user ubuntu
        # has 1000), and the history does not say which.
        _history("RUN /bin/sh -c useradd -m container_app_user # buildkit"),
    ],
)
def test_image_whose_history_does_not_say_stops_the_release(
    tmp_path, capsys, image_config
):
    """The layer would give the home folder to user id 1000 without knowing whether
    the server runs as that user, and no later step of the release looks at it."""
    assert _check_image_user(tmp_path, image_config) == 1
    error = capsys.readouterr().err
    assert error.startswith("::error::")
    assert "does not say" in error and "useradd -u 1000" in error
