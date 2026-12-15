# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""CI rows served from the tenstorrent/agentic-models image, and the image the config pins.

An implementation whose code lives in tenstorrent/agentic-models is not served by
the vLLM image this repository builds: the standard image does not carry the
agentic_models packages or the patched vLLM stack. It is served by the vLLM server
image that repository builds and publishes.

``.github/workflows/models-ci-config.json`` says so in two places:

* each such row carries ``"image_source": "agentic-models"``;
* one top-level line, ``agentic_image``, pins the image as one exact tag::

      ghcr.io/tenstorrent/agentic-models/vllm-server:<version>-<tt-metal commit>-<plugin commit>-<build key>

tt-shield reads both to run those rows on that image instead of building one, and
the release automation reads both to publish that image. The tag is the image's
identity: ``run.py --override-docker-image`` reads the tt-metal and vLLM commits
from it (``workflows.utils.parse_commits_from_docker_image``), and a release pins
the same commits. A moving tag (``stable``, ``latest``) or a bare digest carries
neither, so only an exact tag is accepted.

Check a config by hand (the pull-request workflow runs the same)::

    python3 scripts/release/agentic_models.py

The Release Automation also uses this module for the image it publishes: which
entries its catalogue file holds (``image-catalogue``), whether the file of each
published image starts what the release publishes on it
(``check-image-catalogue``), and which user owns the folder that file goes into
(``check-image-user``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.release.model_spec_resolver import (  # noqa: E402
    ci_device,
    iter_implementations,
)
from workflows.model_spec import (  # noqa: E402
    AGENTIC_MODELS_RELEASE_IMAGE,
    AGENTIC_MODELS_REPO_URL,
    ModelSpec,
    generate_docker_tag,
    is_agentic_models_impl,
    resolve_model_spec,
)
from workflows.workflow_types import DeviceTypes, InferenceEngine  # noqa: E402

IMAGE_SOURCE_KEY = "image_source"
AGENTIC_MODELS_IMAGE_SOURCE = "agentic-models"
AGENTIC_IMAGE_KEY = "agentic_image"
AGENTIC_IMAGE_REPOSITORY = "ghcr.io/tenstorrent/agentic-models/vllm-server"
# For messages. Plain words, no angle brackets: a message with them and a value from
# the configuration in it reads as HTML to the code scanner of the pull request gate.
TAG_SHAPE = "VERSION-TT_METAL_COMMIT-PLUGIN_COMMIT-BUILD_KEY"
TAG_PARTS = "tt-metal commit: 40 hex, vllm-tt-plugin commit: 7 hex, build key: digits"

DEFAULT_CI_CONFIG = REPO_ROOT / ".github" / "workflows" / "models-ci-config.json"
DEFAULT_DEV_DIR = REPO_ROOT / "workflows" / "model_specs" / "dev"

# The user every vLLM server image runs as, and the id the images of this repository
# give it. The release adds the catalogue file to the image as a layer owned by this
# id (release-automation.yml), so the agentic-models image must use the same one.
CONTAINER_APP_USER = "container_app_user"
CONTAINER_APP_UID = 1000

# The shape parse_commits_from_docker_image reads, and the one the config schema allows.
_TAG_RE = re.compile(
    r"(?P<version>[0-9]+(?:\.[0-9]+)*)"
    r"-(?P<tt_metal_commit>[0-9a-f]{40})"
    r"-(?P<vllm_commit>[0-9a-f]{7})"
    r"-(?P<build_key>[0-9]+)"
)


@dataclass(frozen=True)
class AgenticImage:
    """The pinned image, split into what its tag says."""

    reference: str
    repository: str
    tag: str
    # The tt-inference-server VERSION the image was built with. Not a release version.
    version: str
    tt_metal_commit: str
    # The vllm-tt-plugin commit, as every vLLM image of this repository names it.
    vllm_commit: str
    build_key: str


def parse_agentic_image(reference) -> AgenticImage:
    """Split an ``agentic_image`` value; ValueError unless it is an exact tag of the package."""
    prefix = f"{AGENTIC_IMAGE_REPOSITORY}:"
    match = None
    if isinstance(reference, str) and reference.startswith(prefix):
        # fullmatch, not match with `$`: `$` also matches before a trailing newline.
        match = _TAG_RE.fullmatch(reference[len(prefix) :])
    if match is None:
        raise ValueError(
            f"{AGENTIC_IMAGE_KEY} must be an exact tag of the agentic-models image, "
            f"{AGENTIC_IMAGE_REPOSITORY}:{TAG_SHAPE} ({TAG_PARTS}), got {reference!r}"
        )
    return AgenticImage(
        reference=reference,
        repository=AGENTIC_IMAGE_REPOSITORY,
        tag=match.group(0),
        **match.groupdict(),
    )


def agentic_image_from_ci_config(ci_config: dict) -> Optional[AgenticImage]:
    """The image a CI configuration pins, or None when it has no ``agentic_image`` line."""
    if not isinstance(ci_config, dict):
        raise ValueError("CI configuration must be an object")
    if AGENTIC_IMAGE_KEY not in ci_config:
        return None
    return parse_agentic_image(ci_config[AGENTIC_IMAGE_KEY])


def agentic_release_image(version: str, image: AgenticImage) -> str:
    """The name a release publishes the pinned image under.

    The same value ``generate_default_docker_link`` gives a prod leaf of an
    agentic-models implementation that carries these pins, so the image the
    Release Automation copies is the image the released specs name.
    """
    tag = generate_docker_tag(version, image.tt_metal_commit, image.vllm_commit)
    return f"{AGENTIC_MODELS_RELEASE_IMAGE}:{tag}"


def is_agentic_row(implementation: dict) -> bool:
    """Whether a CI implementation entry is marked as served from the agentic-models image."""
    return implementation.get(IMAGE_SOURCE_KEY) == AGENTIC_MODELS_IMAGE_SOURCE


def is_agentic_models_spec(spec: ModelSpec) -> bool:
    """Whether a catalog leaf's implementation lives in tenstorrent/agentic-models."""
    return is_agentic_models_impl(spec.impl)


def _row_devices(implementation: dict) -> Iterator[str]:
    """Every device a row names in any schedule, once, in config order."""
    seen = set()
    for schedule in (implementation.get("ci") or {}).values():
        devices = schedule.get("devices") if isinstance(schedule, dict) else None
        if not isinstance(devices, list):
            continue
        for device in devices:
            if device not in seen:
                seen.add(device)
                yield device


def _row_label(model_name: str, implementation: dict) -> str:
    impl = implementation.get("impl")
    return f"{model_name} (impl {impl})" if impl else f"{model_name} (default impl)"


def _row_leaves(
    model_name: str, implementation: dict, specs: List[ModelSpec]
) -> Iterator[Tuple[str, Optional[ModelSpec], Optional[str]]]:
    """Resolve a row to one catalog leaf per device: (device, leaf or None, why not)."""
    for raw_device in _row_devices(implementation):
        try:
            device: DeviceTypes = ci_device(raw_device)
            spec = resolve_model_spec(
                specs,
                model=model_name,
                device=device,
                engine=InferenceEngine.VLLM,
                impl=implementation.get("impl"),
                catalog_name="dev catalog",
            )
        except ValueError as exc:
            yield raw_device, None, str(exc)
            continue
        yield raw_device, spec, None


def check_agentic_rows(ci_config: dict, specs: Iterable[ModelSpec]) -> List[str]:
    """What is wrong with the ``image_source`` marks and the ``agentic_image`` line.

    The mark must say what the catalog says: a row is marked exactly when the
    implementation it selects lives in tenstorrent/agentic-models. A marked row
    needs the image line, and the line must be an exact tag. Returns one message
    per problem; an empty list means the configuration is consistent.
    """
    if not isinstance(ci_config, dict) or not isinstance(ci_config.get("models"), dict):
        raise ValueError("CI configuration must be an object with a 'models' object")
    spec_list = list(specs)
    agentic_models = {s.hf_model_repo for s in spec_list if is_agentic_models_spec(s)}
    mark = f'"{IMAGE_SOURCE_KEY}": "{AGENTIC_MODELS_IMAGE_SOURCE}"'

    errors: List[str] = []
    marked_rows = 0
    for model_name, entry in ci_config["models"].items():
        for implementation in iter_implementations(entry):
            marked = is_agentic_row(implementation)
            marked_rows += marked
            # Only a marked row, or a row of a model that has an agentic-models
            # implementation, can be wrong; no other row is resolved here.
            if not marked and model_name not in agentic_models:
                continue
            label = _row_label(model_name, implementation)
            if implementation.get("inference_engine") != "vLLM":
                if marked:
                    errors.append(
                        f"{label}: {mark} serves vLLM rows only, the row's engine is "
                        f"{implementation.get('inference_engine')!r}"
                    )
                continue
            for device, spec, why_not in _row_leaves(
                model_name, implementation, spec_list
            ):
                if spec is None:
                    if marked:
                        errors.append(
                            f"{label} on {device}: the row is marked {mark}, but it does "
                            f"not resolve in the dev catalog: {why_not}"
                        )
                    continue
                agentic = is_agentic_models_spec(spec)
                if marked and not agentic:
                    errors.append(
                        f"{label} on {device}: the row is marked {mark}, but its "
                        f"implementation {spec.impl.impl_name} lives in {spec.impl.repo_url}; "
                        f"remove the mark"
                    )
                elif agentic and not marked:
                    errors.append(
                        f"{label} on {device}: its implementation {spec.impl.impl_name} lives "
                        f"in {AGENTIC_MODELS_REPO_URL}, which the image built from this "
                        f"repository cannot serve; add {mark} to the row"
                    )

    if AGENTIC_IMAGE_KEY in ci_config:
        try:
            parse_agentic_image(ci_config[AGENTIC_IMAGE_KEY])
        except ValueError as exc:
            errors.append(str(exc))
    elif marked_rows:
        errors.append(
            f"{marked_rows} row(s) are marked {mark} and the configuration has no "
            f'top-level "{AGENTIC_IMAGE_KEY}" line naming the image they run on '
            f"({AGENTIC_IMAGE_REPOSITORY}:{TAG_SHAPE}; {TAG_PARTS})"
        )
    return errors


def _model_specs(catalogue: dict) -> dict:
    """The nested entries of a generated ``model_spec.json``: model > device > engine > impl."""
    specs = catalogue.get("model_specs") if isinstance(catalogue, dict) else None
    if not isinstance(specs, dict):
        raise ValueError("the catalogue must be an object with a 'model_specs' object")
    return specs


def image_catalogue(catalogue: dict, image: str) -> dict:
    """The entries of a generated ``model_spec.json`` that one image serves: those that name it.

    The server in an image reads this file when it is started with a model and a
    device and nothing else, which is all ``run.py`` passes outside dev mode. It
    then takes the default implementation of that model and device. In the whole
    catalogue that default can belong to another image: gemma-4-12B-it on P300X2
    defaults to tt-transformers, which the image built from this repository
    serves, so the agentic-models image would start that one instead of
    gemma4-12b-qb2. With only its own entries the image starts what the release
    tested on it. ValueError when no entry names the image.
    """
    kept: dict = {}
    for hf_model_repo, devices in _model_specs(catalogue).items():
        for device, engines in devices.items():
            for engine, impls in engines.items():
                for impl_id, spec in impls.items():
                    if spec.get("docker_image") != image:
                        continue
                    kept.setdefault(hf_model_repo, {}).setdefault(
                        device, {}
                    ).setdefault(engine, {})[impl_id] = spec
    if not kept:
        raise ValueError(f"no entry of the catalogue names the image {image}")
    return {**catalogue, "model_specs": kept}


def _impl_name(spec: dict) -> str:
    return (spec.get("impl") or {}).get("impl_name") or "(no impl name)"


def _started_entry(engines: dict) -> Optional[dict]:
    """The entry the server starts when it is told the model and the device only.

    ``engines`` is one model and device of a catalogue: engine > impl > entry.
    Mirrors ``find_default_impl`` of vllm-tt-metal/src/run_vllm_api_server.py with
    no ``--impl``: the entry flagged ``default_impl``, or the first one when none
    is flagged, in the order it walks (every engine, every impl in it). Any other
    entry starts only with ``--impl <name>``, which ``run.py`` does not pass.
    """
    leaves = [spec for impls in engines.values() for spec in impls.values()]
    return next(
        (
            leaf
            for leaf in leaves
            if (leaf.get("device_model_spec") or {}).get("default_impl")
        ),
        leaves[0] if leaves else None,
    )


def _repository(image) -> str:
    """An image reference without its tag or digest: the package that serves it."""
    reference = str(image or "").split("@", 1)[0]
    name, colon, tag = reference.rpartition(":")
    return name if colon and "/" not in tag else reference


def check_image_catalogue(
    catalogue: dict, published: dict, image: str
) -> Tuple[List[str], List[str]]:
    """Whether the catalogue file of a published image starts what the release says.

    ``published`` is the catalogue the release publishes (``release_model_spec.json``),
    ``catalogue`` the file in, or about to go into, ``image``. For every released
    entry that names the image, the file must hold that exact entry (model, device,
    engine, implementation), and the entry the image starts for that model and
    device must be one this image serves. One of another image is the case
    ``image_catalogue`` exists for: with the whole catalogue, the agentic-models
    image would start tt-transformers for gemma-4-12B-it on P300X2.

    Returns (errors, warnings). Another implementation of the same image is only a
    warning: it starts with ``--impl <name>``, and the image built from this
    repository ships such entries today (llama31-8b-qb2 on P300X2), so the release
    notes have to say it.
    """
    in_file = _model_specs(catalogue)
    errors: List[str] = []
    warnings: List[str] = []
    for hf_model_repo, devices in _model_specs(published).items():
        for device, engines in devices.items():
            for engine, impls in engines.items():
                for impl_id, released in impls.items():
                    if released.get("docker_image") != image:
                        continue
                    name = _impl_name(released)
                    where = f"{hf_model_repo} on {device}"
                    found = (in_file.get(hf_model_repo) or {}).get(device) or {}
                    started = _started_entry(found)
                    entry = (found.get(engine) or {}).get(impl_id)
                    if started is None:
                        errors.append(
                            f"{where}: {engine} implementation {name} is released on "
                            f"{image}, but the image's catalogue has no entry for this "
                            f"model and device"
                        )
                    elif entry is None:
                        errors.append(
                            f"{where}: {engine} implementation {name} is released on "
                            f"{image}, but the image's catalogue does not have it; the "
                            f"image starts {_impl_name(started)} for this model and device"
                        )
                    elif started is entry:
                        continue
                    elif _repository(started.get("docker_image")) != _repository(image):
                        errors.append(
                            f"{where}: the image starts {_impl_name(started)} for this "
                            f"model and device, an implementation of "
                            f"{started.get('docker_image')}, not {name}, which the "
                            f"release publishes on {image}"
                        )
                    else:
                        warnings.append(
                            f"{where}: impl {name} starts only with '--impl {name}'; "
                            f"the image starts {_impl_name(started)} for this model "
                            f"and device"
                        )
    return errors, warnings


_ASSIGNMENT_RE = re.compile(r"(?:^|\s)([A-Za-z_][A-Za-z0-9_]*)=(\S+)")
_VARIABLE_RE = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?")


def container_user_id(image_config: dict) -> Optional[int]:
    """The id the build of an image gave ``container_app_user``, or None when unknown.

    Read from the build history in the image configuration (``crane config``): the
    ``useradd`` command of the Dockerfile. BuildKit records a RUN with the build
    arguments it saw, ``RUN |1 CONTAINER_APP_UID=1000 /bin/sh -c useradd -u
    ${CONTAINER_APP_UID} ...``, so an id given as a build argument is found too.
    The user name and the id may both be written as variables: their values are
    taken from the ENV and ARG lines before the command, then from the RUN itself.
    """
    history = image_config.get("history") if isinstance(image_config, dict) else None
    lines = [
        entry.get("created_by") if isinstance(entry, dict) else None
        for entry in (history if isinstance(history, list) else [])
    ]
    for index in range(len(lines) - 1, -1, -1):
        created_by = lines[index]
        if not isinstance(created_by, str):
            continue
        commands = re.findall(r"\buseradd\b[^&;|\n]*", created_by)
        if not commands:
            continue
        # What the build knew at this command. The RUN's own record comes last: it
        # holds the value a build argument really had, an ARG line only its default.
        known: Dict[str, str] = {}
        for earlier in lines[:index]:
            if isinstance(earlier, str) and earlier.lstrip().startswith(
                ("ENV ", "ARG ")
            ):
                known.update(_ASSIGNMENT_RE.findall(earlier))
        known.update(_ASSIGNMENT_RE.findall(created_by))
        known = {name: value.strip("\"'") for name, value in known.items()}
        for command in commands:
            command = _VARIABLE_RE.sub(
                lambda match: known.get(match.group(1), match.group(0)), command
            )
            if (
                CONTAINER_APP_USER
                not in command.replace('"', "").replace("'", "").split()
            ):
                continue
            option = re.search(r"(?:-u|--uid)[ =]+(\S+)", command)
            if option is None:
                continue
            value = option.group(1).strip("\"'")
            if value.isdigit():
                return int(value)
    return None


def _check() -> int:
    from scripts.release.model_spec_resolver import load_dev_model_spec_sources

    ci_config = json.loads(DEFAULT_CI_CONFIG.read_text())
    specs = [source.spec for source in load_dev_model_spec_sources(DEFAULT_DEV_DIR)]
    errors = check_agentic_rows(ci_config, specs)
    for error in errors:
        print(f"::error file=.github/workflows/models-ci-config.json::{error}")
    if errors:
        print(f"❌ {len(errors)} problem(s) with the agentic-models rows")
        return 1
    image = agentic_image_from_ci_config(ci_config)
    print(
        "✅ agentic-models rows are consistent with the catalog"
        + (f"; image: {image.reference}" if image else "; no image pinned")
    )
    return 0


def _image_catalogue(args) -> int:
    own = image_catalogue(json.loads(args.catalogue.read_text()), args.image)
    args.out.write_text(json.dumps(own, indent=2))
    entries = sum(
        len(impls)
        for devices in own["model_specs"].values()
        for engines in devices.values()
        for impls in engines.values()
    )
    print(f"catalogue of {args.image}: {entries} entr{'y' if entries == 1 else 'ies'}")
    return 0


def _check_image_catalogue(args) -> int:
    errors, warnings = check_image_catalogue(
        json.loads(args.catalogue.read_text()),
        json.loads(args.published.read_text()),
        args.image,
    )
    # Not a stop: an entry like this is released today as well (a second
    # implementation in the image built from this repository). Said out loud so
    # that the release notes can tell a customer to pass --impl.
    if not args.errors_only:
        for warning in warnings:
            print(f"::warning::{warning}")
    for error in errors:
        print(f"::error::{error}")
    if errors:
        return 1
    print(
        f"catalogue of {args.image}: every released entry that names the image is in "
        f"it, and the image starts it or another implementation of its own"
    )
    return 0


def _check_image_user(args) -> int:
    uid = container_user_id(json.loads(args.config.read_text()))
    # Unknown stops as well: the layer would give the home folder to user id 1000
    # without knowing whether the server runs as that user, and no later step of
    # the release looks at it (the tt-shield run tested the image without the layer).
    if uid is None:
        raise ValueError(
            f"the build history of the agentic-models image does not say which user id "
            f"{CONTAINER_APP_USER} has. The release adds the catalogue file as a layer "
            f"owned by user id {CONTAINER_APP_UID}; with another id the server would lose "
            f"write access to its home folder. Build the image with the id given "
            f"explicitly, useradd -u {CONTAINER_APP_UID} ... {CONTAINER_APP_USER} (the "
            f"history records it), or teach container_user_id the form this image uses."
        )
    if uid != CONTAINER_APP_UID:
        raise ValueError(
            f"the agentic-models image was built with {CONTAINER_APP_USER} as user id "
            f"{uid}. The release adds the catalogue file as a layer owned by user id "
            f"{CONTAINER_APP_UID}, which would take the home folder away from the user "
            f"the server runs as. Build the image with CONTAINER_APP_UID="
            f"{CONTAINER_APP_UID} (the default of its Dockerfile)."
        )
    print(f"{CONTAINER_APP_USER} has user id {uid}, the one the catalogue layer uses.")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="The agentic-models rows and image of models-ci-config.json. "
        "Without a command: check the repository's configuration against the catalog."
    )
    commands = parser.add_subparsers(dest="command")
    own = commands.add_parser(
        "image-catalogue",
        help="Write the entries of a generated model_spec.json that name one image",
    )
    own.add_argument(
        "--catalogue", type=Path, required=True, help="The generated model_spec.json"
    )
    own.add_argument("--image", required=True, help="The published image")
    own.add_argument(
        "--out", type=Path, required=True, help="Where to write the result"
    )
    own.set_defaults(run=_image_catalogue)

    check = commands.add_parser(
        "check-image-catalogue",
        help="Stop when the catalogue file of an image does not start what the release "
        "publishes on it",
    )
    check.add_argument(
        "--catalogue", type=Path, required=True, help="The catalogue file of the image"
    )
    check.add_argument(
        "--published",
        type=Path,
        required=True,
        help="The catalogue the release publishes (release_model_spec.json)",
    )
    check.add_argument("--image", required=True, help="The published image")
    check.add_argument(
        "--errors-only",
        action="store_true",
        help="Leave out the warnings: given when the file was made",
    )
    check.set_defaults(run=_check_image_catalogue)

    user = commands.add_parser(
        "check-image-user",
        help=f"Stop when the image gives {CONTAINER_APP_USER} another id than {CONTAINER_APP_UID}",
    )
    user.add_argument(
        "--config", type=Path, required=True, help="Output of `crane config <image>`"
    )
    user.set_defaults(run=_check_image_user)
    args = parser.parse_args(argv)

    if args.command is None:
        return _check()
    try:
        return args.run(args)
    except (OSError, ValueError) as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
