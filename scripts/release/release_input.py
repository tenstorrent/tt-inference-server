#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""release_input.yaml: the list of what one release contains.

``.github/workflows/models-ci-config.json`` marks the release *candidates* (rows with
a ``release`` flag). tt-shield's Release run tests every one of them and never reads
this file. ``release_input.yaml``, in this folder, names the candidates one release
actually ships; only the Release Automation reads it.

An entry is released only when it is in both files. The match uses four values:
model, engine, implementation and device (``ReleaseCombo``). An entry without an
``impl`` line means the default implementation, as in models-ci-config.json.
Candidates that are not listed are not touched: their pins stay as in their last
release, and a failed test of one does not block the release.

The file stays empty on main. On stable it keeps the list of the last release until
the pull request of the next release rewrites it. The empty file::

    schema: tt-inference-server/release-input/1
    version: ""
    models: []

What stops a release (each raises ``ValueError`` with the reason):

* the list is empty: nothing to release;
* ``version`` differs from the VERSION file: the list is left from another release;
* a listed entry has no release candidate in models-ci-config.json;
* a listed entry is served from the agentic-models image and the config pins none.

The workflow reads the plan as ``KEY=VALUE`` lines::

    python3 scripts/release/release_input.py plan --version "$(cat VERSION)"
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.release.agentic_models import (  # noqa: E402
    AGENTIC_IMAGE_KEY,
    AGENTIC_MODELS_IMAGE_SOURCE,
    agentic_image_from_ci_config,
    agentic_release_image,
)
from scripts.release.model_spec_resolver import (  # noqa: E402
    ReleaseCombo,
    ci_device,
    ci_device_label,
    collect_release_combos,
)
from workflows.workflow_types import DeviceTypes, InferenceEngine  # noqa: E402

SCHEMA_ID = "tt-inference-server/release-input/1"
DEFAULT_RELEASE_INPUT = REPO_ROOT / "scripts" / "release" / "release_input.yaml"
DEFAULT_CI_CONFIG = REPO_ROOT / ".github" / "workflows" / "models-ci-config.json"

# The image family of rows served from the agentic-models image. The other families
# are the engines whose image tt-shield builds: vllm, media, forge.
AGENTIC_FAMILY = "agentic"

_TOP_LEVEL_KEYS = ("schema", "version", "models")
_ENTRY_KEYS = ("model", "engine", "impl", "devices")
_REQUIRED_ENTRY_KEYS = ("model", "engine", "devices")

MatchKey = Tuple[str, InferenceEngine, DeviceTypes, Optional[str]]

# The engine names of models-ci-config.json (its schema's enum).
_ENGINE_LABELS = {
    InferenceEngine.VLLM: "vLLM",
    InferenceEngine.MEDIA: "MEDIA",
    InferenceEngine.FORGE: "FORGE",
    InferenceEngine.TRAINING: "TRAINING",
}


def _label(
    model: str, engine: InferenceEngine, device: DeviceTypes, impl: Optional[str]
) -> str:
    """One entry the way both files spell it, for messages."""
    implementation = f"impl {impl}" if impl else "default impl"
    return (
        f"{model} [{_ENGINE_LABELS.get(engine, engine.name)}, {implementation}] "
        f"on {ci_device_label(device)}"
    )


@dataclass(frozen=True)
class ReleaseInputEntry:
    """One listed entry: one model on one device with one engine and one implementation."""

    model_name: str
    engine: InferenceEngine
    device: DeviceTypes
    impl: Optional[str] = None

    @property
    def key(self) -> MatchKey:
        return (self.model_name, self.engine, self.device, self.impl)

    @property
    def label(self) -> str:
        return _label(self.model_name, self.engine, self.device, self.impl)


@dataclass(frozen=True)
class ReleaseInput:
    version: str
    entries: Tuple[ReleaseInputEntry, ...]
    source: str = "release_input.yaml"

    def require_version(self, version: str) -> None:
        """Stop unless the list was written for the release being cut."""
        if self.version != version:
            raise ValueError(
                f"{self.source} is for version {self.version!r} and the VERSION file says "
                f"{version!r}: the list is left from another release. Fill it for this "
                f"release in the pull request that bumps VERSION."
            )


def _require_keys(mapping: dict, allowed, required, where: str) -> None:
    for key in mapping:
        if key not in allowed:
            raise ValueError(
                f"{where}: unknown key {key!r} (allowed: {', '.join(allowed)})"
            )
    for key in required:
        if key not in mapping:
            raise ValueError(f"{where}: missing {key!r}")


def _parse_entry(raw, index: int, source: str) -> List[ReleaseInputEntry]:
    where = f"{source}: models[{index}]"
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a mapping, got {raw!r}")
    _require_keys(raw, _ENTRY_KEYS, _REQUIRED_ENTRY_KEYS, where)

    model = raw["model"]
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"{where}: model must be a non-empty string, got {model!r}")
    where = f"{source}: {model}"

    raw_engine = raw["engine"]
    try:
        engine = InferenceEngine.from_string(raw_engine)
    except (KeyError, AttributeError) as exc:
        raise ValueError(
            f"{where}: engine {raw_engine!r} is not one of "
            f"{', '.join(_ENGINE_LABELS.values())}"
        ) from exc

    impl = raw.get("impl")
    if "impl" in raw and (not isinstance(impl, str) or not impl.strip()):
        raise ValueError(
            f"{where}: impl must be a non-empty string, got {impl!r}; leave the line "
            f"out for the default implementation"
        )

    raw_devices = raw["devices"]
    if not isinstance(raw_devices, list) or not raw_devices:
        raise ValueError(
            f"{where}: devices must be a non-empty list of device names, got {raw_devices!r}"
        )
    try:
        return [
            ReleaseInputEntry(model, engine, ci_device(device), impl)
            for device in raw_devices
        ]
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from exc


def parse_release_input(document, source: str = "release_input.yaml") -> ReleaseInput:
    """Check a loaded release input document and return its entries, one per device."""
    if not isinstance(document, dict):
        raise ValueError(f"{source} must be a mapping with schema, version and models")
    _require_keys(document, _TOP_LEVEL_KEYS, _TOP_LEVEL_KEYS, source)
    if document["schema"] != SCHEMA_ID:
        raise ValueError(
            f"{source}: schema must be {SCHEMA_ID!r}, got {document['schema']!r}"
        )
    version = document["version"]
    if not isinstance(version, str):
        raise ValueError(
            f'{source}: version must be a quoted string such as "0.28.0", got {version!r}'
        )
    models = document["models"]
    if not isinstance(models, list):
        raise ValueError(f"{source}: models must be a list, got {models!r}")

    entries: List[ReleaseInputEntry] = []
    seen = set()
    for index, raw in enumerate(models):
        for entry in _parse_entry(raw, index, source):
            if entry.key in seen:
                raise ValueError(f"{source}: {entry.label} is listed twice")
            seen.add(entry.key)
            entries.append(entry)
    return ReleaseInput(version=version, entries=tuple(entries), source=source)


def load_release_input(path) -> ReleaseInput:
    """Read and check a release input file."""
    # Imported here: the release scripts import this module for its types, and a run
    # of one of them by hand without a list must not need ruamel.yaml.
    from ruamel.yaml import YAML
    from ruamel.yaml.error import YAMLError

    path = Path(path)
    if not path.is_file():
        raise ValueError(f"release input file not found: {path}")
    yaml = YAML(typ="safe")
    # A repeated key would silently drop one of the two values.
    yaml.allow_duplicate_keys = False
    try:
        document = yaml.load(path.read_text())
    except YAMLError as exc:
        problem = " ".join(str(exc).split())
        if "duplicate key" in problem:
            raise ValueError(f"{path.name}: duplicate key: {problem}") from exc
        raise ValueError(f"{path.name} is not valid YAML: {problem}") from exc
    return parse_release_input(document, source=path.name)


def select_release_combos(
    combos: Iterable[ReleaseCombo], release_input: ReleaseInput
) -> List[ReleaseCombo]:
    """The release candidates a release input lists, in the order of the candidates.

    Raises ValueError when the list is empty or names an entry that is not a candidate.
    """
    candidates = list(combos)
    if not release_input.entries:
        raise ValueError(
            f"{release_input.source} lists no models: nothing to release. Fill it in "
            f"the pull request that bumps VERSION, then start the Release Automation."
        )

    by_key: Dict[MatchKey, ReleaseCombo] = {
        (c.model_name, c.engine, c.device, c.impl): c for c in candidates
    }
    unmatched = [entry for entry in release_input.entries if entry.key not in by_key]
    if unmatched:
        lines = [
            f"{len(unmatched)} entr{'y' if len(unmatched) == 1 else 'ies'} of "
            f"{release_input.source} ha{'s' if len(unmatched) == 1 else 've'} no release "
            f"candidate in models-ci-config.json (same model, engine, impl and device, "
            f"with a release flag):"
        ]
        for entry in unmatched:
            lines.append(f"  - {entry.label}")
            same_model = [c for c in candidates if c.model_name == entry.model_name]
            if same_model:
                lines.append("    release candidates of this model:")
                lines.extend(
                    f"      {_label(c.model_name, c.engine, c.device, c.impl)}"
                    for c in same_model
                )
            else:
                lines.append("    this model has no release candidate at all")
        raise ValueError("\n".join(lines))

    listed = {entry.key for entry in release_input.entries}
    return [
        c for c in candidates if (c.model_name, c.engine, c.device, c.impl) in listed
    ]


def collect_release_scope(
    ci_config: dict, release_input: Optional[ReleaseInput] = None
) -> List[ReleaseCombo]:
    """The scope of a release: the listed candidates, or every candidate without a list.

    The Release Automation always passes the list. Without one the release scripts
    keep their behaviour from before the file existed, for runs by hand.
    """
    combos = collect_release_combos(ci_config)
    if release_input is None:
        return combos
    return select_release_combos(combos, release_input)


def release_family(combo: ReleaseCombo) -> str:
    """The image family a released row belongs to: its engine, or the agentic-models image."""
    if combo.image_source == AGENTIC_MODELS_IMAGE_SOURCE:
        return AGENTIC_FAMILY
    return combo.engine.value.lower()


def release_families(combos: Iterable[ReleaseCombo]) -> List[str]:
    """The image families a release ships, sorted."""
    return sorted({release_family(combo) for combo in combos})


def plan(release_input_path, ci_config_path, version: str) -> Dict[str, str]:
    """What the Release Automation needs to know before it starts, as single-line values.

    Raises ValueError on every case that stops a release (module docstring).
    """
    release_input = load_release_input(release_input_path)
    ci_config = json.loads(Path(ci_config_path).read_text())
    # The empty list first: it is the state of the file on main and before the first
    # release, and "nothing to release" says more than a version mismatch with "".
    scope = collect_release_scope(ci_config, release_input)
    release_input.require_version(version)

    families = release_families(scope)
    if InferenceEngine.TRAINING.value.lower() in families:
        raise ValueError(
            f"{release_input.source} lists a TRAINING engine entry, which release-automation.yml "
            "does not promote yet (supported built families: vllm, media, forge)"
        )
    image = release_image = ""
    if AGENTIC_FAMILY in families:
        pinned = agentic_image_from_ci_config(ci_config)
        if pinned is None:
            raise ValueError(
                f"{release_input.source} lists an entry served from the agentic-models "
                f"image and models-ci-config.json has no {AGENTIC_IMAGE_KEY} line"
            )
        image = pinned.reference
        release_image = agentic_release_image(version, pinned)
    return {
        "RELEASE_ENTRIES": str(len(scope)),
        "RELEASE_FAMS": " ".join(families),
        "AGENTIC_IMAGE": image,
        "AGENTIC_RELEASE_IMAGE": release_image,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Read and check release_input.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    plan_parser = commands.add_parser(
        "plan", help="Print KEY=VALUE lines for the Release Automation, or stop"
    )
    plan_parser.add_argument(
        "--release-input", type=Path, default=DEFAULT_RELEASE_INPUT
    )
    plan_parser.add_argument("--ci-config", type=Path, default=DEFAULT_CI_CONFIG)
    plan_parser.add_argument(
        "--version", required=True, help="The release version (the VERSION file)"
    )
    args = parser.parse_args(argv)

    try:
        values = plan(args.release_input, args.ci_config, args.version)
    except (OSError, ValueError) as exc:
        # One annotation: GitHub shows only the first line of a message as its title.
        message = str(exc)
        print(f"::error::{message.splitlines()[0]}", file=sys.stderr)
        for line in message.splitlines()[1:]:
            print(line, file=sys.stderr)
        return 1
    for key, value in values.items():
        print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
