#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

import argparse
import getpass
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

# Add the script's directory to the Python path for zero-setup.
project_root = Path(__file__).resolve().parent.parent
if project_root not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.pinned_artifacts import get_pinned_revision
from workflows.model_spec import ModelSpec
from workflows.utils import (
    can_prompt_interactively,
    get_default_persistent_volume_root,
    resolve_hf_snapshot_dir,
    write_dotenv,
)
from workflows.validate_setup import _try_fix_path_permissions_for_uid
from workflows.workflow_types import (
    InferenceEngine,
    ModelSource,
    ModelType,
    WorkflowVenvType,
)
from workflows.workflow_venvs import VENV_CONFIGS

logger = logging.getLogger("run_log")


def _pinned_snapshot(hub_cache: Path, hf_repo: str, revision: str) -> Path:
    return (
        hub_cache / ("models--" + hf_repo.replace("/", "--")) / "snapshots" / revision
    )


def _dir_bytes(path: Path) -> int:
    """Total bytes under path, including partial *.incomplete download staging."""
    total = 0
    for f in path.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            continue  # renamed or removed mid-walk by the downloader
    return total


# Optional keys of a spec's `metadata` that shape a host weight download:
#   hf_download_excludes: extra `hf download --exclude` globs, on top of `original/**`.
#   hf_required_globs: globs that must each match under the weights dir before it counts as
#     complete; the generic format check accepts any one safetensors file.
#   hf_extra_files: [{repo, filename, local_subdir, env_var}] single files from other repos.
#     --host-volume fetches each into <weights dir>/<local_subdir>/ after the snapshot.
#     --host-hf-cache fetches each into its own repo entry of the cache, mounts that file
#     into the container and sets env_var, the variable the server reads the file's path
#     from, to the mounted path. env_var is optional, and needed for --host-hf-cache.
#   checkpoint_layout: "mistral" for a Mistral-native checkpoint (params.json, tekken.json,
#     consolidated*.safetensors and consolidated.safetensors.index.json, no config.json).
#     The weights check then requires params.json, tekken.json and every shard the index
#     names, pinned or not. Unset: the Hugging Face layouts below, unchanged.
MISTRAL_LAYOUT = "mistral"
MISTRAL_INDEX = "consolidated.safetensors.index.json"
MISTRAL_SIDE_FILES = {"params.json", "tekken.json"}


def _is_mistral_layout(model_spec: ModelSpec) -> bool:
    return model_spec.metadata.get("checkpoint_layout") == MISTRAL_LAYOUT


def _hf_download_exclude_args(model_spec: ModelSpec) -> list:
    args = []
    for pattern in [
        "original/**",
        *model_spec.metadata.get("hf_download_excludes", []),
    ]:
        args.extend(["--exclude", pattern])
    return args


def _missing_spec_files(model_spec: ModelSpec, weights_dir: Path) -> list:
    """The globs the spec's metadata requires that match nothing under weights_dir, plus
    any interrupted `hf download` staging file (a resumable download that never finished)."""
    missing = [
        pattern
        for pattern in model_spec.metadata.get("hf_required_globs", [])
        if not any(weights_dir.glob(pattern))
    ]
    missing.extend(
        str(p.relative_to(weights_dir)) for p in weights_dir.rglob("*.incomplete")
    )
    return missing


# Runs with python3 in a throwaway container of the model's image, the model's
# Docker volume mounted read-only (see _docker_volume_has_usable_weights).
# args: cache_root, then candidate dirs relative to cache_root. For each
# candidate that exists it prints the files there with their sizes (links
# followed, a broken one left out), the text of its checkpoint indexes
# (*.index.json), and, for a Hugging Face cache, any blob still being
# downloaded. For a Hugging Face cache the candidate is the snapshot refs/main
# names, as offline loads use.
_VOLUME_WEIGHTS_LISTING_SCRIPT = """
import json
import os
import sys

cache_root, candidates = sys.argv[1], sys.argv[2:]
found = {}
for candidate in candidates:
    path = os.path.join(cache_root, candidate)
    partial = []
    ref = os.path.join(path, "refs", "main")
    if os.path.isfile(ref):
        blobs = os.path.join(path, "blobs")
        if os.path.isdir(blobs):
            partial = [n for n in os.listdir(blobs) if n.endswith(".incomplete")]
        with open(ref) as handle:
            path = os.path.join(path, "snapshots", handle.read().strip())
    if not os.path.isdir(path):
        continue
    files = {}
    for dirpath, _, filenames in os.walk(path):
        for name in filenames:
            full = os.path.join(dirpath, name)
            try:
                files[os.path.relpath(full, path)] = os.stat(full).st_size
            except OSError:
                continue
    indexes = {}
    for name in files:
        if name.endswith(".index.json") and os.sep not in name:
            with open(os.path.join(path, name)) as handle:
                indexes[name] = handle.read()
    found[candidate] = {"files": files, "indexes": indexes, "partial": partial}
print(json.dumps(found))
""".strip()


def _mirror_volume_listing(root: Path, listing: dict) -> None:
    """Lay out a listing from _VOLUME_WEIGHTS_LISTING_SCRIPT under root as
    placeholder files: one byte for a non-empty file, none for an empty one,
    and the real checkpoint indexes. That is all check_model_weights_dir reads."""
    root.mkdir(parents=True, exist_ok=True)
    for name, size in listing["files"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            continue
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0" if size else b"")
    for name, text in listing["indexes"].items():
        if (root / name).is_file():  # laid out above
            (root / name).write_text(text)


@dataclass
class HfCacheExtraFile:
    """One `hf_extra_files` entry of the spec as --host-hf-cache serves it."""

    repo: str
    filename: str
    local_subdir: str
    env_var: str  # the variable the server reads the file's path from
    # Newest snapshot of the repo that holds the file, and the file in it; None
    # when the cache lacks the file.
    host_snapshot_dir: Optional[Path]
    host_path: Optional[Path]
    container_path: Path  # where the file is mounted, read-only


@dataclass
class SetupConfig:
    # Environment configuration parameters
    model_spec: ModelSpec
    host_volume: str = None  # --host-volume: host bind mount dir for cache_root
    host_hf_cache: str = None  # --host-hf-cache: host HF cache dir for readonly weights
    host_weights_dir: str = (
        None  # --host-weights-dir: host dir with pre-downloaded weights
    )
    local_server: bool = False
    model_source: str = os.getenv(
        "MODEL_SOURCE", ModelSource.HUGGINGFACE.value
    )  # Either 'huggingface', 'local' or 'noaction'
    docker_volume_name: str = ""
    persistent_volume_root: Path = None
    host_model_volume_root: Path = None
    host_tt_metal_cache_dir: Path = None
    host_model_weights_snapshot_dir: Path = None
    host_model_weights_mount_dir: Path = None
    containter_user_home: Path = Path("/home/container_app_user/")
    cache_root: Path = containter_user_home / "cache_root"
    container_model_spec_dir: Path = containter_user_home / "model_spec"
    container_tt_metal_cache_dir: Path = None
    container_model_weights_snapshot_dir: Path = None
    container_model_weights_mount_dir: Path = None
    container_model_weights_path: Path = None
    repo_root: str = ""
    repacked_str: str = ""
    model_weights_format: str = ""
    container_readonly_model_weights_dir: Path = None
    # --host-hf-cache: the spec's hf_extra_files as the cache holds them; None otherwise
    hf_cache_extra_files: list = None

    def __post_init__(self):
        self._infer_data()
        self._validate_data()

    def _infer_data(self):
        self.repo_root = str(Path(__file__).resolve().parent.parent)
        self.docker_volume_name = (
            f"volume_id_{self.model_spec.impl.impl_id}-{self.model_spec.model_name}"
        )

        if self.local_server and not self.host_volume:
            self.host_volume = str(
                get_default_persistent_volume_root(Path(self.repo_root))
            )
        if self.host_volume:
            self.host_volume = str(Path(self.host_volume).expanduser().resolve())
            self.persistent_volume_root = Path(self.host_volume)
            volume_dir_name = (
                f"volume_id_{self.model_spec.impl.impl_id}"
                f"-{self.model_spec.model_name}"
                f"-v{self.model_spec.version}"
            )
            self.host_model_volume_root = self.persistent_volume_root / volume_dir_name
            self.host_tt_metal_cache_dir = (
                self.host_model_volume_root
                / "tt_metal_cache"
                / f"cache_{self.model_spec.model_name}"
            )

        if self.host_hf_cache:
            self.host_hf_cache = str(Path(self.host_hf_cache).expanduser().resolve())
        if self.host_weights_dir:
            self.host_weights_dir = str(
                Path(self.host_weights_dir).expanduser().resolve()
            )

        # container paths (always set)
        self.container_tt_metal_cache_dir = (
            self.cache_root / "tt_metal_cache" / f"cache_{self.model_spec.model_name}"
        )
        self.container_model_weights_path = (
            self.cache_root / "weights" / self.model_spec.model_name
        )

        # --host-hf-cache: readonly mount of host HF cache for weights
        if self.host_hf_cache and self.model_source == ModelSource.HUGGINGFACE.value:
            self.container_readonly_model_weights_dir = (
                self.containter_user_home / "readonly_weights_mount"
            )
            self.container_model_weights_mount_dir = (
                self.container_readonly_model_weights_dir / self.model_spec.model_name
            )
            revision = get_pinned_revision(self.model_spec)
            snapshot_dir = (
                _pinned_snapshot(
                    Path(self.host_hf_cache) / "hub",
                    self.model_spec.hf_weights_repo,
                    revision,
                )
                if revision
                else resolve_hf_snapshot_dir(
                    self.model_spec.hf_weights_repo, Path(self.host_hf_cache)
                )
            )
            if snapshot_dir:
                self.update_host_model_weights_snapshot_dir(snapshot_dir)
            self.resolve_hf_cache_extra_files()

        # --host-weights-dir: direct bind mount of pre-downloaded weights
        elif self.host_weights_dir:
            host_weights_path = Path(self.host_weights_dir)
            self.container_readonly_model_weights_dir = (
                self.containter_user_home / "readonly_weights_mount"
            )
            self.container_model_weights_mount_dir = (
                self.container_readonly_model_weights_dir / host_weights_path.name
            )
            self.host_model_weights_mount_dir = host_weights_path
            self.container_model_weights_path = self.container_model_weights_mount_dir

        # Local source: separate readonly bind mount
        elif self.model_source == ModelSource.LOCAL.value:
            self.container_readonly_model_weights_dir = (
                self.containter_user_home / "readonly_weights_mount"
            )
            self.container_model_weights_mount_dir = (
                self.container_readonly_model_weights_dir / self.model_spec.model_name
            )
            model_weights_dir = os.getenv("MODEL_WEIGHTS_DIR")
            if model_weights_dir:
                self.update_host_model_weights_mount_dir(Path(model_weights_dir))
        elif self.model_source == ModelSource.NOACTION.value:
            pass

        # Host-volume downloads run as the runner UID. Mount the exact pinned
        # snapshot read-only so the container UID never needs to create a second
        # cache under a host-owned weights directory.
        if (
            self.host_model_volume_root
            and not self.host_weights_dir
            and not self.host_hf_cache
            and self.model_source == ModelSource.HUGGINGFACE.value
        ):
            revision = get_pinned_revision(self.model_spec)
            if revision:
                self.container_readonly_model_weights_dir = (
                    self.containter_user_home / "readonly_weights_mount"
                )
                self.container_model_weights_mount_dir = (
                    self.container_readonly_model_weights_dir
                    / self.model_spec.model_name
                )
                self.update_host_model_weights_snapshot_dir(
                    _pinned_snapshot(
                        self.host_model_volume_root / "weights" / "hub",
                        self.model_spec.hf_weights_repo,
                        revision,
                    )
                )

    def _validate_data(self):
        # Validate that model_source is a valid enum value
        try:
            ModelSource(self.model_source)
        except ValueError:
            raise ValueError("⛔ Invalid model source.")

    def update_host_model_weights_snapshot_dir(
        self, host_model_weights_snapshot_dir, repo_path_filter=None
    ):
        assert self.model_source == ModelSource.HUGGINGFACE.value, (
            "⛔ update_host_model_weights_snapshot_dir only supported for huggingface model source."
        )
        if host_model_weights_snapshot_dir:
            if repo_path_filter:
                self.host_model_weights_snapshot_dir = (
                    host_model_weights_snapshot_dir / repo_path_filter
                )
                self.host_model_weights_mount_dir = (
                    self.host_model_weights_snapshot_dir.parent.parent.parent
                )
            else:
                self.host_model_weights_snapshot_dir = host_model_weights_snapshot_dir
                self.host_model_weights_mount_dir = (
                    self.host_model_weights_snapshot_dir.parent.parent
                )
            self.container_model_weights_snapshot_dir = (
                self.container_model_weights_mount_dir
                / self.host_model_weights_snapshot_dir.relative_to(
                    self.host_model_weights_mount_dir
                )
            )
            # container_model_weights_path is where weights are loaded from
            self.container_model_weights_path = (
                self.container_model_weights_snapshot_dir
            )

    def resolve_hf_cache_extra_files(self):
        """Find each `hf_extra_files` entry of the spec in its own repo entry of the cache.

        The check of the weights, the mounts and the env of the container all read
        the result. Called again after a download into the cache."""
        self.hf_cache_extra_files = []
        for extra in self.model_spec.metadata.get("hf_extra_files", []):
            if not extra.get("env_var"):
                raise ValueError(
                    f"⛔ --host-hf-cache: the hf_extra_files entry for "
                    f"{extra['filename']} of {self.model_spec.model_name} has no "
                    "env_var, so the server could not find the file. Name the "
                    "variable the server reads its path from, or use --host-volume."
                )
            # A later download of another file of the repo makes a newer snapshot
            # without this one, so take the newest snapshot that holds the file.
            newest = resolve_hf_snapshot_dir(extra["repo"], Path(self.host_hf_cache))
            snapshots = sorted(
                newest.parent.iterdir() if newest else [],
                key=lambda snapshot: snapshot.stat().st_mtime,
                reverse=True,
            )
            snapshot_dir = next(
                (s for s in snapshots if (s / extra["filename"]).is_file()), None
            )
            self.hf_cache_extra_files.append(
                HfCacheExtraFile(
                    repo=extra["repo"],
                    filename=extra["filename"],
                    local_subdir=extra["local_subdir"],
                    env_var=extra["env_var"],
                    host_snapshot_dir=snapshot_dir,
                    host_path=snapshot_dir and snapshot_dir / extra["filename"],
                    container_path=self.container_readonly_model_weights_dir
                    / "extra_files"
                    / extra["local_subdir"]
                    / extra["filename"],
                )
            )

    def update_host_model_weights_mount_dir(self, host_model_weights_mount_dir):
        assert self.model_source == ModelSource.LOCAL.value, (
            "⛔ update_host_model_weights_mount_dir only supported for local model source."
        )
        self.host_model_weights_mount_dir = host_model_weights_mount_dir
        if self.host_model_weights_mount_dir.exists():
            self.container_model_weights_mount_dir = (
                self.container_readonly_model_weights_dir
                / self.host_model_weights_mount_dir.name
            )
            # container_model_weights_path is where weights are loaded from
            self.container_model_weights_path = self.container_model_weights_mount_dir


def http_request(
    url: str, method: str = "GET", headers: Dict[str, str] = None, timeout: float = 30
) -> Tuple[bytes, int, dict]:
    headers = headers or {}
    req = urllib.request.Request(url, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read(), resp.getcode(), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.read(), e.getcode(), dict(e.headers)
    except Exception as e:
        logger.error(f"⛔ Error making {method} request to {url}: {e}")
        raise Exception from e


class HostSetupManager:
    def __init__(
        self,
        model_spec: ModelSpec,
        automatic: bool = False,
        jwt_secret: str = None,
        hf_token: str = None,
        host_volume: str = None,
        host_hf_cache: str = None,
        host_weights_dir: str = None,
        image_user: str = None,
        local_server: bool = False,
        package_provides_weights: bool = False,
        interactive: bool = False,
    ):
        self.model_spec = model_spec
        self.automatic = automatic
        self.interactive = interactive
        self.setup_config = SetupConfig(
            model_spec=model_spec,
            host_volume=host_volume,
            host_hf_cache=host_hf_cache,
            host_weights_dir=host_weights_dir,
            local_server=local_server,
            # An admitted immutable package is the runtime weight source.  Do
            # not apply the Hugging Face download/repack contract (including
            # its host-RAM heuristic) to that path.
            model_source=(
                ModelSource.NOACTION.value
                if package_provides_weights
                else os.getenv("MODEL_SOURCE", ModelSource.HUGGINGFACE.value)
            ),
        )
        self.jwt_secret = jwt_secret
        self.hf_token = hf_token
        self.image_user = int(image_user) if image_user else None

    def check_model_weights_dir(self, host_weights_dir: Path) -> bool:
        if not host_weights_dir or not host_weights_dir.exists():
            logger.warning(
                f"Weights directory does not exist for {self.model_spec.model_name}."
            )
            return False

        mistral_layout = _is_mistral_layout(self.model_spec)
        index_name = self.model_spec.metadata.get(
            "checkpoint_index",
            MISTRAL_INDEX if mistral_layout else "model.safetensors.index.json",
        )
        # checkpoint_tokenizer_file: where a checkpoint keeps its tokenizers-format tokenizer when it is not
        # tokenizer.json at the top level (e.g. a tiktoken tokenizer with a tokenizer-compat/ copy).
        tokenizer_file = self.model_spec.metadata.get(
            "checkpoint_tokenizer_file", "tokenizer.json"
        )
        require_index = mistral_layout or bool(
            self.model_spec.metadata.get("checkpoint_index")
        )
        side_files = (
            MISTRAL_SIDE_FILES if mistral_layout else {"config.json", tokenizer_file}
        )
        if (mistral_layout or get_pinned_revision(self.model_spec)) and (
            require_index or (host_weights_dir / index_name).exists()
        ):
            # A matching glob accepts a partial download or a broken symlink.
            # Require every shard named by the pinned checkpoint's index.
            try:
                index = json.loads((host_weights_dir / index_name).read_text())
                shards = set(index["weight_map"].values())
                if not shards:
                    raise ValueError("checkpoint index has no weight shards")
                for filename in shards | side_files:
                    path = host_weights_dir / filename
                    with path.open("rb") as handle:
                        if not handle.read(1):
                            raise ValueError(f"empty checkpoint file: {filename}")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                logger.warning("Incomplete pinned checkpoint: %s", exc)
                return False

        missing = _missing_spec_files(self.model_spec, host_weights_dir)
        missing += self._missing_extra_files(host_weights_dir)
        if missing:
            logger.warning(
                f"Incomplete model setup for {self.model_spec.model_name}, "
                f"missing or partial: {missing}"
            )
            return False

        # Define supported model formats
        model_formats = [
            {
                "format_name": "meta",
                "weights_format": "*.pth",
                "tokenizer_format": "tokenizer.model",
                "params_format": "params.json",
            },
            {
                "format_name": "hf",
                "weights_format": "model*.safetensors",
                "tokenizer_format": tokenizer_file,
                "params_format": "config.json",
            },
            {
                # Some checkpoints keep the legacy shard prefix for safetensors
                # (K2-Horizon-7B: pytorch_model-00001-of-00036.safetensors).
                "format_name": "hf",
                "weights_format": "pytorch_model*.safetensors",
                "tokenizer_format": tokenizer_file,
                "params_format": "config.json",
            },
            {
                "format_name": "hf_bin",
                "weights_format": "pytorch_model*.bin",
                "tokenizer_format": "tokenizer_config.json",
                "params_format": "config.json",
            },
            {
                "format_name": "diffusers",
                "weights_format": "**/*.safetensors",
                "tokenizer_format": "tokenizer.json",
                "params_format": "model_index.json",
                "tokenizer_optional": True,
            },
        ]
        if mistral_layout:
            model_formats = [
                {
                    "format_name": "mistral",
                    "weights_format": "consolidated*.safetensors",
                    "tokenizer_format": "tekken.json",
                    "params_format": "params.json",
                }
            ]

        # Check each format
        for fmt in model_formats:
            has_weights = bool(list(host_weights_dir.glob(fmt["weights_format"])))
            has_tokenizer = bool(list(host_weights_dir.glob(fmt["tokenizer_format"])))
            has_params = bool(list(host_weights_dir.glob(fmt["params_format"])))

            logger.info(f"has_weights: {has_weights}")
            logger.info(f"has_tokenizer: {has_tokenizer}")
            logger.info(f"has_params: {has_params}")

            if (
                has_weights
                and (has_tokenizer or fmt.get("tokenizer_optional"))
                and has_params
            ):
                self.setup_config.model_weights_format = fmt["format_name"]
                logger.info(f"Detected {fmt['format_name']} model format")
                logger.info(
                    f"✅ Setup already completed for model {self.model_spec.model_name}."
                )
                return True
        logger.warning(
            f"Incomplete model setup for {self.model_spec.model_name}. "
            f"checked: {host_weights_dir}"
        )
        return False

    def _missing_extra_files(self, weights_dir: Path) -> list:
        """The spec's hf_extra_files that are not there: under weights_dir, or, when
        weights_dir is the snapshot --host-hf-cache mounts, each in the cache entry of
        its own repo."""
        config = self.setup_config
        if (
            config.hf_cache_extra_files is not None
            and weights_dir == config.host_model_weights_snapshot_dir
        ):
            return [
                f"{extra.repo}: {extra.filename}"
                for extra in config.hf_cache_extra_files
                if not extra.host_path
            ]
        return [
            str(Path(extra["local_subdir"]) / extra["filename"])
            for extra in self.model_spec.metadata.get("hf_extra_files", [])
            if not (weights_dir / extra["local_subdir"] / extra["filename"]).is_file()
        ]

    def check_setup(self) -> bool:
        if self.setup_config.model_source == ModelSource.HUGGINGFACE.value:
            if (
                not self.setup_config.host_weights_dir
                and self.setup_config.host_model_weights_snapshot_dir
                and get_pinned_revision(self.model_spec)
            ):
                if _is_mistral_layout(self.model_spec):
                    # The snapshot of a pinned revision only links files whose
                    # download finished; the weights check requires every shard of
                    # the index, so a complete one restarts without a new setup.
                    return self.check_model_weights_dir(
                        self.setup_config.host_model_weights_snapshot_dir
                    )
                # Always let HF verify/resume the immutable snapshot; a single
                # downloaded shard must not hide a partial earlier download.
                return False
            if (
                not self.setup_config.host_hf_cache
                and not self.setup_config.host_model_volume_root
                and not self.setup_config.host_weights_dir
            ):
                return True
            if self.setup_config.host_hf_cache:
                return self.check_model_weights_dir(
                    self.setup_config.host_model_weights_snapshot_dir
                )
            if self.setup_config.host_weights_dir:
                return self.check_model_weights_dir(
                    Path(self.setup_config.host_weights_dir)
                )
            if self.setup_config.host_model_volume_root:
                if self.model_spec.model_type == ModelType.TRAINING:
                    logger.info(
                        "Training weights will be downloaded by the server into "
                        "its HF cache on first use"
                    )
                    return True
                host_weights_dir = (
                    self.setup_config.host_model_volume_root
                    / "weights"
                    / self.model_spec.model_name
                )
                return self.check_model_weights_dir(host_weights_dir)
        elif self.setup_config.model_source == ModelSource.LOCAL.value:
            return self.check_model_weights_dir(
                self.setup_config.host_model_weights_mount_dir
            )
        elif self.setup_config.model_source == ModelSource.NOACTION.value:
            logger.info("Assuming that server self-provides the weights.")
            return True
        else:
            raise ValueError("⛔ Invalid model source.")

    def _container_downloads_hf_weights(self) -> bool:
        """True when the container, not the host, downloads the weights from
        Hugging Face, so check_setup() passes with no weights on the host."""
        config = self.setup_config
        if config.model_source != ModelSource.HUGGINGFACE.value:
            return False
        if config.host_hf_cache or config.host_weights_dir:
            return False
        if config.host_model_volume_root:
            return self.model_spec.model_type == ModelType.TRAINING
        return True

    def _docker_volume_exists(self) -> bool:
        """True when this model's named Docker volume already exists."""
        try:
            result = subprocess.run(
                ["docker", "volume", "inspect", self.setup_config.docker_volume_name],
                capture_output=True,
                check=False,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0

    def _volume_weights_dirs(self) -> list:
        """Where, relative to cache_root, the container keeps the weights it
        downloads and loads them from when Hugging Face cannot be reached."""
        spec = self.model_spec
        if spec.inference_engine == InferenceEngine.VLLM.value:
            revision = get_pinned_revision(spec)
            if revision:
                # ensure_weights_available: snapshot_download into weights/hub;
                # offline, huggingface_hub returns this pinned snapshot.
                return [
                    str(
                        _pinned_snapshot(
                            Path("weights/hub"), spec.hf_model_repo, revision
                        )
                    )
                ]
            # ensure_weights_available: downloads into weights/<model_name> and
            # uses what is there when the hub is unreachable.
            return [f"weights/{spec.model_name}"]
        if spec.inference_engine in (
            InferenceEngine.MEDIA.value,
            InferenceEngine.FORGE.value,
        ):
            # tt-media-server: HF_HOME is cache_root/huggingface. Runners cache
            # under hub/, HuggingFaceUtils.download_weights directly in HF_HOME.
            repo = "models--" + spec.hf_weights_repo.replace("/", "--")
            return [f"huggingface/hub/{repo}", f"huggingface/{repo}"]
        return []

    def _docker_volume_has_usable_weights(self) -> bool:
        """True only when this model's Docker volume already holds complete
        weights where the container falls back to them if Hugging Face cannot
        be reached. Any doubt (no volume, Docker or the image not available, a
        timeout, unexpected output) counts as no, so the access check runs."""
        config = self.setup_config
        volume = config.docker_volume_name
        candidates = self._volume_weights_dirs()
        # Look the volume up first: `docker run --volume` would create it.
        if not candidates or not self._docker_volume_exists():
            return False
        # The volume is root-owned Docker storage, so read it the way
        # collect_tt_triage_logs and the cache monitor do: a throwaway container
        # of the model's image with the volume mounted read-only. --pull never:
        # this check never downloads an image; without it locally, the access
        # check runs as before.
        command = [
            "docker",
            "run",
            "--rm",
            "--pull",
            "never",
            "--network",
            "none",
            "--user",
            "0:0",
            "--volume",
            f"{volume}:{config.cache_root}:ro",
            "--entrypoint",
            "python3",
            self.model_spec.docker_image,
            "-c",
            _VOLUME_WEIGHTS_LISTING_SCRIPT,
            str(config.cache_root),
            *candidates,
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, check=False, timeout=30
            )
            if result.returncode != 0:
                raise ValueError(result.stderr.strip() or "docker run failed")
            listings = json.loads(result.stdout)
            if not isinstance(listings, dict):
                raise ValueError(f"unexpected output: {result.stdout!r}")
        except (OSError, subprocess.TimeoutExpired, TypeError, ValueError) as e:
            logger.info(
                f"Could not read Docker volume {volume} ({e}); "
                "checking Hugging Face access."
            )
            return False

        for candidate, listing in listings.items():
            if listing.get("partial"):
                logger.info(
                    f"Docker volume {volume} has an unfinished download in "
                    f"{candidate}: {listing['partial']}"
                )
                continue
            with tempfile.TemporaryDirectory() as tmp_dir:
                mirror = Path(tmp_dir) / volume / candidate
                _mirror_volume_listing(mirror, listing)
                # The rules that judge weights on a --host-volume, which has
                # the same layout, judge the named volume too.
                if self.check_model_weights_dir(mirror):
                    logger.info(
                        f"Docker volume {volume} holds complete weights in "
                        f"{candidate}; skipping the Hugging Face access check."
                    )
                    return True
        logger.info(
            f"Docker volume {volume} holds no complete weights for "
            f"{self.model_spec.model_name}; checking Hugging Face access."
        )
        return False

    def _needs_hf_access_check(self) -> bool:
        """True when check_setup() passed but the container is about to
        download the weights from Hugging Face, so HF access is checked first."""
        if not self._container_downloads_hf_weights():
            return False
        if self.interactive:
            # --interactive starts the container for manual setup (media models
            # run `sleep infinity`), not to download weights. As in run.py's
            # handle_secrets, no HF_TOKEN is expected then.
            return False
        if (
            not self.setup_config.host_model_volume_root
            and self._docker_volume_has_usable_weights()
        ):
            # The container falls back to these weights when Hugging Face
            # cannot be reached. Skip the check, as for weights on the host, so
            # restarts keep working during an HF outage. A volume that exists
            # but is empty or partial (an --interactive launch, a failed
            # startup) still gets the check.
            return False
        return True

    def check_disk_space(self) -> bool:
        if self.setup_config.model_source != ModelSource.HUGGINGFACE.value:
            return True
        if self.setup_config.host_weights_dir:
            return True
        if self.setup_config.host_hf_cache:
            check_path = self.setup_config.host_hf_cache
        elif self.setup_config.host_model_volume_root:
            check_path = str(self.setup_config.host_model_volume_root)
        else:
            return True
        total, used, free = shutil.disk_usage(check_path)
        free_gb = free // (1024**3)
        if free_gb >= self.model_spec.min_disk_gb:
            logger.info(
                f"✅ Sufficient disk space: {free_gb}GB (Required: {self.model_spec.min_disk_gb}GB)"
            )
            return True
        logger.error(
            f"❌ Insufficient disk space: {free_gb}GB (Required: {self.model_spec.min_disk_gb}GB)"
        )
        return False

    def check_ram(self) -> bool:
        try:
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        available_kb = int(line.split()[1])
                        available_gb = available_kb / (1024 * 1024)
                        break
                else:
                    logger.error("❌ Could not determine available RAM.")
                    return False
        except Exception as e:
            logger.error(f"❌ Error reading /proc/meminfo: {e}")
            return False
        if available_gb >= self.model_spec.min_ram_gb:
            logger.info(
                f"✅ Sufficient RAM: {int(available_gb)}GB (Required: {self.model_spec.min_ram_gb}GB)"
            )
            return True
        logger.error(
            f"❌ Insufficient RAM: {int(available_gb)}GB (Required: {self.model_spec.min_ram_gb}GB)"
        )
        return False

    def get_hf_env_vars(self):
        self.hf_token = self.hf_token or os.getenv("HF_TOKEN", "")
        # Prompt only on a real controlling terminal: headless callers (CI,
        # systemd, TT-Studio's uvicorn worker) proceed without a token and
        # check_hf_access decides — public repos pass anonymously, gated
        # repos fail fast with an actionable error.
        prompted = False
        if not self.hf_token and not self.automatic and can_prompt_interactively():
            self.hf_token = getpass.getpass(
                "Enter your HF_TOKEN (leave empty for public models): "
            ).strip()
            prompted = bool(self.hf_token)
        assert self.check_hf_access(self.hf_token), "⛔ HF_TOKEN validation failed."
        if self.hf_token:
            # Later stages (weights download venv, docker env construction)
            # read HF_TOKEN from the process env — export a prompted token.
            os.environ["HF_TOKEN"] = self.hf_token
        if prompted:
            # The container gets secrets only through --env-file .env, so save
            # the typed token there too (it is also not asked for again).
            write_dotenv({"HF_TOKEN": self.hf_token})

        if self.setup_config.host_hf_cache:
            hf_home = Path(self.setup_config.host_hf_cache)
            hf_home.mkdir(parents=True, exist_ok=True)
            os.environ["HOST_HF_HOME"] = str(hf_home)
            os.environ["HF_HOME"] = str(hf_home)
            logger.info(f"✅ HF_HOME set to {self.setup_config.host_hf_cache}")

    def check_hf_access(self, token: str) -> int:
        if not token:
            # No token: usable iff the weights repo is public. The models API
            # serves gated repos' metadata anonymously, so inspect the `gated`
            # field rather than the HTTP status.
            model_url = (
                f"https://huggingface.co/api/models/{self.model_spec.hf_weights_repo}"
            )
            try:
                data, status, _ = http_request(model_url)
            except Exception:
                # http_request already logged the underlying error.
                logger.error(
                    f"⛔ Could not reach Hugging Face to check "
                    f"{self.model_spec.hf_weights_repo}. Check network "
                    "connectivity, or set HF_TOKEN in .env or the environment."
                )
                return False
            if status != 200:
                logger.error(
                    f"⛔ Could not look up {self.model_spec.hf_weights_repo} "
                    f"on Hugging Face (HTTP {status})."
                )
                return False
            try:
                json_data = json.loads(data.decode("utf-8"))
            except json.JSONDecodeError:
                logger.error("⛔ Invalid JSON response from Hugging Face.")
                return False
            if json_data.get("gated"):
                logger.error(
                    f"⛔ {self.model_spec.hf_weights_repo} is a gated model and "
                    "cannot be downloaded anonymously. Set HF_TOKEN in .env or "
                    "the environment."
                )
                return False
            if not json_data.get("siblings"):
                logger.error("⛔ No files found in repository.")
                return False
            logger.info(
                f"✅ No HF_TOKEN set — weights repo "
                f"{self.model_spec.hf_weights_repo} is public, using anonymous "
                "access. (Only the weights repo was checked; models that pull "
                "additional gated assets at runtime may still need a token.)"
            )
            return True
        if not token.startswith("hf_"):
            logger.error("⛔ Invalid HF_TOKEN.")
            return False
        data, status, _ = http_request(
            "https://huggingface.co/api/whoami-v2",
            headers={"Authorization": f"Bearer {token}"},
        )
        if status != 200:
            logger.error("⛔ HF_TOKEN rejected by Hugging Face.")
            return False
        model_url = (
            f"https://huggingface.co/api/models/{self.model_spec.hf_weights_repo}"
        )
        data, status, _ = http_request(
            model_url, headers={"Authorization": f"Bearer {token}"}
        )
        try:
            json_data = json.loads(data.decode("utf-8"))
        except json.JSONDecodeError:
            logger.error("⛔ Invalid JSON response from Hugging Face.")
            return False
        siblings = json_data.get("siblings", [])
        if not siblings:
            logger.error("⛔ No files found in repository.")
            return False
        first_file = siblings[0].get("rfilename")
        if not first_file:
            logger.error("⛔ Unexpected repository structure.")
            return False
        head_url = f"https://huggingface.co/{self.model_spec.hf_weights_repo}/resolve/main/{first_file}"
        _, _, head_headers = http_request(
            head_url, method="HEAD", headers={"Authorization": f"Bearer {token}"}
        )
        if head_headers.get("x-error-code"):
            logger.error("⛔ The model is gated and you don't have access.")
            return False
        logger.info("✅ HF_TOKEN is valid.")
        return True

    def setup_model_environment(self):
        assert self.check_ram(), "⛔ Insufficient host RAM."

        if not self.automatic and os.getenv("MODEL_SOURCE") is None:
            print("\nHow do you want to provide a model?")
            print("1) Download from Hugging Face (default)")
            print("2) Local folder")
            choice = input("Enter your choice: ").strip() or "1"
            # Map numeric choice to source type
            if choice == "1":
                self.setup_config.model_source = ModelSource.HUGGINGFACE.value
            elif choice == "2":
                self.setup_config.model_source = ModelSource.LOCAL.value
            else:
                raise ValueError("⛔ Invalid model source choice.")

        if self.setup_config.model_source == ModelSource.HUGGINGFACE.value:
            self.get_hf_env_vars()
        elif self.setup_config.model_source == ModelSource.LOCAL.value:
            if self.automatic:
                _host_model_weights_mount_dir = os.getenv("MODEL_WEIGHTS_DIR")
                assert _host_model_weights_mount_dir, (
                    "⛔ MODEL_WEIGHTS_DIR environment variable is required for local model source in automatic mode."
                )
            else:
                _host_model_weights_mount_dir = (
                    os.getenv("MODEL_WEIGHTS_DIR")
                    or input("Enter local model directory: ").strip()
                )
            self.setup_config.update_host_model_weights_mount_dir(
                Path(_host_model_weights_mount_dir)
            )
        assert self.check_disk_space(), "⛔ Insufficient disk space."

        if not self.jwt_secret:
            self.jwt_secret = os.getenv("JWT_SECRET", "")
        if not self.jwt_secret and not self.automatic and can_prompt_interactively():
            self.jwt_secret = getpass.getpass("Enter your JWT_SECRET: ").strip()

        assert self.jwt_secret, "⛔ JWT_SECRET cannot be empty."

    def repack_weights(self, source_dir: Path, target_dir: Path):
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(source_dir / "tokenizer.model", target_dir / "tokenizer.model")
        shutil.copy(source_dir / "params.json", target_dir / "params.json")
        # Set up a temporary venv for repacking.
        venv_dir = Path(".venv_repack")
        subprocess.run(["python3", "-m", "venv", str(venv_dir)], check=True)
        venv_python = venv_dir / "bin" / "python"
        subprocess.run(
            [
                str(venv_python),
                "-m",
                "pip",
                "install",
                "--upgrade",
                "setuptools",
                "wheel",
                "pip==21.2.4",
                "tqdm",
            ],
            check=True,
        )
        subprocess.run(
            [
                str(venv_python),
                "-m",
                "pip",
                "install",
                "--index-url",
                "https://download.pytorch.org/whl/cpu",
                "torch==2.2.1",
            ],
            check=True,
        )
        repack_url = "https://github.com/tenstorrent/tt-metal/raw/refs/tags/v0.56.0-rc47/models/demos/t3000/llama2_70b/scripts/repack_weights.py"
        data, status, _ = http_request(repack_url)
        assert status == 200, "⛔ Failed to download repack_weights.py"
        repack_script = Path("repack_weights.py")
        with repack_script.open("wb") as f:
            f.write(data)
        subprocess.run(
            [
                str(venv_python),
                str(repack_script),
                str(source_dir),
                str(target_dir),
                "5",
            ],
            check=True,
        )
        shutil.rmtree(str(venv_dir))
        repack_script.unlink()
        logger.info("✅ Weight repacking completed.")

    def setup_weights_huggingface(self):
        if self.setup_config.host_weights_dir:
            logger.info(
                f"Using pre-downloaded weights from --host-weights-dir: {self.setup_config.host_weights_dir}"
            )
            return
        if (
            not self.setup_config.host_hf_cache
            and not self.setup_config.host_model_volume_root
        ):
            logger.info(
                "Weights will be downloaded into Docker volume on first container start"
            )
            return

        if not self.hf_token:
            # check_hf_access already verified the repo is public; the `hf` CLI
            # treats an empty HF_TOKEN env var as anonymous access.
            logger.warning(
                "HF_TOKEN not set — downloading weights anonymously (public repo)."
            )
        if self.model_spec.repacked == 1:
            raise ValueError("⛔ Repacked models are not supported for Hugging Face.")
        # setup venv using uv
        venv_config = VENV_CONFIGS[WorkflowVenvType.HF_SETUP]
        venv_config.setup(model_spec=self.model_spec)
        os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"
        os.environ["HF_TOKEN"] = self.hf_token or ""
        hf_exec = venv_config.venv_path / "bin" / "hf"
        assert hf_exec.exists(), (
            f"⛔ 'hf' CLI not found at: {hf_exec}. Check HF_SETUP venv installation."
        )
        hf_repo = self.model_spec.hf_weights_repo
        revision = get_pinned_revision(self.model_spec)
        if revision:
            snapshot_dir = self.setup_config.host_model_weights_snapshot_dir
            hub_cache = snapshot_dir.parents[2]
            cmd = [
                str(hf_exec),
                "download",
                hf_repo,
                "--revision",
                revision,
                "--cache-dir",
                str(hub_cache),
                *_hf_download_exclude_args(self.model_spec),
            ]
            logger.info("Downloading pinned checkpoint: %s", shlex.join(cmd))
            result = subprocess.run(cmd)
            if result.returncode != 0 or not self.check_model_weights_dir(snapshot_dir):
                raise RuntimeError("Pinned checkpoint download failed or is incomplete")
            logger.info("Using pinned read-only weights: %s", snapshot_dir)
            return
        if self.setup_config.host_hf_cache:
            os.environ["HOST_HF_HOME"] = self.setup_config.host_hf_cache
            os.environ["HF_HOME"] = self.setup_config.host_hf_cache
            cmd = [
                str(hf_exec),
                "download",
                hf_repo,
                *_hf_download_exclude_args(self.model_spec),
            ]
            logger.info(f"Downloading model to host HF cache: {hf_repo}")
            logger.info(f"Command: {shlex.join(cmd)}")
            result = subprocess.run(cmd)
            assert result.returncode == 0, f"⛔ Error during: {' '.join(cmd)}"
            snapshot_dir = resolve_hf_snapshot_dir(
                self.model_spec.hf_weights_repo, Path(self.setup_config.host_hf_cache)
            )
            self.setup_config.update_host_model_weights_snapshot_dir(snapshot_dir)
            # Each extra file goes into its own repo entry of the cache, where the
            # check of the weights and the container mounts look for it.
            for extra in self.setup_config.hf_cache_extra_files:
                extra_cmd = [str(hf_exec), "download", extra.repo, extra.filename]
                logger.info(f"Command: {shlex.join(extra_cmd)}")
                extra_result = subprocess.run(extra_cmd)
                assert extra_result.returncode == 0, (
                    f"⛔ Error during: {shlex.join(extra_cmd)}"
                )
            self.setup_config.resolve_hf_cache_extra_files()
            not_found = [
                f"{extra.repo}: {extra.filename}"
                for extra in self.setup_config.hf_cache_extra_files
                if not extra.host_path
            ]
            assert not not_found, (
                f"⛔ Not in any snapshot of its repo in "
                f"{self.setup_config.host_hf_cache} after the download: {not_found}"
            )
            logger.info(
                f"✅ Using weights directory: {self.setup_config.host_model_weights_mount_dir}"
            )
            return

        host_weights_dir = (
            self.setup_config.host_model_volume_root
            / "weights"
            / self.model_spec.model_name
        )
        # Always run `hf download`; it resumes partial downloads and skips files
        # already present. weights_complete only gates the offline fallback below.
        weights_complete = self.check_model_weights_dir(host_weights_dir)
        host_weights_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(hf_exec),
            "download",
            hf_repo,
            "--local-dir",
            str(host_weights_dir),
            *_hf_download_exclude_args(self.model_spec),
        ]
        logger.info(f"Downloading model to host volume: {hf_repo}")
        logger.info(f"Command: {shlex.join(cmd)}")
        # `hf download` draws progress with \r, which CI log collectors buffer, so a
        # stalled transfer looks identical to a frozen process. Log the actual rate
        # every 5 min instead; in-flight bytes land in
        # .cache/huggingface/download/*.incomplete under host_weights_dir.
        done = threading.Event()

        def _log_throughput():
            last_bytes = _dir_bytes(host_weights_dir)
            while not done.wait(300):
                now_bytes = _dir_bytes(host_weights_dir)
                logger.info(
                    f"hf download throughput: "
                    f"{(now_bytes - last_bytes) / 300 / 1e6:.2f} MB/s "
                    f"({now_bytes / 1e9:.1f} GB on disk)"
                )
                last_bytes = now_bytes

        reporter = threading.Thread(target=_log_throughput, daemon=True)
        reporter.start()
        try:
            result = subprocess.run(cmd)
        finally:
            done.set()
            reporter.join(timeout=5)
        if result.returncode != 0 and weights_complete:
            logger.warning(
                f"Could not reach Hugging Face to verify weights; "
                f"using existing weights at {host_weights_dir}"
            )
        else:
            assert result.returncode == 0, f"⛔ Error during: {' '.join(cmd)}"
        for extra in self.model_spec.metadata.get("hf_extra_files", []):
            extra_cmd = [
                str(hf_exec),
                "download",
                extra["repo"],
                extra["filename"],
                "--local-dir",
                str(host_weights_dir / extra["local_subdir"]),
            ]
            logger.info(f"Command: {shlex.join(extra_cmd)}")
            extra_result = subprocess.run(extra_cmd)
            assert extra_result.returncode == 0, (
                f"⛔ Error during: {shlex.join(extra_cmd)}"
            )
        logger.info(f"✅ Using weights directory: {host_weights_dir}")

    def setup_weights_local(self):
        if self.setup_config.host_model_weights_mount_dir.exists():
            logger.info(
                f"✅ Using weights directory: {self.setup_config.host_model_weights_mount_dir}"
            )
            self.check_model_weights_dir(self.setup_config.host_model_weights_mount_dir)
        else:
            raise ValueError("⛔ Weights directory does not exist.")

    def make_host_dirs(self):
        dirs_to_create = [
            self.setup_config.host_model_volume_root,
            self.setup_config.host_tt_metal_cache_dir,
        ]
        for dir_path in dirs_to_create:
            if not dir_path:
                continue
            dir_path.mkdir(parents=True, exist_ok=True)

        if (
            self.setup_config.local_server
            or self.image_user is None
            or not self.setup_config.persistent_volume_root
        ):
            return
        volume_root = self.setup_config.persistent_volume_root
        for dir_path in dirs_to_create:
            if not dir_path:
                continue
            try:
                rel = dir_path.relative_to(volume_root)
            except ValueError:
                _try_fix_path_permissions_for_uid(
                    dir_path, self.image_user, need_write=True
                )
                continue
            cumulative = volume_root
            for part in rel.parts:
                cumulative = cumulative / part
                _try_fix_path_permissions_for_uid(
                    cumulative, self.image_user, need_write=True
                )

    def setup_weights(self):
        if not self.check_setup():
            if self.setup_config.model_source == ModelSource.HUGGINGFACE.value:
                self.setup_weights_huggingface()
            elif self.setup_config.model_source == ModelSource.LOCAL.value:
                self.setup_weights_local()
            elif self.setup_config.model_source == ModelSource.NOACTION.value:
                logger.info(
                    "No action taken for model weights setup as per 'noaction' model source."
                )
            else:
                raise ValueError("⛔ Invalid model source.")
        logger.info("✅ done setup_weights")

    def run_setup(self):
        self.make_host_dirs()
        if self.setup_config.local_server:
            logger.info("✅ resolved local-server host storage paths")
            return
        setup_completed = self.check_setup()
        if setup_completed:
            if self._needs_hf_access_check():
                # Nothing to prepare on the host, but the container fetches the
                # weights from Hugging Face on startup: check access now, so a
                # gated repo without a usable token fails here and not at
                # container startup.
                self.get_hf_env_vars()
            return
        self.setup_model_environment()
        self.setup_weights()
        logger.info("✅ done run_setup")


def setup_host(
    model_spec,
    jwt_secret,
    hf_token,
    automatic_setup=False,
    host_volume=None,
    host_hf_cache=None,
    host_weights_dir=None,
    image_user=None,
    local_server=False,
    package_provides_weights=False,
    interactive=False,
):
    automatic = bool(automatic_setup)

    manager = HostSetupManager(
        model_spec=model_spec,
        jwt_secret=jwt_secret,
        hf_token=hf_token,
        automatic=automatic,
        host_volume=host_volume,
        host_hf_cache=host_hf_cache,
        host_weights_dir=host_weights_dir,
        image_user=image_user,
        local_server=local_server,
        package_provides_weights=package_provides_weights,
        interactive=interactive,
    )
    manager.run_setup()
    return manager.setup_config


def main():
    parser = argparse.ArgumentParser(description="Model setup script")
    parser.add_argument(
        "--check-weights",
        action="store_true",
        help="Replicate release workflow: run check_model_weights_dir and exit (for local/CI debug).",
    )
    parser.add_argument(
        "--model-spec-json",
        type=str,
        help="Path to model spec JSON file (required for --check-weights or full setup).",
        default=None,
    )
    parser.add_argument(
        "--weights-dir",
        type=str,
        default=None,
        help="Optional: test this directory instead of HF cache path (only with --check-weights).",
    )
    parser.add_argument("model_name", nargs="?", help="Type of the model to setup")
    parser.add_argument("impl", nargs="?", help="Implementation to use")
    parser.add_argument(
        "--device",
        type=str,
        help="DeviceTypes str used to simulate different hardware configurations",
    )
    parser.add_argument(
        "--automatic",
        action="store_true",
        help="Bypass interactive prompts by using environment variables or defaults",
    )
    parser.add_argument(
        "--jwt-secret",
        type=str,
        help="JWT secret for generating token to set API_KEY",
        default=os.getenv("JWT_SECRET", ""),
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        help="HF_TOKEN",
        default=os.getenv("HF_TOKEN", ""),
    )
    parser.add_argument(
        "--impl",
        type=str,
        help="Model implementation to use",
        default=os.getenv("MODEL_IMPL", "tt-transformers"),
    )

    args = parser.parse_args()

    if args.check_weights:
        if not args.model_spec_json:
            print(
                "[setup_host] --check-weights requires --model-spec-json",
                file=sys.stderr,
                flush=True,
            )
            sys.exit(2)
        model_spec = ModelSpec.from_json(args.model_spec_json)
        manager = HostSetupManager(
            model_spec=model_spec,
            jwt_secret=args.jwt_secret or "",
            hf_token=args.hf_token or "",
            automatic=True,
        )
        if args.weights_dir:
            host_weights_dir = Path(args.weights_dir)
            print(
                f"[setup_host] Testing --weights-dir: {host_weights_dir}",
                file=sys.stderr,
                flush=True,
            )
        else:
            host_weights_dir = manager.setup_config.host_model_weights_snapshot_dir
            if manager.setup_config.model_source != ModelSource.HUGGINGFACE.value:
                host_weights_dir = manager.setup_config.host_model_weights_mount_dir
            if host_weights_dir is None:
                print(
                    "[setup_host] No weights path from setup_config (HF cache dir not found for this model).",
                    file=sys.stderr,
                    flush=True,
                )
                sys.exit(1)
            print(
                f"[setup_host] Using path from setup_config (same as release): {host_weights_dir}",
                file=sys.stderr,
                flush=True,
            )
        ok = manager.check_model_weights_dir(host_weights_dir)
        print(
            f"[setup_host] check_model_weights_dir result: {ok}",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(0 if ok else 1)

    if not args.model_spec_json:
        parser.error("Full setup requires --model-spec-json (or use --check-weights).")
    model_spec = ModelSpec.from_json(args.model_spec_json)
    raise NotImplementedError("⛔ Not implemented")
    setup_host(
        model_spec=model_spec,
        jwt_secret=args.jwt_secret,
        hf_token=args.hf_token,
    )


if __name__ == "__main__":
    main()
