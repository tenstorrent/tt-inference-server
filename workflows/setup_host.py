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
import stat
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# Add the script's directory to the Python path for zero-setup.
project_root = Path(__file__).resolve().parent.parent
if project_root not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.pinned_artifacts import get_pinned_revision
from workflows.model_spec import ModelSpec
from workflows.utils import (
    get_default_persistent_volume_root,
    resolve_hf_snapshot_dir,
)
from workflows.validate_setup import _try_fix_path_permissions_for_uid
from workflows.workflow_types import ModelSource, ModelType, WorkflowVenvType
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
    url: str, method: str = "GET", headers: Dict[str, str] = None
) -> Tuple[bytes, int, dict]:
    headers = headers or {}
    req = urllib.request.Request(url, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.read(), resp.getcode(), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.read(), e.getcode(), dict(e.headers)
    except Exception as e:
        logger.error(f"⛔ Error making {method} request to {url}: {e}")
        raise Exception from e


# What a later launch on the same --host-volume reuses: the downloaded weights
# (weights/), the device caches the server builds (tt_metal_cache/, e.g. weight
# images) and a server-side HF download (huggingface/). Not logs/ or anything else.
REUSABLE_VOLUME_DIRS = ("weights", "tt_metal_cache", "huggingface")


def _bytes_on_disk_of(roots: Iterable[Optional[Path]], check_path: str) -> int:
    """Bytes the reusable files under *roots* take on the filesystem of
    *check_path*: regular files only (symlinks not followed), allocated blocks,
    each hard link once. Partial downloads (``*.incomplete``) are not counted.
    Missing roots count 0."""
    try:
        device = os.stat(check_path).st_dev
    except OSError:
        return 0
    seen = set()
    total = 0
    for root in roots:
        if root is None or not Path(root).is_dir():
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                if name.endswith(".incomplete"):
                    continue
                try:
                    st = os.lstat(os.path.join(dirpath, name))
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode) or st.st_dev != device:
                    continue
                if (st.st_dev, st.st_ino) in seen:
                    continue
                seen.add((st.st_dev, st.st_ino))
                total += st.st_blocks * 512
    return total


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
    ):
        self.model_spec = model_spec
        self.automatic = automatic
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

    def _model_dirs_on_disk(self) -> Tuple[Path, List[Path]]:
        """Where this model's reusable files on the checked disk are: (the dir
        named in the log, the dirs counted). With --host-hf-cache its repo dir;
        with --host-volume the reusable dirs of its own volume dir (weights,
        tt_metal_cache, huggingface), not its logs."""
        if self.setup_config.host_hf_cache:
            repo = self.model_spec.hf_weights_repo or self.model_spec.hf_model_repo
            repo_dir = (
                Path(self.setup_config.host_hf_cache)
                / "hub"
                / f"models--{repo.replace('/', '--')}"
            )
            return repo_dir, [repo_dir]
        root = Path(self.setup_config.host_model_volume_root)
        return root, [root / name for name in REUSABLE_VOLUME_DIRS]

    def check_disk_space(self) -> bool:
        """``min_disk_gb`` is what the model needs on disk in all, so the space
        its reusable files already take there (a restart on the same
        --host-volume or HF cache: weights and caches, not logs or partial
        downloads) is counted toward it; an incomplete download or cache build
        still needs free space for the rest."""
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
        required_gb = self.model_spec.min_disk_gb
        model_dir, reusable_dirs = self._model_dirs_on_disk()
        present_gb = _bytes_on_disk_of(reusable_dirs, check_path) // (1024**3)
        needed_gb = max(required_gb - present_gb, 0)
        present = (
            f", {present_gb}GB of it already in {model_dir}, {needed_gb}GB more needed"
            if present_gb
            else ""
        )
        if free_gb >= needed_gb:
            logger.info(
                f"✅ Sufficient disk space: {free_gb}GB (Required: {required_gb}GB{present})"
            )
            return True
        logger.error(
            f"❌ Insufficient disk space: {free_gb}GB (Required: {required_gb}GB{present})"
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
        if not self.hf_token and not self.automatic:
            self.hf_token = getpass.getpass("Enter your HF_TOKEN: ").strip()
        assert self.check_hf_access(self.hf_token), "⛔ HF_TOKEN validation failed."

        if self.setup_config.host_hf_cache:
            hf_home = Path(self.setup_config.host_hf_cache)
            hf_home.mkdir(parents=True, exist_ok=True)
            os.environ["HOST_HF_HOME"] = str(hf_home)
            os.environ["HF_HOME"] = str(hf_home)
            logger.info(f"✅ HF_HOME set to {self.setup_config.host_hf_cache}")

    def check_hf_access(self, token: str) -> int:
        if not token or not token.startswith("hf_"):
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
        if not self.jwt_secret and not self.automatic:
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

        assert self.hf_token, "⛔ HF_TOKEN not set."
        if self.model_spec.repacked == 1:
            raise ValueError("⛔ Repacked models are not supported for Hugging Face.")
        # setup venv using uv
        venv_config = VENV_CONFIGS[WorkflowVenvType.HF_SETUP]
        venv_config.setup(model_spec=self.model_spec)
        os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"
        os.environ["HF_TOKEN"] = self.hf_token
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
            if hf_repo == "Hallex1/mochi-1-preview":
                # Compare against the original Exabox HF cache object IDs, including
                # all ten weight shards, before starting the Python server.
                import hashlib

                expected = {
                    "scheduler/scheduler_config.json": "56d9b464e9a88aa4569f5bbf4d2ee91fd7b81cef",
                    "text_encoder/config.json": "32686bd5cde4b8b211ffd1fe919f9f84456f0d9e",
                    "text_encoder/model-00001-of-00004.safetensors": "7a68b2c8c080696a10109612a649bc69330991ecfea65930ccfdfbdb011f2686",
                    "text_encoder/model-00002-of-00004.safetensors": "b8ed6556d7507e38af5b428c605fb2a6f2bdb7e80bd481308b865f7a40c551ca",
                    "text_encoder/model-00003-of-00004.safetensors": "c831635f83041f83faf0024b39c6ecb21b45d70dd38a63ea5bac6c7c6e5e558c",
                    "text_encoder/model-00004-of-00004.safetensors": "02a5f2d69205be92ad48fe5d712d38c2ff55627969116aeffc58bd75a28da468",
                    "text_encoder/model.safetensors.index.json": "0900b8ebd70052d4cccc2eacf6e07d75bb1f9cb8",
                    "tokenizer/added_tokens.json": "3f5132007c4fcf42b75b65c8b6aa49c7098bcdf4",
                    "tokenizer/special_tokens_map.json": "17ade346a1042cbe0c1436f5bedcbd85c099d582",
                    "tokenizer/spiece.model": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
                    "tokenizer/tokenizer_config.json": "ade6de4dc4a1c92d8c2f3f2e06e47ffff582cc62",
                    "transformer/config.json": "a4c5b33516b0c3f4de4f6748fe1e13e4fbb055cf",
                    "transformer/diffusion_pytorch_model-00001-of-00005.safetensors": "9b5db44998e2ce04a55b2688b881567b81577a38f4b63ce89d1ce0f81840de17",
                    "transformer/diffusion_pytorch_model-00002-of-00005.safetensors": "8d8a5a5dab5132531b0dd8bbb6148db875f9f8ca32e759095329623f6e7de2d4",
                    "transformer/diffusion_pytorch_model-00003-of-00005.safetensors": "a2a4516c2f821b161b37005ef796f35252a5c7045f6046139ca4d206bb627564",
                    "transformer/diffusion_pytorch_model-00004-of-00005.safetensors": "57a1e86cd5b566aab4c910767fccedbd2a9b29172c820b2a37d8ae706108f0df",
                    "transformer/diffusion_pytorch_model-00005-of-00005.safetensors": "69296ea436e319c26eab46197365b5f95cb0a20c8f982876d016513a77bdcd3c",
                    "transformer/diffusion_pytorch_model.safetensors.index.json": "de56a6364318ff46cdd3f716b79d115e70319e10",
                    "vae/config.json": "71bca4a0b2d53ac904fbacc09138179ed9909232",
                    "vae/diffusion_pytorch_model.safetensors": "0d74f617ddcaa1b4a53884581d8d21b6836761f6175b20e3df177d4a12ed77df"
                }
                for name, digest in expected.items():
                    path = snapshot_dir / name
                    if len(digest) == 64:
                        value = hashlib.sha256()
                    else:
                        value = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
                    with path.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                            value.update(chunk)
                    if value.hexdigest() != digest:
                        raise RuntimeError(f"Unexpected Mochi checkpoint file: {name}")
                logger.info("Verified all 20 original Mochi checkpoint files")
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
