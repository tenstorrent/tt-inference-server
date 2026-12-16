#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Prebuilt start-up artifacts for a tt-media-server model.

A cold server start compiles the model's kernels and converts its weights. After
one such start this tool packages both, so later starts load them instead:

    kernel-cache manifest | build-image | check-log    compiled kernels, baked into the image
    tt-weights upload                                  converted weights, in a Hugging Face repo
                                                       shared by the variants of the model
    release-file                                       one JSON file that names both
    model-info                                         what CI takes from the model's spec
    image-info                                         what an image with baked kernels was built for
    build                                              all of the above for one model, around two server starts

What the tool has to know of a model is in its model spec (workflows/model_specs/),
under metadata.prebuilt_artifacts:

    kernel_build_env    env var names of the model that change the compiled kernels
    original_files      globs, relative to the checkpoint folder, of the files a
                        start with converted weights still reads
    original_shards     {index, tensor_prefix} entries: the index file and the
                        safetensors shards that, by that index, hold tensors
                        with the prefix are read too
    original_folders    folders that must exist in the destination, even when empty

kernel-cache and release-file work for any media-server model; without
kernel_build_env the manifest records BUILD_KEY_ENV_VARS only. tt-weights upload
needs original_files, also publishes the files of metadata.hf_extra_files and
assumes tt_dit's cache layout. scripts/tt_weights_download.py fetches what was
uploaded, for any model; build-image puts that file into the image. model-info
resolves a catalog model on a device as run.py does, fails when its spec has no
metadata.prebuilt_artifacts and else writes the variant name, the name of the
weights repo and the container folders of the converted weights and the
original checkpoint; it loads the catalog, which needs PyYAML as run.py does.
build-image labels the image with the model, the device, the commits and the
weights when it is given them; image-info reads that back, so a later job needs
the image reference alone. model-info --host-volume also names the host folders
of the weights. build runs the capture start, the upload, the bake, a check
start and the push as one command. With --host-hf-cache, model-info tells
whether a Hugging Face cache of the host holds the original checkpoint, and
build copies it from there into the host volume instead of downloading it.

Run it from the repo root: python3 scripts/prebuilt_artifacts.py <command> --help
tt-weights upload needs huggingface_hub and takes the token from HF_TOKEN.
What a deployment sets is in tt-media-server/README.md, section "Image with
prebuilt kernels and weights".
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import functools
import glob
import hashlib
import itertools
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from scripts.tt_weights_download import (
    CACHE_MARKER,
    MANIFEST_FOLDER,
    ORIGINAL_SUBSET_FOLDER,
    SCHEMA_VERSION,
    TT_WEIGHTS_FOLDER,
    VARIANT_SLUG,
    CliError,
    file_hash,
    gigabytes,
    hugging_face_api,
    manifest_fields,
    path_argument,
    published_directory,
    published_files,
    published_manifest,
    read_json,
    same_content,
    step,
    tensor_sizes,
    variant_argument,
)
from workflows.kernel_cache import (
    IMAGE_LABELS,
    KERNEL_CACHE_CONTAINER_DIR,
    KERNEL_CACHE_ENV,
    KERNEL_CACHE_MANIFEST_CONTAINER_PATH,
    WEIGHTS_IMAGE_LABELS,
    WEIGHTS_MANIFEST_CONTAINER_PATH,
)

# Environment variables of tt-metal and the media server that change tt-metal's
# build key or kernel hashes: the ones a deployment is known to set. A model
# names its own in its spec (kernel_build_env). tt-metal hashes more options
# than these; a failing check-log is the sign that one is missing.
BUILD_KEY_ENV_VARS = (
    "TT_METAL_INSPECTOR",
    "TT_METAL_RISCV_DEBUG_INFO",
    "TT_MM_THROTTLE_PERF",
    "TT_METAL_WATCHER",
)
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
KERNEL_CACHE_DOCKERFILE = project_root / "tt-media-server" / "Dockerfile.kernel-cache"
# build-image stages this file; it is the only tool file in the image.
DOWNLOAD_SCRIPT = project_root / "scripts" / "tt_weights_download.py"
# tt-metal logs "compiled <kernel>/<hash>/ in <N> ms" per compiled kernel when
# TT_METAL_LOG_KERNEL_COMPILE is on. tt_dit turns it on unless the variable is
# set, so a start with it set to 0 logs no such line. A cache hit logs nothing.
COMPILE_LINE = re.compile(r"compiled (\S+/[^/\s]+)/ in \d+ ms")
# tt-metal writes a cache file as <stem>.<random id>_<pid><ext> and renames it into place.
KERNEL_CACHE_TEMP_FILE = re.compile(r"\.\d+_\d+(\.|$)")
KERNEL_MANIFEST_FIELDS = (
    "base_image",
    "kernel_cache_path",
    "build_keys",
    "kernel_hash_dirs",
    "files",
    "bytes",
    "build_key_env",
)

# tt-weights upload writes to this branch of the weights repo and tags the result.
WEIGHTS_BRANCH = "main"
# What --manifest-out of tt-weights upload adds to a manifest: the published version.
PUBLISHED_WEIGHTS_FIELDS = ("repo", "variant", "tag", "commit")
MESH_SHAPE = re.compile(r"mesh(\d+x\d+)_")
# Key of a model spec's metadata that holds what this tool has to know of the model.
SPEC_METADATA_KEY = "prebuilt_artifacts"
# The weights repo of a model is named after the repo of its original checkpoint.
WEIGHTS_REPO_SUFFIX = "-tt-weights"

# build starts the server with run.py, which reads its secrets from this file
# and gives it to the container as --env-file.
RUN_PY = project_root / "run.py"
DOTENV = project_root / ".env"
SERVER_SECRETS = ("JWT_SECRET", "HF_TOKEN")
# Token of the weights upload, apart from HF_TOKEN, the read token of the server.
UPLOAD_TOKEN_ENV = "HF_TT_WEIGHTS_TOKEN"
# What both starts set in the server, and what the capture start adds: it is
# part of the kernel build key, and the baked image sets it itself.
SERVER_ENV = {"TORCH_HOME": "/tmp/torch-cache"}
CAPTURE_ENV = {"TT_METAL_INSPECTOR": "0"}
# Env of a server image that names the tt-metal commit it was built from.
TT_METAL_SHA_ENV = "TT_METAL_COMMIT_SHA_OR_TAG"
SERVER_CONTAINER = "tt-inference-server"
# Registry host of the baked image until it is pushed. It never resolves, so
# run.py's pull of the image fails and no registry can hold it.
LOCAL_ONLY_REGISTRY = "local-only.invalid"
PUSH_ATTEMPTS, PUSH_RETRY_SECONDS = 5, 60
# Lines of the server log that build prints when a start fails.
LOG_TAIL_LINES = 60
WEIGHTS_REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
# A Hugging Face home holds a repo under hub/ and, in the repo's refs/, the
# commit of each branch it fetched. A checkpoint is read at this branch.
HF_CACHE_BRANCH = "main"
# Host setup takes a file with this suffix for a download that did not end.
UNFINISHED_SUFFIX = ".incomplete"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def docker(args: list[str], capture: bool = False, env: dict | None = None) -> str:
    command = ["docker", *args]
    result = subprocess.run(command, capture_output=capture, text=True, env=env)
    if result.returncode != 0:
        action = " ".join(itertools.takewhile(lambda arg: arg[0] != "-", command))
        detail = f": {result.stderr.strip()}" if capture and result.stderr else ""
        raise CliError(f"{action} failed{detail}")
    return result.stdout.strip() if capture else ""


def regular_files(root: Path) -> dict:
    """Bytes of every file under root, as {directory: {file name: bytes}}.

    The trees packaged here were written by containers. A symbolic link in one
    would pull a host file into a published image or repo, so anything that is
    not a regular file or a directory is refused. So is a folder that cannot be
    listed: its files would be left out.
    """

    def unreadable(error: OSError):
        raise CliError(f"cannot read {error.filename}: {error.strerror}")

    tree, refused = {}, []
    for directory, folders, names in os.walk(root, onerror=unreadable):
        folders.sort()
        directory = Path(directory)
        refused += [
            directory / name for name in folders if (directory / name).is_symlink()
        ]
        sizes = {}
        for name in sorted(names):
            status = (directory / name).lstat()
            if stat.S_ISREG(status.st_mode):
                sizes[name] = status.st_size
            else:
                refused.append(directory / name)
        tree[directory] = sizes
    if refused:
        shown = ", ".join(path.relative_to(root).as_posix() for path in refused[:5])
        raise CliError(
            f"symbolic links and special files are not packaged; {root} holds "
            f"{len(refused)}: {shown}"
        )
    return tree


def kernel_cache_files(cache_dir: Path) -> list:
    """(path, bytes) of the cache files an image needs: no compiler logs, no temp files."""
    return [
        (directory / name, size)
        for directory, sizes in regular_files(cache_dir).items()
        for name, size in sizes.items()
        if not (name.endswith(".log") or KERNEL_CACHE_TEMP_FILE.search(name))
    ]


def compiled_kernels(server_log: Path) -> list[str]:
    kernels = []
    with open(server_log, encoding="utf-8", errors="replace") as log:
        for line in log:
            match = COMPILE_LINE.search(line)
            if match:
                kernels.append(match.group(1))
    return kernels


def image_env(image: str) -> dict:
    entries = json.loads(
        docker(
            ["image", "inspect", "--format", "{{json .Config.Env}}", image],
            capture=True,
        )
    )
    return dict(entry.split("=", 1) for entry in entries or [] if "=" in entry)


def image_labels(image: str) -> dict:
    labels = docker(
        ["image", "inspect", "--format", "{{json .Config.Labels}}", image],
        capture=True,
    )
    return json.loads(labels) or {}


def env_file_values(path: Path, recorded: list[str]) -> dict:
    """KEY=VALUE lines of a docker --env-file; values are literal, as docker reads them.

    A recorded variable must be given with its value.
    """
    values = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.lstrip()
        if line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if separator:
            values[key] = value
        elif key.strip() in recorded:
            raise CliError(
                f"{path} takes {key.strip()} from the environment of the docker "
                f"command, so its value in the capture run is not known; write it "
                f"as {key.strip()}=<value>"
            )
    return values


def read_model_spec(path: Path) -> dict:
    """A model spec JSON in the formats run.py reads: under runtime_model_spec or model_spec, or alone."""
    spec = read_json(path)
    return spec.get("runtime_model_spec") or spec.get("model_spec") or spec


def spec_env_values(path: Path) -> dict:
    """env_vars of a runtime model spec JSON, as run.py passes them with -e."""
    env_vars = read_model_spec(path).get("env_vars")
    if not isinstance(env_vars, dict):
        raise CliError(f"no env_vars in the model spec {path}")
    return {key: str(value) for key, value in env_vars.items() if str(value)}


def spec_metadata(path: Path) -> dict:
    """metadata of a runtime model spec JSON; empty when the spec has none."""
    metadata = read_model_spec(path).get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def env_name(value) -> bool:
    return isinstance(value, str) and bool(ENV_NAME.fullmatch(value))


def relative_path(value) -> bool:
    """True for a path or glob that stays inside the folder it is relative to."""
    if not isinstance(value, str) or value.startswith("/"):
        return False
    parts = PurePosixPath(value).parts
    return bool(parts) and ".." not in parts


def shard_rule(value) -> bool:
    """True for an original_shards entry: an index file and a tensor name prefix."""
    return (
        isinstance(value, dict)
        and value.keys() == {"index", "tensor_prefix"}
        and relative_path(value["index"])
        and isinstance(value["tensor_prefix"], str)
        and bool(value["tensor_prefix"])
    )


# The fields of metadata.prebuilt_artifacts and the check an item of each passes.
SPEC_METADATA_FIELDS = {
    "kernel_build_env": env_name,
    "original_files": relative_path,
    "original_shards": shard_rule,
    "original_folders": relative_path,
}


def spec_prebuilt_artifacts(path: Path) -> dict:
    """metadata.prebuilt_artifacts of a runtime model spec JSON; empty when the spec has none.

    The module docstring says what each field holds. Raises on any other field
    and on a field that is not a list of the items it takes.
    """
    described = spec_metadata(path).get(SPEC_METADATA_KEY, {})
    if not isinstance(described, dict):
        raise CliError(f"metadata.{SPEC_METADATA_KEY} of {path} is not a mapping")
    wrong = [
        name
        for name, items in described.items()
        if name not in SPEC_METADATA_FIELDS
        or not isinstance(items, list)
        or not all(map(SPEC_METADATA_FIELDS[name], items))
    ]
    if wrong:
        raise CliError(
            f"metadata.{SPEC_METADATA_KEY} of the model spec {path} has fields "
            f"this tool does not read as they are: {', '.join(wrong)}"
        )
    return described


def spec_extra_files(path: Path) -> list[str]:
    """Paths, relative to the checkpoint folder, of the files of metadata.hf_extra_files.

    Host setup fetches each from another repo into <local_subdir>/<filename>.
    """
    try:
        files = [
            (PurePosixPath(extra["local_subdir"]) / extra["filename"]).as_posix()
            for extra in spec_metadata(path).get("hf_extra_files", [])
        ]
    except (KeyError, TypeError) as error:
        raise CliError(
            f"metadata.hf_extra_files of the model spec {path} is not a list of "
            "entries with local_subdir and filename"
        ) from error
    outside = [file for file in files if not relative_path(file)]
    if outside:
        raise CliError(
            f"metadata.hf_extra_files of the model spec {path} names files "
            f"outside the checkpoint folder: {', '.join(outside)}"
        )
    return files


def read_kernel_manifest(path: Path, base_image: str | None) -> dict:
    """The kernel manifest at path; an error when it describes another base image.

    Without a base image, any is taken. Its kernel_cache_path has to be the
    path Dockerfile.kernel-cache puts the cache at. build_key_env maps the
    variables the capture run recorded to their values, None for an unset one.
    """
    manifest = manifest_fields(read_json(path), KERNEL_MANIFEST_FIELDS, path)
    if base_image is not None and manifest["base_image"] != base_image:
        raise CliError(
            f"the kernel manifest {path} was made for base image "
            f"{manifest['base_image']}, not {base_image}"
        )
    if manifest["kernel_cache_path"] != KERNEL_CACHE_CONTAINER_DIR:
        raise CliError(
            f"the kernel manifest {path} names the kernel cache path "
            f"{manifest['kernel_cache_path']}; the image holds the cache at "
            f"{KERNEL_CACHE_CONTAINER_DIR}"
        )
    build_key_env = manifest["build_key_env"]
    if not isinstance(build_key_env, dict) or not all(
        env_name(name) and (value is None or isinstance(value, str))
        for name, value in build_key_env.items()
    ):
        raise CliError(
            f"build_key_env of the kernel manifest {path} does not map variable "
            "names to a value or null"
        )
    return manifest


def kernel_cache_manifest(args) -> None:
    cache_dir, server_log, base_image = args.cache_dir, args.server_log, args.base_image
    env_file, spec_json, out = args.env_file, args.spec_json, args.out
    kernel_roots = [path for path in cache_dir.glob("*/kernels") if path.is_dir()] or [
        path for path in cache_dir.glob("*/*/kernels") if path.is_dir()
    ]
    if not kernel_roots:
        raise CliError(f"no kernels folder under {cache_dir}: nothing was captured")
    build_keys = sorted(
        path.parent.relative_to(cache_dir).as_posix() for path in kernel_roots
    )
    kernel_hash_dirs = sum(
        1
        for key in build_keys
        for path in (cache_dir / key / "kernels").glob("*/*")
        if path.is_dir()
    )
    files = kernel_cache_files(cache_dir)
    size = sum(file_size for _, file_size in files)
    step(
        f"scan: {len(build_keys)} build key(s), {kernel_hash_dirs} kernel hash folders, "
        f"{len(files)} files, {gigabytes(size)} in {cache_dir}"
    )

    compiled = len(compiled_kernels(server_log))
    step(f"log: {compiled} kernels compiled in {server_log}")
    if kernel_hash_dirs and not compiled:
        raise CliError(
            f"{server_log} has no compile line although the cache holds "
            f"{kernel_hash_dirs} kernel hash folders: it is not the log of the "
            "capture run, or tt-metal did not log its compiles "
            "(TT_METAL_LOG_KERNEL_COMPILE=0). check-log could not tell a cold "
            "start from a warm one."
        )

    # Recorded: BUILD_KEY_ENV_VARS, then the variables the model spec names.
    recorded = list(BUILD_KEY_ENV_VARS)
    if spec_json:
        of_model = spec_prebuilt_artifacts(spec_json).get("kernel_build_env")
        if of_model is None:
            step(
                f"env: no metadata.{SPEC_METADATA_KEY}.kernel_build_env in "
                f"{spec_json}; no variable of the model is recorded"
            )
        recorded += [name for name in of_model or [] if name not in recorded]
    layers = [image_env(base_image)]
    not_given = []
    if env_file:
        layers.append(env_file_values(env_file, recorded))
    else:
        not_given.append("--env-file")
    if spec_json:
        layers.append(spec_env_values(spec_json))
    else:
        not_given.append("--spec-json")
    if not_given:
        step(
            f"env: no {' or '.join(not_given)} given; what the capture run set "
            "there is not in the manifest"
        )
    build_key_env = dict.fromkeys(recorded)
    for layer in layers:
        for name in recorded:
            if name in layer:
                build_key_env[name] = layer[name]
    step(
        "env: "
        + " ".join(
            f"{name}={'<unset>' if value is None else value}"
            for name, value in build_key_env.items()
        )
    )

    write_json(
        out,
        {
            "schema_version": SCHEMA_VERSION,
            "created_utc": utc_now(),
            "base_image": base_image,
            "kernel_cache_path": KERNEL_CACHE_CONTAINER_DIR,
            "build_keys": build_keys,
            "kernel_hash_dirs": kernel_hash_dirs,
            "files": len(files),
            "bytes": size,
            "compiled_kernels_in_log": compiled,
            "build_key_env": build_key_env,
        },
    )
    step(f"manifest: {out}")


def render_kernel_cache_dockerfile(
    build_key_env: dict, weights_manifest: str | None = None
) -> str:
    """Dockerfile.kernel-cache plus the variables a kernel manifest records, in its order.

    A deployment that sets none of them then starts with the values the cache was
    compiled for, and hits it. A staged weights manifest is copied next to the
    kernel manifest.
    """
    lines = [KERNEL_CACHE_DOCKERFILE.read_text(encoding="utf-8").rstrip("\n"), ""]
    if weights_manifest:
        lines.append(
            f"COPY --chmod=644 {weights_manifest} {WEIGHTS_MANIFEST_CONTAINER_PATH}"
        )
    for name, value in build_key_env.items():
        if value is None:
            continue
        if any(ord(char) < 32 for char in value):
            raise CliError(f"{name} holds a control character and cannot be baked")
        escaped = re.sub(r'([\\"$])', r"\\\1", value)
        lines.append(f'ENV {name}="{escaped}"')
    return "\n".join(lines) + "\n"


def labels_of_the_image(args) -> dict:
    """Labels build-image sets: none for a call that names nothing of the image.

    The model, the device and the two commits are given together. A weights
    manifest needs them and adds the repo, variant and tag it names.
    """
    identity = {field: getattr(args, field) for field in IMAGE_LABELS}
    if args.weights_manifest is None and set(identity.values()) == {None}:
        return {}
    missing = [
        f"--{field.replace('_', '-')}"
        for field, value in identity.items()
        if not (value or "").strip()
    ]
    if missing:
        raise CliError(
            "an image that names what it was built for needs --model, --device, "
            f"--tt-metal-sha and --server-sha; missing or empty: {', '.join(missing)}"
        )
    labels = {IMAGE_LABELS[field]: value for field, value in identity.items()}
    if args.weights_manifest:
        weights = manifest_fields(
            read_json(args.weights_manifest),
            PUBLISHED_WEIGHTS_FIELDS,
            args.weights_manifest,
        )
        for field, label in WEIGHTS_IMAGE_LABELS.items():
            labels[label] = weights[field]
    return labels


def build_kernel_cache_image(args) -> None:
    base_image, cache_dir, tag = args.base_image, args.cache_dir, args.tag
    manifest = read_kernel_manifest(args.manifest, base_image)
    labels = labels_of_the_image(args)
    files = kernel_cache_files(cache_dir)
    size = sum(file_size for _, file_size in files)
    missing = [
        key
        for key in manifest["build_keys"]
        if not (cache_dir / key / "kernels").is_dir()
    ]
    if missing or (len(files), size) != (manifest["files"], manifest["bytes"]):
        raise CliError(
            f"{cache_dir} is not the kernel cache the manifest describes: it holds "
            f"{len(files)} files, {size} bytes"
            + (f" and has no {', '.join(missing)}" if missing else "")
            + f"; the manifest says {manifest['files']} files, {manifest['bytes']} bytes"
        )
    # The image would hold the kernels twice and keep the labels of the first bake.
    if KERNEL_CACHE_ENV in image_env(base_image):
        raise CliError(
            f"{base_image} already holds a baked kernel cache; bake into the "
            "image as built"
        )
    with tempfile.TemporaryDirectory(prefix="kernel-cache-image-") as context:
        context = Path(context)
        for source, _ in files:
            target = context / "kernel_cache" / source.relative_to(cache_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target, follow_symlinks=False)
        shutil.copyfile(args.manifest, context / "kernel_cache_manifest.json")
        shutil.copyfile(DOWNLOAD_SCRIPT, context / DOWNLOAD_SCRIPT.name)
        weights_manifest = None
        if args.weights_manifest:
            weights_manifest = PurePosixPath(WEIGHTS_MANIFEST_CONTAINER_PATH).name
            shutil.copyfile(args.weights_manifest, context / weights_manifest)
        dockerfile = context / "Dockerfile"
        dockerfile.write_text(
            render_kernel_cache_dockerfile(manifest["build_key_env"], weights_manifest),
            encoding="utf-8",
        )
        step(f"stage: {len(files)} files, {gigabytes(size)} in {context}")

        step(f"build: {tag} from {base_image}")
        for label, value in labels.items():
            step(f"label: {label}={value}")
        docker(
            [
                "build",
                "--build-arg",
                f"BASE_IMAGE={base_image}",
                "--tag",
                tag,
                *(
                    argument
                    for label, value in labels.items()
                    for argument in ("--label", f"{label}={value}")
                ),
                "--file",
                str(dockerfile),
                str(context),
            ],
            env={**os.environ, "DOCKER_BUILDKIT": "1"},
        )
    image_id = docker(["image", "inspect", "--format", "{{.Id}}", tag], capture=True)
    step(f"image-id: {image_id}")


def copy_from_image(image: str, sources: list[str], folder: Path) -> list[Path]:
    """Copy files of an image into a folder, under their names.

    The container they are read from is created and removed, never started.
    """
    folder.mkdir(parents=True, exist_ok=True)
    targets = [folder / PurePosixPath(source).name for source in sources]
    container = docker(["create", image], capture=True)
    try:
        for source, target in zip(sources, targets):
            docker(["cp", f"{container}:{source}", str(target)], capture=True)
    finally:
        docker(["rm", container], capture=True)
    return targets


def write_image_info(args) -> None:
    """What a local image says it was built for, and with --extract-dir its manifests."""
    image = args.image
    cache_path = image_env(image).get(KERNEL_CACHE_ENV)
    if cache_path != KERNEL_CACHE_CONTAINER_DIR:
        raise CliError(
            f"{image} holds no baked kernel cache: its {KERNEL_CACHE_ENV} is "
            f"{cache_path or 'not set'}, not {KERNEL_CACHE_CONTAINER_DIR}"
        )
    labels = image_labels(image)
    weights = {
        field: labels.get(label) for field, label in WEIGHTS_IMAGE_LABELS.items()
    }
    wanted = [*IMAGE_LABELS.values()]
    if any(weights.values()):
        wanted += WEIGHTS_IMAGE_LABELS.values()
    missing = [label for label in wanted if not labels.get(label)]
    if missing:
        raise CliError(
            f"{image} does not name what it was built for: it has no label "
            f"{', '.join(missing)}. kernel-cache build-image sets them when it "
            "gets --model, --device, --tt-metal-sha and --server-sha."
        )
    info = {
        "image": image,
        **{field: labels[label] for field, label in IMAGE_LABELS.items()},
        # The commit is in the weights manifest only, which --extract-dir reads.
        "tt_weights": {**weights, "commit": None} if any(weights.values()) else None,
        "kernel_cache_path": cache_path,
        "kernel_manifest": None,
        "weights_manifest": None,
    }
    if args.extract_dir:
        sources = [KERNEL_CACHE_MANIFEST_CONTAINER_PATH]
        if info["tt_weights"]:
            sources.append(WEIGHTS_MANIFEST_CONTAINER_PATH)
        copied = copy_from_image(image, sources, args.extract_dir)
        read_kernel_manifest(copied[0], None)
        info["kernel_manifest"] = str(copied[0])
        if info["tt_weights"]:
            held = manifest_fields(
                read_json(copied[1]), PUBLISHED_WEIGHTS_FIELDS, copied[1]
            )
            if any(held[field] != value for field, value in weights.items()):
                raise CliError(
                    f"the labels of {image} name other weights than its weights "
                    f"manifest, copied to {copied[1]}"
                )
            info["tt_weights"]["commit"] = held["commit"]
            info["weights_manifest"] = str(copied[1])
        step(f"extract: {len(copied)} manifest(s) to {args.extract_dir}")
    write_json(args.out, info)
    step(f"image info: {args.out}")


def check_log(args) -> int:
    server_log = args.server_log
    if not server_log.stat().st_size:
        raise CliError(f"{server_log} is empty: it does not show a server start")
    kernels = compiled_kernels(server_log)
    if not kernels:
        step("compiled kernels: 0")
        return 0
    step(f"compiled kernels: {len(kernels)}; first {min(len(kernels), 20)}:")
    for kernel in kernels[:20]:
        step(kernel)
    return 1


def logged_cache_directories(server_log: Path, container_root: str) -> list[str]:
    """Directories under the container's TT_DIT_CACHE_DIR that a server log names.

    tt_dit logs the cache directory of every component it loads or writes.
    """
    named = re.compile(re.escape(container_root.rstrip("/")) + r"/([^\s'\"]+)")
    with open(server_log, encoding="utf-8", errors="replace") as log:
        return sorted(
            {path.rstrip("./") for line in log for path in named.findall(line)}
        )


def variant_cache_directories(
    cache_dir: Path, server_log: Path, container_root: str
) -> list[dict]:
    """Path, file count and bytes (without the marker) of the cache directories the log names.

    Only those directories are scanned; the rest of cache_dir is not published.
    Raises unless every one of them is a finished conversion.
    """
    if not cache_dir.is_dir():
        raise CliError(f"{cache_dir} is not a directory")
    named = logged_cache_directories(server_log, container_root)
    if not named:
        raise CliError(
            f"{server_log} names no directory under {container_root}: it is not "
            "the log of a server start that loaded or wrote the converted weights"
        )
    root = cache_dir.resolve()
    directories, problems = [], []
    for relative in named:
        directory = cache_dir / relative
        # An absolute path would replace cache_dir in both joins.
        if not relative_path(relative) or directory.resolve() != root / relative:
            problems.append(
                f"{relative}: outside {cache_dir} or behind a symbolic link"
            )
            continue
        tree = regular_files(directory) if directory.is_dir() else {}
        sizes = tree.pop(directory, None)
        if not sizes:
            problems.append(f"{relative}: missing or empty")
            continue
        temp_files = fnmatch.filter(sizes, "*.tmp.*")
        if temp_files:
            problems.append(f"{relative}: {len(temp_files)} temp file(s)")
        if CACHE_MARKER not in sizes:
            problems.append(f"{relative}: no {CACHE_MARKER}")
        if any(tree.values()):
            problems.append(f"{relative}: holds a folder")
        tensors = [size for name, size in sizes.items() if name != CACHE_MARKER]
        directories.append(
            {"path": relative, "files": len(tensors), "bytes": sum(tensors)}
        )
    if problems:
        raise CliError(
            f"refusing to upload: the log names cache directories that are not "
            f"finished conversions in {cache_dir}:\n  " + "\n  ".join(problems)
        )
    # The other finished conversions are listed by name; their files are not read.
    finished = {
        Path(folder).relative_to(cache_dir).as_posix()
        for folder, _, names in os.walk(cache_dir)
        if CACHE_MARKER in names
    }
    left_out = sorted(finished - set(named))
    if left_out:
        step(
            f"left out: {len(left_out)} directories the log does not name: "
            + ", ".join(left_out)
        )
    return directories


def original_subset(
    original_dir: Path, described: dict, extra_files: list[str]
) -> tuple[list[dict], list[str]]:
    """Path, bytes and sha256 of the original files a model spec names, and the folders that must exist.

    The files are those the original_files globs match, each index of
    original_shards with the shards it gives for the prefix, and the extra
    files. Every glob and every named file must match a file.
    """
    wanted = list(described["original_files"])
    for rule in described.get("original_shards", []):
        index, prefix = PurePosixPath(rule["index"]), rule["tensor_prefix"]
        wanted.append(glob.escape(index.as_posix()))
        if not (original_dir / index).is_file():
            continue
        weight_map = read_json(original_dir / index).get("weight_map", {})
        shards = {
            (index.parent / str(shard)).as_posix()
            for name, shard in weight_map.items()
            if name.startswith(prefix)
        }
        if not shards:
            raise CliError(f"no {prefix}* weights in {original_dir / index}")
        wanted += [glob.escape(shard) for shard in sorted(shards)]
    wanted += [glob.escape(file) for file in extra_files]

    files, missing = set(), []
    for pattern in wanted:
        matches = [path for path in original_dir.glob(pattern) if path.is_file()]
        files.update(matches)
        if not matches:
            missing.append(pattern)
    if missing:
        raise CliError(
            f"{original_dir} lacks files a start with converted weights reads: "
            + ", ".join(missing)
        )
    root = original_dir.resolve()
    links = sorted(
        path.relative_to(original_dir).as_posix()
        for path in files
        if path.resolve() != root / path.relative_to(original_dir)
    )
    if links:
        raise CliError(
            f"symbolic links are not published; {original_dir} reaches "
            f"{len(links)} file(s) through one: {', '.join(links[:5])}"
        )
    entries = [
        {
            "path": path.relative_to(original_dir).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": file_hash(path),
        }
        for path in sorted(files)
    ]
    return entries, list(described.get("original_folders", []))


def downloaded_revision(original_dir: Path, files: list[str]) -> str:
    """Commit the files were downloaded at, from the records `hf download --local-dir` keeps.

    Raises unless every file has a record and all of them name one commit.
    """
    records = original_dir / ".cache" / "huggingface" / "download"
    revisions, unrecorded = set(), 0
    for relative in files:
        record = records / f"{relative}.metadata"
        lines = record.read_text(encoding="utf-8").split() if record.is_file() else []
        if lines:
            revisions.add(lines[0])
        else:
            unrecorded += 1
    if unrecorded or len(revisions) != 1:
        raise CliError(
            f"the download records under {records} do not give one source "
            f"revision: {unrecorded} of {len(files)} files have no record, "
            f"revisions found: {', '.join(sorted(revisions)) or 'none'}. Give the "
            "revision of the original checkpoint with --source-revision."
        )
    return revisions.pop()


def local_content(cache_dir: Path, original_dir: Path, manifest: dict) -> dict:
    """{repo path: (local path, bytes, sha256)} of every file a manifest publishes.

    Each converted file is read once, here; the manifest has the sha256 of the
    original files.
    """
    content = {}
    for entry in manifest["cache_directories"]:
        directory = cache_dir / entry["path"]
        for name, size in tensor_sizes(directory).items():
            content[f"{TT_WEIGHTS_FOLDER}/{entry['path']}/{name}"] = (
                directory / name,
                size,
                file_hash(directory / name),
            )
    for entry in manifest["original_files"]:
        content[f"{ORIGINAL_SUBSET_FOLDER}/{entry['path']}"] = (
            original_dir / entry["path"],
            entry["bytes"],
            entry["sha256"],
        )
    return content


def content_hash(content: dict) -> str:
    """One sha256 over the sha256 and repo path of every file of a local_content."""
    lines = (f"{sha256}  {path}\n" for path, (_, _, sha256) in sorted(content.items()))
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def differing(files: dict, content: dict, manifest: dict) -> tuple:
    """The manifest's cache directories and original files that a listing of the repo does not hold as they are locally.

    content is the local_content of the manifest. A file the Hub lists with a
    sha256 is compared by it; any other file is read for its git blob id.
    """

    def held(path: str) -> bool:
        local, size, sha256 = content[path]
        return same_content(local, size, files.get(path), sha256)

    directories = []
    for entry in manifest["cache_directories"]:
        folder = f"{TT_WEIGHTS_FOLDER}/{entry['path']}"
        local, remote = (
            {path for path in paths if path.rpartition("/")[0] == folder}
            for paths in (content, files)
        )
        if local != remote or not all(map(held, local)):
            directories.append(entry["path"])
    originals = [
        entry["path"]
        for entry in manifest["original_files"]
        if not held(f"{ORIGINAL_SUBSET_FOLDER}/{entry['path']}")
    ]
    return directories, originals


def manifest_lists(manifest: dict) -> list:
    """The directories, files and folders a weights manifest lists, each in an order that does not depend on the manifest."""
    key = functools.partial(json.dumps, sort_keys=True)
    fields = ("cache_directories", "original_files", "original_folders")
    return [sorted(manifest[field], key=key) for field in fields]


def version_hash(digest: str, manifest: dict) -> str:
    """One sha256 over a content hash and what the manifest lists: what published_version compares."""
    listed = json.dumps(manifest_lists(manifest), sort_keys=True)
    return hashlib.sha256(f"{digest}\n{listed}".encode("utf-8")).hexdigest()


def published_version(
    api, repo, tags: dict, tag: str, manifest: dict, content: dict
) -> tuple | None:
    """(tag, commit, manifest) of a version of the variant that holds the local content, or None.

    Every tag whose commit has the manifest of the variant is a version of it,
    whatever its name. One holds the content when its manifest lists what the
    local one lists and the files at its commit have the local bytes. The given
    tag is tried first, then the tags named after the variant.
    """
    variant, lists, tried = manifest["variant"], manifest_lists(manifest), set()
    for name in sorted(
        tags, key=lambda name: (name != tag, not name.startswith(f"{variant}_"), name)
    ):
        commit = tags[name]
        if commit in tried:
            continue
        tried.add(commit)
        published = published_manifest(api, repo, commit, variant)
        if published is None or manifest_lists(published) != lists:
            continue
        if not any(differing(published_files(api, repo, commit), content, manifest)):
            return name, commit, published
    return None


def upload_plan(
    api, repo, revision, cache_dir, content, manifest, replace_shared
) -> tuple:
    """What to send so the revision holds what the manifest lists.

    Returns the cache directories and original files that differ from the Hub,
    the Hub's files of those directories that the local ones lack, and the
    variants whose manifest leaves the revision first: this one and, with
    replace_shared, those that list a path that would change. Without
    replace_shared such a path is refused.
    """
    files = published_files(api, repo, revision)
    manifest_path = re.compile(rf"{MANIFEST_FOLDER}/([^/]+)\.json")
    variants = {
        match.group(1) for match in map(manifest_path.fullmatch, files) if match
    }
    listed = {}
    for variant in sorted(variants - {manifest["variant"]}):
        other = published_manifest(api, repo, revision, variant)
        paths = [
            f"{TT_WEIGHTS_FOLDER}/{entry['path']}"
            for entry in other["cache_directories"]
        ]
        paths += [
            f"{ORIGINAL_SUBSET_FOLDER}/{entry['path']}"
            for entry in other["original_files"]
        ]
        for path in paths:
            listed.setdefault(path, set()).add(variant)

    directories, originals = differing(files, content, manifest)
    stale = [
        f"{path}/{name}"
        for path in directories
        for name in sorted(
            set(published_directory(files, path)) - set(tensor_sizes(cache_dir / path))
        )
    ]
    changed = [f"{TT_WEIGHTS_FOLDER}/{path}" for path in directories]
    changed += [f"{ORIGINAL_SUBSET_FOLDER}/{path}" for path in originals]
    refused = sorted(set(listed).intersection(changed))
    displaced = sorted(set().union(*(listed[path] for path in refused)))
    if refused and not replace_shared:
        raise CliError(
            f"{repo} holds other content at paths that the manifest of "
            f"{', '.join(displaced)} lists; they are not replaced and nothing was "
            "uploaded:\n  " + "\n  ".join(refused) + "\n--replace-shared replaces "
            f"them: it first removes those manifests from {revision}, until the "
            "variants are uploaded again. Their tags keep what they hold."
        )
    retire = sorted({manifest["variant"], *displaced} & variants)
    return directories, stale, originals, retire


def describe_variant(args) -> dict:
    """The manifest of one variant: what its server start used, and where that came from."""
    env_vars = spec_env_values(args.spec_json)
    described = spec_prebuilt_artifacts(args.spec_json)
    if "original_files" not in described:
        raise CliError(
            f"no metadata.{SPEC_METADATA_KEY}.original_files in the model spec "
            f"{args.spec_json}: it lists the files of the original checkpoint a "
            "start with converted weights still reads, and without it nothing "
            "says what to publish"
        )
    extra_files = spec_extra_files(args.spec_json)
    if "TT_DIT_CACHE_DIR" not in env_vars:
        raise CliError(f"no TT_DIT_CACHE_DIR in the env_vars of {args.spec_json}")
    directories = variant_cache_directories(
        args.cache_dir, args.server_log, env_vars["TT_DIT_CACHE_DIR"]
    )
    meshes = sorted(
        {mesh for entry in directories for mesh in MESH_SHAPE.findall(entry["path"])}
    )
    if len(meshes) != 1:
        raise CliError(
            "the cache directory names must carry one mesh shape, found "
            + (", ".join(meshes) or "none")
        )
    originals, folders = original_subset(args.original_dir, described, extra_files)
    step(
        f"scan: {len(directories)} cache directories, "
        f"{sum(entry['files'] for entry in directories)} files, "
        f"{gigabytes(sum(entry['bytes'] for entry in directories))}; "
        f"{len(originals)} original files, "
        f"{gigabytes(sum(entry['bytes'] for entry in originals))}"
    )
    # The extra files come from other repos; the source revision is not theirs.
    checkpoint_files = [
        entry["path"] for entry in originals if entry["path"] not in extra_files
    ]
    source_repo = read_model_spec(args.spec_json).get("hf_weights_repo")
    if not source_repo:
        step(
            f"source: no hf_weights_repo in {args.spec_json}; the manifest "
            "records the source repo as unknown"
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "variant": args.variant,
        "created_utc": utc_now(),
        "source": {
            "repo": source_repo or "unknown",
            "revision": args.source_revision
            or downloaded_revision(args.original_dir, checkpoint_files),
        },
        "mesh_shape": meshes[0],
        "tt_metal_sha": args.tt_metal_sha,
        "server_sha": args.server_sha,
        "cache_directories": directories,
        "original_files": originals,
        "original_folders": folders,
    }


def upload_tt_weights(args, api=None) -> None:
    """Publish one variant: its cache directories, its original subset, its manifest and a tag.

    Only content that is not published yet is uploaded: when a version of the
    variant holds the local bytes, whatever its tag, nothing is sent and the
    manifest written out is the one of that version. The repo holds other
    variants and they share directories. A path another variant's manifest lists
    is left as it is, or the upload is refused, or with --replace-shared that
    manifest is removed first; a file the Hub already holds is not sent again.
    The upload takes several commits, so this variant's manifest is removed
    first and written back last: a commit with the manifest is a finished
    upload. The tag is made only after the files at that commit have the content
    of the local ones. Tags are not moved: when the tag name holds another
    version, the new tag ends in the first 8 characters of a hash over the
    content and what the manifest lists. Without a Hub client, the one of
    HF_TOKEN is used.
    """
    api = api or hugging_face_api()
    repo, variant, branch = args.repo, args.variant, WEIGHTS_BRANCH
    manifest = describe_variant(args)
    directories, originals = manifest["cache_directories"], manifest["original_files"]
    content = local_content(args.cache_dir, args.original_dir, manifest)
    digest = content_hash(content)
    step(f"content: {len(content)} files, sha256 {digest}")
    tag = (
        f"{variant}_src-{manifest['source']['revision'][:8]}"
        f"_mesh{manifest['mesh_shape']}_ttm-{args.tt_metal_sha[:8]}"
    )

    api.create_repo(repo_id=repo, private=True, exist_ok=True)
    if api.model_info(repo_id=repo).private is not True:
        raise CliError(
            f"{repo} exists and is not private; converted weights are only "
            "published to a private repo"
        )
    tags = {
        ref.name: ref.target_commit for ref in api.list_repo_refs(repo_id=repo).tags
    }
    held = published_version(api, repo, tags, tag, manifest, content)
    if held:
        tag, commit, manifest = held
        step(
            f"unchanged: {repo} holds this content as tag {tag} at commit "
            f"{commit}; nothing was uploaded"
        )
    else:
        if tag in tags:
            taken, tag = tag, f"{tag}_{version_hash(digest, manifest)[:8]}"
            step(
                f"tag: {taken} holds another version: the same inputs gave other "
                f"bytes or another list of files and folders; this version is "
                f"tagged {tag}"
            )
        if tag in tags:
            raise CliError(
                f"tag {tag} already exists in {repo} with other content; tags "
                "are not moved"
            )
        api.create_branch(repo_id=repo, branch=branch, exist_ok=True)
        send_directories, stale, send_originals, retire = upload_plan(
            api, repo, branch, args.cache_dir, content, manifest, args.replace_shared
        )
        for name in retire:
            path = f"{MANIFEST_FOLDER}/{name}.json"
            api.delete_file(
                path_in_repo=path,
                repo_id=repo,
                revision=branch,
                commit_message=f"Remove {path} until {name} is uploaded",
            )
        displaced = [name for name in retire if name != variant]
        if displaced:
            step(
                f"replace-shared: removed the manifest of {', '.join(displaced)} "
                f"from {branch}; upload them again"
            )
        if send_directories:
            api.upload_folder(
                repo_id=repo,
                folder_path=str(args.cache_dir),
                path_in_repo=TT_WEIGHTS_FOLDER,
                revision=branch,
                commit_message=f"Upload converted weights of {variant}",
                allow_patterns=[f"{glob.escape(path)}/*" for path in send_directories],
                ignore_patterns=[f"*/{CACHE_MARKER}"],
                delete_patterns=[glob.escape(path) for path in stale] or None,
            )
        if send_originals:
            api.upload_folder(
                repo_id=repo,
                folder_path=str(args.original_dir),
                path_in_repo=ORIGINAL_SUBSET_FOLDER,
                revision=branch,
                commit_message=f"Upload original subset of {variant}",
                allow_patterns=[glob.escape(path) for path in send_originals],
            )
        step(
            f"upload: {len(send_directories)} of {len(directories)} cache directories "
            f"and {len(send_originals)} of {len(originals)} original files to {repo} "
            f"at {branch}; the Hub already holds the rest"
        )
        commit = api.upload_file(
            path_or_fileobj=(json.dumps(manifest, indent=2) + "\n").encode("utf-8"),
            path_in_repo=f"{MANIFEST_FOLDER}/{variant}.json",
            repo_id=repo,
            revision=branch,
        ).oid
        step(f"commit: {commit}")

        changed_directories, changed_originals = differing(
            published_files(api, repo, commit), content, manifest
        )
        if changed_directories or changed_originals:
            raise CliError(
                f"commit {commit} of {repo} does not hold the local files in "
                f"{', '.join(changed_directories + changed_originals)}: something "
                f"else changed {branch} during the upload. Nothing was tagged; run "
                "the upload again."
            )
        api.create_tag(repo_id=repo, tag=tag, revision=commit)
        step(f"tag: {tag}")

    version = {"repo": repo, "tag": tag, "commit": commit, "uploaded": not held}
    write_json(args.manifest_out, {**manifest, **version})
    step(f"manifest: {args.manifest_out}")


def write_release_file(args) -> None:
    kernel = read_kernel_manifest(args.kernel_manifest, args.base_image)
    kernel_cache_env = {KERNEL_CACHE_ENV: kernel["kernel_cache_path"]}
    kernel_cache_env.update(
        {
            name: value
            for name, value in kernel["build_key_env"].items()
            if value is not None
        }
    )

    tt_weights = None
    if args.weights_manifest:
        tt_weights = manifest_fields(
            read_json(args.weights_manifest),
            PUBLISHED_WEIGHTS_FIELDS,
            args.weights_manifest,
        )

    identity = {
        "model": args.model,
        "device": args.device,
        "tt_metal_sha": args.tt_metal_sha,
        "server_sha": args.server_sha,
        "image_digest": args.image_digest,
        "kernel_cache_env": kernel_cache_env,
        "tt_weights": tt_weights
        and {key: tt_weights[key] for key in ("repo", "variant", "commit")},
    }
    release_hash = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    write_json(
        args.out,
        {
            "schema_version": SCHEMA_VERSION,
            "release_hash": release_hash,
            "created_utc": utc_now(),
            "model": args.model,
            "device": args.device,
            "tt_metal_sha": args.tt_metal_sha,
            "server_sha": args.server_sha,
            "image": {"reference": args.image, "digest": args.image_digest},
            "kernel_cache": {
                "path": kernel["kernel_cache_path"],
                "manifest_in_image": KERNEL_CACHE_MANIFEST_CONTAINER_PATH,
                "env": kernel_cache_env,
                "build_keys": kernel["build_keys"],
                "kernel_hash_dirs": kernel["kernel_hash_dirs"],
                "files": kernel["files"],
                "bytes": kernel["bytes"],
            },
            "tt_weights": tt_weights,
            "tests_outcome": args.tests_outcome,
            "warm_ready_seconds": args.warm_ready_seconds,
            "run_url": args.run_url,
        },
    )
    step(f"release_hash: {release_hash}")
    step(f"release file: {args.out}")


def cached_snapshot(hf_cache: Path, repo: str) -> tuple:
    """(commit, snapshot folder, None) of a repo in a Hugging Face home, or what is wrong as the third.

    The commit is the one refs/main names: the cache has no other record of
    what a download of the repo would fetch.
    """
    hub = hf_cache / "hub"
    folder = hub / f"models--{repo.replace('/', '--')}"
    if not folder.is_dir():
        return None, None, f"no {folder.name} in {hub}"
    ref = f"refs/{HF_CACHE_BRANCH}"
    try:
        commit = (folder / ref).read_text(encoding="utf-8").strip()
    except (OSError, ValueError) as error:
        reason = getattr(error, "strerror", None) or type(error).__name__
        return None, None, f"{ref} cannot be read: {reason}"
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        return None, None, f"{ref} names no commit"
    snapshot = folder / "snapshots" / commit
    if not snapshot.is_dir():
        return commit, None, f"no snapshot of {ref}, {commit}"
    return commit, snapshot, None


def readable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.R_OK)


def snapshot_files(snapshot: Path) -> tuple[dict, list]:
    """{repo path: file} of the files a snapshot has the bytes of, and the repo paths of the others.

    A file of a snapshot is a link to a blob, and with newer versions of
    huggingface_hub that blob is a link too. A file whose blob the cache does
    not hold, or that this user cannot read, is one of the others.
    """

    def unreadable(error: OSError):
        raise CliError(f"cannot read {error.filename}: {error.strerror}")

    held, others = {}, []
    for directory, folders, names in os.walk(snapshot, onerror=unreadable):
        folders.sort()
        for name in sorted(names):
            path = Path(directory) / name
            relative = path.relative_to(snapshot).as_posix()
            if readable_file(path):
                held[relative] = path
            else:
                others.append(relative)
    return held, others


def glob_matches(pattern: str, path: str) -> bool:
    """Whether a glob, as Path.glob reads it, matches a relative file path or a folder the file is in."""

    def matches(wanted: tuple, parts: tuple) -> bool:
        if not wanted:
            return True
        if wanted[0] == "**":
            return any(
                matches(wanted[1:], parts[skip:]) for skip in range(len(parts) + 1)
            )
        return (
            bool(parts)
            and fnmatch.fnmatchcase(parts[0], wanted[0])
            and matches(wanted[1:], parts[1:])
        )

    return matches(PurePosixPath(pattern).parts, PurePosixPath(path).parts)


def checkpoint_in_hf_cache(spec, hf_cache: Path) -> tuple[dict, dict]:
    """What a Hugging Face home holds of the checkpoint host setup would download for a model.

    Host setup downloads the checkpoint repo without the files its excludes
    match and each file of metadata.hf_extra_files into
    <local_subdir>/<filename>. It takes the folder as complete when every glob
    of metadata.hf_required_globs matches a file or a folder in it and every
    extra file is there. Returns what model-info writes of that, per repo, and
    {path in the checkpoint folder: file of the cache} of what a build copies.
    The cache lists no file it never fetched, so a file no glob requires is
    not missed. min_disk_gb is the free disk space, in GiB, host setup wants
    before the download, or None when the spec names none. Nothing is written.
    """
    from workflows.setup_host import _hf_download_exclude_args

    # The values of host setup's --exclude options, matched as hf download
    # matches them: a pattern that ends in / takes everything below.
    excludes = [
        pattern + "*" * pattern.endswith("/")
        for pattern in _hf_download_exclude_args(spec)[1::2]
    ]

    def downloaded(path: str) -> bool:
        return not any(fnmatch.fnmatchcase(path, pattern) for pattern in excludes)

    commit, snapshot, problem = cached_snapshot(hf_cache, spec.hf_weights_repo)
    files, missing = {}, [problem] if problem else []
    if snapshot:
        held, others = snapshot_files(snapshot)
        files = {path: file for path, file in held.items() if downloaded(path)}
        missing += [f"{path} (no readable blob)" for path in others if downloaded(path)]
    checkpoint = {
        "repo": spec.hf_weights_repo,
        "commit": commit,
        "complete": False,
        "missing": missing,
        "files": len(files),
        "bytes": sum(file.stat().st_size for file in files.values()),
    }

    extra_files = []
    for extra in spec.metadata.get("hf_extra_files", []):
        try:
            repo, filename = extra["repo"], extra["filename"]
            path = (PurePosixPath(extra["local_subdir"]) / filename).as_posix()
        except (KeyError, TypeError) as error:
            raise CliError(
                f"metadata.hf_extra_files of the model spec of {spec.hf_model_repo} "
                "is not a list of entries with repo, local_subdir and filename"
            ) from error
        if not relative_path(path) or not relative_path(filename):
            raise CliError(
                f"metadata.hf_extra_files of the model spec of {spec.hf_model_repo} "
                f"names a file outside the checkpoint folder: {path}"
            )
        extra_commit, extra_snapshot, problem = cached_snapshot(hf_cache, repo)
        if extra_snapshot and not readable_file(extra_snapshot / filename):
            problem = filename
        if not problem:
            # Host setup fetches it after the checkpoint, over a file of that path.
            files[path] = extra_snapshot / filename
        extra_files.append(
            {
                "repo": repo,
                "filename": filename,
                "path": path,
                "commit": extra_commit,
                "complete": False,
                "missing": [problem] if problem else [],
                "bytes": 0 if problem else files[path].stat().st_size,
            }
        )
    if snapshot:
        # Host setup looks for them in the folder that holds the extra files too.
        missing += [
            pattern
            for pattern in spec.metadata.get("hf_required_globs", [])
            if not any(glob_matches(pattern, path) for path in files)
        ]
    for entry in (checkpoint, *extra_files):
        entry["complete"] = not entry["missing"]
    report = {
        "dir": str(hf_cache),
        "complete": all(entry["complete"] for entry in (checkpoint, *extra_files)),
        "checkpoint": checkpoint,
        "extra_files": extra_files,
        "min_disk_gb": spec.min_disk_gb,
    }
    return report, files


def model_info(args) -> dict:
    """What model-info writes: the first of resolved_model."""
    return resolved_model(args)[0]


def resolved_model(args) -> tuple:
    """What CI takes from the spec of a catalog model, before it makes the artifacts.

    The spec is the one run.py resolves for the model on the device: the default
    implementation, from the dev catalog with --dev-mode. The catalog is loaded
    when workflows.model_spec is imported and needs PyYAML, so the import is
    here and the other commands run without it. Returns that, the spec and,
    with --host-hf-cache, the files of the cache a build copies.
    """
    if args.dev_mode:
        os.environ["MODEL_SPECS_ENV"] = "dev"
    try:
        from workflows.model_spec import get_runtime_model_spec
        from workflows.runtime_config import RuntimeConfig
        from workflows.setup_host import SetupConfig
        from workflows.utils import get_default_persistent_volume_root
    except ImportError as error:
        raise CliError(
            f"model-info loads the model catalog as run.py does, which needs "
            f"PyYAML: {error}"
        ) from error
    try:
        spec, _, _ = get_runtime_model_spec(model=args.model, device=args.device)
    except ValueError as error:
        raise CliError(f"{args.model} on {args.device}: {error}") from error
    model, device = spec.hf_model_repo, spec.device_type.name.lower()
    if not spec.metadata.get(SPEC_METADATA_KEY):
        raise CliError(
            f"the model spec of {model} on {device} has no "
            f"metadata.{SPEC_METADATA_KEY}: prebuilt artifacts are made only for "
            "a model whose spec has it"
        )
    variant = spec.model_name.lower()
    if not VARIANT_SLUG.fullmatch(variant):
        raise CliError(
            f"the name of {model} gives the variant '{variant}'; a variant is "
            "lowercase letters and digits joined by single hyphens"
        )
    if "TT_DIT_CACHE_DIR" not in spec.env_vars:
        raise CliError(
            f"no TT_DIT_CACHE_DIR in the env_vars of the model spec of {model} "
            f"on {device}"
        )
    if args.override_docker_image:
        # As run.py does: the tag of the image gives the version, which is in
        # the name of the model's folder on the host volume.
        spec.apply_overrides(
            RuntimeConfig(
                model=args.model,
                workflow="server",
                device=args.device,
                override_docker_image=args.override_docker_image,
            )
        )
    # Host setup's paths for a run with --host-volume. The container side is the
    # same for any host folder.
    setup = SetupConfig(
        model_spec=spec,
        host_volume=str(
            args.host_volume or get_default_persistent_volume_root(project_root)
        ),
    )
    info = {
        "model": model,
        "device": device,
        "variant": variant,
        "weights_repo_name": PurePosixPath(spec.hf_weights_repo).name
        + WEIGHTS_REPO_SUFFIX,
        "converted_weights_dir": str(spec.env_vars["TT_DIT_CACHE_DIR"]),
        "original_dir": str(setup.container_model_weights_path),
    }
    if args.host_volume:
        # The server sees the model's folder of the host volume as its cache root.
        cache_root = PurePosixPath(setup.cache_root)
        for name in ("converted_weights_dir", "original_dir"):
            folder = PurePosixPath(info[name])
            if cache_root not in folder.parents:
                raise CliError(
                    f"{name} of {model} on {device}, {folder}, is not in "
                    f"{cache_root}, the one folder of --host-volume the server sees"
                )
            info[f"host_{name}"] = str(
                setup.host_model_volume_root / folder.relative_to(cache_root)
            )
    cached = None
    if args.host_hf_cache:
        # The folder as host setup takes it from run.py --host-hf-cache.
        hf_cache = Path(args.host_hf_cache).expanduser().resolve()
        info["hf_cache"], cached = checkpoint_in_hf_cache(spec, hf_cache)
    return info, spec, cached


def write_model_info(args) -> None:
    write_json(args.out, model_info(args))
    step(f"model info: {args.out}")


def tagged_repository(image: str) -> str:
    """Repository of an image reference; an error unless the reference ends in a tag."""
    repository, _, tag = image.rpartition(":")
    if not repository or not tag or "/" in tag or "@" in image:
        raise CliError(f"'{image}' is not an image reference with a tag")
    return repository


def local_only_name(image: str) -> str:
    """The path and tag of an image on the registry host that never resolves.

    run.py reads the version of the model's volume folder from the tag.
    """
    host, _, path = image.partition("/")
    if not path or not ("." in host or ":" in host or host == "localhost"):
        path = image
    return f"{LOCAL_ONLY_REGISTRY}/{path}"


def unbaked_image_env(image: str) -> dict:
    """Env of the image a build starts from, which is pulled when docker does not hold it.

    The local tag can be on a baked image the registry never got, so the tag is
    pulled once before such an image is refused: a second bake would add a
    second copy of the kernels.
    """
    try:
        env = image_env(image)
    except CliError:
        try:
            docker(["pull", image])
        except CliError as error:
            raise CliError(
                f"{image} is not a local image and cannot be pulled"
            ) from error
        env = image_env(image)
    pulled = "also after a pull of its tag"
    if KERNEL_CACHE_ENV in env:
        try:
            docker(["pull", image])
        except CliError:
            pulled = "and its tag could not be pulled"
        env = image_env(image)
    if KERNEL_CACHE_ENV in env:
        raise CliError(
            f"{image} already holds a baked kernel cache, {pulled}; start from "
            "the image as built"
        )
    return env


def checkout_head() -> str:
    result = subprocess.run(
        ["git", "-C", str(project_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise CliError(f"git rev-parse HEAD failed in {project_root}")
    return result.stdout.strip()


def server_containers() -> list[str]:
    names = docker(
        ["ps", "--filter", f"name={SERVER_CONTAINER}", "--format", "{{.Names}}"],
        capture=True,
    )
    return names.split()


def checked_build(args, upload_token: str) -> argparse.Namespace:
    """What a build needs to know before it starts a server; an error for a build that cannot finish."""
    for image in (args.base_image, args.push_as or args.base_image):
        tagged_repository(image)
    repo = "" if args.tt_weights_repo == "none" else args.tt_weights_repo
    if repo and repo != "auto" and not WEIGHTS_REPO_ID.fullmatch(repo):
        raise CliError(
            "--tt-weights-repo is auto, none (image only) or a Hugging Face repo "
            f"id (ORG/NAME), got '{repo}'"
        )
    if args.no_push and repo:
        raise CliError(
            "--no-push goes with --tt-weights-repo none only: published weights "
            "without a pushed image help nobody"
        )
    if args.no_push and not args.push_as:
        raise CliError(
            "--no-push needs --push-as, the reference the checked image gets: "
            "the tag of the base image stays on the image as built"
        )
    if repo == "auto" and not args.tt_weights_org:
        raise CliError("--tt-weights-repo auto needs the org in --tt-weights-org")
    unset = [name for name in SERVER_SECRETS if not os.environ.get(name)]
    if unset:
        raise CliError(
            f"{' and '.join(unset)} must be in the environment: run.py gives "
            "them to the server"
        )
    if repo and not upload_token:
        raise CliError(
            f"publishing the converted weights needs the upload token in "
            f"{UPLOAD_TOKEN_ENV}; --tt-weights-repo none bakes the image only"
        )
    if DOTENV.exists():
        raise CliError(
            f"{DOTENV} exists; build writes that file for its server starts and "
            "removes it, so move it away first"
        )
    out_dir = args.out_dir.resolve()
    work = out_dir / "work"
    if work.exists():
        raise CliError(
            f"{work} exists: a build that did not end left it, with files of the "
            "server user of the container; remove it first"
        )
    try:
        docker(["buildx", "version"], capture=True)
    except CliError as error:
        raise CliError("the bake needs the docker buildx plugin") from error
    running = server_containers()
    if running:
        raise CliError(
            f"a server container is already running: {', '.join(running)}; build "
            "starts the server itself"
        )
    tt_metal_sha = unbaked_image_env(args.base_image).get(TT_METAL_SHA_ENV, "")
    if not re.fullmatch(r"[0-9a-f]{40}", tt_metal_sha):
        raise CliError(
            f"{args.base_image} is not built from an exact tt-metal commit: its "
            f"{TT_METAL_SHA_ENV} is '{tt_metal_sha}'"
        )
    # --dev-mode mounts the checkout's server code over the image's, and the
    # checkout's tools describe the image: both have to be one commit.
    server_sha = checkout_head()
    given = args.server_sha
    if not re.fullmatch(r"[0-9a-f]{7,40}", given) or not server_sha.startswith(given):
        raise CliError(
            f"--server-sha {given} is not the commit of this checkout, {server_sha}"
        )
    # The host folders of the weights are those of a run.py start of the base image.
    info, spec, cached = resolved_model(
        argparse.Namespace(
            model=args.model,
            device=args.device,
            dev_mode=args.dev_mode,
            host_volume=args.host_volume if repo or args.host_hf_cache else None,
            override_docker_image=args.base_image,
            host_hf_cache=args.host_hf_cache,
        )
    )
    seed = checkpoint_seed(args, info, spec, cached) if args.host_hf_cache else None
    hub = None
    if repo == "auto":
        repo = f"{args.tt_weights_org}/{info['weights_repo_name']}"
        if not WEIGHTS_REPO_ID.fullmatch(repo):
            raise CliError(
                f"--tt-weights-org and the model give the repo '{repo}', which is "
                "no Hugging Face repo id (ORG/NAME)"
            )
    if repo:
        # Before huggingface_hub is imported, which reads this setting of large
        # uploads then. The token is tried now, not after the capture start.
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        hub = hugging_face_api(upload_token)
        try:
            hub.whoami()
        except Exception as error:
            reason = (str(error).splitlines() or [type(error).__name__])[0]
            raise CliError(
                f"the Hub does not take the upload token in {UPLOAD_TOKEN_ENV}: "
                f"{reason}"
            ) from error
    step(
        f"checks: {args.base_image} is tt-metal {tt_metal_sha[:8]}, the server is "
        f"{server_sha[:8]}, weights repo {repo or 'none'}"
    )
    return argparse.Namespace(
        info=info,
        weights_repo=repo,
        hub=hub,
        tt_metal_sha=tt_metal_sha,
        server_sha=server_sha,
        local_image=local_only_name(args.base_image),
        push_as=args.push_as or args.base_image,
        out_dir=out_dir,
        work=work,
        cache=None,
        baked=False,
        seed=seed,
    )


def checkpoint_seed(args, info: dict, spec, cached: dict) -> argparse.Namespace:
    """What a build copies from a Hugging Face home before its first start.

    An error when the cache lacks a file of the checkpoint, when it holds
    another commit than --source-revision names, when the checkpoint folder
    of the host volume holds files, as the copy would mix with them, and when
    the disk of the host volume has less free space than host setup wants.
    """
    held = info["hf_cache"]
    lacking = [
        f"{entry['repo']}: {', '.join(entry['missing'])}"
        for entry in (held["checkpoint"], *held["extra_files"])
        if entry["missing"]
    ]
    if lacking:
        raise CliError(
            f"the Hugging Face cache {held['dir']} does not hold the checkpoint "
            f"of {info['model']}, so no server was started; missing in "
            + "; ".join(lacking)
        )
    commit = held["checkpoint"]["commit"]
    if args.source_revision and args.source_revision != commit:
        raise CliError(
            f"--source-revision {args.source_revision} is not the commit of the "
            f"checkpoint in the Hugging Face cache, {commit}; leave it out"
        )
    folder = Path(info["host_original_dir"])
    if folder.is_symlink() or (
        folder.exists() and not (folder.is_dir() and not any(folder.iterdir()))
    ):
        raise CliError(
            f"{folder} already holds files; with --host-hf-cache the checkpoint "
            "is copied there, so give a --host-volume without it, or leave "
            "--host-hf-cache out to use those files"
        )
    check_disk_of_the_copy(args.host_volume, held["min_disk_gb"], info["model"])
    return argparse.Namespace(
        spec=spec, files=cached, folder=folder, commit=commit, cache=held["dir"]
    )


def check_disk_of_the_copy(host_volume: Path, min_disk_gb, model: str) -> None:
    """Refuse a host volume on a disk host setup would not download the checkpoint to.

    Before a download host setup wants min_disk_gb of the spec free, in whole
    GiB (check_disk_space of workflows/setup_host.py). It does not ask once
    the checkpoint folder is complete, which the copy makes it, so the same is
    asked here, before the copy. A host volume that is not there yet is on
    the disk of the nearest folder above it. A spec without min_disk_gb asks
    for nothing.
    """
    if min_disk_gb is None:
        return
    folder = Path(host_volume).expanduser().resolve()
    existing = next(path for path in (folder, *folder.parents) if path.exists())
    _, _, free = shutil.disk_usage(existing)
    free_gb = free // 1024**3
    if free_gb < min_disk_gb:
        raise CliError(
            f"the disk of --host-volume {folder} has {free_gb} GB free and the "
            f"model spec of {model} requires {min_disk_gb} GB (min_disk_gb), as "
            "host setup does before a download, so nothing was copied and no "
            "server was started"
        )


def seed_checkpoint(args, seed) -> None:
    """Fill the checkpoint folder of the host volume from a Hugging Face home, as a download by host setup would.

    The bytes are copied: the server sees the host volume only and the upload
    takes no link. A file is written under a name host setup takes for an
    unfinished download and renamed when it is whole. After the copy host
    setup has to take the folder as complete, so that no start downloads
    anything. The folder held nothing before, so a copy that fails is removed.
    """
    from workflows.setup_host import HostSetupManager

    folder, files = seed.folder, seed.files
    size = sum(file.stat().st_size for file in files.values())
    step(
        f"checkpoint: copying {len(files)} files, {gigabytes(size)}, at commit "
        f"{seed.commit} from {seed.cache} to {folder}"
    )
    started = time.monotonic()
    try:
        for path, source in sorted(files.items()):
            target = folder / path
            target.parent.mkdir(parents=True, exist_ok=True)
            unfinished = target.with_name(target.name + UNFINISHED_SUFFIX)
            shutil.copyfile(source, unfinished)
            unfinished.replace(target)
        setup = HostSetupManager(
            model_spec=seed.spec, automatic=True, host_volume=str(args.host_volume)
        )
        if not setup.check_setup():
            raise CliError(
                f"host setup does not take the files copied to {folder} as a "
                "complete checkpoint and would download it, so no server was "
                "started and the copy was removed"
            )
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    step(
        f"checkpoint: copied in {round(time.monotonic() - started)} s; host "
        "setup downloads nothing"
    )


def print_log_tail(server_log: Path) -> None:
    """The end of a server log: the reason of a failed start is there, and a job may keep no log."""
    lines = server_log.read_text(encoding="utf-8", errors="replace").splitlines()
    step(f"last {min(len(lines), LOG_TAIL_LINES)} lines of {server_log}:")
    for line in lines[-LOG_TAIL_LINES:]:
        step(line)


def start_server(args, image: str, options: list[str], server_env: dict) -> tuple:
    """Start the server from an image with run.py and stop it once it is ready.

    run.py returns when /health answers and leaves the server running. Returns
    what docker inspect says of the container, the seconds from docker run to
    ready, and the server logs and the runtime model specs the start wrote.
    """
    from workflows.utils import get_default_workflow_root_log_dir

    logs = get_default_workflow_root_log_dir()
    secrets = {name: os.environ[name] for name in SERVER_SECRETS}
    lines = [f"{name}={value}\n" for name, value in {**secrets, **server_env}.items()]
    DOTENV.unlink(missing_ok=True)
    with open(os.open(DOTENV, os.O_WRONLY | os.O_CREAT, 0o600), "w") as dotenv:
        dotenv.writelines(lines)

    def written(pattern: str) -> set:
        return set(logs.glob(pattern))

    patterns = ("docker_server/*.log", "runtime_model_specs/*.json")
    before = [written(pattern) for pattern in patterns]
    command = [sys.executable, str(RUN_PY), "--model", args.model]
    command += ["--workflow", "server", "--device", args.device, "--docker-server"]
    command += ["--dev-mode"] * args.dev_mode + ["--ci-mode"] * args.ci_mode
    if args.device_id:
        command += ["--device-id", args.device_id]
    command += ["--override-docker-image", image]
    command += ["--host-volume", str(args.host_volume), *options]
    # run.py waits for /health only when it may retry the start.
    run_env = {
        **os.environ,
        "AUTOMATIC_HOST_SETUP": "1",
        "TT_SERVER_BOOT_ATTEMPTS": "2",
    }
    for name in ("no_proxy", "NO_PROXY"):
        run_env[name] = f"localhost,127.0.0.1,{os.environ.get(name, '')}"
    exit_code = subprocess.run(command, cwd=project_root, env=run_env).returncode
    ready = time.time()

    # A failed start can leave its server running, and the next one needs the devices.
    names = server_containers()
    inspected = json.loads(docker(["inspect", *names], capture=True)) if names else []
    for name in names:
        docker(["stop", name], capture=True)
    server_logs, specs = (
        sorted(written(pattern) - old) for pattern, old in zip(patterns, before)
    )
    failure = None
    if exit_code:
        failure = f"run.py exited with {exit_code}: no server came up from {image}"
    elif len(names) != 1:
        failure = "expected one running server container after the start, got: "
        failure += ", ".join(names) or "none"
    elif not (server_logs and specs):
        failure = f"the start left no server log or runtime model spec in {logs}"
    if failure:
        if server_logs:
            print_log_tail(server_logs[-1])
        raise CliError(failure)
    started = re.sub(r"\.\d+", "", inspected[0]["State"]["StartedAt"])
    started = datetime.strptime(started, "%Y-%m-%dT%H:%M:%SZ")
    seconds = round(ready - started.replace(tzinfo=timezone.utc).timestamp())
    return inspected[0], seconds, server_logs, specs


def joined_log(server_logs: list, target: Path) -> Path:
    """One file with the logs of every attempt of a start: a retried start writes several."""
    with open(target, "wb") as joined:
        for server_log in server_logs:
            joined.write(server_log.read_bytes())
    return target


def take_ownership(image: str, folder: Path) -> None:
    """Give this user a folder the server user of a container wrote.

    A root container of the image runs chown with only that folder mounted, so
    no sudo is needed on the host.
    """
    owner = f"{os.getuid()}:{os.getgid()}"
    command = ["run", "--rm", "--network", "none", "--user", "0:0"]
    command += ["--entrypoint", "chown", "--volume", f"{folder}:/captured", image]
    docker([*command, "-hR", owner, "/captured"], capture=True)


def push_image(image_id: str, reference: str) -> str:
    """Tag an image, push it and return the digest docker recorded for its repository.

    A push that fails takes the tag off the image again: with the tag on it, a
    later job would take the local image for the one in the registry.
    """
    repository = tagged_repository(reference)
    docker(["tag", image_id, reference])
    for attempt in range(1, PUSH_ATTEMPTS + 1):
        step(f"push: {reference}, attempt {attempt} of {PUSH_ATTEMPTS}")
        try:
            docker(["push", reference])
            break
        except CliError as error:
            if attempt < PUSH_ATTEMPTS:
                time.sleep(PUSH_RETRY_SECONDS)
                continue
            with contextlib.suppress(CliError):
                docker(["image", "rm", reference], capture=True)
            raise CliError(
                f"docker push {reference} failed {PUSH_ATTEMPTS} times"
            ) from error
    recorded = docker(
        ["image", "inspect", "--format", "{{json .RepoDigests}}", reference],
        capture=True,
    )
    digests = [
        entry.partition("@")[2]
        for entry in json.loads(recorded) or []
        if entry.startswith(f"{repository}@")
    ]
    if len(digests) != 1 or not re.fullmatch(r"sha256:[0-9a-f]{64}", digests[0]):
        raise CliError(
            f"docker recorded no digest of {repository} for {reference} after "
            f"the push, got {digests}"
        )
    return digests[0]


def captured_kernels(args, plan) -> tuple:
    """Capture start from the base image; returns the captured cache, its manifest, and the log and runtime spec of the start."""
    base_image, work = args.base_image, plan.work
    # The server user in the container writes here, whatever its uid is on the host.
    plan.cache = work / "kernel_cache"
    plan.cache.mkdir()
    plan.cache.chmod(0o777)
    step(f"capture: starting the server from {base_image}")
    _, _, server_logs, specs = start_server(
        args,
        base_image,
        ["--kernel-cache-dir", str(plan.cache)],
        {**SERVER_ENV, **CAPTURE_ENV},
    )
    take_ownership(base_image, plan.cache)
    cache, plan.cache = plan.cache, None
    capture_log = joined_log(server_logs, work / "capture_server.log")
    # run.py pulled the image for the start, so it is checked again.
    if KERNEL_CACHE_ENV in image_env(base_image):
        raise CliError(
            f"{base_image}, as the capture start pulled it, already holds a baked "
            "kernel cache: another job pushed it under this tag. Nothing was baked"
        )
    kernel_manifest = plan.out_dir / "kernel_cache_manifest.json"
    try:
        kernel_cache_manifest(
            argparse.Namespace(
                cache_dir=cache,
                server_log=capture_log,
                base_image=base_image,
                env_file=DOTENV,
                spec_json=specs[-1],
                out=kernel_manifest,
            )
        )
    except CliError as error:
        reason = str(error).rstrip(".")
        raise CliError(
            f"{reason}. Nothing was baked: {base_image} stays as built"
        ) from error
    return cache, kernel_manifest, capture_log, specs[-1]


def checked_image(args, plan, cache, kernel_manifest, weights_manifest) -> tuple:
    """Bake under the local-only name and start the server from that image; returns its id and the seconds to ready."""
    plan.baked = True
    build_kernel_cache_image(
        argparse.Namespace(
            base_image=args.base_image,
            cache_dir=cache,
            manifest=kernel_manifest,
            tag=plan.local_image,
            weights_manifest=weights_manifest,
            model=plan.info["model"],
            device=plan.info["device"],
            tt_metal_sha=plan.tt_metal_sha,
            server_sha=plan.server_sha,
        )
    )
    image_id = docker(
        ["image", "inspect", "--format", "{{.Id}}", plan.local_image], capture=True
    )
    # As in a deployment: no build key setting but the image's, and the server
    # code of the image, not the checkout's that --dev-mode would mount over it.
    step(f"check: starting the server from {plan.local_image}")
    check, warm_ready_seconds, server_logs, _ = start_server(
        args, plan.local_image, ["--no-source-mounts"] * args.dev_mode, SERVER_ENV
    )
    if check["Image"] != image_id:
        raise CliError(
            f"the check start ran another image than the one built as "
            f"{plan.local_image}; nothing was pushed"
        )
    check_log_file = joined_log(server_logs, plan.work / "check_server.log")
    if check_log(argparse.Namespace(server_log=check_log_file)):
        raise CliError(
            "the server compiled kernels when it started from the baked image, "
            "listed above; nothing was pushed"
        )
    step(f"ready: {warm_ready_seconds} s after docker run, with nothing compiled")
    return image_id, warm_ready_seconds


def run_build(args, plan) -> None:
    """The stages of a build after its checks; plan.cache and plan.baked tell what to clean up."""
    info, out_dir = plan.info, plan.out_dir
    cache, kernel_manifest, capture_log, spec = captured_kernels(args, plan)

    # Before the bake, so the image can name the weights it was built with.
    weights_manifest = weights = None
    if plan.weights_repo:
        weights_manifest = out_dir / "tt_weights_manifest.json"
        upload = argparse.Namespace(
            cache_dir=Path(info["host_converted_weights_dir"]),
            original_dir=Path(info["host_original_dir"]),
            variant=info["variant"],
            server_log=capture_log,
            spec_json=spec,
            repo=plan.weights_repo,
            tt_metal_sha=plan.tt_metal_sha,
            server_sha=plan.server_sha,
            # A checkpoint copied from a Hugging Face home has no download records.
            source_revision=plan.seed.commit if plan.seed else args.source_revision,
            replace_shared=args.replace_shared,
            manifest_out=weights_manifest,
        )
        upload_tt_weights(upload, plan.hub)
        weights = read_json(weights_manifest)

    digest = None
    try:
        image_id, warm_ready_seconds = checked_image(
            args, plan, cache, kernel_manifest, weights_manifest
        )
        if args.no_push:
            docker(["tag", image_id, plan.push_as])
        else:
            digest = push_image(image_id, plan.push_as)
    except BaseException:
        if weights:
            step(
                f"weights: already published, {weights['repo']} at tag "
                f"{weights['tag']}; the next build finds them there"
            )
        raise
    kernel = read_kernel_manifest(kernel_manifest, args.base_image)
    counts = ("build_keys", "kernel_hash_dirs", "files", "bytes")
    record = out_dir / "build_record.json"
    write_json(
        record,
        {
            "schema_version": SCHEMA_VERSION,
            "created_utc": utc_now(),
            "model": info["model"],
            "device": info["device"],
            "image": {
                "reference": plan.push_as,
                "digest": digest,
                "pushed": not args.no_push,
            },
            "tt_metal_sha": plan.tt_metal_sha,
            "server_sha": plan.server_sha,
            "tt_weights": weights
            and {key: weights[key] for key in (*PUBLISHED_WEIGHTS_FIELDS, "uploaded")},
            "kernel_cache": {key: kernel[key] for key in counts},
            "warm_ready_seconds": warm_ready_seconds,
            "run_url": args.run_url,
        },
    )
    step(f"build record: {record}")
    published = f"{weights['repo']} at tag {weights['tag']}" if weights else None
    step(f"weights: {published or 'not published'}")
    if args.no_push:
        step(f"image: {plan.push_as}, kept local and not pushed")
    else:
        step(f"image: {tagged_repository(plan.push_as)}@{digest}")


def build_prebuilt(args) -> None:
    """Make the image with baked kernels and, when asked for, publish the weights, on this host.

    The server starts twice: from the base image, to capture what a cold start
    compiles and converts, and from the baked image, to check that it compiles
    nothing. Only an image that passed that check is pushed. Only the Hub
    client of the upload gets the upload token: it leaves the environment first.
    """
    upload_token = os.environ.pop(UPLOAD_TOKEN_ENV, "")
    plan = checked_build(args, upload_token)
    if plan.seed:
        seed_checkpoint(args, plan.seed)
    # In --out-dir, where the caller can find and remove it after a kill.
    plan.work.mkdir(parents=True)
    try:
        run_build(args, plan)
    finally:
        # The file holds the secrets of the server.
        DOTENV.unlink(missing_ok=True)
        if plan.cache:
            # So that the folder can be removed.
            with contextlib.suppress(CliError):
                take_ownership(args.base_image, plan.cache)
        if plan.baked:
            with contextlib.suppress(CliError):
                docker(["image", "rm", plan.local_image], capture=True)
        shutil.rmtree(plan.work, ignore_errors=True)
        if plan.work.exists():
            step(f"left: {plan.work} could not be removed")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Package the compiled kernels and converted weights of a cold "
        "server start, so later starts load them."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def command(group, name: str, handler, summary: str, details: str = ""):
        """A sub-command whose --help shows the summary and the details."""
        description = f"{summary[0].upper()}{summary[1:]}. {details}".strip()
        added = group.add_parser(name, help=summary, description=description)
        added.set_defaults(func=handler)
        return added

    kernel_cache = commands.add_parser(
        "kernel-cache", help="compiled kernels, baked into the image"
    ).add_subparsers(dest="action", required=True)

    manifest = command(
        kernel_cache,
        "manifest",
        kernel_cache_manifest,
        "describe a captured kernel cache",
        "Records its size and the variables that change the compiled kernels, as "
        "the capture run set them. Stops when the log has no compile line although "
        "kernels were captured, and on a symbolic link in the cache.",
    )
    manifest.add_argument(
        "--cache-dir",
        type=path_argument,
        required=True,
        help="host directory the capture run got as run.py --kernel-cache-dir",
    )
    manifest.add_argument(
        "--server-log",
        type=path_argument,
        required=True,
        help="server log of the capture run; its compile lines are counted",
    )
    manifest.add_argument(
        "--base-image", required=True, help="image the capture run started"
    )
    manifest.add_argument(
        "--env-file",
        type=path_argument,
        help="docker --env-file of the capture run, for the variables it set",
    )
    manifest.add_argument(
        "--spec-json",
        type=path_argument,
        help="runtime model spec JSON of the capture run, for its env_vars and "
        "the variables of the model its metadata names",
    )
    manifest.add_argument(
        "--out", type=path_argument, required=True, help="manifest file to write"
    )

    build_image = command(
        kernel_cache,
        "build-image",
        build_kernel_cache_image,
        "add a captured kernel cache to the image it came from",
        "Builds the image locally, without compiler logs and temporary files, and "
        "prints 'image-id: <id>'. It stages a copy of the cache in TMPDIR, which "
        "needs room for it. With --model, --device, --tt-metal-sha and "
        "--server-sha, given together, the image names what it was built for in "
        "labels that image-info reads.",
    )
    build_image.add_argument(
        "--base-image",
        required=True,
        help="image the cache was captured in; the manifest must name it, and it "
        "must not hold a baked kernel cache already",
    )
    build_image.add_argument(
        "--cache-dir",
        type=path_argument,
        required=True,
        help="captured kernel cache; it must be the one the manifest describes",
    )
    build_image.add_argument(
        "--manifest",
        type=path_argument,
        required=True,
        help="output of kernel-cache manifest; it is copied into the image",
    )
    build_image.add_argument("--tag", required=True, help="tag of the image to build")
    build_image.add_argument(
        "--weights-manifest",
        type=path_argument,
        help="output of tt-weights upload for the weights of the capture run; it "
        f"is copied into the image as {WEIGHTS_MANIFEST_CONTAINER_PATH} and its "
        "repo, variant and tag become labels. Needs the four options below",
    )
    build_image.add_argument("--model", help="model name, for the label of the image")
    build_image.add_argument(
        "--device", help="device type the kernels were compiled on, for the label"
    )
    build_image.add_argument(
        "--tt-metal-sha", help="tt-metal commit of the image, for the label"
    )
    build_image.add_argument(
        "--server-sha", help="tt-inference-server commit of the image, for the label"
    )

    check = command(
        kernel_cache,
        "check-log",
        check_log,
        "fail when a server start compiled kernels",
        "Exits 0 when the log has no 'compiled <kernel>/<hash>/ in <N> ms' line, "
        "else 1 with the first 20 kernels. tt-metal writes that line only when "
        "TT_METAL_LOG_KERNEL_COMPILE is not 0 in the start. A missing or empty "
        "log fails.",
    )
    check.add_argument(
        "--server-log",
        type=path_argument,
        required=True,
        help="log of the server start to check",
    )

    tt_weights = commands.add_parser(
        "tt-weights", help="converted weights, in a Hugging Face repo"
    ).add_subparsers(dest="action", required=True)

    upload = command(
        tt_weights,
        "upload",
        upload_tt_weights,
        "publish the converted weights of one model variant",
        f"Sends the cache directories the server log names, the files a start "
        f"still reads from the original checkpoint (the model spec names them "
        f"under metadata.{SPEC_METADATA_KEY}) and the manifest of the variant "
        f"to branch {WEIGHTS_BRANCH}, then tags the commit "
        f"<variant>_src-<source revision>_mesh<RxC>_ttm-<tt-metal commit>. Send "
        f"every kind of request the deployment serves before the upload: a "
        f"component no request loaded is not published. Run one upload to a repo "
        f"at a time. Only content that is not published yet is uploaded: when a "
        f"version of the variant holds the same bytes, whatever its tag, nothing "
        f"is sent and --manifest-out names that version. Tags are not moved; a "
        f"tag name that holds another version gets the first 8 characters of a "
        f"hash over the content and what the manifest lists appended. Needs "
        f"huggingface_hub and the token in HF_TOKEN.",
    )
    upload.add_argument(
        "--cache-dir",
        type=path_argument,
        required=True,
        help="host directory the server used as TT_DIT_CACHE_DIR",
    )
    upload.add_argument(
        "--original-dir",
        type=path_argument,
        required=True,
        help="host directory the server read the original checkpoint from",
    )
    upload.add_argument(
        "--variant",
        type=variant_argument,
        required=True,
        help="lowercase name of the model variant, such as <model>-<task>; it "
        "names the manifest and starts the tag",
    )
    upload.add_argument(
        "--server-log",
        type=path_argument,
        required=True,
        help="log of the server start; the cache directories it names are published",
    )
    upload.add_argument(
        "--spec-json",
        type=path_argument,
        required=True,
        help="runtime model spec JSON of that start; its metadata names the "
        "original files to publish",
    )
    upload.add_argument(
        "--repo",
        required=True,
        help="private Hugging Face repo to publish to, as <org>/<name>; created "
        "private when missing",
    )
    upload.add_argument(
        "--tt-metal-sha",
        required=True,
        help="tt-metal commit the weights were validated with",
    )
    upload.add_argument(
        "--server-sha",
        required=True,
        help="tt-inference-server commit of the run; recorded in the manifest",
    )
    upload.add_argument(
        "--source-revision",
        help="revision of the original checkpoint; needed when the download "
        "records in --original-dir do not name one",
    )
    upload.add_argument(
        "--replace-shared",
        action="store_true",
        help="replace content at paths the manifest of another variant lists; "
        "that manifest leaves the branch until the variant is uploaded again",
    )
    upload.add_argument(
        "--manifest-out",
        type=path_argument,
        required=True,
        help="file to write the published manifest to, with repo, tag, commit "
        "and uploaded (false when the repo held the content)",
    )

    release = command(
        commands,
        "release-file",
        write_release_file,
        "write the file handed to the deployment team",
        "It names the image and the weights that belong together. Its release_hash "
        "changes with the model, the device, the two commits, the image digest, "
        "the kernel cache variables and the weights repo, variant and commit, and "
        "with nothing else.",
    )
    release.add_argument(
        "--base-image",
        help="image the kernel cache was captured in; the kernel manifest must "
        "name it. Leave it out for a manifest that image-info copied out of --image",
    )
    release.add_argument(
        "--image", required=True, help="reference of the image with the kernel cache"
    )
    release.add_argument(
        "--image-digest",
        required=True,
        help="registry digest of that image; deployments pull by it",
    )
    release.add_argument(
        "--kernel-manifest",
        type=path_argument,
        required=True,
        help="output of kernel-cache manifest, or its copy from image-info",
    )
    release.add_argument(
        "--weights-manifest",
        type=path_argument,
        help="output of tt-weights upload, or its copy from image-info; without "
        "it the release file names the image only",
    )
    release.add_argument(
        "--tt-metal-sha", required=True, help="tt-metal commit of the image"
    )
    release.add_argument(
        "--server-sha", required=True, help="tt-inference-server commit of the image"
    )
    release.add_argument("--model", required=True, help="model name")
    release.add_argument(
        "--device", required=True, help="device type the artifacts were made on"
    )
    release.add_argument(
        "--tests-outcome",
        choices=("success", "failure"),
        help="outcome of the tests of the CI run; written as tests_outcome",
    )
    release.add_argument(
        "--warm-ready-seconds",
        type=float,
        help="seconds the image took from start to ready in its validation start",
    )
    release.add_argument("--run-url", help="URL of the CI run that made the artifacts")
    release.add_argument(
        "--out", type=path_argument, required=True, help="release file to write"
    )

    info = command(
        commands,
        "model-info",
        write_model_info,
        "write what CI takes from the spec of a catalog model",
        f"Resolves the model on the device as run.py does, to its default "
        f"implementation, and writes a JSON file with model, device, variant "
        f"(the model name without its org, in lowercase), weights_repo_name "
        f"(the name of the spec's hf_weights_repo and {WEIGHTS_REPO_SUFFIX}), "
        f"converted_weights_dir (the spec's TT_DIT_CACHE_DIR) and original_dir "
        f"(where host setup puts the original checkpoint with --host-volume); "
        f"the last two are container paths. Exits 1 with one line when the "
        f"model is not in the catalog on that device or its spec has no "
        f"metadata.{SPEC_METADATA_KEY}. Needs PyYAML, as run.py does.",
    )
    info.add_argument(
        "--model", required=True, help="model, as run.py --model takes it"
    )
    info.add_argument(
        "--device", required=True, help="device type, as run.py --device takes it"
    )
    info.add_argument(
        "--dev-mode",
        action="store_true",
        help="read the dev catalog (workflows/model_specs/dev/), as run.py "
        "--dev-mode does",
    )
    info.add_argument(
        "--out", type=path_argument, required=True, help="JSON file to write"
    )
    info.add_argument(
        "--host-volume",
        type=path_argument,
        help="host folder run.py gets as --host-volume; the JSON then also holds "
        "host_converted_weights_dir and host_original_dir, the folders in it "
        "that the server sees as converted_weights_dir and original_dir",
    )
    info.add_argument(
        "--override-docker-image",
        help="image run.py gets as --override-docker-image; the version in its "
        "tag is in the name of the model's folder on the host volume",
    )
    info.add_argument(
        "--host-hf-cache",
        type=path_argument,
        help="Hugging Face home of the host, the folder that holds hub/, as "
        "run.py --host-hf-cache takes it. The JSON then also holds hf_cache: "
        "for the repo of the checkpoint and of each extra file, whether the "
        "cache holds what host setup would download for the model (complete), "
        f"what it lacks (missing) and the commit of refs/{HF_CACHE_BRANCH}, "
        "and min_disk_gb, the free disk space in GiB the spec asks for before "
        "a download, or null. The cache is only read",
    )

    image_info = command(
        commands,
        "image-info",
        write_image_info,
        "write what an image with a baked kernel cache was built for",
        f"Reads the labels kernel-cache build-image set on a local image and "
        f"writes a JSON file with image, model, device, tt_metal_sha, server_sha, "
        f"tt_weights (repo, variant, tag and commit, or null; the commit is null "
        f"without --extract-dir), kernel_cache_path, and "
        f"kernel_manifest and weights_manifest (the files --extract-dir copied, "
        f"else null). Exits 1 with one line when the {KERNEL_CACHE_ENV} of the "
        f"image is not {KERNEL_CACHE_CONTAINER_DIR}, when a label is missing, and "
        f"when the labels and the weights manifest name other weights.",
    )
    image_info.add_argument(
        "--image", required=True, help="reference of an image docker holds locally"
    )
    image_info.add_argument(
        "--out", type=path_argument, required=True, help="JSON file to write"
    )
    image_info.add_argument(
        "--extract-dir",
        type=path_argument,
        help="folder to copy the kernel manifest and, when the image names "
        "weights, the weights manifest to, for release-file. They are copied from "
        "a container that is created and removed, never started",
    )

    build = command(
        commands,
        "build",
        build_prebuilt,
        "make the image with baked kernels, and the weights, in one run",
        f"On a host with the device it starts the server from the base image to "
        f"capture the kernels and the weights of that one start, publishes the "
        f"weights, bakes and labels the image, starts the server from the baked "
        f"image to check that it compiles nothing and only then pushes it, with "
        f"build_record.json and the two manifests in --out-dir. The environment "
        f"gives {' and '.join(SERVER_SECRETS)} for the server and "
        f"{UPLOAD_TOKEN_ENV} for the upload, which run.py and the server never get.",
    )
    build.add_argument(
        "--model", required=True, help="model, as run.py --model takes it"
    )
    build.add_argument(
        "--device", required=True, help="device type, as run.py --device takes it"
    )
    build.add_argument(
        "--dev-mode",
        action="store_true",
        help="start the server with run.py --dev-mode: the dev catalog and, for "
        "the capture start, the server code of the checkout; the check start "
        "runs the server code of the image (run.py --no-source-mounts)",
    )
    build.add_argument(
        "--ci-mode", action="store_true", help="start the server with run.py --ci-mode"
    )
    build.add_argument(
        "--base-image",
        required=True,
        help="server image to capture in and bake into, with a tag; pulled when "
        "docker does not hold it",
    )
    build.add_argument(
        "--server-sha",
        required=True,
        help="tt-inference-server commit the base image was built from, 7 to 40 "
        "characters; the checkout has to be at it",
    )
    build.add_argument(
        "--host-volume",
        type=path_argument,
        required=True,
        help="host folder run.py gets as --host-volume; the original checkpoint "
        "and the converted weights go there",
    )
    build.add_argument(
        "--host-hf-cache",
        type=path_argument,
        help="Hugging Face home of the host, the folder that holds hub/, to "
        "take the original checkpoint from instead of a download. Its files "
        "are copied into --host-volume before the first start, the cache is "
        f"only read and the commit of refs/{HF_CACHE_BRANCH} is recorded as "
        "the source revision. Refused before any start when the cache lacks a "
        "file (model-info --host-hf-cache tells), the checkpoint folder of "
        "--host-volume already holds files or the disk of --host-volume has "
        "less free space than min_disk_gb of the spec, as host setup asks "
        "before a download",
    )
    build.add_argument(
        "--tt-weights-repo",
        required=True,
        help="private Hugging Face repo to publish the converted weights to, as "
        "ORG/NAME; auto for the repo model-info names in --tt-weights-org; none "
        "to bake the image only",
    )
    build.add_argument("--tt-weights-org", help="org of the repo of auto")
    build.add_argument(
        "--source-revision",
        help="revision of the original checkpoint, for the upload; needed when "
        "the download records of the checkpoint do not name one",
    )
    build.add_argument(
        "--replace-shared",
        action="store_true",
        help="let the upload replace content at paths the manifest of another "
        "variant lists, as tt-weights upload --replace-shared does",
    )
    build.add_argument(
        "--out-dir",
        type=path_argument,
        required=True,
        help="folder for build_record.json and the two manifests; build works "
        "in its work/ folder and removes that at the end",
    )
    build.add_argument(
        "--push-as",
        help="reference to push the baked image as; without it the reference of "
        "the base image, which the baked image then replaces in the registry",
    )
    build.add_argument(
        "--no-push",
        action="store_true",
        help="stop after the check start: the checked image gets the --push-as "
        "reference locally and is not pushed; needs --push-as and "
        "--tt-weights-repo none",
    )
    build.add_argument("--device-id", help="device id, as run.py --device-id takes it")
    build.add_argument(
        "--run-url", help="URL of the CI run; written to the build record"
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args) or 0
    except CliError as error:
        print(f"error: {error}", file=sys.stderr)
    except OSError as error:
        command = " ".join(filter(None, (args.command, getattr(args, "action", None))))
        print(f"error: {command}: {type(error).__name__}: {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
