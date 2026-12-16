# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

import fcntl
import fnmatch
import hashlib
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import prebuilt_artifacts, tt_weights_download
from scripts.prebuilt_artifacts import BUILD_KEY_ENV_VARS, KERNEL_CACHE_DOCKERFILE, main
from workflows.kernel_cache import (
    KERNEL_CACHE_CONTAINER_DIR,
    KERNEL_CACHE_MANIFEST_CONTAINER_PATH,
    WEIGHTS_MANIFEST_CONTAINER_PATH,
)
from workflows.model_spec import (
    MODEL_SPEC_CATALOG_FILES,
    get_model_spec_map,
    get_runtime_model_spec,
    load_templates_from_yaml,
)
from workflows.setup_host import HostSetupManager
from workflows.utils import get_repo_root_path

MODEL_SPECS_DIR = get_repo_root_path() / "workflows" / "model_specs"
TOOL = Path(prebuilt_artifacts.__file__)
DOWNLOAD_SCRIPT = Path(tt_weights_download.__file__)
DOWNLOAD_SCRIPT_IN_IMAGE = "/home/container_app_user/tt_weights_download.py"
BASE_IMAGE = "registry.example/media-server:1.0-aaa-bbb-1"
WEIGHTS_REPO = "example-org/model-tt-weights"


def write_files(root, files):
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return root


def tree(root):
    files = (path for path in root.rglob("*") if path.is_file())
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in files}


def matches(path, patterns):
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns or ())


class FakeDocker:
    """Stands in for subprocess.run: answers image inspect and keeps the build context.

    A build makes the one image the later commands see: its labels, the files
    its Dockerfile copies and its ENV lines. The docker command named in
    `failing` exits 1.
    """

    def __init__(self):
        self.image_env, self.commands, self.build_context = [], [], None
        self.image_labels, self.image_files = {}, {}
        self.failing = None

    def __call__(self, command, capture_output=False, text=False, env=None):
        self.commands.append(command)
        if command[1] == self.failing:
            return SimpleNamespace(returncode=1, stdout="", stderr="daemon said no\n")
        stdout = "sha256:1111\n"
        if "{{json .Config.Env}}" in command:
            stdout = json.dumps(self.image_env)
        elif "{{json .Config.Labels}}" in command:
            stdout = json.dumps(self.image_labels or None)
        elif command[1] == "build":
            self.build_context = tree(Path(command[-1]))
            self._build(command)
        elif command[1] == "create":
            stdout = "c0ffee\n"
        elif command[1] == "cp":
            source = command[2].partition(":")[2]
            if source not in self.image_files:
                return SimpleNamespace(returncode=1, stdout="", stderr="no such file\n")
            Path(command[3]).write_bytes(self.image_files[source])
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    def _build(self, command):
        labels = [
            value for flag, value in zip(command, command[1:]) if flag == "--label"
        ]
        self.image_labels = dict(label.split("=", 1) for label in labels)
        for line in self.build_context["Dockerfile"].decode().splitlines():
            words = shlex.split(line, comments=True)
            if words[:1] == ["COPY"] and words[-2] in self.build_context:
                self.image_files[words[-1]] = self.build_context[words[-2]]
            elif words[:1] == ["ENV"]:
                self.image_env.append(words[1])


class FakeHub:
    """One in-memory Hugging Face repo behind the HfApi methods the CLI calls."""

    def __init__(self):
        self.private, self.tags, self.commits, self.sent = None, {}, [{}], []
        self.head, self.fetched = "0", []

    def _commit(self, files):
        self.commits.append(files)
        self.head = str(len(self.commits) - 1)
        return SimpleNamespace(oid=self.head)

    def files(self, revision=None):
        commit = self.tags.get(revision, revision)
        return self.commits[int(commit) if str(commit).isdigit() else -1]

    def whoami(self):
        return {"name": "example-user"}

    def create_repo(self, repo_id, private, exist_ok):
        self.private = private if self.private is None else self.private

    def model_info(self, repo_id, revision=None):
        commit = self.tags.get(revision, self.head)
        return SimpleNamespace(sha=commit, private=self.private)

    def list_repo_refs(self, repo_id):
        tags = [SimpleNamespace(name=n, target_commit=c) for n, c in self.tags.items()]
        return SimpleNamespace(tags=tags)

    def create_branch(self, repo_id, branch, exist_ok):
        assert exist_ok

    def create_tag(self, repo_id, tag, revision):
        self.tags[tag] = revision

    def file_exists(self, repo_id, filename, revision):
        return filename in self.files(revision)

    def delete_file(self, path_in_repo, repo_id, revision, commit_message):
        files = self.files().items()
        return self._commit(
            {path: data for path, data in files if path != path_in_repo}
        )

    def upload_file(
        self, path_or_fileobj, path_in_repo, repo_id, revision, commit_message=None
    ):
        """The content as bytes, or the path of the file that holds it."""
        if isinstance(path_or_fileobj, str):
            path_or_fileobj = Path(path_or_fileobj).read_bytes()
            self.sent.append(path_in_repo)
        return self._commit({**self.files(), path_in_repo: path_or_fileobj})

    def upload_folder(
        self,
        repo_id,
        folder_path,
        path_in_repo,
        revision,
        commit_message,
        allow_patterns,
        ignore_patterns=None,
        delete_patterns=None,
    ):
        folder = Path(folder_path)
        paths = (path.relative_to(folder).as_posix() for path in folder.rglob("*"))
        added = {
            f"{path_in_repo}/{path}": (folder / path).read_bytes()
            for path in sorted(paths)
            if (folder / path).is_file()
            and matches(path, allow_patterns)
            and not matches(path, ignore_patterns)
        }
        deleted = [f"{path_in_repo}/{pattern}" for pattern in delete_patterns or ()]
        files = self.files().items()
        kept = {path: data for path, data in files if not matches(path, deleted)}
        self.sent += added
        return self._commit({**kept, **added})

    def list_repo_tree(self, repo_id, recursive, revision):
        entries = [SimpleNamespace(path="tt_dit_cache")]
        for path, data in self.files(revision).items():
            large = path.endswith((".tensorbin", ".safetensors"))
            lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())
            blob_id = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            entry = SimpleNamespace(path=path, size=len(data), blob_id=blob_id)
            entry.lfs = lfs if large else None
            entries.append(entry)
        return entries

    def hf_hub_download(self, repo_id, filename, revision, local_dir):
        content = self.files(revision)[filename]
        return str(write_files(Path(local_dir), {filename: content}) / filename)

    def snapshot_download(self, repo_id, revision, allow_patterns, local_dir):
        files = self.files(revision).items()
        wanted = {path: data for path, data in files if matches(path, allow_patterns)}
        self.fetched += wanted
        write_files(Path(local_dir), wanted)


IMAGE_FILES = {
    "tt-metal-cache4242/kernels/reader/111/brisc/brisc.elf": b"elf-1",
    "tt-metal-cache4242/kernels/writer/222/ncrisc/ncrisc.o": b"object",
    "tt-metal-cache/pch/00ff/umbrella.hpp.gch": b"pch",
}
NOT_IMAGE_FILES = {
    "tt-metal-cache4242/kernels/reader/111/brisc/brisc.elf.log": b"log",
    "tt-metal-cache4242/kernels/writer/222/ncrisc/ncrisc.9001_77.o": b"temp",
}
# Variables that the spec of a made-up model names as changing its kernels.
MODEL_VARIABLES = ("EXAMPLE_MODEL_TOPOLOGY", "EXAMPLE_MODEL_OUTPUT")
RECORDED_VARIABLES = (*BUILD_KEY_ENV_VARS, *MODEL_VARIABLES)
SET_VARIABLES = {
    "TT_METAL_INSPECTOR": "0",
    "TT_MM_THROTTLE_PERF": "5",
    "EXAMPLE_MODEL_TOPOLOGY": "linear",
    "EXAMPLE_MODEL_OUTPUT": "yuv420",
}
KERNEL_MANIFEST = {
    "schema_version": 1,
    "base_image": BASE_IMAGE,
    "kernel_cache_path": KERNEL_CACHE_CONTAINER_DIR,
    "build_keys": ["tt-metal-cache4242"],
    "kernel_hash_dirs": 2,
    "files": 3,
    "bytes": 14,
    "compiled_kernels_in_log": 2,
    "build_key_env": {**dict.fromkeys(RECORDED_VARIABLES), **SET_VARIABLES},
}


@pytest.fixture
def docker(monkeypatch):
    fake = FakeDocker()
    monkeypatch.setattr(prebuilt_artifacts.subprocess, "run", fake)
    return fake


@pytest.fixture
def kernel_cache(tmp_path):
    return write_files(tmp_path / "cache", {**IMAGE_FILES, **NOT_IMAGE_FILES})


def compile_lines(kernels):
    """What tt-metal logs for each of these kernels when it compiles them."""
    return [f"info | compiled k_{i}/{i}/ in 9 ms" for i in kernels]


def write_server_log(path, compiled):
    lines = compile_lines(range(compiled))
    path.write_text("\n".join(["info | opening mesh", *lines, "info | ready"]))
    return path


def manifest_argv(kernel_cache, tmp_path, compiled):
    """kernel-cache manifest arguments for a capture log with that many compile lines, and the output file."""
    out = tmp_path / "out" / "kernel_cache_manifest.json"
    argv = ["kernel-cache", "manifest", "--cache-dir", str(kernel_cache)]
    argv += ["--server-log", str(write_server_log(tmp_path / "server.log", compiled))]
    return argv + ["--base-image", BASE_IMAGE, "--out", str(out)], out


def test_kernel_cache_manifest_content_and_env_order(
    docker, kernel_cache, tmp_path, capsys
):
    docker.image_env = ["TT_MM_THROTTLE_PERF=4", "TT_METAL_INSPECTOR=1"]
    env = tmp_path / ".env"
    env.write_text(
        "HF_TOKEN=hf_secret\nTT_MM_THROTTLE_PERF=5\nEXAMPLE_MODEL_TOPOLOGY=ring"
    )
    env_vars = {"EXAMPLE_MODEL_TOPOLOGY": "linear", "EXAMPLE_MODEL_OUTPUT": "yuv420"}
    env_vars.update({"TT_METAL_INSPECTOR": 0, "TT_METAL_WATCHER": ""})
    metadata = {"prebuilt_artifacts": {"kernel_build_env": list(MODEL_VARIABLES)}}
    spec_json = tmp_path / "runtime_model_spec.json"
    spec_json.write_text(json.dumps({"env_vars": env_vars, "metadata": metadata}))
    argv, out = manifest_argv(kernel_cache, tmp_path, compiled=2)

    assert main(argv + ["--env-file", str(env), "--spec-json", str(spec_json)]) == 0

    manifest = json.loads(out.read_text())
    assert manifest.pop("created_utc").endswith("Z")
    assert manifest == KERNEL_MANIFEST
    assert list(manifest["build_key_env"]) == list(RECORDED_VARIABLES)
    assert "hf_secret" not in "".join(capsys.readouterr()) + out.read_text()


def test_kernel_cache_manifest_records_only_the_model_variables_the_spec_names(
    docker, kernel_cache, tmp_path, capsys
):
    env_vars = {"EXAMPLE_MODEL_TOPOLOGY": "linear", "TT_MM_THROTTLE_PERF": "5"}
    spec_json = tmp_path / "runtime_model_spec.json"
    spec_json.write_text(json.dumps({"env_vars": env_vars}))
    argv, out = manifest_argv(kernel_cache, tmp_path, compiled=2)

    assert main(argv + ["--spec-json", str(spec_json)]) == 0

    recorded = {**dict.fromkeys(BUILD_KEY_ENV_VARS), "TT_MM_THROTTLE_PERF": "5"}
    assert json.loads(out.read_text())["build_key_env"] == recorded
    note = "no metadata.prebuilt_artifacts.kernel_build_env in"
    assert note in capsys.readouterr().out


@pytest.mark.parametrize(
    "described, named",
    [
        ({"kernel_build_env": ["NOT A NAME"]}, "kernel_build_env"),
        ({"kernel_build_env": "EXAMPLE_MODEL_TOPOLOGY"}, "kernel_build_env"),
        ({"original_file": ["model_index.json"]}, "original_file"),
        ({"original_files": ["../model_index.json"]}, "original_files"),
        ({"original_shards": [{"index": "index.json"}]}, "original_shards"),
    ],
)
def test_kernel_cache_manifest_refuses_spec_metadata_it_cannot_read(
    docker, kernel_cache, tmp_path, capsys, described, named
):
    spec = {"env_vars": {}, "metadata": {"prebuilt_artifacts": described}}
    spec_json = tmp_path / "runtime_model_spec.json"
    spec_json.write_text(json.dumps(spec))
    argv, out = manifest_argv(kernel_cache, tmp_path, compiled=2)

    assert main(argv + ["--spec-json", str(spec_json)]) == 1

    error = capsys.readouterr().err
    assert error.endswith(f"this tool does not read as they are: {named}\n")
    assert not out.exists()


def test_kernel_cache_manifest_refuses_a_log_without_compile_lines(
    docker, kernel_cache, tmp_path, capsys
):
    argv, out = manifest_argv(kernel_cache, tmp_path, compiled=0)

    assert main(argv) == 1

    error = capsys.readouterr().err
    assert "has no compile line although the cache holds 2 kernel hash folders" in error
    assert "TT_METAL_LOG_KERNEL_COMPILE=0" in error
    assert not out.exists()


def build_image_argv(kernel_cache, tmp_path, manifest=KERNEL_MANIFEST, tag=BASE_IMAGE):
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(manifest))
    argv = ["kernel-cache", "build-image", "--base-image", BASE_IMAGE]
    argv += ["--cache-dir", str(kernel_cache), "--manifest", str(manifest_file)]
    return argv + ["--tag", tag]


def test_build_image_stages_cache_files_and_bakes_set_variables(
    docker, kernel_cache, tmp_path, capsys
):
    assert main(build_image_argv(kernel_cache, tmp_path)) == 0

    output = capsys.readouterr().out
    assert "image-id: sha256:1111\n" in output and "label" not in output
    assert [command[1] for command in docker.commands] == ["image", "build", "image"]
    assert "--label" not in docker.commands[1] and docker.image_labels == {}
    staged = dict(docker.build_context)
    dockerfile = staged.pop("Dockerfile").decode()
    assert json.loads(staged.pop("kernel_cache_manifest.json")) == KERNEL_MANIFEST
    assert staged.pop("tt_weights_download.py") == DOWNLOAD_SCRIPT.read_bytes()
    assert staged == {
        f"kernel_cache/{path}": data for path, data in IMAGE_FILES.items()
    }
    assert dockerfile.startswith(KERNEL_CACHE_DOCKERFILE.read_text())
    owned = "--chown=container_app_user:container_app_user --chmod=755"
    manifest_in_image = KERNEL_CACHE_MANIFEST_CONTAINER_PATH
    copy_lines = [line for line in dockerfile.splitlines() if line.startswith("COPY ")]
    assert copy_lines == [
        f"COPY {owned} kernel_cache/ {KERNEL_CACHE_CONTAINER_DIR}/",
        f"COPY --chmod=644 kernel_cache_manifest.json {manifest_in_image}",
        f"COPY --chmod=755 tt_weights_download.py {DOWNLOAD_SCRIPT_IN_IMAGE}",
    ]
    baked = [f'ENV {name}="{value}"' for name, value in SET_VARIABLES.items()]
    env_lines = [line for line in dockerfile.splitlines() if line.startswith("ENV ")]
    assert env_lines == [f"ENV TT_METAL_CACHE={KERNEL_CACHE_CONTAINER_DIR}", *baked]


def test_build_image_bakes_the_variables_a_manifest_records_in_its_order(
    docker, kernel_cache, tmp_path
):
    """The manifest alone says which variables an image gets, whatever recorded them."""
    recorded = {
        "TT_METAL_INSPECTOR": "0",
        "EXAMPLE_MODEL_TOPOLOGY": "linear",
        "ANOTHER_MODEL_OPTION": 'a "quoted" $value',
        "TT_METAL_WATCHER": None,
    }
    manifest = {**KERNEL_MANIFEST, "build_key_env": recorded}

    assert main(build_image_argv(kernel_cache, tmp_path, manifest)) == 0

    dockerfile = docker.build_context["Dockerfile"].decode()
    env_lines = [line for line in dockerfile.splitlines() if line.startswith("ENV ")]
    assert env_lines[1:] == [
        'ENV TT_METAL_INSPECTOR="0"',
        'ENV EXAMPLE_MODEL_TOPOLOGY="linear"',
        'ENV ANOTHER_MODEL_OPTION="a \\"quoted\\" \\$value"',
    ]


@pytest.mark.parametrize("tag", [BASE_IMAGE, "local/media-server:with-kernels"])
def test_build_image_builds_from_the_base_image_under_the_given_tag(
    docker, kernel_cache, tmp_path, tag
):
    assert main(build_image_argv(kernel_cache, tmp_path, tag=tag)) == 0

    _, build, inspect = docker.commands
    assert build[2:6] == ["--build-arg", f"BASE_IMAGE={BASE_IMAGE}", "--tag", tag]
    assert inspect[-1] == tag


@pytest.mark.parametrize(
    "failing, error",
    [
        ("build", "docker build failed"),
        ("image", "docker image inspect failed: daemon said no"),
    ],
)
def test_build_image_fails_when_a_docker_command_fails(
    docker, kernel_cache, tmp_path, capsys, failing, error
):
    docker.failing = failing

    assert main(build_image_argv(kernel_cache, tmp_path)) == 1

    output = capsys.readouterr()
    assert output.err == f"error: {error}\n"
    assert "image-id" not in output.out


def run_lone_script(folder, cache, original, python_options=()):
    """Run a copy of the download script with no repo around it and no token."""
    copy = shutil.copyfile(DOWNLOAD_SCRIPT, folder / DOWNLOAD_SCRIPT.name)
    command = [sys.executable, "-I", *python_options, str(copy)]
    command += ["--repo", WEIGHTS_REPO, "--revision", "main", "--variant", VARIANT]
    command += ["--dest-cache", str(cache), "--dest-original", str(original)]
    no_token = {name: value for name, value in os.environ.items() if name != "HF_TOKEN"}
    return subprocess.run(
        command, cwd=folder, env=no_token, capture_output=True, text=True
    )


def test_the_download_script_runs_without_the_repo(tmp_path):
    result = run_lone_script(tmp_path, "cache", "weights")

    assert (result.returncode, result.stderr) == (1, "error: HF_TOKEN is not set\n")
    assert os.listdir(tmp_path) == [DOWNLOAD_SCRIPT.name]


def test_build_image_refuses_a_tree_that_differs(
    docker, kernel_cache, tmp_path, capsys
):
    (kernel_cache / "tt-metal-cache4242/kernels/reader/111/added.o").write_bytes(b"x")

    assert main(build_image_argv(kernel_cache, tmp_path)) == 1

    error = capsys.readouterr().err
    assert "holds 4 files, 15 bytes; the manifest says 3 files, 14 bytes" in error
    assert docker.commands == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root can list any folder")
def test_build_image_refuses_a_cache_folder_it_cannot_list(
    docker, kernel_cache, tmp_path, capsys
):
    locked = kernel_cache / "tt-metal-cache4242/kernels/writer"
    locked.chmod(0)
    try:
        assert main(build_image_argv(kernel_cache, tmp_path)) == 1
    finally:
        locked.chmod(0o755)

    assert f"cannot read {locked}: Permission denied" in capsys.readouterr().err
    assert docker.commands == []


@pytest.mark.parametrize(
    "manifest, error",
    [
        ({}, "is not a manifest this command reads: no base_image"),
        ({**KERNEL_MANIFEST, "schema_version": 2}, "has schema_version 2"),
        ({**KERNEL_MANIFEST, "base_image": "other"}, "was made for base image other"),
        (
            {**KERNEL_MANIFEST, "build_key_env": {"A=B\nRUN x": "1"}},
            "does not map variable names to a value or null",
        ),
        (
            {**KERNEL_MANIFEST, "build_key_env": {"TT_METAL_WATCHER": 10}},
            "does not map variable names to a value or null",
        ),
    ],
)
def test_build_image_refuses_another_manifest(
    docker, kernel_cache, tmp_path, capsys, manifest, error
):
    assert main(build_image_argv(kernel_cache, tmp_path, manifest)) == 1

    assert error in capsys.readouterr().err
    assert docker.commands == []


def test_build_image_refuses_a_base_image_that_holds_a_baked_kernel_cache(
    docker, kernel_cache, tmp_path, capsys
):
    """Its labels and manifests would pass for those of the second bake."""
    docker.image_env = ["PATH=/usr/bin", f"TT_METAL_CACHE={KERNEL_CACHE_CONTAINER_DIR}"]

    assert main(build_image_argv(kernel_cache, tmp_path)) == 1

    error = f"error: {BASE_IMAGE} already holds a baked kernel cache"
    assert capsys.readouterr().err.startswith(error)
    assert [command[1] for command in docker.commands] == ["image"]


@pytest.mark.parametrize("compiled, exit_code", [(0, 0), (25, 1)])
def test_check_log_fails_on_compiled_kernels(tmp_path, capsys, compiled, exit_code):
    argv = ["kernel-cache", "check-log", "--server-log"]
    argv.append(str(write_server_log(tmp_path / "server.log", compiled)))

    assert main(argv) == exit_code

    output = capsys.readouterr().out.splitlines()
    assert output[0].startswith(f"compiled kernels: {compiled}")
    assert output[1:] == [f"k_{i}/{i}" for i in range(min(compiled, 20))]


# Two variants of a made-up model. They share the text encoder and differ in the
# transformer folder and in the adapter, a file from another repo.
VARIANT, SIBLING = "example-model-one", "example-model-two"
TRANSFORMER = {VARIANT: "transformer", SIBLING: "transformer_two"}
CONTAINER_CACHE = "/home/container_app_user/cache_root/tt_dit_cache"
SOURCE_COMMIT = "c0ffee12" + "0" * 32
SHARED = "model/text_encoder/mesh4x8_bf16"
OWN = {
    VARIANT: "model/transformer_lora-a/TP4_mesh4x8_bf16",
    SIBLING: "model/transformer_two_lora-b/TP4_mesh4x8_bf16",
}
NOT_LOADED = "model/vae_previous/mesh1x8_fp32"
EXTRA_FILE_OUTSIDE = {
    "repo": "example-org/adapters",
    "local_subdir": "..",
    "filename": "x",
}
CACHE_FILES = {
    f"{OWN[VARIANT]}/blocks.0.weight.tensorbin": b"abc",
    f"{OWN[VARIANT]}/blocks.0.bias.tensorbin": b"defgh",
    f"{OWN[SIBLING]}/blocks.0.weight.tensorbin": b"ref",
    f"{SHARED}/embed.weight.tensorbin": b"ijklmno",
    f"{NOT_LOADED}/conv.weight.tensorbin": b"stale",
}
SHARDS = {
    "model.language_model.layers.0.weight": "model-00001-of-00002.safetensors",
    "model.visual.blocks.0.weight": "model-00002-of-00002.safetensors",
}
INDEX = json.dumps({"weight_map": SHARDS}).encode()
LOG = f"../{VARIANT}/server.log"
OTHER_LAYOUT = {"manifests/old.json": b'{"variant": "old"}'}
NOT_READ_BY_A_CACHED_START = {
    "transformer/diffusion_pytorch_model.safetensors": b"big",
    "text_encoder/model-00001-of-00002.safetensors": b"big",
    "text_encoder/merges.txt": b"big",
    "adapters/another-adapter.safetensors": b"big",
}


def model_spec(variant, **metadata):
    """Runtime model spec JSON of a variant; metadata replaces keys of its metadata."""
    described = {
        "kernel_build_env": list(MODEL_VARIABLES),
        "original_files": [
            "model_index.json",
            f"{TRANSFORMER[variant]}/config.json",
            "vae/config.json",
            "vae/*",
            "audio_vae/*",
            "text_encoder/*.json",
            "tokenizer/**/*",
        ],
        "original_shards": [
            {
                "index": "text_encoder/model.safetensors.index.json",
                "tensor_prefix": "model.visual.",
            }
        ],
        "original_folders": [TRANSFORMER[variant], "text_encoder", "vae", "audio_vae"],
    }
    adapter = {"repo": "example-org/adapters", "local_subdir": "adapters"}
    adapter["filename"] = f"{variant}.safetensors"
    spec = {
        "hf_weights_repo": "example-org/original-model",
        "env_vars": {"TT_DIT_CACHE_DIR": CONTAINER_CACHE},
        "metadata": {"hf_extra_files": [adapter], "prebuilt_artifacts": described},
    }
    spec["metadata"].update(metadata)
    return json.dumps({"runtime_model_spec": spec}).encode()


def original_subset(variant):
    return {
        "model_index.json": b"{}",
        "tokenizer/tokenizer.json": b"{}",
        f"{TRANSFORMER[variant]}/config.json": b"{}",
        "text_encoder/config.json": b"{}",
        "text_encoder/preprocessor_config.json": b"{}",
        "text_encoder/model.safetensors.index.json": INDEX,
        "text_encoder/model-00002-of-00002.safetensors": b"vision",
        "vae/config.json": b"{}",
        "vae/diffusion_pytorch_model.safetensors": b"vae",
        "audio_vae/config.json": b"{}",
        "audio_vae/diffusion_pytorch_model.safetensors": b"audio",
        f"adapters/{variant}.safetensors": variant.encode(),
    }


def published(variant, original="original_subset"):
    """Repo paths of a variant: the cache directories its start used and its original subset."""
    subset = original_subset(variant).items()
    files = {f"{original}/{path}": data for path, data in subset}
    for path, data in CACHE_FILES.items():
        if path.startswith((OWN[variant], SHARED)):
            files[f"tt_dit_cache/{path}"] = data
    return files


@pytest.fixture
def cache_dir(tmp_path):
    markers = {f"{Path(path).parent}/cache_dict.json": b"" for path in CACHE_FILES}
    return write_files(tmp_path / "volume" / "tt_dit_cache", {**CACHE_FILES, **markers})


def write_checkpoint(folder, variant):
    """The original checkpoint of a variant as host setup downloads it, with its records."""
    files = {**original_subset(variant), **NOT_READ_BY_A_CACHED_START}
    for path in original_subset(variant):
        if not path.startswith("adapters/"):
            metadata = f".cache/huggingface/download/{path}.metadata"
            files[metadata] = f"{SOURCE_COMMIT}\netag\n0.0\n".encode()
    return write_files(folder, files)


def upload_argv(cache_dir, variant=VARIANT, tt_metal_sha="a" * 40, server_sha="b" * 40):
    """Upload after a start of the variant: shared directory loaded, its own one written."""
    work = cache_dir.parent / variant
    write_checkpoint(work / "weights", variant)
    (work / "server.log").write_text(
        f"INFO | loading 1 cached weight tensors from '{CONTAINER_CACHE}/{SHARED}'...\n"
        "INFO | Cache does not exist. Loading PyTorch state dict.\n"
        f"INFO | Writing cache to '{CONTAINER_CACHE}/{OWN[variant]}'.\n"
    )
    (work / "spec.json").write_bytes(model_spec(variant))
    argv = ["tt-weights", "upload", "--cache-dir", str(cache_dir), "--variant", variant]
    argv += ["--original-dir", str(work / "weights"), "--repo", WEIGHTS_REPO]
    argv += ["--server-log", str(work / "server.log")]
    argv += ["--spec-json", str(work / "spec.json"), "--tt-metal-sha", tt_metal_sha]
    return argv + ["--server-sha", server_sha, "--manifest-out", str(work / "out.json")]


@pytest.fixture
def empty_hub(monkeypatch):
    hub = FakeHub()
    for script in (prebuilt_artifacts, tt_weights_download):
        monkeypatch.setattr(script, "hugging_face_api", lambda token=None: hub)
    return hub


@pytest.fixture
def hub(empty_hub, cache_dir):
    assert main(upload_argv(cache_dir)) == 0
    return empty_hub


@pytest.mark.parametrize(
    "option, downloaded_with_hf, source",
    [([], True, SOURCE_COMMIT), (["--source-revision", "f" * 9], False, "f" * 9)],
)
def test_upload_publishes_what_the_log_names_and_tags_it_by_its_source(
    empty_hub, cache_dir, capsys, option, downloaded_with_hf, source
):
    hub = empty_hub
    argv = upload_argv(cache_dir) + option
    weights = cache_dir.parent / VARIANT / "weights"
    if not downloaded_with_hf:
        (weights / ".cache").rename(weights.parent / "moved")

    assert main(argv) == 0

    assert hub.private is True
    remote = dict(hub.files())
    manifest = json.loads(remote.pop(f"manifests/{VARIANT}.json"))
    assert remote == published(VARIANT)
    left_out = f"the log does not name: {OWN[SIBLING]}, {NOT_LOADED}\n"
    assert left_out in capsys.readouterr().out
    tag = f"{VARIANT}_src-{source[:8]}_mesh4x8_ttm-aaaaaaaa"
    assert hub.tags == {tag: hub.head}
    out = json.loads((weights.parent / "out.json").read_text())
    version = {"repo": WEIGHTS_REPO, "tag": tag, "commit": hub.head, "uploaded": True}
    assert out == {**manifest, **version}
    assert manifest.pop("created_utc").endswith("Z")
    sha256 = {path: hashlib.sha256(data).hexdigest() for path, data in remote.items()}
    assert manifest == {
        "schema_version": 1,
        "variant": VARIANT,
        "source": {"repo": "example-org/original-model", "revision": source},
        "mesh_shape": "4x8",
        "tt_metal_sha": "a" * 40,
        "server_sha": "b" * 40,
        "cache_directories": [
            {"path": SHARED, "files": 1, "bytes": 7},
            {"path": OWN[VARIANT], "files": 2, "bytes": 8},
        ],
        "original_files": [
            {"path": p, "bytes": len(d), "sha256": sha256[f"original_subset/{p}"]}
            for p, d in sorted(original_subset(VARIANT).items())
        ],
        "original_folders": ["transformer", "text_encoder", "vae", "audio_vae"],
    }


@pytest.mark.parametrize(
    "record, found",
    [
        (b"", f"1 of 11 files have no record, revisions found: {SOURCE_COMMIT}"),
        (b"another\n", f"revisions found: another, {SOURCE_COMMIT}"),
    ],
    ids=["file-without-a-record", "two-revisions"],
)
def test_upload_asks_for_the_source_revision_it_cannot_read(
    empty_hub, cache_dir, capsys, record, found
):
    argv = upload_argv(cache_dir)
    records = cache_dir.parent / VARIANT / "weights/.cache/huggingface/download"
    (records / "model_index.json.metadata").write_bytes(record)

    assert main(argv) == 1

    error = capsys.readouterr().err
    assert found in error and "with --source-revision" in error
    assert (empty_hub.private, empty_hub.head) == (None, "0")


def test_upload_reads_only_the_directories_the_log_names(empty_hub, cache_dir):
    tensor = cache_dir / SHARED / "embed.weight.tensorbin"
    (cache_dir / NOT_LOADED / "link").symlink_to(tensor)
    locked = write_files(cache_dir / "another_cache", {"file": b""})
    locked.chmod(0)
    try:
        assert main(upload_argv(cache_dir)) == 0
    finally:
        locked.chmod(0o755)

    remote = set(empty_hub.files()) - {f"manifests/{VARIANT}.json"}
    assert remote == set(published(VARIANT))


def test_upload_refuses_a_cache_dir_that_is_not_a_directory(
    empty_hub, cache_dir, capsys
):
    argv = upload_argv(cache_dir)
    argv[argv.index("--cache-dir") + 1] += "-mistyped"

    assert main(argv) == 1

    assert "tt_dit_cache-mistyped is not a directory\n" in capsys.readouterr().err
    assert empty_hub.private is None


def test_upload_stores_shared_paths_once_and_replaces_only_its_own(hub, cache_dir):
    hub.sent.clear()
    assert main(upload_argv(cache_dir, SIBLING)) == 0
    assert set(hub.sent) == set(published(SIBLING)) - set(published(VARIANT))
    own = cache_dir / OWN[SIBLING]
    (own / "blocks.0.weight.tensorbin").rename(own / "blocks.0.scale.tensorbin")
    nested = f"tt_dit_cache/{OWN[SIBLING]}/host_coords_r0-3_c0-7/a.tensorbin"
    hub.files()[nested] = b"a multi-host capture of the same component"
    assert main(upload_argv(cache_dir, SIBLING, tt_metal_sha="c" * 40)) == 0
    remote = {path for path in hub.files() if not path.startswith("manifests/")}
    renamed = {path.replace("0.weight", "0.scale") for path in published(SIBLING)}
    assert remote == renamed | set(published(VARIANT)) | {nested}


def test_upload_does_not_tag_a_commit_that_holds_other_content(
    empty_hub, cache_dir, capsys
):
    hub = empty_hub
    upload_file = hub.upload_file

    def another_upload_writes(**arguments):
        hub.files()[f"tt_dit_cache/{SHARED}/embed.weight.tensorbin"] = b"7 bytes"
        return upload_file(**arguments)

    hub.upload_file = another_upload_writes

    assert main(upload_argv(cache_dir)) == 1

    assert "something else changed main" in capsys.readouterr().err
    assert hub.tags == {}


def test_replace_shared_removes_the_manifests_that_list_the_path(hub, cache_dir):
    assert main(upload_argv(cache_dir, SIBLING)) == 0
    tagged = {tag: dict(hub.files(tag)) for tag in hub.tags}
    (cache_dir / SHARED / "embed.weight.tensorbin").write_bytes(b"converted anew")
    argv = upload_argv(cache_dir, tt_metal_sha="c" * 40) + ["--replace-shared"]

    assert main(argv) == 0

    head = hub.files()
    assert head[f"tt_dit_cache/{SHARED}/embed.weight.tensorbin"] == b"converted anew"
    manifests = {path for path in head if path.startswith("manifests/")}
    assert manifests == {f"manifests/{VARIANT}.json"}
    assert tagged.items() <= {tag: hub.files(tag) for tag in hub.tags}.items()


def write(path, content):
    return lambda cache_dir, hub: (cache_dir / path).write_bytes(content)


def remove(path):
    return lambda cache_dir, hub: (cache_dir / path).unlink()


def upload_again(hub, cache_dir, capsys, tt_metal, change, options=()):
    """Exit code and output of a second VARIANT upload, made after a change and next to SIBLING.

    The Hub must be left as it was.
    """
    assert main(upload_argv(cache_dir, SIBLING)) == 0
    argv = upload_argv(cache_dir, tt_metal_sha=tt_metal * 40, server_sha="d" * 40)
    change(cache_dir, hub)
    before = (hub.head, dict(hub.tags))
    exit_code = main(argv + list(options))
    assert (hub.head, hub.tags) == before
    return exit_code, "".join(capsys.readouterr())


MANIFEST = f"manifests/{VARIANT}.json"
FIRST_TAG = f"{VARIANT}_src-c0ffee12_mesh4x8_ttm-aaaaaaaa"
OWN_TENSOR = f"{OWN[VARIANT]}/blocks.0.weight.tensorbin"
OWN_ORIGINAL = f"{TRANSFORMER[VARIANT]}/config.json"


def upload_out(cache_dir, variant=VARIANT):
    return json.loads((cache_dir.parent / variant / "out.json").read_text())


def keep_the_fields_a_download_reads(cache_dir, hub):
    """Leaves every published manifest of VARIANT without its other fields."""
    fields = ("schema_version", *tt_weights_download.WEIGHTS_MANIFEST_FIELDS)
    for files in hub.commits:
        if MANIFEST in files:
            manifest = json.loads(files[MANIFEST])
            files[MANIFEST] = json.dumps({f: manifest[f] for f in fields}).encode()


def tag_the_version_twice(cache_dir, hub):
    hub.tags[f"{VARIANT}_a"] = hub.tags[FIRST_TAG]


UPLOADS_OF_PUBLISHED_CONTENT = {
    "another-tt-metal-commit": ("c", [], lambda cache_dir, hub: None),
    "same-tag-name": ("a", [], tag_the_version_twice),
    "another-source-revision": (
        "a",
        ["--source-revision", "f" * 9],
        lambda cache_dir, hub: None,
    ),
    "manifest-with-the-fields-a-download-reads": (
        "c",
        [],
        keep_the_fields_a_download_reads,
    ),
    "directory-the-log-does-not-name": (
        "c",
        [],
        write(f"{NOT_LOADED}/x.tensorbin", b""),
    ),
}


@pytest.mark.parametrize(
    "tt_metal, options, change",
    UPLOADS_OF_PUBLISHED_CONTENT.values(),
    ids=UPLOADS_OF_PUBLISHED_CONTENT.keys(),
)
def test_upload_of_published_content_sends_nothing_and_names_that_version(
    hub, cache_dir, capsys, tt_metal, options, change
):
    commit = hub.tags[FIRST_TAG]

    exit_code, output = upload_again(hub, cache_dir, capsys, tt_metal, change, options)

    assert exit_code == 0
    assert [line for line in output.splitlines() if "unchanged" in line] == [
        f"unchanged: {WEIGHTS_REPO} holds this content as tag {FIRST_TAG} at "
        f"commit {commit}; nothing was uploaded"
    ]
    version = {"repo": WEIGHTS_REPO, "tag": FIRST_TAG, "commit": commit}
    published_manifest = json.loads(hub.files(FIRST_TAG)[MANIFEST])
    assert upload_out(cache_dir) == {**published_manifest, **version, "uploaded": False}


def content_hash(files):
    """sha256 over the sha256 and repo path of each file, in path order."""
    lines = [
        f"{hashlib.sha256(data).hexdigest()}  {path}\n"
        for path, data in sorted(files.items())
    ]
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def version_hash(files, manifest):
    """sha256 over the content hash of the files and what the manifest lists, each list sorted."""
    fields = ("cache_directories", "original_files", "original_folders")
    lists = [
        sorted(manifest[field], key=lambda item: json.dumps(item, sort_keys=True))
        for field in fields
    ]
    listed = json.dumps(lists, sort_keys=True)
    return hashlib.sha256(f"{content_hash(files)}\n{listed}".encode()).hexdigest()


NEW_CONTENT = {
    "converted-file-of-the-same-size": (
        f"tt_dit_cache/{OWN_TENSOR}",
        b"XYZ",
        {
            f"tt_dit_cache/{path}"
            for path in CACHE_FILES
            if path.startswith(OWN[VARIANT])
        },
    ),
    "original-file-of-the-same-size": (
        f"original_subset/{OWN_ORIGINAL}",
        b"[]",
        {f"original_subset/{OWN_ORIGINAL}"},
    ),
}


@pytest.mark.parametrize("tt_metal", ["c", "a"], ids=["new-tag-name", "tag-name-taken"])
@pytest.mark.parametrize(
    "path, data, sent", NEW_CONTENT.values(), ids=NEW_CONTENT.keys()
)
def test_upload_of_new_content_makes_a_version_and_moves_no_tag(
    hub, cache_dir, capsys, path, data, sent, tt_metal
):
    first = (hub.tags[FIRST_TAG], dict(hub.files(FIRST_TAG)))
    argv = upload_argv(cache_dir, tt_metal_sha=tt_metal * 40)
    roots = {"tt_dit_cache": ".", "original_subset": f"../{VARIANT}/weights"}
    folder, _, relative = path.partition("/")
    (cache_dir / roots[folder] / relative).write_bytes(data)
    hub.sent.clear()

    assert main(argv) == 0

    output = capsys.readouterr().out
    tag = f"{VARIANT}_src-c0ffee12_mesh4x8_ttm-{tt_metal * 8}"
    if tag == FIRST_TAG:
        files = {**published(VARIANT), path: data}
        tag += "_" + version_hash(files, upload_out(cache_dir))[:8]
        taken = (
            f"tag: {FIRST_TAG} holds another version: the same inputs gave other "
            f"bytes or another list of files and folders; this version is tagged "
            f"{tag}\n"
        )
        assert taken in output
    assert "unchanged" not in output and f"tag: {tag}\n" in output
    assert set(hub.sent) == sent
    assert hub.tags == {FIRST_TAG: first[0], tag: hub.head}
    assert hub.files(FIRST_TAG) == first[1]
    assert hub.files(tag)[path] == data
    out = upload_out(cache_dir)
    assert (out["tag"], out["commit"], out["uploaded"]) == (tag, hub.head, True)


def another_original_folder(cache_dir, hub):
    path = cache_dir.parent / VARIANT / "spec.json"
    spec = json.loads(path.read_text())
    described = spec["runtime_model_spec"]["metadata"]["prebuilt_artifacts"]
    described["original_folders"].append("tokenizer")
    path.write_text(json.dumps(spec))


PUBLISHED_FILES_LISTED_OTHERWISE = {
    "fewer-directories": (
        write(LOG, f"'{CONTAINER_CACHE}/{OWN[VARIANT]}'".encode()),
        "cache_directories",
        [{"path": OWN[VARIANT], "files": 2, "bytes": 8}],
    ),
    "another-folder": (
        another_original_folder,
        "original_folders",
        ["transformer", "text_encoder", "vae", "audio_vae", "tokenizer"],
    ),
}


@pytest.mark.parametrize(
    "change, field, listed",
    PUBLISHED_FILES_LISTED_OTHERWISE.values(),
    ids=PUBLISHED_FILES_LISTED_OTHERWISE.keys(),
)
def test_upload_of_published_files_under_another_list_makes_a_version(
    hub, cache_dir, change, field, listed
):
    argv = upload_argv(cache_dir, tt_metal_sha="c" * 40)
    change(cache_dir, hub)
    hub.sent.clear()

    assert main(argv) == 0

    out = upload_out(cache_dir)
    assert (out["uploaded"], out["commit"], hub.sent) == (True, hub.head, [])
    assert out[field] == listed and len(hub.tags) == 2


def test_upload_under_a_taken_tag_name_gets_a_suffix_for_each_list_of_folders(
    hub, cache_dir, capsys
):
    """The published files stay as they are; the spec names another folder, twice."""
    argv = upload_argv(cache_dir)
    spec_file = cache_dir.parent / VARIANT / "spec.json"
    spec = json.loads(spec_file.read_text())
    described = spec["runtime_model_spec"]["metadata"]["prebuilt_artifacts"]
    first, versions = (hub.tags[FIRST_TAG], dict(hub.files(FIRST_TAG))), {}
    hub.sent.clear()

    for folder in ("tokenizer", "adapters"):
        described["original_folders"].append(folder)
        spec_file.write_text(json.dumps(spec))
        assert main(argv) == 0
        out = upload_out(cache_dir)
        tag = f"{FIRST_TAG}_{version_hash(published(VARIANT), out)[:8]}"
        assert (out["tag"], out["commit"], out["uploaded"]) == (tag, hub.head, True)
        versions[tag] = (hub.head, out["original_folders"])

    assert len(versions) == 2 and hub.sent == []
    commits = {tag: commit for tag, (commit, _) in versions.items()}
    assert hub.tags == {FIRST_TAG: first[0], **commits}
    assert hub.files(FIRST_TAG) == first[1]
    for tag, (commit, folders) in versions.items():
        described["original_folders"] = folders
        spec_file.write_text(json.dumps(spec))
        capsys.readouterr()
        assert main(argv) == 0
        assert f"holds this content as tag {tag} at commit {commit}" in (
            capsys.readouterr().out
        )


def test_upload_finds_the_version_that_holds_the_content_among_several(hub, cache_dir):
    tensor = cache_dir / OWN_TENSOR
    tensor.write_bytes(b"XYZ")
    assert main(upload_argv(cache_dir, tt_metal_sha="c" * 40)) == 0
    head, versions = hub.head, dict(hub.tags)
    assert len(versions) == 2

    for data, tt_metal in ((b"abc", "a"), (b"XYZ", "c")):
        tensor.write_bytes(data)
        assert main(upload_argv(cache_dir, tt_metal_sha="e" * 40)) == 0
        tag = f"{VARIANT}_src-c0ffee12_mesh4x8_ttm-{tt_metal * 8}"
        out = upload_out(cache_dir)
        assert (out["tag"], out["commit"]) == (tag, versions[tag])
        assert (out["uploaded"], out["tt_metal_sha"]) == (False, tt_metal * 40)

    assert (hub.head, hub.tags) == (head, versions)


def test_upload_reads_each_file_once_for_its_sha256(hub, cache_dir, monkeypatch):
    read, file_hash = [], tt_weights_download.file_hash

    def counted(path, digest=None):
        read.append((path, digest is None))
        return file_hash(path, digest)

    for script in (prebuilt_artifacts, tt_weights_download):
        monkeypatch.setattr(script, "file_hash", counted)
    (cache_dir / OWN_TENSOR).write_bytes(b"XYZ")

    assert main(upload_argv(cache_dir, tt_metal_sha="c" * 40)) == 0

    whole = [path for path, sha256 in read if sha256]
    assert len(whole) == len(set(whole)) == len(published(VARIANT))
    assert {path.suffix for path, sha256 in read if not sha256} == {".json"}


def test_upload_prefers_a_tag_of_the_variant_to_a_tag_of_another(hub, cache_dir):
    assert main(upload_argv(cache_dir, SIBLING)) == 0
    own = dict(hub.tags).popitem()
    (cache_dir / OWN_TENSOR).write_bytes(b"XYZ")
    assert main(upload_argv(cache_dir, tt_metal_sha="c" * 40)) == 0
    later = f"{VARIANT}_src-c0ffee12_mesh4x8_ttm-cccccccc"
    assert f"manifests/{SIBLING}.json" in hub.files(later) and later < own[0]

    assert main(upload_argv(cache_dir, SIBLING, tt_metal_sha="e" * 40)) == 0

    out = upload_out(cache_dir, SIBLING)
    assert (out["tag"], out["commit"], out["uploaded"]) == (*own, False)


def another_layout_on_the_branch(cache_dir, hub):
    hub.files().update(OTHER_LAYOUT)
    write(f"{OWN[VARIANT]}/x.tensorbin", b"")(cache_dir, hub)


def both_tag_names_taken(cache_dir, hub):
    write(OWN_TENSOR, b"XYZ")(cache_dir, hub)
    tag = f"{VARIANT}_src-c0ffee12_mesh4x8_ttm-cccccccc"
    content = {**published(VARIANT), f"tt_dit_cache/{OWN_TENSOR}": b"XYZ"}
    suffix = version_hash(content, upload_out(cache_dir))[:8]
    hub.tags.update({tag: "0", f"{tag}_{suffix}": "0"})


UPLOADS_REFUSED = {
    "shared-directory-changed": (
        write(f"{SHARED}/x.tensorbin", b""),
        f"the manifest of {SIBLING} lists",
    ),
    "temp-file": (write(f"{SHARED}/x.tmp.42.0", b""), "1 temp file(s)"),
    "no-marker": (remove(f"{SHARED}/cache_dict.json"), "no cache_dict.json"),
    "symbolic-link": (
        lambda cache_dir, hub: (cache_dir / SHARED / "link").symlink_to("/"),
        "symbolic links",
    ),
    "spec-without-the-metadata": (
        write(f"../{VARIANT}/spec.json", model_spec(VARIANT, prebuilt_artifacts={})),
        "no metadata.prebuilt_artifacts.original_files in the model spec",
    ),
    "spec-with-an-extra-file-outside": (
        write(
            f"../{VARIANT}/spec.json",
            model_spec(VARIANT, hf_extra_files=[EXTRA_FILE_OUTSIDE]),
        ),
        "names files outside the checkpoint folder: ../x",
    ),
    "index-without-the-prefix": (
        write(f"../{VARIANT}/weights/text_encoder/model.safetensors.index.json", b"{}"),
        "no model.visual.* weights in",
    ),
    "log-names-no-directory": (write(LOG, b"ready"), "names no directory under"),
    "log-names-a-missing-directory": (
        write(LOG, f"'{CONTAINER_CACHE}/gone'".encode()),
        "gone: missing or empty",
    ),
    "log-names-a-path-outside": (
        write(LOG, f"'{CONTAINER_CACHE}/../{VARIANT}/weights/vae'".encode()),
        "weights/vae: outside",
    ),
    "original-file-missing": (
        remove(f"../{VARIANT}/weights/vae/config.json"),
        "reads: vae/config.json",
    ),
    "repo-not-private": (
        lambda cache_dir, hub: setattr(hub, "private", False),
        "is not private",
    ),
    "manifest-of-another-layout": (another_layout_on_the_branch, "old.json at main"),
    "both-tag-names-taken": (
        both_tag_names_taken,
        "with other content; tags are not moved",
    ),
}


@pytest.mark.parametrize(
    "change, message", UPLOADS_REFUSED.values(), ids=UPLOADS_REFUSED.keys()
)
def test_upload_that_is_refused_does_not_change_the_hub(
    hub, cache_dir, capsys, change, message
):
    exit_code, output = upload_again(hub, cache_dir, capsys, "c", change)

    assert message in output
    assert exit_code == 1


def test_upload_refuses_an_absolute_path_in_the_log(hub, cache_dir, capsys):
    """Two slashes after the container's cache folder leave an absolute path."""

    def name_a_conversion_outside(cache_dir, hub):
        files = {"a.tensorbin": b"a", "cache_dict.json": b""}
        outside = write_files(cache_dir.parent / "outside/mesh4x8_bf16", files)
        named = (f"{CONTAINER_CACHE}/{OWN[VARIANT]}", f"{CONTAINER_CACHE}/{outside}")
        (cache_dir / LOG).write_text("".join(f"'{path}'\n" for path in named))

    exit_code, output = upload_again(
        hub, cache_dir, capsys, "c", name_a_conversion_outside
    )

    assert "outside/mesh4x8_bf16: outside" in output
    assert exit_code == 1


@pytest.mark.parametrize("catalog", ["dev", "prod"])
def test_the_tool_reads_the_metadata_of_every_catalog_spec_that_has_it(
    tmp_path, catalog
):
    spec_json = tmp_path / "runtime_model_spec.json"
    for name in MODEL_SPEC_CATALOG_FILES:
        path = MODEL_SPECS_DIR / catalog / name
        for template in load_templates_from_yaml(path, env=catalog):
            for spec in template.expand_to_specs():
                described = spec.metadata.get("prebuilt_artifacts")
                if described is None:
                    continue
                serialized = {"runtime_model_spec": spec.get_serialized_dict()}
                spec_json.write_text(json.dumps(serialized))
                read = prebuilt_artifacts.spec_prebuilt_artifacts(spec_json)
                assert read == described and described["original_files"]
                extra_files = spec.metadata.get("hf_extra_files", [])
                read = prebuilt_artifacts.spec_extra_files(spec_json)
                assert len(read) == len(extra_files)


MODEL, MODEL_TWO = "Example-Org/Example-Model-One", "Example-Org/Example-Model-Two"
DEVICE = "blackhole_galaxy"


def catalog_entry(*weights, described=None, **fields):
    """A catalog entry of media models on one device.

    The weights in described have the metadata: all of them when it is not given.
    """
    entry = {
        "weights": list(weights),
        "impl": "tt_transformers",
        "inference_engine": "MEDIA",
        "model_type": "VIDEO",
        "env_vars": {"TT_DIT_CACHE_DIR": CONTAINER_CACHE},
        "metadata": {
            weight: {"prebuilt_artifacts": {"original_files": ["model_index.json"]}}
            for weight in (weights if described is None else described)
        },
        "device_model_specs": [
            {
                "device": DEVICE.upper(),
                "max_concurrency": 1,
                "max_context": 65536,
                "default_impl": True,
            }
        ],
    }
    return {**entry, **fields}


# Two variants of a made-up model share an entry and the repo of their
# checkpoint, and only the first has the metadata. The other entries hold one
# model each.
CATALOG = [
    catalog_entry(
        MODEL,
        MODEL_TWO,
        described=[MODEL],
        hf_weights_repo="Example-Org/Example-Model",
    ),
    catalog_entry("Example-Org/Lone-Model"),
    catalog_entry("Example-Org/Model_1.5"),
    catalog_entry("Example-Org/No-Cache-Dir", env_vars={}),
]


def use_catalog(monkeypatch, templates):
    """Make model-info resolve from these templates, as run.py would from its catalog."""
    monkeypatch.setattr(
        "workflows.model_spec.MODEL_SPECS", get_model_spec_map(templates)
    )


@pytest.fixture
def made_up_catalog(tmp_path, monkeypatch):
    path = tmp_path / "catalog.yaml"
    path.write_text(json.dumps({"templates": CATALOG}))
    use_catalog(monkeypatch, load_templates_from_yaml(path, env="dev"))


def model_info(tmp_path, model, device=DEVICE):
    out = tmp_path / "model_info.json"
    exit_code = main(
        ["model-info", "--model", model, "--device", device, "--out", str(out)]
    )
    return exit_code, json.loads(out.read_text()) if out.exists() else None


@pytest.mark.parametrize(
    "model, device, name, weights_repo_name",
    [
        (MODEL, DEVICE, "Example-Model-One", "Example-Model-tt-weights"),
        (
            "Example-Model-One",
            DEVICE.upper(),
            "Example-Model-One",
            "Example-Model-tt-weights",
        ),
        ("Example-Org/Lone-Model", DEVICE, "Lone-Model", "Lone-Model-tt-weights"),
    ],
    ids=[
        "entry-names-the-checkpoint-repo",
        "bare-name-and-uppercase-device",
        "entry-names-no-repo",
    ],
)
def test_model_info_writes_what_ci_takes_from_the_spec(
    tmp_path, made_up_catalog, model, device, name, weights_repo_name
):
    exit_code, info = model_info(tmp_path, model, device)

    assert exit_code == 0
    assert info == {
        "model": f"Example-Org/{name}",
        "device": DEVICE,
        "variant": name.lower(),
        "weights_repo_name": weights_repo_name,
        "converted_weights_dir": CONTAINER_CACHE,
        "original_dir": f"/home/container_app_user/cache_root/weights/{name}",
    }


MODEL_INFO_REFUSED = {
    "spec-without-the-metadata": (
        MODEL_TWO,
        DEVICE,
        f"the model spec of {MODEL_TWO} on {DEVICE} has no metadata.prebuilt_artifacts",
    ),
    "unknown-model": (
        "Example-Org/Unknown",
        DEVICE,
        f"Example-Org/Unknown on {DEVICE}: No model spec matches",
    ),
    "unknown-device": (MODEL, "no_device", f"{MODEL} on no_device: Invalid device"),
    "device-without-the-model": (
        MODEL,
        "n150",
        f"{MODEL} on n150: No model spec matches",
    ),
    "name-that-is-no-variant": (
        "Example-Org/Model_1.5",
        DEVICE,
        "the name of Example-Org/Model_1.5 gives the variant 'model_1.5'",
    ),
    "spec-without-the-cache-folder": (
        "Example-Org/No-Cache-Dir",
        DEVICE,
        "no TT_DIT_CACHE_DIR in the env_vars of the model spec of "
        "Example-Org/No-Cache-Dir",
    ),
}


@pytest.mark.parametrize(
    "model, device, message",
    MODEL_INFO_REFUSED.values(),
    ids=MODEL_INFO_REFUSED.keys(),
)
def test_model_info_refuses_with_one_line_and_writes_nothing(
    tmp_path, made_up_catalog, capsys, model, device, message
):
    exit_code, info = model_info(tmp_path, model, device)
    error = capsys.readouterr().err

    assert error.startswith(f"error: {message}") and error.count("\n") == 1
    assert (exit_code, info) == (1, None)


@pytest.mark.parametrize("catalog", ["dev", "prod"])
def test_model_info_takes_every_catalog_model_that_has_the_metadata(
    tmp_path, monkeypatch, catalog
):
    templates = [
        template
        for name in MODEL_SPEC_CATALOG_FILES
        for template in load_templates_from_yaml(
            MODEL_SPECS_DIR / catalog / name, env=catalog
        )
    ]
    use_catalog(monkeypatch, templates)
    for template in templates:
        for spec in template.expand_to_specs():
            if not spec.metadata.get("prebuilt_artifacts"):
                continue
            exit_code, info = model_info(
                tmp_path, spec.hf_model_repo, spec.device_type.name
            )
            assert exit_code == 0 and info["variant"] == spec.model_name.lower()


# python -c code that runs the tool where PyYAML cannot be imported.
WITHOUT_YAML = (
    "import runpy, sys; sys.modules['yaml'] = None; sys.argv[0] = "
    f"{str(TOOL)!r}; runpy.run_path(sys.argv[0], run_name='__main__')"
)


def run_tool(*arguments, without_yaml=False):
    """Run the tool in an interpreter of its own, which reads the prod catalog."""
    tool = ["-c", WITHOUT_YAML] if without_yaml else [str(TOOL)]
    env = {key: value for key, value in os.environ.items() if key != "MODEL_SPECS_ENV"}
    return subprocess.run(
        [sys.executable, "-I", *tool, *arguments],
        env=env,
        capture_output=True,
        text=True,
    )


def model_info_argv(tmp_path, *options):
    out = str(tmp_path / "model_info.json")
    return ["model-info", "--model", MODEL, "--device", DEVICE, *options, "--out", out]


def test_only_model_info_needs_pyyaml(tmp_path):
    server_log = tmp_path / "server.log"
    server_log.write_text("ready\n")

    check = run_tool(
        "kernel-cache", "check-log", "--server-log", str(server_log), without_yaml=True
    )
    info = run_tool(*model_info_argv(tmp_path), without_yaml=True)

    assert (check.returncode, check.stderr) == (0, "")
    assert info.returncode == 1 and info.stderr.count("\n") == 1
    assert info.stderr.startswith(
        "error: model-info loads the model catalog as run.py does, which needs PyYAML"
    )


@pytest.mark.parametrize(
    "options, catalog", [((), "prod"), (("--dev-mode",), "dev")], ids=["prod", "dev"]
)
def test_model_info_reads_the_dev_catalog_with_dev_mode(tmp_path, options, catalog):
    result = run_tool(*model_info_argv(tmp_path, *options))

    assert result.returncode == 1
    assert result.stderr.endswith(f"in '{catalog}' catalog\n")


def test_model_info_names_the_host_folders_of_a_host_volume(tmp_path, made_up_catalog):
    """As run.py --host-volume lays them out, with the version of the image it starts."""
    volume = tmp_path / "volume"
    image = f"registry.example/media-server:1.2.3-{'a' * 40}-bbbbbbb-1"
    argv = model_info_argv(tmp_path, "--host-volume", str(volume))
    out = tmp_path / "model_info.json"

    assert main(argv) == 0
    of_no_image = json.loads(out.read_text())
    assert main(argv + ["--override-docker-image", image]) == 0

    info = json.loads(out.read_text())
    folder = volume.resolve() / "volume_id_tt_transformers-Example-Model-One-v1.2.3"
    assert info["host_converted_weights_dir"] == str(folder / "tt_dit_cache")
    assert info["host_original_dir"] == str(folder / "weights/Example-Model-One")
    assert of_no_image["host_original_dir"] != info["host_original_dir"]
    hosts = ("host_converted_weights_dir", "host_original_dir")
    assert {key: info[key] for key in info if key not in hosts} == {
        "model": MODEL,
        "device": DEVICE,
        "variant": VARIANT,
        "weights_repo_name": "Example-Model-tt-weights",
        "converted_weights_dir": CONTAINER_CACHE,
        "original_dir": "/home/container_app_user/cache_root/weights/Example-Model-One",
    }


def test_model_info_refuses_a_weights_folder_the_host_volume_does_not_hold(
    tmp_path, monkeypatch, capsys
):
    outside = "/home/container_app_user/tt_dit_cache"
    entry = catalog_entry(MODEL, env_vars={"TT_DIT_CACHE_DIR": outside})
    path = tmp_path / "catalog.yaml"
    path.write_text(json.dumps({"templates": [entry]}))
    use_catalog(monkeypatch, load_templates_from_yaml(path, env="dev"))
    argv = model_info_argv(tmp_path, "--host-volume", str(tmp_path / "volume"))

    assert main(argv) == 1

    assert capsys.readouterr().err.endswith(
        f"converted_weights_dir of {MODEL} on {DEVICE}, {outside}, is not in "
        "/home/container_app_user/cache_root, the one folder of --host-volume "
        "the server sees\n"
    )
    assert not (tmp_path / "model_info.json").exists()
    assert main(argv[:-4] + argv[-2:]) == 0


RECORDS = "tt_dit_cache/.tt_weights_complete"


class NoHub:
    """Hub client of a run that must not reach the Hub: any call on it fails the test."""

    def __getattr__(self, name):
        raise AssertionError(f"the Hub was asked for {name}")


def download(dest, variant=VARIANT, revision="main", repo=WEIGHTS_REPO, options=()):
    argv = ["--repo", repo, "--revision", revision, "--variant", variant]
    argv += ["--dest-cache", str(dest / "tt_dit_cache"), *options]
    return tt_weights_download.main(argv + ["--dest-original", str(dest / "weights")])


def hub_reasons(capsys):
    """Why each run since the last read of the output asked the Hub."""
    lines = capsys.readouterr().out.splitlines()
    return [line[13:] for line in lines if line.startswith("hub: needed, ")]


def test_download_marks_one_variant_and_keeps_it_when_another_fails(
    hub, cache_dir, tmp_path
):
    assert main(upload_argv(cache_dir, SIBLING)) == 0
    nested = f"tt_dit_cache/{OWN[VARIANT]}/host_coords_r0-3_c0-7/a.tensorbin"
    hub.files()[nested] = b"a multi-host capture of the same component"
    dest = tmp_path / "deployment"

    assert download(dest) == 0

    assert sorted(hub.fetched) == sorted(published(VARIANT))
    expected = published(VARIANT, original="weights")
    for directory in (OWN[VARIANT], SHARED):
        expected[f"tt_dit_cache/{directory}/cache_dict.json"] = b""
    files = tree(dest)
    record = json.loads(files.pop(f"{RECORDS}/{VARIANT}.json"))
    assert files == expected
    named = [record[name] for name in ("repo", "variant", "revision", "commit")]
    assert named == [WEIGHTS_REPO, VARIANT, "main", hub.head]
    assert record["manifest"] == json.loads(hub.files()[f"manifests/{VARIANT}.json"])

    hub.fetched.clear()
    del hub.files()[f"tt_dit_cache/{OWN[SIBLING]}/blocks.0.weight.tensorbin"]
    shutil.rmtree(dest / RECORDS)
    assert download(dest) == 0
    assert download(dest, SIBLING) == 1

    assert not set(hub.fetched) & set(published(VARIANT))
    applied = {p: d for p, d in tree(dest).items() if ".tt_weights_" not in p}
    assert applied == expected
    assert json.loads((dest / RECORDS / f"{VARIANT}.json").read_text()) == record
    assert not (dest / RECORDS / f"{SIBLING}.json").exists()


def test_download_refuses_a_destination_another_download_holds(hub, tmp_path, capsys):
    dest = tmp_path / "deployment"
    (dest / "tt_dit_cache").mkdir(parents=True)
    lock = os.open(dest / "tt_dit_cache", os.O_RDONLY)
    fcntl.flock(lock, fcntl.LOCK_EX)

    assert download(dest) == 1

    os.close(lock)
    assert "another download is writing" in capsys.readouterr().err
    assert tree(dest) == {}


def test_download_refuses_a_directory_with_other_files_and_changes_nothing(
    hub, tmp_path, capsys
):
    dest = tmp_path / "deployment"
    assert download(dest) == 0
    hub.fetched.clear()
    other = {"renamed.tensorbin": b"converted by another tt-metal commit"}
    write_files(dest / "tt_dit_cache" / OWN[VARIANT], other)
    before = tree(dest)

    assert download(dest) == 1

    error = capsys.readouterr().err
    assert f"{OWN[VARIANT]}: 1 file(s), for example renamed.tensorbin" in error
    assert (tree(dest), hub.fetched) == (before, [])


@pytest.mark.parametrize("unsafe", ["../outside", "/outside", ""])
def test_download_refuses_a_manifest_with_an_unsafe_path(hub, tmp_path, capsys, unsafe):
    manifest = json.loads(hub.files()[f"manifests/{VARIANT}.json"])
    manifest["cache_directories"][0]["path"] = unsafe
    hub.files()[f"manifests/{VARIANT}.json"] = json.dumps(manifest).encode()
    dest = tmp_path / "deployment"

    assert download(dest) == 1

    assert f"unsafe path in the manifest: {unsafe}\n" in capsys.readouterr().err
    assert (tree(dest), hub.fetched) == ({}, [])


@pytest.mark.parametrize(
    "path, content",
    [
        (f"tt_dit_cache/{OWN[VARIANT]}/blocks.0.bias.tensorbin", None),
        ("original_subset/vae/config.json", b"[]"),
    ],
)
def test_download_failure_leaves_no_marker(hub, tmp_path, capsys, path, content):
    del hub.files()[path]
    if content:
        hub.files()[path] = content
    dest = tmp_path / "deployment"
    previous = {"embed.weight.tensorbin": b"old", "cache_dict.json": b""}
    write_files(dest / "tt_dit_cache" / SHARED, previous)

    assert download(dest) == 1

    assert "the download was not applied" in capsys.readouterr().err
    assert not list(dest.rglob("cache_dict.json"))
    assert tree(dest / "tt_dit_cache" / SHARED) == {"embed.weight.tensorbin": b"old"}
    assert not (dest / "weights").exists()
    assert not (dest / RECORDS).exists()


def test_download_into_a_complete_destination_needs_no_hub_and_no_token(
    hub, tmp_path, monkeypatch, capsys
):
    dest = tmp_path / "deployment"
    assert download(dest) == 0
    before = tree(dest)
    capsys.readouterr()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(tt_weights_download, "hugging_face_api", NoHub)

    assert download(dest) == 0
    assert download(dest, revision=hub.head) == 0

    complete = (
        f"complete: {dest / 'tt_dit_cache'} holds {VARIANT} of {WEIGHTS_REPO} at "
        f"commit {hub.head}; 2 cache directories and 12 original files re-checked "
        "against the saved manifest; the Hub was not contacted"
    )
    assert capsys.readouterr().out.splitlines() == [complete, complete]
    assert tree(dest) == before


def test_the_lone_download_script_checks_a_complete_destination(hub, tmp_path):
    dest = tmp_path / "deployment"
    assert download(dest) == 0
    lone = tmp_path / "lone"
    lone.mkdir()

    result = run_lone_script(
        lone, dest / "tt_dit_cache", dest / "weights", ["-X", "importtime"]
    )

    assert result.returncode == 0
    assert result.stdout.startswith("complete: ") and result.stdout.count("\n") == 1
    assert "import time:" in result.stderr and "huggingface_hub" not in result.stderr


def test_download_of_another_revision_asks_the_hub(hub, tmp_path, capsys):
    dest = tmp_path / "deployment"
    assert download(dest) == 0
    record = dest / RECORDS / f"{VARIANT}.json"
    (tag,) = hub.tags
    capsys.readouterr()

    assert download(dest, revision=tag) == 0

    output = capsys.readouterr().out
    reason = f"{record} records revision main (commit {hub.head}), not {tag}"
    assert output.startswith(f"hub: needed, {reason}\nrevision: {tag} is commit ")
    assert "keep: 2 cache directories and 12 original files" in output
    assert json.loads(record.read_text())["revision"] == tag


def test_download_leaves_the_markers_it_keeps_alone(hub, tmp_path, monkeypatch, capsys):
    """The kept markers are read-only files whose times this user cannot set."""
    dest = tmp_path / "deployment"
    assert download(dest) == 0
    before = tree(dest)
    shutil.rmtree(dest / RECORDS)
    markers = sorted(dest.rglob("cache_dict.json"))
    for marker in markers:
        marker.chmod(0o444)
    stats = [(marker.stat().st_ino, marker.stat().st_mtime_ns) for marker in markers]
    set_times = os.utime

    def utime(path, *args, **kwargs):
        if Path(path) in markers:
            raise PermissionError(f"{path} belongs to another user")
        return set_times(path, *args, **kwargs)

    monkeypatch.setattr(os, "utime", utime)
    hub.fetched.clear()
    capsys.readouterr()

    assert download(dest) == 0

    assert "keep: 2 cache directories and 12 original files" in capsys.readouterr().out
    assert [(m.stat().st_ino, m.stat().st_mtime_ns) for m in markers] == stats
    assert (tree(dest), hub.fetched) == (before, [])


CHANGES_AFTER_A_DOWNLOAD = {
    "tensor-removed": (
        f"tt_dit_cache/{OWN[VARIANT]}/blocks.0.bias.tensorbin",
        None,
        "does not hold the recorded file names and sizes",
    ),
    "tensor-of-another-size": (
        f"tt_dit_cache/{SHARED}/embed.weight.tensorbin",
        b"cut",
        "does not hold the recorded file names and sizes",
    ),
    "marker-removed": (
        f"tt_dit_cache/{SHARED}/cache_dict.json",
        None,
        "has no cache_dict.json",
    ),
    "original-file-of-the-same-size": (
        "weights/vae/config.json",
        b"[]",
        "is missing or not the recorded file",
    ),
    "original-file-removed": (
        f"weights/adapters/{VARIANT}.safetensors",
        None,
        "is missing or not the recorded file",
    ),
    "record-cut-short": (
        f"{RECORDS}/{VARIANT}.json",
        b"{",
        "is not a record this script reads",
    ),
}


@pytest.mark.parametrize(
    "path, content, reason",
    CHANGES_AFTER_A_DOWNLOAD.values(),
    ids=CHANGES_AFTER_A_DOWNLOAD.keys(),
)
def test_download_repairs_a_recorded_destination_that_changed(
    hub, tmp_path, capsys, path, content, reason
):
    dest = tmp_path / "deployment"
    assert download(dest) == 0
    before = tree(dest)
    (dest / path).unlink()
    if content:
        (dest / path).write_bytes(content)
    capsys.readouterr()

    assert download(dest) == 0

    (why,) = hub_reasons(capsys)
    assert why.endswith(reason)
    assert tree(dest) == before


def test_download_restores_an_original_folder_that_holds_no_file(hub, tmp_path, capsys):
    manifest = json.loads(hub.files()[f"manifests/{VARIANT}.json"])
    manifest["original_folders"].append("empty")
    hub.files()[f"manifests/{VARIANT}.json"] = json.dumps(manifest).encode()
    dest = tmp_path / "deployment"
    assert download(dest) == 0
    (dest / "weights/empty").rmdir()
    capsys.readouterr()

    assert download(dest) == 0

    assert hub_reasons(capsys) == [f"the folder {dest / 'weights/empty'} is missing"]
    assert (dest / "weights/empty").is_dir()


def test_download_ignores_the_record_of_another_repo_or_variant(
    hub, cache_dir, tmp_path, capsys
):
    assert main(upload_argv(cache_dir, SIBLING)) == 0
    dest = tmp_path / "deployment"
    assert download(dest) == 0
    record = dest / RECORDS / f"{VARIANT}.json"
    copied = shutil.copyfile(record, record.with_name(f"{SIBLING}.json"))
    hub.fetched.clear()
    capsys.readouterr()

    assert download(dest, repo="example-org/another-tt-weights") == 0
    assert json.loads(record.read_text())["repo"] == "example-org/another-tt-weights"
    assert download(dest, SIBLING) == 0

    recorded = f"records {VARIANT} of {WEIGHTS_REPO}"
    assert hub_reasons(capsys) == [f"{record} {recorded}", f"{copied} {recorded}"]
    assert set(hub.fetched) == set(published(SIBLING)) - set(published(VARIANT))
    assert json.loads(copied.read_text())["variant"] == SIBLING


def test_download_that_replaces_tensors_removes_the_records(
    hub, cache_dir, tmp_path, capsys
):
    assert main(upload_argv(cache_dir, SIBLING)) == 0
    dest = tmp_path / "deployment"
    assert download(dest) == 0
    shared = f"tt_dit_cache/{SHARED}/embed.weight.tensorbin"
    hub.files()[shared] = hub.files()[shared][::-1]
    capsys.readouterr()

    assert download(dest, SIBLING) == 0
    assert os.listdir(dest / RECORDS) == [f"{SIBLING}.json"]
    assert download(dest) == 0

    cache = dest / "tt_dit_cache"
    no_record = "has no record of a complete download of"
    assert hub_reasons(capsys) == [
        f"{cache} {no_record} {SIBLING}",
        f"{cache} {no_record} {VARIANT}",
    ]
    assert (dest / shared).read_bytes() == hub.files()[shared]


def test_download_that_fills_a_removed_directory_removes_the_records(
    hub, cache_dir, tmp_path, capsys
):
    (tag,) = hub.tags
    assert main(upload_argv(cache_dir, SIBLING)) == 0
    shared = f"tt_dit_cache/{SHARED}/embed.weight.tensorbin"
    hub.files()[shared] = hub.files(tag)[shared][::-1]
    dest = tmp_path / "deployment"
    assert download(dest, revision=tag) == 0
    shutil.rmtree(dest / "tt_dit_cache" / SHARED)
    capsys.readouterr()

    assert download(dest, SIBLING) == 0
    assert os.listdir(dest / RECORDS) == [f"{SIBLING}.json"]
    assert (dest / shared).read_bytes() == hub.files()[shared]
    assert download(dest, revision=tag) == 0

    cache = dest / "tt_dit_cache"
    no_record = "has no record of a complete download of"
    assert hub_reasons(capsys) == [
        f"{cache} {no_record} {SIBLING}",
        f"{cache} {no_record} {VARIANT}",
    ]
    assert (dest / shared).read_bytes() == hub.files(tag)[shared]


def test_download_moves_nothing_when_the_records_cannot_be_removed(
    hub, cache_dir, tmp_path
):
    """The records folder is a symbolic link, which rmtree refuses."""
    (tag,) = hub.tags
    assert main(upload_argv(cache_dir, SIBLING)) == 0
    shared = f"tt_dit_cache/{SHARED}/embed.weight.tensorbin"
    hub.files()[shared] = hub.files(tag)[shared][::-1]
    dest = tmp_path / "deployment"
    assert download(dest, revision=tag) == 0
    records = (dest / RECORDS).rename(tmp_path / "records")
    (dest / RECORDS).symlink_to(records)

    assert download(dest, SIBLING) == 1

    assert os.listdir(dest / RECORDS) == [f"{VARIANT}.json"]
    assert (dest / shared).read_bytes() == hub.files(tag)[shared]


@pytest.mark.parametrize(
    "damaged, reported",
    [
        (
            f"tt_dit_cache/{OWN_TENSOR}",
            f"{OWN[VARIANT]}: not the files {WEIGHTS_REPO} holds",
        ),
        (
            "original_subset/vae/diffusion_pytorch_model.safetensors",
            "vae/diffusion_pytorch_model.safetensors: not the file the manifest lists",
        ),
    ],
    ids=["converted", "original"],
)
def test_download_removes_a_staged_file_that_is_not_the_one_of_the_hub(
    hub, tmp_path, capsys, damaged, reported
):
    """The Hub client keeps a file it staged for the commit; the first copy of one is damaged."""
    intact = f"tt_dit_cache/{OWN[VARIANT]}/blocks.0.bias.tensorbin"
    fetched = []

    def snapshot_download(repo_id, revision, allow_patterns, local_dir):
        for path, data in hub.files(revision).items():
            if not matches(path, allow_patterns) or (Path(local_dir) / path).exists():
                continue
            if path == damaged and path not in fetched:
                data = data[::-1]
            fetched.append(path)
            write_files(Path(local_dir), {path: data})

    hub.snapshot_download = snapshot_download
    dest = tmp_path / "deployment"
    staging = dest / "tt_dit_cache/.tt_weights_download" / hub.head

    assert download(dest) == 1

    error = capsys.readouterr().err
    assert "the download was not applied" in error and reported in error
    assert not (staging / damaged).exists() and (staging / intact).is_file()
    assert not list(dest.rglob("cache_dict.json")) and not (dest / "weights").exists()
    first_run = len(fetched)

    assert download(dest) == 0

    assert fetched[first_run:] == [damaged]
    applied = dest / damaged.replace("original_subset", "weights")
    assert applied.read_bytes() == hub.files()[damaged]
    assert not staging.exists()


# 24 more tensors of the variant's own cache directory, each of another size.
MANY_TENSORS = {
    f"tt_dit_cache/{OWN[VARIANT]}/blocks.{i}.weight.tensorbin": (b"tensor %d;" % i) * i
    for i in range(1, 25)
}


@pytest.fixture
def hub_with_many_tensors(empty_hub, cache_dir, monkeypatch):
    """The variant published with MANY_TENSORS; a download hashes 8 files at a time."""
    monkeypatch.setattr(tt_weights_download, "HASH_WORKERS", 8)
    write_files(cache_dir.parent, MANY_TENSORS)
    assert main(upload_argv(cache_dir)) == 0
    return empty_hub


def test_download_removes_exactly_the_staged_files_with_other_content(
    hub_with_many_tensors, tmp_path, capsys
):
    """Two of the 26 files of a directory arrive with other bytes of the same size."""
    hub = hub_with_many_tensors
    damaged = [path for path in MANY_TENSORS if ".9." in path or ".16." in path]
    fetch = hub.snapshot_download

    def snapshot_download(repo_id, revision, allow_patterns, local_dir):
        fetch(repo_id, revision, allow_patterns, local_dir)
        for path in damaged:
            (Path(local_dir) / path).write_bytes(MANY_TENSORS[path][::-1])

    hub.snapshot_download = snapshot_download
    dest = tmp_path / "deployment"
    staging = dest / "tt_dit_cache/.tt_weights_download" / hub.head

    assert download(dest) == 1

    error = capsys.readouterr().err
    assert f"{OWN[VARIANT]}: not the files {WEIGHTS_REPO} holds; 2 staged" in error
    sent = {**published(VARIANT), **MANY_TENSORS}
    assert sorted(set(sent) - set(tree(staging))) == sorted(damaged)
    assert not list(dest.rglob("cache_dict.json")) and not (dest / "weights").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read any file")
def test_download_moves_nothing_when_a_staged_file_cannot_be_read(
    hub_with_many_tensors, tmp_path, capsys
):
    hub = hub_with_many_tensors
    locked = f"tt_dit_cache/{OWN[VARIANT]}/blocks.12.weight.tensorbin"
    fetch = hub.snapshot_download

    def snapshot_download(repo_id, revision, allow_patterns, local_dir):
        fetch(repo_id, revision, allow_patterns, local_dir)
        (Path(local_dir) / locked).chmod(0)

    hub.snapshot_download = snapshot_download
    dest = tmp_path / "deployment"
    staging = f"tt_dit_cache/.tt_weights_download/{hub.head}"

    assert download(dest) == 1

    error = capsys.readouterr().err
    assert "PermissionError" in error and locked in error
    (dest / staging / locked).chmod(0o644)
    sent = {**published(VARIANT), **MANY_TENSORS}
    assert tree(dest) == {f"{staging}/{path}": data for path, data in sent.items()}


def test_download_fetches_a_directory_again_at_its_first_file_that_differs(
    hub_with_many_tensors, tmp_path
):
    """The file has other bytes of the size the Hub lists; one after it cannot be read."""
    hub = hub_with_many_tensors
    dest = tmp_path / "deployment"
    assert download(dest) == 0
    before = tree(dest)
    directory = dest / "tt_dit_cache" / OWN[VARIANT]
    names = list(tt_weights_download.tensor_sizes(directory))
    changed, unreadable = directory / names[12], directory / names[-1]
    changed.write_bytes(changed.read_bytes()[::-1])
    unreadable.chmod(0)
    shutil.rmtree(dest / RECORDS)
    hub.fetched.clear()

    assert download(dest) == 0

    own = [path for path in hub.files() if f"/{OWN[VARIANT]}/" in path]
    assert len(own) == 26 and sorted(hub.fetched) == sorted(own)
    assert tree(dest) == before


def test_download_asks_for_its_files_a_few_patterns_at_a_time(
    hub_with_many_tensors, tmp_path, monkeypatch, capsys
):
    """No call holds more patterns than the limit; each file is fetched once."""
    hub = hub_with_many_tensors
    calls = []
    fetch = hub.snapshot_download

    def snapshot_download(repo_id, revision, allow_patterns, local_dir):
        calls.append(len(allow_patterns))
        fetch(repo_id, revision, allow_patterns, local_dir)

    hub.snapshot_download = snapshot_download
    monkeypatch.setattr(tt_weights_download, "ALLOW_PATTERNS_PER_CALL", 5)
    dest = tmp_path / "deployment"

    assert download(dest) == 0

    assert len(calls) > 1 and max(calls) <= 5
    assert sorted(hub.fetched) == sorted({**published(VARIANT), **MANY_TENSORS})
    lines = capsys.readouterr().out.splitlines()
    assert len([line for line in lines if line.startswith("download: ")]) == 1
    expected = {**published(VARIANT, original="weights"), **MANY_TENSORS}
    for directory in (OWN[VARIANT], SHARED):
        expected[f"tt_dit_cache/{directory}/cache_dict.json"] = b""
    files = tree(dest)
    del files[f"{RECORDS}/{VARIANT}.json"]
    assert files == expected


def test_download_takes_a_directory_the_hub_holds_a_marker_for(hub, tmp_path):
    """The upload sends no marker; this one was put in the repo by hand."""
    hub.files()[f"tt_dit_cache/{OWN[VARIANT]}/cache_dict.json"] = b""
    dest = tmp_path / "deployment"

    assert download(dest) == 0

    tensor = f"tt_dit_cache/{OWN_TENSOR}"
    assert (dest / tensor).read_bytes() == hub.files()[tensor]


@pytest.fixture
def downloaded(hub, tmp_path, monkeypatch, capsys):
    """A destination a download completed; a later run has no token and no Hub."""
    dest = tmp_path / "deployment"
    assert download(dest) == 0
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(tt_weights_download, "hugging_face_api", NoHub)
    capsys.readouterr()
    return dest


def check(dest, capsys, variant=VARIANT):
    """Exit code and output lines of a --check run, which must leave the destination as it is."""
    before = tree(dest)
    exit_code = download(dest, variant, options=["--check"])
    assert tree(dest) == before
    return exit_code, capsys.readouterr().out.splitlines()


def test_check_passes_on_a_destination_as_the_download_left_it(downloaded, capsys):
    exit_code, output = check(downloaded, capsys)

    assert exit_code == 0
    records = f"{downloaded / 'tt_dit_cache'} holds no file outside its records"
    assert output[0].startswith("complete: ") and output[1:] == [f"check: {records}"]


# What a server start that converts weights leaves in the cache destination.
VAE = "model/vae/mesh4x8_bf16"
HOST_FOLDER = f"{OWN[VARIANT]}/host_coords_r0-3_c0-7"
CONVERTED_AT_START = {
    "another-component": (
        {f"{VAE}/conv.weight.tensorbin": b"new", f"{VAE}/cache_dict.json": b""},
        [f"{VAE}: 2 file(s)"],
    ),
    "conversion-not-finished": (
        {f"{VAE}/conv.weight.tensorbin": b"new"},
        [f"{VAE}: 1 file(s)"],
    ),
    "folder-in-a-fetched-directory": (
        {f"{HOST_FOLDER}/a.tensorbin": b"new", f"{VAE}/conv.weight.tensorbin": b"new"},
        [f"{HOST_FOLDER}: 1 file(s)", f"{VAE}: 1 file(s)"],
    ),
}


@pytest.mark.parametrize(
    "written, listed", CONVERTED_AT_START.values(), ids=CONVERTED_AT_START.keys()
)
def test_check_fails_on_weights_a_server_start_converted(
    downloaded, capsys, written, listed
):
    write_files(downloaded / "tt_dit_cache", written)

    exit_code, output = check(downloaded, capsys)

    assert exit_code == 1
    counted = f"not recorded: {len(written)} file(s) in {len(listed)} folder(s) of"
    assert output[0].startswith("complete: ") and output[1].startswith(counted)
    assert output[2:] == listed


@pytest.mark.parametrize(
    "path, content, reason",
    CHANGES_AFTER_A_DOWNLOAD.values(),
    ids=CHANGES_AFTER_A_DOWNLOAD.keys(),
)
def test_check_fails_on_a_fetched_file_that_changed_and_repairs_nothing(
    downloaded, capsys, path, content, reason
):
    (downloaded / path).unlink()
    if content:
        (downloaded / path).write_bytes(content)

    exit_code, output = check(downloaded, capsys)

    assert exit_code == 1
    assert output[0].startswith("not as recorded: ") and output[0].endswith(reason)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can list any folder")
def test_check_fails_on_a_folder_it_cannot_list(downloaded, capsys):
    """The server user wrote it; what it holds cannot be counted."""
    written = {f"{VAE}/conv.weight.tensorbin": b"new", f"{VAE}/cache_dict.json": b""}
    locked = write_files(downloaded / "tt_dit_cache", written) / VAE
    locked.chmod(0)
    try:
        assert download(downloaded, options=["--check"]) == 1
    finally:
        locked.chmod(0o755)

    assert (
        capsys.readouterr().err == f"error: cannot read {locked}: Permission denied\n"
    )


def test_check_needs_the_record_of_every_variant_in_the_destination(
    hub, cache_dir, tmp_path, capsys
):
    assert main(upload_argv(cache_dir, SIBLING)) == 0
    dest = tmp_path / "deployment"
    assert download(dest) == 0
    assert download(dest, SIBLING) == 0
    capsys.readouterr()

    exit_code, output = check(dest, capsys, SIBLING)

    assert exit_code == 1 and output[2:] == [f"{OWN[VARIANT]}: 3 file(s)"]
    assert download(dest) == 0
    assert check(dest, capsys)[0] == 0
    assert check(dest, capsys, SIBLING)[0] == 0


WEIGHTS = {"repo": WEIGHTS_REPO, "variant": VARIANT, "tag": "t", "commit": "1" * 40}
RELEASE_OPTIONS = {
    "--image": BASE_IMAGE,
    "--image-digest": "sha256:2222",
    "--tt-metal-sha": "aaa",
    "--server-sha": "bbb",
    "--model": "example-model",
    "--device": "galaxy",
}


def write_release(tmp_path, options=(), weights=WEIGHTS, kernel=KERNEL_MANIFEST):
    """The release file written for the fixtures; options replace or add option values."""
    kernel_manifest = tmp_path / "kernel_cache_manifest.json"
    kernel_manifest.write_text(json.dumps(kernel))
    out = tmp_path / "release.json"
    argv = ["release-file", "--base-image", BASE_IMAGE, "--out", str(out)]
    argv += ["--kernel-manifest", str(kernel_manifest)]
    if weights:
        weights_manifest = tmp_path / "tt_weights_manifest.json"
        weights_manifest.write_text(json.dumps({"schema_version": 1, **weights}))
        argv += ["--weights-manifest", str(weights_manifest)]
    for name, value in {**RELEASE_OPTIONS, **dict(options)}.items():
        argv += [name, value]
    assert main(argv) == 0
    return json.loads(out.read_text())


def test_release_file_names_image_kernel_cache_and_weights(tmp_path):
    release = write_release(tmp_path)

    assert release["tt_weights"] == WEIGHTS
    assert release["image"] == {"reference": BASE_IMAGE, "digest": "sha256:2222"}
    kernel_cache_env = {"TT_METAL_CACHE": KERNEL_CACHE_CONTAINER_DIR, **SET_VARIABLES}
    assert release["kernel_cache"]["env"] == kernel_cache_env
    assert write_release(tmp_path, weights=None)["tt_weights"] is None


@pytest.mark.parametrize("outcome", ["success", "failure", None])
def test_release_file_records_the_tests_outcome(tmp_path, outcome):
    options = {"--tests-outcome": outcome} if outcome else {}

    assert write_release(tmp_path, options)["tests_outcome"] == outcome


def test_release_file_refuses_another_tests_outcome(tmp_path, capsys):
    with pytest.raises(SystemExit) as refused:
        write_release(tmp_path, {"--tests-outcome": "cancelled"})

    assert refused.value.code == 2
    assert "--tests-outcome: invalid choice: 'cancelled'" in capsys.readouterr().err
    assert not (tmp_path / "release.json").exists()


def test_a_manifest_with_another_kernel_cache_path_is_refused(
    docker, kernel_cache, tmp_path, capsys
):
    """The image holds the cache at one path; build-image and release-file read the manifest."""
    manifest = {**KERNEL_MANIFEST, "kernel_cache_path": "/tmp/tt_metal_kernel_cache"}
    build_image = build_image_argv(kernel_cache, tmp_path, manifest)
    out = tmp_path / "release.json"
    release = ["release-file", "--base-image", BASE_IMAGE, "--out", str(out)]
    release += ["--kernel-manifest", build_image[build_image.index("--manifest") + 1]]
    for name, value in RELEASE_OPTIONS.items():
        release += [name, value]

    for argv in (build_image, release):
        assert main(argv) == 1
        error = capsys.readouterr().err
        assert "names the kernel cache path /tmp/tt_metal_kernel_cache" in error
        assert KERNEL_CACHE_CONTAINER_DIR in error
    assert docker.commands == [] and not out.exists()


WATCHED = {**KERNEL_MANIFEST["build_key_env"], "TT_METAL_WATCHER": "10"}
RELEASE_CHANGES = {
    "run-url": ({"options": {"--run-url": "https://ci.example/run/2"}}, True),
    "warm-ready-seconds": ({"options": {"--warm-ready-seconds": "301.5"}}, True),
    "image-reference": ({"options": {"--image": f"{BASE_IMAGE}-again"}}, True),
    "tests-outcome": ({"options": {"--tests-outcome": "failure"}}, True),
    "weights-tag": ({"weights": {**WEIGHTS, "tag": "u"}}, True),
    "kernel-cache-size": ({"kernel": {**KERNEL_MANIFEST, "files": 4}}, True),
    "image-digest": ({"options": {"--image-digest": "sha256:3333"}}, False),
    "tt-metal-sha": ({"options": {"--tt-metal-sha": "ccc"}}, False),
    "server-sha": ({"options": {"--server-sha": "ccc"}}, False),
    "model": ({"options": {"--model": "another-model"}}, False),
    "device": ({"options": {"--device": "galaxy_quad"}}, False),
    "weights-commit": ({"weights": {**WEIGHTS, "commit": "2" * 40}}, False),
    "no-weights": ({"weights": None}, False),
    "kernel-cache-variable": (
        {"kernel": {**KERNEL_MANIFEST, "build_key_env": WATCHED}},
        False,
    ),
}


@pytest.mark.parametrize(
    "change, same_hash", RELEASE_CHANGES.values(), ids=RELEASE_CHANGES.keys()
)
def test_release_hash_changes_only_with_what_is_deployed(
    tmp_path, monkeypatch, change, same_hash
):
    first = write_release(tmp_path)
    monkeypatch.setattr(prebuilt_artifacts, "utc_now", lambda: "2000-01-01T00:00:00Z")

    second = write_release(tmp_path, **change)

    assert second["created_utc"] != first["created_utc"]
    assert (second["release_hash"] == first["release_hash"]) is same_hash


BAKED_IMAGE = "registry.example/media-server:1.0-aaa-bbb-1-kernels"
IDENTITY = {
    name: RELEASE_OPTIONS[name]
    for name in ("--model", "--device", "--tt-metal-sha", "--server-sha")
}
LABELS = {
    "com.tenstorrent.prebuilt.model": "example-model",
    "com.tenstorrent.prebuilt.device": "galaxy",
    "com.tenstorrent.prebuilt.tt-metal-sha": "aaa",
    "com.tenstorrent.prebuilt.server-sha": "bbb",
}
WEIGHTS_LABELS = {
    "com.tenstorrent.prebuilt.weights-repo": WEIGHTS_REPO,
    "com.tenstorrent.prebuilt.weights-variant": VARIANT,
    "com.tenstorrent.prebuilt.weights-tag": "t",
}
WEIGHTS_MANIFEST = {"schema_version": 1, **WEIGHTS}


def bake(kernel_cache, tmp_path, options=IDENTITY, weights=WEIGHTS_MANIFEST):
    """Exit code of a build-image of BAKED_IMAGE with these options and this weights manifest."""
    argv = build_image_argv(kernel_cache, tmp_path, tag=BAKED_IMAGE)
    for name, value in options.items():
        argv += [name, value]
    if weights:
        weights_manifest = tmp_path / "out.json"
        weights_manifest.write_text(json.dumps(weights))
        argv += ["--weights-manifest", str(weights_manifest)]
    return main(argv)


BUILD_IMAGE_REFUSED = {
    "one-of-the-four": (
        {"--model": "example-model"},
        None,
        "missing or empty: --device, --tt-metal-sha, --server-sha\n",
    ),
    "an-empty-value": (
        {**IDENTITY, "--device": " "},
        None,
        "missing or empty: --device\n",
    ),
    "weights-alone": (
        {},
        WEIGHTS_MANIFEST,
        "missing or empty: --model, --device, --tt-metal-sha, --server-sha\n",
    ),
    "weights-of-no-published-version": (
        IDENTITY,
        {"schema_version": 1, "repo": WEIGHTS_REPO, "variant": VARIANT},
        "is not a manifest this command reads: no tag, commit\n",
    ),
}


@pytest.mark.parametrize(
    "options, weights, error",
    BUILD_IMAGE_REFUSED.values(),
    ids=BUILD_IMAGE_REFUSED.keys(),
)
def test_build_image_refuses_a_part_of_the_identity(
    docker, kernel_cache, tmp_path, capsys, options, weights, error
):
    assert bake(kernel_cache, tmp_path, options, weights) == 1

    assert capsys.readouterr().err.endswith(error)
    assert docker.commands == []


def image_info(tmp_path, extract=True):
    """Exit code of image-info for BAKED_IMAGE and the JSON it wrote, None when it wrote none."""
    out = tmp_path / "image_info.json"
    argv = ["image-info", "--image", BAKED_IMAGE, "--out", str(out)]
    if extract:
        argv += ["--extract-dir", str(tmp_path / "from_image")]
    return main(argv), json.loads(out.read_text()) if out.exists() else None


@pytest.mark.parametrize(
    "weights", [WEIGHTS_MANIFEST, None], ids=["with-weights", "image-only"]
)
def test_image_info_reads_back_what_build_image_was_given(
    docker, kernel_cache, tmp_path, weights
):
    assert bake(kernel_cache, tmp_path, weights=weights) == 0
    assert docker.image_labels == {**LABELS, **(WEIGHTS_LABELS if weights else {})}
    copy_line = "COPY --chmod=644 tt_weights_manifest.json "
    dockerfile = docker.build_context["Dockerfile"].decode().splitlines()
    assert (copy_line + WEIGHTS_MANIFEST_CONTAINER_PATH in dockerfile) is bool(weights)
    docker.commands.clear()

    exit_code, info = image_info(tmp_path)

    folder = tmp_path / "from_image"
    copied = [folder / "kernel_cache_manifest.json"]
    copied += [folder / "tt_weights_manifest.json"] if weights else []
    assert exit_code == 0
    assert info == {
        "image": BAKED_IMAGE,
        "model": "example-model",
        "device": "galaxy",
        "tt_metal_sha": "aaa",
        "server_sha": "bbb",
        "tt_weights": weights and WEIGHTS,
        "kernel_cache_path": KERNEL_CACHE_CONTAINER_DIR,
        "kernel_manifest": str(copied[0]),
        "weights_manifest": str(copied[1]) if weights else None,
    }
    assert [json.loads(path.read_text()) for path in copied] == [
        KERNEL_MANIFEST,
        *([weights] if weights else []),
    ]
    assert sorted(folder.iterdir()) == copied
    in_image = [KERNEL_CACHE_MANIFEST_CONTAINER_PATH, WEIGHTS_MANIFEST_CONTAINER_PATH]
    assert docker.commands[2:] == [
        ["docker", "create", BAKED_IMAGE],
        *(
            ["docker", "cp", f"c0ffee:{source}", str(target)]
            for source, target in zip(in_image, copied)
        ),
        ["docker", "rm", "c0ffee"],
    ]


def test_image_info_without_an_extract_dir_creates_no_container(
    docker, kernel_cache, tmp_path
):
    assert bake(kernel_cache, tmp_path) == 0
    docker.commands.clear()

    exit_code, info = image_info(tmp_path, extract=False)

    assert (exit_code, info["tt_weights"]) == (0, {**WEIGHTS, "commit": None})
    assert (info["kernel_manifest"], info["weights_manifest"]) == (None, None)
    assert [command[1] for command in docker.commands] == ["image", "image"]


IMAGES_REFUSED = {
    "no-kernel-cache": (
        lambda docker: docker.image_env.clear(),
        "holds no baked kernel cache: its TT_METAL_CACHE is not set, not "
        f"{KERNEL_CACHE_CONTAINER_DIR}\n",
    ),
    "kernel-cache-at-another-path": (
        lambda docker: docker.image_env.append("TT_METAL_CACHE=/tmp/kernels"),
        "holds no baked kernel cache: its TT_METAL_CACHE is /tmp/kernels, not "
        f"{KERNEL_CACHE_CONTAINER_DIR}\n",
    ),
    "built-without-the-identity": (
        lambda docker: docker.image_labels.clear(),
        f"it has no label {', '.join(LABELS)}. kernel-cache build-image sets "
        "them when it gets --model, --device, --tt-metal-sha and --server-sha.\n",
    ),
    "a-weights-label-missing": (
        lambda docker: docker.image_labels.pop("com.tenstorrent.prebuilt.weights-tag"),
        "it has no label com.tenstorrent.prebuilt.weights-tag. kernel-cache "
        "build-image sets them when it gets --model, --device, --tt-metal-sha "
        "and --server-sha.\n",
    ),
    "labels-of-other-weights": (
        lambda docker: docker.image_labels.update(
            {"com.tenstorrent.prebuilt.weights-tag": "u"}
        ),
        "name other weights than its weights manifest, copied to "
        "{folder}/tt_weights_manifest.json\n",
    ),
    "no-weights-manifest-in-the-image": (
        lambda docker: docker.image_files.pop(WEIGHTS_MANIFEST_CONTAINER_PATH),
        f"docker cp c0ffee:{WEIGHTS_MANIFEST_CONTAINER_PATH} "
        "{folder}/tt_weights_manifest.json failed: no such file\n",
    ),
    "another-file-as-kernel-manifest": (
        lambda docker: docker.image_files.update(
            {KERNEL_CACHE_MANIFEST_CONTAINER_PATH: b"{}"}
        ),
        "{folder}/kernel_cache_manifest.json is not a manifest this command "
        "reads: no base_image, kernel_cache_path, build_keys, kernel_hash_dirs, "
        "files, bytes, build_key_env\n",
    ),
}


@pytest.mark.parametrize(
    "change, error", IMAGES_REFUSED.values(), ids=IMAGES_REFUSED.keys()
)
def test_image_info_refuses_an_image_that_does_not_describe_itself(
    docker, kernel_cache, tmp_path, capsys, change, error
):
    assert bake(kernel_cache, tmp_path) == 0
    change(docker)
    docker.commands.clear()

    exit_code, info = image_info(tmp_path)

    assert (exit_code, info) == (1, None)
    error = error.format(folder=tmp_path / "from_image")
    assert capsys.readouterr().err.endswith(error)
    created = ["docker", "create", BAKED_IMAGE] in docker.commands
    assert (docker.commands[-1] == ["docker", "rm", "c0ffee"]) is created


def test_release_file_takes_the_manifests_image_info_copied(
    docker, kernel_cache, tmp_path, capsys
):
    """A job that got the image reference alone names no base image."""
    assert bake(kernel_cache, tmp_path) == 0
    _, info = image_info(tmp_path)
    out = tmp_path / "from_image" / "release.json"
    argv = ["release-file", "--image", BAKED_IMAGE, "--image-digest", "sha256:2222"]
    argv += ["--kernel-manifest", info["kernel_manifest"]]
    argv += ["--weights-manifest", info["weights_manifest"], "--out", str(out)]
    for name in ("model", "device", "tt_metal_sha", "server_sha"):
        argv += [f"--{name.replace('_', '-')}", info[name]]

    assert main(argv) == 0
    assert main(argv + ["--base-image", BAKED_IMAGE]) == 1

    refused = f"was made for base image {BASE_IMAGE}, not {BAKED_IMAGE}\n"
    assert capsys.readouterr().err.endswith(refused)
    release = json.loads(out.read_text())
    assert release["tt_weights"] == WEIGHTS
    in_one_job = write_release(tmp_path, {"--image": BAKED_IMAGE})
    assert release["release_hash"] == in_one_job["release_hash"]


HEAD, TT_METAL_SHA = "b" * 40, "a" * 40
LOCAL_IMAGE = "local-only.invalid/media-server:1.0-aaa-bbb-1"
RELEASED = "registry.example/released/media-server:1.0"
DIGEST = "sha256:" + "d" * 64
SERVER_SECRETS = {"JWT_SECRET": "jwt_secret", "HF_TOKEN": "hf_read_secret"}
UPLOAD_TOKEN = "hf_write_secret"
PUBLISHED_REPO = "example-org/Example-Model-tt-weights"
PUBLISHED_TAG = f"{VARIANT}_src-c0ffee12_mesh4x8_ttm-aaaaaaaa"
# The model's folder of the host volume, as run.py names it for the tag of BASE_IMAGE.
VOLUME_FOLDER = "volume/volume_id_tt_transformers-Example-Model-One-v1.0.0"
# The clock of a build, and the seconds from docker run to ready of its two starts.
NOW, CAPTURE_SECONDS, CHECK_SECONDS = 1_000_001_000, 900, 300


class FakeHost(FakeDocker):
    """FakeDocker with what build runs around the bake: git, run.py and the server container.

    Images have an id per reference: a build makes one for its --tag. run.py
    starts the image it is given as one container and writes a runtime model
    spec, the captured files into the kernel cache folder it is given, and two
    server logs, as a start that was retried does: the first holds the first
    of the `compiled` kernels of the image, or all of them for a baked image.
    `exit_codes` is what run.py returns for an image. `leaks` lists the
    commands that could see the upload token in the environment.
    """

    def __init__(self, root):
        super().__init__()
        self.root, self.starts, self.running, self.pushed = root, [], {}, []
        self.image_env = [f"TT_METAL_COMMIT_SHA_OR_TAG={TT_METAL_SHA}"]
        self.image_ids, self.registry_env = {BASE_IMAGE: "sha256:base"}, None
        self.local, self.baked_by_another_job, self.leaks = True, False, []
        self.push_failures, self.digest, self.repo_digests = 0, DIGEST, []
        self.compiled, self.exit_codes = {BASE_IMAGE: 2, LOCAL_IMAGE: 0}, {}
        self.containers, self.writes_logs, self.sleeps = 1, True, []
        self.started_as = {}

    def __call__(self, command, capture_output=False, text=False, env=None, cwd=None):
        seen = os.environ if env is None else env
        if "HF_TT_WEIGHTS_TOKEN" in seen or UPLOAD_TOKEN in seen.values():
            self.leaks.append(command)
        if command[0] == "git":
            return SimpleNamespace(returncode=0, stdout=f"{HEAD}\n", stderr="")
        if command[0] != "docker":
            return self.run_py(command, env)
        verb, stdout, refused = command[1], None, False
        if verb == self.failing:
            pass
        elif verb == "image" and not self.local:
            refused = True
        elif verb == "pull":
            self.local = True
            self.image_env = self.registry_env or self.image_env
        elif verb == "ps":
            stdout = "\n".join(self.running)
        elif verb == "inspect":
            stdout = json.dumps([self.running[name] for name in command[2:]])
        elif verb == "stop":
            del self.running[command[2]]
        elif verb == "build":
            tag = command[command.index("--tag") + 1]
            self.image_ids[tag] = f"sha256:baked-as-{tag}"
        elif verb == "tag":
            self.image_ids[command[3]] = command[2]
        elif "{{.Id}}" in command:
            stdout, refused = (
                self.image_ids.get(command[-1]),
                command[-1] not in self.image_ids,
            )
        elif verb == "push" and self.push_failures:
            self.push_failures, refused = self.push_failures - 1, True
        elif verb == "push":
            self.pushed.append((command[2], self.image_ids[command[2]]))
            if self.digest:
                repository = command[2].rpartition(":")[0]
                self.repo_digests.append(f"{repository}@{self.digest}")
        elif "{{json .RepoDigests}}" in command:
            stdout = json.dumps(self.repo_digests)
        if stdout is None and not refused:
            return super().__call__(command, capture_output, text, env)
        self.commands.append(command)
        if refused:
            return SimpleNamespace(returncode=1, stdout="", stderr="daemon said no\n")
        return SimpleNamespace(returncode=0, stdout=f"{stdout}\n", stderr="")

    def run_py(self, command, env):
        option = dict(zip(command, command[1:])).get
        image, cache = option("--override-docker-image"), option("--kernel-cache-dir")
        dotenv = prebuilt_artifacts.DOTENV
        start = SimpleNamespace(command=command, env=env, image=image)
        start.dotenv, start.dotenv_mode = dotenv.read_text(), dotenv.stat().st_mode
        self.starts.append(start)
        number, compiled = len(self.starts), self.compiled[image]
        in_first = compiled if cache is None else min(compiled, 1)
        loads = [f"INFO | loading cache at '{CONTAINER_CACHE}/{SHARED}'."]
        loads.append(f"INFO | Writing cache to '{CONTAINER_CACHE}/{OWN[VARIANT]}'.")
        attempts = [
            compile_lines(range(in_first)) + ["info | the first attempt stalled"],
            compile_lines(range(in_first, compiled)) + loads,
        ]
        written = {
            f"docker_server/media_{number}{letter}_server.log": "\n".join(
                lines
            ).encode()
            for letter, lines in zip("ab", attempts)
        }
        spec = f"runtime_model_specs/runtime_model_spec_{number}.json"
        written[spec] = model_spec(VARIANT)
        if self.writes_logs:
            write_files(self.root / "workflow_logs", written)
        if cache:
            write_files(Path(cache), {**IMAGE_FILES, **NOT_IMAGE_FILES})
        if self.baked_by_another_job:
            self.image_env.append("TT_METAL_CACHE=/kernels")
        started = NOW - (CAPTURE_SECONDS if cache else CHECK_SECONDS)
        started = datetime.fromtimestamp(started, timezone.utc)
        for index in range(self.containers):
            self.running[f"tt-inference-server-{number}-{index}"] = {
                "Image": self.started_as.get(image, self.image_ids[image]),
                "State": {"StartedAt": f"{started:%Y-%m-%dT%H:%M:%S}.123456789Z"},
            }
        return SimpleNamespace(returncode=self.exit_codes.get(image, 0))


@pytest.fixture
def host(tmp_path, monkeypatch, made_up_catalog, empty_hub, cache_dir):
    """A host a build runs on: docker, a checkout, run.py, the secrets and a volume the server filled.

    `tokens` lists the token of every Hub client the build made.
    """
    fake = FakeHost(tmp_path)
    fake.hub, fake.tokens = empty_hub, []

    def hub_client(token=None):
        fake.tokens.append(token)
        return empty_hub

    monkeypatch.setattr(prebuilt_artifacts, "hugging_face_api", hub_client)
    monkeypatch.setattr(prebuilt_artifacts.subprocess, "run", fake)
    monkeypatch.setattr(prebuilt_artifacts.time, "time", lambda: float(NOW))
    monkeypatch.setattr(prebuilt_artifacts.time, "sleep", fake.sleeps.append)
    (tmp_path / "checkout").mkdir()
    monkeypatch.setattr(prebuilt_artifacts, "DOTENV", tmp_path / "checkout" / ".env")
    monkeypatch.setenv("CACHE_ROOT", str(tmp_path))
    # model-info sets it for --dev-mode; set here, it is unset again after the test.
    monkeypatch.setenv("MODEL_SPECS_ENV", "dev")
    for name, value in SERVER_SECRETS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("HF_TT_WEIGHTS_TOKEN", UPLOAD_TOKEN)
    # build sets it for the upload; set and unset here, it is unset again after the test.
    monkeypatch.setenv("HF_XET_HIGH_PERFORMANCE", "0")
    monkeypatch.delenv("HF_XET_HIGH_PERFORMANCE")
    folder = tmp_path / VOLUME_FOLDER
    shutil.copytree(cache_dir, folder / "tt_dit_cache")
    write_checkpoint(folder / "weights" / "Example-Model-One", VARIANT)
    return fake


def build_argv(tmp_path, **options):
    """build arguments for the fixtures; an option given here replaces its value, None leaves it out, True is a flag."""
    values = {
        "--model": MODEL,
        "--device": DEVICE,
        "--base-image": BASE_IMAGE,
        "--server-sha": HEAD,
        "--host-volume": str(tmp_path / "volume"),
        "--tt-weights-repo": "auto",
        "--tt-weights-org": "example-org",
        "--out-dir": str(tmp_path / "out"),
        "--run-url": "https://ci.example/run/1",
    }
    for name, value in options.items():
        values[f"--{name.replace('_', '-')}"] = value
    argv = ["build", "--dev-mode"]
    for name, value in values.items():
        if value is not None:
            argv += [name] if value is True else [name, value]
    return argv


def verbs(host):
    return [command[1] for command in host.commands]


def run_py_command(tmp_path, image, *options):
    """The run.py command of a start of build_argv from an image."""
    command = [sys.executable, str(prebuilt_artifacts.RUN_PY), "--model", MODEL]
    command += ["--workflow", "server", "--device", DEVICE, "--docker-server"]
    command += ["--dev-mode", *options, "--override-docker-image", image]
    return command + ["--host-volume", str(tmp_path / "volume")]


def assert_nothing_is_left(host, tmp_path):
    """No secrets file, no running server, no work folder, and no process that saw the upload token."""
    work = tmp_path.resolve() / "out" / "work"
    assert not prebuilt_artifacts.DOTENV.exists() and host.running == {}
    assert not work.exists() and host.leaks == []
    if host.starts:
        chown = ["docker", "run", "--rm", "--network", "none", "--user", "0:0"]
        chown += ["--entrypoint", "chown", "--volume", f"{work}/kernel_cache:/captured"]
        chown += [BASE_IMAGE, "-hR", f"{os.getuid()}:{os.getgid()}", "/captured"]
        assert chown in host.commands
    for start in host.starts:
        assert UPLOAD_TOKEN not in start.dotenv
        assert stat.S_IMODE(start.dotenv_mode) == 0o600
        assert start.env["HF_TOKEN"] == SERVER_SECRETS["HF_TOKEN"]
    assert os.environ["HF_TOKEN"] == SERVER_SECRETS["HF_TOKEN"]
    assert "HF_TT_WEIGHTS_TOKEN" not in os.environ


def build_out(tmp_path):
    """The files of --out-dir after a build, parsed, by name."""
    files = sorted((tmp_path / "out").iterdir())
    return {path.name: json.loads(path.read_text()) for path in files}


def test_build_publishes_the_weights_then_bakes_checks_and_pushes_the_image(
    host, tmp_path, capsys
):
    assert main(build_argv(tmp_path)) == 0

    out = build_out(tmp_path)
    record, kernel, weights = (
        out.pop("build_record.json"),
        out.pop("kernel_cache_manifest.json"),
        out.pop("tt_weights_manifest.json"),
    )
    assert out == {} and record.pop("created_utc").endswith("Z")
    published = {"repo": PUBLISHED_REPO, "variant": VARIANT, "tag": PUBLISHED_TAG}
    assert record == {
        "schema_version": 1,
        "model": MODEL,
        "device": DEVICE,
        "image": {"reference": BASE_IMAGE, "digest": DIGEST, "pushed": True},
        "tt_metal_sha": TT_METAL_SHA,
        "server_sha": HEAD,
        "tt_weights": {**published, "commit": host.hub.head, "uploaded": True},
        "kernel_cache": {
            "build_keys": ["tt-metal-cache4242"],
            "kernel_hash_dirs": 2,
            "files": 3,
            "bytes": 14,
        },
        "warm_ready_seconds": CHECK_SECONDS,
        "run_url": "https://ci.example/run/1",
    }
    assert set(host.hub.tags) == {PUBLISHED_TAG} and host.tokens == [UPLOAD_TOKEN]
    # The kernels of both attempts of the capture start, and what its .env set.
    assert kernel["compiled_kernels_in_log"] == 2
    assert kernel["build_key_env"]["TT_METAL_INSPECTOR"] == "0"

    capture, check = host.starts
    cache = str(tmp_path.resolve() / "out" / "work" / "kernel_cache")
    captured = run_py_command(tmp_path, BASE_IMAGE)
    assert capture.command == [*captured, "--kernel-cache-dir", cache]
    assert check.command == [
        *run_py_command(tmp_path, LOCAL_IMAGE),
        "--no-source-mounts",
    ]
    secrets = "JWT_SECRET=jwt_secret\nHF_TOKEN=hf_read_secret\n"
    assert (
        capture.dotenv
        == f"{secrets}TORCH_HOME=/tmp/torch-cache\nTT_METAL_INSPECTOR=0\n"
    )
    assert check.dotenv == f"{secrets}TORCH_HOME=/tmp/torch-cache\n"
    assert capture.env["TT_SERVER_BOOT_ATTEMPTS"] == "2"

    # The upload came before the bake: the image names the weights.
    assert host.image_labels == {
        "com.tenstorrent.prebuilt.model": MODEL,
        "com.tenstorrent.prebuilt.device": DEVICE,
        "com.tenstorrent.prebuilt.tt-metal-sha": TT_METAL_SHA,
        "com.tenstorrent.prebuilt.server-sha": HEAD,
        "com.tenstorrent.prebuilt.weights-repo": PUBLISHED_REPO,
        "com.tenstorrent.prebuilt.weights-variant": VARIANT,
        "com.tenstorrent.prebuilt.weights-tag": PUBLISHED_TAG,
    }
    assert json.loads(host.build_context["tt_weights_manifest.json"]) == weights
    assert verbs(host) == (
        ["buildx", "ps", "image"]
        + ["ps", "inspect", "stop", "run", "image", "image"]
        + ["image", "build", "image", "image"]
        + ["ps", "inspect", "stop"]
        + ["tag", "push", "image", "image"]
    )
    # What was pushed is the image the bake made under the local-only name.
    assert host.pushed == [(BASE_IMAGE, f"sha256:baked-as-{LOCAL_IMAGE}")]
    assert host.commands[-1] == ["docker", "image", "rm", LOCAL_IMAGE]
    assert_nothing_is_left(host, tmp_path)
    assert capsys.readouterr().out.endswith(
        f"weights: {PUBLISHED_REPO} at tag {PUBLISHED_TAG}\n"
        f"image: registry.example/media-server@{DIGEST}\n"
    )


def test_build_without_a_weights_repo_bakes_and_pushes_the_image_only(
    host, tmp_path, monkeypatch, capsys
):
    """It needs no upload token; it pulls a base image docker does not hold and retries the push."""
    monkeypatch.delenv("HF_TT_WEIGHTS_TOKEN")
    host.local, host.push_failures = False, 2
    argv = build_argv(tmp_path, tt_weights_repo="none", server_sha=HEAD[:7])

    assert main(argv + ["--push-as", RELEASED, "--ci-mode", "--device-id", "3"]) == 0

    out = build_out(tmp_path)
    assert sorted(out) == ["build_record.json", "kernel_cache_manifest.json"]
    record = out["build_record.json"]
    assert (record["tt_weights"], record["server_sha"]) == (None, HEAD)
    pushed = {"reference": RELEASED, "digest": DIGEST, "pushed": True}
    assert record["image"] == pushed
    assert (host.tokens, host.hub.head, len(host.image_labels)) == ([], "0", 4)
    assert ["docker", "pull", BASE_IMAGE] in host.commands
    options = ["--ci-mode", "--device-id", "3"]
    cache = str(tmp_path.resolve() / "out" / "work" / "kernel_cache")
    assert [start.command for start in host.starts] == [
        run_py_command(tmp_path, BASE_IMAGE, *options) + ["--kernel-cache-dir", cache],
        run_py_command(tmp_path, LOCAL_IMAGE, *options) + ["--no-source-mounts"],
    ]
    assert [reference for reference, _ in host.pushed] == [RELEASED]
    assert host.sleeps == [60, 60]
    assert_nothing_is_left(host, tmp_path)
    assert capsys.readouterr().out.endswith(
        "weights: not published\n"
        "image: registry.example/released/media-server@" + DIGEST + "\n"
    )


def test_build_with_no_push_keeps_the_checked_image_local(host, tmp_path, capsys):
    """A trial on a machine that cannot write to the registry."""
    argv = build_argv(tmp_path, tt_weights_repo="none", no_push=True)

    assert main(argv + ["--push-as", RELEASED]) == 0

    record = build_out(tmp_path)["build_record.json"]
    kept = {"reference": RELEASED, "digest": None, "pushed": False}
    assert (record["image"], record["warm_ready_seconds"]) == (kept, CHECK_SECONDS)
    assert verbs(host)[-2:] == ["tag", "image"] and "push" not in verbs(host)
    assert host.image_ids[RELEASED] == f"sha256:baked-as-{LOCAL_IMAGE}"
    assert host.image_ids[BASE_IMAGE] == "sha256:base" and host.hub.head == "0"
    assert_nothing_is_left(host, tmp_path)
    assert capsys.readouterr().out.endswith(
        f"weights: not published\nimage: {RELEASED}, kept local and not pushed\n"
    )


def test_build_takes_the_image_as_built_when_the_local_tag_is_on_a_baked_one(
    host, tmp_path
):
    """An earlier build tagged its baked image and did not push it; the registry holds the image as built."""
    host.registry_env = list(host.image_env)
    host.image_env = [*host.image_env, "TT_METAL_CACHE=/kernels"]

    assert main(build_argv(tmp_path, tt_weights_repo="none")) == 0

    assert verbs(host)[:4] == ["buildx", "ps", "image", "pull"]


def test_build_passes_the_options_of_the_upload(
    host, cache_dir, tmp_path, monkeypatch, capsys
):
    """The upload names them in its refusals: a build has to take them."""
    assert main(upload_argv(cache_dir, SIBLING)) == 0
    shared = (
        tmp_path / VOLUME_FOLDER / "tt_dit_cache" / SHARED / "embed.weight.tensorbin"
    )
    shared.write_bytes(b"converted by another tt-metal commit")
    before = (host.hub.head, dict(host.hub.tags))

    assert main(build_argv(tmp_path)) == 1

    assert "--replace-shared replaces them" in capsys.readouterr().err
    assert (host.hub.head, host.hub.tags) == before and "build" not in verbs(host)
    monkeypatch.setenv("HF_TT_WEIGHTS_TOKEN", UPLOAD_TOKEN)
    argv = build_argv(tmp_path, replace_shared=True, source_revision="f" * 9)
    assert main(argv) == 0

    tag = f"{VARIANT}_src-ffffffff_mesh4x8_ttm-aaaaaaaa"
    assert build_out(tmp_path)["build_record.json"]["tt_weights"]["tag"] == tag
    assert f"manifests/{SIBLING}.json" not in host.hub.files()


def set_host(**attributes):
    return lambda host, monkeypatch: vars(host).update(attributes)


def unset(name):
    return lambda host, monkeypatch: monkeypatch.delenv(name)


def as_built(host, monkeypatch):
    pass


def token_the_hub_refuses(host, monkeypatch):
    def whoami():
        raise ValueError("401 Unauthorized\nInvalid user token.")

    host.hub.whoami = whoami


BUILDS_REFUSED = {
    "no-buildx": (
        set_host(failing="buildx"),
        {},
        "the bake needs the docker buildx plugin",
    ),
    "base-image-nowhere": (
        set_host(local=False, failing="pull"),
        {},
        f"{BASE_IMAGE} is not a local image and cannot be pulled",
    ),
    "base-image-of-a-tt-metal-tag": (
        set_host(image_env=["TT_METAL_COMMIT_SHA_OR_TAG=v1.2.3"]),
        {},
        "is not built from an exact tt-metal commit: its "
        "TT_METAL_COMMIT_SHA_OR_TAG is 'v1.2.3'",
    ),
    "base-image-without-a-tag": (
        as_built,
        {"base_image": "registry.example:5000/media-server"},
        "'registry.example:5000/media-server' is not an image reference with a tag",
    ),
    "push-as-a-digest": (
        as_built,
        {"push_as": f"registry.example/media-server@{DIGEST}"},
        "is not an image reference with a tag",
    ),
    "checkout-at-another-commit": (
        as_built,
        {"server_sha": "c" * 40},
        f"--server-sha {'c' * 40} is not the commit of this checkout, {HEAD}",
    ),
    "server-sha-of-six-characters": (
        as_built,
        {"server_sha": HEAD[:6]},
        f"--server-sha {HEAD[:6]} is not the commit of this checkout, {HEAD}",
    ),
    "model-without-the-metadata": (
        as_built,
        {"model": MODEL_TWO},
        "has no metadata.prebuilt_artifacts",
    ),
    "weights-repo-without-the-upload-token": (
        unset("HF_TT_WEIGHTS_TOKEN"),
        {},
        "needs the upload token in HF_TT_WEIGHTS_TOKEN",
    ),
    "upload-token-the-hub-refuses": (
        token_the_hub_refuses,
        {},
        "the Hub does not take the upload token in HF_TT_WEIGHTS_TOKEN: "
        "401 Unauthorized\n",
    ),
    "weights-repo-that-is-no-repo-id": (
        as_built,
        {"tt_weights_repo": "weights"},
        "a Hugging Face repo id (ORG/NAME), got 'weights'",
    ),
    "auto-with-an-org-that-gives-no-repo-id": (
        as_built,
        {"tt_weights_org": "an org/of two"},
        "give the repo 'an org/of two/Example-Model-tt-weights', which is no "
        "Hugging Face repo id (ORG/NAME)",
    ),
    "auto-without-an-org": (
        as_built,
        {"tt_weights_org": None},
        "--tt-weights-repo auto needs the org in --tt-weights-org",
    ),
    "no-push-with-a-weights-repo": (
        as_built,
        {"no_push": True, "push_as": RELEASED},
        "--no-push goes with --tt-weights-repo none only",
    ),
    "no-push-without-push-as": (
        as_built,
        {"no_push": True, "tt_weights_repo": "none"},
        "--no-push needs --push-as, the reference the checked image gets",
    ),
    "no-secret-for-the-server": (
        unset("JWT_SECRET"),
        {},
        "JWT_SECRET must be in the environment",
    ),
    "server-already-running": (
        set_host(running={"tt-inference-server-0": {}}),
        {},
        "a server container is already running: tt-inference-server-0",
    ),
}


@pytest.mark.parametrize(
    "change, options, error", BUILDS_REFUSED.values(), ids=BUILDS_REFUSED.keys()
)
def test_build_refuses_before_it_starts_a_server(
    host, tmp_path, monkeypatch, capsys, change, options, error
):
    change(host, monkeypatch)
    running = dict(host.running)

    assert main(build_argv(tmp_path, **options)) == 1

    message = capsys.readouterr().err
    assert message.startswith("error: ") and message.count("\n") == 1
    assert error in message
    assert (host.starts, host.pushed, host.running) == ([], [], running)
    assert host.hub.head == "0" and "stop" not in verbs(host) and host.leaks == []
    assert not prebuilt_artifacts.DOTENV.exists() and not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "pull_fails, said",
    [
        (False, "also after a pull of its tag"),
        (True, "and its tag could not be pulled"),
    ],
    ids=["baked-in-the-registry-too", "pull-failed"],
)
def test_build_pulls_the_tag_before_it_refuses_a_baked_base_image(
    host, tmp_path, capsys, pull_fails, said
):
    host.image_env.append("TT_METAL_CACHE=/kernels")
    host.failing = "pull" if pull_fails else None

    assert main(build_argv(tmp_path)) == 1

    refused = f"error: {BASE_IMAGE} already holds a baked kernel cache, {said}; "
    assert capsys.readouterr().err.startswith(refused)
    assert verbs(host) == ["buildx", "ps", "image", "pull", "image"]
    assert host.starts == []


def test_build_leaves_an_env_file_it_did_not_write(host, tmp_path, capsys):
    prebuilt_artifacts.DOTENV.write_text("JWT_SECRET=of_a_developer\n")

    assert main(build_argv(tmp_path)) == 1

    assert "exists; build writes that file" in capsys.readouterr().err
    assert prebuilt_artifacts.DOTENV.read_text() == "JWT_SECRET=of_a_developer\n"
    assert (host.starts, host.commands) == ([], [])


def test_build_leaves_the_work_folder_of_a_build_that_was_killed(
    host, tmp_path, capsys
):
    """It is in --out-dir, where the caller finds it; its files can belong to the server user."""
    left = write_files(tmp_path / "out" / "work", {"kernel_cache/k.elf": b"elf"})

    assert main(build_argv(tmp_path)) == 1

    refused = f"error: {left.resolve()} exists: a build that did not end left it"
    assert capsys.readouterr().err.startswith(refused)
    assert tree(left) == {"kernel_cache/k.elf": b"elf"}
    assert (host.starts, host.commands) == ([], [])


def compiles(image, kernels):
    return lambda host, monkeypatch: host.compiled.update({image: kernels})


def without_the_converted_weights(host, monkeypatch):
    shutil.rmtree(host.root / VOLUME_FOLDER / "tt_dit_cache")


CONVERTED_WEIGHTS = f"{VOLUME_FOLDER}/tt_dit_cache"
# Per failing stage: the change, the error, the docker command that must not
# have run after it, what was pushed and whether the weights were published.
BUILD_STAGES_FAILING = {
    "capture-start": (
        set_host(exit_codes={BASE_IMAGE: 1}),
        f"run.py exited with 1: no server came up from {BASE_IMAGE}",
        "build",
        [],
        False,
    ),
    "capture-start-of-no-container": (
        set_host(containers=0),
        "expected one running server container after the start, got: none",
        "build",
        [],
        False,
    ),
    "capture-start-of-two-containers": (
        set_host(containers=2),
        "expected one running server container after the start, got: "
        "tt-inference-server-1-0, tt-inference-server-1-1",
        "build",
        [],
        False,
    ),
    "capture-start-without-a-log": (
        set_host(writes_logs=False),
        "the start left no server log or runtime model spec in",
        "build",
        [],
        False,
    ),
    "capture-without-a-compiled-kernel": (
        compiles(BASE_IMAGE, 0),
        f"from a warm one. Nothing was baked: {BASE_IMAGE} stays as built",
        "build",
        [],
        False,
    ),
    "base-image-baked-by-another-job-meanwhile": (
        set_host(baked_by_another_job=True),
        "another job pushed it under this tag. Nothing was baked",
        "build",
        [],
        False,
    ),
    "weights-not-on-the-volume": (
        without_the_converted_weights,
        f"{CONVERTED_WEIGHTS} is not a directory",
        "build",
        [],
        False,
    ),
    "upload-refused": (
        lambda host, monkeypatch: setattr(host.hub, "private", False),
        "exists and is not private",
        "build",
        [],
        False,
    ),
    "bake": (set_host(failing="build"), "docker build failed", "push", [], True),
    "check-start": (
        set_host(exit_codes={LOCAL_IMAGE: 1}),
        f"run.py exited with 1: no server came up from {LOCAL_IMAGE}",
        "push",
        [],
        True,
    ),
    "check-start-of-another-image": (
        set_host(started_as={LOCAL_IMAGE: "sha256:another"}),
        "the check start ran another image than the one built as "
        f"{LOCAL_IMAGE}; nothing was pushed",
        "push",
        [],
        True,
    ),
    "check-start-that-compiled-kernels": (
        compiles(LOCAL_IMAGE, 3),
        "the server compiled kernels when it started from the baked image, "
        "listed above; nothing was pushed",
        "push",
        [],
        True,
    ),
    "push": (
        set_host(failing="push"),
        f"docker push {BASE_IMAGE} failed 5 times",
        None,
        [],
        True,
    ),
    "push-that-recorded-no-digest": (
        set_host(digest=None),
        "docker recorded no digest of registry.example/media-server for "
        f"{BASE_IMAGE} after the push, got []",
        None,
        [BASE_IMAGE],
        True,
    ),
    "push-that-recorded-another-kind-of-digest": (
        set_host(digest="sha512:" + "d" * 128),
        f"after the push, got ['sha512:{'d' * 128}']",
        None,
        [BASE_IMAGE],
        True,
    ),
}


@pytest.mark.parametrize(
    "change, error, not_run, pushed, published",
    BUILD_STAGES_FAILING.values(),
    ids=BUILD_STAGES_FAILING.keys(),
)
def test_build_stops_at_the_stage_that_fails(
    host, tmp_path, monkeypatch, capsys, change, error, not_run, pushed, published
):
    change(host, monkeypatch)

    assert main(build_argv(tmp_path)) == 1

    output = capsys.readouterr()
    assert output.err.startswith("error: ") and output.err.count("\n") == 1
    assert error in output.err
    assert not_run not in verbs(host)
    assert [reference for reference, _ in host.pushed] == pushed
    assert "build_record.json" not in build_out(tmp_path)
    # The weights are published before the bake, and the last line says so.
    closing = (
        f"weights: already published, {PUBLISHED_REPO} at tag {PUBLISHED_TAG}; "
        "the next build finds them there"
    )
    assert set(host.hub.tags) == ({PUBLISHED_TAG} if published else set())
    assert (output.out.splitlines()[-1] == closing) is published
    if "build" in verbs(host):
        assert host.commands[-1] == ["docker", "image", "rm", LOCAL_IMAGE]
    if host.failing == "push":
        assert host.sleeps == [60] * 4 and verbs(host).count("push") == 5
        assert ["docker", "image", "rm", BASE_IMAGE] in host.commands
    if "compiled kernels" in error:
        assert "compiled kernels: 3; first 3:\nk_0/0\n" in output.out
    assert_nothing_is_left(host, tmp_path)


def test_build_after_a_failed_bake_finds_the_weights_published(
    host, tmp_path, monkeypatch
):
    host.failing = "build"
    assert main(build_argv(tmp_path)) == 1
    published = (host.hub.head, dict(host.hub.tags))
    host.failing = None
    monkeypatch.setenv("HF_TT_WEIGHTS_TOKEN", UPLOAD_TOKEN)

    assert main(build_argv(tmp_path)) == 0

    weights = build_out(tmp_path)["build_record.json"]["tt_weights"]
    assert (weights["tag"], weights["uploaded"]) == (PUBLISHED_TAG, False)
    assert (weights["commit"], host.hub.tags) == published


@pytest.mark.parametrize("image", [BASE_IMAGE, LOCAL_IMAGE], ids=["capture", "check"])
def test_build_prints_the_end_of_the_server_log_of_a_start_that_failed(
    host, tmp_path, capsys, image
):
    """Of the newest log: the reason is there, and run.py prints only where the file is."""
    host.compiled[image], host.exit_codes = 100, {image: 1}

    assert main(build_argv(tmp_path)) == 1

    number = 1 if image == BASE_IMAGE else 2
    newest = (
        tmp_path / "workflow_logs" / "docker_server" / f"media_{number}b_server.log"
    )
    lines = newest.read_text().splitlines()
    shown, output = lines[-60:], capsys.readouterr().out
    assert f"last {len(shown)} lines of {newest}:\n" + "\n".join(shown) + "\n" in output
    # Only the capture start writes its kernels to the log of its last attempt.
    assert (len(lines) > 60) is (image == BASE_IMAGE)
    assert len(lines) <= 60 or lines[-61] not in output


@pytest.mark.parametrize(
    "image, name",
    [
        ("registry.example/media-server:1.0", "local-only.invalid/media-server:1.0"),
        ("localhost:5000/org/server:1.0", "local-only.invalid/org/server:1.0"),
        ("org/server:1.0", "local-only.invalid/org/server:1.0"),
        ("server:1.0", "local-only.invalid/server:1.0"),
    ],
)
def test_the_local_only_name_keeps_the_path_and_tag_of_an_image(image, name):
    """Of the first part only when it is a registry host: run.py reads the version from the tag."""
    assert prebuilt_artifacts.local_only_name(image) == name


# A Hugging Face home of the host with the checkpoint of MODEL: the repo of the
# checkpoint as a download of all of it left it, and the repo of the adapters.
# Host setup downloads the repo without the folder of the sibling and the docs.
CHECKPOINT_REPO, ADAPTERS_REPO = "Example-Org/Example-Model", "example-org/adapters"
CACHE_COMMIT, ADAPTERS_COMMIT = "cac4e000" + "1" * 32, "ada97e85" + "2" * 32
ADAPTER = f"{VARIANT}.safetensors"
DOWNLOADED = {
    path: data
    for path, data in {
        **original_subset(VARIANT),
        **NOT_READ_BY_A_CACHED_START,
    }.items()
    if not path.startswith("adapters/")
}
NOT_DOWNLOADED = {
    "transformer_two/config.json": b"{}",
    "docs/guide.md": b"guide",
    "docs/images/start.png": b"png",
    "original/consolidated.pth": b"pth",
}
ADAPTERS = {ADAPTER: VARIANT.encode(), f"{SIBLING}.safetensors": SIBLING.encode()}
CHECKPOINT_FOLDER = f"{VOLUME_FOLDER}/weights/Example-Model-One"
EXTRA_FILE = {
    "repo": ADAPTERS_REPO,
    "filename": ADAPTER,
    "local_subdir": "adapters",
    "env_var": "EXAMPLE_ADAPTER_PATH",
}
CACHED_MODEL = catalog_entry(
    MODEL,
    hf_weights_repo=CHECKPOINT_REPO,
    metadata={
        MODEL: {
            "hf_download_excludes": ["transformer_two/*", "docs/"],
            "hf_required_globs": ["transformer/*.safetensors", "text_encoder/*"],
            "hf_extra_files": [EXTRA_FILE],
            "prebuilt_artifacts": {"original_files": ["model_index.json"]},
        }
    },
)


def repo_folder(home, repo):
    return home / "hub" / ("models--" + repo.replace("/", "--"))


def write_hf_repo(home, repo, commit, files, shared_blobs):
    """A repo of a Hugging Face home: refs/main, blobs named by their sha256 and a snapshot of links to them.

    With shared_blobs a blob of the repo is a link into hub/blobs, as newer
    versions of huggingface_hub store it.
    """
    folder = repo_folder(home, repo)
    write_files(folder, {"refs/main": commit.encode()})
    for path, data in files.items():
        name = hashlib.sha256(data).hexdigest()
        blob = folder / "blobs" / name
        if shared_blobs:
            write_files(home / "hub" / "blobs", {name: data})
            blob.parent.mkdir(exist_ok=True)
            if not blob.is_symlink():
                blob.symlink_to(f"../../blobs/{name}")
        else:
            write_files(folder / "blobs", {name: data})
        link = folder / "snapshots" / commit / path
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(blob, link.parent))


def state(root):
    """Of every entry under root, what a write to it would change."""
    entries = {}
    for path in sorted(root.rglob("*")):
        status = path.lstat()
        link = os.readlink(path) if path.is_symlink() else None
        relative = path.relative_to(root).as_posix()
        entries[relative] = (status.st_mode, status.st_size, status.st_mtime_ns, link)
    return entries


def frozen(home):
    """Take the write permission off a Hugging Face home, as a job finds a shared one; returns its state."""
    for path in [home, *home.rglob("*")]:
        if not path.is_symlink():
            path.chmod(stat.S_IMODE(path.stat().st_mode) & ~0o222)
    return state(home)


def use_cached_model(tmp_path, monkeypatch, **fields):
    """Make the catalog the model that reads from the home; a field given here replaces that of its entry."""
    path = tmp_path / "cached_model.yaml"
    path.write_text(json.dumps({"templates": [{**CACHED_MODEL, **fields}]}))
    use_catalog(monkeypatch, load_templates_from_yaml(path, env="dev"))


@pytest.fixture
def hf_home(request, tmp_path, monkeypatch):
    """The Hugging Face home, and the catalog with the model that reads from it.

    A test parametrizes it with True for blobs that are links into hub/blobs.
    """
    if "host" in request.fixturenames:
        request.getfixturevalue("host")
    use_cached_model(tmp_path, monkeypatch)
    home, shared_blobs = tmp_path / "hf_home", getattr(request, "param", False)
    files = {**DOWNLOADED, **NOT_DOWNLOADED}
    write_hf_repo(home, CHECKPOINT_REPO, CACHE_COMMIT, files, shared_blobs)
    write_hf_repo(home, ADAPTERS_REPO, ADAPTERS_COMMIT, ADAPTERS, shared_blobs)
    yield home
    for path in [home, *home.rglob("*")]:
        if not path.is_symlink():
            path.chmod(0o700)


BLOB_LAYOUTS = pytest.mark.parametrize(
    "hf_home",
    [False, True],
    indirect=True,
    ids=["blobs-in-the-repo", "blobs-shared-by-the-cache"],
)


def held(home, checkpoint=(), adapter=(), **fields):
    """hf_cache of model-info for the home; checkpoint and adapter are what each repo lacks."""
    checkpoint_repo = {
        "repo": CHECKPOINT_REPO,
        "commit": CACHE_COMMIT,
        "complete": not checkpoint,
        "missing": list(checkpoint),
        "files": len(DOWNLOADED),
        "bytes": sum(map(len, DOWNLOADED.values())),
    }
    adapters_repo = {
        "repo": ADAPTERS_REPO,
        "filename": ADAPTER,
        "path": f"adapters/{ADAPTER}",
        "commit": None if adapter else ADAPTERS_COMMIT,
        "complete": not adapter,
        "missing": list(adapter),
        "bytes": 0 if adapter else len(VARIANT),
    }
    return {
        "dir": str(home.resolve()),
        "complete": not (checkpoint or adapter),
        "checkpoint": {**checkpoint_repo, **fields},
        "extra_files": [adapters_repo],
        "min_disk_gb": None,
        "host_volume_min_disk_gb": None,
    }


def mounted_by_run_py(tmp_path, home):
    """Host setup's paths for run.py --host-volume --host-hf-cache, as a server start resolves them."""
    spec, _, _ = get_runtime_model_spec(model=MODEL, device=DEVICE)
    setup = HostSetupManager(
        model_spec=spec,
        automatic=True,
        host_volume=str(tmp_path / "volume"),
        host_hf_cache=str(home),
    )
    return setup.setup_config


@BLOB_LAYOUTS
def test_model_info_tells_that_a_hugging_face_cache_holds_the_checkpoint(
    hf_home, tmp_path
):
    """As run.py takes it: the files its download would exclude are not counted."""
    before, out = frozen(hf_home), tmp_path / "model_info.json"
    assert main(model_info_argv(tmp_path)) == 0
    without_the_option = json.loads(out.read_text())

    assert main(model_info_argv(tmp_path, "--host-hf-cache", str(hf_home))) == 0

    info = json.loads(out.read_text())
    assert info.pop("hf_cache") == held(hf_home)
    assert info == without_the_option and state(hf_home) == before
    mounted = mounted_by_run_py(tmp_path, hf_home)
    assert mounted.host_model_weights_snapshot_dir.name == CACHE_COMMIT
    (extra,) = mounted.hf_cache_extra_files
    assert extra.host_snapshot_dir.name == ADAPTERS_COMMIT


def snapshot(home, repo=CHECKPOINT_REPO, commit=CACHE_COMMIT):
    return repo_folder(home, repo) / "snapshots" / commit


def without_file(path, repo=CHECKPOINT_REPO, commit=CACHE_COMMIT):
    """A repo that was fetched in part: the snapshot does not list the file."""
    return lambda home: (snapshot(home, repo, commit) / path).unlink()


def without_blob(path):
    """A link of the snapshot whose blob is gone."""
    return lambda home: (snapshot(home) / path).resolve().unlink()


def without_repo(repo):
    return lambda home: shutil.rmtree(repo_folder(home, repo))


NO_BLOB = "text_encoder/model-00002-of-00002.safetensors"
# No glob of the spec requires it; host setup knows no weights format without it.
NO_FORMAT = "what host setup's own check of the snapshot asks for"
# Per change of the home: what the repo of the checkpoint and of the adapter
# lack, and the fields of the checkpoint that differ from those of a full home.
CACHE_LACKS = {
    "partial-repo-without-a-required-file": (
        without_file("transformer/diffusion_pytorch_model.safetensors"),
        ["transformer/*.safetensors"],
        [],
        {"files": len(DOWNLOADED) - 1, "bytes": sum(map(len, DOWNLOADED.values())) - 3},
    ),
    "dangling-link": (
        without_blob(NO_BLOB),
        [f"{NO_BLOB} (no readable blob)"],
        [],
        {"files": len(DOWNLOADED) - 1, "bytes": sum(map(len, DOWNLOADED.values())) - 6},
    ),
    "partial-repo-that-host-setup-takes-for-no-checkpoint": (
        without_file("model_index.json"),
        [NO_FORMAT],
        [],
        {"files": len(DOWNLOADED) - 1, "bytes": sum(map(len, DOWNLOADED.values())) - 2},
    ),
    "extra-file-not-fetched": (
        without_file(ADAPTER, ADAPTERS_REPO, ADAPTERS_COMMIT),
        [],
        [ADAPTER],
        {},
    ),
}


@pytest.mark.parametrize(
    "change, checkpoint, adapter, fields", CACHE_LACKS.values(), ids=CACHE_LACKS.keys()
)
def test_model_info_names_what_a_hugging_face_cache_lacks(
    hf_home, tmp_path, change, checkpoint, adapter, fields
):
    """Whatever makes host setup download into the cache at a server start."""
    change(hf_home)
    before = frozen(hf_home)

    assert main(model_info_argv(tmp_path, "--host-hf-cache", str(hf_home))) == 0

    info = json.loads((tmp_path / "model_info.json").read_text())
    assert info["hf_cache"] == held(hf_home, checkpoint, adapter, **fields)
    assert info["hf_cache"]["complete"] is False and state(hf_home) == before
    spec, _, _ = get_runtime_model_spec(model=MODEL, device=DEVICE)
    setup = HostSetupManager(
        model_spec=spec,
        automatic=True,
        host_volume=str(tmp_path / "volume"),
        host_hf_cache=str(hf_home),
    )
    # Only the dangling link is something host setup's own check does not see.
    assert setup.check_setup() is (checkpoint == [f"{NO_BLOB} (no readable blob)"])


@pytest.mark.parametrize(
    "change",
    [without_file("vae/config.json"), without_blob("docs/guide.md")],
    ids=["partial-repo-with-what-is-required", "dangling-link-of-an-excluded-file"],
)
def test_model_info_takes_a_hugging_face_cache_that_lacks_what_no_start_needs(
    hf_home, tmp_path, change
):
    """The cache does not list what it never fetched: only a glob the spec requires tells."""
    change(hf_home)
    frozen(hf_home)

    assert main(model_info_argv(tmp_path, "--host-hf-cache", str(hf_home))) == 0

    info = json.loads((tmp_path / "model_info.json").read_text())
    assert info["hf_cache"]["complete"] is True


@pytest.mark.parametrize(
    "repo, lacking",
    [(CHECKPOINT_REPO, "checkpoint"), (ADAPTERS_REPO, "extra_files")],
)
def test_model_info_names_a_repo_a_hugging_face_cache_does_not_hold(
    hf_home, tmp_path, repo, lacking
):
    without_repo(repo)(hf_home)
    before = frozen(hf_home)

    assert main(model_info_argv(tmp_path, "--host-hf-cache", str(hf_home))) == 0

    info = json.loads((tmp_path / "model_info.json").read_text())["hf_cache"]
    entry = info[lacking] if lacking == "checkpoint" else info[lacking][0]
    no_snapshot = f"no snapshot of the repo in {hf_home.resolve()}"
    assert entry["missing"] == [no_snapshot if lacking == "checkpoint" else ADAPTER]
    assert (entry["commit"], entry["complete"], info["complete"]) == (
        None,
        False,
        False,
    )
    assert state(hf_home) == before


def test_model_info_refuses_an_extra_file_run_py_could_not_name_to_the_server(
    hf_home, tmp_path, monkeypatch, capsys
):
    """run.py --host-hf-cache sets the variable the entry names to where it mounts the file."""
    entry = {key: value for key, value in EXTRA_FILE.items() if key != "env_var"}
    metadata = {MODEL: {**CACHED_MODEL["metadata"][MODEL], "hf_extra_files": [entry]}}
    use_cached_model(tmp_path, monkeypatch, metadata=metadata)
    before = frozen(hf_home)

    assert main(model_info_argv(tmp_path, "--host-hf-cache", str(hf_home))) == 1

    error = capsys.readouterr().err
    assert error.startswith("error: --host-hf-cache: the hf_extra_files entry for ")
    assert "has no env_var" in error and error.count("\n") == 1
    assert not (tmp_path / "model_info.json").exists() and state(hf_home) == before


NEWER_COMMIT = "0e3e4000" + "3" * 32


def with_a_newer_snapshot(home, files):
    """A second snapshot of the checkpoint repo, written after the first; refs/main names the first."""
    write_hf_repo(home, CHECKPOINT_REPO, NEWER_COMMIT, files, False)
    (repo_folder(home, CHECKPOINT_REPO) / "refs/main").write_text(CACHE_COMMIT)
    for age, commit in enumerate((NEWER_COMMIT, CACHE_COMMIT)):
        os.utime(snapshot(home, commit=commit), (NOW - age, NOW - age))


@pytest.mark.parametrize("files", [DOWNLOADED, {"model_index.json": b"{}"}])
def test_model_info_tells_of_the_snapshot_run_py_mounts(hf_home, tmp_path, files):
    """Of several snapshots of the checkpoint repo, the one host setup takes, complete or not."""
    with_a_newer_snapshot(hf_home, files)
    before = frozen(hf_home)

    assert main(model_info_argv(tmp_path, "--host-hf-cache", str(hf_home))) == 0

    info = json.loads((tmp_path / "model_info.json").read_text())["hf_cache"]
    mounted = mounted_by_run_py(tmp_path, hf_home).host_model_weights_snapshot_dir
    assert info["checkpoint"]["commit"] == mounted.name == NEWER_COMMIT
    assert info["complete"] is (files == DOWNLOADED)
    assert state(hf_home) == before


# What the spec of the model asks of the disk a download goes to, and one GiB.
MIN_DISK_GB, GIB = 300, 1024**3
# A file of the checkpoint that no start with converted weights reads.
LARGE_FILE = "transformer/diffusion_pytorch_model.safetensors"


def grow_checkpoint(home, size):
    """Make the checkpoint and the extra file of the home that many bytes in all.

    The file that grows gets a blob of its own, as files of one content share
    one, and has no bytes on the disk beyond its first ones.
    """
    link = snapshot(home) / LARGE_FILE
    blob = link.resolve().with_name("large")
    blob.write_bytes(DOWNLOADED[LARGE_FILE])
    link.unlink()
    link.symlink_to(os.path.relpath(blob, link.parent))
    others = sum(map(len, DOWNLOADED.values())) - len(DOWNLOADED[LARGE_FILE])
    os.truncate(blob, size - others - len(VARIANT))


def disk_with(monkeypatch, free):
    """Give every disk that many free bytes; returns the folders whose disk was asked."""
    asked = []

    def disk_usage(folder):
        asked.append(Path(folder))
        return 2 * free, free, free

    monkeypatch.setattr(prebuilt_artifacts.shutil, "disk_usage", disk_usage)
    return asked


@pytest.mark.parametrize(
    "min_disk_gb, size, asked_of_the_volume",
    [
        (MIN_DISK_GB, 3 * GIB - 1, MIN_DISK_GB - 2),
        (MIN_DISK_GB, 3 * GIB, MIN_DISK_GB - 3),
        (MIN_DISK_GB, GIB - 1, MIN_DISK_GB),
        (2, 3 * GIB, 0),
        (None, 3 * GIB, None),
    ],
    ids=[
        "checkpoint-rounded-down-to-whole-gib",
        "checkpoint-of-whole-gib",
        "checkpoint-below-one-gib",
        "checkpoint-above-min-disk-gb",
        "spec-without-min-disk-gb",
    ],
)
def test_model_info_names_the_disk_space_a_build_asks_of_the_host_volume(
    hf_home, tmp_path, monkeypatch, min_disk_gb, size, asked_of_the_volume
):
    """min_disk_gb of the spec, less the checkpoint that stays in the cache; the disk itself is not asked."""
    use_cached_model(tmp_path, monkeypatch, min_disk_gb=min_disk_gb)
    grow_checkpoint(hf_home, size)
    before, asked = frozen(hf_home), disk_with(monkeypatch, 0)

    assert main(model_info_argv(tmp_path, "--host-hf-cache", str(hf_home))) == 0

    info = json.loads((tmp_path / "model_info.json").read_text())["hf_cache"]
    counted = info["checkpoint"]["bytes"] + info["extra_files"][0]["bytes"]
    assert (info["complete"], counted) == (True, size)
    assert info["min_disk_gb"] == min_disk_gb
    assert info["host_volume_min_disk_gb"] == asked_of_the_volume
    assert asked == [] and state(hf_home) == before


def test_model_info_names_no_disk_space_for_a_cache_no_build_reads_in_place(
    hf_home, tmp_path, monkeypatch
):
    """An incomplete cache: the build downloads, and min_disk_gb of the spec is what that asks."""
    use_cached_model(tmp_path, monkeypatch, min_disk_gb=MIN_DISK_GB)
    without_file(ADAPTER, ADAPTERS_REPO, ADAPTERS_COMMIT)(hf_home)

    assert main(model_info_argv(tmp_path, "--host-hf-cache", str(hf_home))) == 0

    info = json.loads((tmp_path / "model_info.json").read_text())["hf_cache"]
    assert (info["complete"], info["min_disk_gb"]) == (False, MIN_DISK_GB)
    assert info["host_volume_min_disk_gb"] is None


def checkpoint_folder(tmp_path):
    return tmp_path / CHECKPOINT_FOLDER


def cached_build_argv(tmp_path, hf_home, **options):
    """build that reads the checkpoint in the home, with a host volume that holds none."""
    shutil.rmtree(checkpoint_folder(tmp_path), ignore_errors=True)
    return build_argv(tmp_path, host_hf_cache=str(hf_home), **options)


def cached_run_py_command(tmp_path, hf_home, image, *options):
    """The run.py command of a start of cached_build_argv from an image."""
    command = run_py_command(tmp_path, image)
    return [*command, "--host-hf-cache", str(hf_home), *options]


@BLOB_LAYOUTS
def test_build_reads_the_checkpoint_in_a_hugging_face_cache_and_records_its_commit(
    host, hf_home, tmp_path
):
    """Both starts get the cache next to the host volume; nothing is copied or downloaded."""
    before = frozen(hf_home)

    assert main(cached_build_argv(tmp_path, hf_home)) == 0

    assert state(hf_home) == before
    assert not checkpoint_folder(tmp_path).exists()
    capture, check = host.starts
    cache = str(tmp_path.resolve() / "out" / "work" / "kernel_cache")
    assert capture.command == cached_run_py_command(
        tmp_path, hf_home, BASE_IMAGE, "--kernel-cache-dir", cache
    )
    assert check.command == cached_run_py_command(
        tmp_path, hf_home, LOCAL_IMAGE, "--no-source-mounts"
    )
    # The upload publishes what it does after a download, under the commit of the snapshot.
    remote = dict(host.hub.files())
    manifest = json.loads(remote.pop(f"manifests/{VARIANT}.json"))
    assert remote == published(VARIANT)
    mounted = mounted_by_run_py(tmp_path, hf_home).host_model_weights_snapshot_dir
    assert manifest["source"]["revision"] == mounted.name == CACHE_COMMIT
    tag = f"{VARIANT}_src-cac4e000_mesh4x8_ttm-aaaaaaaa"
    assert build_out(tmp_path)["build_record.json"]["tt_weights"]["tag"] == tag
    assert_nothing_is_left(host, tmp_path)


def test_build_records_the_commit_of_the_snapshot_run_py_mounts(
    host, hf_home, tmp_path
):
    """Of several snapshots the one host setup takes, also as --source-revision."""
    with_a_newer_snapshot(hf_home, DOWNLOADED)
    before = frozen(hf_home)
    argv = cached_build_argv(tmp_path, hf_home, source_revision=NEWER_COMMIT)

    assert main(argv) == 0

    manifest = build_out(tmp_path)["tt_weights_manifest.json"]
    mounted = mounted_by_run_py(tmp_path, hf_home).host_model_weights_snapshot_dir
    assert manifest["source"]["revision"] == mounted.name == NEWER_COMMIT
    assert state(hf_home) == before


def test_build_does_not_read_a_checkpoint_of_the_host_volume_next_to_a_cache(
    host, hf_home, tmp_path
):
    """What is published is the checkpoint of the cache, whatever the host volume holds."""
    before = frozen(hf_home)
    argv = cached_build_argv(tmp_path, hf_home)
    other = {path: b"other" for path in original_subset(VARIANT)}
    folder = write_files(checkpoint_folder(tmp_path), other)

    assert main(argv) == 0

    remote = dict(host.hub.files())
    manifest = json.loads(remote.pop(f"manifests/{VARIANT}.json"))
    assert remote == published(VARIANT)
    assert manifest["source"]["revision"] == CACHE_COMMIT
    assert tree(folder) == other and state(hf_home) == before


@BLOB_LAYOUTS
def test_the_original_subset_of_a_cache_is_that_of_a_download_of_the_same_files(
    hf_home, tmp_path
):
    """Paths, bytes and sha256, in one order: a build from either publishes one manifest."""
    spec_json = tmp_path / "spec.json"
    spec_json.write_bytes(model_spec(VARIANT))
    described = prebuilt_artifacts.spec_prebuilt_artifacts(spec_json)
    extra_files = prebuilt_artifacts.spec_extra_files(spec_json)
    folder = write_checkpoint(tmp_path / "downloaded", VARIANT)
    downloaded = prebuilt_artifacts.OriginalCheckpoint(folder)
    spec, _, _ = get_runtime_model_spec(model=MODEL, device=DEVICE)
    before = frozen(hf_home)

    _, cached = prebuilt_artifacts.checkpoint_in_hf_cache(
        spec, tmp_path / "volume", hf_home
    )

    subsets = [
        prebuilt_artifacts.original_subset(checkpoint, described, extra_files)
        for checkpoint in (downloaded, cached)
    ]
    assert subsets[0] == subsets[1]
    assert [entry["path"] for entry in subsets[0][0]] == sorted(
        original_subset(VARIANT), key=lambda path: path.split("/")
    )
    manifest = {"cache_directories": [], "original_files": subsets[0][0]}
    contents = [
        prebuilt_artifacts.local_content(tmp_path, checkpoint, manifest)
        for checkpoint in (downloaded, cached)
    ]
    assert prebuilt_artifacts.content_hash(contents[0]) == (
        prebuilt_artifacts.content_hash(contents[1])
    )
    for path, (file, size, sha256) in contents[1].items():
        assert file.read_bytes() == contents[0][path][0].read_bytes()
        assert (size, sha256) == contents[0][path][1:]
    adapter = contents[1][f"original_subset/adapters/{ADAPTER}"][0]
    assert adapter == snapshot(hf_home, ADAPTERS_REPO, ADAPTERS_COMMIT) / ADAPTER
    assert state(hf_home) == before


def test_build_from_a_hugging_face_cache_finds_what_a_build_from_a_download_published(
    host, hf_home, tmp_path, monkeypatch
):
    """The same checkpoint gives the same files and the same manifest: nothing is uploaded again."""
    snapshot(hf_home).rename(snapshot(hf_home, commit=SOURCE_COMMIT))
    before, image_env = frozen(hf_home), list(host.image_env)
    assert main(build_argv(tmp_path)) == 0
    downloaded = build_out(tmp_path)
    published_once = (host.hub.head, dict(host.hub.tags))
    monkeypatch.setenv("HF_TT_WEIGHTS_TOKEN", UPLOAD_TOKEN)
    # The second build starts from the image as built, as the first did.
    host.image_env, host.repo_digests = image_env, []

    assert main(cached_build_argv(tmp_path, hf_home)) == 0

    assert not checkpoint_folder(tmp_path).exists()
    assert state(hf_home) == before
    cached = build_out(tmp_path)
    weights, earlier = (
        out["build_record.json"]["tt_weights"] for out in (cached, downloaded)
    )
    assert weights == {**earlier, "uploaded": False}
    assert cached["tt_weights_manifest.json"] == {
        **downloaded["tt_weights_manifest.json"],
        "uploaded": False,
    }
    assert (host.hub.head, host.hub.tags) == published_once
    # The starts of the first build downloaded; those of the second read the cache.
    assert ["--host-hf-cache" in start.command for start in host.starts] == [
        False,
        False,
        True,
        True,
    ]


def test_build_without_a_weights_repo_reads_the_checkpoint_in_the_cache_too(
    host, hf_home, tmp_path, monkeypatch
):
    monkeypatch.delenv("HF_TT_WEIGHTS_TOKEN")
    before = frozen(hf_home)

    assert main(cached_build_argv(tmp_path, hf_home, tt_weights_repo="none")) == 0

    assert [start.command[:-2] for start in host.starts[:1]] == [
        cached_run_py_command(tmp_path, hf_home, BASE_IMAGE)
    ]
    assert host.starts[1].command == cached_run_py_command(
        tmp_path, hf_home, LOCAL_IMAGE, "--no-source-mounts"
    )
    assert (host.hub.head, state(hf_home)) == ("0", before)
    assert not checkpoint_folder(tmp_path).exists()


def as_fetched(home):
    pass


def lacks_both(home):
    without_file("transformer/diffusion_pytorch_model.safetensors")(home)
    without_file(ADAPTER, ADAPTERS_REPO, ADAPTERS_COMMIT)(home)


NO_CHECKPOINT = (
    "does not hold the checkpoint of Example-Org/Example-Model-One and run.py "
    "would download into it, so no server was started; missing in "
)
# Per refusal: the change of the home, options of the build and the end of the error.
CACHED_BUILDS_REFUSED = {
    "cache-without-a-required-file-and-the-extra-file": (
        lacks_both,
        {},
        f"{NO_CHECKPOINT}{CHECKPOINT_REPO}: transformer/*.safetensors; "
        f"{ADAPTERS_REPO}: {ADAPTER}\n",
    ),
    "cache-with-a-dangling-link": (
        without_blob(NO_BLOB),
        {},
        f"{NO_CHECKPOINT}{CHECKPOINT_REPO}: {NO_BLOB} (no readable blob)\n",
    ),
    "cache-that-host-setup-takes-for-no-checkpoint": (
        without_file("model_index.json"),
        {},
        f"{NO_CHECKPOINT}{CHECKPOINT_REPO}: {NO_FORMAT}\n",
    ),
    "cache-without-the-repo-of-the-checkpoint": (
        without_repo(CHECKPOINT_REPO),
        {},
        f"{NO_CHECKPOINT}{CHECKPOINT_REPO}: no snapshot of the repo in ",
    ),
    "cache-without-the-repo-of-the-extra-file": (
        without_repo(ADAPTERS_REPO),
        {},
        f"{NO_CHECKPOINT}{ADAPTERS_REPO}: {ADAPTER}\n",
    ),
    "source-revision-of-another-commit": (
        as_fetched,
        {"source_revision": SOURCE_COMMIT},
        f"--source-revision {SOURCE_COMMIT} is not the commit of the checkpoint "
        f"in the Hugging Face cache, {CACHE_COMMIT}; leave it out\n",
    ),
}


@pytest.mark.parametrize(
    "change, options, error",
    CACHED_BUILDS_REFUSED.values(),
    ids=CACHED_BUILDS_REFUSED.keys(),
)
def test_build_refuses_a_hugging_face_cache_before_it_starts_a_server(
    host, hf_home, tmp_path, capsys, change, options, error
):
    """run.py would download into a cache it does not take as complete."""
    change(hf_home)
    before = frozen(hf_home)
    argv = cached_build_argv(tmp_path, hf_home, **options)
    volume = tree(tmp_path / "volume")

    assert main(argv) == 1

    message = capsys.readouterr().err
    assert message.startswith("error: ") and message.count("\n") == 1
    assert error in message
    assert (host.starts, host.pushed, host.hub.head) == ([], [], "0")
    assert tree(tmp_path / "volume") == volume and state(hf_home) == before
    assert not prebuilt_artifacts.DOTENV.exists() and not (tmp_path / "out").exists()


def test_build_reads_in_place_with_the_free_space_the_host_volume_needs(
    host, hf_home, tmp_path, monkeypatch
):
    """To the byte: min_disk_gb of the spec less the whole GiB of the checkpoint in the cache."""
    use_cached_model(tmp_path, monkeypatch, min_disk_gb=MIN_DISK_GB)
    grow_checkpoint(hf_home, 3 * GIB - 1)
    before = frozen(hf_home)
    asked = disk_with(monkeypatch, (MIN_DISK_GB - 2) * GIB)

    assert main(cached_build_argv(tmp_path, hf_home)) == 0

    assert asked == [tmp_path.resolve() / "volume"]
    assert len(host.starts) == 2 and state(hf_home) == before
    remote = set(host.hub.files()) - {f"manifests/{VARIANT}.json"}
    assert remote == set(published(VARIANT))


@pytest.mark.parametrize(
    "volume, disk_of",
    [("volume", "volume"), ("run/of/today/volume", "")],
    ids=["volume-that-exists", "volume-that-is-not-there-yet"],
)
def test_build_refuses_a_host_volume_without_the_free_space_it_needs(
    host, hf_home, tmp_path, monkeypatch, capsys, volume, disk_of
):
    """One byte less: no server is started. Host setup asks no disk once the checkpoint is complete.

    A host volume that is not there yet is on the disk of the nearest folder
    above it.
    """
    use_cached_model(tmp_path, monkeypatch, min_disk_gb=MIN_DISK_GB)
    grow_checkpoint(hf_home, 3 * GIB - 1)
    before = frozen(hf_home)
    argv = cached_build_argv(tmp_path, hf_home, host_volume=str(tmp_path / volume))
    in_the_volume = state(tmp_path / "volume")
    asked = disk_with(monkeypatch, (MIN_DISK_GB - 2) * GIB - 1)

    assert main(argv) == 1

    assert capsys.readouterr().err == (
        f"error: the disk of --host-volume {tmp_path.resolve() / volume} has 297 "
        f"GB free and the build needs 298 GB there: the 300 GB the model spec of "
        f"{MODEL} requires (min_disk_gb) less the 2 GB of the checkpoint, which "
        "stays in the Hugging Face cache; no server was started\n"
    )
    assert asked == [tmp_path.resolve() / disk_of]
    assert (host.starts, host.pushed, host.hub.head) == ([], [], "0")
    assert state(tmp_path / "volume") == in_the_volume and state(hf_home) == before
    assert not (tmp_path / "run").exists() and not (tmp_path / "out").exists()
    assert not prebuilt_artifacts.DOTENV.exists()


@pytest.mark.parametrize(
    "min_disk_gb", [None, 2], ids=["spec-without-min-disk-gb", "smaller-checkpoint"]
)
def test_build_asks_no_disk_when_the_host_volume_needs_no_free_space(
    host, hf_home, tmp_path, monkeypatch, min_disk_gb
):
    """A spec without min_disk_gb, or one that asks for no more than the checkpoint takes."""
    use_cached_model(tmp_path, monkeypatch, min_disk_gb=min_disk_gb)
    grow_checkpoint(hf_home, 3 * GIB)
    asked = disk_with(monkeypatch, 0)

    assert main(cached_build_argv(tmp_path, hf_home)) == 0

    assert asked == [] and len(host.starts) == 2
