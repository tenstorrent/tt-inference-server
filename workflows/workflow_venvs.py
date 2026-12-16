# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import tarfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Callable, Optional, Sequence, Tuple

from workflows.bootstrap_uv import UV_EXEC
from workflows.utils import (
    get_repo_root_path,
    map_configs_by_attr,
    run_command,
)
from workflows.workflow_types import ModelType, WorkflowVenvType

if TYPE_CHECKING:
    from workflows.model_spec import ModelSpec

logger = logging.getLogger("run_log")


# Parent directory for every workflow venv; `uv venv` creates it on first use.
default_venv_path = get_repo_root_path() / ".workflow_venvs"

# Per-venv pip lists live under <repo_root>/requirements/, sharing constraints.txt.
REQUIREMENTS_DIR = get_repo_root_path() / "requirements"

# Tenstorrent fork of Harbor carrying the provider-neutral `kubernetes`
# environment (generic RKE2/EKS/... support abstracted out of what gke.py did),
# used to schedule agentic-eval trial pods on our clusters. Temporary: revert to
# harbor-framework/harbor at a release tag once the environment lands upstream.
# Track the runtime branch during development. It will be protected and require
# review before merging changes. Switch to a specific commit once development
# is stable.
HARBOR_REPO = "https://github.com/tenstorrent/harbor.git"
HARBOR_REF = "tt-inference-server"

EVALS_COMMON_LM_EVAL_COMMIT = "af401ef3dd3d2d90e55680990ed1f0c9f7892448"

# MiniMax-Provider-Verifier, run by the MiniMaxProviderVerifierTest spec test:
# its verify.py and m3_format_check pytest suites run unchanged from these
# files, and test_module/llm_tests/minimax_verifier_grading.py grades their
# output. Pinned to an upstream commit: the `verify` gate is blocking, so a
# moving branch (or a fork) must not change what is graded. This commit is
# MiniMax-AI/MiniMax-Provider-Verifier main as of #67, which carries the
# `reasoning_content` fix vLLM servers need. The `verify` cases set no
# `targets`: they are graded against the README defaults in VERIFY_METRICS
# (minimax_verifier_grading.py). The GPU vLLM measurements in MiniMax-M3's
# `_comment_threshold` (test_module/test_suites/llm.json) are reference only.
# Moving the pin can change scores: re-measure them there when it does, but
# don't add them as `targets` unless the gates are deliberately changed.
MINIMAX_VERIFIER_REPO = "https://github.com/MiniMax-AI/MiniMax-Provider-Verifier.git"
MINIMAX_VERIFIER_COMMIT = "4e778f7c3da5f0feca02741f5f736c8568760a6f"
MINIMAX_VERIFIER_DIR_NAME = "MiniMax-Provider-Verifier"
# The full tree is ~870 MB, mostly official-deployment baselines for every
# model x 10 loops. Only these paths are extracted (see export_repo_commit):
# verify.py and its sample, validator/ (imported by verify.py), the
# m3_format_check pytest suites, and the first loop of each enrolled model,
# the ToolCalls-Trigger-Similarity baseline (`verify_baseline` in
# test_module/test_suites/llm.json).
MINIMAX_VERIFIER_PATHS = (
    "verify.py",
    "sample.jsonl",
    "validator",
    "m3_format_check",
    "output-dir/MiniMax-M3/loop_01",
    "output-dir/MiniMax-M2.7/loop_01",
)
# Seed-TTS-Eval's official speaker similarity (SIM): seed-tts-eval's copy of
# UniSpeech's verification code, its WavLM-large speaker-verification
# checkpoint, and the s3prl hub entry point that code loads WavLM-large through.
SEED_TTS_EVAL_REPO = "https://github.com/BytedanceSpeech/seed-tts-eval.git"
SEED_TTS_EVAL_COMMIT = "752f4297f090c46bb1a55a1f7439e5944ddefe8d"
SEED_TTS_EVAL_DIR_NAME = "seed-tts-eval"
SEED_TTS_SV_DIR = "thirdparty/UniSpeech/downstreams/speaker_verification"
SEED_TTS_EVAL_PATHS = (
    f"{SEED_TTS_SV_DIR}/verification.py",
    f"{SEED_TTS_SV_DIR}/models",
)
# torch.hub.load("s3prl/s3prl", ...) uses this directory when it exists, so the
# hub entry point stays at the pip-pinned s3prl's tag instead of s3prl's main.
S3PRL_REPO = "https://github.com/s3prl/s3prl.git"
S3PRL_COMMIT = "a03430cc8a78585770eab67f4d90d2af421e446b"  # v0.4.17
SEED_TTS_TORCH_HOME = "torch_home"
# The checkpoint seed-tts-eval's README links; it is published only on Google Drive.
SEED_TTS_SV_CKPT_GDRIVE_ID = "1-aE1NfzpRCLxA4GUxX9ITI3F9LlbtEGP"
SEED_TTS_SV_CKPT_NAME = "wavlm_large_finetune.pth"
SEED_TTS_SV_CKPT_SHA256 = (
    "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b"
)
# tau2-bench v2.0.0 for the tau2 voice evals (test_module/eval_tests/tau2_voice/):
# installed from this export, with data/ (domains, voice noise) kept beside it
# for TAU2_DATA_DIR. Separate from Harbor's tau3-bench pin (EVALS_AGENTIC).
TAU2_BENCH_REPO = "https://github.com/sierra-research/tau2-bench.git"
TAU2_BENCH_COMMIT = "989d3285ae669e49503324bdb9981bf14fccedeb"  # v2.0.0
TAU2_BENCH_DIR_NAME = "tau2-bench"
TAU2_BENCH_PATHS = ("src", "data", "pyproject.toml", "README.md", "LICENSE")
# Reference clips the TTS server clones for the caller and agent (voices.py).
TAU2_VOICES_DIR_NAME = "voices"
TAU2_VOICES_SCRIPT = (
    get_repo_root_path() / "test_module" / "eval_tests" / "tau2_voice" / "voices.py"
)
TARBALL_TIMEOUT_S = 300
# Written next to the exported files: the commit they came from.
SOURCE_COMMIT_FILE = ".source_commit"


def checkout_pinned_repo(dest: Path, repo: str, ref: str) -> bool:
    """Materialize *repo* at exactly *ref* in *dest*. Returns success.

    Idempotent, and converging rather than incremental: the directory may be
    absent, already at *ref*, left at a different revision by an earlier job,
    or not a git repository at all. Self-hosted runners keep the venv tree
    between jobs, so a "clone only when missing" shortcut would keep
    installing whatever the previous pin was.
    """
    if not (dest / ".git").is_dir():
        if dest.exists():
            logger.info("Discarding non-git directory at %s", dest)
            shutil.rmtree(dest)
        if (
            run_command(
                f"git clone --filter=blob:none --no-checkout {repo} {dest}",
                logger=logger,
            )
            != 0
        ):
            return False

    # Fetch the selected branch or commit rather than all remote refs.
    # --depth 1 keeps repeated updates from accumulating history.
    steps = (
        f"git -C {dest} remote set-url origin {repo}",
        f"git -C {dest} fetch --depth 1 origin {ref}",
        f"git -C {dest} checkout --detach --force FETCH_HEAD",
    )
    for step in steps:
        if run_command(step, logger=logger) != 0:
            logger.error("Failed to pin %s to %s (%s)", dest, ref, step)
            return False
    return True


def read_source_commit(dest: Path) -> Optional[str]:
    """The commit :func:`export_repo_commit` exported into *dest*, if any."""
    try:
        return (dest / SOURCE_COMMIT_FILE).read_text().strip() or None
    except OSError:
        return None


def tarball_url(repo: str, commit: str) -> str:
    """codeload URL of *repo*'s (a github.com URL) tarball at *commit*."""
    slug = repo.removeprefix("https://github.com/").removesuffix(".git")
    return f"https://codeload.github.com/{slug}/tar.gz/{commit}"


def _wanted_path(
    member: tarfile.TarInfo, paths: Sequence[str]
) -> Optional[PurePosixPath]:
    """*member*'s path without the tarball's top-level dir, when it is a file
    under (or equal to) one of *paths*."""
    rel = PurePosixPath(*PurePosixPath(member.name).parts[1:])
    if not member.isfile() or ".." in rel.parts:
        return None
    if any(rel == PurePosixPath(p) or PurePosixPath(p) in rel.parents for p in paths):
        return rel
    return None


def export_repo_commit(
    dest: Path, repo: str, commit: str, paths: Sequence[str]
) -> bool:
    """Materialize *paths* of *repo* at *commit* in *dest*, as plain files.
    Returns success.

    The export is re-done only when the commit recorded in ``SOURCE_COMMIT_FILE``
    is not *commit*, so a matching export needs no network at all. When the
    download fails, whatever export exists is left untouched but the call
    fails: an export of a different commit must not stand in for the pin.

    The export streams the GitHub tarball at that exact commit and extracts
    only *paths* (files, or directories taken whole) into a sibling staging
    directory, swapped into place once every path was found: no clone, so no
    ``.git`` and no dependence on the local git's sparse-checkout behaviour.
    """
    if dest.is_dir() and read_source_commit(dest) == commit:
        logger.info("%s is at %s %s", dest, repo, commit)
        return True

    url = tarball_url(repo, commit)
    staging = dest.with_name(dest.name + ".staging")
    shutil.rmtree(staging, ignore_errors=True)
    logger.info("Downloading %s (%s) ...", url, commit)
    try:
        with urllib.request.urlopen(
            url, timeout=TARBALL_TIMEOUT_S
        ) as response, tarfile.open(fileobj=response, mode="r|gz") as tar:
            for member in tar:
                rel = _wanted_path(member, paths)
                if rel is None:
                    continue
                out = staging / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    except (urllib.error.URLError, tarfile.TarError, OSError) as e:
        logger.error("Failed to export %s %s from %s: %s", repo, commit, url, e)
        shutil.rmtree(staging, ignore_errors=True)
        return False
    missing = [p for p in paths if not (staging / p).exists()]
    if missing:
        logger.error("%s at %s has no %s", repo, commit, ", ".join(missing))
        shutil.rmtree(staging, ignore_errors=True)
        return False
    (staging / SOURCE_COMMIT_FILE).write_text(commit + "\n")
    shutil.rmtree(dest, ignore_errors=True)
    staging.rename(dest)
    logger.info("Exported %s %s to %s", repo, commit, dest)
    return True


def install_requirements(
    venv_config: "VenvConfig",  # noqa: F821
    requirements_file: str,
    overrides_file: Optional[str] = None,
) -> bool:
    """Install pip deps from requirements/<requirements_file> into the venv.

    Always passes ``--index-strategy unsafe-best-match`` so per-file
    ``--extra-index-url`` directives resolve against all configured indexes
    (e.g. PyPI + the PyTorch CPU index).

    If ``overrides_file`` is given, it is passed to uv as ``--override`` so we
    can force a dependency version that conflicts with a package's declared
    pin (e.g. bumping transformers past vllm's ``transformers<5`` cap so the
    Gemma-4 tokenizer loads). See https://docs.astral.sh/uv/pip/compile/#overrides.
    """
    requirements_path = REQUIREMENTS_DIR / requirements_file
    if not requirements_path.is_file():
        raise FileNotFoundError(
            f"Requirements file not found: {requirements_path}. "
            f"Expected one of the per-venv files under {REQUIREMENTS_DIR}."
        )
    override_arg = ""
    if overrides_file is not None:
        overrides_path = REQUIREMENTS_DIR / overrides_file
        if not overrides_path.is_file():
            raise FileNotFoundError(
                f"Overrides file not found: {overrides_path}. "
                f"Expected one of the per-venv files under {REQUIREMENTS_DIR}."
            )
        override_arg = f"--override {overrides_path} "
    return_code = run_command(
        f"{UV_EXEC} pip install --managed-python "
        f"--python {venv_config.venv_python} "
        f"--index-strategy unsafe-best-match "
        f"{override_arg}"
        f"-r {requirements_path}",
        logger=logger,
    )
    return return_code == 0


@dataclass(frozen=True)
class VenvConfig:
    """Declarative description of a workflow virtual environment.

    ``setup()`` runs in fixed order: ``uv venv`` → mkdir ``extra_dirs`` →
    ``install_requirements(requirements_file)`` → ``setup_function`` hook.
    """

    venv_type: WorkflowVenvType
    requirements_file: Optional[str] = None
    overrides_file: Optional[str] = None
    extra_dirs: Tuple[str, ...] = field(default_factory=tuple)
    setup_function: Optional[Callable[["VenvConfig", "ModelSpec"], bool]] = None
    name: Optional[str] = None
    python_version: Optional[str] = "3.10"
    venv_path: Optional[Path] = None
    venv_python: Optional[Path] = None
    venv_pip: Optional[Path] = None

    def __post_init__(self):
        self.validate_data()
        self._infer_data()

    def validate_data(self):
        pass

    def _infer_data(self):
        if self.name is None:
            object.__setattr__(self, "name", self.venv_type.name.lower())

        if self.venv_path is None:
            object.__setattr__(
                self, "venv_path", default_venv_path / f".venv_{self.name}"
            )

        if self.venv_python is None:
            object.__setattr__(self, "venv_python", self.venv_path / "bin" / "python")

        if self.venv_pip is None:
            object.__setattr__(self, "venv_pip", self.venv_path / "bin" / "pip")

    def setup(self, model_spec: "ModelSpec") -> bool:
        """Create the venv (if missing) and install/configure it.

        Raises ``RuntimeError`` if any step fails.
        """
        if not self.venv_path.exists():
            # https://docs.astral.sh/uv/reference/cli/#uv-venv
            run_command(
                f"{str(UV_EXEC)} venv --managed-python --python={self.python_version} {self.venv_path} --allow-existing",
                logger=logger,
                check=True,
            )

        for sub_dir in self.extra_dirs:
            target = self.venv_path / sub_dir
            if target.exists():
                logger.info(f"sub-dir already exists for {self.name}: {target}")
            else:
                logger.info(f"creating sub-dir for {self.name}: {target}")
                target.mkdir(parents=True, exist_ok=True)

        if self.requirements_file is not None:
            if not install_requirements(
                self, self.requirements_file, self.overrides_file
            ):
                raise RuntimeError(
                    f"Failed to install requirements for venv {self.venv_type.name} "
                    f"from {self.requirements_file}"
                )

        if self.setup_function is not None:
            if not self.setup_function(self, model_spec=model_spec):
                raise RuntimeError(f"Failed to setup venv: {self.venv_type.name}")

        return True


def setup_evals_agentic(
    venv_config: VenvConfig,
    model_spec: "ModelSpec",  # noqa: F821
) -> bool:
    """Hook for EVALS_AGENTIC: clone + editable-install Harbor.

    Harbor is the only agentic harness on the host: it acquires the tasks,
    sandboxes them, runs the agent, and scores. The agents themselves (e.g.
    mini-swe-agent) are installed by Harbor *inside* the task container, so
    they are deliberately absent from requirements/evals-agentic.txt.

    Harbor is cloned and installed editable so its top-level ``adapters/`` directory
    is available on disk. The adapters are not part of the Harbor wheel and live
    outside ``src/``, so a ``.pth`` file exposes the repo root to Python imports.
    """
    harbor_dir = venv_config.venv_path / "harbor"
    if not checkout_pinned_repo(harbor_dir, HARBOR_REPO, HARBOR_REF):
        return False

    # Install with the `kubernetes` extra so the Python k8s client comes in: the
    # kubernetes environment needs it, and it is declared as an optional extra,
    # so a plain editable install omits it. Quoted so the shell does not
    # glob-expand `[kubernetes]`.
    return_code = run_command(
        f"{UV_EXEC} pip install --managed-python --python {venv_config.venv_python} "
        f"-e '{harbor_dir}[kubernetes]'",
        logger=logger,
    )
    if return_code != 0:
        return False

    return _write_harbor_adapters_pth(venv_config, harbor_dir)


def _write_harbor_adapters_pth(
    venv_config: VenvConfig,
    harbor_dir: Path,
) -> bool:
    site_packages = next(
        (venv_config.venv_path / "lib").glob("python*/site-packages"), None
    )
    if site_packages is None:
        logger.error(
            "Could not locate site-packages under %s to write harbor-adapters.pth",
            venv_config.venv_path,
        )
        return False
    pth_file = site_packages / "harbor-adapters.pth"
    pth_file.write_text(f"{harbor_dir}\n")
    logger.info("Wrote %s pointing to %s", pth_file, harbor_dir)
    return True


def setup_minimax_verifier(
    venv_config: VenvConfig,
    model_spec: "ModelSpec",  # noqa: F821
) -> bool:
    """Hook for MINIMAX_VERIFIER: export MiniMax-Provider-Verifier at its pinned commit.

    Nothing is installed from the checkout: the spec test runs its
    ``verify.py`` and pytest suites with this venv's python, and the
    dependencies come from requirements/minimax-verifier.txt.
    """
    return export_repo_commit(
        venv_config.venv_path / MINIMAX_VERIFIER_DIR_NAME,
        MINIMAX_VERIFIER_REPO,
        MINIMAX_VERIFIER_COMMIT,
        MINIMAX_VERIFIER_PATHS,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def setup_evals_seed_tts(
    venv_config: VenvConfig,
    model_spec: "ModelSpec",  # noqa: F821
) -> bool:
    """Hook for EVALS_SEED_TTS: the pieces of seed-tts-eval's SIM scorer.

    Exports UniSpeech's verification code from seed-tts-eval and s3prl's
    ``hubconf.py`` at their pins, marks s3prl trusted for torch.hub, and
    downloads the WavLM-large checkpoint, checked against its SHA-256. The
    runner sets ``TORCH_HOME`` to the venv's ``torch_home`` so torch.hub reads
    these, not the user's cache.
    """
    venv = venv_config.venv_path
    if not export_repo_commit(
        venv / SEED_TTS_EVAL_DIR_NAME,
        SEED_TTS_EVAL_REPO,
        SEED_TTS_EVAL_COMMIT,
        SEED_TTS_EVAL_PATHS,
    ):
        return False
    hub = venv / SEED_TTS_TORCH_HOME / "hub"
    if not export_repo_commit(
        hub / "s3prl_s3prl_main", S3PRL_REPO, S3PRL_COMMIT, ("hubconf.py",)
    ):
        return False
    # torch.hub asks on stdin before running a repo not in this list.
    (hub / "trusted_list").write_text("s3prl_s3prl\n")

    ckpt = venv / SEED_TTS_SV_CKPT_NAME
    if ckpt.is_file() and _sha256(ckpt) == SEED_TTS_SV_CKPT_SHA256:
        return True
    partial = ckpt.with_name(ckpt.name + ".partial")
    partial.unlink(missing_ok=True)
    gdown = venv / "bin" / "gdown"
    if (
        run_command(f"{gdown} {SEED_TTS_SV_CKPT_GDRIVE_ID} -O {partial}", logger=logger)
        != 0
    ):
        logger.error("Failed to download %s from Google Drive", SEED_TTS_SV_CKPT_NAME)
        return False
    actual = _sha256(partial)
    if actual != SEED_TTS_SV_CKPT_SHA256:
        logger.error(
            "%s SHA-256 is %s, expected %s",
            SEED_TTS_SV_CKPT_NAME,
            actual,
            SEED_TTS_SV_CKPT_SHA256,
        )
        partial.unlink(missing_ok=True)
        return False
    partial.rename(ckpt)
    return True


def check_docker_available(
    venv_config: VenvConfig,
    model_spec: "ModelSpec",
) -> bool:
    """Hook for BENCHMARKS_GENAI_PERF: assert ``docker --version`` succeeds."""
    run_command("docker --version", logger=logger, check=True)
    return True


INFERENCEX_REPO_URL = "https://github.com/SemiAnalysisAI/InferenceX.git"
# Records the revision the checkout is currently on, so a repeat run with the
# same pin skips the fetch + reinstall and a run with a different pin does not.
_INFERENCEX_REF_STAMP = ".inferencex_ref"
# Patches carried here until they land upstream. Each subdirectory names the
# path inside the InferenceX checkout the patches apply to (``aiperf`` ->
# ``utils/aiperf``); files apply in sorted order.
# TODO(#5254): remove patches/inferencex/aiperf/0001-wait-for-all-service-replicas.patch
# once upstream AgentX / InferenceX rebases its vendored aiperf onto a revision
# that includes https://github.com/ai-dynamo/aiperf/pull/1348 and the
# InferenceX pin moves to it. If no patches are left after that, also remove
# _INFERENCEX_PATCH_DIR, _INFERENCEX_PATCH_TARGETS, _inferencex_patches,
# _inferencex_stamp, _patch_check, _apply_inferencex_patches, their call sites
# in setup_agentic_traces and tests/test_workflow_venvs_patches.py.
# https://github.com/tenstorrent/tt-inference-server/issues/5254
_INFERENCEX_PATCH_DIR = Path(__file__).resolve().parent / "patches" / "inferencex"
_INFERENCEX_PATCH_TARGETS = {"aiperf": Path("utils") / "aiperf"}


def _inferencex_patches() -> list[tuple[Path, Path]]:
    """(patch file, target path relative to the checkout) for every carried patch."""
    patches: list[tuple[Path, Path]] = []
    for subdir, target in sorted(_INFERENCEX_PATCH_TARGETS.items()):
        patch_dir = _INFERENCEX_PATCH_DIR / subdir
        if patch_dir.is_dir():
            patches.extend((p, target) for p in sorted(patch_dir.glob("*.patch")))
    return patches


def _inferencex_stamp(git_ref: str) -> str:
    """Ref plus a digest of the carried patches, so a patch change re-runs setup."""
    patches = _inferencex_patches()
    if not patches:
        return git_ref
    digest = hashlib.sha256()
    for patch, _ in patches:
        digest.update(patch.name.encode())
        digest.update(patch.read_bytes())
    return f"{git_ref}+patches:{digest.hexdigest()[:16]}"


def _patch_check(target_dir: Path, patch: Path, *flags: str) -> bool:
    """Quiet `git apply --check`: these probes are expected to fail on one side."""
    result = subprocess.run(
        ["git", "-C", str(target_dir), "apply", "--check", *flags, str(patch)],
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


def _apply_inferencex_patches(repo_dir: Path, logger: logging.Logger) -> bool:
    """Apply the carried patches to a fresh checkout; already-applied ones are skipped."""
    for patch, target in _inferencex_patches():
        target_dir = repo_dir / target
        # An unpopulated submodule is an empty directory inside the superproject;
        # `git apply` run there ignores every path in the patch and reports
        # success, so require the submodule's own .git entry.
        if not (target_dir / ".git").exists():
            logger.error("Patch target %s is not a checkout under %s", target, repo_dir)
            return False
        if _patch_check(target_dir, patch, "--reverse"):
            logger.info("Patch %s already applied to %s", patch.name, target)
            continue
        if not _patch_check(target_dir, patch):
            logger.error(
                "Patch %s does not apply to %s at this InferenceX ref; drop or "
                "refresh it against the pinned revision.",
                patch.name,
                target,
            )
            return False
        if (
            run_command(
                ["git", "-C", str(target_dir), "apply", str(patch)], logger=logger
            )
            != 0
        ):
            return False
        logger.info("Applied %s to %s", patch.name, target)
    return True


# InferenceX pins whose vendored aiperf builds the agentic auto-warmup phase
# without ``phase_kind``. 8f12037728d6 vendors aiperf 754356e9 (agentx-v1.0.5),
# which still does.
_AGENTIC_WARMUP_PATCH_REFS = frozenset({"8f12037728d6fc118422318d5472f147dcc2a291"})


def _patch_agentic_warmup(repo_dir: Path, git_ref: str) -> bool:
    # Separate auto-warmup from profiling:
    # https://github.com/SemiAnalysisAI/agentx-harness/pull/44
    # Without ``phase_kind="warmup"`` AIPerf tags the auto-warmup's server
    # metric baselines as profiling, so warmup counter growth (including the
    # prompt-token sources the prefix-cache hit rate is computed from) leaks
    # into the profiling totals.
    # TODO(#5253): remove this function, _AGENTIC_WARMUP_PATCH_REFS, their call
    # sites in setup_agentic_traces and tests/workflows/test_agentic_warmup_patch.py
    # once https://github.com/SemiAnalysisAI/agentx-harness/pull/44 lands and the
    # InferenceX pin moves to a revision that vendors it.
    # https://github.com/tenstorrent/tt-inference-server/issues/5253
    if git_ref not in _AGENTIC_WARMUP_PATCH_REFS:
        return True
    config_path = repo_dir / "utils/aiperf/src/aiperf/timing/config.py"
    source = config_path.read_text(encoding="utf-8")
    old = (
        "        phase=CreditPhase.WARMUP,\n"
        "        timing_mode=TimingMode.AGENTIC_REPLAY,\n"
    )
    new = old + '        phase_kind="warmup",\n'
    if source.count(old) != 1:
        logger.error("Unexpected AIPerf warmup configuration: %s", config_path)
        return False
    if new not in source:
        config_path.write_text(source.replace(old, new, 1), encoding="utf-8")
    return True


def setup_evals_tau2_voice(
    venv_config: VenvConfig,
    model_spec: "ModelSpec",  # noqa: F821
) -> bool:
    """Hook for EVALS_TAU2_VOICE: tau2-bench v2.0.0 and the reference voices.

    Exports tau2-bench at its pinned commit and installs it together with
    requirements/evals-tau2-voice.txt, in one resolution so tau2's own
    dependencies cannot move those pins. Its data/ stays in the export, where
    the runner points TAU2_DATA_DIR. Then extracts the caller and agent
    reference clips from LibriTTS-R, unless they are already there.
    """
    venv = venv_config.venv_path
    source = venv / TAU2_BENCH_DIR_NAME
    if not export_repo_commit(
        source, TAU2_BENCH_REPO, TAU2_BENCH_COMMIT, TAU2_BENCH_PATHS
    ):
        return False
    requirements = REQUIREMENTS_DIR / venv_config.requirements_file
    if (
        run_command(
            f"{UV_EXEC} pip install --managed-python "
            f"--python {venv_config.venv_python} '{source}' -r {requirements}",
            logger=logger,
        )
        != 0
    ):
        return False
    return (
        run_command(
            f"{venv_config.venv_python} {TAU2_VOICES_SCRIPT} "
            f"{venv / TAU2_VOICES_DIR_NAME}",
            logger=logger,
        )
        == 0
    )


def setup_agentic_traces(
    venv_config: VenvConfig,
    model_spec: "ModelSpec",  # noqa: F821
) -> bool:
    """Hook for AGENTIC_TRACES: clone InferenceX at the ModelSpec's pinned ref.

    The agentic-trace client is the AIPerf fork vendored in InferenceX (it owns
    the ``inferencex-agentx-mvp`` scenario and the Weka dataset loaders), so the
    pinned revision *is* part of the benchmark definition. The ref comes from
    the per-ModelSpec config rather than a module constant, which is why this
    runs as a setup hook -- ``VenvConfig.setup`` passes the resolved spec in.

    Re-entrant: an existing checkout already on the configured ref is left
    alone, and a different ref re-checkouts and re-installs so a run can never
    silently benchmark a client it was not pinned to.
    """
    from reference_config.agentic_traces.agentic_traces_config import (
        TraceSource,
        get_agentic_traces_config_or_template,
    )

    # The _or_template variant borrows the Kimi K2.7-Code config for
    # requirements-driven runs, so the InferenceX pin is available for them
    # too.
    config = get_agentic_traces_config_or_template(model_spec)
    if config is None:
        logger.error(
            "No agentic-traces config registered for model_id=%s. Add an entry "
            "to reference_config/agentic_traces/agentic_traces_config.py before "
            "running --workflow agentic_traces for this model.",
            getattr(model_spec, "model_id", "<unknown>"),
        )
        return False

    # The InferenceX AIPerf fork is only needed for inferencex_agentx runs. A
    # config whose runs are all SwarmOne relies solely on the swo-bench package
    # installed from agentic-traces.txt, so skip the multi-minute clone/install.
    if not any(
        run.trace_source is TraceSource.INFERENCEX_AGENTX for run in config.runs
    ):
        logger.info(
            "No InferenceX runs configured for model_id=%s; skipping InferenceX "
            "checkout (SwarmOne swo-bench is installed from agentic-traces.txt).",
            getattr(model_spec, "model_id", "<unknown>"),
        )
        return True

    git_ref = config.inferencex_git_ref
    repo_dir = venv_config.venv_path / "InferenceX"
    stamp_file = venv_config.venv_path / _INFERENCEX_REF_STAMP
    stamp = _inferencex_stamp(git_ref)

    if repo_dir.is_dir() and stamp_file.is_file():
        if stamp_file.read_text().strip() == stamp:
            # The stamp only says the patches were applied at setup time. Check
            # the tree on every run and re-apply if something reset it, so a
            # run never silently proceeds without them.
            if not _apply_inferencex_patches(repo_dir, logger):
                return False
            logger.info(
                "InferenceX already checked out at %s in %s; skipping setup.",
                git_ref,
                repo_dir,
            )
            return _patch_agentic_warmup(repo_dir, git_ref)
        logger.info(
            "InferenceX checkout is on a different ref than the configured %s; "
            "re-checking out and reinstalling.",
            git_ref,
        )

    if not repo_dir.is_dir():
        if (
            run_command(f"git clone {INFERENCEX_REPO_URL} {repo_dir}", logger=logger)
            != 0
        ):
            return False

    # Fetch everything before checkout: a bare `git checkout <sha>` fails on a
    # shallow/stale clone, and the pin may be newer than the initial clone.
    if run_command(f"git -C {repo_dir} fetch --tags origin", logger=logger) != 0:
        return False
    if run_command(f"git -C {repo_dir} checkout --force {git_ref}", logger=logger) != 0:
        logger.error(
            "Could not check out InferenceX ref %s. Verify the ref exists in %s.",
            git_ref,
            INFERENCEX_REPO_URL,
        )
        return False
    # The vendored aiperf lives in a submodule-bearing tree; without this the
    # editable install below imports a half-populated package.
    if (
        run_command(
            f"git -C {repo_dir} submodule update --init --recursive", logger=logger
        )
        != 0
    ):
        return False
    if not _apply_inferencex_patches(repo_dir, logger):
        return False

    logger.warning(
        "Installing the InferenceX AIPerf fork; this pulls transformers from "
        "git and may take 5 to 15+ minutes on first run ..."
    )
    agentic_requirements = repo_dir / "utils" / "agentic-benchmark" / "requirements.txt"
    vendored_aiperf = repo_dir / "utils" / "aiperf"
    if not vendored_aiperf.is_dir():
        logger.error(
            "Expected the vendored AIPerf fork at %s; the InferenceX layout at "
            "ref %s is not what this workflow expects.",
            vendored_aiperf,
            git_ref,
        )
        return False
    # One resolve pass for both so uv reconciles the fork's pins with the
    # agentic-benchmark helper deps instead of one clobbering the other.
    install_cmd = (
        f"{UV_EXEC} pip install --managed-python "
        f"--python {venv_config.venv_python} "
        f"--index-strategy unsafe-best-match "
        f"-r {agentic_requirements} -e {vendored_aiperf}"
    )
    if run_command(install_cmd, logger=logger) != 0:
        return False

    if not _patch_agentic_warmup(repo_dir, git_ref):
        return False

    stamp_file.write_text(f"{stamp}\n")
    logger.info("InferenceX ready at %s (ref %s)", repo_dir, git_ref)
    return True


def get_inferencex_repo_path(venv_config: VenvConfig) -> Path:
    """Location of the InferenceX checkout inside the AGENTIC_TRACES venv."""
    return venv_config.venv_path / "InferenceX"


def setup_evals_meta(
    venv_config: VenvConfig,
    model_spec: "ModelSpec",
) -> bool:
    """Hook for EVALS_META: clone llama-cookbook (LLM only) and prep datasets.

    Non-LLM model types reuse this venv only for ``work_dir`` placement.
    """
    if (
        model_spec.model_type == ModelType.AUDIO
        or model_spec.model_type == ModelType.CNN
        or model_spec.model_type == ModelType.IMAGE
        or model_spec.model_type == ModelType.EMBEDDING
        or model_spec.model_type == ModelType.TEXT_TO_SPEECH
    ):
        return True

    # Cookbook's editable install and IFEval need pkg_resources. Repair cached
    # environments too, before any cookbook import or editable install.
    if (
        run_command(
            [
                str(UV_EXEC),
                "pip",
                "install",
                "--managed-python",
                "--python",
                str(venv_config.venv_python),
                "setuptools>=77,<81",
            ],
            logger=logger,
        )
        != 0
    ):
        return False
    setup_succeeded = True
    cookbook_dir = venv_config.venv_path / "llama-cookbook"
    original_dir = os.getcwd()
    if cookbook_dir.is_dir():
        logger.info(f"The directory {cookbook_dir} exists.")
    else:
        logger.info(f"The directory {cookbook_dir} does not exist. Setting up ...")
        clone_cmd = (
            f"git clone https://github.com/meta-llama/llama-cookbook.git {cookbook_dir}"
        )
        setup_succeeded = run_command(clone_cmd, logger=logger) == 0 and setup_succeeded
        setup_succeeded = (
            run_command(
                f"{UV_EXEC} pip install --managed-python --python {venv_config.venv_python} -U pip",
                logger=logger,
            )
            == 0
            and setup_succeeded
        )
        # editable install is cwd-dependent, so it can't live in a requirements file
        os.chdir(cookbook_dir)
        setup_succeeded = (
            run_command(
                f"{UV_EXEC} pip install --managed-python --python {venv_config.venv_python} -e .",
                logger=logger,
            )
            == 0
            and setup_succeeded
        )
        logger.warning("this might take 5 to 15+ minutes to install on first run ...")
        setup_succeeded = (
            install_requirements(venv_config, "evals-meta.txt") and setup_succeeded
        )
    # Fail before sending evaluation requests if sentence scoring cannot run.
    # Use the venv's standard NLTK data path; do not relax NLTK proxy checks.
    if (
        not setup_succeeded
        or run_command(
            [
                str(venv_config.venv_python),
                str(get_repo_root_path() / "scripts" / "setup_nltk_data.py"),
            ],
            logger=logger,
        )
        != 0
    ):
        os.chdir(original_dir)
        return False
    meta_eval_dir = (
        cookbook_dir
        / "end-to-end-use-cases"
        / "benchmarks"
        / "llm_eval_harness"
        / "meta_eval"
    )
    meta_eval_data_dir = meta_eval_dir / f"work_dir_{model_spec.model_name}"
    if not meta_eval_data_dir.exists():
        # PyYAML is only needed by this meta-eval setup hook, not by every
        # caller of ``workflow_venvs``.
        import yaml

        logger.info(f"preparing meta eval datasets for: {meta_eval_data_dir}")
        os.chdir(meta_eval_dir)
        yaml_path = meta_eval_dir / "eval_config.yaml"
        with open(yaml_path, "r") as f:
            config = yaml.safe_load(f)

        # 3.3 reuses 3.1 evals; vision variants fall back to 3.2-3B
        _model_name = model_spec.hf_model_repo
        if _model_name == "meta-llama/Llama-3.2-11B-Vision-Instruct":
            _model_name = _model_name.replace("-3.2-11B-Vision-", "-3.2-3B-")
        elif _model_name == "meta-llama/Llama-3.2-90B-Vision-Instruct":
            _model_name = _model_name.replace("-3.2-90B-Vision-", "-3.2-3B-")
        _model_name = _model_name.replace("-3.3-", "-3.1-")
        logger.info(f"model_name: {_model_name}")

        config["work_dir"] = str(meta_eval_data_dir)
        config["model_name"] = _model_name
        config["evals_dataset"] = f"{_model_name}-evals"

        with open(yaml_path, "w") as f:
            yaml.safe_dump(config, f)

        # requires HF AUTH
        return_code = run_command(
            f"{venv_config.venv_python} prepare_meta_eval.py --config_path ./eval_config.yaml",
            logger=logger,
        )
        if return_code != 0:
            logger.warning(
                f"Failed to prepare meta eval datasets for: {meta_eval_data_dir}, continuing..."
            )
    # The model-specific data lives at meta_eval_data_dir (work_dir_<model_name>/).
    # IFEval (and likely others) hard-code ./work_dir relative to lm-eval's cwd,
    # so run_evals.py creates a per-PID staging dir with a 'work_dir' symlink
    # pointing here at command-build time. We do NOT write to a shared
    # .venv_evals_meta/work_dir/ here — that previously raced across parallel
    # model invocations and produced spurious FileNotFoundError for tasks (e.g.
    # meta_ifeval) when a sibling model's data overwrote the shared dir.
    os.chdir(original_dir)
    return setup_succeeded


def verify_evals_common_lm_eval(
    venv_config: VenvConfig,
    model_spec: ModelSpec,
) -> bool:
    """Fail closed unless EVALS_COMMON installed the reviewed harness commit.

    PEP 610 requires direct-URL installs to retain their resolved VCS commit in
    ``direct_url.json``. Printing that record puts the immutable dependency in
    every setup log; comparing it here prevents a stale persistent venv or an
    installer regression from silently running a different harness.
    """
    del model_spec
    probe = f"""
import importlib.metadata
import json

expected = {EVALS_COMMON_LM_EVAL_COMMIT!r}
dist = importlib.metadata.distribution("lm-eval")
record = json.loads(dist.read_text("direct_url.json"))
actual = record.get("vcs_info", {{}}).get("commit_id")
print(json.dumps({{"distribution": dist.metadata["Name"], "commit_id": actual}}, sort_keys=True))
if actual != expected:
    raise SystemExit(f"lm-eval commit mismatch: expected {{expected}}, installed {{actual}}")
"""
    return (
        run_command(
            [str(venv_config.venv_python), "-c", probe],
            logger=logger,
        )
        == 0
    )


def setup_evals_common(
    venv_config: VenvConfig,
    model_spec: ModelSpec,
) -> bool:
    """Verify the pinned harness, then stage the NLTK Punkt data IFEval scores with.

    ifeval / leaderboard_ifeval run in this venv, and NLTK's own downloader is
    refused by the runner proxy ("Security Violation" loading punkt_tab), so
    scoring failed after every response had been generated. Same staging step
    setup_evals_meta runs (ported from #5234).
    """
    if not verify_evals_common_lm_eval(venv_config, model_spec):
        return False
    return (
        run_command(
            [
                str(venv_config.venv_python),
                str(get_repo_root_path() / "scripts" / "setup_nltk_data.py"),
            ],
            logger=logger,
        )
        == 0
    )


# Pinned vLLM tags for the benchmark client venvs. Each must match the vllm==
# pin in its requirements file (structured-output scripts are fetched from
# vllm-project/vllm@v<pin>/benchmarks at setup time):
#   VLLM_PIN_VERSION       <-> requirements/benchmarks-vllm.txt
#   FORGE_VLLM_PIN_VERSION <-> requirements/benchmarks-vllm-forge.txt
VLLM_PIN_VERSION = "0.13.0"
FORGE_VLLM_PIN_VERSION = "0.19.1"


def _vllm_benchmarks_raw_base(pin_version: str) -> str:
    return (
        f"https://raw.githubusercontent.com/vllm-project/vllm/v{pin_version}/benchmarks"
    )


# (relative_path_in_vllm_repo, relative_path_in_work_dir)
STRUCTURED_OUTPUT_FETCH_FILES = (
    (
        "benchmark_serving_structured_output.py",
        "benchmark_serving_structured_output.py",
    ),
    ("backend_request_func.py", "backend_request_func.py"),
    (
        "structured_schemas/structured_schema_1.json",
        "structured_schemas/structured_schema_1.json",
    ),
)

# Filename of the structured-output benchmark script downloaded into the
# BENCHMARKS_VLLM venv work_dir by fetch_structured_output_scripts().
# Used to locate the structured-output benchmark script at run time.
STRUCTURED_OUTPUT_SCRIPT_NAME = "benchmark_serving_structured_output.py"


def _force_identity_encoding(client_path: Path) -> None:
    """Add Accept-Encoding: identity to the vendored benchmark client.

    The downloaded backend_request_func.py sends aiohttp's default headers,
    which advertise gzip. Gateways (e.g. console.tenstorrent.com) compress SSE
    for gzip-accepting clients and buffer each response until generation
    completes, so every chunk arrives at once and TTFT/TPOT/ITL are garbage.
    The script has no --header passthrough, so patch the headers dict instead.
    """
    text = client_path.read_text()
    if '"Accept-Encoding"' in text:
        return
    anchor = '"Content-Type": "application/json",'
    patched = text.replace(
        anchor, anchor + '\n            "Accept-Encoding": "identity",'
    )
    if patched == text:
        logger.warning(
            f"could not patch Accept-Encoding into {client_path}; "
            "streaming metrics may be invalid behind compressing gateways"
        )
        return
    client_path.write_text(patched)


def _fetch_structured_output_scripts(
    venv_config: "VenvConfig",
    pin_version: str,
) -> bool:
    """Fetch the structured-output benchmark driver scripts for ``pin_version``.

    They aren't published on PyPI, so they're pulled from the matching vLLM
    source tag at venv setup time rather than vendored into this repo.
    """
    work_dir = venv_config.venv_path / "work_dir"
    raw_base = _vllm_benchmarks_raw_base(pin_version)
    for src_rel, dst_rel in STRUCTURED_OUTPUT_FETCH_FILES:
        dst = work_dir / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"{raw_base}/{src_rel}"
        return_code = run_command(
            f"curl -fSL --retry 3 --retry-delay 5 --retry-connrefused {url} -o {dst}",
            logger=logger,
        )
        if return_code != 0:
            return False
        if dst_rel == "backend_request_func.py":
            _force_identity_encoding(dst)
    return True


def fetch_structured_output_scripts(
    venv_config: "VenvConfig",
    model_spec: "ModelSpec",
) -> bool:
    """Hook for BENCHMARKS_VLLM: fetch scripts pinned to VLLM_PIN_VERSION."""
    logger.info("running fetch_structured_output_scripts() ...")
    return _fetch_structured_output_scripts(venv_config, VLLM_PIN_VERSION)


def fetch_structured_output_scripts_forge(
    venv_config: "VenvConfig",
    model_spec: "ModelSpec",
) -> bool:
    """Hook for BENCHMARKS_VLLM_FORGE: fetch scripts pinned to FORGE_VLLM_PIN_VERSION."""
    logger.info("running fetch_structured_output_scripts_forge() ...")
    return _fetch_structured_output_scripts(venv_config, FORGE_VLLM_PIN_VERSION)


_venv_config_list = [
    # Pure pip install
    VenvConfig(
        venv_type=WorkflowVenvType.EVALS_RUN_SCRIPT,
        requirements_file="evals-run-script.txt",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.STRESS_TESTS_RUN_SCRIPT,
        requirements_file="stress-tests-run-script.txt",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.STRESS_TESTS,
        requirements_file="stress-tests-run-script.txt",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.BENCHMARKS_RUN_SCRIPT,
        requirements_file="benchmarks-run-script.txt",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.TESTS_RUN_SCRIPT,
        requirements_file="tests-run-script.txt",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.EVALS_COMMON,
        requirements_file="evals-common.txt",
        setup_function=setup_evals_common,
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.EVALS_VISION,
        requirements_file="evals-vision.txt",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.EVALS_AUDIO,
        requirements_file="evals-audio.txt",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.EVALS_EMBEDDING,
        requirements_file="evals-embedding.txt",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.EVALS_SEED_TTS,
        requirements_file="evals-seed-tts.txt",
        setup_function=setup_evals_seed_tts,
    ),
    # 3.12: tau2-bench v2.0.0 requires >=3.12,<3.14.
    VenvConfig(
        venv_type=WorkflowVenvType.EVALS_TAU2_VOICE,
        requirements_file="evals-tau2-voice.txt",
        python_version="3.12",
        setup_function=setup_evals_tau2_voice,
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.REPORTS_RUN_SCRIPT,
        requirements_file="reports-run-script.txt",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.EVALS_AGENTIC,
        requirements_file="evals-agentic.txt",
        python_version="3.12",
        setup_function=setup_evals_agentic,
    ),
    # 3.12: the verifier's pyproject requires >=3.12.
    VenvConfig(
        venv_type=WorkflowVenvType.MINIMAX_VERIFIER,
        requirements_file="minimax-verifier.txt",
        python_version="3.12",
        setup_function=setup_minimax_verifier,
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.WORKFLOW_RUN_SCRIPT,
        requirements_file="workflow-run-script.txt",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.PREFIX_CACHE,
        requirements_file="prefix-cache.txt",
        extra_dirs=("artifacts",),
        python_version="3.11",
    ),
    # 3.12: the InferenceX AIPerf fork requires >=3.10,<3.14 and its agentic
    # scenario is only exercised on 3.12 upstream.
    VenvConfig(
        venv_type=WorkflowVenvType.AGENTIC_TRACES,
        requirements_file="agentic-traces.txt",
        extra_dirs=("artifacts",),
        python_version="3.12",
        setup_function=setup_agentic_traces,
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.LLM_VLLM,
        requirements_file="llm-vllm.txt",
        # Force transformers 5.x past vllm==0.13.0's `transformers<5` cap so the
        # gemma-4 tokenizer loads; keeps vllm (and the bench-serve client) at
        # 0.13.0 for every other model. See llm-vllm-overrides.txt.
        overrides_file="llm-vllm-overrides.txt",
        extra_dirs=("artifacts",),
        python_version="3.11",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.LLM_VLLM_TOKEN_TIMING,
        requirements_file="llm-vllm-token-timing.txt",
        extra_dirs=("artifacts",),
        python_version="3.11",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.LLM_GUIDELLM,
        requirements_file="llm-guidellm.txt",
        extra_dirs=("artifacts",),
        python_version="3.11",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.LLM_AIPERF,
        requirements_file="llm-aiperf.txt",
        extra_dirs=("artifacts",),
        python_version="3.11",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.SPEC_DECODE,
        requirements_file="spec-decode.txt",
        extra_dirs=("artifacts",),
        python_version="3.11",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.HF_SETUP,
        requirements_file="hf-setup.txt",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.SYSTEM_SOFTWARE_VALIDATION,
        requirements_file="system-software-validation.txt",
        python_version="3.11",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.TT_SMI,
        requirements_file="tt-smi.txt",
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.TT_TOPOLOGY,
        requirements_file="tt-topology.txt",
    ),
    # Pip install + sub-directory
    VenvConfig(
        venv_type=WorkflowVenvType.BENCHMARKS_VLLM,
        requirements_file="benchmarks-vllm.txt",
        extra_dirs=("work_dir",),
        python_version="3.11",
        setup_function=fetch_structured_output_scripts,
    ),
    # Forge-only benchmark client on newer vllm/transformers so forge tokenizers
    # load. benchmark_config.py routes forge-engine models here.
    VenvConfig(
        venv_type=WorkflowVenvType.BENCHMARKS_VLLM_FORGE,
        requirements_file="benchmarks-vllm-forge.txt",
        extra_dirs=("work_dir",),
        python_version="3.11",
        setup_function=fetch_structured_output_scripts_forge,
    ),
    VenvConfig(
        venv_type=WorkflowVenvType.BENCHMARKS_GENAI_PERF,
        extra_dirs=("artifacts",),
        setup_function=check_docker_available,
    ),
    # Custom Python work; pip handled inside the hook (model-type dependent).
    # No extra_dirs — `run_evals.py` materializes a per-invocation staging
    # dir at command-build time (see EVALS_META branch in build_eval_command).
    VenvConfig(
        venv_type=WorkflowVenvType.EVALS_META,
        setup_function=setup_evals_meta,
    ),
]

VENV_CONFIGS = map_configs_by_attr(config_list=_venv_config_list, attr="venv_type")
