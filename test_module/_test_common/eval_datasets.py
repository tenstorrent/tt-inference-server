# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Where an eval dataset is read from: its private copy, else its public one.

Each model's eval data is on Hugging Face twice. ``<name>-refs-internal`` is
private to the Tenstorrent org and holds everything. ``<name>-refs`` is the
public copy: the same cases, references and scores, without the third-party
input images we may not redistribute. The edit models' copies say how to
rebuild those inputs instead (``cases/inputs.json``): each input's source
benchmark (GEdit-Bench or OmniContext, at a pinned revision), the item it is
(``task_type`` and ``key``, or ``key`` and ``index``), the steps that prepared
it and the hash of its pixels.

A run reads the internal copy. Where that copy is not readable (no token, or a
token without access: Hugging Face answers 401, 403 or, for a private repo,
404), it reads the public copy, and for an edit model downloads the source
benchmarks whole, picks each input by its index and prepares it as the GPU
reference's input was, checking its pixel hash. Any other error, such as no
network, is raised: the public copy would not help.

``TT_EVAL_DATA_COPY=internal`` or ``public`` picks a copy without trying the
other (a host known to have no access, and the check that both copies give the
same data, scripts/check_eval_data_copies.py).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)

COPY_ENV = "TT_EVAL_DATA_COPY"
COPIES = ("internal", "public")
# Where an edit model's rebuilt inputs, and the folder that joins them with the
# public copy's files, are kept.
CACHE_ENV = "TT_EVAL_DATA_CACHE"
# HTTP statuses that mean "not readable with this token", for which the public
# copy is the answer.
_ACCESS_STATUSES = (401, 403)


@dataclass(frozen=True)
class DatasetCopy:
    repo: str
    revision: str


@dataclass(frozen=True)
class EvalDataset:
    internal: DatasetCopy
    public: DatasetCopy
    # The public copy leaves out third-party inputs; its cases/inputs.json
    # rebuilds them.
    rebuilds_inputs: bool = False

    def copy(self, name: str) -> DatasetCopy:
        if name not in COPIES:
            raise ValueError(f"{COPY_ENV}={name!r}; expected one of {COPIES}")
        return self.internal if name == "internal" else self.public


# The copy each dataset was read from in this process, once chosen.
_chosen: dict[EvalDataset, str] = {}


def _token() -> str | None:
    return os.environ.get("HF_TOKEN") or None


def is_access_error(error: BaseException) -> bool:
    """Whether ``error`` means the repo is not readable with this token."""
    from huggingface_hub.errors import (
        GatedRepoError,
        HfHubHTTPError,
        RepositoryNotFoundError,
    )

    if isinstance(error, (RepositoryNotFoundError, GatedRepoError)):
        return True
    response = getattr(error, "response", None)
    return (
        isinstance(error, HfHubHTTPError)
        and response is not None
        and response.status_code in _ACCESS_STATUSES
    )


def copy_name(dataset: EvalDataset) -> str:
    """The copy ``dataset`` is read from: forced, already chosen, or internal first."""
    forced = os.environ.get(COPY_ENV)
    if forced:
        dataset.copy(forced)  # validates the name
        return forced
    return _chosen.get(dataset, "internal")


def current_copy(dataset: EvalDataset) -> DatasetCopy:
    return dataset.copy(copy_name(dataset))


def _download(copy: DatasetCopy, patterns: Iterable[str]) -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            copy.repo,
            repo_type="dataset",
            revision=copy.revision,
            allow_patterns=list(patterns),
            token=_token(),
        )
    )


def snapshot(dataset: EvalDataset, patterns: Iterable[str]) -> tuple[str, Path]:
    """The files matching ``patterns`` from the copy that is readable here.

    Returns the copy's name and its local folder (the Hugging Face cache).
    """
    patterns = list(patterns)
    name = copy_name(dataset)
    try:
        root = _download(dataset.copy(name), patterns)
    except Exception as error:
        if name != "internal" or os.environ.get(COPY_ENV) or not is_access_error(error):
            raise
        logger.warning(
            f"{dataset.internal.repo} is not readable here ({type(error).__name__}); "
            f"reading its public copy {dataset.public.repo} instead"
        )
        name = "public"
        root = _download(dataset.public, patterns)
    _chosen[dataset] = name
    return name, root


# --- Rebuilding an edit model's inputs from their source benchmarks ----------
#
# The steps the GPU references' inputs were prepared with, as the public
# copies' tools/fetch_inputs.py has them; an input's ``steps`` lists them in
# order, each as [name, *args].

QWEN_VAE_AREA = 1024 * 1024
KLEIN_MAX_AREA = 1024 * 1024
KLEIN_MULTIPLE_OF = 16


def _calculate_dimensions(target_area: int, ratio: float) -> tuple[int, int]:
    width = math.sqrt(target_area * ratio)
    height = width / ratio
    return round(width / 32) * 32, round(height / 32) * 32


def _qwen_vae_size(width: int, height: int) -> tuple[int, int]:
    """diffusers' QwenImageEditPlusPipeline VAE input size for the shape."""
    size = _calculate_dimensions(QWEN_VAE_AREA, width / height)
    for _ in range(10):
        again = _calculate_dimensions(QWEN_VAE_AREA, size[0] / size[1])
        if again == size:
            return size
        size = again
    raise ValueError(f"no fixed size for {width}x{height}")


def _qwen(image, crop: str | None = None):
    """Center crop to ``crop`` (``W:H``) if given; Lanczos to about 1 MP, sides
    multiples of 32."""
    from PIL import Image

    if crop:
        width, height = image.size
        w_ratio, h_ratio = crop.split(":")
        target = int(w_ratio) / int(h_ratio)
        if width / height > target:
            w, h = round(height * target), height
        else:
            w, h = width, round(width / target)
        left, top = (width - w) // 2, (height - h) // 2
        image = image.crop((left, top, left + w, top + h))
    size = _qwen_vae_size(*image.size)
    return image if image.size == size else image.resize(size, Image.Resampling.LANCZOS)


def _klein(image):
    """FLUX.2 klein's reference preparation: Lanczos down to at most 1 MP, then
    center crop to multiples of 16."""
    from PIL import Image

    width, height = image.size
    if width * height > KLEIN_MAX_AREA:
        scale = math.sqrt(KLEIN_MAX_AREA / (width * height))
        image = image.resize(
            (int(width * scale), int(height * scale)), Image.Resampling.LANCZOS
        )
        width, height = image.size
    w = width // KLEIN_MULTIPLE_OF * KLEIN_MULTIPLE_OF
    h = height // KLEIN_MULTIPLE_OF * KLEIN_MULTIPLE_OF
    left, top = (width - w) // 2, (height - h) // 2
    return image.crop((left, top, left + w, top + h))


def _klein_square(image, side: int):
    """Center crop square; Lanczos to ``side``."""
    from PIL import Image

    width, height = image.size
    crop = min(width, height)
    left, top = (width - crop) // 2, (height - crop) // 2
    image = image.crop((left, top, left + crop, top + crop))
    return image.resize((side, side), Image.Resampling.LANCZOS)


def _flux3(image, width: int, height: int):
    """FLUX 3 Image Klein's shared resize: center crop to ``width:height``,
    Lanczos to ``(width, height)``."""
    from PIL import Image

    src_w, src_h = image.size
    if src_w * height > src_h * width:
        crop_w = round(src_h * width / height)
        left = (src_w - crop_w) // 2
        image = image.crop((left, 0, left + crop_w, src_h))
    else:
        crop_h = round(src_w * height / width)
        top = (src_h - crop_h) // 2
        image = image.crop((0, top, src_w, top + crop_h))
    return image.resize((width, height), Image.Resampling.LANCZOS)


STEPS = {"qwen": _qwen, "klein": _klein, "klein_square": _klein_square, "flux3": _flux3}


def _detach(image):
    """The pixels alone, as if saved to PNG and read back: no metadata carried on."""
    from PIL import Image

    return Image.frombytes(image.mode, image.size, image.tobytes())


def prepare(data: bytes, steps: list) -> tuple[object, bytes | None]:
    """The prepared image, and the source's ICC profile, which the prepared PNG
    keeps (no step applies it)."""
    from PIL import Image

    source = Image.open(io.BytesIO(data))
    source.load()
    icc_profile = source.info.get("icc_profile")
    image = _detach(source.convert("RGB"))
    for name, *args in steps:
        image = _detach(STEPS[name](image, *args))
    return image, icc_profile


def pixels_sha256(image) -> str:
    """The hash of the decoded pixels, not the file: another PNG encoder passes."""
    image = image.convert("RGB")
    header = f"RGB {image.size[0]}x{image.size[1]}\n".encode()
    return hashlib.sha256(header + image.tobytes()).hexdigest()


def _read_arrow(folder: Path, columns: list[str]) -> list[dict]:
    import pyarrow as pa

    rows = []
    for path in sorted(folder.rglob("data-*.arrow")):
        with pa.memory_map(str(path)) as source:
            try:
                table = pa.ipc.open_stream(source).read_all()
            except pa.ArrowInvalid:
                table = pa.ipc.open_file(source).read_all()
        rows += table.select(columns).to_pylist()
    return rows


def load_sources(sources: dict, needed: Iterable[str]) -> dict[str, dict]:
    """Each needed benchmark, downloaded whole at its pinned revision, by item:
    GEdit-Bench by ``(task_type, key)`` (its English rows), OmniContext by
    ``(key, index)``."""
    from huggingface_hub import snapshot_download

    out = {}
    for name in sorted(set(needed)):
        spec = sources[name]
        folder = Path(
            snapshot_download(
                spec["repo"],
                repo_type="dataset",
                revision=spec["revision"],
                token=_token(),
            )
        )
        if name == "gedit":
            rows = _read_arrow(
                folder, ["task_type", "key", "instruction_language", "input_image"]
            )
            out[name] = {
                (row["task_type"], row["key"]): row["input_image"]["bytes"]
                for row in rows
                if row["instruction_language"] == "en"
            }
        elif name == "omnicontext":
            rows = _read_arrow(folder, ["key", "input_images"])
            out[name] = {
                (row["key"], index): image["bytes"]
                for row in rows
                for index, image in enumerate(row["input_images"])
            }
        else:
            raise ValueError(f"unknown input source {name!r}")
    return out


def _source_bytes(images: dict[str, dict], entry: dict) -> bytes:
    if entry["source"] == "gedit":
        item = (entry["task_type"], entry["key"])
    else:
        item = (entry["key"], entry["index"])
    try:
        return images[entry["source"]][item]
    except KeyError:
        raise ValueError(f"{entry['source']} has no item {item}") from None


def _matches(path: Path, entry: dict) -> bool:
    from PIL import Image

    if not path.is_file():
        return False
    with Image.open(path) as image:
        image.load()
        return pixels_sha256(image) == entry["pixels_sha256"]


def rebuild_inputs(spec: dict, paths: Iterable[str], out: Path) -> list[str]:
    """Write each of ``paths`` that ``spec`` (a ``cases/inputs.json``) rebuilds
    under ``out``, prepared from its source and checked against its pixel hash.

    An input already there with the right pixels is kept. Returns the paths
    ``spec`` rebuilds; raises ValueError if one comes out with other pixels.
    """
    entries = {path: spec["inputs"][path] for path in paths if path in spec["inputs"]}
    todo = {path: e for path, e in entries.items() if not _matches(out / path, e)}
    if todo:
        logger.info(
            f"Rebuilding {len(todo)} of {len(entries)} inputs from "
            f"{', '.join(sorted({spec['sources'][e['source']]['repo'] for e in todo.values()}))}"
        )
        images = load_sources(spec["sources"], {e["source"] for e in todo.values()})
        bad = []
        for path, entry in sorted(todo.items()):
            image, icc_profile = prepare(_source_bytes(images, entry), entry["steps"])
            if pixels_sha256(image) != entry["pixels_sha256"]:
                bad.append(path)
                continue
            target = out / path
            target.parent.mkdir(parents=True, exist_ok=True)
            extra = {"icc_profile": icc_profile} if icc_profile else {}
            image.save(target, format="PNG", **extra)
        if bad:
            raise ValueError(
                f"{len(bad)} rebuilt inputs don't match their recorded pixels, so "
                f"they are not the GPU reference's inputs: {', '.join(bad[:5])}"
            )
    return sorted(entries)


def cache_dir(copy: DatasetCopy) -> Path:
    base = (
        os.environ.get(CACHE_ENV)
        or Path.home() / ".cache" / "tt-inference-server" / "eval-data"
    )
    return Path(base) / f"{copy.repo.replace('/', '--')}@{copy.revision}"


def with_rebuilt_inputs(copy: DatasetCopy, root: Path, paths: Iterable[str]) -> Path:
    """A folder with the public copy's files at ``root`` and ``paths`` rebuilt.

    The copy's own files are linked from the Hugging Face cache; the rebuilt
    inputs are kept beside it, so a later run rebuilds only what is missing.
    """
    spec = json.loads((root / "cases" / "inputs.json").read_text())
    base = cache_dir(copy)
    rebuilt = base / "rebuilt"
    rebuild_inputs(spec, paths, rebuilt)
    view = base / "view"
    for folder in (root, rebuilt):
        for source in folder.rglob("*"):
            if source.is_dir():
                continue
            target = view / source.relative_to(folder)
            if target.is_symlink() or target.exists():
                if target.resolve() == source.resolve():
                    continue
                target.unlink()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source.resolve())
    return view
