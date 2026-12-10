# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""eval_datasets: the internal copy first, the public one where it is not
readable, and an edit model's inputs rebuilt from their source benchmarks."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from test_module._test_common import eval_datasets as ed
from test_module._test_common import image_eval_data

INTERNAL = ed.DatasetCopy("org/data-internal", "a" * 40)
PUBLIC = ed.DatasetCopy("org/data", "b" * 40)
DATASET = ed.EvalDataset(internal=INTERNAL, public=PUBLIC, rebuilds_inputs=True)


def http_error(cls_name: str, status: int) -> Exception:
    from huggingface_hub import errors

    response = SimpleNamespace(
        status_code=status, headers={}, url="https://x", request=None
    )
    return getattr(errors, cls_name)("boom", response=response)


@pytest.fixture(autouse=True)
def fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(ed, "_chosen", {})
    monkeypatch.delenv(ed.COPY_ENV, raising=False)
    monkeypatch.setenv(ed.CACHE_ENV, str(tmp_path / "cache"))


def fake_download(monkeypatch, folders: dict, fail: Exception | None = None):
    """_download from local folders by repo; the internal copy raises ``fail``."""
    calls = []

    def download(copy, patterns):
        calls.append(copy.repo)
        if fail is not None and copy == INTERNAL:
            raise fail
        return folders[copy.repo]

    monkeypatch.setattr(ed, "_download", download)
    return calls


# --- Which copy ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("cls_name", "status"),
    [
        ("RepositoryNotFoundError", 404),
        ("GatedRepoError", 403),
        ("HfHubHTTPError", 401),
        ("HfHubHTTPError", 403),
    ],
)
def test_an_unreadable_internal_copy_falls_back_to_the_public_one(
    monkeypatch, tmp_path, cls_name, status
):
    calls = fake_download(
        monkeypatch, {PUBLIC.repo: tmp_path}, fail=http_error(cls_name, status)
    )
    assert ed.snapshot(DATASET, ["cases/*"]) == ("public", tmp_path)
    # Chosen once: the next fetch goes straight to the public copy.
    assert ed.snapshot(DATASET, ["refs/*"]) == ("public", tmp_path)
    assert calls == [INTERNAL.repo, PUBLIC.repo, PUBLIC.repo]
    assert ed.current_copy(DATASET) == PUBLIC


@pytest.mark.parametrize(
    "error", [ConnectionError("no network"), http_error("HfHubHTTPError", 500)]
)
def test_other_errors_are_raised(monkeypatch, tmp_path, error):
    fake_download(monkeypatch, {PUBLIC.repo: tmp_path}, fail=error)
    with pytest.raises(type(error)):
        ed.snapshot(DATASET, ["cases/*"])


def test_a_readable_internal_copy_is_read(monkeypatch, tmp_path):
    calls = fake_download(monkeypatch, {INTERNAL.repo: tmp_path})
    assert ed.snapshot(DATASET, ["cases/*"]) == ("internal", tmp_path)
    assert calls == [INTERNAL.repo]


def test_a_forced_copy_is_read_and_never_swapped(monkeypatch, tmp_path):
    monkeypatch.setenv(ed.COPY_ENV, "public")
    calls = fake_download(monkeypatch, {PUBLIC.repo: tmp_path})
    assert ed.snapshot(DATASET, ["cases/*"]) == ("public", tmp_path)
    assert calls == [PUBLIC.repo]

    monkeypatch.setenv(ed.COPY_ENV, "internal")
    fake_download(monkeypatch, {}, fail=http_error("RepositoryNotFoundError", 404))
    with pytest.raises(Exception, match="boom"):
        ed.snapshot(DATASET, ["cases/*"])

    monkeypatch.setenv(ed.COPY_ENV, "elsewhere")
    with pytest.raises(ValueError, match=ed.COPY_ENV):
        ed.snapshot(DATASET, ["cases/*"])


# --- Rebuilding inputs -----------------------------------------------------------


def png_bytes(size=(1200, 900), color=(200, 30, 60)) -> bytes:
    import io

    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def spec_for(entries: dict[str, dict]) -> dict:
    """An inputs.json whose hashes are what ``prepare`` makes of the fake sources."""
    sources = fake_sources()
    for entry in entries.values():
        image, _ = ed.prepare(ed._source_bytes(sources, entry), entry["steps"])
        entry["pixels_sha256"] = ed.pixels_sha256(image)
    return {
        "sources": {
            "gedit": {"repo": "stepfun-ai/GEdit-Bench", "revision": "c" * 40},
            "omnicontext": {"repo": "OmniGen2/OmniContext", "revision": "d" * 40},
        },
        "inputs": entries,
    }


def fake_sources() -> dict:
    return {
        "gedit": {("color_alter", "k1"): png_bytes()},
        "omnicontext": {("scene", 0): png_bytes((640, 960), (10, 120, 220))},
    }


ENTRIES = {
    "inputs/gedit/color_alter/k1.png": {
        "source": "gedit",
        "task_type": "color_alter",
        "key": "k1",
        "steps": [["klein"]],
    },
    "inputs/omnicontext/scene_0.png": {
        "source": "omnicontext",
        "key": "scene",
        "index": 0,
        "steps": [["qwen", "1:1"]],
    },
}


def test_inputs_are_rebuilt_by_index_and_checked(monkeypatch, tmp_path):
    spec = spec_for(json.loads(json.dumps(ENTRIES)))
    loads = []
    monkeypatch.setattr(
        ed, "load_sources", lambda s, n: loads.append(set(n)) or fake_sources()
    )
    paths = ed.rebuild_inputs(spec, [*ENTRIES, "inputs/bfl/hosted.png"], tmp_path)
    assert paths == sorted(ENTRIES)
    assert loads == [{"gedit", "omnicontext"}]
    with Image.open(tmp_path / "inputs/gedit/color_alter/k1.png") as image:
        assert image.size == (1168, 880)  # klein: 1 MP at most, multiples of 16
    with Image.open(tmp_path / "inputs/omnicontext/scene_0.png") as image:
        assert image.size == (1024, 1024)  # qwen: square crop, ~1 MP

    # Already there with the right pixels: nothing is downloaded again.
    ed.rebuild_inputs(spec, ENTRIES, tmp_path)
    assert len(loads) == 1


def test_an_input_with_other_pixels_is_refused(monkeypatch, tmp_path):
    spec = spec_for(json.loads(json.dumps(ENTRIES)))
    spec["inputs"]["inputs/gedit/color_alter/k1.png"]["pixels_sha256"] = "0" * 64
    monkeypatch.setattr(ed, "load_sources", lambda s, n: fake_sources())
    with pytest.raises(ValueError, match="not the GPU reference's inputs"):
        ed.rebuild_inputs(spec, ENTRIES, tmp_path)
    assert not (tmp_path / "inputs/gedit/color_alter/k1.png").exists()


def test_a_missing_source_item_is_named(monkeypatch, tmp_path):
    entries = {
        "inputs/x.png": {
            **ENTRIES["inputs/gedit/color_alter/k1.png"],
            "key": "nope",
            "pixels_sha256": "0",
        }
    }
    monkeypatch.setattr(ed, "load_sources", lambda s, n: fake_sources())
    with pytest.raises(ValueError, match="no item"):
        ed.rebuild_inputs({**spec_for({}), "inputs": entries}, entries, tmp_path)


@pytest.mark.parametrize(
    ("size", "steps", "expected"),
    [
        ((1000, 1000), [["qwen", None]], (1024, 1024)),
        ((1600, 900), [["qwen", "4:3"]], (1184, 896)),
        ((800, 600), [["klein"]], (800, 592)),
        ((800, 600), [["klein"], ["klein_square", 512]], (512, 512)),
        ((800, 600), [["flux3", 1024, 768]], (1024, 768)),
    ],
)
def test_preparation_steps(size, steps, expected):
    image, icc = ed.prepare(png_bytes(size), steps)
    assert image.size == expected
    assert icc is None


# --- Loading an image model's cases from the public copy ---------------------------


def write_dataset(root: Path, hosted_inputs: bool) -> None:
    case = {
        "case_id": "e1",
        "prompt": "make it blue",
        "images": list(ENTRIES)[:1] + ["inputs/bfl/hosted.png"],
        "dev": True,
        "ci": True,
    }
    (root / "cases").mkdir(parents=True)
    (root / "cases/manifest.json").write_text(json.dumps([case]))
    (root / "refs/r1").mkdir(parents=True)
    (root / "refs/r1/index.json").write_text(json.dumps([{"case_id": "e1"}]))
    (root / "refs/r1/e1.png").write_bytes(png_bytes((64, 64)))
    (root / "inputs/bfl").mkdir(parents=True)
    (root / "inputs/bfl/hosted.png").write_bytes(png_bytes((32, 32)))
    if hosted_inputs:
        target = root / list(ENTRIES)[0]
        target.parent.mkdir(parents=True)
        image, _ = ed.prepare(png_bytes(), [["klein"]])
        image.save(target, format="PNG")
    else:
        spec = spec_for(
            json.loads(json.dumps({list(ENTRIES)[0]: ENTRIES[list(ENTRIES)[0]]}))
        )
        (root / "cases/inputs.json").write_text(json.dumps(spec))


def test_load_cases_reads_the_same_files_from_either_copy(monkeypatch, tmp_path):
    internal, public = tmp_path / "internal", tmp_path / "public"
    write_dataset(internal, hosted_inputs=True)
    write_dataset(public, hosted_inputs=False)
    monkeypatch.setitem(image_eval_data.EVAL_DATA, "m/edit", DATASET)
    monkeypatch.setattr(ed, "load_sources", lambda s, n: fake_sources())

    def read(root: Path, cases: list[dict]) -> dict:
        paths = [p for c in cases for p in c["images"]] + ["refs/r1/e1.png"]
        return {p: Image.open(root / p).tobytes() for p in paths}

    fake_download(monkeypatch, {INTERNAL.repo: internal})
    root_i, cases_i = image_eval_data.load_cases("m/edit", "ci", "refs/r1")

    monkeypatch.setattr(ed, "_chosen", {})
    fake_download(
        monkeypatch,
        {PUBLIC.repo: public},
        fail=http_error("RepositoryNotFoundError", 404),
    )
    root_p, cases_p = image_eval_data.load_cases("m/edit", "ci", "refs/r1")

    assert (
        root_i == internal and root_p != public
    )  # the public one joins rebuilt inputs
    assert cases_i == cases_p
    assert read(root_i, cases_i) == read(root_p, cases_p)
