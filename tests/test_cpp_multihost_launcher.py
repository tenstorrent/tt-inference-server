# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The multihost block of tt-media-server/run_cpp.sh, in dry-run mode (no tt-run, no device)."""

import subprocess
from pathlib import Path

import yaml

RUN_CPP = Path(__file__).resolve().parent.parent / "tt-media-server" / "run_cpp.sh"
DEV_VIDEO_CATALOG = (
    Path(__file__).resolve().parent.parent
    / "workflows"
    / "model_specs"
    / "dev"
    / "video.yaml"
)


def _run(tmp_path, **env):
    result = subprocess.run(
        ["bash", "-c", f"source {RUN_CPP}; echo DEVICE_IDS=$DEVICE_IDS"],
        env={
            "PATH": "/usr/bin:/bin",
            "TT_VIDEO_MULTIHOST_DIR": str(tmp_path),
            "TT_VIDEO_MULTIHOST_DRY_RUN": "1",
            **env,
        },
        capture_output=True,
        text=True,
        cwd=RUN_CPP.parent,
    )
    return result


def test_two_ranks_each_get_half_of_the_galaxy(tmp_path):
    result = _run(tmp_path, TT_VIDEO_MULTIHOST_RANKS="2")

    assert result.returncode == 0, result.stderr
    bindings = yaml.safe_load((tmp_path / "rank_bindings.yaml").read_text())
    ranks = bindings["rank_bindings"]
    assert [r["rank"] for r in ranks] == [0, 1]
    assert all(r["mesh_id"] == 0 for r in ranks)
    chips = [
        [int(c) for c in r["env_overrides"]["TT_VISIBLE_DEVICES"].split(",")]
        for r in ranks
    ]
    assert chips[0] == list(range(16))
    assert chips[1] == list(range(16, 32))
    assert bindings["mesh_graph_desc_path"] == str(
        tmp_path / "mesh_graph_descriptor.textproto"
    )
    descriptor = (tmp_path / "mesh_graph_descriptor.textproto").read_text()
    assert "arch: BLACKHOLE" in descriptor
    assert "device_topology { dims: [ 8, 4 ]" in descriptor
    assert "host_topology   { dims: [ 2, 1 ] }" in descriptor
    # rank 0's DEVICE_IDS are its chips, so the server keeps tt-run's binding
    assert "DEVICE_IDS=(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15)" in result.stdout
    assert "tt-run --rank-binding" in result.stderr


def test_the_split_can_be_overridden(tmp_path):
    result = _run(
        tmp_path,
        TT_VIDEO_MULTIHOST_RANKS="2",
        TT_VIDEO_MULTIHOST_CARDS_0="0,1,2,3",
        TT_VIDEO_MULTIHOST_CARDS_1="4,5,6,7",
        TT_VIDEO_MULTIHOST_DEVICE_TOPOLOGY="4, 8",
        TT_VIDEO_MULTIHOST_HOST_TOPOLOGY="1, 2",
    )

    assert result.returncode == 0, result.stderr
    descriptor = (tmp_path / "mesh_graph_descriptor.textproto").read_text()
    assert "dims: [ 4, 8 ]" in descriptor
    assert "dims: [ 1, 2 ]" in descriptor
    assert "DEVICE_IDS=(0,1,2,3)" in result.stdout


def test_only_two_ranks_are_supported(tmp_path):
    result = _run(tmp_path, TT_VIDEO_MULTIHOST_RANKS="3")

    assert "must be 2" in result.stderr
    assert not (tmp_path / "rank_bindings.yaml").exists()


def test_the_dev_catalog_variant_shares_the_base_weights_and_asks_for_two_ranks():
    specs = {
        entry["weights"][0]: entry
        for entry in yaml.safe_load(DEV_VIDEO_CATALOG.read_text())["templates"]
    }
    base = specs["MiniMaxAI/MiniMax-H3-Ref2VA-LightX2V"]
    variant = specs["MiniMaxAI/MiniMax-H3-Ref2VA-LightX2V-Multihost2"]

    assert variant["env_vars"]["TT_VIDEO_MULTIHOST_RANKS"] == "2"
    assert "TT_VIDEO_MULTIHOST_RANKS" not in base["env_vars"]
    for key in ("MODEL_RUNNER", "MINIMAX_H3_MODEL_PATH", "MINIMAX_H3_LORA_PATH"):
        assert variant["env_vars"][key] == base["env_vars"][key]
    assert variant["hf_weights_repo"] == base["hf_weights_repo"]


def test_the_wan_t2v_variant_asks_for_two_ranks_and_shares_the_base_weights():
    specs = {
        entry["weights"][0]: entry
        for entry in yaml.safe_load(DEV_VIDEO_CATALOG.read_text())["templates"]
    }
    variant = specs["Wan-AI/Wan2.2-T2V-A14B-Diffusers-Multihost2"]

    assert variant["env_vars"]["TT_VIDEO_MULTIHOST_RANKS"] == "2"
    assert variant["hf_weights_repo"] == "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    assert [d["device"] for d in variant["device_model_specs"]] == ["BLACKHOLE_GALAXY"]
