# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""End-to-end tests for the Block accumulator + ReportGenerator pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from report_module import ReportGenerator
from report_module.schema import Block
from workflow_module import BlockAccumulator


SWEEP_ENVELOPE = {
    "model_name": "tt-sdxl",
    "device": "n300",
    "generated_at": "2026-05-05 12:00:00",
}


def _benchmark_block() -> Block:
    return Block(
        kind="benchmarks",
        task_type="image",
        title="Image Benchmark",
        id="tt-sdxl_n300",
        data={
            "Benchmarks": {
                "num_requests": 5,
                "ttft": 1.23,
                "inference_steps_per_second": 16.6,
            },
        },
    )


def _eval_block() -> Block:
    return Block(
        kind="evals",
        task_type="image",
        title="Image Eval",
        id="tt-sdxl_n300",
        data={
            "task_name": "sdxl-prompts",
            "tolerance": 0.05,
            "fid_score": 12.3,
            "average_clip": 0.31,
            "score": None,
        },
    )


def test_accumulator_preserves_insertion_order():
    acc = BlockAccumulator()
    acc.accept([_benchmark_block()], envelope=SWEEP_ENVELOPE)
    acc.accept([_eval_block()])
    kinds = [b.kind for b in acc.blocks]
    assert kinds == ["benchmarks", "evals"]


def test_accumulator_rejects_non_blocks():
    acc = BlockAccumulator()
    with pytest.raises(TypeError):
        acc.accept([{"kind": "benchmarks"}])  # type: ignore[list-item]


def test_envelope_first_write_wins():
    acc = BlockAccumulator()
    acc.accept([_benchmark_block()], envelope=SWEEP_ENVELOPE)
    acc.accept([_eval_block()], envelope={"model_name": "different-model"})
    assert acc.envelope["model_name"] == "tt-sdxl"


def test_build_schema_uses_recorded_envelope():
    acc = BlockAccumulator()
    acc.accept([_benchmark_block(), _eval_block()], envelope=SWEEP_ENVELOPE)

    schema = acc.build_schema()
    assert schema.metadata["model_name"] == "tt-sdxl"
    assert schema.metadata["device"] == "n300"
    assert schema.metadata["generated_at"] == "2026-05-05 12:00:00"
    assert schema.metadata["report_id"]  # synthesised, non-empty
    assert [b.kind for b in schema.sections] == ["benchmarks", "evals"]


def test_report_id_uses_full_repo_escaped_matching_block_ids():
    """report_id is synthesised from the full HF repo (escaped), so it aligns
    with the block ids -- ``slugify_name_parts(model_repo, device)`` -- rather
    than the bare basename."""
    acc = BlockAccumulator()
    acc.accept(
        [_benchmark_block()],
        envelope={
            "model_name": "Qwen3-32B",
            "model_repo": "Qwen/Qwen3-32B",
            "device": "galaxy",
            "generated_at": "2026-05-05 12:00:00",
        },
    )
    schema = acc.build_schema()
    report_id = schema.metadata["report_id"]
    assert report_id.startswith("Qwen__Qwen3-32B_")  # escaped full identity
    assert "/" not in report_id  # filename-safe


def test_report_id_is_fixed_with_the_first_envelope():
    """The id names the report files, so it must not change while a run goes on.

    The LLM eval and benchmark runners send no ``report_id``: it is synthesised
    from the model and ``generated_at``. The agentic runner sends one of its own
    (``sweep_envelope``). A release run puts both into one accumulator.
    """
    model = {
        "model_name": "Qwen3.6-27B",
        "model_repo": "Qwen/Qwen3.6-27B",
        "device": "P300X2",
    }
    acc = BlockAccumulator()
    acc.accept(
        [_eval_block()],
        envelope={**model, "generated_at": "2026-12-05T06:09:47+00:00"},
    )
    first = acc.build_schema().report_id

    acc.accept(
        [_eval_block()],
        envelope={
            **model,
            "generated_at": "2026-12-05 09:01:59",
            "report_id": "id_qwen36-27b-qb2_Qwen3.6-27B_p300x2_2026-12-05_09-01-59",
        },
    )

    assert first == "Qwen__Qwen3.6-27B_2026-12-05T060947+0000"
    assert acc.build_schema().report_id == first


def test_report_id_of_the_first_envelope_is_kept():
    acc = BlockAccumulator()
    acc.accept([_eval_block()], envelope={**SWEEP_ENVELOPE, "report_id": "id_first"})
    acc.accept([_eval_block()], envelope={**SWEEP_ENVELOPE, "report_id": "id_later"})

    assert acc.build_schema().report_id == "id_first"


def test_clear_frees_the_report_id_for_the_next_run():
    acc = BlockAccumulator()
    acc.accept([_eval_block()], envelope={**SWEEP_ENVELOPE, "report_id": "id_first"})
    acc.clear()
    acc.accept([_eval_block()], envelope={**SWEEP_ENVELOPE, "report_id": "id_next"})

    assert acc.build_schema().report_id == "id_next"


def test_build_schema_round_trips_through_report_generator(tmp_path: Path):
    acc = BlockAccumulator()
    acc.accept([_benchmark_block(), _eval_block()], envelope=SWEEP_ENVELOPE)
    schema = acc.build_schema()

    result = ReportGenerator().generate(schema, tmp_path)

    assert result.markdown_path.exists()
    assert result.json_path.exists()
    md = result.markdown_path.read_text()
    # The release header carries the model + device from accumulator metadata.
    assert "tt-sdxl on n300" in md
    # Each kind gets its own H3 section heading via render_generic_table.
    assert "### Image Benchmark" in md
    assert "### Image Eval" in md


def test_report_generator_writes_ci_report_data(tmp_path: Path):
    acc = BlockAccumulator()
    acc.accept([_benchmark_block()], envelope=SWEEP_ENVELOPE)
    schema = acc.build_schema()

    result = ReportGenerator().generate(schema, tmp_path)

    assert result.markdown_path.parent == tmp_path
    assert result.json_path.parent == tmp_path / "data"
    assert (tmp_path / "data" / f"report_data_{schema.report_id}.json").exists()


def test_sweep_metadata_lives_only_at_top_level(tmp_path: Path):
    """Sweep-level model/device/timestamp live once in top-level metadata —
    never duplicated onto every block's serialised payload."""
    acc = BlockAccumulator()
    acc.accept([_benchmark_block()], envelope=SWEEP_ENVELOPE)
    schema = acc.build_schema()
    result = ReportGenerator().generate(schema, tmp_path)

    payload = result.json_path.read_text()
    assert payload.count('"model"') == 0
    assert payload.count('"device"') == 1  # top-level metadata.device
    assert payload.count('"timestamp"') == 0


class TestOnAcceptHook:
    """The hook is how a running workflow checkpoints its report."""

    def test_hook_fires_after_each_accept_with_the_block_already_recorded(self):
        acc = BlockAccumulator()
        seen: list[int] = []
        acc.set_on_accept(lambda: seen.append(len(acc.blocks)))

        acc.accept([_benchmark_block()], envelope=SWEEP_ENVELOPE)
        acc.accept([_benchmark_block()])

        assert seen == [1, 2]

    def test_hook_failure_does_not_break_accept(self):
        acc = BlockAccumulator()

        def boom() -> None:
            raise RuntimeError("disk full")

        acc.set_on_accept(boom)
        acc.accept([_benchmark_block()], envelope=SWEEP_ENVELOPE)

        assert len(acc.blocks) == 1

    def test_none_uninstalls_the_hook(self):
        acc = BlockAccumulator()
        seen: list[int] = []
        acc.set_on_accept(lambda: seen.append(1))
        acc.set_on_accept(None)

        acc.accept([_benchmark_block()], envelope=SWEEP_ENVELOPE)

        assert seen == []

    def test_set_on_accept_returns_the_previous_hook(self):
        acc = BlockAccumulator()

        def first() -> None:
            pass

        assert acc.set_on_accept(first) is None
        assert acc.set_on_accept(None) is first
