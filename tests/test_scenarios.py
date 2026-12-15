"""Tests for multi-GPU and multi-precision scenario comparison matrices."""

from __future__ import annotations

import json

import pytest

from inference_capacity_planner.catalog import get_gpu, get_model
from inference_capacity_planner.cli import main
from inference_capacity_planner.scenarios import (
    compare_scenarios,
    comparison_to_dict,
    format_comparison_human,
)


def test_compare_scenarios_consumer_and_datacenter_gpus() -> None:
    rows = compare_scenarios(
        get_model("llama-3.1-8b"),
        [get_gpu("rtx-5070-ti"), get_gpu("rtx-4090"), get_gpu("h100-80gb-sxm")],
        ["bf16", "awq"],
        sequence_length=4096,
    )
    assert len(rows) == 6
    by_key = {(r.gpu_name, r.weight_precision): r for r in rows}
    assert by_key[("rtx-5070-ti", "bf16")].fits is False
    assert by_key[("rtx-5070-ti", "awq")].fits is True
    assert by_key[("rtx-4090", "bf16")].fits is True
    assert (
        by_key[("h100-80gb-sxm", "bf16")].max_concurrency_at_seq_len
        > by_key[("rtx-4090", "bf16")].max_concurrency_at_seq_len
    )

    text = format_comparison_human(rows)
    assert "rtx-5070-ti" in text
    assert "h100-80gb-sxm" in text
    assert comparison_to_dict(rows)["kind"] == "scenario_comparison"


def test_cli_compare_subcommand_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        [
            "compare",
            "--model",
            "qwen2.5-32b",
            "--gpus",
            "rtx-4090,a100-80gb,h100-80gb",
            "--precisions",
            "bf16,awq",
            "--seq-len",
            "4096",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["scenarios"]) == 6
    by_key = {(s["gpu"], s["weight_precision"]): s for s in payload["scenarios"]}
    assert by_key[("rtx-4090", "bf16")]["fits"] is False
    assert by_key[("rtx-4090", "awq")]["fits"] is True
    assert by_key[("a100-80gb-sxm", "bf16")]["fits"] is True
