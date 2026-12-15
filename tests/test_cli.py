"""End-to-end CLI argument parsing, validation, and output tests."""

from __future__ import annotations

import json

import pytest

from inference_capacity_planner.cli import main


def test_cli_list_models_and_gpus_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["list-models", "--format", "json"]) == 0
    models = json.loads(capsys.readouterr().out)
    assert any(m["name"] == "llama-3.1-8b" for m in models)

    assert main(["list-gpus", "--format", "json"]) == 0
    gpus = json.loads(capsys.readouterr().out)
    assert any(g["name"] == "rtx-5070-ti" for g in gpus)


def test_cli_estimate_human_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        [
            "estimate",
            "--model",
            "llama-3.1-8b",
            "--gpu",
            "rtx-5070-ti",
            "--weight-precision",
            "awq",
            "--seq-len",
            "4096",
            "--batch-size",
            "4",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "FITS" in out
    assert "rtx-5070-ti" in out

    rc_json = main(
        [
            "estimate",
            "--model",
            "llama-3.1-70b",
            "--gpu",
            "h100-80gb",
            "--tp-size",
            "4",
            "--seq-len",
            "8192",
            "--batch-size",
            "16",
            "--format",
            "json",
        ]
    )
    assert rc_json == 0
    data = json.loads(capsys.readouterr().out)
    assert data["fits"] is True
    assert data["hardware"]["tp_size"] == 4
    assert data["workload"]["kv_heads_per_rank"] == 2


def test_cli_solvers_and_custom_model(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        [
            "max-concurrency",
            "--params-b",
            "7.0",
            "--layers",
            "32",
            "--attention-heads",
            "32",
            "--kv-heads",
            "8",
            "--hidden-size",
            "4096",
            "--vram-gib",
            "24",
            "--weight-precision",
            "fp8",
            "--seq-len",
            "4096",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    conc = json.loads(capsys.readouterr().out)
    assert conc["max_concurrency"] > 0

    rc_ctx = main(
        [
            "max-context",
            "--model",
            "qwen2.5-7b",
            "--gpu",
            "rtx-4090",
            "--weight-precision",
            "bf16",
            "--batch-size",
            "2",
            "--format",
            "json",
        ]
    )
    assert rc_ctx == 0
    ctx = json.loads(capsys.readouterr().out)
    assert ctx["max_context_tokens"] > 0


def test_cli_validation_error_exit_code(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["estimate", "--model", "unknown-model", "--gpu", "rtx-4090"])
    assert rc == 2
    assert "Unknown model" in capsys.readouterr().err

    rc2 = main(["estimate", "--model", "llama-3.1-8b", "--gpu", "rtx-4090", "--vram-gib", "24"])
    assert rc2 == 2
    assert "not both" in capsys.readouterr().err

    rc3 = main(["estimate", "--model", "llama-3.1-8b", "--layers", "40", "--gpu", "rtx-4090"])
    assert rc3 == 2
    assert "Cannot combine --model" in capsys.readouterr().err

    rc4 = main(
        [
            "estimate",
            "--model",
            "llama-3.1-8b",
            "--vram-gb",
            "24",
            "--weight-precision",
            "awq",
            "--format",
            "json",
        ]
    )
    assert rc4 == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["hardware"]["gpu_total_vram"]["gb"] == pytest.approx(24.0)
    assert payload["hardware"]["gpu_total_vram"]["gib"] < 24.0
