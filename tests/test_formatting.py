"""Tests for human-readable and machine-readable JSON formatters."""

from __future__ import annotations

import json

from inference_capacity_planner.catalog import get_gpu, get_model, list_gpus, list_models
from inference_capacity_planner.formatting import (
    capacity_to_dict,
    dumps_json,
    format_capacity_human,
    format_gpus_human,
    format_max_concurrency_human,
    format_max_context_human,
    format_models_human,
    gpus_to_dict,
    max_concurrency_to_dict,
    max_context_to_dict,
    models_to_dict,
)
from inference_capacity_planner.parallelism import estimate_tensor_parallel_capacity
from inference_capacity_planner.solvers import (
    estimate_max_concurrency,
    estimate_max_context_length,
)


def test_capacity_human_and_json_render_both_gib_and_gb() -> None:
    est = estimate_tensor_parallel_capacity(
        get_model("llama-3.1-8b"),
        get_gpu("rtx-4090"),
        tp_size=1,
        sequence_length=4096,
        batch_size=4,
        weight_precision="bf16",
        kv_cache_dtype="bf16",
    )
    human = format_capacity_human(est)
    assert "GiB" in human and "GB" in human
    assert "analytical estimates" in human
    assert "FITS" in human

    payload = json.loads(dumps_json(capacity_to_dict(est)))
    assert payload["kind"] == "capacity_estimate"
    assert payload["estimated_not_measured"] is True
    assert payload["fits"] is True
    assert payload["memory_per_gpu"]["weights"]["gib"] > 0
    assert payload["memory_per_gpu"]["weights"]["gb"] > payload["memory_per_gpu"]["weights"]["gib"]


def test_solver_and_catalog_formatters() -> None:
    model = get_model("qwen2.5-7b")
    gpu = get_gpu("rtx-5070-ti")

    conc = estimate_max_concurrency(model, gpu, sequence_length=4096, weight_precision="awq")
    assert "Max Concurrency" in format_max_concurrency_human(
        model, gpu, conc, weight_precision="awq", kv_cache_dtype="bf16"
    )
    conc_json = json.loads(
        dumps_json(
            max_concurrency_to_dict(model, gpu, conc, weight_precision="awq", kv_cache_dtype="bf16")
        )
    )
    assert conc_json["max_concurrency"] == conc.max_concurrency

    ctx = estimate_max_context_length(model, gpu, batch_size=1, weight_precision="awq")
    assert "Max Context" in format_max_context_human(
        model, gpu, ctx, weight_precision="awq", kv_cache_dtype="bf16"
    )
    ctx_json = json.loads(
        dumps_json(
            max_context_to_dict(model, gpu, ctx, weight_precision="awq", kv_cache_dtype="bf16")
        )
    )
    assert ctx_json["max_context_tokens"] == ctx.max_context_tokens

    assert "llama-3.1-8b" in format_models_human(list_models())
    assert len(models_to_dict(list_models())) == len(list_models())
    assert "rtx-5070-ti" in format_gpus_human(list_gpus())
    assert len(gpus_to_dict(list_gpus())) == len(list_gpus())
