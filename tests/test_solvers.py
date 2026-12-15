"""Tests for max-concurrency and max-context analytical solvers."""

from __future__ import annotations

from inference_capacity_planner.capacity import estimate_capacity
from inference_capacity_planner.hardware import GPUSpec
from inference_capacity_planner.models import ModelSpec
from inference_capacity_planner.solvers import (
    estimate_max_concurrency,
    estimate_max_context_length,
)


def _llama_8b() -> ModelSpec:
    return ModelSpec(
        name="llama-3.1-8b",
        num_parameters=8_030_000_000,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        hidden_size=4096,
        max_position_embeddings=131_072,
    )


def test_max_concurrency_exact_boundary() -> None:
    model = _llama_8b()
    gpu = GPUSpec.from_vram("rtx-4090", 24.0, unit="gib")
    res = estimate_max_concurrency(
        model,
        gpu,
        sequence_length=4096,
        weight_precision="bf16",
        kv_cache_dtype="bf16",
    )
    assert res.max_concurrency > 0
    assert res.capacity_at_max is not None
    assert res.capacity_at_max.fits is True

    over = estimate_capacity(
        model,
        gpu,
        sequence_length=4096,
        batch_size=res.max_concurrency + 1,
        weight_precision="bf16",
        kv_cache_dtype="bf16",
    )
    assert over.fits is False


def test_max_context_exact_boundary_and_model_cap() -> None:
    model = _llama_8b()
    rtx_4090 = GPUSpec.from_vram("rtx-4090", 24.0, unit="gib")
    res = estimate_max_context_length(
        model,
        rtx_4090,
        batch_size=2,
        weight_precision="bf16",
        kv_cache_dtype="bf16",
    )
    assert res.max_context_tokens > 0
    assert res.capped_by_model_limit is False
    assert res.capacity_at_max is not None
    assert res.capacity_at_max.fits is True

    over = estimate_capacity(
        model,
        rtx_4090,
        sequence_length=res.max_context_tokens + 1,
        batch_size=2,
        weight_precision="bf16",
        kv_cache_dtype="bf16",
    )
    assert over.fits is False

    # On an H100 80 GiB at batch_size=1, memory exceeds Llama-3.1's 131,072 max_position_embeddings
    h100 = GPUSpec.from_vram("h100-80gb", 80.0, unit="gib")
    capped_res = estimate_max_context_length(
        model,
        h100,
        batch_size=1,
        weight_precision="bf16",
        kv_cache_dtype="bf16",
        respect_model_max_position=True,
    )
    assert capped_res.capped_by_model_limit is True
    assert capped_res.max_context_tokens == 131_072
    assert capped_res.uncapped_memory_context_tokens > 131_072


def test_zero_capacity_when_weights_exceed_gpu() -> None:
    llama_70b = ModelSpec(
        name="llama-3.1-70b",
        num_parameters=70_600_000_000,
        num_hidden_layers=80,
        num_attention_heads=64,
        num_key_value_heads=8,
        hidden_size=8192,
        max_position_embeddings=131_072,
    )
    rtx_5070_ti = GPUSpec.from_vram("rtx-5070-ti", 16.0, unit="gib")

    conc = estimate_max_concurrency(llama_70b, rtx_5070_ti, sequence_length=4096)
    ctx = estimate_max_context_length(llama_70b, rtx_5070_ti, batch_size=1)
    assert conc.max_concurrency == 0
    assert conc.capacity_at_max is None
    assert ctx.max_context_tokens == 0
    assert ctx.capacity_at_max is None
